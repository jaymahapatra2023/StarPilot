"""Palisade HDA II: follow the model's camera path through signalled low-speed turns.

The policy head's steering request fades well before an intersection turn is complete, while the
model's predicted path still shows the full turn. Below turn speed, with the driver's signal on,
steer along that predicted path instead. The path only ever adds curvature toward the signalled
side; it never weakens the model's own request and never steers away from the signal.

Sign convention (as on this car): curvature and model path y are positive to the right.
"""
import math

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_CTRL
from openpilot.starpilot.lateral.model_turn_assist import _plan_circle_curvature, _plan_positions_are_finite

FULL_SPEED = 12.0 * CV.MPH_TO_MS      # full path following below this speed
FADE_END_SPEED = 15.0 * CV.MPH_TO_MS  # no path following at or above this speed
STANDSTILL_SPEED = 0.5                # m/s; below this, hold a pre-turned wheel instead of steering
NEAR_M = 7.0
FAR_M = 12.0
MIN_REACH_M = 8.0
PATH_SCALE = 0.9
PATH_MIN = 0.015                      # path must curve at least this much into the turn
HOLD_MIN = 0.003                      # a stopped wheel counts as pre-turned above this curvature
CAP = 0.15
RAMP_S = 0.4
DRIVER_AGAINST_TORQUE = 0.0           # any pressed driver torque against the turn releases it
DRIVER_INTO_TORQUE = 80.0             # raw column torque into the turn that counts as the driver adding steering
YIELD_MAX_SPEED = 20.0 * CV.MPH_TO_MS # match the driver's added steering instead of resisting it below this speed
YIELD_DECAY_S = 1.0                   # after the driver lets go, ease back to the path over about a second
YIELD_CAP = 0.2


def path_reach(model_v2):
  """Farthest distance the predicted path reaches from the car. A path through a 90 degree turn runs sideways,
  so its final forward x understates how far the camera can see along it."""
  return max((math.hypot(x, y) for x, y in zip(model_v2.position.x, model_v2.position.y, strict=True)), default=0.0)


def path_turn_curvature(model_v2, direction):
  """Curvature into the signalled turn read from the predicted path, or None when unusable."""
  if not _plan_positions_are_finite(model_v2) or path_reach(model_v2) < MIN_REACH_M:
    return None
  xs, ys = model_v2.position.x, model_v2.position.y
  near = _plan_circle_curvature(xs, ys, NEAR_M) * direction
  far = _plan_circle_curvature(xs, ys, FAR_M) * direction
  if not (math.isfinite(near) and math.isfinite(far)) or near <= 0.0 or far <= 0.0:
    return None
  return min(near, far)


class PalisadePathTurn:
  def __init__(self, emit=None):
    self.emit = emit
    self.direction = 0
    self.weight = 0.0
    self.driver_released = False
    self.mode = 'off'
    self.path = None
    self.last_path_into = 0.0
    self.driver_hold = 0.0

  def _set_mode(self, mode, cs, model_into):
    if mode != self.mode:
      self.mode = mode
      if self.emit is not None:
        self.emit('palisade_path_turn', mode=mode, direction=self.direction, v_ego=round(float(cs.vEgo), 2),
                  path=None if self.path is None else round(float(self.path), 4), model=round(float(model_into), 4))

  def update(self, cs, model_v2, *, lat_active, desired, measured):
    direction = int(cs.rightBlinker) - int(cs.leftBlinker)
    if direction != self.direction:
      self.direction = direction
      self.weight = 0.0
      self.driver_released = False
      self.last_path_into = 0.0
      self.driver_hold = 0.0
    self.path = None
    if direction == 0 or not lat_active or not math.isfinite(desired):
      self.weight = 0.0
      self._set_mode('off', cs, 0.0)
      return desired

    model_into = desired * direction
    if (cs.steeringPressed and cs.steeringTorque * direction > DRIVER_AGAINST_TORQUE and
        math.isfinite(cs.vEgo) and cs.vEgo < YIELD_MAX_SPEED):
      # steeringTorque is positive-left; pushing left on a right signal (or right on a left) is against the turn.
      # Only at turn speed: a correction while still approaching faster is not a rejection of the turn.
      self.driver_released = True
    state = getattr(model_v2.meta, 'laneChangeState', 0)
    lane_change = int(getattr(state, 'raw', state)) != 0   # log enums expose their number as .raw
    if self.driver_released or lane_change or not math.isfinite(cs.vEgo):
      self.weight = 0.0
      self.driver_hold = 0.0
      self._set_mode('released' if self.driver_released else 'off', cs, model_into)
      return desired

    if cs.standstill or cs.vEgo < STANDSTILL_SPEED:
      # Stopped at the turn: keep a wheel the driver already turned into the turn instead of straightening it.
      self.weight = 0.0
      held = measured * direction if math.isfinite(measured) else 0.0
      if held > HOLD_MIN and held > model_into:
        self._set_mode('hold', cs, model_into)
        return min(held, CAP) * direction
      self._set_mode('off', cs, model_into)
      return desired

    speed_weight = min(max((FADE_END_SPEED - cs.vEgo) / (FADE_END_SPEED - FULL_SPEED), 0.0), 1.0)
    path = path_turn_curvature(model_v2, direction)
    self.path = path
    usable = path is not None and path >= PATH_MIN and speed_weight > 0.0
    target = speed_weight if usable else 0.0
    step = DT_CTRL / RAMP_S
    self.weight = min(self.weight + step, target) if self.weight < target else max(self.weight - step, target)
    following = self.weight > 0.0
    out_into = model_into
    if following:
      if usable:
        self.last_path_into = min(path * PATH_SCALE, CAP)
      # While fading out, keep steering toward the last usable path so the request ramps instead of dropping.
      out_into = model_into + self.weight * max(self.last_path_into - model_into, 0.0)

    # Don't fight the driver: when they turn the wheel further into the signalled turn than requested, match the
    # car's actual curvature so the controller stops pushing back. This only raises the request up to what the car
    # is already doing. steeringTorque is positive-left, so torque into the turn is -steeringTorque * direction.
    measured_into = measured * direction if math.isfinite(measured) else 0.0
    if (-cs.steeringTorque * direction > DRIVER_INTO_TORQUE and measured_into > 0.0 and cs.vEgo < YIELD_MAX_SPEED):
      self.driver_hold = min(measured_into, YIELD_CAP)
    else:
      self.driver_hold = max(self.driver_hold * (1.0 - DT_CTRL / YIELD_DECAY_S), 0.0)
      if self.driver_hold < 1e-4:
        self.driver_hold = 0.0
    if self.driver_hold > 0.0 and self.driver_hold > out_into:
      self._set_mode('driver', cs, model_into)
      return self.driver_hold * direction
    if following:
      self._set_mode('follow', cs, model_into)
      return out_into * direction
    self._set_mode('off', cs, model_into)
    return desired
