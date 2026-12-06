"""Palisade HDA II steering recovery observations and optional handoff."""
import math
from dataclasses import dataclass

from opendbc.car.hyundai.blended_stock_aol import qualified
from opendbc.car.hyundai.values import HyundaiFlags
from openpilot.starpilot.lateral.model_turn_assist import CURVATURE_HOLD_CONFIRM_MIN, get_plan_spatial_curvature

MAX_SAMPLE_GAP_NS = 100_000_000
BRAKE_RELEASE_CONTEXT_NS = 250_000_000
RECOVERY_PATH_CONFIRM_NS = 150_000_000
RECOVERY_WINDOW_NS = 1_000_000_000


def supported(cp):
  return qualified(cp, marked_only=True) and bool(cp.flags & HyundaiFlags.CANFD_LKA_STEER_MSG)


@dataclass
class TurnFaultRecovery:
  """Mark recorded frames where steering recovery would wait for a fresh path."""
  direction: int = 0
  last_ns: int | None = None
  fault_seen: bool = False
  rolling_since: int | None = None
  aligned_since: int | None = None
  last_braked_stop_ns: int | None = None

  def sample(self, now, direction, *, temporary_fault, permanent_fault, stopped, braking, rolling,
             baseline, path_curvature, path_fresh, steering_angle, driver_steering, blocked):
    if (direction != self.direction or
        self.last_ns is not None and not 0 < now - self.last_ns <= MAX_SAMPLE_GAP_NS):
      self.fault_seen = False
      self.rolling_since = self.aligned_since = None
      self.last_braked_stop_ns = None
    self.direction, self.last_ns = direction, now
    if not direction or blocked or permanent_fault or driver_steering:
      self.fault_seen = False
      self.rolling_since = self.aligned_since = None
      self.last_braked_stop_ns = None
      return 'inactive'
    at_turn_stop = stopped and math.isfinite(steering_angle) and steering_angle * direction < -10.0
    if not at_turn_stop:
      self.last_braked_stop_ns = None
    elif braking:
      self.last_braked_stop_ns = now
    if temporary_fault:
      self.rolling_since = self.aligned_since = None
      recent_braked_stop = self.last_braked_stop_ns is not None and now - self.last_braked_stop_ns <= BRAKE_RELEASE_CONTEXT_NS
      self.fault_seen = bool(at_turn_stop and (recent_braked_stop or self.fault_seen))
      return 'fault_at_signaled_stop' if self.fault_seen else 'inactive'
    if not self.fault_seen:
      return 'inactive'
    if not rolling or stopped or braking:
      self.rolling_since = self.aligned_since = None
      return 'waiting_to_roll'
    if self.rolling_since is None:
      self.rolling_since = now
    if now - self.rolling_since >= RECOVERY_WINDOW_NS:
      return 'needs_driver'

    aligned = (path_fresh and path_curvature is not None and math.isfinite(path_curvature) and math.isfinite(baseline)
               and min(baseline * direction, path_curvature * direction) >= CURVATURE_HOLD_CONFIRM_MIN)
    if aligned:
      if self.aligned_since is None:
        self.aligned_since = now
      if now - self.aligned_since >= RECOVERY_PATH_CONFIRM_NS:
        self.fault_seen = False
        return 'aligned_resume'
    else:
      self.aligned_since = None
    return 'defer_resume'


class TurnRecoveryObserver:
  def __init__(self, emit):
    self.recovery = TurnFaultRecovery()
    self.emit = emit
    self.last_status = 'inactive'

  def observe(self, now, cs, model, *, baseline, car_state_valid, path_valid, rolling, lane_change, lateral_active):
    if self.recovery.last_ns == now:
      return self.last_status
    direction = int(cs.rightBlinker) - int(cs.leftBlinker)
    turn_prediction = bool(direction and len(model.meta.desireState) >= 3 and
                           model.meta.desireState[1 if direction < 0 else 2] > 0.5)
    path_curvature = None
    if path_valid and turn_prediction and self.recovery.fault_seen and not cs.steerFaultTemporary:
      path_curvature = get_plan_spatial_curvature(model)
    blindspot = cs.leftBlindspot if direction < 0 else cs.rightBlindspot
    status = self.recovery.sample(
      now, direction, temporary_fault=cs.steerFaultTemporary, permanent_fault=cs.steerFaultPermanent,
      stopped=cs.standstill, braking=cs.brakePressed, rolling=rolling, baseline=baseline,
      path_curvature=path_curvature, path_fresh=path_valid, steering_angle=cs.steeringAngleDeg,
      driver_steering=cs.steeringPressed, blocked=not car_state_valid or lane_change or blindspot,
    )
    if status != self.last_status:
      self.last_status = status
      self.emit('palisade_turn_recovery_observation', status=status, direction=direction,
                car_state_mono_time=now, lateral_active=bool(lateral_active))
    return status


@dataclass
class RecoverySteeringHandoff:
  """Withdraw StarPilot steering without arming either steering system."""
  direction: int = 0
  deferred: bool = False
  driver_owns_turn: bool = False

  def allows_steering(self, direction, status, *, driver_steering):
    if direction != self.direction:
      self.direction = direction
      self.deferred = self.driver_owns_turn = False
    if direction == 0:
      return True
    if status in ('defer_resume', 'needs_driver'):
      self.deferred = True
    if self.deferred and (driver_steering or status == 'needs_driver'):
      self.driver_owns_turn = True
    if status == 'aligned_resume' and not self.driver_owns_turn:
      self.deferred = False
    return not self.deferred
