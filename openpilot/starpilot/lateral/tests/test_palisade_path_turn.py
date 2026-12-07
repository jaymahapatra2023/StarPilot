import math
from types import SimpleNamespace

from openpilot.common.constants import CV
from openpilot.starpilot.lateral.palisade_path_turn import (
  CAP, FADE_END_SPEED, FULL_SPEED, PATH_SCALE, RAMP_S, PalisadePathTurn, path_turn_curvature,
)
from openpilot.common.realtime import DT_CTRL

RAMP_FRAMES = int(RAMP_S / DT_CTRL) + 5


def arc(curvature, length=40.0, step=0.5):
  """Predicted path like the model's through an intersection: a circular turn of the given curvature
  (positive = right) for up to 90 degrees, then straight along the new road."""
  sign = 1.0 if curvature >= 0 else -1.0
  xs, ys = [], []
  x = y = turned = 0.0
  s = 0.0
  while s <= length:
    xs.append(x); ys.append(y)
    turned = min(turned + abs(curvature) * step, math.pi / 2)
    heading = sign * turned
    x += math.cos(heading) * step
    y += math.sin(heading) * step
    s += step
  return xs, ys


def model(path_curvature, *, action=0.0, lane_change=0, length=40.0):
  xs, ys = arc(path_curvature, length)
  return SimpleNamespace(position=SimpleNamespace(x=xs, y=ys), action=SimpleNamespace(desiredCurvature=action),
                         meta=SimpleNamespace(laneChangeState=lane_change))


def car(*, right=False, left=False, v=4.0, standstill=False, pressed=False, torque=0.0):
  return SimpleNamespace(rightBlinker=right, leftBlinker=left, vEgo=v, standstill=standstill,
                         steeringPressed=pressed, steeringTorque=torque)


def run(turn, cs, m, desired, frames=RAMP_FRAMES, measured=0.0, lat_active=True):
  out = desired
  for _ in range(frames):
    out = turn.update(cs, m, lat_active=lat_active, desired=desired, measured=measured)
  return out


def test_tight_turn_path_is_still_usable():
  # A 7 m radius turn's path ends about 7 m ahead and runs sideways; it must not be rejected as too short.
  assert path_turn_curvature(model(0.14), 1) is not None


def test_path_curvature_matches_arc_and_signal_side():
  assert abs(path_turn_curvature(model(0.10), 1) - 0.10) < 0.005
  assert abs(path_turn_curvature(model(-0.10), -1) - 0.10) < 0.005
  assert path_turn_curvature(model(0.10), -1) is None       # path curves right, left signal
  assert path_turn_curvature(model(0.10, length=5.0), 1) is None  # too short to trust


def test_right_turn_follows_path_when_model_fades():
  # The logged failure: model asks for 0.01 while the camera path still shows a 10 m radius turn.
  out = run(PalisadePathTurn(), car(right=True), model(0.10, action=0.01), desired=0.01)
  assert abs(out - 0.10 * PATH_SCALE) < 0.006


def test_left_turn_follows_path():
  out = run(PalisadePathTurn(), car(left=True), model(-0.12, action=-0.02), desired=-0.02)
  assert abs(out - (-0.12 * PATH_SCALE)) < 0.006


def test_model_wrong_way_request_is_overridden_toward_signal():
  # Turn #2 in the log: model requested -0.011 (away) while the path curved right.
  out = run(PalisadePathTurn(), car(right=True), model(0.13, action=-0.011), desired=-0.011)
  assert out > 0.10


def test_never_weakens_a_stronger_model_request():
  out = run(PalisadePathTurn(), car(right=True), model(0.05), desired=0.12)
  assert out == 0.12


def test_never_steers_away_from_signal():
  # Road bends left while the right signal is on: leave the model's request alone.
  out = run(PalisadePathTurn(), car(right=True), model(-0.05, action=-0.03), desired=-0.03)
  assert out == -0.03


def test_capped():
  out = run(PalisadePathTurn(), car(right=True), model(0.30), desired=0.0)
  assert out <= CAP + 1e-9


def test_ramps_in_instead_of_jumping():
  turn = PalisadePathTurn()
  first = turn.update(car(right=True), model(0.10), lat_active=True, desired=0.0, measured=0.0)
  assert 0.0 < first < 0.10 * PATH_SCALE * 0.1


def test_speed_fade():
  full = run(PalisadePathTurn(), car(right=True, v=FULL_SPEED - 0.1), model(0.06), desired=0.0)
  mid = run(PalisadePathTurn(), car(right=True, v=(FULL_SPEED + FADE_END_SPEED) / 2), model(0.06), desired=0.0)
  none = run(PalisadePathTurn(), car(right=True, v=FADE_END_SPEED), model(0.06), desired=0.0)
  assert full > mid > 0.0
  assert none == 0.0


def test_inactive_without_signal_lateral_or_during_lane_change():
  assert run(PalisadePathTurn(), car(), model(0.10), desired=0.01) == 0.01
  assert run(PalisadePathTurn(), car(right=True), model(0.10), desired=0.01, lat_active=False) == 0.01
  assert run(PalisadePathTurn(), car(right=True), model(0.10, lane_change=1), desired=0.01) == 0.01


def test_driver_pushing_against_releases_until_signal_ends():
  turn = PalisadePathTurn()
  run(turn, car(right=True), model(0.10), desired=0.0)
  # steeringTorque is positive-left: pushing left on a right signal is against the turn.
  out = run(turn, car(right=True, pressed=True, torque=200.0), model(0.10), desired=0.0, frames=1)
  assert out == 0.0
  assert run(turn, car(right=True), model(0.10), desired=0.0) == 0.0     # stays released while signalling
  run(turn, car(), model(0.10), desired=0.0, frames=1)                    # signal off resets
  assert run(turn, car(right=True), model(0.10), desired=0.0) > 0.05


def test_driver_pushing_into_turn_keeps_assist():
  out = run(PalisadePathTurn(), car(right=True, pressed=True, torque=-200.0), model(0.10), desired=0.0)
  assert out > 0.05


def test_stopped_with_wheel_pre_turned_holds_instead_of_straightening():
  # Stop sign case: driver turned the wheel right while stopped; model request is frozen near straight.
  out = run(PalisadePathTurn(), car(right=True, v=0.0, standstill=True), model(0.0), desired=-0.001, measured=0.06)
  assert abs(out - 0.06) < 1e-9


def test_stopped_wheel_turned_away_is_not_held():
  out = run(PalisadePathTurn(), car(right=True, v=0.0, standstill=True), model(0.0), desired=0.0, measured=-0.04)
  assert out == 0.0


def test_fades_out_smoothly_when_path_is_lost():
  turn = PalisadePathTurn()
  held = run(turn, car(right=True), model(0.10), desired=0.0)
  after_one = turn.update(car(right=True), model(0.10, length=3.0), lat_active=True, desired=0.0, measured=0.0)
  assert held * 0.9 < after_one < held       # ramps down, does not drop
  final = run(turn, car(right=True), model(0.10, length=3.0), desired=0.0)
  assert final == 0.0


def test_emits_mode_changes():
  events = []
  turn = PalisadePathTurn(lambda name, **kw: events.append((name, kw['mode'])))
  run(turn, car(right=True), model(0.10), desired=0.0)
  run(turn, car(), model(0.10), desired=0.0, frames=1)
  assert events == [('palisade_path_turn', 'follow'), ('palisade_path_turn', 'off')]


def test_speed_constants_are_turn_speeds():
  assert FULL_SPEED == 12.0 * CV.MPH_TO_MS and FADE_END_SPEED == 15.0 * CV.MPH_TO_MS


def test_lane_change_state_as_log_enum():
  # On the car laneChangeState is a capnp enum, not an int; it exposes .raw.
  class Enum:
    def __init__(self, raw):
      self.raw = raw
    def __int__(self):
      raise TypeError("capnp enums are not ints")
  m = model(0.10)
  m.meta.laneChangeState = Enum(0)
  assert run(PalisadePathTurn(), car(right=True), m, desired=0.0) > 0.05
  m.meta.laneChangeState = Enum(1)
  assert run(PalisadePathTurn(), car(right=True), m, desired=0.01) == 0.01
