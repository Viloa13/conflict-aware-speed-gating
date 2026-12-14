"""Physical action mapping used by the intersection study environment contract."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ActionBounds:
    acceleration_min_mps2: float = -5.0
    acceleration_max_mps2: float = 3.0
    steering_min_rad: float = -0.5
    steering_max_rad: float = 0.5
    step_length_s: float = 0.1
    max_jerk_mps3: float = 10.0


def _finite_pair(action):
    if len(action) != 2 or not all(math.isfinite(float(value)) for value in action):
        raise ValueError("action must contain two finite values")
    return float(action[0]), float(action[1])


def normalized_to_physical(action, bounds):
    """Map the legacy normalized action to clipped physical controls."""
    normalized_acceleration, normalized_steering = _finite_pair(action)
    normalized_acceleration = min(1.0, max(-1.0, normalized_acceleration))
    normalized_steering = min(1.0, max(-1.0, normalized_steering))

    acceleration = 6.0 * normalized_acceleration + 1.0
    steering = bounds.steering_min_rad + (
        (normalized_steering + 1.0) / 2.0
    ) * (bounds.steering_max_rad - bounds.steering_min_rad)
    acceleration = min(bounds.acceleration_max_mps2, max(bounds.acceleration_min_mps2, acceleration))
    steering = min(bounds.steering_max_rad, max(bounds.steering_min_rad, steering))
    return acceleration, steering


def physical_to_normalized(action, bounds):
    """Map clipped physical controls back to the legacy normalized interface."""
    acceleration, steering = _finite_pair(action)
    acceleration = min(bounds.acceleration_max_mps2, max(bounds.acceleration_min_mps2, acceleration))
    steering = min(bounds.steering_max_rad, max(bounds.steering_min_rad, steering))
    normalized_acceleration = (acceleration - 1.0) / 6.0
    normalized_steering = 2.0 * (
        (steering - bounds.steering_min_rad)
        / (bounds.steering_max_rad - bounds.steering_min_rad)
    ) - 1.0
    return normalized_acceleration, normalized_steering


def physical_reference_action():
    return 0.0, 0.0


def apply_jerk_limit(
    target_acceleration,
    previous_acceleration,
    *,
    step_length_s=0.1,
    max_jerk_mps3=10.0,
):
    target_acceleration = float(target_acceleration)
    previous_acceleration = float(previous_acceleration)
    step_length_s = float(step_length_s)
    max_jerk_mps3 = float(max_jerk_mps3)
    if not all(
        math.isfinite(value)
        for value in (target_acceleration, previous_acceleration, step_length_s, max_jerk_mps3)
    ) or step_length_s <= 0.0 or max_jerk_mps3 < 0.0:
        raise ValueError("jerk limiter inputs must be finite and physically valid")
    maximum_delta = max_jerk_mps3 * step_length_s
    return min(previous_acceleration + maximum_delta, max(previous_acceleration - maximum_delta, target_acceleration))
