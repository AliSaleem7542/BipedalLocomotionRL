"""Reward terms as pure functions of one time step.

`reward_terms` returns unweighted values; `weighted_reward` applies the stage
weights. No term refers to a reference motion or to time-dependent joint angles.

    upright posture    upright
    balance            alive, height, tilt_rate, capture_point
    forward velocity   forward_velocity, progress, speed_match,
                       lateral_velocity, yaw_rate, heading_drift
    steering           heading_drift, facing, reached
    stepping           single_support, foot_slip
    energy usage       energy, torque
    control quality    action_change, joint_limit
    falling            fall
    getting up         rise, raise_body, standing
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class StepState:
    """Everything the reward may depend on."""
    command: float                # wanted forward speed, m/s
    velocity: np.ndarray          # (forward, left) speed, m/s
    angular_velocity: np.ndarray  # torso frame, rad/s
    heading_drift: float          # rad/s, growth of the angle to the wanted direction
    gravity_dir: np.ndarray       # unit vector, torso frame
    height_error: float           # torso height minus nominal, m
    capture_offset: float         # m, see Biped.capture_offset
    foot_contact: np.ndarray      # (left, right) booleans
    foot_speed: np.ndarray        # (left, right) horizontal speed, m/s
    support_time: float           # s since the contact pattern last changed
    alternating: bool             # on one foot, and the previous such phase used the other
    mean_power: float             # sum of |torque * speed| over the motors, W
    mean_square_torque: float     # sum over the motors, (N*m)^2
    action: np.ndarray
    previous_action: np.ndarray
    joint_limit_excess: float     # rad beyond the soft limits, summed
    fallen: bool
    direction_error: float = 0.0  # rad, signed angle to the target point; 0 without one
    reached: bool = False         # a target point was reached in this step
    height_share: float = 1.0     # torso height / nominal
    joint_speed: float = 0.0      # rad/s, root mean square
    on_feet: bool = True          # nothing but the feet is on the floor


def _closeness(error: float, tolerance: float) -> float:
    """1 at zero error, falling smoothly to 0."""
    return math.exp(-((error / tolerance) ** 2))


def reward_terms(s: StepState, tolerance: dict) -> dict[str, float]:
    wx, wy, wz = s.angular_velocity
    gx, gy, gz = s.gravity_dir
    one_foot = bool(s.foot_contact[0]) != bool(s.foot_contact[1])
    change = s.action - s.previous_action
    return {
        "alive": float(not s.fallen),
        "upright": _closeness(math.hypot(gx, gy), tolerance["upright"]),
        "height": _closeness(s.height_error, tolerance["height"]),
        "tilt_rate": wx * wx + wy * wy,
        # Pays for having the feet under the point where the robot is about to
        # fall, so a useful step is rewarded while it happens. Only when told to
        # stand: walking needs the body to move ahead of the feet.
        "capture_point": (_closeness(s.capture_offset, tolerance["capture"])
                          if s.command == 0 else 0.0),
        "forward_velocity": _closeness(s.velocity[0] - s.command, tolerance["velocity"]),
        # Share of the commanded speed. Unlike forward_velocity, it pays nothing for
        # standing still, however slow the command, and nothing extra for rushing.
        "progress": float(np.clip(s.velocity[0] / s.command, -1, 1)) if s.command > 0 else 0.0,
        # Also 0 for standing and 1 at the commanded speed, but too fast costs as
        # much as too slow.
        "speed_match": (float(np.clip(1 - abs(s.velocity[0] - s.command) / s.command, -1, 1))
                        if s.command > 0 else 0.0),
        "lateral_velocity": s.velocity[1] ** 2,
        "yaw_rate": wz * wz,
        # Positive while turning away from the wanted direction (that of the target
        # point, else the starting direction), negative while turning towards it, so
        # an episode costs exactly its change of deviation. Paying as it happens
        # matters: without a target the policy senses turning, but not its direction.
        "heading_drift": s.heading_drift,
        # 1 when facing the target point, 0 when facing away from it.
        "facing": (1 + math.cos(s.direction_error)) / 2 if s.command > 0 else 0.0,
        "reached": float(s.reached),
        # Stepping only pays when asked to walk, for short phases, and with the
        # other foot than last time, so the robot cannot collect it by balancing
        # on one leg or tapping one foot. When and how to step is not specified.
        "single_support": float(one_foot and s.command > 0 and s.alternating
                                and s.support_time < tolerance["support_time"]),
        # Getting up: 1 with the body upright, 0 upside down; then how high it is.
        "rise": (1 - gz) / 2,
        "raise_body": float(np.clip(s.height_share, 0, 1)),
        # The goal: upright, at full height, still, and only the feet on the floor.
        "standing": (_closeness(math.hypot(gx, gy), tolerance["upright"])
                     * _closeness(s.height_error, tolerance["height"])
                     * _closeness(s.joint_speed, tolerance["still"])
                     * float(s.on_feet and gz < 0)),
        "foot_slip": float(np.sum(s.foot_speed ** 2 * s.foot_contact)),
        "energy": s.mean_power,
        "torque": s.mean_square_torque,
        "action_change": float(change @ change),
        "joint_limit": s.joint_limit_excess,
        "fall": float(s.fallen),
    }


def weighted_reward(terms: dict[str, float], weights: dict, dt: float) -> dict[str, float]:
    """Contribution of each term. Rates are multiplied by dt; a fall and a reached point
    are paid once."""
    return {name: float(value * weights[name] * (1.0 if name in ("fall", "reached") else dt))
            for name, value in terms.items()}
