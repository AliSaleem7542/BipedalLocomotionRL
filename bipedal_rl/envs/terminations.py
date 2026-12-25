"""Fall detection. Kept separate from the environment so it can be tested alone."""
import math

import numpy as np


def fall_reason(robot) -> str | None:
    """Why the robot counts as fallen, or None while it is still up."""
    limits = robot.cfg["fall"]
    if not (np.isfinite(robot.data.qpos).all() and np.isfinite(robot.data.qvel).all()):
        return "invalid_state"
    if robot.body_touches_floor():
        return "body_contact"
    if robot.tilt > math.radians(limits["max_tilt"]):
        return "tilt"
    if robot.torso_height < limits["min_height_fraction"] * robot.nominal_height:
        return "height"
    return None
