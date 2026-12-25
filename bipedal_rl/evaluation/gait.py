"""Measure walking from the simulated feet, independently of the reward.

A swing is a foot off the floor for at least MIN_SWING seconds. It counts as a
forward step if the foot lands at least MIN_STEP metres further along the robot's
heading while the other foot carried the robot, so shuffling, tapping on the spot
and hopping on both feet do not count.
"""
import numpy as np

MIN_SWING = 0.06   # s
MIN_STEP = 0.01    # m


class GaitRecorder:
    """`observe` one episode step by step, then read `result`."""

    def __init__(self, env):
        self.dt = env.dt
        self.start = env.robot.torso_pos
        self.heading = self._heading(env.robot)
        self.last_contact = np.array([True, True])
        self.lift_position = [None, None]
        self.air_time, self.stance_time = np.zeros(2), np.zeros(2)
        self.supported = np.zeros(2)   # part of the swing with the other foot down
        self.steps, self.swings = [], 0   # steps: (foot, length)
        self.slip, self.tilt, self.time = 0.0, [], 0.0
        self.positions = self._feet(env.robot)

    @staticmethod
    def _heading(robot):
        rot = robot.data.xmat[robot._torso].reshape(3, 3)
        return rot[:2, 0] / (np.hypot(*rot[:2, 0]) or 1.0)

    @staticmethod
    def _feet(robot):
        positions = np.zeros((2, 2))
        for geom, i in robot._feet.items():
            positions[i] = robot.data.geom_xpos[geom, :2]
        return positions

    def observe(self, env, info):
        contact = info.get("foot_contact")
        if contact is None:   # diverged simulation
            return
        robot, positions = env.robot, self._feet(env.robot)
        self.time += self.dt
        self.tilt.append(robot.tilt)
        self.slip += float(robot.foot_speeds() @ contact) * self.dt
        self.stance_time += contact * self.dt
        for i in range(2):
            if not contact[i]:
                if self.last_contact[i]:
                    self.lift_position[i] = self.positions[i]
                    self.air_time[i] = self.supported[i] = 0.0
                self.air_time[i] += self.dt
                self.supported[i] += self.dt * contact[1 - i]
            elif not self.last_contact[i] and self.air_time[i] >= MIN_SWING - 1e-9:
                self.swings += 1
                length = (positions[i] - self.lift_position[i]) @ self._heading(robot)
                if length >= MIN_STEP and self.supported[i] >= self.air_time[i] / 2:
                    self.steps.append((i, float(length)))
        self.last_contact, self.positions = np.array(contact), positions
        self.end, self.end_heading = robot.torso_pos, self._heading(robot)

    def result(self) -> dict:
        feet = [foot for foot, _ in self.steps]
        moved = (self.end - self.start)[:2]
        ahead, left = self.heading, np.array([-self.heading[1], self.heading[0]])
        stance = self.stance_time
        return {
            "forward_steps": len(feet), "swings": self.swings,
            "changes": sum(a != b for a, b in zip(feet, feet[1:])),
            "step_length": float(np.mean([l for _, l in self.steps])) if feet else np.nan,
            "net_forward": float(moved @ ahead), "net_left": float(moved @ left),
            "turn": float(np.degrees(np.arctan2(left @ self.end_heading, ahead @ self.end_heading))),
            "slip": self.slip, "tilt": float(np.degrees(np.mean(self.tilt))),
            "stance_difference": float(abs(stance[0] - stance[1]) / max(stance.mean(), 1e-9)),
        }


def summarize_gait(results) -> dict:
    """Averages over the episodes in which walking was asked for."""
    walking = [r for r in results if r["command"] > 0 and "forward_steps" in r]
    if not walking:
        return {}
    pairs = sum(max(r["forward_steps"] - 1, 0) for r in walking)
    seconds = sum(r["seconds"] for r in walking)
    lengths = [r["step_length"] for r in walking if r["forward_steps"]]

    def mean(key):
        return float(np.mean([r[key] for r in walking]))
    return {
        "steps_per_10s": 10 * sum(r["forward_steps"] for r in walking) / seconds,
        "swings_per_10s": 10 * sum(r["swings"] for r in walking) / seconds,
        "alternation": sum(r["changes"] for r in walking) / pairs if pairs else 0.0,
        "step_length": float(np.mean(lengths)) if lengths else 0.0,
        "walk_speed": mean("speed"),
        "speed_ratio": mean("speed") / mean("command"),
        "net_forward": mean("net_forward"),
        "sideways": float(np.mean([abs(r["net_left"]) for r in walking])),
        "turn": float(np.mean([abs(r["turn"]) for r in walking])),
        "slip": mean("slip"), "tilt": mean("tilt"),
        "stance_difference": mean("stance_difference"),
    }
