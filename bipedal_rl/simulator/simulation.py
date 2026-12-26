"""The simulated robot behind the web page. Knows nothing about the web.

Every movement comes from BipedEnv: the chosen controller reads the observation
and sets the motor targets 50 times per second, exactly as in training and
evaluation. The page can only change the commanded speed, push the robot, or
choose another controller.
"""
import math
from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from ..envs import BipedEnv
from ..envs.config import merge

MAX_COMMAND = 0.20         # m/s, the highest speed used in training
MAX_PUSH = 4.0             # N, the strongest push used in training
DIRECTIONS = {"forward": 0.0, "left": math.pi / 2, "backward": math.pi, "right": -math.pi / 2}
FALLEN_SECONDS = 2.0       # a fallen robot lies there this long before a new start


@dataclass
class Controller:
    act: Callable          # (observations, joints) -> actions, as in evaluate.py
    told_speed: bool = False   # is given the chosen speed; the others are told 0


class Simulation:
    def __init__(self, config: dict, controllers: dict[str, Controller], seed=0):
        """`config` is a run's configuration (runs.load_run). Its random pushes are
        switched off and its episodes do not end until the robot falls."""
        settings = merge(config["env"], {"push": {"force": [0.0, 0.0]}, "episode_seconds": 1e9})
        self.env = BipedEnv(config=settings, robot_config=config["robot"])
        self.robot = self.env.robot
        self.dt = self.env.dt
        self.controllers = controllers
        self.selected = next(iter(controllers))
        self.command = 0.0     # what the user asked for
        self.seed = seed
        self.episode = 0       # changes at every start, so the page can tell them apart
        self.falls = 0
        self._start()

    # -- what the user can do -----------------------------------------------
    def select(self, name: str):
        """Change the controller. It begins from the same start as the last one."""
        if name not in self.controllers:
            raise ValueError(f"unknown controller {name!r}")
        self.selected = name
        self.falls = 0
        self._start()

    def set_command(self, speed: float):
        if not 0.0 <= speed <= MAX_COMMAND:     # also refuses nan
            raise ValueError(f"speed must be between 0 and {MAX_COMMAND} m/s")
        self.command = float(speed)
        self.env.command = self._told()

    def push(self, direction: str, force: float):
        """Push the torso for 0.1 s, in a direction relative to where the robot faces."""
        if direction not in DIRECTIONS:
            raise ValueError(f"unknown direction {direction!r}")
        if not 0.0 < force <= MAX_PUSH:
            raise ValueError(f"force must be above 0 and at most {MAX_PUSH} N")
        if self.fall is None:
            angle = self.robot.heading + DIRECTIONS[direction]
            self.env.push((force * math.cos(angle), force * math.sin(angle)))

    def reset(self):
        """A new start, with new small random differences."""
        self.seed += 1
        self._start()

    # -- time ---------------------------------------------------------------
    def step(self):
        """Advance one control period (20 ms)."""
        if self.fall is not None:
            # Out of the policy's hands: the motors keep their last targets.
            self.robot.step()
            self._down += self.dt
            if self._down >= FALLEN_SECONDS or not np.isfinite(self.robot.data.qpos).all():
                self.reset()
            return
        action = self.controllers[self.selected].act(self._obs[None], self.robot.num_joints)[0]
        self._obs, _, fell, _, info = self.env.step(action)
        self.upright += self.dt
        if fell:
            self.falls += 1
            self.fall = info["fall_reason"]
            self.robot.set_push((0, 0, 0))
            if self.fall == "invalid_state":
                self.reset()

    def _told(self):
        return self.command if self.controllers[self.selected].told_speed else 0.0

    def _start(self):
        self._obs, _ = self.env.reset(seed=self.seed, options={"command": self._told()})
        self.fall = None
        self._down = 0.0
        self.upright = 0.0
        self.episode += 1

    # -- what the page draws ------------------------------------------------
    def frame(self) -> dict:
        robot, data = self.robot, self.robot.data
        poses = np.hstack([data.xpos[1:], data.xquat[1:]])
        forward, _ = robot.heading_velocity
        push = data.xfrc_applied[robot.model.body("torso").id, :2]
        return {
            "episode": self.episode,
            "time": round(robot.time, 4),
            "poses": np.round(poses, 5).tolist(),
            "policy": self.selected,
            "command": self.env.command,
            "speed": round(float(forward), 4),
            "tilt": round(math.degrees(robot.tilt), 2),
            "contact": (robot.foot_forces() > self.env.cfg["contact_threshold"]).tolist(),
            "torque": np.round(robot.torques, 4).tolist(),
            "push": np.round(push, 3).tolist(),
            "upright": round(self.upright, 2),
            "falls": self.falls,
            "fall": self.fall,
        }

    def model(self) -> dict:
        """The visible shapes, read from the same MuJoCo model that is simulated."""
        m = self.robot.model
        shapes = [{
            "body": int(m.geom_bodyid[g]) - 1,       # index into frame()["poses"]
            "type": mujoco.mjtGeom(m.geom_type[g]).name.removeprefix("mjGEOM_").lower(),
            "size": m.geom_size[g].tolist(),
            "pos": m.geom_pos[g].tolist(),
            "quat": m.geom_quat[g].tolist(),
            "color": m.geom_rgba[g, :3].tolist(),
        } for g in range(m.ngeom) if m.geom_group[g] == 1]
        torque_limits = m.actuator_forcerange[self.robot._act, 1]
        return {
            "shapes": shapes,
            "bodies": [m.body(i).name for i in range(1, m.nbody)],
            "joints": self.robot.joint_names,
            "torque_limits": torque_limits.tolist(),
            "dt": self.dt, "max_command": MAX_COMMAND, "max_push": MAX_PUSH,
        }
