"""You against the robot: who touches the ball first? Knows nothing about the web.

Two robots share one physics world and can bump into each other. The same trained
network controls both; it was not trained for this game and only knows how to walk to a
point. The user chooses the points for one robot, the ball is always the point of the other.

The rules (fixed, not learned): the first robot on its feet to kick the ball gets a point.
The ball rolls on by physics alone. Who kicked it waits until the other robot is as near to
the ball, then both race again. After a fall a robot gets a new start nearby.
"""
import math

import mujoco
import numpy as np

from ..envs import BipedEnv
from ..envs.config import merge
from ..robot.shared import two_robots
from .simulation import (
    BALL, FALLEN_SECONDS, MAX_DISTANCE, NEAR, NEAR_SPEED, STEER_SPEED, Controller, beyond, measured)

APART = 0.6                 # m between the robots at the beginning
BALL_AWAY = (0.6, 1.0)      # m from each robot to a new ball
ON_BALL = 0.1               # m; a click this near to the ball means the ball
BALL_SECONDS = 40.0         # if nobody gets it, it is put somewhere else
ROLLING = 0.0015            # m; slows the ball like short grass (on the usual floor it rolls for metres)
NEW_KICK = 1.0              # s without a touch, then the next touch is a new kick
PASS = 0.25                 # m to the side when walking around the other robot
WAIT_SECONDS = 8.0          # the longest wait after a kick
CLEAR = 0.3                 # m from the other robot and the ball to a new start


def around(goal, position, ball, other):
    """`goal`, or a point beside the `other` robot if that stands in the way to the ball."""
    way, to_other = ball - position, other - position
    distance = max(np.hypot(*way), 1e-6)
    left = np.array([-way[1], way[0]]) / distance
    ahead, beside = to_other @ way / distance, to_other @ left
    if not 0 < ahead < distance or abs(beside) >= PASS:
        return goal
    return tuple((other - left * math.copysign(PASS, beside)).tolist())


class Player:
    def __init__(self, config: dict, robot):
        self.env, self.robot = BipedEnv(config=config, robot_config=robot.cfg, robot=robot), robot
        self.speed = STEER_SPEED
        self.chasing = False        # the ball is its goal, wherever it is
        self.score = self.falls = 0

    def start(self, home, seed=None):
        self.robot.home = home
        self.obs, _ = self.env.reset(seed=seed, options={"command": 0.0, "target": None})
        self.goal = None            # (x, y), "ball", or None to stand
        self.fall, self.down, self.upright = None, 0.0, 0.0

    @property
    def position(self):
        return self.robot.torso_pos[:2]


class Match:
    def __init__(self, config: dict, controller: Controller, ball: dict, levels: dict, points=5, seed=0):
        """`levels` are walking speeds of the opponent by name, `points` are needed to win."""
        settings = merge(config["env"], {"push": {"force": [0.0, 0.0]}, "episode_seconds": 1e9})
        self.players = self.you, self.rival = [
            Player(settings, robot) for robot in two_robots(config["robot"], [ball])]
        self.rival.chasing = True
        self.act, self.levels, self.points = controller.act, levels, points
        self.model, self.data = self.you.robot.model, self.you.robot.data
        self.dt = self.you.env.dt
        self._ball_geom, self._ball = self.model.geom(BALL).id, self.data.joint(BALL)
        self.model.geom_friction[self._ball_geom, 2] = ROLLING
        roots = self.model.body_rootid[self.model.geom_bodyid]
        self._owner = np.select([roots == p.robot._torso for p in self.players], [0, 1], -1)
        self.seed, self.episode = seed, 0
        self.set_level(next(iter(levels)))
        self._begin()

    # -- what the user can do -----------------------------------------------
    def set_level(self, name: str):
        if name not in self.levels:
            raise ValueError(f"unknown level {name!r}")
        self.level, self.rival.speed = name, self.levels[name]

    def go_to(self, x: float, y: float):
        """Send your robot to a point of the floor, or to the ball if it is there."""
        point = np.array([x, y], dtype=float)
        if not np.hypot(*(point - self.you.position)) <= MAX_DISTANCE:      # also refuses nan
            raise ValueError("too far away")
        if self.over or self.you.fall:
            raise ValueError("it cannot walk now")
        self.you.chasing = False
        self.you.goal = "ball" if np.hypot(*(point - self.ball)) < ON_BALL else (float(x), float(y))

    def chase(self, on: bool):
        """The autopilot: your robot goes for the ball by itself, like the other one."""
        self.you.chasing, self.you.goal = bool(on), None

    def reset(self):
        """A new match."""
        self.seed += 1
        self._begin()

    # -- the rules ------------------------------------------------------------
    @property
    def ball(self):
        return self.data.geom_xpos[self._ball_geom, :2].copy()

    @property
    def over(self):
        return max(p.score for p in self.players) >= self.points

    def _begin(self):
        self.rng = np.random.default_rng(self.seed)
        for p in self.players:
            p.score = p.falls = 0
        self.sides = self.rng.permutation([0.5, -0.5])  # by lot: who starts on the left wins more often
        self._line_up()

    def _line_up(self):
        mujoco.mj_resetData(self.model, self.data)
        for i, (p, side) in enumerate(zip(self.players, self.sides)):
            p.start((0.0, APART * side, 0.0), seed=2 * self.seed + i)
        self.episode += 1
        self._new_ball()

    def _new_ball(self):
        """Put the ball at rest, equally far from both robots."""
        a, b = (p.position for p in self.players)
        half = np.hypot(*(b - a)) / 2
        away = max(self.rng.uniform(*BALL_AWAY), half + 0.1)
        across = np.array([a[1] - b[1], b[0] - a[0]]) / (2 * half)
        facing = sum(math.cos(p.robot.heading) * across[0] + math.sin(p.robot.heading) * across[1] for p in self.players)
        side = 1 if facing >= 0 else -1                 # rather in front of them than behind
        self._put_ball((a + b) / 2 + side * across * math.sqrt(away ** 2 - half ** 2))

    def _put_ball(self, point):
        self._ball.qpos[:] = *point, self.model.geom_size[self._ball_geom, 0], 1, 0, 0, 0
        self._ball.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self._next_ball()
        self.untouched = NEW_KICK                       # the first touch counts

    def _next_ball(self, kicker=None):
        """The race for the ball begins again, wherever it is."""
        self.ball_seconds, self.waiting = 0.0, kicker
        if self.you.goal == "ball":
            self.you.goal = None                        # you have to go for each ball yourself

    def _touched_by(self, players):
        """Count a kick, and decide how long the kicker waits."""
        kick = self.untouched >= NEW_KICK
        self.untouched = 0.0 if players else self.untouched + self.dt
        if kick and len(players) == 1:
            players[0].score += 1
            self._next_ball(kicker=players[0])
        elif self.waiting:
            other = self.rival if self.waiting is self.you else self.you
            mine, theirs = (np.hypot(*(self.ball - p.position)) for p in (self.waiting, other))
            if theirs <= mine or self.ball_seconds >= WAIT_SECONDS:
                self.waiting = None

    def _new_start(self, player):
        """On its feet again near where it fell, facing the ball."""
        others = [self.ball, *(p.position for p in self.players if p is not player)]
        spot, distance = player.position, 0.0
        while min(np.hypot(*(spot - o)) for o in others) < CLEAR:
            distance += 0.05
            angle = self.rng.uniform(-math.pi, math.pi)
            spot = player.position + distance * np.array([math.cos(angle), math.sin(angle)])
        dx, dy = self.ball - spot
        player.start((*spot, math.atan2(dy, dx)))
        if player is self.you:
            self.episode += 1                           # so that the page does not draw a jump

    # -- time ---------------------------------------------------------------
    def step(self):
        """Advance one control period (20 ms) for both robots."""
        for p in self.players:
            if p.fall and p.down >= FALLEN_SECONDS:
                self._new_start(p)
        up = [p for p in self.players if not p.fall]    # the others' motors keep their last targets
        if up:
            for p in up:
                self._instruct(p)
            actions = self.act(np.stack([p.obs for p in up]), self.you.robot.num_joints)
            for p, action in zip(up, actions):
                p.env.begin_step(action)
        touched = set()
        for _ in range(self.you.robot.substeps):
            mujoco.mj_step(self.model, self.data)
            touched = touched or self._touching()
        mujoco.mj_forward(self.model, self.data)

        for p in self.players:
            if p not in up:
                p.down += self.dt
                continue
            p.obs, _, fell, _, info = p.env.finish_step()
            p.upright += self.dt
            if p.goal not in (None, "ball") and p.env.target is None:
                p.goal = None                           # it has arrived
            if fell:
                p.fall = info["fall_reason"]
                p.falls += 1
        if not np.isfinite(self.data.qpos).all():       # diverged: line up again, keep the score
            self._line_up()
        elif not self.over:
            self.ball_seconds += self.dt
            self._touched_by([p for p in touched if not p.fall])
            if self.ball_seconds >= BALL_SECONDS:
                self._new_ball()

    def _touching(self) -> set:
        """Who touches the ball at this moment."""
        geoms = self.data.contact.geom
        owners = self._owner[geoms[(geoms == self._ball_geom).any(axis=1)]]
        return {self.players[i] for i in set(owners.ravel().tolist()) if i >= 0}

    def _instruct(self, p):
        """Tell the network where to go: the same two numbers and speed as in training."""
        for_ball = not self.over and (p.chasing or p.goal == "ball")
        goal = p.goal
        if for_ball:
            other = self.rival if p is self.you else self.you
            goal = beyond(self.ball, p.position)
            if other.fall or other.env.command == 0:    # two that both give way would block each other
                goal = around(goal, p.position, self.ball, other.position)
        if goal is None or self.over or p is self.waiting:
            p.env.target, p.env.command = None, 0.0
            return
        near = np.hypot(*(np.array(goal) - p.position)) < NEAR and not for_ball
        p.env.go_to(goal, NEAR_SPEED if near else p.speed)

    # -- what the page draws ------------------------------------------------
    def frame(self) -> dict:
        """Your robot as in Simulation.frame, and what belongs to the match."""
        you, rival = self.you, self.rival
        poses = np.round(np.hstack([self.data.xpos, self.data.xquat]), 5)
        return measured(you.env) | {
            "episode": self.episode,
            "poses": poses[1:rival.robot._torso].tolist(),          # and the ball
            "policy": None,
            "wanted": you.speed,
            "goal": None if you.goal == "ball" else you.goal,
            "chasing": you.chasing or you.goal == "ball",
            "upright": round(you.upright, 2),
            "falls": you.falls,
            "objects": True,
            "fall": you.fall,
            "getting_up": False,
            "get_ups": 0,
            "match": {
                "score": [you.score, rival.score], "points": self.points, "over": self.over,
                "level": self.level, "autopilot": you.chasing,
                "waiting": self.waiting is you,
                "rival": {"poses": poses[rival.robot._torso:].tolist(), "fall": rival.fall, "falls": rival.falls},
            },
        }
