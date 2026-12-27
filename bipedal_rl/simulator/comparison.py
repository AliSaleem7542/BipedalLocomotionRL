"""Several controllers side by side under the same push. Knows nothing about the web.

Each robot has a simulation of its own, so they cannot touch or disturb each other.
A round is one fair trial: every robot begins from the same start, and the same push
(same moment, force, duration and direction in the world) hits all of them.
A robot that falls stays down until the next round.
"""
import math

import numpy as np

from .simulation import DIRECTIONS, MAX_PUSH, Simulation

PUSH_AT = 1.5        # s after the start
WATCH = 5.0          # s after the push; whoever has not fallen by then stayed up


class Comparison:
    def __init__(self, config: dict, controllers: dict, speed: float, seed=0):
        """`speed` is what the controllers that listen to a speed are asked for."""
        self.sims = {}
        for name, controller in controllers.items():
            sim = Simulation(config, {name: controller})
            sim.command = speed
            self.sims[name] = sim
        self.dt = next(iter(self.sims.values())).dt
        self._push_step, self._last_step = round(PUSH_AT / self.dt), round((PUSH_AT + WATCH) / self.dt)
        self.round = 0
        self.seed = seed
        self.clear()
        self.direction, self.force = "forward", 4.0
        self._start()

    def clear(self):
        """Forget the results so far."""
        self.rounds, self.stayed_up = 0, dict.fromkeys(self.sims, 0)

    def push(self, direction: str, force: float):
        """Begin a round with this push."""
        if direction not in DIRECTIONS:
            raise ValueError(f"unknown direction {direction!r}")
        if not 0.0 < force <= MAX_PUSH:
            raise ValueError(f"force must be above 0 and at most {MAX_PUSH} N")
        self.direction, self.force = direction, float(force)
        self.reset()

    def reset(self):
        """A round with the same push from a new start."""
        self.seed += 1
        self._start()

    def _start(self):
        for name, sim in self.sims.items():
            sim.seed = self.seed
            sim.select(name)
        self.steps = 0
        self.round += 1

    @property
    def over(self):
        return self.steps >= self._last_step

    def step(self):
        """Advance one control period (20 ms); nothing moves once the round is over."""
        if self.over:
            return
        if self.steps == self._push_step:
            # Not relative to where each robot faces: the very same force for all.
            angle = DIRECTIONS[self.direction]
            for sim in self.sims.values():
                if not sim.falls:
                    sim.env.push((self.force * math.cos(angle), self.force * math.sin(angle)))
        for sim in self.sims.values():
            if not sim.falls:
                sim.step()
            elif sim.fall:                          # down: the motors keep their last targets
                sim.robot.step()
                if not np.isfinite(sim.robot.data.qpos).all():
                    sim._start()                    # diverged: still counts as a fall
        self.steps += 1
        if self.over:
            self.rounds += 1
            for name, sim in self.sims.items():
                self.stayed_up[name] += not sim.falls

    def frame(self) -> dict:
        robots = []
        for name, sim in self.sims.items():
            f = sim.frame()
            robots.append({"id": name, "fell": sim.falls > 0, "stayed_up": self.stayed_up[name]}
                          | {key: f[key] for key in ("poses", "push", "fall", "tilt")})
        return {
            "compare": {"robots": robots, "rounds": self.rounds, "over": self.over,
                        "push_in": round((self._push_step - self.steps) * self.dt, 2),
                        "direction": self.direction, "force": self.force},
            "episode": self.round,
            "time": round(self.steps * self.dt, 4),
        }
