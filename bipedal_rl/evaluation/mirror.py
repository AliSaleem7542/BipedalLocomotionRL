"""Use the robot's left-right symmetry: a policy that turns well to one side can
turn to the other in the mirror.

For a target clearly to the right, the network is shown the mirrored situation (as
if the target were to the left) and its actions for the two legs are swapped back.
Every action still comes from the network. No step or posture is prescribed. The
rule itself is not learned, so results must say when it is used.
"""
import math

import numpy as np

MIRROR_BEYOND = math.radians(30)   # to the right; nearer to straight ahead the policy acts as trained


def mirror_actions(actions):
    """Swap the legs. Positive always means flexion or outward, so no sign changes."""
    n = actions.shape[1]
    return np.concatenate([actions[:, n // 2:], actions[:, :n // 2]], axis=1)


def mirror_observations(obs):
    """The observation of the mirrored robot; layout as in envs/biped_env.py."""
    n = (obs.shape[1] - 14) // 3
    result = obs.copy()
    result[:, [2, 5, 7, 9]] *= -1               # sideways gravity and velocity, roll and yaw rates
    for start in (10, 10 + n, 10 + 2 * n):      # joint angles, joint velocities, last action
        result[:, start:start + n] = mirror_actions(obs[:, start:start + n])
    contact = 10 + 3 * n
    result[:, [contact, contact + 1]] = obs[:, [contact + 1, contact]]
    result[:, contact + 2] *= -1                # sine of the angle to the target
    return result


def mirrored_controller(controller):
    """`controller`, used in the mirror for targets more than 30 degrees to the right."""
    def act(obs, n):
        angle = np.arctan2(obs[:, -2], obs[:, -1])
        right = angle < -MIRROR_BEYOND
        shown = np.where(right[:, None], mirror_observations(obs), obs)
        actions = controller(shown, n)
        return np.where(right[:, None], mirror_actions(actions), actions)
    return act
