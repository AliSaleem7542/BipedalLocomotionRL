"""The mirror rule is exact: the mirrored robot really behaves as the mirror image."""
import numpy as np

from bipedal_rl.envs import BipedEnv
from bipedal_rl.evaluation.mirror import mirror_actions, mirror_observations, mirrored_controller


def test_mirrored_actions_give_the_mirrored_motion():
    a, b = BipedEnv("steer"), BipedEnv("steer")
    for env, side in ((a, 1), (b, -1)):
        env.reset(seed=0, options={"command": 0.1, "target": (0.6, 0.5 * side)})
        env.robot.reset(lift=0.0, roll=0.03 * side, velocity=(0.05, 0.02 * side))
        env._contact = env._foot_contact()
        env._obs = env._observe()
    rng = np.random.default_rng(0)
    for step in range(60):
        np.testing.assert_allclose(mirror_observations(a._obs[None])[0], b._obs, atol=2e-3)
        action = rng.uniform(-0.3, 0.3, (1, 6))
        a.step(action[0])
        b.step(mirror_actions(action)[0])
    assert abs(a.robot.torso_pos[1] + b.robot.torso_pos[1]) < 1e-4


def test_mirroring_twice_changes_nothing():
    obs = np.random.default_rng(0).normal(size=(5, 32)).astype(np.float32)
    np.testing.assert_array_equal(mirror_observations(mirror_observations(obs)), obs)


def test_only_targets_clearly_to_the_right_are_mirrored():
    seen = []
    act = mirrored_controller(lambda obs, n: (seen.append(obs.copy()), np.tile(np.arange(n), (len(obs), 1)))[1])
    angles = np.radians([0, 90, 180, -20, -40, -90, -170])
    obs = np.zeros((7, 32), np.float32)
    obs[:, 30], obs[:, 31] = np.sin(angles), np.cos(angles)
    actions = act(obs, 6)
    assert [a[0] == 3 for a in actions] == [False] * 4 + [True] * 3
    assert (seen[0][4:, 30] > 0).all()
