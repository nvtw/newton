# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton.rl as rl
from newton._src.solvers.phoenx.rl_training.h1 import default_h1_flash_sac_config
from newton._src.solvers.phoenx.tests._test_helpers import require_cuda_graph_capture


class TestH1PhoenXRL(unittest.TestCase):
    def test_default_flash_sac_recipe_uses_validated_rates(self) -> None:
        """Keep the validated H1 FlashSAC safe-base learning rates."""

        config = default_h1_flash_sac_config()
        self.assertEqual(config.actor_lr, 6.0e-4)
        self.assertEqual(config.critic_lr, 6.0e-4)
        self.assertEqual(config.alpha_lr, 6.0e-4)

    def test_step_and_position_targets_inside_cuda_graph(self) -> None:
        device = require_cuda_graph_capture("PhoenX H1 RL tests")
        self.assertEqual(rl.ConfigEnvH1PhoenX().alive_weight, 0.0)
        config = rl.ConfigEnvH1PhoenX(
            world_count=2,
            sim_substeps=2,
            solver_iterations=4,
            velocity_iterations=1,
            max_episode_steps=0,
            auto_reset=False,
        )
        env = rl.EnvH1PhoenX(config, device=device)
        action_row = np.linspace(-0.1, 0.1, env.action_dim, dtype=np.float32)
        actions = wp.array(np.tile(action_row, (env.world_count, 1)), dtype=wp.float32, device=device)

        env.step(actions)
        env.reset()
        with wp.ScopedCapture(device=device) as capture:
            for _ in range(50):
                env.step(actions)
        wp.capture_launch(capture.graph)

        obs = env.obs.numpy()
        rewards = env.step_rewards.numpy()
        dones = env.step_dones.numpy()
        q = env.state_0.joint_q.numpy().reshape(env.world_count, env.coord_stride)
        targets = env.control.joint_target_q.numpy().reshape(env.world_count, -1)
        expected_targets = env.default_joint_pos.numpy() + config.action_scale * action_row

        forward_velocities = env.step_forward_velocities.numpy()
        self.assertEqual(obs.shape, (env.world_count, rl.OBS_DIM_H1))
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertTrue(np.all(np.isfinite(rewards)))
        self.assertTrue(np.all(np.isfinite(q)))
        np.testing.assert_allclose(dones, 0.0, rtol=0.0, atol=0.0)
        self.assertTrue(np.all(np.isfinite(forward_velocities)))
        np.testing.assert_allclose(forward_velocities, obs[:, 0], rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(
            targets[:, 7:26], np.tile(expected_targets, (env.world_count, 1)), rtol=0.0, atol=1.0e-6
        )
        self.assertGreater(float(np.min(q[:, 2])), 0.8)
        self.assertGreaterEqual(int(np.count_nonzero(env.foot_contacts.numpy())), env.world_count)
        shape_bodies = {int(body) % env.body_stride for body in env.model.shape_body.numpy() if body >= 0}
        self.assertIn(env._left_foot_body_local, shape_bodies)
        self.assertIn(env._right_foot_body_local, shape_bodies)

        live = env.foot_contacts.numpy()[1].copy()
        env.dones.assign(np.array([1, 0], dtype=np.float32))
        env.reset_done()
        env.observe()
        np.testing.assert_array_equal(env.foot_contacts.numpy()[1], live)
        for buf in (env.foot_contacts, env.foot_air_time, env.foot_contact_time):
            np.testing.assert_array_equal(buf.numpy()[0], 0)
        env.reset()
        for buf in (env.foot_contacts, env.foot_air_time, env.foot_contact_time):
            np.testing.assert_array_equal(buf.numpy(), 0)

    def test_timeout_replay(self):
        """Count completed actions exactly once across observations and resets."""
        device = require_cuda_graph_capture()
        env = rl.EnvH1PhoenX(rl.ConfigEnvH1PhoenX(world_count=2, sim_substeps=2, max_episode_steps=2), device=device)
        actions = wp.zeros((2, env.action_dim), device=device)
        env.step(actions)
        env.reset()
        with wp.ScopedCapture(device=device) as capture:
            env.step(actions)
            env.observe()
        for expected in (0, 1, 0, 1):
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(env.step_dones.numpy(), expected)
            np.testing.assert_array_equal(env.episode_steps.numpy(), 1 - expected)

    def test_initial_observation_matches_nominal_pose(self) -> None:
        device = require_cuda_graph_capture("PhoenX H1 RL tests")
        env = rl.EnvH1PhoenX(
            rl.ConfigEnvH1PhoenX(world_count=2, max_episode_steps=0, auto_reset=False),
            device=device,
        )
        with wp.ScopedCapture(device=device) as capture:
            env.observe()
        wp.capture_launch(capture.graph)

        obs = env.obs.numpy()
        np.testing.assert_allclose(obs[:, 6:9], np.asarray([[0.0, 0.0, -1.0]] * 2), rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(obs[:, 12:31], 0.0, rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(env.dones.numpy(), 0.0, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
