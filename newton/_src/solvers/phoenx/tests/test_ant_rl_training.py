# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
import newton.rl as rl
from newton._src.solvers.phoenx.rl_training.ant import _make_parser, _make_trainer, ant_apply_actions_kernel
from newton._src.solvers.phoenx.tests._test_helpers import require_cuda_graph_capture


class TestAntPhoenXRL(unittest.TestCase):
    def test_ant_action_forces(self) -> None:
        """Verify every clipped torque survives sequential CPU lane execution."""
        raw = np.linspace(-2, 2, 16, dtype=np.float32).reshape(2, 8)
        actions = wp.array(raw, device="cpu")
        current = wp.empty_like(actions)
        forces = wp.full(28, 99.0, device="cpu")
        wp.launch(
            ant_apply_actions_kernel,
            dim=actions.shape,
            inputs=[actions, 10.0, 14],
            outputs=[current, forces],
            device="cpu",
        )
        np.testing.assert_array_equal(current.numpy(), raw)
        force = forces.numpy().reshape(2, 14)
        np.testing.assert_array_equal(force[:, :6], 0.0)
        np.testing.assert_allclose(force[:, 6:], 10.0 * np.clip(raw, -1, 1))

    def test_ant_mraksha_profile_matches_task_contract(self) -> None:
        device = require_cuda_graph_capture("PhoenX Ant RL tests")
        env = rl.EnvAntPhoenX(
            rl.ConfigEnvAntPhoenX(
                world_count=2,
                task_profile="mraksha",
                frame_dt=1.0 / 60.0,
                sim_substeps=2,
                joint_mode="reduced",
                torque_limit=7.5,
                max_episode_steps=900,
                min_height=0.31,
                max_height=0.0,
                ground_friction=1.0,
                joint_noise=0.0,
                velocity_noise=0.0,
                joint_damping=0.1,
                joint_armature=0.05,
                contact_gap=0.005,
                healthy_reward=0.5,
                termination_reward=-2.0,
                auto_reset=False,
            ),
            device=device,
        )

        self.assertEqual(env.obs.shape, (2, 36))
        self.assertEqual(env.solver.joint_mode, "reduced")
        np.testing.assert_allclose(env.obs.numpy()[:, 0], 0.5, rtol=0.0, atol=1.0e-6)
        expected_joint_q = np.array([0.0, np.pi / 4.0, 0.0, -np.pi / 4.0, 0.0, -np.pi / 4.0, 0.0, np.pi / 4.0])
        joint_q = env.state_0.joint_q.numpy().reshape(env.world_count, env.coord_stride)
        np.testing.assert_allclose(
            joint_q[:, 7:15], np.broadcast_to(expected_joint_q, (env.world_count, 8)), rtol=0.0, atol=1.0e-6
        )
        np.testing.assert_allclose(env.obs.numpy()[:, 10:12], 1.0, rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(env.rewards.numpy(), 1.1, rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(env.model.joint_damping.numpy()[6:14], 0.1, rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(env.model.joint_armature.numpy()[6:14], 0.05, rtol=0.0, atol=1.0e-6)
        args = _make_parser().parse_args([])
        self.assertEqual(args.joint_mode, "reduced")
        self.assertEqual(args.solver_iterations, 8)
        self.assertEqual(args.iterations, 1000)
        self.assertEqual(args.rollout_steps, 32)
        self.assertEqual(args.hidden_layers, [400, 200, 100])
        self.assertEqual(args.log_std_init, 0.0)
        self.assertEqual(args.min_upright_cos, -1.0)
        trainer = _make_trainer(args, env)
        self.assertEqual(trainer.hidden_layers, (400, 200, 100))
        self.assertEqual(trainer.config.minibatch_size, 32768)
        self.assertEqual(trainer.config.replay_ratio, 5.0)
        self.assertEqual(trainer.config.value_clip_range, 0.2)
        self.assertEqual(trainer.config.adaptive_kl_target, 0.0)
        self.assertEqual(trainer.config.manual_mlp_weight_grad_dtype, "bfloat16")
        self.assertEqual(trainer.config.manual_mlp_forward_dtype, "bfloat16")
        self.assertFalse(trainer.squash_actions)

        actions = wp.full((env.world_count, env.action_dim), 2.0, dtype=wp.float32, device=device)
        env.step(actions)
        joint_forces = env.control.joint_f.numpy().reshape(env.world_count, env.dof_stride)
        np.testing.assert_allclose(joint_forces[:, 6:14], 7.5, rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(env.current_actions.numpy(), 2.0, rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(env.obs.numpy()[:, 28:36], 2.0, rtol=0.0, atol=1.0e-6)

    def test_ant_finite_state_explosion_terminates_and_resets(self) -> None:
        device = require_cuda_graph_capture("PhoenX Ant RL tests")
        env = rl.EnvAntPhoenX(
            rl.ConfigEnvAntPhoenX(world_count=2, max_episode_steps=0, auto_reset=False),
            device=device,
        )
        qd = env.state_0.joint_qd.numpy()
        qd[0] = np.float32(env.config.max_abs_root_linear_velocity + 1.0)
        env.state_0.joint_qd.assign(qd)

        with wp.ScopedCapture(device=device) as capture:
            env.observe()
        wp.capture_launch(capture.graph)

        np.testing.assert_array_equal(env.dones.numpy(), np.array([1.0, 0.0], dtype=np.float32))
        self.assertEqual(float(env.rewards.numpy()[0]), env.config.termination_reward)

        env.reset_done()
        env.observe()
        self.assertTrue(np.isfinite(env.obs.numpy()).all())
        np.testing.assert_array_equal(env.dones.numpy(), np.zeros(2, dtype=np.float32))

    def test_implicit_ant_action_gradient(self) -> None:
        # One nominal world and central differences for every torque, both airborne
        # and at the default height where two feet touch the ground.
        device = require_cuda_graph_capture()
        env = rl.EnvAntPhoenX(
            rl.ConfigEnvAntPhoenX(world_count=34, sim_substeps=2, joint_mode="reduced"), device=device
        )
        trainer = rl.TrainerNablaPO(env, config=rl.ConfigNablaPO(horizon=1, steps=2, implicit_ant=True))
        self.assertIsNone(trainer.model)
        q = env.state_0.joint_q.numpy().reshape(34, 15)
        q[:17, 1] = 0.9
        env.state_0.joint_q.assign(q.ravel())
        newton.eval_fk(env.model, env.state_0.joint_q, env.state_0.joint_qd, env.state_0)
        wp.copy(trainer.obs[:34], env.observe())
        eps = 1.0e-3
        offsets = np.eye(8, dtype=np.float32) * eps
        actions = np.vstack([np.zeros((1, 8), dtype=np.float32), offsets, -offsets])
        trainer.actions.assign(np.tile(actions, (2, 1)))
        seed = np.zeros((34, 35), dtype=np.float32)
        seed[:, -1] = 1.0
        trainer.model_seed.assign(seed)
        _, rewards, dones = env.step(trainer.actions, recorder=trainer.adjoint)
        trainer.adjoint.backward(
            0, trainer.obs, trainer.actions, rewards, dones, trainer.model_seed, trainer.scale, trainer.model_grad
        )
        values = rewards.numpy().reshape(2, 17)
        fd = (values[:, 1:9] - values[:, 9:]) / (2.0 * eps)
        gradients = trainer.model_grad.numpy()[::17, 34:]
        np.testing.assert_allclose(gradients[0], fd[0], atol=5.0e-4)
        # The frozen-contact surrogate should closely track the descent/ascent direction.
        self.assertGreater(float(gradients[1] @ fd[1] / np.linalg.norm(gradients[1]) / np.linalg.norm(fd[1])), 0.97)
        self.assertLess(float(np.linalg.norm(gradients[1] - fd[1])), 0.25 * float(np.linalg.norm(fd[1])))

        graph = trainer.capture()
        for _ in range(2):
            wp.capture_launch(graph)
        self.assertEqual(trainer.batches[trainer.actor][0].step_count, 6)
        delta = trainer.targets.numpy() - trainer.actions.numpy()
        self.assertAlmostEqual(float(np.sqrt(np.mean(delta**2))), trainer.config.delta, places=5)

    def test_nablapo_graph_replay(self) -> None:
        device = require_cuda_graph_capture()
        env = rl.EnvAntPhoenX(
            rl.ConfigEnvAntPhoenX(world_count=32, sim_substeps=2, joint_mode="reduced", max_episode_steps=2),
            device=device,
        )
        config = rl.ConfigNablaPO(horizon=2, steps=2, hidden=32)
        trainer = rl.TrainerNablaPO(env, config=config)
        self.assertIsNone(trainer.adjoint)
        graph = trainer.capture()
        for iteration in (2, 3):
            before = [net.weights[-1].numpy().copy() for net in trainer.batches]
            previous_obs = env.obs.numpy().copy()
            wp.capture_launch(graph)
            np.testing.assert_allclose(trainer.obs.numpy()[:32], previous_obs)
            self.assertFalse(np.array_equal(previous_obs, env.obs.numpy()))
            self.assertEqual(int(trainer.seed.numpy()[0]), config.seed + iteration * 4)
            for net, weights in zip(trainer.batches, before, strict=True):
                self.assertEqual(trainer.batches[net][0].step_count, iteration * config.steps)
                self.assertFalse(np.array_equal(weights, net.weights[-1].numpy()))
            # The last step resets each world. Neither value nor state gradients cross it.
            np.testing.assert_array_equal(trainer.dones.numpy()[32:], 1.0)
            np.testing.assert_allclose(trainer.value_targets.numpy()[32:, 0], trainer.rewards.numpy()[32:])
            delta = trainer.targets.numpy() - trainer.actions.numpy()
            self.assertAlmostEqual(float(np.sqrt(np.mean(delta**2))), config.delta, places=5)

        # Include dead rows and one large outlier when computing the live median.
        grad = np.zeros(trainer.grad.shape, dtype=np.float32)
        grad[:5, 0] = [1, 2, 3, 4, 1.0e8]
        trainer.grad.assign(grad)
        trainer._clip(trainer.grad, 0, trainer.grad)
        grad[4, 0] = 3 * config.clip
        np.testing.assert_allclose(trainer.grad.numpy(), grad, atol=1.0e-6)

    def test_ant_step_is_cuda_graph_capturable(self) -> None:
        """Check that graph evaluation sees the latest action and charges its change once."""
        device = require_cuda_graph_capture("PhoenX Ant RL tests")
        env = rl.EnvAntPhoenX(
            rl.ConfigEnvAntPhoenX(
                world_count=8,
                max_episode_steps=0,
                auto_reset=False,
                forward_reward_weight=0.0,
                angular_cost_weight=0.0,
                vertical_cost_weight=0.0,
                ctrl_cost_weight=0.0,
                action_rate_cost_weight=1.0,
                healthy_reward=1.0,
            ),
            device=device,
        )
        actions = wp.zeros((env.world_count, env.action_dim), dtype=wp.float32, device=device)

        np.testing.assert_allclose(env.dones.numpy(), 0.0, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(env.obs.numpy()[:, 8], -1.0, rtol=0.0, atol=1.0e-6)
        env.step(actions)
        env.reset()
        with wp.ScopedCapture(device=device) as capture:
            env.step(actions)
        wp.capture_launch(capture.graph)

        obs = env.obs.numpy()
        rewards = env.step_rewards.numpy()
        dones = env.step_dones.numpy()
        heights = env.state_0.joint_q.numpy().reshape(env.world_count, env.coord_stride)[:, 1]
        self.assertEqual(obs.shape, (8, env.obs_dim))
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertTrue(np.all(np.isfinite(rewards)))
        np.testing.assert_allclose(dones, np.zeros(env.world_count, dtype=np.float32), atol=0.0, rtol=0.0)
        self.assertGreater(float(np.min(heights)), 0.5)

        for value, expected_reward in ((0.25, 0.5), (-0.25, -1.0), (-0.25, 1.0)):
            actions.fill_(value)
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(env.obs.numpy()[:, 26:34], value)
            np.testing.assert_array_equal(env.step_rewards.numpy(), expected_reward)


if __name__ == "__main__":
    unittest.main()
