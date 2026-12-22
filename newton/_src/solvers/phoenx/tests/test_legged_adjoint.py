# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
import newton.rl as rl
from newton._src.solvers.phoenx.tests._test_helpers import require_cuda_graph_capture


class TestLeggedAdjoint(unittest.TestCase):
    def test_g1(self):
        device = require_cuda_graph_capture()
        env = rl.EnvG1PhoenX(rl.ConfigEnvG1PhoenX(world_count=25, joint_mode="reduced", reset_noise=0.0), device=device)
        self._check(env, velocity_offset=38, contact_offset=0.0)

    def test_anymal(self):
        device = require_cuda_graph_capture()
        for mode in ("dense_command", "sparse_target"):
            with self.subTest(mode=mode):
                env = rl.EnvAnymalPhoenX(
                    rl.ConfigEnvAnymalPhoenX(world_count=25, joint_mode="reduced", reward_mode=mode), device=device
                )
                self._check(env, velocity_offset=25, contact_offset=-0.1)

    def _check(self, env, velocity_offset, contact_offset):
        trainer = rl.TrainerNablaPO(env, config=rl.ConfigNablaPO(implicit=True, horizon=2, hidden=32, steps=2))
        self.assertIsNone(trainer.model)
        b, d = env.world_count, env.obs_dim
        # One nominal world plus central differences along each policy axis.
        eps = 0.002
        eye = np.eye(12, dtype=np.float32) * eps
        act = trainer.actions[:b]
        act.assign(np.vstack([np.zeros((1, 12), dtype=np.float32), eye, -eye]) + 0.01)
        for airborne in (True, False):
            env.reset()
            q = env.state_0.joint_q.numpy().reshape(b, -1)
            q[:, 2] += 0.6 if airborne else contact_offset
            env.state_0.joint_q.assign(q.ravel())
            newton.eval_fk(env.model, env.state_0.joint_q, env.state_0.joint_qd, env.state_0)
            wp.copy(trainer.obs[:b], env.observe())
            obs, rewards, dones = env.step(act, recorder=trainer.adjoint)
            self.assertEqual(int(env.contacts.rigid_contact_count.numpy()[0]) == 0, airborne)
            # Check the reward and next-state derivatives separately. Their
            # magnitudes can differ by orders of magnitude.
            for reward in (True, False):
                with self.subTest(airborne=airborne, reward=reward):
                    seed = np.zeros((b, d + 1), dtype=np.float32)
                    if reward:
                        seed[:, -1] = 1
                    else:
                        seed[:, velocity_offset : velocity_offset + 12] = np.linspace(-1, 1, 12)
                    trainer.model_seed.assign(seed)
                    trainer.adjoint.backward(
                        0, trainer.obs, act, rewards, dones, trainer.model_seed, trainer.scale, trainer.model_grad
                    )
                    scores = rewards.numpy() if reward else obs.numpy() @ seed[0, :-1]
                    fd = (scores[1:13] - scores[13:]) / (2 * eps)
                    grad = trainer.model_grad.numpy()[0, d:]
                    relative = np.linalg.norm(grad - fd) / np.linalg.norm(fd)
                    if airborne:
                        self.assertLess(relative, 0.05 if reward else 0.005)
                    else:
                        cosine = (grad @ fd) / (np.linalg.norm(fd) * np.linalg.norm(grad))
                        self.assertGreater(cosine, 0.95 if reward else 0.8)
                        self.assertLess(relative, 0.2 if reward else 0.65)
        env.reset()
        graph = trainer.capture()
        before = trainer.actor.weights[-1].numpy().copy()
        for _ in range(3):
            wp.capture_launch(graph)
        self.assertFalse(np.array_equal(before, trainer.actor.weights[-1].numpy()))
        self.assertTrue(np.isfinite(trainer.model_grad.numpy()).all())
        self.assertTrue(np.isfinite(trainer.targets.numpy()).all())
        self.assertGreater(np.linalg.norm(trainer.targets.numpy() - trainer.actions.numpy()), 0)
