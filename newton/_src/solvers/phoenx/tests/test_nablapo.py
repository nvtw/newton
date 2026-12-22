# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Isolate NablaPO math from solver and contact approximations."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton.rl as rl
from newton._src.solvers.phoenx.rl_training import nablapo as po
from newton._src.solvers.phoenx.tests._test_helpers import require_cuda_graph_capture


@wp.kernel(enable_backward=False)
def _advance(x: wp.array2d[float], u: wp.array2d[float], reward: wp.array[float], done: wp.array[float]):
    i = wp.tid()
    reward[i] = x[i, 0] + u[i, 0] - u[i, 1]
    reset = x[i, 2] >= 2.0
    done[i] = 1.0 if reset else 0.0
    x[i, 0] = 0.0 if reset else x[i, 0] + u[i, 0]
    x[i, 1] = 0.0 if reset else u[i, 1]
    x[i, 2] = 0.0 if reset else x[i, 2] + 1.0


class _Toy:
    config = SimpleNamespace(auto_reset=True, sim_substeps=2)
    world_count, obs_dim, action_dim = 37, 3, 2

    def __init__(self):
        self.device = require_cuda_graph_capture()
        self.obs = wp.zeros((self.world_count, 3), device=self.device)
        self.reward = wp.empty(self.world_count, device=self.device)
        self.done = wp.empty_like(self.reward)

    def step(self, actions):
        wp.launch(_advance, self.world_count, inputs=[self.obs, actions, self.reward, self.done], device=self.device)
        return self.obs, self.reward, self.done


def _trainer(**kwargs):
    return po.TrainerNablaPO(
        _Toy(),
        config=po.ConfigNablaPO(
            hidden=32, horizon=4, steps=2, observation_scale=(2.0, 0.5, 0.25), gamma=0.83, **kwargs
        ),
    )


def _forward(net, x, *, policy=False):
    # Assemble full per-example Jacobians in double precision by forward propagation.
    jac = np.broadcast_to(np.eye(x.shape[1]), (len(x), x.shape[1], x.shape[1]))
    value = x.astype(np.float64)
    for i, (w, b) in enumerate(zip(net.weights, net.biases, strict=True)):
        z = value @ w.numpy() + b.numpy()
        jac = jac @ w.numpy()
        if i < 2:
            value = np.where(z > 0, z, np.expm1(z))
            jac = jac * np.exp(np.minimum(z, 0))[:, None, :]
        elif policy:
            value = np.tanh(z)
            jac = jac * (1 - value**2)[:, None, :]
        else:
            value = z
    return value, jac


def _robot(robot, device):
    settings = {"world_count": 32, "joint_mode": "reduced"}
    if robot == "ant":
        return rl.EnvAntPhoenX(rl.ConfigEnvAntPhoenX(**settings, sim_substeps=2), device=device)
    if robot == "g1_drive":
        return rl.EnvG1PhoenX(
            rl.ConfigEnvG1PhoenX(**settings, actuation_model="constraint_drive", reset_noise=0.0), device=device
        )
    if robot == "g1":
        return rl.EnvG1PhoenX(rl.ConfigEnvG1PhoenX(**settings, command=(0.8, 0.0, 0.0), reset_noise=0.0), device=device)
    return rl.EnvAnymalPhoenX(
        rl.ConfigEnvAnymalPhoenX(**settings, reward_mode="dense_command", command=(0.8, 0.0, 0.0, 0.0)), device=device
    )


class TestNablaPO(unittest.TestCase):
    def test_collection_and_transitions(self):
        tr = _trainer(noise=0.0)
        tr._collect()
        b = tr.env.world_count
        x = np.zeros((b, 3))
        for t in range(4):
            rows = slice(t * b, (t + 1) * b)
            obs = x * tr.config.observation_scale
            np.testing.assert_allclose(tr.obs.numpy()[rows], obs, atol=1e-6)
            u, _ = _forward(tr.actor, obs, policy=True)
            np.testing.assert_allclose(tr.actions.numpy()[rows], u, atol=1e-6)
            np.testing.assert_allclose(tr.rewards.numpy()[rows], x[:, 0] + u[:, 0] - u[:, 1], atol=1e-6)
            np.testing.assert_array_equal(tr.dones.numpy()[rows], float(t == 2))
            x = np.column_stack((x[:, 0] + u[:, 0], u[:, 1], x[:, 2] + 1)) if t != 2 else np.zeros_like(x)
        np.testing.assert_allclose(tr.obs.numpy()[-b:], x * tr.config.observation_scale, atol=1e-6)
        tr._launch(
            po._transitions, tr.model_x.shape, tr.obs, tr.actions, tr.rewards, tr.dones, b, tr.model_x, tr.model_y
        )
        np.testing.assert_array_equal(tr.model_x.numpy(), np.column_stack((tr.obs.numpy()[:-b], tr.actions.numpy())))
        delta = (tr.obs.numpy()[b:] - tr.obs.numpy()[:-b]) * (1 - tr.dones.numpy()[:, None])
        np.testing.assert_array_equal(tr.model_y.numpy(), np.column_stack((delta, tr.rewards.numpy())))

    def test_returns(self):
        tr = _trainer()
        rng = np.random.default_rng(4)
        b = tr.env.world_count
        values = rng.normal(size=(5, b)).astype(np.float32)
        v = wp.array(values.reshape(-1, 1), device=tr.device)
        rewards = rng.normal(size=(4, b)).astype(np.float32)
        dones = (rng.random((4, b)) < 0.3).astype(np.float32)
        tr.rewards.assign(rewards.ravel())
        tr.dones.assign(dones.ravel())
        for decay in (0.0, 0.63, 1.0):
            tr._launch(po._returns, b, v, tr.rewards, tr.dones, b, 4, 0.83, decay, tr.value_targets)
            td = rewards + 0.83 * (1 - dones) * values[1:] - values[:-1]
            expected = values[:-1].copy()
            for t in range(4):
                weight = np.ones(b)
                for k in range(t, 4):
                    expected[t] += weight * td[k]
                    weight *= 0.83 * decay * (1 - dones[k])
            np.testing.assert_allclose(tr.value_targets.numpy().reshape(4, b), expected, atol=1e-6)

    def test_clipping_and_targets(self):
        tr = _trainer(clip=2.0)
        tr.actions.fill_(0.4)
        for live in (0, 4, 5):
            g = np.zeros(tr.grad.shape, np.float32)
            g[:live, 0] = [1, 2, 3, 4, 50][:live]
            g[6:8] = [[np.nan, 1], [2, np.inf]]
            tr.grad.assign(g)
            tr.squares.zero_()
            tr._clip(tr.grad, 0, tr.grad, pooled=True)
            tr._launch(po._targets, tr.targets.shape, tr.actions, tr.grad, tr.live, tr.squares, 0.03, tr.targets)
            self.assertEqual(tr.live.numpy()[0], live)
            g[6:8] = 0
            g = np.minimum(g, 6 if live == 5 else 4)
            np.testing.assert_allclose(tr.grad.numpy(), g, atol=1e-6)
            rms = np.sqrt(np.mean(g[:live] ** 2)) if live else 1
            np.testing.assert_allclose(tr.targets.numpy(), 0.4 + 0.03 * g / rms, atol=1e-6)

    def test_window_jacobian(self):
        tr = _trainer(clip=1e6)
        tr._collect()
        b = tr.env.world_count
        obs = tr.obs.numpy()
        actions = tr.actions.numpy()
        tr.model_x.assign(np.column_stack((obs[:-b], actions)))
        done = np.random.default_rng(9).random((4, b)) < 0.25
        tr.dones.assign(done.astype(np.float32).ravel())
        _, model = _forward(tr.model, tr.model_x.numpy())
        _, policy = _forward(tr.actor, obs[:-b], policy=True)
        _, critic = _forward(tr.critic, obs[-b:])
        for bootstrap in (False, True):
            for feedback in (False, True):
                tr.bootstrap.fill_(0.83**4 if bootstrap else 0.0)
                tr._reverse(policy_feedback=feedback)
                # Inject independent action perturbations and carry them forward through resets.
                dx = np.zeros((b, 8, 3))
                expected = np.zeros((b, 8))
                for t in range(4):
                    rows = slice(t * b, (t + 1) * b)
                    du = np.broadcast_to(np.eye(8)[:, 2 * t : 2 * t + 2], (b, 8, 2)).copy()
                    if feedback:
                        du += dx @ policy[rows]
                    dy = np.concatenate((dx, du), axis=2) @ model[rows]
                    expected += 0.83**t * dy[:, :, 3]
                    dx = (dx + dy[:, :, :3]) * (~done[t])[:, None, None]
                if bootstrap:
                    expected += 0.83**4 * (dx @ critic)[:, :, 0]
                grad = expected.reshape(b, 4, 2).transpose(1, 0, 2).reshape(-1, 2)
                np.testing.assert_allclose(tr.grad.numpy(), grad, atol=3e-6, rtol=2e-5)
                np.testing.assert_allclose(
                    tr.targets.numpy(), actions + 0.03 * grad / np.sqrt(np.mean(grad**2)), atol=2e-6
                )

    def test_clipping_precedes_feedback(self):
        tr = _trainer(clip=0.8)
        tr._collect()
        b = tr.env.world_count
        obs = tr.obs.numpy()
        tr.model_x.assign(np.column_stack((obs[:-b], tr.actions.numpy())))
        tr.dones.zero_()
        tr._reverse()
        _, model = _forward(tr.model, tr.model_x.numpy())
        _, policy = _forward(tr.actor, obs[:-b], policy=True)
        _, critic = _forward(tr.critic, obs[-b:])

        def clip(g):
            lengths = np.linalg.norm(g, axis=1)
            median = np.sort(lengths)[(len(g) - 1) // 2]
            return g * np.minimum(1, (0.8 * median + 1e-8) / (lengths + 1e-8))[:, None]

        state = critic[:, :, 0] * 0.83**4
        expected = np.empty_like(tr.grad.numpy())
        for t in reversed(range(4)):
            rows = slice(t * b, (t + 1) * b)
            seed = np.column_stack((state, np.full(b, 0.83**t)))
            raw = np.einsum("bij,bj->bi", model[rows], seed)
            expected[rows] = clip(raw[:, 3:])
            state += raw[:, :3] + np.einsum("bij,bj->bi", policy[rows], expected[rows])
        np.testing.assert_allclose(tr.grad.numpy(), clip(expected), atol=3e-6, rtol=2e-5)

    def test_eager_matches_graph(self):
        eager = _trainer()
        replay = _trainer()
        graph = replay.capture()
        for iteration in range(1, 5):
            old = [p.numpy().copy() for p in replay.ema_actor.parameters()] if iteration > 1 else None
            eager.step()
            if iteration > 1:
                wp.capture_launch(graph)
                for prev, p, ema in zip(old, replay.actor.parameters(), replay.ema_actor.parameters(), strict=True):
                    np.testing.assert_allclose(ema.numpy(), 0.95 * prev + 0.05 * p.numpy(), atol=1e-7)
            self.assertEqual(replay.seed.numpy()[0], 42 + 6 * iteration)
            for name in ("obs", "actions", "rewards", "dones", "grad", "targets", "value_targets"):
                np.testing.assert_allclose(getattr(replay, name).numpy(), getattr(eager, name).numpy(), atol=2e-5)
            for a, b in zip(eager.batches, replay.batches, strict=True):
                opt_a, opt_b = eager.batches[a][0], replay.batches[b][0]
                self.assertEqual(opt_a.step_count, 2 * iteration)
                self.assertEqual(opt_b.step_count, opt_a.step_count)
                for p, q in zip(
                    (*a.parameters(), *opt_a.m, *opt_a.v), (*b.parameters(), *opt_b.m, *opt_b.v), strict=True
                ):
                    np.testing.assert_allclose(p.numpy(), q.numpy(), atol=2e-6)

    def test_reduced_reset_replay(self):
        device = require_cuda_graph_capture()
        for robot in ("g1", "anymal", "ant", "g1_drive"):
            with self.subTest(robot=robot):
                env = _robot(robot, device)
                tr = po.TrainerNablaPO(
                    env,
                    config=po.ConfigNablaPO(
                        horizon=16, steps=4, hidden=128, noise=0.2, seed=45, implicit=robot != "g1_drive"
                    ),
                )

                def replay(tr=tr):
                    tr.env.reset()
                    tr._collect()
                    if tr.adjoint is not None:
                        tr._reverse()

                replay()
                buffers = [tr.obs, tr.rewards, tr.actions]
                if tr.adjoint is not None:
                    buffers.extend((tr.grad, tr.targets))
                expected = [buf.numpy().copy() for buf in buffers]
                with wp.ScopedCapture(device=device) as capture:
                    replay()
                wp.capture_launch(capture.graph)
                for buf, ref in zip(buffers, expected, strict=True):
                    # Contact tangent matrices accumulate float32 atomic sums.
                    # Their ordering can vary over the 16 reverse steps.
                    if buf is tr.grad:
                        np.testing.assert_allclose(buf.numpy(), ref, atol=1e-4, rtol=1e-4, equal_nan=False)
                        self.assertLess(np.linalg.norm(buf.numpy() - ref), 5e-5 * np.linalg.norm(ref))
                    else:
                        np.testing.assert_allclose(buf.numpy(), ref, atol=2e-6, rtol=1e-5, equal_nan=False)

    def test_invalid_transition(self):
        """Exclude corrupt observations and rewards from both adjacent transitions."""
        tr = _trainer()
        obs = tr.env.obs.numpy()
        obs[0, 0] = np.nan
        obs[1, 1] = np.inf
        tr.env.obs.assign(obs)
        tr.step()
        for buf in (tr.obs, tr.actions, tr.rewards, tr.targets, tr.value_targets):
            self.assertTrue(np.isfinite(buf.numpy()).all())
        np.testing.assert_array_equal(tr.valid.numpy()[:3], [0, 0, 1])
        np.testing.assert_array_equal(tr.dones.numpy()[:3], [1, 1, 0])
        np.testing.assert_array_equal(tr.grad.numpy()[:2], 0)

    def test_invalid_window_boundaries(self):
        """Cut both transitions around a bad observation and isolate bad scalar outputs."""
        tr = _trainer()
        b = tr.env.world_count
        tr.invalid_obs.zero_()
        tr.invalid_obs[b : b + 1].fill_(1)
        tr.rewards.fill_(2.0)
        tr.rewards[1:2].fill_(float("inf"))
        tr.dones.zero_()
        tr.dones[2:3].fill_(float("nan"))
        tr._launch(po._validate_transitions, tr.valid.size, tr.invalid_obs, b, tr.rewards, tr.dones, tr.valid)
        valid = np.ones(tr.valid.size, dtype=bool)
        valid[[0, 1, 2, b]] = False
        np.testing.assert_array_equal(tr.valid.numpy(), valid)
        np.testing.assert_array_equal(tr.rewards.numpy(), 2 * valid)
        np.testing.assert_array_equal(tr.dones.numpy(), ~valid)

        # With all rows excluded, even nonzero targets must produce zero parameter gradients.
        tr.valid.zero_()
        tr.obs.fill_(1.0)
        tr.value_targets.fill_(3.0)
        before = [p.numpy().copy() for p in tr.critic.parameters()]
        tr._fit(tr.critic, tr.obs, tr.value_targets)
        for param, initial in zip(tr.critic.parameters(), before, strict=True):
            np.testing.assert_array_equal(param.numpy(), initial)

    def test_invalid_robot_observation(self):
        """Terminate a single invalid robot with finite outputs."""
        device = require_cuda_graph_capture()
        for name in ("Anymal", "H1", "DrLegs"):
            with self.subTest(name=name):
                config = getattr(rl, f"ConfigEnv{name}PhoenX")(world_count=2)
                env = getattr(rl, f"Env{name}PhoenX")(config, device=device)
                velocity = env.state_0.joint_qd.numpy()
                velocity[6] = np.nan
                env.state_0.joint_qd.assign(velocity)
                env.observe()
                np.testing.assert_array_equal(env.dones.numpy(), [1, 0])
                for buf in (env.obs, env.rewards, env.successes, env.forward_velocities):
                    self.assertTrue(np.isfinite(buf.numpy()).all())
                np.testing.assert_array_equal(env.successes.numpy()[0], 0)

    def test_invalid_world_replay(self):
        """Keep a failed simulation from corrupting shared networks across replays."""
        device = require_cuda_graph_capture()
        for implicit in (True, False):
            with self.subTest(implicit=implicit):
                env = _robot("anymal", device)
                tr = po.TrainerNablaPO(env, config=po.ConfigNablaPO(horizon=4, steps=2, hidden=32, implicit=implicit))
                graph = tr.capture()
                before = tr.actor.weights[0].numpy().copy()
                velocity = env.state_0.joint_qd.numpy()
                velocity[6] = np.nan
                env.state_0.joint_qd.assign(velocity)
                for replay in range(2):
                    wp.capture_launch(graph)
                    if replay == 0:
                        np.testing.assert_array_equal(tr.dones.numpy()[:2], [1, 0])
                    for buf in (env.state_0.joint_qd, tr.obs, tr.actions, tr.rewards, tr.targets, tr.value_targets):
                        self.assertTrue(np.isfinite(buf.numpy()).all())
                    for net, (optimizer, *_) in tr.batches.items():
                        for param in (*net.parameters(), *optimizer.m, *optimizer.v):
                            self.assertTrue(np.isfinite(param.numpy()).all())
                self.assertFalse(np.array_equal(before, tr.actor.weights[0].numpy()))

    def test_reset_warm_start(self):
        """Clear maximal constraint multipliers only for reset robots."""
        device = require_cuda_graph_capture()
        for name in ("Ant", "Anymal", "Humanoid", "H1", "DrLegs", "G1"):
            with self.subTest(name=name):
                kwargs = {} if name == "DrLegs" else {"joint_mode": "maximal_direct"}
                if name == "Ant":
                    kwargs.update(joint_noise=0.0, velocity_noise=0.0)
                if name == "G1":
                    kwargs.update(reset_noise=0.0)
                config = getattr(rl, f"ConfigEnv{name}PhoenX")(world_count=2, **kwargs)
                env = getattr(rl, f"Env{name}PhoenX")(config, device=device)
                world = env.solver.world
                count = world.num_joints
                self.assertGreater(count, 0)
                env.reset_done()
                with wp.ScopedCapture(device=device) as capture:
                    env.reset_done()
                direct = env.solver._direct_equality_system
                if direct is not None and direct.enabled:
                    worlds = env.model.joint_world.numpy()[direct.row_joint.numpy()]
                    cache = (
                        direct.row_limit_state,
                        direct.drive_saturated,
                        direct.accumulated_impulse,
                        direct.previous_coordinate,
                        direct.coordinate_revolutions,
                    )
                    initial = [field.numpy().copy() for field in cache]
                    for field in cache:
                        field.fill_(1)
                multipliers = world.constraints.multipliers
                multipliers.fill_(wp.vec4(0.75))
                env.dones.assign(np.array([1, 0], dtype=np.float32))
                wp.capture_launch(capture.graph)
                values = multipliers.numpy()
                np.testing.assert_array_equal(values[:, : count // 2], 0.0)
                np.testing.assert_array_equal(values[:, count // 2 : count], 0.75)
                if direct is not None and direct.enabled:
                    for field, expected in zip(cache, initial, strict=True):
                        np.testing.assert_array_equal(field.numpy()[worlds == 1], 1)
                        np.testing.assert_allclose(field.numpy()[worlds == 0], expected[worlds == 0], atol=1e-6)
                env.reset()
                np.testing.assert_array_equal(multipliers.numpy()[:, :count], 0.0)
                if direct is not None and direct.enabled:
                    for field, expected in zip(cache, initial, strict=True):
                        np.testing.assert_allclose(field.numpy(), expected, atol=1e-6)

    def test_live_body_state(self):
        """Preserve live maximal velocities during empty and partial resets."""
        device = require_cuda_graph_capture()
        for name in ("Ant", "Anymal", "Humanoid", "H1"):
            with self.subTest(name=name):
                config = getattr(rl, f"ConfigEnv{name}PhoenX")(world_count=2, joint_mode="maximal_direct")
                env = getattr(rl, f"Env{name}PhoenX")(config, device=device)
                env.reset_done()
                with wp.ScopedCapture(device=device) as capture:
                    env.reset_done()
                env.state_0.body_qd.fill_(wp.spatial_vector(0.375))
                for flag in (0, 1):
                    env.dones.assign(np.asarray([flag, 0], dtype=np.float32))
                    wp.capture_launch(capture.graph)
                    velocity = env.state_0.body_qd.numpy().reshape(2, -1)
                    np.testing.assert_array_equal(velocity[flag:], 0.375)
                    if flag:
                        self.assertFalse(np.all(velocity[0] == 0.375))

    def test_selective_reset(self):
        device = require_cuda_graph_capture()
        for robot in ("g1", "anymal", "ant", "g1_drive"):
            with self.subTest(robot=robot):
                env = _robot(robot, device)
                tr = po.TrainerNablaPO(
                    env, config=po.ConfigNablaPO(horizon=16, steps=4, hidden=128, noise=0.2, seed=45)
                )
                tr._collect()
                flags = np.arange(32, dtype=np.float32) % 2
                before = env.state_0.joint_q.numpy().reshape(32, -1).copy()
                env.dones.assign(flags)
                system = env.solver._reduced_articulation.system
                if robot in ("anymal", "g1_drive"):
                    system.joint_drive_error.fill_(0.7)
                    system.joint_drive_bound.fill_(1.0)
                    system.joint_mass_diagonal.fill_(0.5)
                    system.joint_u_matrix.fill_(wp.spatial_vector(0.25))
                with wp.ScopedCapture(device=device) as capture:
                    env.reset_done()
                wp.capture_launch(capture.graph)
                after = env.state_0.joint_q.numpy().reshape(32, -1)
                np.testing.assert_array_equal(after[::2], before[::2])
                np.testing.assert_array_equal(after[1::2, :7], env.model.joint_q.numpy().reshape(32, -1)[1::2, :7])
                matcher = env.collision_pipeline._contact_matcher
                np.testing.assert_array_equal(matcher._reset_world_mask.numpy(), np.r_[flags, 0])
                if robot in ("anymal", "g1_drive"):
                    for array, value in (
                        (system.joint_drive_error, 0.7),
                        (system.joint_drive_bound, 1.0),
                        (system.joint_mass_diagonal, 0.5),
                        (system.joint_u_matrix, 0.25),
                    ):
                        history = array.numpy().reshape(32, -1)
                        np.testing.assert_allclose(history[::2], value)
                        np.testing.assert_array_equal(history[1::2], 0.0)

    def test_minibatch_loss_and_adam(self):
        tr = po.TrainerNablaPO(_Toy(), config=po.ConfigNablaPO(horizon=4, steps=1, hidden=32))
        rng = np.random.default_rng(379)
        for net in tr.batches:
            with self.subTest(outputs=net.output_dim):
                opt, bx, by, grad = tr.batches[net]
                x = rng.normal(size=bx.shape).astype(np.float32)
                x[:, 0] = np.arange(len(x)) / len(x)
                y = rng.normal(size=by.shape).astype(np.float32) + 4.0
                params = [p.numpy().astype(np.float64) for p in net.parameters()]
                m = [np.zeros_like(p) for p in params]
                v = [np.zeros_like(p) for p in params]
                for step in (1, 2):
                    tr.seed.fill_(step)
                    tr._fit(net, wp.array(x, device=tr.device), wp.array(y, device=tr.device))
                    idx = np.rint(bx.numpy()[:, 0] * len(x)).astype(int)
                    self.assertGreater(len(np.unique(idx)), len(x) // 2)
                    np.testing.assert_array_equal(bx.numpy(), x[idx])
                    np.testing.assert_array_equal(by.numpy(), y[idx])
                    values = [x[idx]]
                    for i in (0, 2, 4):
                        z = values[-1] @ params[i] + params[i + 1]
                        if i < 4:
                            values.append(np.where(z >= 0, z, np.expm1(z)))
                        else:
                            values.append(np.tanh(z) if net is tr.actor else z)
                    g = 2 * (values[-1] - y[idx]) / y.size
                    np.testing.assert_allclose(grad.numpy(), g, atol=2e-7)
                    grads = []
                    for i in (2, 1, 0):
                        if i < 2:
                            g *= np.minimum(1.0, 1 + values[i + 1])
                        elif net is tr.actor:
                            g *= 1 - values[-1] ** 2
                        grads[:0] = [values[i].T @ g, g.sum(axis=0)]
                        g = g @ params[2 * i].T
                    norm = np.sqrt(sum(np.sum(g**2) for g in grads))
                    for j, raw in enumerate(grads):
                        g = raw / (norm + 1e-6) if norm > 1 else raw
                        m[j] = 0.9 * m[j] + 0.1 * g
                        v[j] = 0.999 * v[j] + 0.001 * g**2
                        params[j] -= opt.lr * (m[j] / (1 - 0.9**step)) / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
                        np.testing.assert_allclose(opt.m[j].numpy(), m[j], atol=1e-7)
                        np.testing.assert_allclose(opt.v[j].numpy(), v[j], atol=1e-8)
                        np.testing.assert_allclose(net.parameters()[j].numpy(), params[j], atol=3e-6)
                        np.testing.assert_array_equal(net.parameters()[j].grad.numpy(), 0)

    def test_exploration(self):
        tr = _trainer(noise=0.2)
        mean = wp.full((4096, 2), 0.3, device=tr.device)
        out = wp.empty_like(mean)
        samples = []
        for offset in (0, 1, 0):
            tr._launch(po._sample, out.shape, mean, tr.seed, offset, 0.2, out)
            samples.append(out.numpy().copy())
        np.testing.assert_array_equal(samples[0], samples[2])
        noise = np.column_stack(samples[:2]) - 0.3
        np.testing.assert_allclose(noise.mean(axis=0), 0, atol=0.015)
        np.testing.assert_allclose(noise.std(axis=0), 0.2, atol=0.01)
        np.testing.assert_allclose(np.corrcoef(noise.T), np.eye(4), atol=0.06)

    def test_linear_reward_ascent(self):
        tr = _trainer(noise=0.0)
        # Make the residual model exactly r = a0 - a1 on the positive ELU branch.
        for p in tr.model.parameters():
            p.zero_()
        for layer, weight in enumerate(tr.model.weights):
            w = weight.numpy()
            if layer == 2:
                w[:2, -1] = [1, -1]
            else:
                start = 3 if layer == 0 else 0
                w[start : start + 2, :2] = np.eye(2)
                tr.model.biases[layer].fill_(2.0)
            weight.assign(w)
        tr.obs.zero_()
        tr.actions.zero_()
        tr.dones.fill_(1.0)
        tr.model_x.zero_()
        tr._reverse()
        expected = 0.83 ** np.arange(4)[:, None] * np.array([[1, -1]])
        np.testing.assert_allclose(tr.grad.numpy(), np.repeat(expected, 37, axis=0), atol=1e-6)
        tr._fit(tr.actor, tr.obs, tr.targets)
        action = tr.act(tr.env.obs).numpy()
        self.assertTrue(np.all(action[:, 0] - action[:, 1] > 0.0))
