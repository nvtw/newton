# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NablaPO with real PhoenX transitions and learned or analytical local derivatives.

Independent implementation of Lu et al., https://arxiv.org/abs/2611.39503.
By default the model predicts observation increments and reward. Its Jacobians are
evaluated along the measured trajectory, so prediction error cannot accumulate
in the forward rollout. All training state, including randomness, lives on device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import warp as wp

from .env import EnvRL, advance_seed_counter, make_seed_counter
from .networks import WarpMLP
from .optim import Adam


@dataclass(frozen=True)
class ConfigNablaPO:
    """Training settings. Delta and exploration noise use environment action units.

    Set ``implicit=True`` for frozen-contact gradients on reduced Ant,
    ANYmal or G1. The older ``implicit_ant`` switch accepts only legacy Ant.
    """

    horizon: int = 16
    hidden: int = 128
    steps: int = 8
    gamma: float = 0.99
    trace_decay: float = 0.95
    noise: float = 0.1
    delta: float = 0.03
    clip: float = 3.0
    actor_lr: float = 0.0006
    critic_lr: float = 0.0002
    model_lr: float = 0.001
    seed: int = 42
    implicit_ant: bool = False
    observation_scale: tuple[float, ...] = ()
    implicit: bool = False


@wp.kernel(enable_backward=False)
def _scale(obs: wp.array2d[float], scale: wp.array[float], out: wp.array2d[float]):
    i, j = wp.tid()
    value = obs[i, j] * scale[j]
    out[i, j] = value if wp.isfinite(value) else 0.0


@wp.kernel(enable_backward=False)
def _store_observation(obs: wp.array2d[float], scale: wp.array[float], out: wp.array2d[float], invalid: wp.array[int]):
    i, j = wp.tid()
    value = obs[i, j] * scale[j]
    if not wp.isfinite(value):
        wp.atomic_max(invalid, i, 1)
        value = 0.0
    out[i, j] = value


@wp.kernel(enable_backward=False)
def _validate_transitions(
    invalid: wp.array[int], batch: int, rewards: wp.array[float], dones: wp.array[float], valid: wp.array[bool]
):
    i = wp.tid()
    # Each interior observation belongs to two transitions. Cut both sides
    # before computing returns, differentiating the window or fitting networks.
    ok = invalid[i] == 0 and invalid[i + batch] == 0 and wp.isfinite(rewards[i]) and wp.isfinite(dones[i])
    valid[i] = ok
    if not ok:
        rewards[i] = 0.0
        dones[i] = 1.0


@wp.kernel(enable_backward=False)
def _sample(mean: wp.array2d[float], seed: wp.array[int], offset: int, noise: float, action: wp.array2d[float]):
    i, j = wp.tid()
    rng = wp.rand_init(seed[0] + offset, i * action.shape[1] + j)
    action[i, j] = mean[i, j] + noise * wp.randn(rng)


@wp.kernel(enable_backward=False)
def _transitions(
    obs: wp.array2d[float],
    actions: wp.array2d[float],
    rewards: wp.array[float],
    dones: wp.array[float],
    batch: int,
    x: wp.array2d[float],
    y: wp.array2d[float],
):
    i, j = wp.tid()
    d = obs.shape[1]
    if j < d:
        x[i, j] = obs[i, j]
        y[i, j] = (obs[i + batch, j] - obs[i, j]) * (1.0 - dones[i])
    else:
        x[i, j] = actions[i, j - d]
        if j == d:
            y[i, d] = rewards[i]


@wp.kernel(enable_backward=False)
def _returns(
    values: wp.array2d[float],
    rewards: wp.array[float],
    dones: wp.array[float],
    batch: int,
    horizon: int,
    gamma: float,
    decay: float,
    targets: wp.array2d[float],
):
    i = wp.tid()
    ret = values[horizon * batch + i, 0]
    for k in range(horizon):
        row = (horizon - 1 - k) * batch + i
        ret = rewards[row] + gamma * (1.0 - dones[row]) * ((1.0 - decay) * values[row + batch, 0] + decay * ret)
        targets[row, 0] = ret


@wp.kernel(enable_backward=False)
def _model_seed(
    costate: wp.array2d[float], done: wp.array[float], valid: wp.array[bool], discount: float, seed: wp.array2d[float]
):
    i, j = wp.tid()
    if j == costate.shape[1]:
        seed[i, j] = discount if valid[i] else 0.0
    else:
        seed[i, j] = (1.0 - done[i]) * costate[i, j]


@wp.kernel(enable_backward=False)
def _state_vjp(
    seed: wp.array2d[float], model_grad: wp.array2d[float], feedback: wp.array2d[float], costate: wp.array2d[float]
):
    i, j = wp.tid()
    # Identity term from the residual transition plus closed-loop policy feedback.
    v = seed[i, j] + model_grad[i, j] + feedback[i, j]
    costate[i, j] = v if wp.isfinite(v) else 0.0


@wp.kernel(enable_backward=False)
def _norms(
    src: wp.array2d[float],
    start: int,
    grad: wp.array2d[float],
    norms: wp.array[float],
    keys: wp.array[float],
    indices: wp.array[int],
    live: wp.array[int],
):
    i = wp.tid()
    sq = float(0.0)
    for j in range(grad.shape[1]):
        v = src[i, start + j]
        sq += v * v
    norm = wp.sqrt(sq)
    if not wp.isfinite(norm):
        norm = 0.0
    if norm > 0.0:
        wp.atomic_add(live, 0, 1)
    norms[i] = norm
    keys[i] = norm
    indices[i] = i
    for j in range(grad.shape[1]):
        grad[i, j] = src[i, start + j] if norm > 0.0 else 0.0


@wp.kernel(enable_backward=False)
def _clip_rows(
    grad: wp.array2d[float],
    norms: wp.array[float],
    keys: wp.array[float],
    live: wp.array[int],
    clip: float,
    pooled: bool,
    squares: wp.array[float],
):
    i = wp.tid()
    # Invalid rows sort to the front. Index from the end to select the lower live median.
    median = keys[grad.shape[0] - 1 - live[0] / 2]
    scale = wp.min(1.0, (clip * median + 1.0e-8) / (norms[i] + 1.0e-8))
    for j in range(grad.shape[1]):
        grad[i, j] *= scale
    if pooled:
        length = norms[i] * scale
        wp.atomic_add(squares, 0, length * length)


@wp.kernel(enable_backward=False)
def _targets(
    actions: wp.array2d[float],
    grad: wp.array2d[float],
    live: wp.array[int],
    squares: wp.array[float],
    delta: float,
    target: wp.array2d[float],
):
    i, j = wp.tid()
    rms = wp.sqrt(squares[0] / float(wp.max(1, live[0]) * actions.shape[1]) + 1.0e-16)
    target[i, j] = actions[i, j] + delta * grad[i, j] / rms


@wp.kernel(enable_backward=False)
def _minibatch(
    seed: wp.array[int],
    offset: int,
    x: wp.array2d[float],
    y: wp.array2d[float],
    valid: wp.array[bool],
    batch_valid: wp.array[bool],
    bx: wp.array2d[float],
    by: wp.array2d[float],
):
    i, j = wp.tid()
    rng = wp.rand_init(seed[0] + offset, i)
    row = wp.randi(rng, 0, y.shape[0])
    if j == 0:
        batch_valid[i] = valid[row]
    if j < bx.shape[1]:
        bx[i, j] = x[row, j]
    if j < by.shape[1]:
        by[i, j] = y[row, j]


@wp.kernel(enable_backward=False)
def _loss_grad(pred: wp.array2d[float], target: wp.array2d[float], valid: wp.array[bool], grad: wp.array2d[float]):
    i, j = wp.tid()
    if not valid[i]:
        grad[i, j] = 0.0
        return
    grad[i, j] = 2.0 * (pred[i, j] - target[i, j]) / float(target.shape[0] * target.shape[1])


class TrainerNablaPO:
    """Graph-capturable, on-policy trainer for auto-reset PhoenX environments.

    Construct after environment initialization. Call step() for one eager window
    or capture() once followed by wp.capture_launch(graph) per window.
    """

    def __init__(self, env: EnvRL, *, config: ConfigNablaPO | None = None):
        c = config if config is not None else ConfigNablaPO()
        b, d = env.world_count, env.obs_dim
        a = getattr(env, "policy_action_dim", env.action_dim)
        n = c.horizon * b
        if min(b, d, a, c.steps, c.horizon, c.hidden) < 1 or c.steps > n:
            raise ValueError("Positive dimensions and 1 <= steps <= horizon * world_count required")
        if not (0 <= c.gamma <= 1 and 0 <= c.trace_decay <= 1 and c.noise >= 0):
            raise ValueError("Invalid discount, trace or exploration settings")
        if c.observation_scale and len(c.observation_scale) != d:
            raise ValueError("Expected one scale per observation feature")
        if not all(math.isfinite(v) and v > 0 for v in (c.actor_lr, c.critic_lr, c.model_lr, c.delta, c.clip)):
            raise ValueError("Expected finite positive learning rates, delta and clip")
        if not all(math.isfinite(v) for v in (c.noise, *c.observation_scale)):
            raise ValueError("Expected finite noise and observation scales")
        if not env.config.auto_reset:
            raise ValueError("NablaPO requires auto_reset")
        self.env, self.config, self.device = env, c, env.device
        self.seed = make_seed_counter(c.seed, device=self.device)
        for name, offset in (("use_reset_seed_counter", 123), ("use_command_seed_counter", 456)):
            setter = getattr(env, name, None)
            if setter is not None:
                setter(make_seed_counter(c.seed + offset, device=self.device))

        def alloc(*shape, dtype=wp.float32):
            return wp.empty(shape, dtype=dtype, device=self.device)

        def network(inputs, outputs, seed, *, policy=False):
            return WarpMLP(
                [inputs, c.hidden, c.hidden, outputs],
                activation="elu",
                output_activation="tanh" if policy else "linear",
                gain=0.5 if policy else 1.0,
                device=self.device,
                seed=seed,
            )

        self.actor = network(d, a, c.seed, policy=True)
        self.critic = network(d, 1, c.seed + 1)
        self.adjoint = None
        self.model = None
        if c.implicit_ant or c.implicit:
            from .ant import EnvAntPhoenX  # noqa: PLC0415
            from .ant_adjoint import AntAdjoint  # noqa: PLC0415

            if any(v == 0 for v in c.observation_scale):
                raise ValueError("Implicit gradients require nonzero observation scales")
            if c.implicit_ant or isinstance(env, EnvAntPhoenX):
                self.adjoint = AntAdjoint(env, c.horizon)
            else:
                from .legged_adjoint import LeggedAdjoint  # noqa: PLC0415

                self.adjoint = LeggedAdjoint(env, c.horizon)
        else:
            self.model = network(d + a, d + 1, c.seed + 2)
        self.ema_actor = network(d, a, c.seed, policy=True)
        self.scale = wp.array(c.observation_scale or (1.0,) * d, dtype=wp.float32, device=self.device)
        self.policy_obs = alloc(b, d)
        self.obs = alloc(n + b, d)
        self.invalid_obs = alloc(n + b, dtype=wp.int32)
        self.valid = wp.ones(n, dtype=wp.bool, device=self.device)
        self.batch_valid = alloc(n // c.steps, dtype=wp.bool)
        self.actions = alloc(n, a)
        self.rewards = alloc(n)
        self.dones = alloc(n)
        if self.model is not None:
            self.model_x, self.model_y = alloc(n, d + a), alloc(n, d + 1)
        self.value_targets, self.targets = alloc(n, 1), alloc(n, a)
        self.grad = alloc(n, a)
        self.costate, self.feedback = alloc(b, d), alloc(b, d)
        self.model_seed, self.model_grad = alloc(b, d + 1), alloc(b, d + a)
        self.bootstrap = wp.full((b, 1), c.gamma**c.horizon, dtype=wp.float32, device=self.device)
        self.keys, self.indices = alloc(2 * n), alloc(2 * n, dtype=wp.int32)
        self.norms, self.live, self.squares = alloc(n), alloc(1, dtype=wp.int32), alloc(1)
        self.batches = {}
        m = n // c.steps
        for net, lr in ((self.actor, c.actor_lr), (self.critic, c.critic_lr), (self.model, c.model_lr)):
            if net is None:
                continue
            net.reserve_buffers(max(m, b))
            self.batches[net] = (
                Adam(net.parameters(), lr=lr, max_grad_norm=1.0),
                alloc(m, net.input_dim),
                alloc(m, net.output_dim),
                alloc(m, net.output_dim),
            )
        self.critic.reserve_forward_buffers(n + b)

    def _launch(self, kernel, dim, *args):
        wp.launch(kernel, dim=dim, inputs=list(args), device=self.device)

    def _fit(self, net, x, y):
        optimizer, bx, by, grad = self.batches[net]
        for k in range(self.config.steps):
            self._launch(
                _minibatch,
                (bx.shape[0], max(bx.shape[1], by.shape[1])),
                self.seed,
                self.config.horizon + k,
                x,
                y,
                self.valid,
                self.batch_valid,
                bx,
                by,
            )
            self._launch(_loss_grad, by.shape, net.forward_manual(bx), by, self.batch_valid, grad)
            net.backward_manual(grad)
            optimizer.step()

    def _clip(self, src, start, grad, *, pooled=False):
        n = grad.shape[0]
        self.live.zero_()
        self._launch(_norms, n, src, start, grad, self.norms, self.keys, self.indices, self.live)
        wp.utils.radix_sort_pairs(self.keys, self.indices, n)
        self._launch(_clip_rows, n, grad, self.norms, self.keys, self.live, self.config.clip, pooled, self.squares)

    def _reverse(self, *, policy_feedback=True):
        c, b, d = self.config, self.env.world_count, self.env.obs_dim
        self.critic.forward_manual(self.obs[-b:])
        self.critic.backward_manual(self.bootstrap, input_grad=self.costate, compute_param_grads=False)
        for t in reversed(range(c.horizon)):
            rows = slice(t * b, (t + 1) * b)
            self._launch(
                _model_seed,
                self.model_seed.shape,
                self.costate,
                self.dones[rows],
                self.valid[rows],
                c.gamma**t,
                self.model_seed,
            )
            if self.adjoint is not None:
                self.adjoint.backward(
                    t,
                    self.obs[rows],
                    self.actions[rows],
                    self.rewards[rows],
                    self.dones[rows],
                    self.model_seed,
                    self.scale,
                    self.model_grad,
                )
            else:
                self.model.forward_manual(self.model_x[rows])
                self.model.backward_manual(self.model_seed, input_grad=self.model_grad, compute_param_grads=False)
            self._clip(self.model_grad, d, self.grad[rows])
            if t:
                if policy_feedback:
                    self.actor.forward_manual(self.obs[rows])
                    self.actor.backward_manual(self.grad[rows], input_grad=self.feedback, compute_param_grads=False)
                else:
                    self.feedback.zero_()
                self._launch(
                    _state_vjp, self.costate.shape, self.model_seed, self.model_grad, self.feedback, self.costate
                )
        self.squares.zero_()
        self._clip(self.grad, 0, self.grad, pooled=True)
        self._launch(
            _targets, self.targets.shape, self.actions, self.grad, self.live, self.squares, c.delta, self.targets
        )

    def act(self, obs: wp.array, *, averaged: bool = False) -> wp.array:
        """Return deterministic actions in reusable storage for up to world_count rows."""
        if obs.shape[0] > self.env.world_count or obs.shape[1] != self.env.obs_dim:
            raise ValueError("Incompatible observation shape")
        batch = self.policy_obs[: obs.shape[0]]
        self._launch(_scale, obs.shape, obs, self.scale, batch)
        return (self.ema_actor if averaged else self.actor).forward_reuse(batch)

    def _collect(self):
        env, c = self.env, self.config
        b = env.world_count
        self.invalid_obs.zero_()
        self._launch(_store_observation, env.obs.shape, env.obs, self.scale, self.obs, self.invalid_obs)
        for t in range(c.horizon):
            rows = slice(t * b, (t + 1) * b)
            action = self.actions[rows]
            self._launch(_sample, action.shape, self.actor.forward_reuse(self.obs[rows]), self.seed, t, c.noise, action)
            if self.adjoint is None:
                obs, rewards, dones = env.step(action)
            else:
                obs, rewards, dones = env.step(action, recorder=self.adjoint, window_step=t)
            next_rows = slice((t + 1) * b, (t + 2) * b)
            self._launch(
                _store_observation, obs.shape, obs, self.scale, self.obs[next_rows], self.invalid_obs[next_rows]
            )
            wp.copy(self.rewards[rows], rewards)
            wp.copy(self.dones[rows], dones)
        self._launch(_validate_transitions, self.valid.size, self.invalid_obs, b, self.rewards, self.dones, self.valid)

    def _fit_model(self):
        if self.model is not None:
            self._launch(
                _transitions,
                self.model_x.shape,
                self.obs,
                self.actions,
                self.rewards,
                self.dones,
                self.env.world_count,
                self.model_x,
                self.model_y,
            )
            self._fit(self.model, self.model_x, self.model_y)

    def step(self) -> None:
        """Collect transitions, differentiate the window and update the actor and critic."""
        c, b = self.config, self.env.world_count
        self._collect()
        self._fit_model()
        self._launch(
            _returns,
            b,
            self.critic.forward_reuse(self.obs),
            self.rewards,
            self.dones,
            b,
            c.horizon,
            c.gamma,
            c.trace_decay,
            self.value_targets,
        )
        self._reverse()
        self._fit(self.actor, self.obs, self.targets)
        self._fit(self.critic, self.obs, self.value_targets)
        self.ema_actor.soft_update_from(self.actor, 0.05)
        advance_seed_counter(self.seed, c.horizon + c.steps)

    def capture(self) -> wp.Graph:
        """Run one real warmup update, then capture a complete training iteration."""
        if not self.device.is_cuda or not wp.is_mempool_enabled(self.device):
            raise RuntimeError("CUDA graph capture requires a CUDA device with a memory pool")
        if self.config.horizon * self.env.config.sim_substeps % 2:
            raise ValueError("Graph replay requires an even number of physics substeps per window")
        self.step()
        with wp.ScopedCapture(device=self.device) as capture:
            self.step()
        return capture.graph
