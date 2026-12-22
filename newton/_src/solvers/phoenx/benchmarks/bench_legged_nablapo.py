# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare captured locomotion training at equal sample counts on reduced G1 and ANYmal.

See rl_training/NABLAPO.md for the experiment protocol. Select the JSON
lines starting with a left brace when saving output alongside Warp logs.
"""

import argparse
import gc
import itertools
import json
import math
import time
from dataclasses import replace

import numpy as np
import warp as wp

import newton
import newton.rl as rl

from ..constraints.contact_container import ContactContainer, cc_get_normal_lambda
from ..rl_training.nablapo import _scale


@wp.kernel(enable_backward=False)
def _measure(
    q: wp.array[float],
    stride: int,
    reward: wp.array[float],
    done: wp.array[float],
    alive: wp.array[float],
    metrics: wp.array2d[float],
):
    i = wp.tid()
    if alive[i] > 0.0:
        metrics[i, 0] += reward[i]
        if done[i] > 0.5:
            alive[i] = 0.0
        else:
            metrics[i, 1] = q[i * stride]
            metrics[i, 2] = q[i * stride + 1]


def _environment(robot, worlds):
    if robot == "g1":
        return rl.EnvG1PhoenX, rl.ConfigEnvG1PhoenX(
            world_count=worlds, joint_mode="reduced", command=(0.8, 0.0, 0.0), max_episode_steps=250
        )
    return rl.EnvAnymalPhoenX, rl.ConfigEnvAnymalPhoenX(
        world_count=worlds,
        joint_mode="reduced",
        command=(0.8, 0.0, 0.0, 0.0),
        reward_mode="dense_command",
        max_episode_steps=250,
    )


def _trainer(env, method, horizon, seed, noise):
    b, d = env.world_count, env.obs_dim
    a = getattr(env, "policy_action_dim", env.action_dim)
    device = env.device
    scale = np.ones(d, dtype=np.float32)
    if isinstance(env, rl.EnvAnymalPhoenX):
        scale[3:6] = 0.25
        scale[25:37] = 0.05
    if method != "ppo":
        trainer = rl.TrainerNablaPO(
            env,
            config=rl.ConfigNablaPO(
                horizon=horizon,
                hidden=128,
                steps=4,
                seed=seed,
                noise=noise,
                actor_lr=0.0003,
                implicit=method in ("implicit", "reward_only"),
                observation_scale=tuple(scale),
            ),
        )
        if method == "reward_only":
            # Keep critic fitting and all other work identical, but cut the
            # terminal value derivative from the actor's reverse pass.
            trainer.bootstrap.zero_()
        return trainer, trainer.step, lambda obs: trainer.act(obs, averaged=True)

    # Feed the same velocity scales to PPO without modifying simulator state.
    counter = rl.make_seed_counter(seed, device=device)
    if isinstance(env, rl.EnvG1PhoenX):
        env.use_reset_seed_counter(rl.make_seed_counter(seed + 123, device=device))
    multipliers = wp.array(scale, device=device)
    scaled = wp.empty_like(env.obs)

    def prepare(obs):
        result = scaled[: obs.shape[0]]
        wp.launch(_scale, dim=obs.shape, inputs=[obs, multipliers, result], device=device)
        return result

    class ScaledEnv:
        def __getattr__(self, key):
            return getattr(env, key)

        def observe(self):
            return prepare(env.observe())

        def step(self, actions):
            obs, rewards, dones = env.step(actions)
            return prepare(obs), rewards, dones

    proxy = ScaledEnv()
    trainer = rl.TrainerPPO(
        obs_dim=d,
        action_dim=a,
        hidden_layers=(128, 128),
        activation="elu",
        seed=seed,
        device=device,
        log_std_init=math.log(noise),
        squash_actions=False,
        config=rl.ConfigPPO(
            manual_actor_backward=True,
            manual_critic_backward=True,
            train_epochs=4,
            minibatch_size=min(4096, 16 * b),
            replay_ratio=4.0,
            max_grad_norm=1.0,
        ),
    )
    buffer = rl.BufferRollout(num_steps=16, num_envs=b, obs_dim=d, action_dim=a, device=device)
    trainer.reserve_buffers(buffer.num_samples)
    trainer.reserve_update_buffers(buffer)

    def update():
        rl.collect_ppo_rollout_seed_counter(proxy, trainer, buffer, seed_counter=counter)
        trainer.update_seed_counter(buffer, seed_counter=counter, read_stats=False)

    def policy(obs):
        return trainer.act_reuse(prepare(obs), seed=0, deterministic=True)[0]

    return trainer, update, policy


def _run(args, robot, method, horizon, seed):
    device = wp.get_device("cuda:0")
    cls, cfg = _environment(robot, args.worlds)
    env = cls(cfg, device=device)
    test = cls(replace(cfg, world_count=32), device=device)
    trainer, update, policy = _trainer(env, method, horizon, seed, args.noise)
    # Paired launches restore the state-buffer order even at horizon one.
    repeats = 2 if horizon * cfg.sim_substeps % 2 else 1
    for _ in range(16 // horizon):
        update()
    with wp.ScopedCapture(device=device) as train:
        for _ in range(repeats):
            update()
    alive = wp.ones(test.world_count, dtype=float, device=device)
    metrics = wp.zeros((test.world_count, 3), dtype=float, device=device)

    def evaluate():
        for _ in range(2):
            _, reward, done = test.step(policy(test.obs))
            wp.launch(
                _measure,
                dim=test.world_count,
                inputs=[test.state_0.joint_q, test.coord_stride, reward, done, alive, metrics],
                device=device,
            )

    evaluate()
    with wp.ScopedCapture(device=device) as evaluation:
        evaluate()
    initial = test.model.joint_q.numpy().reshape(test.world_count, -1).copy()
    # Fixed, slightly perturbed joint poses for every method and seed.
    initial[:, 7:] += np.random.default_rng(1357).uniform(-0.03, 0.03, initial[:, 7:].shape)
    elapsed = 0.0
    for i in range(0, args.updates + 1, args.interval):
        if i:
            wp.synchronize_device(device)
            start = time.perf_counter()
            for _ in range(args.interval * 16 // (horizon * repeats)):
                wp.capture_launch(train.graph)
            wp.synchronize_device(device)
            elapsed += time.perf_counter() - start
        test.reset()
        test.state_0.joint_q.assign(initial.ravel())
        newton.eval_fk(test.model, test.state_0.joint_q, test.state_0.joint_qd, test.state_0)
        test.observe()
        metrics.zero_()
        alive.fill_(1.0)
        for _ in range(64):
            wp.capture_launch(evaluation.graph)
        result = metrics.numpy()
        # ANYmal starts facing +Y and G1 faces +X.
        forward = 1 if robot == "g1" else 2
        velocity = (result[:, 1:] - initial[:, :2]) / (128 * cfg.frame_dt)
        row = {
            "robot": robot,
            "method": method,
            "horizon": horizon,
            "seed": seed,
            "worlds": args.worlds,
            "noise": args.noise,
            "samples": i * 16 * args.worlds,
            "seconds": elapsed,
            "score": float(result[:, 0].mean()),
            "survival": float(alive.numpy().mean()),
            "speed": float(velocity[:, forward - 1].mean()),
            "drift": float(np.abs(velocity[:, 2 - forward]).mean()),
        }
        row["walk"] = row["speed"] >= 0.4 and row["survival"] >= 0.8 and row["drift"] <= 0.3
        if method != "ppo":
            # This is the first action VJP of the most recent training
            # window. The trainer clips it into a separate array.
            grad = trainer.model_grad.numpy()[:, env.obs_dim :]
            row.update(grad_rms=float(np.sqrt(np.mean(grad**2))), grad_max=float(np.abs(grad).max()))
        print(json.dumps(row, allow_nan=False), flush=True)

    if args.probe and method != "ppo":
        _probe(cfg, cls, trainer, seed, robot, method, horizon)


@wp.kernel(enable_backward=False)
def _loaded_links(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    contact: ContactContainer,
    p0: wp.array[wp.vec3],
    p1: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    links: wp.array[int],
):
    c = wp.tid()
    if c >= count[0] or cc_get_normal_lambda(contact, c) <= 1.0e-5:
        return
    body = shape_body[shape1[c]]
    point = p1[c]
    if body < 0:
        body = shape_body[shape0[c]]
        point = p0[c]
    if body >= 0:
        offset = point - wp.transform_point(body_q[body], com[body])
        twist = body_qd[body]
        vel = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), offset)
        # All support surfaces in the benchmark are horizontal planes.
        wp.atomic_max(links, body, 2 if vel[0] * vel[0] + vel[1] * vel[1] > 0.01 else 1)


def _probe(cfg, cls, trainer, seed, robot, method, horizon):
    """Verify open-loop reward derivatives on a noisy post-training rollout.

    Each group follows the same policy actions until its assigned frame.
    At that frame perturb one action per replica. Subsequent actions stay
    fixed to isolate physics and reward errors from policy feedback.
    """
    from ..rl_training.legged_adjoint import LeggedAdjoint  # noqa: PLC0415

    device = trainer.device
    frames = 40
    actions = trainer.actions.shape[1]
    group = 2 * actions + 1
    b = frames * group
    settings = replace(cfg, world_count=b, reset_noise=0.0) if robot == "g1" else replace(cfg, world_count=b)
    env = cls(settings, device=device)
    d = env.obs_dim
    tape = LeggedAdjoint(env, frames)
    observations = wp.empty((frames * b, d), device=device)
    controls = wp.empty((frames * b, actions), device=device)
    rewards = wp.empty(frames * b, device=device)
    dones = wp.empty_like(rewards)
    links = wp.zeros(env.model.body_count, dtype=int, device=device)
    rng = np.random.default_rng(seed + 300)
    eps = 0.002
    eye = np.eye(actions, dtype=np.float32) * eps
    perturbation = np.vstack([np.zeros((1, actions), dtype=np.float32), eye, -eye])
    phases = []
    previous = set()
    for t in range(frames):
        rows = slice(t * b, (t + 1) * b)
        wp.launch(_scale, dim=env.obs.shape, inputs=[env.obs, trainer.scale, observations[rows]], device=device)
        nominal = trainer.act(env.obs[:1]).numpy()[0] + rng.normal(0, trainer.config.noise, actions)
        batch = np.tile(nominal.astype(np.float32), (b, 1))
        batch[t * group : (t + 1) * group] += perturbation
        controls[rows].assign(batch)
        _, reward, done = env.step(controls[rows], recorder=tape, window_step=t)
        wp.copy(rewards[rows], reward)
        wp.copy(dones[rows], done)
        links.zero_()
        contacts = env.contacts
        newton.eval_rigid_contact_kinematics(
            env.model, env.state_0, contacts, out_point0_world=tape.p0, out_point1_world=tape.p1
        )
        wp.launch(
            _loaded_links,
            dim=contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                env.model.shape_body,
                env.solver.world._contact_container,
                tape.p0,
                tape.p1,
                env.state_0.body_q,
                env.state_0.body_qd,
                env.model.body_com,
                links,
            ],
            device=device,
        )
        flags = links.numpy()[: env.body_stride]
        loaded = set(np.flatnonzero(flags))
        phases.append(
            {
                "touchdown": bool(loaded - previous) and t > 0,
                "liftoff": bool(previous - loaded),
                "slip": bool((flags == 2).any()),
            }
        )
        previous = loaded

    # Reject frames where replica states drifted before the perturbation.
    observed = observations.numpy()
    inputs = np.hstack((observed, controls.numpy())) if method == "learned" else None
    states = observed.reshape(frames, frames, group, d)
    costs = rewards.numpy().reshape(frames, frames, group)
    ended = dones.numpy().reshape(frames, frames, group)
    out = wp.empty((b, d + actions), device=device)
    scale = trainer.scale
    cotangent = wp.empty((b, d + 1), device=device)
    # On a learned-policy trajectory also check the analytical derivative
    # against exactly the same states, actions and central differences.
    estimators = ("implicit", "learned") if method == "learned" else ("implicit",)
    if inputs is not None:
        inputs = wp.array(inputs, device=device)
    for estimator, length in itertools.product(estimators, (1, 4, 16)):
        # Group t has a single perturbation at frame t. Backpropagate only
        # its assigned interval and sample its nominal row's action VJP.
        state = np.zeros((frames, group, d + 1), dtype=np.float32)
        for step in reversed(range(frames)):
            active = np.arange(frames)
            active = (active <= step) & (step < active + length)
            state[~active] = 0
            state[active, :, -1] = 1.0
            cotangent.assign(state.reshape(b, d + 1))
            rows = slice(step * b, (step + 1) * b)
            if estimator == "implicit":
                tape.backward(
                    step, observations[rows], controls[rows], rewards[rows], dones[rows], cotangent, scale, out
                )
            else:
                trainer.model.forward_manual(inputs[rows])
                trainer.model.backward_manual(cotangent, input_grad=out, compute_param_grads=False)
            grad = out.numpy().reshape(frames, group, d + actions)
            state[:, :, :d] += grad[:, :, :d]
            if step + length > frames or ended[step : step + length, step].any():
                continue
            before = states[step, step]
            if np.max(np.abs(before - before[:1])) > 1.0e-5:
                continue
            values = costs[step : step + length, step].sum(axis=0)
            fd = (values[1 : actions + 1] - values[actions + 1 :]) / (2 * eps)
            g = grad[step, 0, d:]
            norm = float(np.linalg.norm(g) * np.linalg.norm(fd))
            if norm > 0 and np.isfinite(norm):
                print(
                    json.dumps(
                        dict(
                            probe=robot,
                            estimator=estimator,
                            method=method,
                            horizon=horizon,
                            seed=seed,
                            frame=step,
                            length=length,
                            cosine=float(g @ fd / norm),
                            relative=float(np.linalg.norm(g - fd) / np.linalg.norm(fd)),
                            **phases[step],
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", nargs="+", choices=["g1", "anymal"], default=["g1", "anymal"])
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["ppo", "learned", "implicit", "reward_only"],
        default=["ppo", "learned", "implicit"],
    )
    parser.add_argument("--horizons", nargs="+", type=int, choices=[1, 2, 4, 8, 16], default=[1, 2, 4, 8, 16])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--interval", type=int, default=16)
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--probe", action="store_true", help="Check post-training open-loop gradients outside timing")
    args = parser.parse_args()
    if args.worlds < 32 or args.updates <= 0 or args.interval <= 0 or args.updates % args.interval or args.noise <= 0:
        parser.error("Use at least 32 worlds, positive noise and an update count divisible by interval")
    wp.config.quiet = True
    for seed in args.seeds:
        for robot in args.robots:
            for method in args.methods:
                for horizon in [16] if method == "ppo" else args.horizons:
                    _run(args, robot, method, horizon, seed)
                    gc.collect()


if __name__ == "__main__":
    main()
