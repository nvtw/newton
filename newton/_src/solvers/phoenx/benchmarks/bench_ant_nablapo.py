# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure captured PPO and NablaPO time to a deterministic Ant return."""

import argparse
import json
import logging
import time
from dataclasses import replace

import warp as wp

import newton.rl as rl

from ..rl_training.ant import _make_parser, _make_trainer

_log = logging.getLogger(__name__)


@wp.kernel(enable_backward=False)
def _score(reward: wp.array[float], done: wp.array[float], alive: wp.array[float], total: wp.array[float]):
    i = wp.tid()
    total[i] += reward[i] * alive[i]
    alive[i] *= 1.0 - done[i]


def _run(method, seed, args):
    device = wp.get_device("cuda:0")
    config = rl.ConfigEnvAntPhoenX(world_count=args.worlds, sim_substeps=2, joint_mode="reduced")
    env = rl.EnvAntPhoenX(config, device=device)
    test = rl.EnvAntPhoenX(replace(config, world_count=64), device=device)
    if method != "ppo":
        trainer = rl.TrainerNablaPO(
            env,
            config=rl.ConfigNablaPO(
                horizon=args.horizon // args.windows,
                implicit_ant=method == "implicit",
                noise=0.2,
                actor_lr=0.0003,
                steps=4,
                seed=seed,
                # Scale linear, angular and joint velocities in the legacy Ant observation.
                observation_scale=(1.0,) + (0.5,) * 3 + (0.2,) * 3 + (1.0,) * 11 + (0.05,) * 8 + (1.0,) * 8,
            ),
        )
        update = trainer.step

        def policy():
            return trainer.act(test.obs, averaged=True)
    else:
        settings = _make_parser().parse_args([])
        settings.seed = seed
        settings.hidden_layers = [128, 128]
        settings.minibatch_size = min(settings.minibatch_size, args.worlds * args.horizon)
        trainer = _make_trainer(settings, env)
        buffer = rl.BufferRollout(
            num_steps=args.horizon, num_envs=args.worlds, obs_dim=env.obs_dim, action_dim=env.action_dim, device=device
        )
        trainer.reserve_buffers(buffer.num_samples)
        trainer.reserve_update_buffers(buffer)
        counter = rl.make_seed_counter(seed, device=device)

        def update():
            rl.collect_ppo_rollout_seed_counter(env, trainer, buffer, seed_counter=counter)
            trainer.update_seed_counter(buffer, seed_counter=counter, read_stats=False)

        def policy():
            return trainer.act_reuse(test.obs, seed=0, deterministic=True)[0]

    # Exclude compilation and evaluation. Warm up with equal transition counts.
    windows = args.windows if method != "ppo" else 1
    for _ in range(windows):
        update()
    with wp.ScopedCapture(device=device) as train:
        update()
    total = wp.zeros(test.world_count, dtype=float, device=device)
    alive = wp.ones_like(total)
    test.step(policy())
    with wp.ScopedCapture(device=device) as evaluate:
        _, reward, done = test.step(policy())
        wp.launch(_score, dim=test.world_count, inputs=[reward, done, alive, total], device=device)
    elapsed = 0.0
    first = None
    wp.synchronize_device(device)
    for i in range(0, args.updates + 1, args.interval):
        if i:
            start = time.perf_counter()
            for _ in range(args.interval * windows):
                wp.capture_launch(train.graph)
            wp.synchronize_device(device)
            elapsed += time.perf_counter() - start
        test.reset()
        test.dones.fill_(1.0)
        test._reset_seed.fill_(12345)
        test.reset_done()
        test.observe()
        total.zero_()
        alive.fill_(1.0)
        for _ in range(200):
            wp.capture_launch(evaluate.graph)
        score = float(total.numpy().mean())
        if first is None and score >= args.target:
            first = elapsed
        _log.info(
            "%s",
            json.dumps(
                {
                    "method": method,
                    "seed": seed,
                    "transitions": i * args.worlds * args.horizon,
                    "seconds": elapsed,
                    "score": score,
                    "first_hit": first,
                }
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--windows", type=int, default=4, help="NablaPO windows per PPO rollout")
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--target", type=float, default=250)
    parser.add_argument("--seeds", type=int, nargs="+", default=[45, 46, 47])
    parser.add_argument("--methods", choices=["ppo", "nablapo", "implicit"], nargs="+", default=["ppo", "nablapo"])
    args = parser.parse_args()
    if (
        args.worlds < 64
        or min(args.horizon, args.updates, args.interval, args.windows) < 1
        or args.updates % args.interval
        or args.horizon % args.windows
    ):
        parser.error("Use positive sizes and an update count divisible by interval")
    for seed in args.seeds:
        for method in args.methods:
            _run(method, seed, args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
