# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure one NablaPO policy update with paired exploration noise and reset states."""

import argparse
import gc
import json

import numpy as np
import warp as wp

from .bench_legged_nablapo import _environment, _trainer


def _probe(robot, method, seed, worlds, warmup):
    cls, cfg = _environment(robot, worlds)
    env = cls(cfg, device="cuda:0")
    trainer, _, _ = _trainer(env, method, 16, seed, 0.2)
    if warmup:
        graph = trainer.capture()
        for _ in range(warmup - 1):
            wp.capture_launch(graph)

    # Branch before regression. Keep Adam history and minibatch indices fixed.
    actor = trainer.actor
    optimizer = trainer.batches[actor][0]
    state = [*actor.parameters(), *optimizer.m, *optimizer.v, optimizer._step_count]
    snapshot = [wp.clone(x) for x in state]
    counter = int(trainer.seed.numpy()[0])
    discount = trainer.config.gamma ** np.arange(trainer.config.horizon)

    def rollout(offset):
        env.reset()
        trainer.seed.fill_(counter + offset)
        trainer._collect()
        return trainer.rewards.numpy().reshape(-1, worlds).copy()

    held = rollout(100000)
    original = rollout(0)
    x = wp.clone(trainer.obs[:-worlds])
    actions = trainer.actions.numpy().copy()
    mean = actor.forward_reuse(x).numpy().copy()
    trainer._fit_model()

    targets = {"noise_only": actions}
    for bootstrap in (True, False):
        if not bootstrap:
            trainer.bootstrap.zero_()
        for feedback in (True, False):
            trainer._reverse(policy_feedback=feedback)
            key = ("critic" if bootstrap else "reward") + ("_closed" if feedback else "_open")
            targets[key] = trainer.targets.numpy().copy()
    targets["reward_centered"] = mean + (targets["reward_closed"] - actions)
    # Refuse to compare a reset that failed to restore the original rollout.
    for offset, expected in ((0, original), (100000, held)):
        np.testing.assert_allclose(rollout(offset), expected, atol=1e-6, rtol=1e-5, equal_nan=False)
        if offset == 0:
            np.testing.assert_allclose(trainer.actions.numpy(), actions, atol=1e-6, rtol=1e-5, equal_nan=False)

    def cosine(a, b):
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.clip(np.sum(a * b) / denominator, -1.0, 1.0)) if denominator else None

    reference = targets["reward_closed"] - actions
    for name, target in targets.items():
        for dst, src in zip(state, snapshot, strict=True):
            wp.copy(dst, src)
        trainer.seed.fill_(counter)
        trainer.targets.assign(target)
        trainer._fit(actor, x, trainer.targets)
        updated = actor.forward_reuse(x).numpy().copy()
        direction = target - (mean if name == "reward_centered" else actions)
        print(
            json.dumps(
                {
                    "robot": robot,
                    "method": method,
                    "seed": seed,
                    "warmup": warmup,
                    "branch": name,
                    "alignment": cosine(reference, direction),
                    "realized": cosine(reference, updated - mean),
                    "mse_change": float(np.mean((updated - target) ** 2) - np.mean((mean - target) ** 2)),
                    "same": float(np.mean(discount @ (rollout(0) - original))),
                    "held": float(np.mean(discount @ (rollout(100000) - held))),
                },
                allow_nan=False,
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--seeds", nargs="+", type=int, default=[45, 46, 47])
    parser.add_argument("--warmup", nargs="+", type=int, default=[0, 64])
    parser.add_argument("--methods", nargs="+", choices=["implicit", "learned"], default=["implicit", "learned"])
    args = parser.parse_args()
    if args.worlds < 1 or min(args.warmup) < 0:
        parser.error("Specify positive worlds and nonnegative warmup counts")
    wp.config.quiet = True
    for method in args.methods:
        for warmup in args.warmup:
            for seed in args.seeds:
                for robot in ("g1", "anymal"):
                    _probe(robot, method, seed, args.worlds, warmup)
                    gc.collect()


if __name__ == "__main__":
    main()
