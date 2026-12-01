# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Anymal C PhoenX RL environment benchmark scenario.

This scenario reuses the PhoenX Anymal RL environment so scheduler sweeps
measure the same robot model, contact setup, substep cadence, and solver defaults used by
the Warp-only Anymal PPO examples. The benchmark step uses zero actions and
disables auto-reset to keep CUDA graph capture stable. MuJoCo Warp and Steel
step the environment's model through the same physics loop: one collision pass
per policy step, then ``substeps`` solver steps holding the default pose.
"""

from __future__ import annotations

from types import SimpleNamespace

import warp as wp

import newton
from newton._src.solvers.phoenx.benchmarks.runner import SceneHandle, _gpu_used_bytes
from newton._src.solvers.phoenx.benchmarks.scenarios.reference_solvers import REFERENCE_SOLVERS, make_reference_solver
from newton._src.solvers.phoenx.rl_training.anymal import ConfigEnvAnymalPhoenX, EnvAnymalPhoenX


def build(
    num_worlds: int,
    solver_name: str,
    substeps: int,
    solver_iterations: int,
    velocity_iterations: int = 1,
    *,
    step_layout: str = "multi_world",
    prepare_refresh_stride: int | str = "auto",
    joint_mode: str = "maximal_direct",
) -> SceneHandle:
    """Build the Anymal C RL training environment for scheduler benchmarks."""

    if solver_name in REFERENCE_SOLVERS:
        return _build_reference(num_worlds, solver_name, substeps, solver_iterations)
    if solver_name != "phoenx":
        raise ValueError(f"unknown solver {solver_name!r}")
    if step_layout != "multi_world":
        raise ValueError("Anymal RL benchmark currently expects step_layout='multi_world'")
    if prepare_refresh_stride != "auto":
        raise ValueError("Anymal RL benchmark currently uses the environment's auto prepare-refresh policy")

    mem_before = _gpu_used_bytes()
    env = EnvAnymalPhoenX(
        ConfigEnvAnymalPhoenX(
            world_count=int(num_worlds),
            sim_substeps=int(substeps),
            solver_iterations=int(solver_iterations),
            velocity_iterations=int(velocity_iterations),
            reward_mode="dense_command",
            command=(1.0, 0.0, 0.0, 0.0),
            auto_reset=False,
            joint_mode=joint_mode,
        ),
        device=wp.get_device(),
    )
    actions = wp.zeros((int(num_worlds), env.action_dim), dtype=wp.float32, device=env.device)
    solver = env.solver

    def simulate_one_frame() -> None:
        # Keep solver in the closure so scheduler benchmarks can extract it.
        _ = solver.world.num_worlds
        env.step(actions)

    wp.synchronize_device()
    setup_bytes = max(0, _gpu_used_bytes() - mem_before)
    return SceneHandle(
        name="anymal_rl",
        solver_name=solver_name,
        num_worlds=int(num_worlds),
        substeps=int(substeps),
        solver_iterations=int(solver_iterations),
        simulate_one_frame=simulate_one_frame,
        setup_bytes=setup_bytes,
    )


def _build_reference(num_worlds: int, solver_name: str, substeps: int, solver_iterations: int) -> SceneHandle:
    mem_before = _gpu_used_bytes()
    config = ConfigEnvAnymalPhoenX(world_count=int(num_worlds), sim_substeps=int(substeps))
    # The environment's model without its PhoenX solver.
    model = EnvAnymalPhoenX._build_model(
        SimpleNamespace(config=config, device=wp.get_device(), world_count=int(num_worlds))
    )
    solver = make_reference_solver(model, solver_name, int(solver_iterations), njmax=150, nconmax=64)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    # Zero actions hold the default joint pose.
    control.joint_target_q.assign(model.joint_q)
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    contacts = model.contacts()
    sub_dt = float(config.frame_dt) / float(substeps)
    box = {"state_0": state_0, "state_1": state_1}

    def simulate_one_frame() -> None:
        model.collide(box["state_0"], contacts)
        for _ in range(int(substeps)):
            box["state_0"].clear_forces()
            solver.step(box["state_0"], box["state_1"], control, contacts, sub_dt)
            box["state_0"], box["state_1"] = box["state_1"], box["state_0"]

    wp.synchronize_device()
    setup_bytes = max(0, _gpu_used_bytes() - mem_before)
    return SceneHandle(
        name="anymal_rl",
        solver_name=solver_name,
        num_worlds=int(num_worlds),
        substeps=int(substeps),
        solver_iterations=int(solver_iterations),
        simulate_one_frame=simulate_one_frame,
        setup_bytes=setup_bytes,
    )
