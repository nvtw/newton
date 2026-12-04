# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo Warp and Steel solvers for PhoenX robot benchmark comparisons."""

from __future__ import annotations

import newton
from newton._src.solvers.phoenx.solver import _estimate_rigid_contact_max_phoenx

REFERENCE_SOLVERS = ("mujoco", "steel", "steel_colored")


def make_reference_solver(
    model: newton.Model,
    solver_name: str,
    solver_iterations: int,
    *,
    njmax: int,
    nconmax: int,
    mujoco_cone: str = "pyramidal",
) -> newton.solvers.SolverBase:
    """Create a comparison solver that consumes Newton's collision contacts.

    Steel enforces joint limits like PhoenX, so both solve the same scene. The model's
    collision pipeline gets the contact capacity PhoenX sizes for itself, so every
    solver's ``model.collide`` does the same capacity-sized work.

    Args:
        model: Model to simulate.
        solver_name: One of :data:`REFERENCE_SOLVERS`.
        solver_iterations: Solver iterations per step.
        njmax: MuJoCo constraint rows per world.
        nconmax: MuJoCo contacts per world.
        mujoco_cone: MuJoCo friction cone: ``"pyramidal"`` (MuJoCo's default) or
            ``"elliptic"`` with ``impratio=100``, which suppresses the slow slip that the
            soft pyramidal friction rows allow under a standing robot.
    """
    rigid_contact_max = _estimate_rigid_contact_max_phoenx(model)
    if rigid_contact_max is not None:
        model._collision_pipeline = newton.CollisionPipeline(model, rigid_contact_max=rigid_contact_max)
    if solver_name == "mujoco":
        return newton.solvers.SolverMuJoCo(
            model,
            use_mujoco_cpu=False,
            use_mujoco_contacts=False,
            iterations=solver_iterations,
            njmax=njmax,
            nconmax=nconmax,
            ls_iterations=50,
            **({"cone": "elliptic", "impratio": 100.0} if mujoco_cone == "elliptic" else {}),
        )
    if solver_name in ("steel", "steel_colored"):
        colored = solver_name == "steel_colored"
        return newton.solvers.SolverSteel(
            model,
            solve_mode="colored" if colored else "serial",
            articulated_contact_response="propagation" if colored else "immediate",
            iterations=solver_iterations,
            enable_joint_limits=True,
        )
    raise ValueError(f"unknown solver {solver_name!r}")
