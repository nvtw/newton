# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo Warp and Steel solvers for PhoenX robot benchmark comparisons."""

from __future__ import annotations

import newton

REFERENCE_SOLVERS = ("mujoco", "steel", "steel_colored")


def make_reference_solver(
    model: newton.Model, solver_name: str, solver_iterations: int, *, njmax: int, nconmax: int
) -> newton.solvers.SolverBase:
    """Create a comparison solver that consumes Newton's collision contacts.

    Steel enforces joint limits like PhoenX, so both solve the same scene.

    Args:
        model: Model to simulate.
        solver_name: One of :data:`REFERENCE_SOLVERS`.
        solver_iterations: Solver iterations per step.
        njmax: MuJoCo constraint rows per world.
        nconmax: MuJoCo contacts per world.
    """
    if solver_name == "mujoco":
        return newton.solvers.SolverMuJoCo(
            model,
            use_mujoco_cpu=False,
            use_mujoco_contacts=False,
            iterations=solver_iterations,
            ls_iterations=50,
            njmax=njmax,
            nconmax=nconmax,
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
