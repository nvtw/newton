# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""G1 humanoid on a flat ground plane -- benchmark scenario.

Headless, parameter-swappable clone of
``newton.examples.robot_g1.Example`` stripped of the viewer / test
hooks. The body-building code is identical to the example so the
two workloads stay comparable; only the solver / substep / iteration
parameters are exposed for sweeps.
"""

from __future__ import annotations

import warp as wp

import newton
import newton.utils
from newton import JointTargetMode
from newton._src.solvers.phoenx.benchmarks.runner import (
    SceneHandle,
    _gpu_used_bytes,
)


def build(
    num_worlds: int,
    solver_name: str,
    substeps: int,
    solver_iterations: int,
    velocity_iterations: int = 1,
    *,
    joint_mode: str = "maximal_direct",
    step_layout: str = "multi_world",
    prepare_refresh_stride: int | str = "auto",
    asset: str = "usd_with_hands",
) -> SceneHandle:
    """Build a G1-on-ground scene with ``num_worlds`` replicated
    humanoids driven by ``solver_name`` ('phoenx', 'mujoco', 'steel' or
    'steel_colored').

    ``asset`` selects the 29-DOF G1 with hands from USD (``"usd_with_hands"``) or
    the handless MJCF model the RL environments train (``"mjcf_29dof"``)."""
    mem_before = _gpu_used_bytes()

    g1 = newton.ModelBuilder()
    if solver_name == "mujoco":
        newton.solvers.SolverMuJoCo.register_custom_attributes(g1)
    g1.default_joint_cfg = newton.ModelBuilder.JointDofConfig(limit_ke=1.0e3, limit_kd=1.0e1, friction=1e-5)
    # Default (rigid) contact material: PhoenX maximal joint modes honor authored
    # shape ke/kd as a literal contact spring, reduced mode and Steel ignore them,
    # and MuJoCo maps them to solref, so authored springs would give each solver
    # a different scene.
    g1.default_shape_cfg.mu = 0.75
    # No speculative contact gap, as in the PhoenX RL environments: every solver of
    # this scene solves the same touching Newton contacts.
    g1.rigid_gap = 0.0

    asset_path = newton.utils.download_asset("unitree_g1")
    if asset == "usd_with_hands":
        g1.add_usd(
            str(asset_path / "usd_structured" / "g1_29dof_with_hand_rev_1_0.usda"),
            xform=wp.transform(wp.vec3(0, 0, 0.2)),
            collapse_fixed_joints=True,
            enable_self_collisions=False,
            hide_collision_shapes=True,
            skip_mesh_approximation=True,
        )
    elif asset == "mjcf_29dof":
        g1.add_mjcf(
            str(asset_path / "mjcf" / "g1_29dof.xml"),
            enable_self_collisions=False,
            ignore_names=("floor", "ground"),
            parse_visuals=False,
        )
        g1.joint_q[2] = 0.8
        # The MJCF carries no rotor armature; give its joints the USD asset's, as the RL
        # environment does. Without it the stiff drives of the light wrist and ankle links
        # chatter in solvers that integrate the drive stiffness explicitly.
        for dof in range(6, g1.joint_dof_count):
            g1.joint_armature[dof] = 0.01
    else:
        raise ValueError(f"unknown G1 asset {asset!r}")
    for i in range(6, g1.joint_dof_count):
        g1.joint_target_ke[i] = 500.0
        g1.joint_target_kd[i] = 10.0
        g1.joint_target_mode[i] = int(JointTargetMode.POSITION)
    g1.approximate_meshes("bounding_box")

    builder = newton.ModelBuilder()
    builder.replicate(g1, num_worlds)
    # Default (rigid) ground material and no gap, like the robot above.
    builder.rigid_gap = 0.0
    builder.add_ground_plane()

    model = builder.finalize()

    fps = 60
    frame_dt = 1.0 / fps

    # Match Dylan Turpin's benchmark worker: collision detection and one
    # solver step both run once per simulation substep. PhoenX therefore uses
    # one internal substep here and shares the same outer loop as MuJoCo.
    if solver_name == "phoenx":
        solver = newton.solvers.SolverPhoenX(
            model,
            substeps=1,
            solver_iterations=solver_iterations,
            velocity_iterations=velocity_iterations,
            step_layout=step_layout,
            prepare_refresh_stride=prepare_refresh_stride,
            joint_mode=joint_mode,
        )
        outer_steps = substeps
        call_dt = frame_dt / substeps
    elif solver_name == "mujoco":
        solver = newton.solvers.SolverMuJoCo(
            model,
            use_mujoco_cpu=False,
            # The Newton contacts every solver of this scene receives.
            use_mujoco_contacts=False,
            solver="newton",
            integrator="implicitfast",
            njmax=300,
            nconmax=150,
            cone="elliptic",
            impratio=100,
            iterations=solver_iterations,
            ls_iterations=50,
        )
        outer_steps = substeps
        call_dt = frame_dt / substeps
    elif solver_name in ("steel", "steel_colored"):
        # Same outer loop as the others: one SolverSteel step per substep.
        solver = newton.solvers.SolverSteel(
            model,
            solve_mode="colored" if solver_name == "steel_colored" else "serial",
            articulated_contact_response="propagation" if solver_name == "steel_colored" else "immediate",
            iterations=solver_iterations,
            # PhoenX enforces joint limits; Steel must solve the same scene.
            enable_joint_limits=True,
        )
        outer_steps = substeps
        call_dt = frame_dt / substeps
    else:
        raise ValueError(f"unknown solver '{solver_name}'")

    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    contacts = model.contacts()

    # Lambda-closure over mutable state box so ``simulate_one_frame``
    # can swap ``state_0`` / ``state_1`` in place across substeps.
    box = {"state_0": state_0, "state_1": state_1}

    # PhoenX keeps its articulation state between the steps of this loop, which never
    # edits the state it hands back: every step after the first continues the last.
    continuation = {"state_is_continuation": False, "state_kinematics_valid": True} if solver_name == "phoenx" else None

    def simulate_one_frame() -> None:
        for _ in range(outer_steps):
            model.collide(box["state_0"], contacts)
            box["state_0"].clear_forces()
            if continuation is None:
                solver.step(box["state_0"], box["state_1"], control, contacts, call_dt)
            else:
                solver.step(box["state_0"], box["state_1"], control, contacts, call_dt, **continuation)
                continuation["state_is_continuation"] = True
            box["state_0"], box["state_1"] = box["state_1"], box["state_0"]

    wp.synchronize_device()
    setup_bytes = max(0, _gpu_used_bytes() - mem_before)

    return SceneHandle(
        name="g1_flat",
        solver_name=solver_name,
        num_worlds=num_worlds,
        substeps=substeps,
        solver_iterations=solver_iterations,
        simulate_one_frame=simulate_one_frame,
        setup_bytes=setup_bytes,
    )
