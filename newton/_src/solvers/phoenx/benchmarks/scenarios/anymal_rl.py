# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Anymal C PhoenX RL environment benchmark scenario.

The scenario steps the model of the PhoenX Anymal RL environment (robot, joint
drives, substep cadence) holding the default pose with zero actions. Every solver
runs the same physics loop: one collision pass per policy step, then ``substeps``
solver steps. The environment's observation and reward kernels are left out so
the timing compares physics only.

For the comparison every solver gets the same contact problem: no speculative
contact gap and the default (rigid) shape material. The environment authors contact
springs that PhoenX's maximal joint modes honor as springs, reduced mode and Steel
ignore, and MuJoCo maps to ``solref``, so with them each solver would solve a
different scene.
"""

from __future__ import annotations

from types import SimpleNamespace

import warp as wp

import newton
from newton._src.solvers.phoenx.benchmarks.quality import make_robot_validate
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
    mujoco_cone: str = "pyramidal",
) -> SceneHandle:
    """Build the Anymal C RL environment's model for ``solver_name``."""
    if solver_name != "phoenx" and solver_name not in REFERENCE_SOLVERS:
        raise ValueError(f"unknown solver {solver_name!r}")

    mem_before = _gpu_used_bytes()
    config = ConfigEnvAnymalPhoenX(world_count=int(num_worlds), sim_substeps=int(substeps))
    model = EnvAnymalPhoenX._build_model(
        SimpleNamespace(config=config, device=wp.get_device(), world_count=int(num_worlds))
    )
    default_shape = newton.ModelBuilder.ShapeConfig()
    model.shape_gap.fill_(0.0)
    model.shape_material_ke.fill_(default_shape.ke)
    model.shape_material_kd.fill_(default_shape.kd)
    model.shape_material_kf.fill_(default_shape.kf)

    if solver_name == "phoenx":
        # The environment's solver configuration.
        solver = newton.solvers.SolverPhoenX(
            model,
            substeps=1,
            solver_iterations=int(solver_iterations),
            velocity_iterations=int(velocity_iterations),
            step_layout=step_layout,
            prepare_refresh_stride=prepare_refresh_stride,
            joint_mode=joint_mode,
        )
    else:
        solver = make_reference_solver(
            model, solver_name, int(solver_iterations), njmax=150, nconmax=64, mujoco_cone=mujoco_cone
        )
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    # Zero actions hold the default joint pose.
    control.joint_target_q.assign(model.joint_q)
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    contacts = model.contacts()
    sub_dt = float(config.frame_dt) / float(substeps)
    box = {"state_0": state_0, "state_1": state_1}
    phoenx = solver_name == "phoenx"

    def simulate_one_frame() -> None:
        model.collide(box["state_0"], contacts)
        for sub in range(int(substeps)):
            box["state_0"].clear_forces()
            if phoenx:
                # As in EnvAnymalPhoenX.step: the contact set is fixed within the frame.
                solver.reuse_partition = sub > 0
                solver.step(
                    box["state_0"],
                    box["state_1"],
                    control,
                    contacts,
                    sub_dt,
                    state_is_continuation=sub > 0,
                    state_kinematics_valid=True,
                )
            else:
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
        validate=make_robot_validate(model, lambda: box["state_0"], fall_height=0.3),
        setup_bytes=setup_bytes,
    )
