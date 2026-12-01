# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""PhoenX mimic joints and MuJoCo joint equalities in reduced and maximal coordinates."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import mujoco

_FPS = 60
_FRAMES = 150
_SETTLED = 60
_INERTIA = ((1.0e-4, 0.0, 0.0), (0.0, 1.0e-4, 0.0), (0.0, 0.0, 1.0e-4))
_MODES = ("reduced", "maximal_direct", "maximal_pgs")
# Largest coupling error [rad] under the fingers' gravity load. Reduced trees apply the rows through
# the exact articulated-body factor; maximal joints estimate the mechanism's mobility per row.
_ANGLE_TOLERANCE = {"reduced": 1.0e-3, "maximal_direct": 2.0e-2, "maximal_pgs": 2.0e-2}


def _build_gripper(coupling: str, *, prismatic: bool = False) -> tuple[newton.Model, int, int]:
    """Build a fixed palm with a driven leader finger and an undriven follower finger under gravity.

    Each finger's center of mass sits 4 cm beyond its joint, so gravity loads the coupling.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    if coupling == "equality":
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    no_collision = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False)
    palm = builder.add_link(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), mass=1.0, inertia=_INERTIA)
    builder.add_shape_box(palm, hx=0.06, hy=0.02, hz=0.02, cfg=no_collision)
    joints = [builder.add_joint_fixed(parent=-1, child=palm, parent_xform=wp.transform((0.0, 0.0, 1.0)))]
    for side in (1.0, -1.0):
        x = side * 0.05
        finger = builder.add_link(
            xform=wp.transform((x + side * 0.04, 0.0, 1.0), wp.quat_identity()), mass=0.1, inertia=_INERTIA
        )
        builder.add_shape_box(finger, hx=0.04, hy=0.01, hz=0.01, cfg=no_collision)
        kwargs = {
            "parent": palm,
            "child": finger,
            "parent_xform": wp.transform((x, 0.0, 0.0)),
            "child_xform": wp.transform((-side * 0.04, 0.0, 0.0)),
        }
        if side > 0.0:
            kwargs.update(target_ke=50.0, target_kd=2.0, actuator_mode=newton.JointTargetMode.POSITION)
        if prismatic:
            joints.append(builder.add_joint_prismatic(axis=(1.0, 0.0, 0.0), **kwargs))
        else:
            joints.append(builder.add_joint_revolute(axis=(0.0, 1.0, 0.0), **kwargs))
    builder.add_articulation(joints)
    leader, follower = joints[1], joints[2]
    if coupling == "mimic":
        builder.set_joint_mimic(follower, leader, coeffs=(0.1, -1.0))
    else:
        mujoco.add_equality_joint(builder, follower, leader, polycoef=(0.1, -1.0, 0.5))
    return builder.finalize(device="cuda:0"), leader, follower


def _rollout(model: newton.Model, leader: int, follower: int, joint_mode: str, amplitude: float) -> np.ndarray:
    """Drive the leader along a sine and return the joint coordinates (leader, follower) per frame."""
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    control = model.control()
    kwargs = {"substeps": 4, "solver_iterations": 8, "velocity_iterations": 1, "joint_mode": joint_mode}
    if joint_mode == "maximal_pgs":
        kwargs["step_layout"] = "single_world"
    solver = newton.solvers.SolverPhoenX(model, **kwargs)
    dt = 1.0 / _FPS
    leader_dof = int(model.joint_qd_start.numpy()[leader])
    q_start = model.joint_q_start.numpy()
    target = np.zeros(model.joint_dof_count, dtype=np.float32)
    history = []
    for frame in range(_FRAMES):
        target[leader_dof] = amplitude * np.sin(np.pi * frame * dt)
        control.joint_target_q.assign(target)
        state.clear_forces()
        solver.step(state, state, control, None, dt)
        q = state.joint_q.numpy()
        history.append((q[q_start[leader]], q[q_start[follower]]))
    return np.asarray(history)


@unittest.skipUnless(wp.get_preferred_device().is_cuda, "PhoenX coupling tests run on CUDA.")
class TestJointCoupling(unittest.TestCase):
    """Verify that coupled joints follow their leader under load in every joint mode."""

    def test_mimic_revolute_tracks_leader(self):
        """Hold a loaded revolute follower at offset minus leader angle while the leader moves."""
        model, leader, follower = _build_gripper("mimic")
        for mode in _MODES:
            with self.subTest(joint_mode=mode):
                history = _rollout(model, leader, follower, mode, amplitude=0.4)
                error = history[_SETTLED:, 1] - (0.1 - history[_SETTLED:, 0])
                self.assertGreater(np.ptp(history[:, 0]), 0.5)
                self.assertLess(np.abs(error).max(), _ANGLE_TOLERANCE[mode])

    def test_mimic_prismatic_tracks_leader(self):
        """Hold a prismatic follower on its mimic line in reduced and maximal coordinates."""
        model, leader, follower = _build_gripper("mimic", prismatic=True)
        for mode in _MODES:
            with self.subTest(joint_mode=mode):
                history = _rollout(model, leader, follower, mode, amplitude=0.05)
                error = history[_SETTLED:, 1] - (0.1 - history[_SETTLED:, 0])
                self.assertGreater(np.ptp(history[:, 0]), 0.05)
                self.assertLess(np.abs(error).max(), 1.0e-3)

    def test_joint_equality_polynomial_holds(self):
        """Hold a quadratic MuJoCo joint equality under load, and release it when disabled."""
        model, leader, follower = _build_gripper("equality")
        for mode in _MODES:
            with self.subTest(joint_mode=mode):
                model.mujoco.equality_constraint_enabled.fill_(True)
                history = _rollout(model, leader, follower, mode, amplitude=0.4)
                ql = history[_SETTLED:, 0]
                error = history[_SETTLED:, 1] - (0.1 - ql + 0.5 * ql * ql)
                self.assertLess(np.abs(error).max(), 1.25 * _ANGLE_TOLERANCE[mode])
                # Disabled, the unloaded follower hangs under gravity instead.
                model.mujoco.equality_constraint_enabled.fill_(False)
                released = _rollout(model, leader, follower, mode, amplitude=0.4)
                ql = released[-1, 0]
                self.assertGreater(np.abs(released[-1, 1] - (0.1 - ql + 0.5 * ql * ql)), 0.1)

    def test_maximal_rejects_d6_coupling(self):
        """Reject a mimic between maximal-coordinate D6 joints instead of ignoring it."""
        builder = newton.ModelBuilder()
        links = [builder.add_link(mass=1.0, inertia=_INERTIA) for _ in range(2)]
        axis = newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, 1.0))
        joints = [
            builder.add_joint_d6(parent=parent, child=link, angular_axes=[axis])
            for parent, link in zip((-1, links[0]), links, strict=True)
        ]
        builder.add_articulation(joints)
        builder.set_joint_mimic(joints[1], joints[0])
        model = builder.finalize(device="cuda:0")
        with self.assertRaisesRegex(NotImplementedError, "D6"):
            newton.solvers.SolverPhoenX(model, joint_mode="maximal_direct")


if __name__ == "__main__":
    unittest.main()
