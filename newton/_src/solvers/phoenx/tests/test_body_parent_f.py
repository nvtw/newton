# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""PhoenX ``BODY_PARENT_F``: incoming joint wrenches balance the loads they carry."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton

_GRAVITY = 9.81
_DT = 1.0 / 60.0
_MASSES = (2.0, 0.5)
_LENGTH = 0.4
_INERTIA = ((1.0e-2, 0.0, 0.0), (0.0, 1.0e-2, 0.0), (0.0, 0.0, 1.0e-2))


def _build_arm() -> newton.Model:
    """Build a horizontal two-link arm on stiff position-held hinges, centers of mass at the link midpoints."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY), up_axis=newton.Axis.Z)
    parent = -1
    parent_xform = wp.transform((0.0, 0.0, 1.0))
    joints = []
    for index, mass in enumerate(_MASSES):
        link = builder.add_link(xform=wp.transform(((index + 0.5) * _LENGTH, 0.0, 1.0)), mass=mass, inertia=_INERTIA)
        joints.append(
            builder.add_joint_revolute(
                parent=parent,
                child=link,
                parent_xform=parent_xform,
                child_xform=wp.transform((-0.5 * _LENGTH, 0.0, 0.0)),
                axis=(0.0, 1.0, 0.0),
                target_ke=2.0e4,
                target_kd=2.0e2,
                actuator_mode=newton.JointTargetMode.POSITION,
            )
        )
        parent = link
        parent_xform = wp.transform((0.5 * _LENGTH, 0.0, 0.0))
    builder.add_articulation(joints)
    return builder.finalize(device="cuda:0")


def _build_resting_box() -> newton.Model:
    """Build a box on a free root joint resting on the ground."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY), up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    box = builder.add_link(xform=wp.transform((0.0, 0.0, 0.1)))
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0))
    builder.add_articulation([builder.add_joint_free(child=box)])
    return builder.finalize(device="cuda:0")


def _parent_wrenches(model: newton.Model, joint_mode: str, frames: int, *, contacts: bool = False) -> np.ndarray:
    """Step under a captured graph and return the last step's ``body_parent_f``."""
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    control = model.control()
    pipeline = newton.CollisionPipeline(model, contact_matching="sticky") if contacts else None
    contact_buffer = pipeline.contacts() if contacts else None
    solver = newton.solvers.SolverPhoenX(
        model, collision_pipeline=pipeline, substeps=4, solver_iterations=8, joint_mode=joint_mode
    )
    observables = solver.observables({solver.ObservableKind.BODY_PARENT_F})
    with wp.ScopedCapture() as capture:
        state.clear_forces()
        if contacts:
            pipeline.collide(state, contact_buffer)
        solver.step(state, state, control, contact_buffer, _DT, observables=observables)
    for _ in range(frames):
        wp.capture_launch(capture.graph)
    return observables.body_parent_f.numpy(), state.body_q.numpy()


@unittest.skipUnless(wp.get_preferred_device().is_cuda, "PhoenX observable tests run on CUDA.")
class TestBodyParentWrench(unittest.TestCase):
    """Verify the reported joint reactions against static equilibrium."""

    def test_static_arm_matches_equilibrium(self):
        """Report each held link's weight, and the outboard link's moment, at the joints of a static arm."""
        model = _build_arm()
        for mode in ("reduced", "maximal_direct"):
            with self.subTest(joint_mode=mode):
                wrench, body_q = _parent_wrenches(model, mode, 120)
                weight = _GRAVITY * np.asarray(_MASSES)
                # Outboard link: its weight only, no moment about its own center of mass.
                np.testing.assert_allclose(wrench[1, :3], (0.0, 0.0, weight[1]), atol=2.0e-3 * weight.sum())
                np.testing.assert_allclose(wrench[1, 3:], 0.0, atol=2.0e-3 * weight.sum() * _LENGTH)
                # Inboard link: both weights and the outboard weight's moment about its center of mass.
                lever = body_q[1, :3] - body_q[0, :3]
                moment = np.cross(lever, (0.0, 0.0, weight[1]))
                np.testing.assert_allclose(wrench[0, :3], (0.0, 0.0, weight.sum()), atol=2.0e-3 * weight.sum())
                np.testing.assert_allclose(wrench[0, 3:], moment, atol=2.0e-3 * weight.sum() * _LENGTH)

    def test_free_root_on_ground_carries_nothing(self):
        """Report no free-joint wrench for a box the ground supports, so contacts are accounted."""
        model = _build_resting_box()
        weight = _GRAVITY * float(model.body_mass.numpy()[0])
        for mode in ("reduced", "maximal_direct"):
            with self.subTest(joint_mode=mode):
                wrench, _ = _parent_wrenches(model, mode, 60, contacts=True)
                np.testing.assert_allclose(wrench[0], 0.0, atol=1.0e-2 * weight)


if __name__ == "__main__":
    unittest.main()
