# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Row-parallel contact preparation with per-body warm start matches the colored sweep."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from newton._src.solvers.phoenx.simulation import PhoenXWorld
from newton._src.solvers.phoenx.solver_config import PHOENX_CONTACT_MATCHING
from newton._src.solvers.phoenx.tests.test_stacking import _PhoenXScene
from newton.examples.phoenx import example_phoenx_ragdoll_pile as scene
from newton.examples.phoenx._rigid_solver import make_colored_solver
from newton.viewer import ViewerNull


def _make_example(gathered: bool):
    original = PhoenXWorld._gathered_warm_start_supported
    if not gathered:
        PhoenXWorld._gathered_warm_start_supported = lambda self: False
    try:
        return scene.Example(
            ViewerNull(),
            SimpleNamespace(grid=(4, 4, 4), seed=42, substeps=8, iterations=4, joint_solver="exact"),
        )
    finally:
        PhoenXWorld._gathered_warm_start_supported = original


def _make_hinged_stack(gathered: bool) -> SimpleNamespace:
    """Box stack with two boxes hanging beside it on limited hinges, with Kapla's colored solver.

    Gravity holds each hinge at its limit, so the D6 limit rows carry
    warm-start impulses beside the contacts of the stack.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for level in range(3):
        for i in range(3):
            for j in range(3):
                frame = wp.transform(wp.vec3(0.21 * i, 0.21 * j, 0.1 + 0.2 * level), wp.quat_identity())
                body = builder.add_body(xform=frame)
                builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    for j in (0, 2):
        # The hinge sits on the box's inner edge, so the box hangs outward on it.
        frame = wp.transform(wp.vec3(0.64, 0.21 * j, 0.5), wp.quat_identity())
        body = builder.add_link(xform=frame)
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        joint = builder.add_joint_revolute(
            parent=-1,
            child=body,
            parent_xform=wp.transform(wp.vec3(0.54, 0.21 * j, 0.5), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.1, 0.0, 0.0), wp.quat_identity()),
            axis=(0.0, 1.0, 0.0),
            limit_lower=-0.002,
            limit_upper=0.002,
        )
        builder.add_articulation([joint])
    model = builder.finalize()
    pipeline = newton.CollisionPipeline(model, contact_matching=PHOENX_CONTACT_MATCHING)
    original = PhoenXWorld._gathered_warm_start_supported
    if not gathered:
        PhoenXWorld._gathered_warm_start_supported = lambda self: False
    try:
        solver = make_colored_solver(model, pipeline, model.device, substeps=4, solver_iterations=6)
    finally:
        PhoenXWorld._gathered_warm_start_supported = original
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return SimpleNamespace(
        model=model,
        pipeline=pipeline,
        contacts=pipeline.contacts(),
        solver=solver,
        state=state,
        control=model.control(),
    )


def _step_hinged_stack(scene: SimpleNamespace) -> None:
    for _ in range(2):
        scene.pipeline.collide(scene.state, scene.contacts)
        scene.solver.step(scene.state, scene.state, scene.control, scene.contacts, 1.0 / 120.0)


def _make_box_stack(gathered: bool) -> _PhoenXScene:
    """Joint-free 3x3x4 box stack with Kapla's overflow-only mass splitting."""
    original = PhoenXWorld._gathered_warm_start_supported
    if not gathered:
        PhoenXWorld._gathered_warm_start_supported = lambda self: False
    try:
        stack = _PhoenXScene(
            fps=120,
            substeps=4,
            solver_iterations=6,
            step_layout="single_world",
            mass_splitting=True,
            mass_splitting_overflow_only=True,
            mass_splitting_batch_size=1,
            max_colored_partitions=2,
            colored_contact_headers=True,
            colored_contact_rows=True,
        )
        stack.add_ground_plane()
        for level in range(4):
            for i in range(3):
                for j in range(3):
                    stack.add_box((0.21 * i, 0.21 * j, 0.1 + 0.2 * level), (0.1, 0.1, 0.1))
        stack.finalize()
        return stack
    finally:
        PhoenXWorld._gathered_warm_start_supported = original


class TestGatheredContactWarmStart(unittest.TestCase):
    @unittest.skipUnless(wp.is_cuda_available(), "CUDA required")
    def test_joint_free_scene_uses_gathered_prepare(self):
        """Without joints the gathered prepare is used and matches the colored sweep."""
        colored = _make_box_stack(False)
        gathered = _make_box_stack(True)
        self.assertIsNone(colored.world._contact_body_entries)
        self.assertEqual(gathered.world.num_joints, 0)
        self.assertTrue(gathered.world._use_gathered_warm_start())
        # Tiny pose differences can switch a support point and briefly amplify
        # angular velocity in this bouncing stack. Compare angular motion via
        # orientation; the isolated test below checks angular warm-start impulses.
        # A missing warm start differs by ~g * dt = 0.02 m/s, well above rounding.
        for frame in range(1, 5):
            colored.step()
            gathered.step()
            for name, tolerance in (("velocity", 5.0e-5), ("position", 1.0e-6), ("orientation", 1.0e-6)):
                np.testing.assert_allclose(
                    getattr(gathered.bodies, name).numpy(),
                    getattr(colored.bodies, name).numpy(),
                    rtol=0.0,
                    atol=tolerance,
                    err_msg=f"{name} at frame {frame}",
                )

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA required")
    def test_joint_limits_join_the_gathered_warm_start(self):
        """D6 limit rows prepare row-parallel and warm-start per body beside the contacts."""
        colored = _make_hinged_stack(False)
        gathered = _make_hinged_stack(True)
        self.assertIsNone(colored.solver.world._contact_body_entries)
        world = gathered.solver.world
        self.assertGreater(world.num_joints, 0)
        self.assertTrue(world._use_gathered_warm_start())
        self.assertTrue(world._gathered_joints())
        # As in the joint-free stack, rounding can later switch a support point.
        for frame in range(1, 7):
            _step_hinged_stack(colored)
            _step_hinged_stack(gathered)
            np.testing.assert_allclose(
                gathered.state.body_qd.numpy(),
                colored.state.body_qd.numpy(),
                rtol=0.0,
                atol=1.0e-4,
                err_msg=f"velocities at frame {frame}",
            )
            np.testing.assert_allclose(
                gathered.state.body_q.numpy(), colored.state.body_q.numpy(), rtol=0.0, atol=1.0e-5
            )
        # The hinges hold the hanging boxes at their limits with warm-started impulses.
        self.assertGreater(np.abs(world._contact_body_entries.joint_angular.numpy()).max(), 0.0)
        heights = gathered.state.body_q.numpy()[-2:, 2]
        np.testing.assert_allclose(heights, 0.5, atol=2.0e-3)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA required")
    def test_captured_trajectory_matches_colored_prepare(self):
        """Overflow headers, copies and warm starts compose into the same captured steps."""
        colored = _make_example(False)
        gathered = _make_example(True)
        try:
            self.assertIsNone(colored.solver.world._contact_body_entries)
            self.assertTrue(gathered.solver.world._use_gathered_warm_start())
            for frame in range(1, 9):
                colored.step()
                gathered.step()
                wp.synchronize()
                np.testing.assert_allclose(
                    gathered.state.body_qd.numpy(),
                    colored.state.body_qd.numpy(),
                    rtol=1.0e-5,
                    atol=1.0e-6,
                    err_msg=f"velocities at frame {frame}",
                )
        finally:
            colored.viewer.close()
            gathered.viewer.close()

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA required")
    def test_geometry_bitwise_and_warm_start_equivalent(self):
        """Prepared rows are identical; summed warm-start impulses agree to rounding."""
        viewer = ViewerNull()
        try:
            example = scene.Example(
                viewer,
                SimpleNamespace(grid=(4, 4, 4), seed=42, substeps=8, iterations=4, joint_solver="exact"),
            )
            for _ in range(12):
                example.step()
            world = example.solver.world
            self.assertTrue(world._use_gathered_warm_start())
            # Outside a step the packed headers hold canonical row offsets;
            # the in-step gather switches them to color order.
            world._gather_colored_contact_rows()
            idt = wp.float32(1.0 / world.substep_dt)
            cc = world._contact_container_solve
            total = int(world._contact_row_total.numpy()[0])
            self.assertGreater(total, 0)
            bodies = world.bodies
            state = (bodies.velocity, bodies.angular_velocity, cc.impulses, cc.lambdas, cc.derived)
            snapshot = [array.numpy().copy() for array in state]
            copies = (world._copy_state.velocity, world._copy_state.angular_velocity)
            copy_snapshot = [array.numpy().copy() for array in copies]
            results = []
            for gathered in (False, True):
                for array, values in zip(state, snapshot, strict=True):
                    array.assign(values)
                for array, values in zip(copies, copy_snapshot, strict=True):
                    array.assign(values)
                if gathered:
                    world._contact_body_entries.build(
                        world._contact_cols_packed,
                        world._partitioner.element_ids_by_color,
                        world._num_active_constraints,
                        world._contact_offset,
                        world._contact_cols.articulation_owner,
                    )
                    world._prepare_contacts_gathered(idt)
                else:
                    prepare_head = world._singleworld_kernels()[0]
                    world._partitioner.begin_sweep()
                    world._dispatcher._unrolled_sweep(prepare_head, idt, cc, average=True)
                wp.synchronize()
                results.append([array.numpy().copy() for array in state])
            (reference_v, reference_w, _, _, reference_derived), (v, w, _, _, derived) = results
            np.testing.assert_array_equal(derived[:, :total], reference_derived[:, :total])
            self.assertFalse(np.array_equal(reference_v, snapshot[0]))
            np.testing.assert_allclose(v, reference_v, rtol=1.0e-5, atol=1.0e-6)
            np.testing.assert_allclose(w, reference_w, rtol=1.0e-5, atol=1.0e-5)
            world._scatter_colored_contact_rows()
        finally:
            viewer.close()


if __name__ == "__main__":
    unittest.main()
