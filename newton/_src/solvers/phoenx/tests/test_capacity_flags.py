# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""PhoenX per-world contact capacity flags."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton


def _build_box_worlds(world_count: int) -> newton.Model:
    """Build ``world_count`` worlds, each with one box resting on a shared ground plane."""
    scene = newton.ModelBuilder()
    box = newton.ModelBuilder()
    body = box.add_body(xform=wp.transform((0.0, 0.0, 0.1)))
    box.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    scene.add_ground_plane()
    for _ in range(world_count):
        scene.add_world(box)
    return scene.finalize(device="cuda:0")


@unittest.skipUnless(wp.get_preferred_device().is_cuda, "PhoenX capacity tests run on CUDA.")
class TestCapacityFlags(unittest.TestCase):
    """Verify that lost contacts latch the per-world flags until a reset clears them."""

    def _captured_step(self, rigid_contact_max: int):
        model = _build_box_worlds(2)
        solver = newton.solvers.SolverPhoenX(model, rigid_contact_max=rigid_contact_max)
        pipeline = model._collision_pipeline
        contacts = pipeline.contacts()
        state = model.state()
        control = model.control()
        with wp.ScopedCapture() as capture:
            pipeline.collide(state, contacts)
            solver.step(state, state, control, contacts, 1.0 / 60.0)
        return model, solver, capture, contacts

    def test_overflow_latches_until_reset(self):
        """Flag every world when the shared contact buffer overflows, and clear only the reset worlds."""
        _model, solver, capture, contacts = self._captured_step(rigid_contact_max=4)
        wp.capture_launch(capture.graph)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 4)
        np.testing.assert_array_equal(solver.constraint_overflow.numpy(), [True, True, True])
        with self.assertRaisesRegex(RuntimeError, "rigid_contact_max"):
            solver.check_constraint_capacity()
        solver.reset(None, world_mask=wp.array([True, False, False], dtype=wp.bool, device="cuda:0"))
        np.testing.assert_array_equal(solver.constraint_overflow.numpy(), [False, True, True])
        solver.reset(None)
        np.testing.assert_array_equal(solver.constraint_overflow.numpy(), [False, False, False])
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(solver.constraint_overflow.numpy(), [True, True, True])

    def test_broad_phase_overflow_latches(self):
        """Flag every world when the broad phase drops a pair, not only when contacts overflow."""
        model = _build_box_worlds(2)
        # Two box-ground pairs against room for one.
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching="sticky", shape_pairs_max=1)
        solver = newton.solvers.SolverPhoenX(model, collision_pipeline=pipeline)
        contacts = pipeline.contacts()
        state = model.state()
        control = model.control()
        with wp.ScopedCapture() as capture:
            pipeline.collide(state, contacts)
            solver.step(state, state, control, contacts, 1.0 / 60.0)
        wp.capture_launch(capture.graph)
        self.assertLessEqual(int(contacts.rigid_contact_count.numpy()[0]), contacts.rigid_contact_max)
        np.testing.assert_array_equal(solver.constraint_overflow.numpy(), [True, True, True])

    def test_sufficient_capacity_stays_clear(self):
        """Leave the flags clear while every contact fits."""
        _model, solver, capture, _contacts = self._captured_step(rigid_contact_max=64)
        for _ in range(3):
            wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(solver.constraint_overflow.numpy(), [False, False, False])
        solver.check_constraint_capacity()


if __name__ == "__main__":
    unittest.main()
