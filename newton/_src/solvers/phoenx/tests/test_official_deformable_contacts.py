# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""PhoenX integration tests for Newton's standard deformable contacts."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.tri_mesh_collision import TriMeshCollisionDetector
from newton._src.solvers.phoenx.constraints.constraint_cloth_triangle import (
    cloth_lame_from_youngs_poisson_plane_stress,
)


def _run_collapsing_cloth(frames: int) -> tuple[newton.Model, newton.State]:
    """Collapse a vertical cloth onto the ground and itself; return the model and final state."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_ground_plane()
    tri_ka, tri_ke = cloth_lame_from_youngs_poisson_plane_stress(5.0e7, 0.3)
    res = 12
    builder.add_cloth_grid(
        pos=wp.vec3(-0.5, 0.0, 0.05),
        rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * wp.pi - 0.15),
        vel=wp.vec3(),
        dim_x=res,
        dim_y=res,
        cell_x=1.0 / res,
        cell_y=1.0 / res,
        mass=0.1 / (res + 1) ** 2,
        tri_ke=tri_ke,
        tri_ka=tri_ka,
        edge_ke=1.0e-3,
        particle_radius=0.005,
    )
    model = builder.finalize(device=wp.get_preferred_device())
    solver = newton.solvers.SolverPhoenX(model, step_layout="single_world", substeps=4, solver_iterations=8)
    contacts = solver._collision_pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    for _ in range(frames):
        solver.collide(state_0, contacts)
        solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)
        state_0, state_1 = state_1, state_0
    return model, state_0


@unittest.skipUnless(wp.get_preferred_device().is_cuda, "PhoenX deformable contacts require CUDA.")
class TestOfficialDeformableContacts(unittest.TestCase):
    def test_solver_preserves_standard_full_surface_pipeline(self):
        device = wp.get_preferred_device()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.add_shape_box(body=-1, hx=0.5, hy=0.5, hz=0.05)
        builder.add_cloth_grid(
            pos=wp.vec3(-0.1, -0.1, 0.055),
            rot=wp.quat_identity(),
            vel=wp.vec3(),
            dim_x=1,
            dim_y=1,
            cell_x=0.2,
            cell_y=0.2,
            mass=0.1,
            particle_radius=0.01,
        )
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(
            model,
            contact_matching="sticky",
            enable_rigid_soft_full_surface_contact=True,
        )
        contacts = pipeline.contacts()
        solver = newton.solvers.SolverPhoenX(
            model,
            collision_pipeline=pipeline,
            step_layout="single_world",
            substeps=2,
            solver_iterations=4,
        )

        state = model.state()
        solver.collide(state, contacts)

        self.assertIs(solver._collision_pipeline, pipeline)
        self.assertEqual(pipeline.extra_shape_count, 0)
        self.assertGreater(int(contacts.soft_contact_count.numpy()[0]), 0)

        state_out = model.state()
        solver.step(state, state_out, None, contacts, 1.0 / 60.0)
        self.assertGreater(int(solver.world._normalized_contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertGreater(int(solver.world._num_active_constraints.numpy()[0]), solver.world._contact_offset)

    def test_every_deformable_contact_gets_a_column(self):
        # Two rigid shapes make the column estimate count shape pairs. Each
        # deformable contact is its own pair, so their columns come on top.
        device = wp.get_preferred_device()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.add_ground_plane()
        builder.add_shape_box(body=-1, xform=wp.transform((0.0, 0.0, 0.1)), hx=0.5, hy=0.5, hz=0.1)
        # A dynamic body, still out of contact, gives the rigid shape-pair estimate a few pairs.
        body = builder.add_body(xform=wp.transform((2.0, 0.0, 1.0)))
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
        builder.add_cloth_grid(
            pos=wp.vec3(-0.4, -0.4, 0.205),
            rot=wp.quat_identity(),
            vel=wp.vec3(),
            dim_x=32,
            dim_y=32,
            cell_x=0.025,
            cell_y=0.025,
            mass=0.1 / 1089.0,
            particle_radius=0.005,
        )
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverPhoenX(model, step_layout="single_world", substeps=1, solver_iterations=1)
        contacts = solver._collision_pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        solver.collide(state_0, contacts)
        solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)

        world = solver.world
        contact_count = int(world._normalized_contacts.rigid_contact_count.numpy()[0])
        column_count = int(world._ingest_scratch.num_contact_columns.numpy()[0])
        self.assertGreater(contact_count, 1089)
        self.assertEqual(column_count, contact_count)

    def test_cloth_dropped_on_table_edge_rests_outside_box(self):
        # Within one frame the falling cloth crosses more than a 1 cm soft band;
        # detecting in the rigid shape's band keeps it out of the box.
        device = wp.get_preferred_device()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.add_ground_plane()
        center, half = np.array([-0.5, 0.0, 0.25]), np.array([0.5, 0.5, 0.25])
        builder.add_shape_box(body=-1, xform=wp.transform(tuple(center)), hx=half[0], hy=half[1], hz=half[2])
        tri_ka, tri_ke = cloth_lame_from_youngs_poisson_plane_stress(5.0e7, 0.3)
        builder.add_cloth_grid(
            pos=wp.vec3(-0.35, -0.4, 0.55),
            rot=wp.quat_identity(),
            vel=wp.vec3(),
            dim_x=8,
            dim_y=8,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.1 / 81.0,
            tri_ke=tri_ke,
            tri_ka=tri_ka,
            edge_ke=1.0e-3,
            particle_radius=0.005,
        )
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverPhoenX(model, step_layout="single_world", substeps=4, solver_iterations=8)
        contacts = solver._collision_pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        deepest = 0.0
        for _ in range(90):
            solver.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)
            state_0, state_1 = state_1, state_0
            q = state_0.particle_q.numpy()
            outside = np.abs(q - center) - half
            depth = -(np.linalg.norm(np.maximum(outside, 0.0), axis=1) + np.minimum(outside.max(axis=1), 0.0))
            deepest = max(deepest, float(depth.max()))

        self.assertLess(deepest, 0.005)
        self.assertGreater(float(state_0.particle_q.numpy()[:, 2].mean()), 0.3)

    def test_collapsing_cloth_does_not_pass_through_itself(self):
        # A cloth collapsing onto itself crosses the 1 cm self-contact band
        # within one frame, so self-contacts must be detected every substep.
        model, state = _run_collapsing_cloth(frames=60)

        detector = TriMeshCollisionDetector(model, vertex_positions=state.particle_q)
        detector.rebuild(state.particle_q)
        detector.triangle_triangle_intersection_detection()
        intersecting_pairs = int(detector.triangle_intersecting_triangles_count.numpy().sum()) // 2
        self.assertLessEqual(intersecting_pairs, 2)

    def test_collapsing_cloth_is_deterministic(self):
        # Self- and soft-contact rows are packed in content order, not in the
        # order threads reach an atomic counter, so repeated runs match bit for bit.
        _model, first = _run_collapsing_cloth(frames=40)
        _model, second = _run_collapsing_cloth(frames=40)
        np.testing.assert_array_equal(first.particle_q.numpy(), second.particle_q.numpy())
        np.testing.assert_array_equal(first.particle_qd.numpy(), second.particle_qd.numpy())

    def test_coarse_cloth_hangs_on_rod_between_vertices(self):
        # A rod thinner than the cloth cells passes between particles, so only
        # edge and face records hold the cloth; per-particle contacts let it fall.
        device = wp.get_preferred_device()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.add_ground_plane()
        rod_z = 0.5
        builder.add_shape_capsule(
            body=-1,
            xform=wp.transform((0.0, 0.0, rod_z), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * wp.pi)),
            radius=0.004,
            half_height=0.6,
        )
        cell = 0.1
        builder.add_cloth_grid(
            pos=wp.vec3(-0.35, -0.4, rod_z + 0.06),
            rot=wp.quat_identity(),
            vel=wp.vec3(),
            dim_x=8,
            dim_y=8,
            cell_x=cell,
            cell_y=cell,
            mass=0.1 / 81.0,
            tri_ke=1.0e4,
            tri_ka=1.0e4,
            particle_radius=0.005,
        )
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverPhoenX(model, step_layout="single_world", substeps=4, solver_iterations=8)
        contacts = solver._collision_pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        for _ in range(45):
            solver.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)
            state_0, state_1 = state_1, state_0

        q = state_0.particle_q.numpy()
        self.assertTrue(np.all(np.isfinite(q)))
        # Free fall from the rod to the ground takes 0.32 s; after 0.75 s a
        # cloth that slipped through lies on the ground.
        self.assertGreater(float(q[:, 2].max()), rod_z - 0.02)

    def test_shared_soft_surface_tree_feeds_pgs_self_contacts(self):
        device = wp.get_preferred_device()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        vertices = [
            wp.vec3(-0.1, -0.1, 0.0),
            wp.vec3(0.1, -0.1, 0.0),
            wp.vec3(0.0, 0.1, 0.0),
        ]
        builder.add_cloth_mesh(
            pos=wp.vec3(),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(),
            vertices=vertices,
            indices=[0, 1, 2],
            density=1.0,
            particle_radius=0.0025,
        )
        builder.add_cloth_mesh(
            pos=wp.vec3(),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(),
            vertices=[
                wp.vec3(0.0, 0.0, 0.002),
                wp.vec3(0.15, 0.0, 0.1),
                wp.vec3(-0.15, 0.0, 0.1),
            ],
            indices=[0, 1, 2],
            density=1.0,
            particle_radius=0.0025,
        )
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverPhoenX(
            model,
            step_layout="single_world",
            substeps=1,
            solver_iterations=2,
        )
        pipeline = solver._collision_pipeline
        self.assertTrue(solver._deformable_self_contact_enabled)
        contacts = pipeline.contacts()
        state = model.state()
        solver.collide(state, contacts)

        collision_info = contacts.soft_self_contact_data
        self.assertIsNotNone(collision_info)
        detected = int(collision_info.vertex_colliding_triangles_count.numpy().sum())
        detected += int(collision_info.edge_colliding_edges_count.numpy().sum())
        self.assertGreater(detected, 0, f"q={state.particle_q.numpy()} worlds={model.particle_world.numpy()}")

        state_out = model.state()
        solver.step(state, state_out, None, contacts, 1.0 / 60.0)
        self.assertGreater(int(solver.world._normalized_contacts.rigid_contact_count.numpy()[0]), 0)


if __name__ == "__main__":
    unittest.main()
