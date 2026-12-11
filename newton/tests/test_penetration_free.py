# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Solver-independent checks of penetration-free collision certification."""

from __future__ import annotations

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.penetration_free import (
    ConstraintFeature,
    _best_direction,
    _posed_feature,
    halfspace_motion_fraction,
    screw_motion_delta,
)
from newton._src.geometry.types import GeoType
from newton.geometry import PenetrationFreeConfig
from newton.solvers import SolverXPBD

_DT = 1.0 / 60.0


@wp.kernel(enable_backward=False)
def _sphere_pair_direction_kernel(
    centers: wp.array[wp.vec3],
    radius_a: float,
    radius_b: float,
    hint: wp.vec3,
    tolerance: float,
    # output
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    fa = ConstraintFeature()
    fa.local_pos = wp.vec3(0.0)
    fa.local_rot = wp.quat_identity()
    fa.shape_type = int(GeoType.SPHERE)
    fa.scale = wp.vec3(radius_a, 0.0, 0.0)
    fa.aux = wp.vec3(0.0)
    fa.margin = 0.0
    fa.reach = 0.0
    fb = ConstraintFeature()
    fb.local_pos = wp.vec3(0.0)
    fb.local_rot = wp.quat_identity()
    fb.shape_type = int(GeoType.SPHERE)
    fb.scale = wp.vec3(radius_b, 0.0, 0.0)
    fb.aux = wp.vec3(0.0)
    fb.margin = 0.0
    fb.reach = 0.0
    a = _posed_feature(fa, wp.vec3(0.0), wp.quat_identity())
    b = _posed_feature(fb, centers[i], wp.quat_identity())
    n, _s_a, _s_b = _best_direction(a, b, hint, tolerance)
    normals[i] = n


class TestPenetrationFreeDirection(unittest.TestCase):
    def test_shallow_sphere_overlap_certifies_the_center_line(self):
        # Shallow overlaps can give MPR a degenerate normal. The direction must then still be
        # the line between the centers, or a stale hint wins and the pair is released as deeply overlapping.
        rng = np.random.default_rng(1)
        count, radius_a, radius_b = 2000, 0.09, 0.04
        direction = rng.normal(size=(count, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        depth = rng.uniform(0.0, 3.0e-3, size=count)
        centers = (direction * (radius_a + radius_b - depth)[:, None]).astype(np.float32)
        normals = wp.zeros(count, dtype=wp.vec3, device="cpu")
        wp.launch(
            _sphere_pair_direction_kernel,
            dim=count,
            inputs=[wp.array(centers, dtype=wp.vec3, device="cpu"), radius_a, radius_b, wp.vec3(0.0, 0.0, 1.0), 2.0e-3],
            outputs=[normals],
            device="cpu",
        )
        cosine = np.einsum("ij,ij->i", normals.numpy(), direction)
        self.assertGreater(float(cosine.min()), 0.99)


class TestPenetrationFreeContract(unittest.TestCase):
    def test_unsupported_solver_rejects_buffer(self):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.1)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, penetration_free=PenetrationFreeConfig())
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        pipeline.collide(state_0, contacts, dt=_DT)
        solver = SolverXPBD(model)
        with self.assertRaisesRegex(ValueError, "penetration-free"):
            solver.step(state_0, state_1, None, contacts, _DT)

    def test_strict_mode_requires_margins(self):
        for margin, expect_error in ((0.0, True), (0.9e-3, True), (1.0e-3, False)):
            builder = newton.ModelBuilder()
            builder.default_shape_cfg.margin = margin
            builder.add_ground_plane()
            body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
            builder.add_shape_sphere(body, radius=0.1)
            model = builder.finalize(device="cpu")
            config = PenetrationFreeConfig(tolerance=2.0e-3, strict=True)
            with self.subTest(margin=margin):
                if expect_error:
                    with self.assertRaisesRegex(ValueError, "margin"):
                        newton.CollisionPipeline(model, penetration_free=config)
                else:
                    newton.CollisionPipeline(model, penetration_free=config)

    def test_collide_requires_positive_dt(self):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.1)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, penetration_free=PenetrationFreeConfig())
        contacts = pipeline.contacts()
        state = model.state()
        for dt in (None, 0.0):
            with self.assertRaisesRegex(ValueError, "dt"):
                pipeline.collide(state, contacts, dt=dt)

    def test_dynamic_infinite_plane_is_rejected(self):
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_plane(body=body, width=0.0, length=0.0)
        builder.add_shape_sphere(builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity())), radius=0.1)
        model = builder.finalize(device="cpu")
        with self.assertRaisesRegex(ValueError, "infinite plane"):
            newton.CollisionPipeline(model, penetration_free=PenetrationFreeConfig())

    def test_overlapping_bodies_are_released(self):
        # Boxes created 3 cm deep in each other overlap far beyond the
        # tolerance: their pair goes to the solver's contacts instead of
        # constraining motion, and the release is counted.
        builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
        for x in (0.0, 0.17):
            body = builder.add_body(xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", penetration_free=PenetrationFreeConfig())
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts, dt=_DT)
        data = contacts._penetration_free
        self.assertEqual(int(data.recovery_count.numpy()[0]), 1)
        self.assertEqual(int(data.constraint_count.numpy()[0]), 0)
        self.assertEqual(data.status_messages(), [])

    def test_pair_slightly_beyond_tolerance_stays_certified(self):
        # A pair that rests exactly at its limit can round a hair past the tolerance at the
        # next detection. Releasing it would leave it unbounded; it must stay constrained
        # without room, as the placement of limits treats the same excess.
        tolerance = 2.0e-3
        for overlap, certified in (
            (tolerance * (1.0 + 1.0e-5), True),
            (tolerance * 1.4, True),
            (tolerance * 1.8, False),
        ):
            with self.subTest(overlap=overlap):
                builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
                for x in (0.0, 0.2 - overlap):
                    body = builder.add_body(xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
                    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
                model = builder.finalize(device="cpu")
                pipeline = newton.CollisionPipeline(
                    model, broad_phase="nxn", penetration_free=PenetrationFreeConfig(tolerance=tolerance)
                )
                contacts = pipeline.contacts()
                pipeline.collide(model.state(), contacts, dt=_DT)
                data = contacts._penetration_free
                self.assertEqual(int(data.recovery_count.numpy()[0]), 0 if certified else 1)
                self.assertEqual(int(data.constraint_count.numpy()[0]) > 0, certified)

    def test_overflowing_work_lists_stop_counting(self):
        # Dense meshes can push billions of overflowing triangle work items in one
        # detection. The lists must stop counting once full: an int32 counter that
        # wraps to a negative index writes out of bounds.
        half = 0.1
        corners = np.array(
            [[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)], dtype=np.float32
        )
        faces = np.array(
            [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ],
            dtype=np.int32,
        )
        builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
        for x in (0.0, 2.0 * half + 0.005):
            body = builder.add_body(xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
            builder.add_shape_mesh(body, mesh=newton.Mesh(corners, faces.flatten()))
        model = builder.finalize(device="cpu")
        capacity = 4
        config = PenetrationFreeConfig(max_triangle_work=capacity, max_constraints=capacity)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", penetration_free=config)
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts, dt=_DT)
        data = contacts._penetration_free
        status = int(data.status.numpy()[0])
        self.assertTrue(status & (1 << 1), f"expected a triangle work overflow, status {status:#x}")
        self.assertLessEqual(int(data.work_count.numpy().max()), capacity)
        self.assertLessEqual(int(data.constraint_count.numpy()[0]), capacity)

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            PenetrationFreeConfig(tolerance=-1.0).validate()
        with self.assertRaises(ValueError):
            PenetrationFreeConfig(min_motion_budget=0.5, max_motion_budget=0.1).validate()


@wp.kernel(enable_backward=False)
def _rotating_box_fraction_kernel(
    angle: float,
    limit: float,
    half: wp.vec3,
    reach: float,
    out_fraction: wp.array[float],
):
    # A box with its center of mass on the plane normal axis rotates about
    # +y by ``angle``. Its lowest support dips below ``-limit`` mid-path and
    # returns above it at the end, so endpoint checks alone accept the motion.
    normal = wp.vec3(0.0, 0.0, -1.0)
    x0 = wp.vec3(0.0)
    q0 = wp.quat_identity()
    q1 = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    dx, axis, theta = screw_motion_delta(x0, q0, x0, q1)
    feature = ConstraintFeature()
    feature.local_rot = wp.quat_identity()
    feature.shape_type = 7  # GeoType.BOX
    feature.scale = half
    feature.reach = reach
    out_fraction[0] = halfspace_motion_fraction(feature, normal, limit, x0, q0, dx, axis, theta)


class TestPenetrationFreeCertification(unittest.TestCase):
    def test_rotation_crossing_and_returning_is_truncated(self):
        half = np.array([0.5, 0.5, 0.1], dtype=np.float32)
        reach = float(np.linalg.norm(half))
        # Support of -z at rotation phi is 0.5 |sin phi| + 0.1 |cos phi|; it peaks near phi = pi/2.
        limit = 0.3
        angle = math.pi  # end support 0.1 < limit, peak 0.5 > limit
        out = wp.zeros(1, dtype=float, device="cpu")
        wp.launch(
            _rotating_box_fraction_kernel,
            dim=1,
            inputs=[angle, limit, wp.vec3(*half), reach],
            outputs=[out],
            device="cpu",
        )
        fraction = float(out.numpy()[0])
        self.assertLess(fraction, 1.0)
        phi = np.linspace(0.0, fraction * angle, 20001)
        support = 0.5 * np.abs(np.sin(phi)) + 0.1 * np.abs(np.cos(phi))
        self.assertLessEqual(float(support.max()), limit + 1.0e-6)
        self.assertGreater(fraction, 0.0)


if __name__ == "__main__":
    unittest.main()
