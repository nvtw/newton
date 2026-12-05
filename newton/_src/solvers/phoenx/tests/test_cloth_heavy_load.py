# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rigid bodies on light cloth: contacts solved through the cloth's response.

A 16 x 16 cloth of 1 kg with its border pinned catches an 8.4 kg ball dropped
from just above it. The ball must come to rest on the cloth instead of falling
through, and the membrane strain must stay bounded. A small free cloth hit by
a ball checks the response against a dense solve and momentum conservation.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.phoenx.tests._test_helpers import require_cuda_graph_capture

_SIZE = 1.0
_CLOTH_MASS = 1.0
_BALL_RADIUS = 0.1
_KE = 1.0e4
_FPS = 60


def _scene(res: int, ball_mass: float, *, pinned: bool, gravity: float, gap: float):
    cell = _SIZE / res
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, gravity), up_axis=newton.Axis.Z)
    builder.add_cloth_grid(
        pos=wp.vec3(-0.5 * _SIZE, -0.5 * _SIZE, 0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=res,
        dim_y=res,
        cell_x=cell,
        cell_y=cell,
        mass=_CLOTH_MASS / (res + 1) ** 2,
        tri_ke=_KE,
        tri_ka=_KE,
        tri_kd=0.0,
        edge_ke=1.0e-2,
        particle_radius=0.005,
    )
    q = np.array(builder.particle_q)
    if pinned:
        border = (np.abs(np.abs(q[:, 0]) - 0.5 * _SIZE) < 1e-6) | (np.abs(np.abs(q[:, 1]) - 0.5 * _SIZE) < 1e-6)
        for i in np.flatnonzero(border):
            builder.particle_mass[i] = 0.0
    volume = 4.0 / 3.0 * np.pi * _BALL_RADIUS**3
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, _BALL_RADIUS + gap), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=_BALL_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=ball_mass / volume))
    return builder.finalize(), q


class TestClothHeavyLoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_cuda_graph_capture("PhoenX cloth heavy-load test")

    def test_light_cloth_holds_heavy_ball(self):
        """An 8.4 kg ball rests on a 1 kg border-pinned cloth with bounded strain."""
        model, q0 = _scene(16, 8.4, pinned=True, gravity=-9.81, gap=0.02)
        solver = newton.solvers.SolverPhoenX(model, substeps=8, solver_iterations=8, step_layout="single_world")
        contacts = solver._collision_pipeline.contacts()
        tri = model.tri_indices.numpy()
        edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), axis=1), axis=0)
        rest = np.linalg.norm(q0[edges[:, 0]] - q0[edges[:, 1]], axis=1)
        state_0, state_1 = model.state(), model.state()

        def frame():
            solver.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, 1.0 / _FPS)
            state_0.assign(state_1)

        frame()
        with wp.ScopedCapture() as capture:
            frame()
        max_strain = 0.0
        max_penetration = 0.0
        for _ in range(2 * _FPS - 2):
            wp.capture_launch(capture.graph)
            x = state_0.particle_q.numpy()
            center = state_0.body_q.numpy()[0, :3]
            self.assertTrue(np.all(np.isfinite(x)) and np.all(np.isfinite(center)))
            strain = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1) / rest - 1.0
            max_strain = max(max_strain, float(strain.max()))
            # Depth of the deepest particle inside the ball (radius plus particle radius).
            depth = _BALL_RADIUS + 0.005 - np.linalg.norm(x - center, axis=1)
            max_penetration = max(max_penetration, float(depth.max()))
        # Without the cloth response the ball passes through within half a second.
        self.assertGreater(float(center[2]), float(x[:, 2].min()))
        self.assertLess(max_penetration, 0.02)
        self.assertLess(max_strain, 0.25)

    def test_response_matches_dense_solve_and_conserves_momentum(self):
        """The contact response equals the dense constrained mobility and conserves momentum."""
        model, _ = _scene(6, 8.4, pinned=False, gravity=0.0, gap=0.005)
        solver = newton.solvers.SolverPhoenX(model, substeps=8, solver_iterations=8, step_layout="single_world")
        response = solver.world._cloth_contact_response
        self.assertIsNotNone(response)
        # Converge the response so it can be compared with a dense solve.
        response.cg_iterations = 100
        contacts = solver._collision_pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        qd = state_0.body_qd.numpy()
        qd[0, 2] = -2.0
        state_0.body_qd.assign(qd)
        particle_mass = model.particle_mass.numpy().astype(np.float64)
        ball_mass = 1.0 / float(model.body_inv_mass.numpy()[0])

        def momentum():
            return (particle_mass[:, None] * state_0.particle_qd.numpy()).sum(0) + ball_mass * state_0.body_qd.numpy()[
                0, :3
            ].astype(np.float64)

        p0 = momentum()
        checked = False
        for _ in range(20):
            solver.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, 1.0 / _FPS)
            state_0.assign(state_1)
            slots = int(response.slot_count.numpy()[0])
            if checked or slots == 0:
                continue
            # Dense M + J^T alpha~^-1 J from the response's own linearization.
            checked = True
            tri = response.triangles.numpy()
            grad = response.tri_grad.numpy().astype(np.float64)
            stiffness = response.tri_stiffness.numpy().astype(np.float64)
            inv_mass = solver.world.particles.inverse_mass.numpy().astype(np.float64)
            n = len(inv_mass)
            stiff_matrix = np.diag(np.repeat(1.0 / inv_mass, 3))
            for t in range(len(tri)):
                for r in range(2):
                    g = np.zeros(3 * n)
                    for v in range(3):
                        g[3 * tri[t, v] : 3 * tri[t, v] + 3] = grad[t, 3 * r + v]
                    stiff_matrix += stiffness[t, r] * np.outer(g, g)
            dofs = np.concatenate([3 * p + np.arange(3) for p in response.slot_particle.numpy()[:slots]])
            dense = np.linalg.inv(stiff_matrix)[np.ix_(dofs, dofs)]
            mobility = response.mobility.numpy().astype(np.float64)[: 3 * slots, : 3 * slots].T
            np.testing.assert_allclose(mobility, dense, atol=1.0e-4 * np.abs(dense).max())
        self.assertTrue(checked)
        p1 = momentum()
        self.assertLess(np.linalg.norm(p1 - p0), 1.0e-4 * np.linalg.norm(p0))


if __name__ == "__main__":
    unittest.main()
