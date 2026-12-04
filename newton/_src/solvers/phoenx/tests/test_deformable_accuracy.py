# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Analytic static-response checks for PhoenX cloth and soft bodies.

A strip or bar hangs from its top edge under gravity. With Poisson ratio
zero the response is uniaxial, so the mean elongation of the free end
has a closed form. The free end oscillates around the static
equilibrium; the time average over many periods recovers it.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.phoenx.constraints.constraint_soft_tet_neohookean import SoftBodyConstraintType
from newton._src.solvers.phoenx.tests._test_helpers import make_solver_graph_stepper, require_cuda_graph_capture

_G = 9.81
_FPS = 60


def _mean_end_elongation(model, solver, frames: int) -> float:
    """Return the time-averaged drop of the lowest particles over the run's second half."""
    q0 = model.particle_q.numpy()
    z0 = q0[:, 2]
    bottom = np.isclose(z0, z0.min())
    step = make_solver_graph_stepper(
        solver, model.state(), model.state(), model.control(), None, model, 1.0 / _FPS, collide=False
    )
    state_0, _ = step(frames // 2)
    samples = []
    for _ in range(frames // 4):
        state_0, _ = step(2)
        q = state_0.particle_q.numpy()
        assert np.all(np.isfinite(q))
        samples.append(float(np.mean(z0[bottom] - q[bottom, 2])))
    return float(np.mean(samples))


def _hanging_strip(cell: float, mu: float):
    """Cloth strip of width 0.2 m and length 1 m, top edge pinned, nu = 0.

    Returns the model and the lumped-mass analytic elongation: the row gap
    ``j`` rows above the free end carries ``j + 1`` rows of weight and has
    axial stiffness ``E2 W / cell`` with ``E2 = 2 mu``.
    """
    width, length, rho_area = 0.2, 1.0, 0.2
    nx, ny = round(width / cell), round(length / cell)
    mass = rho_area * cell * cell
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_G), up_axis=newton.Axis.Z)
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi),
        vel=wp.vec3(0.0),
        dim_x=nx,
        dim_y=ny,
        cell_x=cell,
        cell_y=cell,
        mass=mass,
        fix_top=True,
        tri_ke=mu,
        tri_ka=0.0,
        tri_kd=0.0,
        edge_ke=0.0,
        particle_radius=0.0,
    )
    row_weight = (nx + 1) * mass * _G
    gap_stiffness = 2.0 * mu * width / cell
    analytic = sum((j + 1) * row_weight / gap_stiffness for j in range(ny))
    return builder.finalize(), analytic


def _hanging_bar(cell: float, youngs: float):
    """Tet bar of 0.1 m square section and 0.5 m length, top face pinned, nu = 0.

    Returns the model and the lumped-mass analytic elongation. Linear tets
    represent the layer-wise uniform axial strain exactly when
    ``lambda = 0``; each layer gap carries the weight of the layers below
    with axial stiffness ``E A / cell``.
    """
    width, length, density = 0.1, 0.5, 1000.0
    n, nw = round(length / cell), round(width / cell)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_G), up_axis=newton.Axis.Z)
    builder.add_soft_grid(
        pos=wp.vec3(0.0, 0.0, -length),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=nw,
        dim_y=nw,
        dim_z=n,
        cell_x=width / nw,
        cell_y=width / nw,
        cell_z=length / n,
        density=density,
        k_mu=0.5 * youngs,
        k_lambda=0.0,
        k_damp=0.0,
        add_surface_mesh_edges=False,
        particle_radius=0.0,
    )
    for i, p in enumerate(builder.particle_q):
        if abs(float(p[2])) < 1.0e-6:
            builder.particle_mass[i] = 0.0
    layer_weight = sum(builder.particle_mass) / n * _G
    gap_stiffness = youngs * width * width / (length / n)
    analytic = sum((j + 1) * layer_weight / gap_stiffness for j in range(n))
    return builder.finalize(), analytic


class TestDeformableAccuracy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_cuda_graph_capture("PhoenX deformable accuracy tests")

    def _solver(self, model, iterations: int = 8):
        return newton.solvers.SolverPhoenX(model, substeps=8, solver_iterations=iterations, step_layout="single_world")

    def test_cloth_strip_elongation_matches_membrane_stiffness(self):
        """Hanging-strip elongation matches the analytic value at two mesh resolutions."""
        for cell in (0.1, 0.05):
            with self.subTest(cell=cell):
                model, analytic = _hanging_strip(cell, mu=50.0)
                elongation = _mean_end_elongation(model, self._solver(model), frames=180)
                self.assertAlmostEqual(elongation / analytic, 1.0, delta=0.05)

    def test_arap_bar_elongation_matches_youngs_modulus(self):
        """Corotated tets reproduce the uniaxial bar elongation under self-weight."""
        model, analytic = _hanging_bar(0.05, youngs=2.0e5)
        elongation = _mean_end_elongation(model, self._solver(model), frames=180)
        self.assertAlmostEqual(elongation / analytic, 1.0, delta=0.05)

    def test_neohookean_bar_elongation_matches_youngs_modulus(self):
        """Stable Neo-Hookean tets use the Lame remap that matches linear elasticity."""
        model, analytic = _hanging_bar(0.05, youngs=2.0e5)
        solver = self._solver(model)
        solver.world.populate_soft_tetrahedra_from_model(model, constraint_type=SoftBodyConstraintType.BLOCK_NEOHOOKEAN)
        elongation = _mean_end_elongation(model, solver, frames=180)
        self.assertAlmostEqual(elongation / analytic, 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
