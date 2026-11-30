# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dormant contact columns: speculative pairs that cannot close within a step.

A column whose rows are unloaded and open by more than the distance its bodies
can close within the step leaves the colored sweeps. These tests check that
resting neighbours go dormant and that an impact never pushes a body through
a dormant neighbour.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.phoenx.constraints.constraint_contact import CONTACT_COLUMN_DORMANT

_HALF = 0.5
_GAP = 0.05
_FPS = 60


def _build_row(count: int, device) -> newton.Model:
    """A row of unit cubes on the ground, ``_GAP`` apart."""
    builder = newton.ModelBuilder()
    for i in range(count):
        body = builder.add_body(
            xform=wp.transform(p=wp.vec3(i * (2.0 * _HALF + _GAP), 0.0, _HALF)),
        )
        builder.add_shape_box(body, hx=_HALF, hy=_HALF, hz=_HALF)
    builder.add_ground_plane()
    return builder.finalize(device=device)


def _simulate(model: newton.Model, frames: int, dormant: bool, speed: float = 0.0):
    """Return per-frame body positions and the most dormant columns seen in a step.

    The first box starts sliding along +x at ``speed``.
    """
    solver = newton.solvers.SolverPhoenX(model, substeps=4, solver_iterations=8, step_layout="single_world")
    solver.world._dormant_contacts_allowed = dormant
    state_0, state_1 = model.state(), model.state()
    if speed != 0.0:
        qd = state_0.body_qd.numpy()
        qd[0, 0] = speed
        state_0.body_qd.assign(qd)
    control = model.control()
    contacts = model.contacts()
    positions = []
    most_dormant = 0
    for _ in range(frames):
        model.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / _FPS)
        state_0, state_1 = state_1, state_0
        owners = solver.world._contact_cols.static_owner.numpy()
        most_dormant = max(most_dormant, int(np.count_nonzero(owners == int(CONTACT_COLUMN_DORMANT))))
        positions.append(state_0.body_q.numpy()[:, :3].copy())
    return np.asarray(positions), most_dormant


@unittest.skipUnless(wp.get_cuda_device_count() > 0, "Dormant contact columns need parallel CUDA contact preparation")
class TestDormantContacts(unittest.TestCase):
    def test_resting_neighbours_go_dormant(self):
        model = _build_row(2, "cuda:0")
        positions, most_dormant = _simulate(model, 60, dormant=True)
        self.assertGreater(most_dormant, 0)
        # Both boxes stay where they rest.
        drift = np.abs(positions[-1] - positions[0]).max()
        self.assertLess(drift, 1.0e-3)

    def test_impact_does_not_cross_dormant_gap(self):
        # A box sliding at 10 m/s strikes a resting box that rests 5 cm from a
        # third. The struck box must not overlap the third, and the outcome
        # must match the solve that keeps every column.
        frames = 90
        reference, _ = _simulate(_build_row(3, "cuda:0"), frames, dormant=False, speed=10.0)
        positions, _ = _simulate(_build_row(3, "cuda:0"), frames, dormant=True, speed=10.0)
        separation = positions[:, 2, 0] - positions[:, 1, 0] - 2.0 * _HALF
        self.assertGreater(float(separation.min()), -2.0e-3)
        self.assertLess(float(np.abs(positions - reference).max()), 1.0e-2)


if __name__ == "__main__":
    unittest.main()
