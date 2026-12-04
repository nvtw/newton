# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The host colouring of deformable rows gets a valid conflict graph.

``PhoenXWorld`` colours the deformable rows once on the host with
:func:`warp.utils.graph_coloring_assign`. That native routine writes out
of bounds when an edge joins a node to itself, which corrupted the heap
and crashed later at random. A boundary hinge row lists its edge vertex
twice, so its particle incidences must be de-duplicated first.
"""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton


class TestDeformableColoring(unittest.TestCase):
    def test_conflict_graph_has_no_self_loops(self):
        """Every edge handed to the native colouring joins two distinct, valid rows."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.add_ground_plane()
        builder.add_cloth_grid(
            pos=wp.vec3(0.0, 0.0, 1.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(),
            dim_x=6,
            dim_y=6,
            cell_x=0.1,
            cell_y=0.1,
            mass=0.01,
            tri_ke=1.0e3,
            tri_ka=1.0e3,
            edge_ke=1.0e-3,
            particle_radius=0.0,
        )
        model = builder.finalize(device=wp.get_preferred_device())
        self.assertGreater(int(model.edge_count), 0)

        calls = []
        original = wp.utils.graph_coloring_assign

        def spy(edges, node_colors, algorithm):
            calls.append((edges.numpy().copy(), int(node_colors.shape[0])))
            return original(edges, node_colors, algorithm)

        with mock.patch.object(wp.utils, "graph_coloring_assign", spy):
            newton.solvers.SolverPhoenX(model, step_layout="single_world", substeps=2, solver_iterations=2)

        self.assertGreater(len(calls), 0)
        for edges, node_count in calls:
            self.assertTrue(np.all(edges[:, 0] != edges[:, 1]), "self-loop in the row conflict graph")
            self.assertTrue(np.all((edges >= 0) & (edges < node_count)))


if __name__ == "__main__":
    unittest.main()
