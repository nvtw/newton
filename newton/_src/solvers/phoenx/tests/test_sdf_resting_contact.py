# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""A mesh body resting on a texture-SDF floor comes to rest."""

import unittest

import numpy as np
import warp as wp

import newton


def _resting_motion() -> np.ndarray:
    """Per-frame translation [m] of a mesh box over its last second resting on an SDF floor mesh.

    The floor is a coarse SDF (5 cm voxels) whose flat top falls in interpolation cells
    over 0.3 m tall, where a hardware-filtered sample steps the depth by over a millimetre.
    """
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.02)
    floor = newton.Mesh.create_box(2.0, 2.0, 0.25, compute_normals=False, compute_uvs=False)
    floor.build_sdf(target_voxel_size=0.05, narrow_band_range=(-0.2, 0.2), margin=0.1)
    builder.add_shape_mesh(-1, xform=wp.transform((0.0, 0.0, -0.25), wp.quat_identity()), mesh=floor, cfg=cfg)
    box = newton.Mesh.create_box(0.1, compute_normals=False, compute_uvs=False)
    box.build_sdf(max_resolution=32)
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()))
    builder.add_shape_mesh(body, mesh=box, cfg=cfg)
    model = builder.finalize()
    pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
    solver = newton.solvers.SolverPhoenX(model, collision_pipeline=pipeline, substeps=4, solver_iterations=4)
    state, control, contacts = model.state(), model.control(), pipeline.contacts()

    def step():
        pipeline.collide(state, contacts)
        solver.step(state, state, control, contacts, 1.0 / 60.0)

    step()
    with wp.ScopedCapture() as capture:
        step()
    positions = []
    for frame in range(180):
        wp.capture_launch(capture.graph)
        if frame >= 119:
            positions.append(state.body_q.numpy()[body, :3].copy())
    return np.linalg.norm(np.diff(np.asarray(positions), axis=0), axis=1)


@unittest.skipUnless(wp.is_cuda_available(), "requires CUDA graph capture")
class TestSdfRestingContact(unittest.TestCase):
    def test_box_rests_on_coarse_sdf_floor(self):
        """The resting box moves less than a micrometre per frame."""
        with wp.ScopedDevice("cuda:0"):
            motion = _resting_motion()
        self.assertLess(float(motion.max()), 1.0e-6, motion)


if __name__ == "__main__":
    unittest.main()
