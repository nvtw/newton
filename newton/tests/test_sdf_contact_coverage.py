# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that mesh edge minima retain the opposing face's support corners."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.contact_reduction import NUM_NORMAL_BINS, NUM_SPATIAL_DIRECTIONS, compute_voxel_index
from newton._src.geometry.contact_reduction_global import decode_oct, unpack_contact_id
from newton._src.geometry.hashtable import HASHTABLE_EMPTY_KEY
from newton._src.geometry.sdf_contact import mesh_edge_endpoint_ownership, pair_voxel_shape
from newton.tests.unittest_utils import get_cuda_test_devices, get_test_devices


@wp.kernel
def _check_voxel_slot_frames_kernel(
    keys: wp.array[wp.uint64],
    values: wp.array[wp.uint64],
    capacity: int,
    id_bits: int,
    position_depth: wp.array[wp.vec4],
    normals: wp.array[wp.vec2],
    fingerprints: wp.array[wp.int32],
    shape_transform: wp.array[wp.transform],
    aabb_lower: wp.array[wp.vec3],
    aabb_upper: wp.array[wp.vec3],
    voxel_resolution: wp.array[wp.vec3i],
    counts: wp.array[wp.int32],
):
    """Count voxel-slot winners per search direction and those outside their slot's voxel."""
    entry = wp.tid()
    key = keys[entry]
    if key == HASHTABLE_EMPTY_KEY:
        return
    bin_id = int((key >> wp.uint64(55)) & wp.uint64(255))
    if bin_id < NUM_NORMAL_BINS:
        return
    shape_a = int(key & wp.uint64((1 << 27) - 1))
    shape_b = int((key >> wp.uint64(27)) & wp.uint64((1 << 28) - 1))
    voxel_shape = pair_voxel_shape(shape_a, shape_b, aabb_lower, aabb_upper)
    X_ws = shape_transform[voxel_shape]
    for slot in range(NUM_SPATIAL_DIRECTIONS + 1):
        contact_id = unpack_contact_id(values[slot * capacity + entry], id_bits)
        if contact_id > 0:
            expected = (bin_id - NUM_NORMAL_BINS) * (NUM_SPATIAL_DIRECTIONS + 1) + slot
            pd = position_depth[contact_id]
            # The buffer holds the contact center; the voxel was chosen at the
            # surface point half the depth along the normal on either side.
            offset = 0.5 * pd[3] * decode_oct(normals[contact_id])
            center = wp.vec3(pd[0], pd[1], pd[2])
            found = False
            for side in range(2):
                point = center + offset * (2.0 * float(side) - 1.0)
                local = wp.transform_point(wp.transform_inverse(X_ws), point)
                voxel = compute_voxel_index(
                    local, aabb_lower[voxel_shape], aabb_upper[voxel_shape], voxel_resolution[voxel_shape]
                )
                if voxel == expected:
                    found = True
            wp.atomic_add(counts, (fingerprints[contact_id] >> 1) & 1, 1)
            if not found:
                wp.atomic_add(counts, 2, 1)


class TestSDFContactCoverage(unittest.TestCase):
    def test_rotated_box_face_retains_both_sides(self):
        """A vertex's designated edge need not select that vertex as its minimum."""
        for device in get_test_devices():
            mesh = newton.Mesh.create_box(0.05, compute_normals=False, compute_uvs=False)
            wall = newton.Mesh.create_box(0.05, 0.15, 0.15, compute_normals=False, compute_uvs=False)
            if wp.get_device(device).is_cuda:
                mesh.build_sdf(device=device, max_resolution=64)
                wall.build_sdf(device=device, max_resolution=64)
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
            rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.6)
            direction = wp.quat_rotate(rotation, wp.vec3(1.0, 0.0, 0.0))
            for sign, geometry in ((-1.0, mesh), (1.0, wall)):
                body = builder.add_body(xform=wp.transform(sign * 0.0505 * direction, rotation))
                builder.add_shape_mesh(body, mesh=geometry, cfg=newton.ModelBuilder.ShapeConfig(gap=0.001))
            model = builder.finalize(device=device)
            for reduced, deterministic in ((False, False), (True, False), (True, True)):
                with self.subTest(device=device, reduced=reduced, deterministic=deterministic):
                    pipeline = newton.CollisionPipeline(
                        model,
                        reduce_contacts=reduced,
                        deterministic=deterministic,
                        broad_phase="explicit",
                        shape_pairs_filtered=wp.array([[0, 1]], dtype=wp.vec2i, device=device),
                        rigid_contact_max=512,
                    )
                    contacts = pipeline.contacts()
                    state = model.state()
                    pipeline.collide(state, contacts)
                    count = int(contacts.rigid_contact_count.numpy()[0])
                    self.assertGreater(count, 0)
                    self.assertLess(count, 512)
                    points = contacts.rigid_contact_point0.numpy()[:count]
                    self.assertTrue(np.isfinite(points).all())
                    # All four corners of the facing square must be represented.
                    # Merely retaining three points can put the complete support
                    # polygon on one side of the center, creating false rotation.
                    for y in (-0.05, 0.05):
                        for z in (-0.05, 0.05):
                            distance = np.linalg.norm(points[:, 1:] - np.array([y, z]), axis=1)
                            self.assertLess(float(distance.min()), 1e-5, (y, z, points))
                    if reduced:
                        failures = pipeline.narrow_phase.global_contact_reducer.ht_insert_failures.numpy()
                        np.testing.assert_array_equal(failures, 0)

    def test_voxel_slots_share_one_frame(self):
        """Both search directions of a mesh pair index its voxel slots in one grid.

        The slots are keyed by the shape pair only, so a direction indexing them
        in its own shape's frame would alias unrelated regions of the two shapes
        into the same slot.
        """
        for device in get_cuda_test_devices():
            # A box pressed into a finely tessellated ball: the ball's edges
            # (one search direction) and the box's edges (the other) both
            # reach the contact patch, and the two shapes' grids differ.
            small = newton.Mesh.create_box(0.05, compute_normals=False, compute_uvs=False)
            ball = newton.Mesh.create_sphere(0.15, compute_normals=False, compute_uvs=False)
            small.build_sdf(device=device, max_resolution=64)
            ball.build_sdf(device=device, max_resolution=64)
            builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
            axis = wp.normalize(wp.vec3(1.0, 1.0, 0.0))
            for position, rotation, geometry in (
                (wp.vec3(-0.198, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3), small),
                (wp.vec3(0.0, 0.01, -0.01), wp.quat_from_axis_angle(axis, -0.4), ball),
            ):
                body = builder.add_body(xform=wp.transform(position, rotation))
                builder.add_shape_mesh(body, mesh=geometry, cfg=newton.ModelBuilder.ShapeConfig(gap=0.002))
            model = builder.finalize(device=device)
            for deterministic in (wp.DeterministicMode.NOT_GUARANTEED, wp.DeterministicMode.RUN_TO_RUN):
                with self.subTest(device=device, deterministic=deterministic):
                    pipeline = newton.CollisionPipeline(
                        model,
                        reduce_contacts=True,
                        deterministic=deterministic,
                        broad_phase="explicit",
                        shape_pairs_filtered=wp.array([[0, 1]], dtype=wp.vec2i, device=device),
                        rigid_contact_max=512,
                    )
                    contacts = pipeline.contacts()
                    state = model.state()
                    pipeline.collide(state, contacts)
                    with wp.ScopedCapture(device=device) as capture:
                        pipeline.collide(state, contacts)
                    wp.capture_launch(capture.graph)
                    reducer = pipeline.narrow_phase.global_contact_reducer
                    counts = wp.zeros(3, dtype=wp.int32, device=device)
                    wp.launch(
                        _check_voxel_slot_frames_kernel,
                        dim=reducer.hashtable.capacity,
                        inputs=[
                            reducer.hashtable.keys,
                            reducer.ht_values,
                            reducer.hashtable.capacity,
                            reducer.contact_id_bits,
                            reducer.position_depth,
                            reducer.normal,
                            reducer.contact_fingerprints,
                            pipeline.geom_transform,
                            model.shape_collision_aabb_lower,
                            model.shape_collision_aabb_upper,
                            model._shape_voxel_resolution,
                            counts,
                        ],
                        device=device,
                    )
                    from_a, from_b, misplaced = (int(c) for c in counts.numpy())
                    # Both directions must hold voxel slots for the check to bite.
                    self.assertGreater(from_a, 0)
                    self.assertGreater(from_b, 0)
                    self.assertEqual(misplaced, 0)

    def test_edge_endpoint_ownership_one_per_edge(self):
        """Every vertex has one owning edge, and no edge owns both of its endpoints."""
        meshes = {
            "box": newton.Mesh.create_box(0.05, compute_normals=False, compute_uvs=False),
            "sphere": newton.Mesh.create_sphere(0.1, compute_normals=False, compute_uvs=False),
        }
        for name, mesh in meshes.items():
            with self.subTest(mesh=name):
                ids = mesh._canonical_vertex_ids()
                canonical = ids[mesh.edges]
                points = np.empty((int(ids.max()) + 1, 3))
                points[ids] = mesh.vertices
                for owned in (mesh_edge_endpoint_ownership(canonical), mesh_edge_endpoint_ownership(canonical, points)):
                    self.assertLessEqual(int(owned.sum(axis=1).max()), 1)
                    owners = np.bincount(canonical[owned], minlength=int(canonical.max()) + 1)
                    np.testing.assert_array_equal(owners[np.unique(canonical)], 1)
        # A lone segment cannot give each endpoint its own edge: the edge keeps both.
        np.testing.assert_array_equal(mesh_edge_endpoint_ownership(np.array([[0, 1]])), [[True, True]])
        # First-edge ownership would leave edge 0 owning both endpoints of a triangle.
        np.testing.assert_array_equal(
            mesh_edge_endpoint_ownership(np.array([[0, 1], [1, 2], [2, 0]])).sum(axis=1), [1, 1, 1]
        )


if __name__ == "__main__":
    unittest.main()
