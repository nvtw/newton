# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test automatic skeleton extraction, skinning weights and skinned deformation."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.mesh_rigging import _as_mesh, _segment_crossing_test
from newton.geometry import MeshSkinning, compute_mesh_skeleton, compute_mesh_skinning_weights
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices

ARMS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64)


def _weld(vertices, indices):
    """Merge coincident vertices (UV seams) and drop collapsed triangles."""
    key = np.round(np.asarray(vertices, dtype=np.float64) / 1.0e-6).astype(np.int64)
    _, first, remap = np.unique(key, axis=0, return_index=True, return_inverse=True)
    tris = remap.reshape(-1)[np.asarray(indices).reshape(-1, 3)]
    good = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    return np.asarray(vertices, dtype=np.float64)[first], tris[good]


def _capsule(radius=0.1, half_length=0.6, segments=48, rings=96):
    """Capsule along z, tessellated evenly along its length."""
    # Profile from the bottom pole to the top pole: (z, ring radius).
    cap = np.linspace(-0.5 * np.pi, 0.0, rings // 6 + 1)
    bottom = np.stack([-half_length + radius * np.sin(cap), radius * np.cos(cap)], axis=1)
    body = np.stack([np.linspace(-half_length, half_length, rings + 1), np.full(rings + 1, radius)], axis=1)
    top = bottom[::-1] * [-1.0, 1.0]
    profile = np.concatenate([bottom[1:], body[1:-1], top[:-1]])
    phi = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring_v = np.stack(
        [
            profile[:, 1:2] * np.cos(phi)[None],
            profile[:, 1:2] * np.sin(phi)[None],
            np.repeat(profile[:, :1], segments, axis=1),
        ],
        axis=-1,
    ).reshape(-1, 3)
    v = np.concatenate([[[0.0, 0.0, -half_length - radius]], ring_v, [[0.0, 0.0, half_length + radius]]])
    n_ring = len(profile)
    idx = 1 + np.arange(n_ring * segments).reshape(n_ring, segments)
    nxt = np.roll(idx, -1, axis=1)
    quads_a = np.stack([idx[:-1], nxt[:-1], nxt[1:]], axis=-1).reshape(-1, 3)
    quads_b = np.stack([idx[:-1], nxt[1:], idx[1:]], axis=-1).reshape(-1, 3)
    bottom_fan = np.stack([np.zeros(segments, dtype=np.int64), nxt[0], idx[0]], axis=1)
    top_fan = np.stack([np.full(segments, len(v) - 1), idx[-1], nxt[-1]], axis=1)
    tris = np.concatenate([bottom_fan, quads_a, quads_b, top_fan])
    if _volume(v, tris) < 0.0:
        tris = tris[:, ::-1]
    return v, tris


def _star():
    """Smooth body with five arms along +-x, +-y and +z."""
    mesh = newton.Mesh.create_sphere(1.0, num_latitudes=96, num_longitudes=96, compute_inertia=False)
    v, tris = _weld(mesh.vertices, mesh.indices)
    d = v / np.linalg.norm(v, axis=1, keepdims=True)
    r = 0.3 + 0.9 * (np.clip(d @ ARMS.T, 0.0, None) ** 12).sum(axis=1)
    return d * r[:, None], tris


def _volume(points, tris):
    p = np.asarray(points, dtype=np.float64)
    return np.einsum("ij,ij->i", p[tris[:, 0]], np.cross(p[tris[:, 1]], p[tris[:, 2]])).sum() / 6.0


def _bones_crossing(vertices, indices, skeleton, device):
    v, t = _as_mesh(vertices, indices)
    mesh = wp.Mesh(
        points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(t.reshape(-1).astype(np.int32), dtype=wp.int32, device=device),
    )
    crosses = _segment_crossing_test(mesh, 1.0e-4 * float(np.linalg.norm(np.ptp(v, axis=0))), device)
    a, b = skeleton.bone_segments()
    return int(crosses(a.astype(np.float64), b.astype(np.float64)).sum())


def _bend_rotations(skeleton, joint, angle):
    q = np.tile([0.0, 0.0, 0.0, 1.0], (skeleton.joint_count, 1))
    q[joint] = [np.sin(0.5 * angle), 0.0, 0.0, np.cos(0.5 * angle)]
    return q.astype(np.float32)


def test_capsule_skeleton_is_chain(test, device):
    """Extract a chain along the axis of a capsule, inside it, with parents before children."""
    v, tris = _capsule()
    skeleton = compute_mesh_skeleton(v, tris, device=device)
    parents = skeleton.joint_parents
    test.assertGreaterEqual(skeleton.joint_count, 3)
    test.assertEqual(int((parents < 0).sum()), 1)
    test.assertTrue(np.all(parents < np.arange(skeleton.joint_count)))
    # A chain: no joint has more than two neighbors.
    degree = np.bincount(parents[parents >= 0], minlength=skeleton.joint_count) + (parents >= 0)
    test.assertLessEqual(int(degree.max()), 2)
    p = skeleton.joint_positions
    np.testing.assert_allclose(p[:, :2], 0.0, atol=0.02)
    test.assertGreater(float(np.ptp(p[:, 2])), 1.0)
    test.assertEqual(_bones_crossing(v, tris, skeleton, device), 0)


def test_star_skeleton_reaches_every_arm(test, device):
    """Extract one branch per arm of a star; every bone stays inside the mesh."""
    v, tris = _star()
    skeleton = compute_mesh_skeleton(v, tris, device=device)
    parents = skeleton.joint_parents
    children = np.bincount(parents[parents >= 0], minlength=skeleton.joint_count)
    leaves = skeleton.joint_positions[children == 0]
    for arm in ARMS:
        with test.subTest(arm=arm.tolist()):
            # The arm tip is at 1.2 m; its branch must reach well into the arm.
            test.assertGreater(float((leaves @ arm).max()), 0.8)
    test.assertEqual(_bones_crossing(v, tris, skeleton, device), 0)


def test_skeleton_scale_invariance(test, device):
    """Scaling the mesh scales the skeleton and keeps its structure."""
    v, tris = _star()
    a = compute_mesh_skeleton(v, tris, device=device)
    b = compute_mesh_skeleton(10.0 * v, tris, device=device)
    np.testing.assert_array_equal(a.joint_parents, b.joint_parents)
    np.testing.assert_allclose(10.0 * a.joint_positions, b.joint_positions, atol=1.0e-3)


def test_skinning_weights(test, device):
    """Weights are non-negative, sum to one, and bind each arm tip to its own branch."""
    v, tris = _star()
    skeleton = compute_mesh_skeleton(v, tris, device=device)
    joints, weights = compute_mesh_skinning_weights(v, tris, skeleton, max_influences=4, device=device)
    test.assertEqual(joints.shape, (len(v), 4))
    test.assertTrue(np.all(weights >= 0.0))
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1.0e-5)
    # Each arm tip is driven by a joint whose bones run into that arm.
    for arm in ARMS:
        with test.subTest(arm=arm.tolist()):
            tip = int(np.argmax(v @ arm))
            dominant = joints[tip, int(np.argmax(weights[tip]))]
            bone_ends = skeleton.joint_positions[skeleton.joint_parents == dominant]
            test.assertGreater(float((bone_ends @ arm).max()), 0.8)


def test_rest_pose_and_rigid_motion(test, device):
    """All methods reproduce the rest mesh, and a rigid root motion moves the mesh rigidly."""
    v, tris = _star()
    skeleton = compute_mesh_skeleton(v, tris, device=device)
    joints, weights = compute_mesh_skinning_weights(v, tris, skeleton, device=device)
    skinning = MeshSkinning(v, tris, skeleton, joints, weights, device=device)
    rest = skinning.rest_joint_rotations()
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, -0.5, 0.8)), 1.1)
    root = wp.transform(wp.vec3(0.5, -1.0, 2.0), rotation)
    matrix = np.array(wp.quat_to_matrix(rotation)).reshape(3, 3)
    for method in MeshSkinning.Method:
        with test.subTest(method=method.name):
            skinning.method = method
            points = skinning.deform(skinning.compute_joint_transforms(rest)).numpy()
            np.testing.assert_allclose(points, v, atol=1.0e-5)
            points = skinning.deform(skinning.compute_joint_transforms(rest, root)).numpy()
            np.testing.assert_allclose(points, v @ matrix.T + [0.5, -1.0, 2.0], atol=1.0e-5)


def test_bend_preserves_volume(test, device):
    """Bending a capsule loses volume with linear blending but not with the other methods."""
    v, tris = _capsule()
    skeleton = compute_mesh_skeleton(v, tris, joint_spacing=2.0, device=device)
    joints, weights = compute_mesh_skinning_weights(v, tris, skeleton, device=device)
    skinning = MeshSkinning(v, tris, skeleton, joints, weights, device=device)
    # Bend by 90 degrees at an inner joint halfway between the center and the top.
    inner = np.nonzero(
        (skeleton.joint_parents >= 0) & np.isin(np.arange(skeleton.joint_count), skeleton.joint_parents)
    )[0]
    middle = int(inner[np.argmin(np.abs(skeleton.joint_positions[inner, 2] - 0.3))])
    rotations = wp.array(_bend_rotations(skeleton, middle, 0.5 * np.pi), dtype=wp.quat, device=device)
    transforms = skinning.compute_joint_transforms(rotations)
    rest_volume = _volume(v, tris)
    error = {}
    for method in MeshSkinning.Method:
        skinning.method = method
        error[method] = abs(_volume(skinning.deform(transforms).numpy(), tris) / rest_volume - 1.0)
    test.assertGreater(error[MeshSkinning.Method.LINEAR_BLEND], 0.01)
    test.assertLess(error[MeshSkinning.Method.CENTER_OF_ROTATION], 0.5 * error[MeshSkinning.Method.LINEAR_BLEND])
    test.assertLess(error[MeshSkinning.Method.DUAL_QUATERNION], error[MeshSkinning.Method.LINEAR_BLEND])


def test_graph_capture(test, device):
    """Capture forward kinematics and deformation in a CUDA graph and replay it with new inputs."""
    v, tris = _capsule()
    skeleton = compute_mesh_skeleton(v, tris, device=device)
    joints, weights = compute_mesh_skinning_weights(v, tris, skeleton, device=device)
    for method in MeshSkinning.Method:
        with test.subTest(method=method.name):
            skinning = MeshSkinning(v, tris, skeleton, joints, weights, method=method, device=device)
            rotations = skinning.rest_joint_rotations()
            root = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
            transforms = wp.empty(skinning.joint_count, dtype=wp.transform, device=device)
            points = wp.empty(skinning.vertex_count, dtype=wp.vec3, device=device)
            # Warm up (module loading), then capture.
            skinning.deform(skinning.compute_joint_transforms(rotations, root, transforms), points)
            with wp.ScopedCapture(device) as capture:
                skinning.compute_joint_transforms(rotations, root, transforms)
                skinning.deform(transforms, points)

            middle = int(np.argmin(np.abs(skeleton.joint_positions[:, 2])))
            new_root = wp.transform(wp.vec3(1.0, 2.0, 3.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.7))
            rotations.assign(_bend_rotations(skeleton, middle, 1.0))
            root.assign([new_root])
            wp.capture_launch(capture.graph)
            expected = skinning.deform(skinning.compute_joint_transforms(rotations, new_root)).numpy()
            np.testing.assert_allclose(points.numpy(), expected, atol=1.0e-5)
            test.assertGreater(float(np.abs(expected - v).max()), 0.1)


def test_mcf_method_and_fallback(test, device):
    """The opt-in mean curvature method gives a chain on a capsule and falls back on a flat mesh."""
    v, tris = _capsule()
    skeleton = compute_mesh_skeleton(v, tris, method="mcf", device=device)
    test.assertGreaterEqual(skeleton.joint_count, 3)
    test.assertTrue(np.all(skeleton.joint_parents < np.arange(skeleton.joint_count)))
    test.assertGreater(float(np.ptp(skeleton.joint_positions[:, 2])), 1.0)
    # A flat plus-shaped sheet has no volume: the default method is used instead.
    grid = np.stack(np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 1, 41), indexing="ij"), -1).reshape(-1, 2)
    keep = (np.abs(grid[:, 0]) < 0.2) | (np.abs(grid[:, 1]) < 0.2)
    index = np.full(len(grid), -1)
    index[keep] = np.arange(int(keep.sum()))
    ij = index.reshape(41, 41)
    quads = np.stack([ij[:-1, :-1], ij[1:, :-1], ij[1:, 1:], ij[:-1, 1:]], -1).reshape(-1, 4)
    quads = quads[(quads >= 0).all(axis=1)]
    flat_tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    flat = np.concatenate([grid[keep], np.zeros((int(keep.sum()), 1))], axis=1)
    with test.assertLogs("newton._src.geometry.mesh_rigging", level="WARNING"):
        skeleton = compute_mesh_skeleton(flat, flat_tris, method="mcf", device=device)
    test.assertGreaterEqual(skeleton.joint_count, 3)
    with test.assertRaises(ValueError):
        compute_mesh_skeleton(v, tris, method="unknown", device=device)


def test_smooth_weights_method(test, device):
    """The opt-in smooth weights are valid and bind each arm tip to its arm."""
    v, tris = _star()
    skeleton = compute_mesh_skeleton(v, tris, device=device)
    joints, weights = compute_mesh_skinning_weights(v, tris, skeleton, method="smooth", device=device)
    test.assertTrue(np.all(weights >= 0.0))
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1.0e-5)
    for arm in ARMS:
        tip = int(np.argmax(v @ arm))
        dominant = joints[tip, int(np.argmax(weights[tip]))]
        bone_ends = skeleton.joint_positions[skeleton.joint_parents == dominant]
        test.assertGreater(float((bone_ends @ arm).max()), 0.8)
    with test.assertRaises(ValueError):
        compute_mesh_skinning_weights(v, tris, skeleton, method="unknown", device=device)


class TestMeshRigging(unittest.TestCase):
    pass


devices = get_cuda_test_devices()
for _test in (
    test_capsule_skeleton_is_chain,
    test_star_skeleton_reaches_every_arm,
    test_skeleton_scale_invariance,
    test_skinning_weights,
    test_rest_pose_and_rigid_motion,
    test_bend_preserves_volume,
    test_graph_capture,
    test_mcf_method_and_fallback,
    test_smooth_weights_method,
):
    add_function_test(TestMeshRigging, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
