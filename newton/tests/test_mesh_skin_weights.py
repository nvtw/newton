# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test smooth skinning weights by repeated bone heat diffusion."""

import unittest

import numpy as np

from newton._src.geometry.mesh_skin_weights import compute_mesh_skinning_weights_smooth
from newton.geometry import MeshSkeleton, compute_mesh_skinning_weights
from newton.tests.test_mesh_rigging import ARMS, _capsule, _star
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices


def _chain_skeleton():
    """Three joints along the capsule axis: the root owns the lower bone, joint 1 the upper one."""
    return MeshSkeleton(
        joint_positions=np.array([[0.0, 0.0, -0.6], [0.0, 0.0, 0.0], [0.0, 0.0, 0.6]]),
        joint_parents=np.array([-1, 0, 1]),
        joint_radii=np.full(3, 0.1),
    )


def _star_skeleton():
    """Root at the center, one two-bone chain per arm."""
    positions = np.concatenate([np.zeros((1, 3)), 0.5 * ARMS, 1.0 * ARMS])
    parents = np.concatenate([[-1], np.zeros(5, dtype=np.int64), 1 + np.arange(5)])
    return MeshSkeleton(positions, parents, np.full(len(parents), 0.15))


def _dense(joints, weights, joint_count):
    out = np.zeros((len(joints), joint_count))
    np.add.at(out, (np.repeat(np.arange(len(joints)), joints.shape[1]), joints.ravel()), weights.ravel())
    return out


def _max_edge_jump(dense, tris):
    edges = np.unique(np.sort(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    return float(0.5 * np.abs(dense[edges[:, 0]] - dense[edges[:, 1]]).sum(axis=1).max())


def test_partition_of_unity_and_arms(test, device):
    """Weights are non-negative, sum to one, and bind each arm tip to its own arm joint."""
    v, tris = _star()
    skeleton = _star_skeleton()
    joints, weights = compute_mesh_skinning_weights_smooth(v, tris, skeleton, max_influences=4, device=device)
    test.assertEqual(joints.shape, (len(v), 4))
    test.assertEqual(joints.dtype, np.int32)
    test.assertEqual(weights.dtype, np.float32)
    test.assertTrue(np.all(weights >= 0.0))
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1.0e-5)
    for a, arm in enumerate(ARMS):
        with test.subTest(arm=arm.tolist()):
            tip = int(np.argmax(v @ arm))
            test.assertEqual(int(joints[tip, int(np.argmax(weights[tip]))]), 1 + a)
            test.assertGreater(float(weights[tip].max()), 0.8)


def test_single_pass_matches_bone_heat(test, device):
    """One pass without the joint fade is plain bone heat."""
    v, tris = _capsule()
    skeleton = _chain_skeleton()
    heat = _dense(*compute_mesh_skinning_weights(v, tris, skeleton, device=device), 3)
    single = _dense(
        *compute_mesh_skinning_weights_smooth(
            v, tris, skeleton, smoothing_passes=1, stiffness=1.0, joint_blend=0.0, device=device
        ),
        3,
    )
    np.testing.assert_allclose(single, heat, atol=2.0e-3)


def test_smoother_than_bone_heat(test, device):
    """The two-pass weights blend monotonically across the joint, with smaller jumps than bone heat."""
    v, tris = _capsule()
    skeleton = _chain_skeleton()
    heat = _dense(*compute_mesh_skinning_weights(v, tris, skeleton, device=device), 3)
    smooth = _dense(*compute_mesh_skinning_weights_smooth(v, tris, skeleton, device=device), 3)
    test.assertLess(_max_edge_jump(smooth, tris), 0.9 * _max_edge_jump(heat, tris))
    # The lower end follows the root, the upper end joint 1, with a monotone blend in between.
    test.assertGreater(smooth[np.argmin(v[:, 2]), 0], 0.99)
    test.assertGreater(smooth[np.argmax(v[:, 2]), 1], 0.99)
    order = np.argsort(v[:, 2])
    ring = np.abs(np.linalg.norm(v[order, :2], axis=1) - 0.1) < 1.0e-6
    profile = smooth[order[ring], 1]
    test.assertTrue(np.all(np.diff(profile) > -1.0e-3))


def test_robust_on_open_coarse_and_disconnected_meshes(test, device):
    """Holes, a coarse tessellation and a part that sees no bone still give valid weights."""
    v, tris = _capsule(segments=8, rings=6)
    tris = tris[np.arange(len(tris)) % 7 != 3]  # open holes
    island = np.array([[0.0, 2.0, 0.0], [0.05, 2.0, 0.0], [0.05, 2.05, 0.0], [0.0, 2.05, 0.0]])  # sees no bone
    v = np.concatenate([v, island])
    n = len(v) - 4
    tris = np.concatenate([tris, np.array([[n, n + 1, n + 2], [n, n + 2, n + 3]])])
    _, weights = compute_mesh_skinning_weights_smooth(v, tris, _chain_skeleton(), device=device)
    test.assertTrue(np.all(np.isfinite(weights)))
    test.assertTrue(np.all(weights >= 0.0))
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1.0e-5)
    with test.assertRaises(ValueError):
        compute_mesh_skinning_weights_smooth(v, tris, _chain_skeleton(), smoothing_passes=0, device=device)


class TestMeshSkinWeights(unittest.TestCase):
    pass


devices = get_cuda_test_devices()
for _test in (
    test_partition_of_unity_and_arms,
    test_single_pass_matches_bone_heat,
    test_smoother_than_bone_heat,
    test_robust_on_open_coarse_and_disconnected_meshes,
):
    add_function_test(TestMeshSkinWeights, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
