# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test fitting biped and quadruped skeleton templates to geometric mesh skeletons."""

import unittest

import numpy as np
import warp as wp

from newton._src.geometry.mesh_rig_template import fit_skeleton_template
from newton._src.geometry.mesh_rigging import _as_mesh, _segment_crossing_test
from newton.geometry import compute_mesh_skeleton, compute_mesh_skinning_weights
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices

# Capsules (start [m], end [m], radius [m]) of an A-pose humanoid, z up, facing +x.
HUMANOID = [
    ((0.0, 0.0, 0.95), (0.0, 0.0, 1.35), 0.15),
    ((0.0, 0.0, 1.0), (0.0, 0.0, 0.9), 0.17),
    ((0.0, 0.0, 1.45), (0.0, 0.0, 1.52), 0.05),
    ((0.0, 0.0, 1.62), (0.0, 0.01, 1.66), 0.1),
]
for _s in (-1.0, 1.0):
    HUMANOID += [
        ((0.0, _s * 0.18, 1.38), (0.0, _s * 0.42, 1.12), 0.05),
        ((0.0, _s * 0.42, 1.12), (0.05, _s * 0.55, 0.88), 0.045),
        ((0.05, _s * 0.55, 0.88), (0.07, _s * 0.58, 0.80), 0.05),
        ((0.0, _s * 0.1, 0.88), (0.0, _s * 0.12, 0.5), 0.075),
        ((0.0, _s * 0.12, 0.5), (0.0, _s * 0.13, 0.1), 0.06),
        ((0.0, _s * 0.13, 0.06), (0.16, _s * 0.13, 0.04), 0.045),
    ]

# Capsules of a quadruped with a tail, z up, facing +x.
QUADRUPED = [
    ((-0.30, 0.0, 0.42), (0.30, 0.0, 0.44), 0.17),
    ((0.30, 0.0, 0.46), (0.48, 0.0, 0.64), 0.09),
    ((0.52, 0.0, 0.70), (0.60, 0.0, 0.70), 0.11),
    ((0.60, 0.0, 0.66), (0.72, 0.0, 0.64), 0.06),
    ((-0.30, 0.0, 0.46), (-0.62, 0.0, 0.62), 0.04),
] + [((x, y, 0.36), (x + 0.03, y, 0.04), 0.06) for x in (-0.25, 0.25) for y in (-0.1, 0.1)]


def _capsule_union(capsules, voxel_size=0.02, blend=0.03):
    """Mesh the smooth union of capsules with marching cubes."""
    from warp.geometry import IsoSurfaceMarchingCubes  # noqa: PLC0415

    ends = np.array([[*a, r] for a, _, r in capsules] + [[*b, r] for _, b, r in capsules])
    margin = ends[:, 3].max() + 3.0 * voxel_size
    lower = ends[:, :3].min(axis=0) - margin
    upper = ends[:, :3].max(axis=0) + margin
    count = np.ceil((upper - lower) / voxel_size).astype(int) + 1
    axes = [lower[i] + voxel_size * np.arange(count[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    sdf = None
    for start, end, r in capsules:
        a, b = np.asarray(start), np.asarray(end)
        ab = b - a
        t = np.clip(((grid - a) @ ab) / (ab @ ab), 0.0, 1.0)
        d = np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1) - r
        if sdf is None:
            sdf = d
            continue
        h = np.clip(0.5 + 0.5 * (d - sdf) / blend, 0.0, 1.0)
        sdf = d * (1.0 - h) + sdf * h - blend * h * (1.0 - h)
    points, indices = IsoSurfaceMarchingCubes.extract(
        wp.array(sdf.astype(np.float32), dtype=float),
        0.0,
        lower=tuple(lower),
        upper=tuple(lower + voxel_size * (count - 1)),
    )
    points = points.numpy().astype(np.float64)
    indices = indices.numpy().reshape(-1, 3)
    signed = np.einsum("ij,ij->i", points[indices[:, 0]], np.cross(points[indices[:, 1]], points[indices[:, 2]]))
    if signed.sum() < 0.0:
        indices = indices[:, ::-1]
    return points, np.ascontiguousarray(indices, dtype=np.int32)


def _bones_crossing(vertices, indices, skeleton, device):
    v, t = _as_mesh(vertices, indices)
    mesh = wp.Mesh(
        points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(t.reshape(-1).astype(np.int32), dtype=wp.int32, device=device),
    )
    crosses = _segment_crossing_test(mesh, 1.0e-3 * float(np.linalg.norm(np.ptp(v, axis=0))), device)
    a, b = skeleton.bone_segments()
    return int(crosses(a.astype(np.float64), b.astype(np.float64)).sum())


def _check_structure(test, skeleton):
    parents = skeleton.joint_parents
    test.assertEqual(len(skeleton.joint_names), skeleton.joint_count)
    test.assertEqual(len(set(skeleton.joint_names)), skeleton.joint_count)
    test.assertEqual(skeleton.joint_names[0], "hips")
    test.assertEqual(int(parents[0]), -1)
    test.assertTrue(np.all(parents[1:] >= 0))
    test.assertTrue(np.all(parents < np.arange(skeleton.joint_count)))
    a, b = skeleton.bone_segments()
    test.assertGreater(float(np.linalg.norm(b - a, axis=1).min()), 1.0e-3)
    test.assertTrue(np.all(skeleton.joint_radii > 0.0))


def _joint(skeleton, name):
    return skeleton.joint_positions[skeleton.joint_names.index(name)].astype(np.float64)


def _parent_name(skeleton, name):
    return skeleton.joint_names[skeleton.joint_parents[skeleton.joint_names.index(name)]]


def test_fit_biped(test, device):
    """A humanoid is fitted with a named biped skeleton whose joints match its anatomy."""
    v, tris = _capsule_union(HUMANOID)
    geometric = compute_mesh_skeleton(v, tris, device=device)
    skeleton = fit_skeleton_template(v, tris, geometric, device=device)
    test.assertIsNotNone(skeleton)
    _check_structure(test, skeleton)
    for name in ("spine", "chest", "neck", "head", "head_end", "left_hand", "right_toe_end"):
        test.assertIn(name, skeleton.joint_names)
    test.assertNotIn("tail", skeleton.joint_names)
    test.assertEqual(_parent_name(skeleton, "left_upper_leg"), "hips")
    test.assertEqual(_parent_name(skeleton, "left_lower_arm"), "left_upper_arm")
    # The humanoid faces +x and stands along +z, so its left is +y.
    for side, sign in (("left", 1.0), ("right", -1.0)):
        with test.subTest(side=side):
            for part in ("upper_arm", "lower_arm", "hand", "upper_leg", "lower_leg", "foot"):
                test.assertGreater(sign * _joint(skeleton, f"{side}_{part}")[1], 0.02)
            # Knee between hip and ankle, elbow between shoulder and wrist, toes in front of the ankle.
            hip, knee, ankle = (_joint(skeleton, f"{side}_{p}")[2] for p in ("upper_leg", "lower_leg", "foot"))
            test.assertTrue(hip > knee > ankle)
            test.assertLess(abs(knee - 0.5), 0.12)
            test.assertGreater(_joint(skeleton, f"{side}_toe_end")[0], _joint(skeleton, f"{side}_foot")[0] + 0.05)
            shoulder, elbow, wrist = (_joint(skeleton, f"{side}_{p}")[2] for p in ("upper_arm", "lower_arm", "hand"))
            test.assertTrue(shoulder > elbow > wrist)
    test.assertGreater(_joint(skeleton, "head_end")[2], 1.6)
    test.assertTrue(_joint(skeleton, "hips")[2] < _joint(skeleton, "chest")[2] < _joint(skeleton, "neck")[2])
    test.assertEqual(_bones_crossing(v, tris, skeleton, device), 0)


def test_fit_quadruped(test, device):
    """A four-legged creature is fitted with a named quadruped skeleton with a head and a tail."""
    v, tris = _capsule_union(QUADRUPED)
    geometric = compute_mesh_skeleton(v, tris, device=device)
    skeleton = fit_skeleton_template(v, tris, geometric, device=device)
    test.assertIsNotNone(skeleton)
    _check_structure(test, skeleton)
    test.assertIn("tail_end", skeleton.joint_names)
    test.assertEqual(_parent_name(skeleton, "left_front_upper_leg"), "chest")
    test.assertEqual(_parent_name(skeleton, "right_hind_upper_leg"), "hips")
    # The head is at +x (front) and the tail at -x; the left side is +y.
    test.assertGreater(_joint(skeleton, "head_end")[0], 0.6)
    test.assertLess(_joint(skeleton, "tail_end")[0], -0.5)
    test.assertGreater(_joint(skeleton, "chest")[0], _joint(skeleton, "hips")[0] + 0.2)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        for part in ("front", "hind"):
            with test.subTest(side=side, part=part):
                foot = _joint(skeleton, f"{side}_{part}_foot")
                test.assertGreater(sign * foot[1], 0.05)
                test.assertGreater(foot[0] * (1.0 if part == "front" else -1.0), 0.1)
                test.assertLess(foot[2], _joint(skeleton, f"{side}_{part}_lower_leg")[2])
    test.assertEqual(_bones_crossing(v, tris, skeleton, device), 0)


def test_up_axis(test, device):
    """Rotating the mesh and its up axis rotates the fitted skeleton with the same joints."""
    v, tris = _capsule_union(HUMANOID)
    geometric = compute_mesh_skeleton(v, tris, device=device)
    a = fit_skeleton_template(v, tris, geometric, template="biped", device=device)
    # z up -> y up: (x, y, z) -> (y, z, x) keeps the handedness.
    perm = [1, 2, 0]
    geometric.joint_positions = geometric.joint_positions[:, perm]
    b = fit_skeleton_template(v[:, perm], tris, geometric, up_axis=(0.0, 1.0, 0.0), device=device)
    test.assertEqual(a.joint_names, b.joint_names)
    np.testing.assert_array_equal(a.joint_parents, b.joint_parents)
    np.testing.assert_allclose(a.joint_positions[:, perm], b.joint_positions, atol=1.0e-4)


def test_fitted_skeleton_skinning(test, device):
    """Skinning weights computed for a fitted skeleton bind each hand to its arm joints."""
    v, tris = _capsule_union(HUMANOID)
    skeleton = fit_skeleton_template(v, tris, compute_mesh_skeleton(v, tris, device=device), device=device)
    joints, weights = compute_mesh_skinning_weights(v, tris, skeleton, device=device)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1.0e-5)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        with test.subTest(side=side):
            tip = int(np.argmax(sign * v[:, 1]))
            dominant = skeleton.joint_names[joints[tip, int(np.argmax(weights[tip]))]]
            test.assertTrue(dominant.startswith(f"{side}_"), dominant)


def test_no_fit(test, device):
    """Shapes without two or four feet are not fitted, and invalid requests raise."""
    v, tris = _capsule_union([((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.2), ((0.0, 0.0, 0.5), (0.6, 0.0, 0.5), 0.1)])
    geometric = compute_mesh_skeleton(v, tris, device=device)
    test.assertIsNone(fit_skeleton_template(v, tris, geometric, device=device))
    with test.assertRaises(ValueError):
        fit_skeleton_template(v, tris, geometric, template="biped", device=device)
    with test.assertRaises(ValueError):
        fit_skeleton_template(v, tris, geometric, template="octopus", device=device)
    v, tris = _capsule_union(HUMANOID)
    with test.assertRaises(ValueError):
        fit_skeleton_template(
            v, tris, compute_mesh_skeleton(v, tris, device=device), template="quadruped", device=device
        )


class TestMeshRigTemplate(unittest.TestCase):
    pass


devices = get_cuda_test_devices()
for _test in (
    test_fit_biped,
    test_fit_quadruped,
    test_up_axis,
    test_fitted_skeleton_skinning,
    test_no_fit,
):
    add_function_test(TestMeshRigTemplate, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
