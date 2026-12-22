# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test the mean-curvature-flow skeleton prototype."""

import unittest

import numpy as np

from newton._src.geometry.mesh_skeleton_mcf import compute_mesh_skeleton_mcf
from newton.tests.test_mesh_rigging import ARMS, _capsule, _star
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices


def test_mcf_capsule_is_chain(test, device):
    v, t = _capsule()
    sk = compute_mesh_skeleton_mcf(v, t, device=device)
    leaves = np.setdiff1d(np.arange(sk.joint_count), sk.joint_parents)
    test.assertEqual(len(leaves), 2)
    p = sk.joint_positions
    test.assertLess(float(np.abs(p[:, :2]).max()), 0.03)
    test.assertGreater(float(np.ptp(p[:, 2])), 0.9)


def test_mcf_star_reaches_every_arm(test, device):
    v, t = _star()
    sk = compute_mesh_skeleton_mcf(v, t, device=device)
    p = sk.joint_positions
    for arm in ARMS:
        test.assertGreater(float((p @ arm).max()), 0.7)


def test_mcf_open_mesh_with_extra_component(test, device):
    v, t = _star()
    # Punch a hole in an arm and add a small detached triangle.
    centers = v[t].mean(axis=1)
    t = t[~((centers[:, 0] > 0.8) & (np.abs(centers[:, 1]) < 0.05))]
    v = np.concatenate([v, [[3.0, 3.0, 3.0], [3.1, 3.0, 3.0], [3.0, 3.1, 3.0]]])
    t = np.concatenate([t, [[len(v) - 3, len(v) - 2, len(v) - 1]]])
    sk = compute_mesh_skeleton_mcf(v, t, device=device)
    test.assertGreater(sk.joint_count, 5)
    test.assertLess(float(np.abs(sk.joint_positions).max()), 1.5)


class TestMeshSkeletonMcf(unittest.TestCase):
    pass


devices = get_cuda_test_devices()
for _test in (test_mcf_capsule_is_chain, test_mcf_star_reaches_every_arm, test_mcf_open_mesh_with_extra_component):
    add_function_test(TestMeshSkeletonMcf, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
