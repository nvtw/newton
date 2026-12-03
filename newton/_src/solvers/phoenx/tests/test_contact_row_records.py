# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The vectorized rigid-row load returns exactly the fields of the scalar contact accessors."""

import unittest

import numpy as np
import warp as wp

from newton._src.solvers.phoenx.constraints.contact_container import (
    CC_DERIVED_DWORDS_PER_CONTACT,
    CC_DWORDS_PER_CONTACT,
    ContactContainer,
    cc_get_bias,
    cc_get_bias_t1,
    cc_get_bias_t2,
    cc_get_eff_n,
    cc_get_eff_t1,
    cc_get_eff_t2,
    cc_get_mobility_nt1,
    cc_get_mobility_nt2,
    cc_get_mobility_t1t2,
    cc_get_normal,
    cc_get_r0,
    cc_get_r1,
    cc_get_tangent1,
    cc_load_rigid_row,
    contact_container_zeros,
    pack_contact_tiles,
)
from newton._src.solvers.phoenx.tests._test_helpers import require_cuda_graph_capture


@wp.kernel(enable_backward=False)
def _compare_rigid_rows_kernel(cc: ContactContainer, mismatches: wp.array[wp.int32]):
    k = wp.tid()
    normal, tangent1, r0, r1, eff, bias, mobility = cc_load_rigid_row(cc, k)
    expected = (
        wp.length_sq(normal - cc_get_normal(cc, k))
        + wp.length_sq(tangent1 - cc_get_tangent1(cc, k))
        + wp.length_sq(r0 - cc_get_r0(cc, k))
        + wp.length_sq(r1 - cc_get_r1(cc, k))
        + wp.length_sq(eff - wp.vec3f(cc_get_eff_n(cc, k), cc_get_eff_t1(cc, k), cc_get_eff_t2(cc, k)))
        + wp.length_sq(bias - wp.vec3f(cc_get_bias(cc, k), cc_get_bias_t1(cc, k), cc_get_bias_t2(cc, k)))
        + wp.length_sq(
            mobility - wp.vec3f(cc_get_mobility_nt1(cc, k), cc_get_mobility_nt2(cc, k), cc_get_mobility_t1t2(cc, k))
        )
    )
    if expected != wp.float32(0.0):
        wp.atomic_add(mismatches, 0, 1)


class TestContactRowRecords(unittest.TestCase):
    def test_vector_row_load_matches_scalar_fields(self) -> None:
        device = require_cuda_graph_capture("PhoenX contact row-record tests")
        # An odd capacity covers the last row; distinct values catch any field swap.
        capacity = 1027
        cc = contact_container_zeros(capacity, device=device)
        rng = np.random.default_rng(11)
        lambdas = rng.standard_normal((CC_DWORDS_PER_CONTACT, capacity)).astype(np.float32)
        derived = rng.standard_normal((CC_DERIVED_DWORDS_PER_CONTACT, capacity)).astype(np.float32)
        cc.lambdas.assign(pack_contact_tiles(lambdas))
        cc.derived.assign(pack_contact_tiles(derived))
        mismatches = wp.zeros(1, dtype=wp.int32, device=device)
        with wp.ScopedCapture(device=device) as capture:
            wp.launch(_compare_rigid_rows_kernel, dim=capacity, inputs=[cc, mismatches], device=device)
        wp.capture_launch(capture.graph)
        self.assertEqual(int(mismatches.numpy()[0]), 0)


if __name__ == "__main__":
    unittest.main()
