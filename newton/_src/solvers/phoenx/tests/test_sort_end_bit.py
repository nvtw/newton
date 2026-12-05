# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Check that bit-limited int64 sorts reproduce the full-width permutation."""

import unittest
from unittest import mock

import numpy as np
import warp as wp

from newton._src.geometry.active_prefix_sort import (
    active_prefix_sort_levels,
    radix_sort_active_prefix,
    radix_sort_active_prefix_group,
)
from newton._src.solvers.phoenx.graph_coloring.warm_start import warm_start_key_end_bit
from newton._src.solvers.phoenx.helpers.scan_and_sort import sort_variable_length_int64


def _sort(keys: np.ndarray, active: int, end_bit: int | None) -> tuple[np.ndarray, np.ndarray]:
    capacity = len(keys)
    key_array = wp.zeros(2 * capacity, dtype=wp.int64, device="cuda:0")
    value_array = wp.zeros(2 * capacity, dtype=wp.int32, device="cuda:0")
    key_array.assign(np.concatenate([keys, np.zeros(capacity, dtype=np.int64)]))
    value_array.assign(np.arange(2 * capacity, dtype=np.int32))
    count = wp.array([active], dtype=wp.int32, device="cuda:0")
    sort_variable_length_int64(key_array, value_array, count, end_bit=end_bit)
    return key_array.numpy()[:capacity], value_array.numpy()[:capacity]


@unittest.skipUnless(wp.is_cuda_available(), "CUDA radix sort")
class TestSortEndBit(unittest.TestCase):
    def test_body_pair_and_interaction_keys_match_full_width(self):
        """Duplicates, the largest in-range key and the masked tail keep their order."""
        rng = np.random.default_rng(7)
        capacity = 4096
        active = 3000
        num_bodies = 13741
        body_keys = rng.integers(0, num_bodies**2, capacity, dtype=np.int64)
        body_keys[::7] = body_keys[0]
        body_keys[5] = num_bodies**2 - 1
        nodes = rng.integers(0, num_bodies, capacity, dtype=np.int64)
        partitions = rng.integers(-3, 40000, capacity, dtype=np.int64) & 0xFFFFFFFF
        graph_keys = (nodes << 32) | partitions
        graph_keys[9] = ((num_bodies - 1) << 32) | 0xFFFFFFFF
        cases = (
            (body_keys, (num_bodies**2).bit_length()),
            (graph_keys, 32 + num_bodies.bit_length()),
        )
        for keys, end_bit in cases:
            self.assertLess(end_bit, 64)
            expected = _sort(keys, active, None)
            actual = _sort(keys, active, end_bit)
            np.testing.assert_array_equal(actual[1], expected[1])
            np.testing.assert_array_equal(actual[0][:active], expected[0][:active])

    def test_active_prefix_sort_matches_full_sort(self):
        """Every captured prefix branch matches a full sort and restores the sentinel tail."""
        capacity = 1 << 20
        levels = active_prefix_sort_levels(capacity)
        self.assertEqual(levels, 5)
        rng = np.random.default_rng(11)
        source = rng.integers(0, 1 << 40, capacity, dtype=np.int64)
        source[::5] = source[3]
        device = "cuda:0"
        keys = wp.zeros(2 * capacity, dtype=wp.int64, device=device)
        values = wp.zeros(2 * capacity, dtype=wp.int32, device=device)
        source_keys = wp.array(source, dtype=wp.int64, device=device)
        source_values = wp.array(np.arange(capacity, dtype=np.int32), dtype=wp.int32, device=device)
        count = wp.zeros(1, dtype=wp.int32, device=device)
        flags = wp.zeros(levels, dtype=wp.int32, device=device)
        with wp.ScopedCapture(device=device) as capture:
            wp.copy(keys, source_keys, count=capacity)
            wp.copy(values, source_values, count=capacity)
            # Fill the ping-pong half with stale keys a prefix sort must not expose.
            wp.copy(keys, source_keys, dest_offset=capacity, count=capacity)
            sort_variable_length_int64(keys, values, count, end_bit=41, prefix_flags=flags)
        sentinel = np.iinfo(np.int64).max
        # Up to 1024 active keys are ranked against each other instead of radix sorted.
        for active in (
            0,
            1,
            2,
            37,
            1023,
            1024,
            1025,
            4097,
            65535,
            65536,
            131071,
            131072,
            200001,
            524287,
            524288,
            capacity,
        ):
            with self.subTest(active=active):
                count.fill_(active)
                wp.capture_launch(capture.graph)
                order = np.argsort(source[:active], kind="stable")
                sorted_keys = keys.numpy()[:capacity]
                np.testing.assert_array_equal(sorted_keys[:active], source[:active][order])
                np.testing.assert_array_equal(values.numpy()[:active], order.astype(np.int32))
                np.testing.assert_array_equal(sorted_keys[active:], sentinel)

    def test_warm_start_keys_sort_without_a_sentinel_bit(self):
        """Compact warm-start keys, up to the all-missing key, keep the stable full-width order."""
        body_bits = 16
        end_bit = warm_start_key_end_bit(body_bits)
        self.assertEqual(end_bit, 2 * body_bits)
        capacity = 1 << 17
        device = "cuda:0"
        rng = np.random.default_rng(3)
        field = (1 << body_bits) - 1
        low = rng.integers(0, field + 1, capacity, dtype=np.int64)
        high = rng.integers(0, field + 1, capacity, dtype=np.int64)
        source = (high << body_bits) | low
        source[::11] = source[4]
        # The key of an element without bodies equals the sentinel's low bits.
        source[7::13] = (field << body_bits) | field
        sentinel = np.iinfo(np.int64).max
        keys = wp.zeros(2 * capacity, dtype=wp.int64, device=device)
        values = wp.zeros(2 * capacity, dtype=wp.int32, device=device)
        staged = wp.zeros(capacity, dtype=wp.int64, device=device)
        source_values = wp.array(np.arange(capacity, dtype=np.int32), dtype=wp.int32, device=device)
        count = wp.zeros(1, dtype=wp.int32, device=device)
        flags = wp.zeros(active_prefix_sort_levels(capacity), dtype=wp.int32, device=device)
        with wp.ScopedCapture(device=device) as capture:
            wp.copy(keys, staged, count=capacity)
            wp.copy(values, source_values, count=capacity)
            radix_sort_active_prefix(keys, values, count, flags, end_bit=end_bit)
        for active in (500, 5000, 70000, capacity):
            with self.subTest(active=active):
                padded = source.copy()
                padded[active:] = sentinel
                staged.assign(padded)
                count.fill_(active)
                wp.capture_launch(capture.graph)
                order = np.argsort(source[:active], kind="stable")
                np.testing.assert_array_equal(keys.numpy()[:active], source[:active][order])
                np.testing.assert_array_equal(values.numpy()[:active], order.astype(np.int32))
                np.testing.assert_array_equal(keys.numpy()[active:capacity], sentinel)

    def test_sort_group_matches_separate_sorts(self):
        """A sort group orders each of its arrays as a stable sort does, under one branch choice."""
        capacity = 1 << 18
        device = "cuda:0"
        rng = np.random.default_rng(13)
        wide = rng.integers(0, 1 << 40, capacity, dtype=np.int64)
        wide[::9] = wide[2]
        narrow = rng.integers(0, 1 << 12, capacity, dtype=np.int64).astype(np.int32)
        stages = []
        group = []
        for source, dtype, sentinel, end_bit in (
            (wide, wp.int64, np.iinfo(np.int64).max, 41),
            (narrow, wp.int32, np.iinfo(np.int32).max, 13),
        ):
            keys = wp.zeros(2 * capacity, dtype=dtype, device=device)
            values = wp.zeros(2 * capacity, dtype=wp.int32, device=device)
            staged = wp.zeros(capacity, dtype=dtype, device=device)
            stages.append((source, sentinel, keys, values, staged))
            group.append((keys, values, end_bit))
        source_values = wp.array(np.arange(capacity, dtype=np.int32), dtype=wp.int32, device=device)
        count = wp.zeros(1, dtype=wp.int32, device=device)
        flags = wp.zeros(active_prefix_sort_levels(capacity), dtype=wp.int32, device=device)
        depth = [0, 0]
        capture_if = wp.capture_if

        def nested(condition, **kwargs):
            depth[0] += 1
            depth[1] = max(depth)
            capture_if(condition, **kwargs)
            depth[0] -= 1

        with mock.patch.object(wp, "capture_if", nested):
            with wp.ScopedCapture(device=device) as capture:
                for _, _, keys, values, staged in stages:
                    wp.copy(keys, staged, count=capacity)
                    wp.copy(values, source_values, count=capacity)
                radix_sort_active_prefix_group(group, count, flags)
        # One tree over the three prefix sizes and the ranked leaf serves both sorts.
        self.assertEqual(depth[1], 2)
        for active in (0, 700, 1025, 70000, capacity):
            with self.subTest(active=active):
                for source, sentinel, _, _, staged in stages:
                    padded = source.copy()
                    padded[active:] = sentinel
                    staged.assign(padded)
                count.fill_(active)
                wp.capture_launch(capture.graph)
                for source, sentinel, keys, values, _ in stages:
                    order = np.argsort(source[:active], kind="stable")
                    np.testing.assert_array_equal(keys.numpy()[:active], source[:active][order])
                    np.testing.assert_array_equal(values.numpy()[:active], order.astype(np.int32))
                    np.testing.assert_array_equal(keys.numpy()[active:capacity], sentinel)

    def test_active_prefix_sort_takes_one_branch_per_tree_level(self):
        """Ranking few keys is a leaf of the prefix-size tree, not a conditional in front of it."""
        capacity = 1 << 20
        levels = active_prefix_sort_levels(capacity)
        device = "cuda:0"
        keys = wp.zeros(2 * capacity, dtype=wp.int64, device=device)
        values = wp.zeros(2 * capacity, dtype=wp.int32, device=device)
        count = wp.zeros(1, dtype=wp.int32, device=device)
        flags = wp.zeros(levels, dtype=wp.int32, device=device)
        depth = [0, 0]
        capture_if = wp.capture_if

        def nested(condition, **kwargs):
            depth[0] += 1
            depth[1] = max(depth)
            capture_if(condition, **kwargs)
            depth[0] -= 1

        with mock.patch.object(wp, "capture_if", nested):
            with wp.ScopedCapture(device=device):
                radix_sort_active_prefix(keys, values, count, flags)
        # A replay passes one conditional node per level of a balanced tree over the five
        # prefix sizes and the ranked leaf.
        self.assertEqual(levels, 5)
        self.assertEqual(depth[1], 3)

    def test_prefix_sort_inside_a_dispatch_ranks_few_keys(self):
        """A sort over a dispatched prefix ranks few keys and radix-sorts the others."""
        capacity = 1 << 20
        prefix = capacity >> 2
        device = "cuda:0"
        rng = np.random.default_rng(5)
        source = rng.integers(0, 1 << 40, prefix, dtype=np.int64)
        sentinel = np.iinfo(np.int64).max
        keys = wp.zeros(2 * capacity, dtype=wp.int64, device=device)
        values = wp.zeros(2 * capacity, dtype=wp.int32, device=device)
        staged = wp.zeros(prefix, dtype=wp.int64, device=device)
        count = wp.zeros(1, dtype=wp.int32, device=device)
        flags = wp.zeros(active_prefix_sort_levels(capacity), dtype=wp.int32, device=device)
        source_values = wp.array(np.arange(prefix, dtype=np.int32), dtype=wp.int32, device=device)
        with wp.ScopedCapture(device=device) as capture:
            wp.copy(keys, staged, count=prefix)
            wp.copy(values, source_values, count=prefix)
            radix_sort_active_prefix(keys, values, count, flags, prefix=prefix)
        for active in (3, 1024, 1025, 70000):
            with self.subTest(active=active):
                padded = source.copy()
                padded[active:] = sentinel
                staged.assign(padded)
                count.fill_(active)
                wp.capture_launch(capture.graph)
                order = np.argsort(source[:active], kind="stable")
                np.testing.assert_array_equal(keys.numpy()[:active], source[:active][order])
                np.testing.assert_array_equal(values.numpy()[:active], order.astype(np.int32))


if __name__ == "__main__":
    unittest.main()
