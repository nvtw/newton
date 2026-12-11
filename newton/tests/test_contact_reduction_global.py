# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the global contact reduction module."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.contact_data import (
    ContactData,
    contact_sort_key_layout,
    make_contact_sort_key,
    make_contact_sort_key_with_bits,
)
from newton._src.geometry.contact_reduction import float_flip
from newton._src.geometry.contact_reduction_global import (
    CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD,
    CONTACT_ID_BITS,
    EXPORT_REDUCED_CONTACTS_BLOCK_DIM,
    SCORE_SHIFT,
    VALUES_PER_KEY,
    GlobalContactReducer,
    GlobalContactReducerData,
    contact_id_bits_for_capacity,
    create_export_marked_contacts_kernel,
    create_export_reduced_contacts_kernel,
    decode_oct,
    encode_oct,
    export_and_reduce_contact,
    export_and_reduce_contact_centered,
    export_and_reduce_contact_centered_two_spatial_depths,
    export_contact_to_buffer,
    make_contact_key,
    make_contact_value,
    make_preprune_probe,
    make_spatial_contact_value,
    unpack_contact_id,
)
from newton._src.geometry.hashtable import hashtable_find_or_insert
from newton._src.geometry.narrow_phase import ContactWriterData
from newton.tests.unittest_utils import add_function_test, get_test_devices

# =============================================================================
# Test helper functions
# =============================================================================


def get_contact_count(reducer: GlobalContactReducer) -> int:
    """Get the current number of stored contacts (test helper)."""
    return int(reducer.contact_count.numpy()[0])


def get_active_slot_count(reducer: GlobalContactReducer) -> int:
    """Get the number of active hashtable slots (test helper)."""
    return int(reducer.hashtable.active_slots.numpy()[reducer.hashtable.capacity])


def get_winning_contacts(reducer: GlobalContactReducer) -> list[int]:
    """Extract the winning contact IDs from the hashtable (test helper)."""
    values = reducer.ht_values.numpy()
    capacity = reducer.hashtable.capacity
    values_per_key = reducer.values_per_key
    contact_id_mask = (1 << reducer.contact_id_bits) - 1

    contact_ids = set()

    # Iterate over active slots
    active_slots_np = reducer.hashtable.active_slots.numpy()
    count = active_slots_np[capacity]

    for i in range(count):
        entry_idx = active_slots_np[i]
        # Slot-major layout: slot * capacity + entry_idx
        for slot in range(values_per_key):
            val = values[slot * capacity + entry_idx]
            if val != 0:
                contact_id = val & contact_id_mask
                contact_ids.add(int(contact_id))

    return sorted(contact_ids)


# =============================================================================
# Test class
# =============================================================================


class TestGlobalContactReducer(unittest.TestCase):
    """Test cases for GlobalContactReducer."""

    pass


class TestKeyConstruction(unittest.TestCase):
    """Test the key construction function."""

    pass


# =============================================================================
# Test functions
# =============================================================================


def test_basic_contact_storage(test, device):
    """Test basic contact storage and retrieval."""
    reducer = GlobalContactReducer(capacity=100, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_contact_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        _ = export_and_reduce_contact(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(1.0, 2.0, 3.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_contact_kernel,
        dim=1,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)

    # Check stored data
    position_depth = reducer.position_depth.numpy()
    test.assertTrue(np.array_equal(position_depth[0], np.zeros(4)), "Contact ID zero must remain reserved")
    pd = position_depth[1]
    test.assertAlmostEqual(pd[0], 1.0)
    test.assertAlmostEqual(pd[1], 2.0)
    test.assertAlmostEqual(pd[2], 3.0)
    test.assertAlmostEqual(pd[3], -0.01, places=5)


def test_multiple_contacts_same_pair(test, device):
    """Test that multiple contacts for same shape pair get reduced."""
    reducer = GlobalContactReducer(capacity=100, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_multiple_contacts_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        tid = wp.tid()
        # All contacts have same shape pair and similar normal (pointing up)
        # But different positions - reduction should pick spatial extremes
        x = float(tid) - 5.0  # Range from -5 to +4
        export_and_reduce_contact(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(x, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_multiple_contacts_kernel,
        dim=10,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    # All 10 contacts should be stored in buffer
    test.assertEqual(get_contact_count(reducer), 10)

    # But only a few should win hashtable slots (spatial extremes)
    winners = get_winning_contacts(reducer)
    # Should have fewer winners than total contacts due to reduction
    test.assertLess(len(winners), 10)
    test.assertGreater(len(winners), 0)


def test_different_shape_pairs(test, device):
    """Test that different shape pairs are tracked separately."""
    reducer = GlobalContactReducer(capacity=100, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_different_pairs_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        tid = wp.tid()
        # Each thread represents a different shape pair
        export_and_reduce_contact(
            shape_a=tid,
            shape_b=tid + 100,
            position=wp.vec3(0.0, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_different_pairs_kernel,
        dim=5,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    # All 5 contacts stored
    test.assertEqual(get_contact_count(reducer), 5)

    # Each shape pair should have its own winners
    winners = get_winning_contacts(reducer)
    # All 5 should win (different pairs, no competition)
    test.assertEqual(len(winners), 5)


def test_clear(test, device):
    """Test that clear resets the reducer."""
    reducer = GlobalContactReducer(capacity=100, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_one_contact_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        export_and_reduce_contact(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_one_contact_kernel,
        dim=1,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)
    test.assertGreater(len(get_winning_contacts(reducer)), 0)

    reducer.clear()

    test.assertEqual(get_contact_count(reducer), 0)
    test.assertEqual(len(get_winning_contacts(reducer)), 0)


def test_stress_many_contacts(test, device):
    """Stress test with many contacts from many shape pairs."""
    reducer = GlobalContactReducer(capacity=10000, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 2000
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def stress_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        tid = wp.tid()
        # 100 shape pairs, 50 contacts each = 5000 total
        pair_id = tid // 50
        contact_in_pair = tid % 50

        shape_a = pair_id
        shape_b = pair_id + 1000

        # Vary positions within each pair
        x = float(contact_in_pair) - 25.0
        y = float(contact_in_pair % 10) - 5.0

        # Vary normals slightly
        nx = 0.1 * float(contact_in_pair % 3)
        ny = 1.0
        nz = 0.1 * float(contact_in_pair % 5)
        n_len = wp.sqrt(nx * nx + ny * ny + nz * nz)

        export_and_reduce_contact(
            shape_a=shape_a,
            shape_b=shape_b,
            position=wp.vec3(x, y, 0.0),
            normal=wp.vec3(nx / n_len, ny / n_len, nz / n_len),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        stress_kernel,
        dim=5000,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 5000)

    winners = get_winning_contacts(reducer)
    # Should have significant reduction
    test.assertLess(len(winners), 5000)
    # But at least some winners per pair (100 pairs * some contacts)
    test.assertGreater(len(winners), 100)


def test_clear_active(test, device):
    """Verify clear_active resets active entries and permits reuse."""
    reducer = GlobalContactReducer(
        capacity=100,
        device=device,
        store_hydroelastic_data=True,
        store_moment_data=True,
    )

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_contact_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        export_and_reduce_contact(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(1.0, 2.0, 3.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    # Store one contact
    wp.launch(
        store_contact_kernel,
        dim=1,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)
    active_slots = reducer.hashtable.active_slots.numpy()
    active_count = int(active_slots[reducer.hashtable.capacity])
    test.assertGreater(active_count, 0)
    active_entries = active_slots[:active_count]

    reducer.agg_force.fill_(wp.vec3(1.0))
    reducer.agg_depth_volume.fill_(wp.vec3(1.0))
    reducer.weighted_pos_sum.fill_(wp.vec3(1.0))
    reducer.weight_sum.fill_(1.0)
    reducer.total_depth_reduced.fill_(1.0)
    reducer.total_normal_reduced.fill_(wp.vec3(1.0))
    reducer.agg_moment_unreduced.fill_(1.0)
    reducer.agg_moment_reduced.fill_(1.0)
    reducer.agg_moment2_reduced.fill_(1.0)

    # Clear active and verify
    reducer.clear_active()
    test.assertEqual(get_contact_count(reducer), 0)
    test.assertEqual(get_active_slot_count(reducer), 0)
    for values in (
        reducer.agg_force,
        reducer.agg_depth_volume,
        reducer.weighted_pos_sum,
        reducer.weight_sum,
        reducer.total_depth_reduced,
        reducer.total_normal_reduced,
        reducer.agg_moment_unreduced,
        reducer.agg_moment_reduced,
        reducer.agg_moment2_reduced,
    ):
        np.testing.assert_array_equal(values.numpy()[active_entries], 0.0)

    # Store again should work
    wp.launch(
        store_contact_kernel,
        dim=1,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)


def test_clear_active_coalesced(test, device):
    """Verify active clearing across scheduling and launch-size boundaries."""
    active_counts = (
        CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD - 1,
        CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD,
        CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD + 1,
        65537,
    )
    max_active_count = max(active_counts)
    reducer = GlobalContactReducer(
        capacity=max_active_count,
        device=device,
        store_hydroelastic_data=True,
        store_moment_data=True,
        hashtable_size_factor=1.0,
        enable_contact_reclamation=True,
    )
    ht_capacity = reducer.hashtable.capacity
    test.assertGreaterEqual(ht_capacity, max_active_count)

    vector_entry_arrays = (
        reducer.agg_force,
        reducer.agg_depth_volume,
        reducer.weighted_pos_sum,
        reducer.total_normal_reduced,
    )
    scalar_entry_arrays = (
        reducer.weight_sum,
        reducer.total_depth_reduced,
        reducer.agg_moment_unreduced,
        reducer.agg_moment_reduced,
        reducer.agg_moment2_reduced,
    )
    entry_arrays = vector_entry_arrays + scalar_entry_arrays

    for active_count in active_counts:
        with test.subTest(active_count=active_count):
            active_entries = np.arange(active_count, dtype=np.int32)
            keys = np.full(ht_capacity, np.iinfo(np.uint64).max, dtype=np.uint64)
            keys[active_entries] = np.arange(1, active_count + 1, dtype=np.uint64)
            active_slots = np.zeros(ht_capacity + 1, dtype=np.int32)
            active_slots[:active_count] = active_entries
            active_slots[ht_capacity] = active_count
            reducer.hashtable.keys.assign(keys)
            reducer.hashtable.active_slots.assign(active_slots)
            reducer.ht_values.fill_(wp.uint64(1))
            reducer.contact_count.fill_(7)
            reducer.reclaimed_contact_bits.fill_(wp.uint32(0xFFFFFFFF))
            reducer.reclaimed_contact_count.fill_(5)
            reducer.ht_insert_failures.fill_(3)
            for values in vector_entry_arrays:
                values.fill_(wp.vec3(1.0))
            for values in scalar_entry_arrays:
                values.fill_(1.0)

            reducer.clear_active()

            test.assertEqual(get_contact_count(reducer), 0)
            test.assertEqual(int(reducer.ht_insert_failures.numpy()[0]), 0)
            test.assertEqual(get_active_slot_count(reducer), 0)
            np.testing.assert_array_equal(reducer.reclaimed_contact_bits.numpy(), 0)
            test.assertEqual(int(reducer.reclaimed_contact_count.numpy()[0]), 0)
            np.testing.assert_array_equal(
                reducer.hashtable.keys.numpy()[active_entries],
                np.full(active_count, np.iinfo(np.uint64).max, dtype=np.uint64),
            )
            cleared_values = reducer.ht_values.numpy().reshape(reducer.values_per_key, ht_capacity)[:, active_entries]
            np.testing.assert_array_equal(cleared_values, 0)
            for values in entry_arrays:
                np.testing.assert_array_equal(values.numpy()[active_entries], 0.0)


def test_export_reduced_contacts_kernel(test, device):
    """Reset reused export flags while storing reduced contacts."""
    reducer = GlobalContactReducer(capacity=100, device=device)
    reducer.exported_flags.fill_(1)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    # Define a simple writer function
    @wp.func
    def test_writer(contact_data: ContactData, writer_data: ContactWriterData, output_index: int):
        idx = wp.atomic_add(writer_data.contact_count, 0, 1)
        if idx < writer_data.contact_max:
            writer_data.contact_pair[idx] = wp.vec2i(contact_data.shape_a, contact_data.shape_b)
            writer_data.contact_position[idx] = contact_data.contact_point_center
            writer_data.contact_normal[idx] = contact_data.contact_normal_a_to_b
            writer_data.contact_penetration[idx] = contact_data.contact_distance

    # Create the export kernel
    export_kernel = create_export_reduced_contacts_kernel(test_writer)
    export_marked_kernel = create_export_marked_contacts_kernel(test_writer)

    # Store some contacts
    @wp.kernel(module="unique")
    def store_contacts_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        tid = wp.tid()
        # Different shape pairs so all contacts win
        export_and_reduce_contact(
            shape_a=tid,
            shape_b=tid + 100,
            position=wp.vec3(float(tid), 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_contacts_kernel,
        dim=5,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    @wp.kernel(module="unique")
    def store_roundoff_duplicate_winners_kernel(reducer_data: GlobalContactReducerData):
        contact_a = export_contact_to_buffer(
            shape_a=10,
            shape_b=110,
            position=wp.vec3(0.01, 0.02, 0.03),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=30,
            reducer_data=reducer_data,
        )
        contact_b = export_contact_to_buffer(
            shape_a=10,
            shape_b=110,
            position=wp.vec3(0.010000000707805157, 0.02, 0.03),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=20,
            reducer_data=reducer_data,
        )
        contact_c = export_contact_to_buffer(
            shape_a=10,
            shape_b=110,
            position=wp.vec3(0.010000004433095455, 0.02, 0.03),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=10,
            reducer_data=reducer_data,
        )
        entry_idx = hashtable_find_or_insert(
            make_contact_key(10, 110, 0), reducer_data.ht_keys, reducer_data.ht_active_slots
        )
        reducer_data.ht_values[entry_idx] = make_contact_value(1.0, 30, contact_a, reducer_data.contact_id_bits)

        sentinel_entry_idx = hashtable_find_or_insert(
            make_contact_key(11, 111, 0), reducer_data.ht_keys, reducer_data.ht_active_slots
        )
        reducer_data.ht_values[sentinel_entry_idx] = make_contact_value(2.0, 0, 0, reducer_data.contact_id_bits)
        reducer_data.ht_values[reducer_data.ht_capacity + entry_idx] = make_contact_value(
            1.0, 20, contact_b, reducer_data.contact_id_bits
        )
        reducer_data.ht_values[2 * reducer_data.ht_capacity + entry_idx] = make_contact_value(
            1.0, 10, contact_c, reducer_data.contact_id_bits
        )
        reducer_data.ht_values[3 * reducer_data.ht_capacity + entry_idx] = make_contact_value(
            1.0, 30, contact_a, reducer_data.contact_id_bits
        )

        distinct_entry_idx = hashtable_find_or_insert(
            make_contact_key(12, 112, 0), reducer_data.ht_keys, reducer_data.ht_active_slots
        )
        for slot in range(wp.static(VALUES_PER_KEY)):
            contact_id = export_contact_to_buffer(
                shape_a=12,
                shape_b=112,
                position=wp.vec3(20.0 + float(slot), 0.0, 0.0),
                normal=wp.vec3(0.0, 1.0, 0.0),
                depth=-0.01,
                fingerprint=100 + slot,
                reducer_data=reducer_data,
            )
            reducer_data.ht_values[slot * reducer_data.ht_capacity + distinct_entry_idx] = make_contact_value(
                1.0, 100 + slot, contact_id, reducer_data.contact_id_bits
            )

    wp.launch(store_roundoff_duplicate_winners_kernel, dim=1, inputs=[reducer_data], device=device)

    # Prepare output buffers
    max_output = 100
    contact_pair_out = wp.zeros(max_output, dtype=wp.vec2i, device=device)
    contact_position_out = wp.zeros(max_output, dtype=wp.vec3, device=device)
    contact_normal_out = wp.zeros(max_output, dtype=wp.vec3, device=device)
    contact_penetration_out = wp.zeros(max_output, dtype=float, device=device)
    contact_count_out = wp.zeros(1, dtype=int, device=device)
    contact_tangent_out = wp.zeros(0, dtype=wp.vec3, device=device)

    # Create dummy shape_data for thickness lookup
    num_shapes = 200
    shape_types = wp.zeros(num_shapes, dtype=int, device=device)  # Shape types (0 = PLANE, doesn't affect test)
    shape_data = wp.zeros(num_shapes, dtype=wp.vec4, device=device)
    shape_data_np = shape_data.numpy()
    for i in range(num_shapes):
        shape_data_np[i] = [1.0, 1.0, 1.0, 0.01]  # scale xyz, thickness
    shape_data = wp.array(shape_data_np, dtype=wp.vec4, device=device)

    # Create per-shape contact margins
    shape_gap = wp.full(num_shapes, 0.01, dtype=wp.float32, device=device)

    writer_data = ContactWriterData()
    writer_data.contact_max = max_output
    writer_data.contact_count = contact_count_out
    writer_data.contact_pair = contact_pair_out
    writer_data.contact_position = contact_position_out
    writer_data.contact_normal = contact_normal_out
    writer_data.contact_penetration = contact_penetration_out
    writer_data.contact_tangent = contact_tangent_out

    # One block must reuse its shared duplicate-bit tile for every active entry.
    total_blocks = 1

    def launch_export(reducer, deterministic=0):
        wp.launch_tiled(
            export_kernel,
            dim=total_blocks,
            inputs=[
                reducer.hashtable.keys,
                reducer.ht_values,  # Values are now managed by GlobalContactReducer
                reducer.hashtable.active_slots,
                reducer.position_depth,
                reducer.normal,
                reducer.shape_pairs,
                reducer.contact_fingerprints,
                reducer.exported_flags,
                shape_types,
                shape_data,
                shape_gap,
                writer_data,
                total_blocks,
                int(not device.is_cpu),
                deterministic,
                reducer.contact_id_bits,
            ],
            device=device,
            block_dim=EXPORT_REDUCED_CONTACTS_BLOCK_DIM,
        )
        if deterministic:
            wp.launch(
                export_marked_kernel,
                dim=total_blocks,
                inputs=[reducer.get_data_struct(), shape_types, shape_data, shape_gap, writer_data, total_blocks],
                device=device,
            )

    def launch_and_verify(deterministic=0):
        launch_export(reducer, deterministic)
        # ID zero is skipped, leaving five distinct pairs plus one representative
        # from the numerically equivalent winner pair and all seven geometrically
        # distinct contacts from one hashtable entry.
        num_exported = int(contact_count_out.numpy()[0])
        test.assertEqual(num_exported, 13)
        pairs = contact_pair_out.numpy()[:num_exported]
        positions = contact_position_out.numpy()[:num_exported]
        duplicate_pair = np.nonzero((pairs[:, 0] == 10) & (pairs[:, 1] == 110))[0]
        test.assertEqual(len(duplicate_pair), 1)
        test.assertEqual(positions[duplicate_pair[0], 0], np.float32(0.010000004433095455))

        distinct_pair = np.nonzero((pairs[:, 0] == 12) & (pairs[:, 1] == 112))[0]
        test.assertEqual(len(distinct_pair), VALUES_PER_KEY)
        np.testing.assert_array_equal(np.sort(positions[distinct_pair, 0]), np.arange(20.0, 27.0, dtype=np.float32))

    launch_and_verify()
    for i in range(10):
        reducer.exported_flags.zero_()
        contact_count_out.zero_()
        # Both export modes write the same contacts.
        launch_and_verify(deterministic=i % 2)

    @wp.kernel(enable_backward=False, module="unique")
    def store_outer_contact_kernel(data: GlobalContactReducerData):
        position = wp.vec3(0.25, 0.0, 0.5)
        export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=2,
            shape_b=102,
            position=position,
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=0.01,
            fingerprint=2,
            centered_position=position,
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.02,
            position_local=position,
            aabb_lower_voxel=wp.vec3(-1.0),
            aabb_upper_voxel=wp.vec3(1.0),
            voxel_res=wp.vec3i(4),
            reducer_data=data,
        )

    # Reserve the low IDs without populating them so a truncated ID cannot
    # accidentally identify the right contact. Only prioritized slots can win.
    first_wide_id = 1 << CONTACT_ID_BITS
    wide = GlobalContactReducer(capacity=first_wide_id, device=device, deterministic=True, hashtable_size_factor=0.001)
    wide.contact_count.fill_(first_wide_id - 1)
    contact_count_out.zero_()
    wp.launch(store_outer_contact_kernel, dim=1, inputs=[wide.get_data_struct()], device=device)
    launch_export(wide, deterministic=1)
    test.assertEqual(int(contact_count_out.numpy()[0]), 1)
    np.testing.assert_array_equal(contact_pair_out.numpy()[0], [2, 102])
    np.testing.assert_array_equal(contact_position_out.numpy()[0], [0.25, 0.0, 0.5])

    # Two separated contacts of one shape pair, as from triangles 0 and 262144
    # of a mesh. A convex-triangle contact has the fingerprint
    # ((tri_idx << 1) | 1) << 3, which needs bit 22 to tell these apart. Their
    # scores differ only in the lowest bit the compact layout keeps.
    fingerprint_a = ((0 << 1) | 1) << 3
    fingerprint_b = ((262144 << 1) | 1) << 3
    score_lo = int(_float_flip_np(np.array([-0.01], dtype=np.float32))[0]) & ~((1 << (SCORE_SHIFT + 1)) - 1)
    depth_a, depth_b = -_ifloat_flip_np(np.array([score_lo | (1 << SCORE_SHIFT), score_lo], dtype=np.uint32))

    @wp.kernel(enable_backward=False, module="unique")
    def store_tied_contacts_kernel(
        data: GlobalContactReducerData, depths: wp.array[float], fingerprints: wp.array[int]
    ):
        # One thread inserts both contacts, so the insertion order is fixed.
        for i in range(2):
            export_and_reduce_contact_centered(
                shape_a=3,
                shape_b=103,
                position=wp.vec3(0.25 + 0.05 * float(fingerprints[i] >> 22), 0.0, 0.0),
                normal=wp.vec3(0.0, 1.0, 0.0),
                depth=depths[i],
                fingerprint=fingerprints[i],
                centered_position=wp.vec3(0.0),
                X_ws_voxel_shape=wp.transform_identity(),
                aabb_lower_voxel=wp.vec3(-1.0),
                aabb_upper_voxel=wp.vec3(1.0),
                voxel_res=wp.vec3i(4),
                reducer_data=data,
            )

    def export_tied_winner(capacity, depths, fingerprints):
        tied = GlobalContactReducer(capacity=capacity, device=device, deterministic=True, hashtable_size_factor=0.001)
        tied.contact_count.fill_(capacity - 2)
        contact_count_out.zero_()
        wp.launch(
            store_tied_contacts_kernel,
            dim=1,
            inputs=[
                tied.get_data_struct(),
                wp.array(depths, dtype=float, device=device),
                wp.array(fingerprints, dtype=int, device=device),
            ],
            device=device,
        )
        launch_export(tied, deterministic=1)
        test.assertEqual(int(contact_count_out.numpy()[0]), 1)
        np.testing.assert_array_equal(contact_pair_out.numpy()[0], [3, 103])
        return float(contact_position_out.numpy()[0][0])

    # In the compact layout triangle 0 has the better score. With wider IDs the
    # scores tie and the larger fingerprint, triangle 262144, must win in
    # either insertion order.
    for capacity, winner_x in ((first_wide_id - 1, 0.25), (first_wide_id, 0.3)):
        for order in ((0, 1), (1, 0)):
            with test.subTest(capacity=capacity, order=order):
                depths = [(depth_a, depth_b)[i] for i in order]
                fingerprints = [(fingerprint_a, fingerprint_b)[i] for i in order]
                test.assertAlmostEqual(export_tied_winner(capacity, depths, fingerprints), winner_x, places=6)


def test_key_uniqueness(test, device):
    """Test that different inputs produce different keys."""

    @wp.kernel(module="unique")
    def compute_keys_kernel(
        keys_out: wp.array[wp.uint64],
    ):
        # Test various combinations
        keys_out[0] = make_contact_key(0, 1, 0)
        keys_out[1] = make_contact_key(1, 0, 0)  # Swapped shapes
        keys_out[2] = make_contact_key(0, 1, 1)  # Different bin
        keys_out[3] = make_contact_key(100, 200, 10)  # Larger values
        keys_out[4] = make_contact_key(0, 1, 0)  # Duplicate

    keys = wp.zeros(5, dtype=wp.uint64, device=device)
    wp.launch(compute_keys_kernel, dim=1, inputs=[keys], device=device)

    keys_np = keys.numpy()
    # First 4 keys should be unique
    test.assertEqual(len(set(keys_np[:4])), 4)
    # 5th key is duplicate of 1st
    test.assertEqual(keys_np[0], keys_np[4])


def test_oct_encode_decode_roundtrip(test, device):
    """Validate octahedral normal encode/decode round-trip accuracy.

    Args:
        test: Unittest-style assertion helper.
        device: Warp device under test.
    """

    @wp.kernel(module="unique")
    def roundtrip_error_kernel(normals: wp.array[wp.vec3], errors: wp.array[wp.float32]):
        tid = wp.tid()
        n = wp.normalize(normals[tid])
        decoded = decode_oct(encode_oct(n))
        errors[tid] = wp.length(decoded - n)

    normals_np = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.5],
            [0.2, -0.7, -0.68],
            [-0.35, -0.12, -0.93],
            [0.0001, 1.0, -0.0002],
            [-0.9, 0.3, -0.3],
        ],
        dtype=np.float32,
    )

    normals = wp.array(normals_np, dtype=wp.vec3, device=device)
    errors = wp.empty(normals.shape[0], dtype=wp.float32, device=device)
    wp.launch(roundtrip_error_kernel, dim=normals.shape[0], inputs=[normals, errors], device=device)

    max_error = float(np.max(errors.numpy()))
    test.assertLess(max_error, 1.0e-5, f"Expected oct encode/decode max error < 1e-5, got {max_error:.3e}")


def test_centered_basic_storage_and_reduction(test, device):
    """Test that export_and_reduce_contact_centered stores and reduces contacts correctly."""
    reducer = GlobalContactReducer(capacity=200, device=device)

    @wp.kernel(module="unique")
    def store_centered_contacts_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        x = float(tid) - 10.0
        position = wp.vec3(x, 0.0, 0.0)
        normal = wp.vec3(0.0, 1.0, 0.0)
        depth = -0.01

        centered_position = position
        X_ws_shape = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        aabb_lower = wp.vec3(-15.0, -5.0, -5.0)
        aabb_upper = wp.vec3(15.0, 5.0, 5.0)
        voxel_res = wp.vec3i(4, 4, 4)

        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=position,
            normal=normal,
            depth=depth,
            fingerprint=0,
            centered_position=centered_position,
            X_ws_voxel_shape=X_ws_shape,
            aabb_lower_voxel=aabb_lower,
            aabb_upper_voxel=aabb_upper,
            voxel_res=voxel_res,
            reducer_data=reducer_data,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(store_centered_contacts_kernel, dim=20, inputs=[reducer_data], device=device)

    contact_count = get_contact_count(reducer)
    test.assertGreater(contact_count, 0, "At least one contact should be stored")

    winners = get_winning_contacts(reducer)
    test.assertGreater(len(winners), 0, "At least one contact should win a slot")
    test.assertLess(len(winners), 20, "Reduction should produce fewer winners than inputs")


def test_centered_two_spatial_depths_prefers_inner_then_outer(test, device):
    """Test that directional lanes prefer inner contacts and keep outer fallbacks."""

    @wp.kernel(module="unique")
    def store_two_depth_contact_kernel(
        reducer_data: GlobalContactReducerData,
        x: float,
        depth: float,
        fingerprint: int,
    ):
        position = wp.vec3(x, 0.0, 0.0)
        normal = wp.vec3(0.0, 1.0, 0.0)

        export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=0,
            shape_b=1,
            position=position,
            normal=normal,
            depth=depth,
            fingerprint=fingerprint,
            centered_position=position,
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.1,
            position_local=position,
            aabb_lower_voxel=wp.vec3(-1.0, -1.0, -1.0),
            aabb_upper_voxel=wp.vec3(1.0, 1.0, 1.0),
            voxel_res=wp.vec3i(1, 1, 1),
            reducer_data=reducer_data,
        )

    for deterministic in (False, True):
        mode = "deterministic" if deterministic else "fast"
        reducer = GlobalContactReducer(capacity=200, device=device, deterministic=deterministic)
        reducer_data = reducer.get_data_struct()

        wp.launch(
            store_two_depth_contact_kernel,
            dim=1,
            inputs=[reducer_data, 0.0, -0.01, 1],
            device=device,
        )
        test.assertEqual(get_contact_count(reducer), 1, mode)

        wp.launch(
            store_two_depth_contact_kernel,
            dim=1,
            inputs=[reducer_data, 0.1, 0.05, 2],
            device=device,
        )

        test.assertEqual(get_contact_count(reducer), 1, mode)
        winners = get_winning_contacts(reducer)
        fingerprints = {int(reducer.contact_fingerprints.numpy()[cid]) for cid in winners}
        test.assertIn(1, fingerprints, f"Inner contact should win over an outer directional contact ({mode})")
        test.assertNotIn(2, fingerprints, f"Outer directional contact should be a fallback only ({mode})")
        test.assertEqual(get_active_slot_count(reducer), 2, f"Only normal and voxel entries should be active ({mode})")

        outer_reducer = GlobalContactReducer(capacity=200, device=device, deterministic=deterministic)
        outer_reducer_data = outer_reducer.get_data_struct()
        wp.launch(
            store_two_depth_contact_kernel,
            dim=1,
            inputs=[outer_reducer_data, 0.1, 0.05, 2],
            device=device,
        )

        test.assertEqual(get_contact_count(outer_reducer), 1, mode)
        outer_winners = get_winning_contacts(outer_reducer)
        outer_fingerprints = {int(outer_reducer.contact_fingerprints.numpy()[cid]) for cid in outer_winners}
        test.assertIn(2, outer_fingerprints, f"Outer contact should win when no inner contact exists ({mode})")


def test_centered_two_spatial_depths_voxel_only_claim(test, device):
    """A contact without a normal-slot win may claim an unpublished voxel entry; later ties allocate nothing."""

    @wp.kernel(module="unique")
    def reduce_kernel(
        reducer_data: GlobalContactReducerData,
        position_local: wp.vec3,
        fingerprint: int,
        result: wp.array[wp.int32],
    ):
        # Identical normal-bin scores for every call: the callers use descending
        # fingerprints, so only the first wins the normal slots. ``position_local`` selects
        # the voxel group (resolution 8 along x: cells 0-6 share group 0, cell 7 is group 1).
        result[0] = export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=fingerprint,
            centered_position=wp.vec3(0.0),
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.1,
            position_local=position_local,
            aabb_lower_voxel=wp.vec3(-1.0),
            aabb_upper_voxel=wp.vec3(1.0),
            voxel_res=wp.vec3i(8, 1, 1),
            reducer_data=reducer_data,
        )

    reducer = GlobalContactReducer(capacity=8, device=device, enable_contact_reclamation=True)
    result = wp.zeros(1, dtype=wp.int32, device=device)

    def run(position_local, fingerprint):
        wp.launch(
            reduce_kernel,
            dim=1,
            inputs=[reducer.get_data_struct(), position_local, fingerprint],
            outputs=[result],
            device=device,
        )
        return int(result.numpy()[0])

    # First contact wins every normal slot and publishes voxel group 0.
    test.assertEqual(run(wp.vec3(-0.99, 0.0, 0.0), 3), 1)
    test.assertEqual(get_contact_count(reducer), 1)
    test.assertEqual(get_active_slot_count(reducer), 2)

    # Same scores and a lower fingerprint, so no normal-slot win, but voxel group 1 is unpublished:
    # the contact allocates an ID and claims that voxel slot.
    test.assertEqual(run(wp.vec3(0.99, 0.0, 0.0), 2), 2)
    test.assertEqual(get_contact_count(reducer), 2)
    test.assertEqual(get_active_slot_count(reducer), 3)
    test.assertEqual(get_winning_contacts(reducer), [1, 2])

    # Once the voxel entry exists, a contact whose tie-breaking fingerprint is
    # lower loses everywhere and must
    # not allocate an ID.
    test.assertEqual(run(wp.vec3(0.99, 0.0, 0.0), 1), -1)
    test.assertEqual(get_contact_count(reducer), 2)
    test.assertEqual(get_active_slot_count(reducer), 3)
    test.assertEqual(get_winning_contacts(reducer), [1, 2])
    test.assertEqual(int(reducer.reclaimed_contact_bits.numpy().sum()), 0)


def test_centered_two_spatial_depths_full_buffer_does_not_publish_voxel_key(test, device):
    """Avoid publishing a voxel key when contact allocation is exhausted."""

    @wp.kernel(module="unique")
    def exhaust_then_reduce_kernel(reducer_data: GlobalContactReducerData, result: wp.array[wp.int32]):
        export_contact_to_buffer(
            shape_a=10,
            shape_b=11,
            position=wp.vec3(0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=1,
            reducer_data=reducer_data,
        )
        result[0] = export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=2,
            centered_position=wp.vec3(0.0),
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.1,
            position_local=wp.vec3(0.0),
            aabb_lower_voxel=wp.vec3(-1.0),
            aabb_upper_voxel=wp.vec3(1.0),
            voxel_res=wp.vec3i(1),
            reducer_data=reducer_data,
        )

    reducer = GlobalContactReducer(capacity=1, device=device)
    result = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(exhaust_then_reduce_kernel, dim=1, inputs=[reducer.get_data_struct()], outputs=[result], device=device)

    test.assertEqual(int(result.numpy()[0]), -1)
    test.assertEqual(get_contact_count(reducer), 1)
    test.assertEqual(get_active_slot_count(reducer), 1)
    test.assertEqual(int(reducer.ht_insert_failures.numpy()[0]), 0)
    test.assertEqual(get_winning_contacts(reducer), [])


def test_centered_different_pairs_independent(test, device):
    """Test that different shape pairs are tracked independently in centered reduction."""
    reducer = GlobalContactReducer(capacity=200, device=device)

    @wp.kernel(module="unique")
    def store_different_pairs_centered_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        X_ws_shape = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        aabb_lower = wp.vec3(-5.0, -5.0, -5.0)
        aabb_upper = wp.vec3(5.0, 5.0, 5.0)
        voxel_res = wp.vec3i(4, 4, 4)

        export_and_reduce_contact_centered(
            shape_a=tid,
            shape_b=tid + 100,
            position=wp.vec3(0.0, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            centered_position=wp.vec3(0.0, 0.0, 0.0),
            X_ws_voxel_shape=X_ws_shape,
            aabb_lower_voxel=aabb_lower,
            aabb_upper_voxel=aabb_upper,
            voxel_res=voxel_res,
            reducer_data=reducer_data,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(store_different_pairs_centered_kernel, dim=5, inputs=[reducer_data], device=device)

    test.assertEqual(get_contact_count(reducer), 5)
    winners = get_winning_contacts(reducer)
    test.assertEqual(len(winners), 5, "Each unique shape pair should have its own winner")


def test_centered_deepest_wins_max_depth_slot(test, device):
    """Test that the deepest contact always wins the max-depth slot."""
    reducer = GlobalContactReducer(capacity=200, device=device)

    @wp.kernel(module="unique")
    def store_varying_depth_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        depth = -0.001 * float(tid + 1)
        X_ws_shape = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        aabb_lower = wp.vec3(-5.0, -5.0, -5.0)
        aabb_upper = wp.vec3(5.0, 5.0, 5.0)

        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=depth,
            fingerprint=0,
            centered_position=wp.vec3(0.0, 0.0, 0.0),
            X_ws_voxel_shape=X_ws_shape,
            aabb_lower_voxel=aabb_lower,
            aabb_upper_voxel=aabb_upper,
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=reducer_data,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(store_varying_depth_kernel, dim=10, inputs=[reducer_data], device=device)

    deepest_depth = -0.01  # tid=9 → depth = -0.001 * 10 = -0.01

    winners = get_winning_contacts(reducer)
    test.assertGreater(len(winners), 0)

    best_depth = 0.0
    for cid in winners:
        pd = reducer.position_depth.numpy()[cid]
        if pd[3] < best_depth:
            best_depth = pd[3]
    test.assertAlmostEqual(best_depth, deepest_depth, places=5, msg="Deepest contact should be among winners")


def test_centered_coincident_normal_coverage(test, device):
    """Reduce a coincident contact cloud to twelve representatives spanning the sphere."""
    rng = np.random.default_rng(42)
    normals_np = rng.standard_normal((256, 3)).astype(np.float32)
    normals_np /= np.linalg.norm(normals_np, axis=1, keepdims=True)
    normals = wp.array(normals_np, dtype=wp.vec3, device=device)
    reducer = GlobalContactReducer(capacity=512, device=device)

    @wp.kernel(module="unique")
    def store_normal_cloud(normals: wp.array[wp.vec3], data: GlobalContactReducerData):
        tid = wp.tid()
        # Separated candidates exercise normal depth coverage without footprint
        # winners. Coincident positions share one voxel, so it adds no winner.
        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0),
            normal=normals[tid],
            depth=0.001 + float(tid) * 0.000001,
            fingerprint=tid,
            centered_position=wp.vec3(0.0),
            X_ws_voxel_shape=wp.transform_identity(),
            aabb_lower_voxel=wp.vec3(-1.0),
            aabb_upper_voxel=wp.vec3(1.0),
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=data,
        )

    wp.launch(store_normal_cloud, dim=len(normals_np), inputs=[normals, reducer.get_data_struct()], device=device)
    winners = get_winning_contacts(reducer)
    test.assertEqual(len(winners), 12)
    fingerprints = reducer.contact_fingerprints.numpy()[winners]
    retained_normals = normals_np[fingerprints]
    for axis in np.concatenate((np.eye(3), -np.eye(3))):
        test.assertGreater(float(np.max(retained_normals @ axis)), 0.5)


def test_centered_pre_pruning_reduces_buffer_usage(test, device):
    """Verify pre-pruning skips dominated contacts, reducing buffer allocations.

    First stores strong contacts at spatial extremes, then stores many weak
    dominated contacts in small sequential batches (with synchronize between
    them so earlier writes are visible to later pre-prune reads).
    """
    reducer = GlobalContactReducer(capacity=1000, device=device)
    reducer_data = reducer.get_data_struct()

    @wp.kernel(module="unique")
    def store_extreme_contacts_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        positions = wp.vec3(0.0, 0.0, 0.0)
        if tid == 0:
            positions = wp.vec3(-10.0, 0.0, 0.0)
        elif tid == 1:
            positions = wp.vec3(10.0, 0.0, 0.0)
        elif tid == 2:
            positions = wp.vec3(0.0, 0.0, -10.0)
        else:
            positions = wp.vec3(0.0, 0.0, 10.0)

        X_ws = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=positions,
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.5,
            fingerprint=0,
            centered_position=positions,
            X_ws_voxel_shape=X_ws,
            aabb_lower_voxel=wp.vec3(-15.0, -5.0, -15.0),
            aabb_upper_voxel=wp.vec3(15.0, 5.0, 15.0),
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=reducer_data,
        )

    wp.launch(store_extreme_contacts_kernel, dim=4, inputs=[reducer_data], device=device)
    count_after_extremes = get_contact_count(reducer)
    test.assertEqual(count_after_extremes, 4)

    @wp.kernel(module="unique")
    def store_one_dominated_contact_kernel(
        reducer_data: GlobalContactReducerData,
        x_offset: float,
        fingerprint: int,
    ):
        X_ws = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(x_offset, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.001,
            fingerprint=fingerprint,
            centered_position=wp.vec3(x_offset, 0.0, 0.0),
            X_ws_voxel_shape=X_ws,
            aabb_lower_voxel=wp.vec3(-15.0, -5.0, -15.0),
            aabb_upper_voxel=wp.vec3(15.0, 5.0, 15.0),
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=reducer_data,
        )

    # Launch dominated contacts one at a time with synchronize so pre-prune
    # reads see prior writes (avoids GPU warp-level race conditions).
    total_dominated = 20
    for i in range(total_dominated):
        x = float(i) * 0.1 - 1.0
        wp.launch(
            store_one_dominated_contact_kernel,
            dim=1,
            # Descending fingerprints: equal-score ties go to the earlier contact.
            inputs=[reducer_data, x, total_dominated - i],
            device=device,
        )
        wp.synchronize()

    count_after_dominated = get_contact_count(reducer)
    new_allocations = count_after_dominated - count_after_extremes

    # Sequential dominated contacts should mostly be pruned: shallower depth
    # (-0.001 vs -0.5) and interior positions ([-1, 1] vs ±10).
    test.assertLess(
        new_allocations,
        total_dominated,
        f"Pre-pruning should skip some dominated contacts, but {new_allocations}/{total_dominated} were allocated",
    )


# =============================================================================
# Float-flip precision tests
# =============================================================================


@wp.func_native("""
uint32_t mask = ((u >> 31) - 1) | 0x80000000;
uint32_t i = u ^ mask;
return reinterpret_cast<float&>(i);
""")
def ifloat_flip(u: wp.uint32) -> float: ...


@wp.kernel(enable_backward=False)
def float_flip_roundtrip_kernel(
    values_in: wp.array[float],
    values_out: wp.array[float],
    truncated_out: wp.array[wp.uint32],
    score_shift: int,
):
    """Apply float_flip, clear low bits, then ifloat_flip to measure precision loss."""
    tid = wp.tid()
    f = values_in[tid]
    flipped = float_flip(f)
    truncated = (flipped >> wp.uint32(score_shift)) << wp.uint32(score_shift)
    reconstructed = ifloat_flip(truncated)
    values_out[tid] = reconstructed
    truncated_out[tid] = truncated


class TestFloatFlipPrecision(unittest.TestCase):
    """Test float_flip / ifloat_flip roundtrip precision with the SCORE_SHIFT used in contact reduction."""

    pass


def test_float_flip_roundtrip_precision(test, device):
    """Validate that ifloat_flip((float_flip(f) >> SCORE_SHIFT) << SCORE_SHIFT) preserves
    order and maintains relative precision ~2^-(23-SCORE_SHIFT)."""
    score_shift = SCORE_SHIFT
    mantissa_bits_kept = 23 - score_shift
    max_relative_error = 2.0 ** (-mantissa_bits_kept)  # ~1.22e-4

    # --- Build test values spanning actual score ranges ---
    # Depth scores: -depth in [0.0001, 0.1]
    depth_scores = np.linspace(0.0001, 0.1, 200, dtype=np.float32)
    # Spatial scores: dot(pos_2d, dir_2d) in [-10, +10]
    spatial_scores = np.linspace(-10.0, 10.0, 600, dtype=np.float32)
    # Dense sweep around 1.0 to probe distinguishability
    dense_sweep = np.linspace(0.999, 1.001, 100, dtype=np.float32)
    # Edge cases
    edge_cases = np.array(
        [0.0, -0.0, 1e-6, -1e-6, 1e-4, -1e-4, 1.0, -1.0, 100.0, -100.0],
        dtype=np.float32,
    )

    all_values = np.concatenate([depth_scores, spatial_scores, dense_sweep, edge_cases])
    n = len(all_values)

    values_in = wp.array(all_values, dtype=float, device=device)
    values_out = wp.zeros(n, dtype=float, device=device)
    truncated_out = wp.zeros(n, dtype=wp.uint32, device=device)

    wp.launch(
        float_flip_roundtrip_kernel,
        dim=n,
        inputs=[values_in, values_out, truncated_out, score_shift],
        device=device,
    )

    orig = all_values
    recon = values_out.numpy()
    trunc = truncated_out.numpy()

    # --- 1. Roundtrip for +0.0 (positive zero roundtrips exactly;
    #     -0.0 maps to a tiny negative via float_flip, which is fine) ---
    pos_zero_mask = (orig == 0.0) & ~np.signbit(orig)
    if np.any(pos_zero_mask):
        test.assertTrue(
            np.all(recon[pos_zero_mask] == 0.0),
            "Positive zero must roundtrip exactly",
        )

    # --- 2. Relative error bound ---
    nonzero_mask = np.abs(orig) > 1e-30
    rel_err = np.abs(recon[nonzero_mask] - orig[nonzero_mask]) / np.abs(orig[nonzero_mask])
    worst_rel = float(np.max(rel_err))
    test.assertLessEqual(
        worst_rel,
        max_relative_error,
        f"Worst relative error {worst_rel:.6e} exceeds 2^-{mantissa_bits_kept} = {max_relative_error:.6e}",
    )

    # --- 3. Order preservation (monotonicity) ---
    sorted_idx = np.argsort(orig)
    sorted_orig = orig[sorted_idx]
    sorted_trunc = trunc[sorted_idx]
    violations = 0
    for i in range(len(sorted_orig) - 1):
        if sorted_orig[i] < sorted_orig[i + 1] and sorted_trunc[i] > sorted_trunc[i + 1]:
            violations += 1
    test.assertEqual(violations, 0, f"Order violations: {violations}")

    # --- 4. Distinguishability at the precision floor ---
    # Two values separated by more than 2^-(mantissa_bits_kept) relative
    # to their magnitude must produce different truncated values.
    base = np.float32(1.0)
    eps_distinguishable = np.float32(2.0 ** (-mantissa_bits_kept + 1))  # 2x the LSB
    pair = np.array([base, base + eps_distinguishable], dtype=np.float32)
    pair_in = wp.array(pair, dtype=float, device=device)
    pair_out = wp.zeros(2, dtype=float, device=device)
    pair_trunc = wp.zeros(2, dtype=wp.uint32, device=device)
    wp.launch(
        float_flip_roundtrip_kernel,
        dim=2,
        inputs=[pair_in, pair_out, pair_trunc, score_shift],
        device=device,
    )
    t = pair_trunc.numpy()
    test.assertNotEqual(
        int(t[0]),
        int(t[1]),
        f"Values {pair[0]} and {pair[1]} (eps={eps_distinguishable:.6e}) must produce different truncated values",
    )

    # --- 5. Sign correctness: all negatives map below all positives ---
    neg_mask = orig < 0
    pos_mask = orig > 0
    if np.any(neg_mask) and np.any(pos_mask):
        max_neg_trunc = int(np.max(trunc[neg_mask]))
        min_pos_trunc = int(np.min(trunc[pos_mask]))
        test.assertLess(
            max_neg_trunc,
            min_pos_trunc,
            "All negative truncated values must be less than all positive truncated values",
        )


def test_float_flip_exact_inverse(test, device):
    """Verify ifloat_flip(float_flip(f)) == f exactly (no truncation)."""
    values = np.array(
        [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 3.14159, -2.71828, 1e-6, -1e-6, 1e6, -1e6, 42.0],
        dtype=np.float32,
    )
    n = len(values)
    values_in = wp.array(values, dtype=float, device=device)
    values_out = wp.zeros(n, dtype=float, device=device)
    truncated_out = wp.zeros(n, dtype=wp.uint32, device=device)

    # Use score_shift=0 for exact roundtrip (no bits cleared)
    wp.launch(
        float_flip_roundtrip_kernel,
        dim=n,
        inputs=[values_in, values_out, truncated_out, 0],
        device=device,
    )

    orig = values
    recon = values_out.numpy()
    for i in range(n):
        test.assertEqual(
            orig[i],
            recon[i],
            f"Exact roundtrip failed for {orig[i]}: got {recon[i]}",
        )


# =============================================================================
# make_contact_sort_key tests
# =============================================================================


class TestMakeContactSortKey(unittest.TestCase):
    """Test make_contact_sort_key bit layout and ordering."""

    pass


def test_sort_key_layout(test, device):
    """Pack shape indices into the key while they fit; past that, sort by a separate pair key."""
    del device
    for shape_count, sub_key_bits, expected in (
        (0, 23, (1, False)),
        (2, 23, (1, False)),
        (3, 23, (2, False)),
        (256, 23, (8, False)),
        (32768, 23, (15, False)),
        (1 << 20, 23, (20, False)),
        ((1 << 20) + 1, 3, (21, False)),
        (1 << 30, 3, (30, False)),
        ((1 << 20) + 1, 23, (21, True)),
        ((1 << 30) + 1, 3, (31, True)),
        (1 << 31, 23, (31, True)),
    ):
        test.assertEqual(contact_sort_key_layout(shape_count, sub_key_bits), expected)


@wp.kernel(enable_backward=False)
def _sort_key_kernel(
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    sub_key: wp.array[int],
    keys_out: wp.array[wp.int64],
    shape_index_bits: int,
):
    tid = wp.tid()
    keys_out[tid] = make_contact_sort_key(shape_a[tid], shape_b[tid], sub_key[tid], shape_index_bits)


@wp.kernel(enable_backward=False)
def _compact_sort_key_kernel(
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    sub_key: wp.array[int],
    keys_out: wp.array[wp.int64],
    shape_index_bits: int,
    sub_key_bits: int,
):
    tid = wp.tid()
    keys_out[tid] = make_contact_sort_key_with_bits(
        shape_a[tid], shape_b[tid], sub_key[tid], shape_index_bits, sub_key_bits
    )


def test_sort_key_bit_layout(test, device):
    """Verify that make_contact_sort_key produces correct lexicographic ordering."""
    # Pairs ordered lexicographically: (shape_a, shape_b, sub_key)
    # Each successive entry should produce a strictly larger key.
    sa = wp.array([0, 0, 0, 1, 1], dtype=int, device=device)
    sb = wp.array([0, 0, 1, 0, 0], dtype=int, device=device)
    sk = wp.array([0, 1, 0, 0, 1], dtype=int, device=device)
    keys = wp.zeros(5, dtype=wp.int64, device=device)
    for shape_index_bits in (1, 4, 15, 20):
        wp.launch(_sort_key_kernel, dim=5, inputs=[sa, sb, sk, keys, shape_index_bits], device=device)

        keys_np = keys.numpy()
        for i in range(len(keys_np) - 1):
            test.assertLess(
                keys_np[i],
                keys_np[i + 1],
                f"Key[{i}]={keys_np[i]} should be < Key[{i + 1}]={keys_np[i + 1]}",
            )


def test_sort_key_overflow_masking(test, device):
    """Verify that values exceeding bit widths are masked (not corrupting other fields)."""
    # shape_a with 21 bits set (exceeds 20-bit field) — high bit should be masked
    large_a = (1 << 21) | 5  # bit 20 set + low bits
    sa = wp.array([large_a, 5], dtype=int, device=device)
    sb = wp.array([0, 0], dtype=int, device=device)
    sk = wp.array([0, 0], dtype=int, device=device)
    keys = wp.zeros(2, dtype=wp.int64, device=device)
    wp.launch(_sort_key_kernel, dim=2, inputs=[sa, sb, sk, keys, 20], device=device)

    keys_np = keys.numpy()
    # After masking to 20 bits, large_a & 0xFFFFF == 5, so both keys should be equal
    test.assertEqual(keys_np[0], keys_np[1], "Overflow bits should be masked away")


def test_compact_sort_key_bit_layout(test, device):
    """Verify that the 3-bit convex layout preserves lexicographic ordering."""
    sa = wp.array([0, 0, 0, 1, 1], dtype=int, device=device)
    sb = wp.array([0, 0, 1, 0, 0], dtype=int, device=device)
    sk = wp.array([0, 4, 0, 0, 4], dtype=int, device=device)
    keys = wp.zeros(5, dtype=wp.int64, device=device)
    wp.launch(_compact_sort_key_kernel, dim=5, inputs=[sa, sb, sk, keys, 4, 3], device=device)

    keys_np = keys.numpy()
    test.assertTrue(np.all(keys_np[:-1] < keys_np[1:]))


# =============================================================================
# Deterministic packing function tests
# =============================================================================


class TestDeterministicPacking(unittest.TestCase):
    """Test contact value packing and unpacking."""

    pass


@wp.kernel(enable_backward=False)
def _det_pack_unpack_kernel(
    scores: wp.array[float],
    fingerprints: wp.array[int],
    contact_ids: wp.array[int],
    packed_out: wp.array[wp.uint64],
    unpacked_ids_out: wp.array[int],
    id_bits: int,
):
    tid = wp.tid()
    packed = make_contact_value(scores[tid], fingerprints[tid], contact_ids[tid], id_bits)
    packed_out[tid] = packed
    unpacked_ids_out[tid] = unpack_contact_id(packed, id_bits)


def test_det_pack_unpack_roundtrip(test, device):
    """Verify contact_id survives pack/unpack roundtrip in deterministic mode.

    Includes contact_ids past the old 20-bit (1M) cap to lock in the
    22-bit (~4M) packing — dense mesh-mesh scenes (e.g. 20x20 nut/bolt)
    push 2M+ edge-test attempts per frame and used to overflow silently.
    """
    # 1048575 = 2^20-1 (the old cap), 1048576..4194303 exercise the new bits.
    n = 7
    scores = wp.array([0.1, 0.5, -0.01, 1.0, 0.0, 0.25, -0.5], dtype=float, device=device)
    fps = wp.array([0, 100, 999999, 42, 0, 7, 12345], dtype=int, device=device)
    ids = wp.array([0, 1, 1048575, 1048576, 2097151, 3000000, 4194303], dtype=int, device=device)
    packed = wp.zeros(n, dtype=wp.uint64, device=device)
    unpacked = wp.zeros(n, dtype=int, device=device)

    wp.launch(
        _det_pack_unpack_kernel, dim=n, inputs=[scores, fps, ids, packed, unpacked, CONTACT_ID_BITS], device=device
    )

    ids_np = ids.numpy()
    unpacked_np = unpacked.numpy()
    for i in range(n):
        expected = ids_np[i] & ((1 << 22) - 1)
        test.assertEqual(
            unpacked_np[i],
            expected,
            f"Roundtrip failed for contact_id={ids_np[i]}: got {unpacked_np[i]}, expected {expected}",
        )


def test_det_packing_score_dominates(test, device):
    """Verify that higher score always produces a larger packed value."""
    n = 2
    # Same fingerprint and contact_id, different scores
    scores = wp.array([0.1, 0.5], dtype=float, device=device)
    fps = wp.array([42, 42], dtype=int, device=device)
    ids = wp.array([10, 10], dtype=int, device=device)
    packed = wp.zeros(n, dtype=wp.uint64, device=device)
    unpacked = wp.zeros(n, dtype=int, device=device)

    wp.launch(
        _det_pack_unpack_kernel, dim=n, inputs=[scores, fps, ids, packed, unpacked, CONTACT_ID_BITS], device=device
    )

    packed_np = packed.numpy()
    test.assertLess(packed_np[0], packed_np[1], "Higher score should produce larger packed value")


def test_det_packing_fingerprint_breaks_tie(test, device):
    """Verify that fingerprint breaks ties when scores are equal."""
    n = 2
    # Same score and contact_id, different fingerprints
    scores = wp.array([0.5, 0.5], dtype=float, device=device)
    fps = wp.array([10, 20], dtype=int, device=device)
    ids = wp.array([5, 5], dtype=int, device=device)
    packed = wp.zeros(n, dtype=wp.uint64, device=device)
    unpacked = wp.zeros(n, dtype=int, device=device)

    wp.launch(
        _det_pack_unpack_kernel, dim=n, inputs=[scores, fps, ids, packed, unpacked, CONTACT_ID_BITS], device=device
    )

    packed_np = packed.numpy()
    test.assertNotEqual(packed_np[0], packed_np[1], "Different fingerprints should produce different packed values")
    test.assertLess(packed_np[0], packed_np[1], "Higher fingerprint should produce larger packed value")


@wp.kernel(enable_backward=False)
def _det_preprune_probe_kernel(
    scores: wp.array[float],
    fingerprints: wp.array[int],
    probes_out: wp.array[wp.uint64],
    id_bits: int,
):
    tid = wp.tid()
    probes_out[tid] = make_preprune_probe(scores[tid], fingerprints[tid], id_bits)


def test_det_preprune_probe_is_ceiling(test, device):
    """Verify that the preprune probe is >= any packed value with the same score and fingerprint."""
    n = 1
    score = wp.array([0.5], dtype=float, device=device)
    fp = wp.array([42], dtype=int, device=device)
    probe = wp.zeros(n, dtype=wp.uint64, device=device)
    wp.launch(_det_preprune_probe_kernel, dim=n, inputs=[score, fp, probe, CONTACT_ID_BITS], device=device)

    # Pack with same score/fp but various contact_ids
    ids_to_test = [0, 1, 100, 500000, (1 << CONTACT_ID_BITS) - 1]
    for cid in ids_to_test:
        ids_arr = wp.array([cid], dtype=int, device=device)
        packed = wp.zeros(1, dtype=wp.uint64, device=device)
        unpacked = wp.zeros(1, dtype=int, device=device)
        wp.launch(
            _det_pack_unpack_kernel,
            dim=1,
            inputs=[score, fp, ids_arr, packed, unpacked, CONTACT_ID_BITS],
            device=device,
        )

        probe_val = int(probe.numpy()[0])
        packed_val = int(packed.numpy()[0])
        test.assertGreaterEqual(
            probe_val,
            packed_val,
            f"Preprune probe should be >= packed value for contact_id={cid}",
        )


def _float_flip_np(scores: np.ndarray) -> np.ndarray:
    """NumPy reference of ``float_flip``."""
    bits = np.asarray(scores, dtype=np.float32).view(np.uint32)
    return np.where(bits >> 31 != 0, ~bits, bits ^ np.uint32(0x80000000)).astype(np.uint64)


def _ifloat_flip_np(flipped: np.ndarray) -> np.ndarray:
    """NumPy inverse of ``float_flip``."""
    flipped = np.asarray(flipped, dtype=np.uint32)
    bits = np.where(flipped >> 31 != 0, flipped ^ np.uint32(0x80000000), ~flipped).astype(np.uint32)
    return bits.view(np.float32)


def test_wide_contact_id_packing(test, device):
    """Buffers past the 22-bit contact_id range keep their IDs and the fingerprint tie-break."""
    test.assertEqual(contact_id_bits_for_capacity(1000), CONTACT_ID_BITS)
    test.assertEqual(contact_id_bits_for_capacity((1 << CONTACT_ID_BITS) - 1), CONTACT_ID_BITS)
    id_bits = contact_id_bits_for_capacity(16_000_000)
    test.assertEqual(id_bits, 24)
    with test.assertRaises(ValueError):
        contact_id_bits_for_capacity(1 << 40)

    scores = wp.array([0.5, 0.5, 0.25], dtype=float, device=device)
    fps = wp.array([(1 << 22) | 7, 7, (1 << 22) | 7], dtype=int, device=device)
    ids = wp.array([1, 16_000_000, 16_000_000], dtype=int, device=device)
    packed = wp.zeros(3, dtype=wp.uint64, device=device)
    unpacked = wp.zeros(3, dtype=int, device=device)
    wp.launch(_det_pack_unpack_kernel, dim=3, inputs=[scores, fps, ids, packed, unpacked, id_bits], device=device)
    np.testing.assert_array_equal(unpacked.numpy(), ids.numpy())
    packed_np = [int(v) for v in packed.numpy()]
    test.assertGreater(packed_np[0], packed_np[1], "fingerprint must break the score tie")
    test.assertGreater(packed_np[1], packed_np[2], "score must dominate the fingerprint")


@wp.kernel(enable_backward=False)
def _spatial_value_kernel(
    scores: wp.array[float], fingerprints: wp.array[int], values_out: wp.array2d[wp.uint64], id_bits: int
):
    i, j = wp.tid()
    values_out[i, j] = make_spatial_contact_value(scores[i], True, fingerprints[j], 0, id_bits)


def test_spatial_value_fields_do_not_overlap(test, device):
    """The fingerprint of a directional value occupies its own bits and never alters the score bits."""
    scores = wp.array(np.linspace(0.1, 0.9, 16, dtype=np.float32), dtype=float, device=device)
    fingerprint_list = [0, 1, 1 << 20, (1 << 21) - 1]
    fingerprints = wp.array(fingerprint_list, dtype=int, device=device)
    values = wp.zeros((16, len(fingerprint_list)), dtype=wp.uint64, device=device)
    for id_bits in (CONTACT_ID_BITS, 24):
        wp.launch(
            _spatial_value_kernel, dim=values.shape, inputs=[scores, fingerprints, values, id_bits], device=device
        )
        for row in values.numpy():
            base = int(row[0])
            for fingerprint, value in zip(fingerprint_list, row, strict=True):
                test.assertEqual(int(value) - base, fingerprint << id_bits, f"id_bits={id_bits}")


def test_tied_scores_pick_same_winners_across_replays(test, device):
    """Contacts with tied scores win by fingerprint, so graph replays keep identical winners.

    Thousands of threads race for the same slots with equal depths and
    projections; their buffer IDs follow ``atomic_add`` order, which differs
    between replays. Uses the default (non-deterministic pipeline) reducer.
    """
    num_contacts = 8192
    reducer = GlobalContactReducer(capacity=num_contacts, device=device)
    reducer_data = reducer.get_data_struct()

    @wp.kernel(enable_backward=False, module="unique")
    def store_tied_contacts_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        # Sixteen distinct points, each proposed by 512 threads with distinct fingerprints.
        corner = tid % 16
        x = float(corner % 4) - 1.5
        z = float(corner // 4) - 1.5
        position = wp.vec3(x, 0.0, z)
        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=position,
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=tid + 1,
            centered_position=position,
            X_ws_voxel_shape=wp.transform_identity(),
            aabb_lower_voxel=wp.vec3(-2.0, -1.0, -2.0),
            aabb_upper_voxel=wp.vec3(2.0, 1.0, 2.0),
            voxel_res=wp.vec3i(2, 1, 2),
            reducer_data=reducer_data,
        )

    with wp.ScopedCapture(device=device) as capture:
        reducer.clear_active()
        wp.launch(store_tied_contacts_kernel, dim=num_contacts, inputs=[reducer_data], device=device)

    def winning_fingerprints():
        values = reducer.ht_values.numpy()
        capacity = reducer.hashtable.capacity
        active = reducer.hashtable.active_slots.numpy()
        keys = reducer.hashtable.keys.numpy()
        fingerprints = reducer.contact_fingerprints.numpy()
        mask = (1 << reducer.contact_id_bits) - 1
        winners = {}
        for i in range(active[capacity]):
            entry = active[i]
            for slot in range(reducer.values_per_key):
                value = int(values[slot * capacity + entry])
                if value != 0:
                    winners[(int(keys[entry]), slot)] = int(fingerprints[value & mask])
        return winners

    wp.capture_launch(capture.graph)
    reference = winning_fingerprints()
    test.assertGreater(len(reference), 0)
    # Every point is proposed by fingerprints p + 1, p + 17, ...; ties pick the highest.
    for fingerprint in reference.values():
        test.assertGreater(fingerprint, num_contacts - 16)
    for _ in range(4):
        wp.capture_launch(capture.graph)
        test.assertEqual(winning_fingerprints(), reference)


# =============================================================================
# End-to-end deterministic test
# =============================================================================


class TestDeterministicEndToEnd(unittest.TestCase):
    """End-to-end test that deterministic mode produces identical contacts across runs."""

    pass


def test_deterministic_identical_across_runs(test, device):
    """Create a deterministic reducer, collide the same scene N times, assert identical winners.

    Compares winning contacts by their geometric content (position, depth,
    fingerprint) rather than buffer contact IDs, since IDs are assigned by
    atomic_add and vary between runs.
    """
    num_runs = 5
    all_contact_sets = []

    for _ in range(num_runs):
        reducer = GlobalContactReducer(capacity=500, device=device, deterministic=True)
        reducer_data = reducer.get_data_struct()

        @wp.kernel(enable_backward=False, module="unique")
        def store_contacts_det_kernel(reducer_data: GlobalContactReducerData):
            tid = wp.tid()
            x = float(tid % 10) - 5.0
            z = float(tid // 10) - 5.0
            depth = -0.001 * float((tid * 7 + 3) % 20 + 1)
            fingerprint = tid * 3 + 1

            X_ws = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
            export_and_reduce_contact_centered(
                shape_a=0,
                shape_b=1,
                position=wp.vec3(x, 0.0, z),
                normal=wp.vec3(0.0, 1.0, 0.0),
                depth=depth,
                fingerprint=fingerprint,
                centered_position=wp.vec3(x, 0.0, z),
                X_ws_voxel_shape=X_ws,
                aabb_lower_voxel=wp.vec3(-10.0, -5.0, -10.0),
                aabb_upper_voxel=wp.vec3(10.0, 5.0, 10.0),
                voxel_res=wp.vec3i(4, 4, 4),
                reducer_data=reducer_data,
            )

        wp.launch(store_contacts_det_kernel, dim=100, inputs=[reducer_data], device=device)

        # Extract winning contacts by geometric content (not by contact ID)
        values = reducer.ht_values.numpy()
        capacity = reducer.hashtable.capacity
        active_slots_np = reducer.hashtable.active_slots.numpy()
        count = active_slots_np[capacity]
        pd_np = reducer.position_depth.numpy()
        fp_np = reducer.contact_fingerprints.numpy()

        seen_ids = set()
        contact_set = set()
        for i in range(count):
            entry_idx = active_slots_np[i]
            for slot in range(reducer.values_per_key):
                val = values[slot * capacity + entry_idx]
                if val != 0:
                    contact_id = int(val & ((1 << reducer.contact_id_bits) - 1))
                    if contact_id not in seen_ids:
                        seen_ids.add(contact_id)
                        pd = pd_np[contact_id]
                        fp = int(fp_np[contact_id])
                        # Round to avoid floating-point noise from storage
                        key = (
                            round(float(pd[0]), 5),
                            round(float(pd[1]), 5),
                            round(float(pd[2]), 5),
                            round(float(pd[3]), 5),
                            fp,
                        )
                        contact_set.add(key)

        all_contact_sets.append(contact_set)

    # All runs should produce identical geometric contact sets
    for run_idx in range(1, num_runs):
        test.assertEqual(
            all_contact_sets[0],
            all_contact_sets[run_idx],
            f"Run 0 and run {run_idx} produced different winning contacts",
        )


# =============================================================================
# Regression test: deterministic reducer must accept > 1M capacity.
# =============================================================================
#
# Pre-fix: deterministic packing used a 20-bit contact_id field, so the
# GlobalContactReducer ctor raised ``ValueError`` for capacity > ~1M, and
# the SDF narrow phase silently overflowed past 1M edge-test attempts on
# dense mesh-mesh scenes (e.g. 20x20 nut/bolt -> ~2.2M attempts). The
# overflowed contacts were dropped in a non-deterministic ``atomic_add``
# order, which made the simulation diverge differently on each run.
#
# Post-fix: the packing uses 22 bits for contact_id (~4M), so multi-million
# capacity is allowed and the dropping disappears. This test pins both
# behaviours: the ctor accepts capacity in (1M, 4M], and a CUDA-graph
# capture that drives ``atomic_add`` past the old 1M cap produces a
# deterministic count.


@wp.kernel(enable_backward=False)
def _atomic_add_stress_kernel(counter: wp.array[wp.int32], capacity: wp.int32):
    """Bump ``counter[0]`` once per thread, mirroring the SDF kernel's
    per-edge ``atomic_add(reducer_data.contact_count, 0, 1)``. Threads
    whose returned id falls past ``capacity`` count as "drops" in the
    real reducer."""
    _ = wp.atomic_add(counter, 0, 1)
    _ = capacity  # silence unused (keeps signature mirroring real kernel)


class TestLargeCapacity(unittest.TestCase):
    """Regression: deterministic reducer past the old 1M contact-id cap."""

    pass


def test_deterministic_capacity_above_1m(test, device):
    """Constructing a deterministic GlobalContactReducer past the old 1M
    cap must succeed (was a hard ValueError before the 22-bit packing
    fix). CUDA + graph capture to match the production code path."""
    # CUDA-only by registration (devices below); be defensive in case it
    # gets re-registered for CPU later.
    if not wp.get_device(device).is_cuda:
        test.skipTest("graph-capture regression test is CUDA-only")

    capacity = 2_500_000  # ~ 20x20 nut/bolt frame-0 attempt count
    # Allocate inside ScopedCapture: the ctor itself only allocates Warp
    # arrays which is safe under capture. Graph capture exercises the
    # same launch sequence the production solver uses.
    with wp.ScopedDevice(device):
        reducer = GlobalContactReducer(capacity=capacity, device=device, deterministic=True)
    test.assertEqual(reducer.capacity, capacity)
    test.assertTrue(bool(reducer.deterministic))


def test_atomic_add_past_1m_under_graph_capture(test, device):
    """Stress the reducer's atomic_add counter past the old 1M cap inside
    a CUDA graph capture, then replay. The final count must equal the
    number of bumps and be reproducible across replays — pre-fix, the
    deterministic ctor would have rejected this capacity so this code
    path was simply unreachable."""
    if not wp.get_device(device).is_cuda:
        test.skipTest("graph-capture regression test is CUDA-only")

    capacity = 2_500_000
    num_bumps = 2_200_000  # > old 1M cap, < new 4M cap

    with wp.ScopedDevice(device):
        reducer = GlobalContactReducer(capacity=capacity, device=device, deterministic=True)
        capacity_const = wp.int32(reducer.capacity)

        # Capture: launch_clear + launch_stress. Both must be CUDA-graph-safe
        # (no host syncs, no host-side reads). Replays of the captured graph
        # must produce identical state.
        with wp.ScopedCapture() as capture:
            reducer.contact_count.zero_()
            wp.launch(
                _atomic_add_stress_kernel,
                dim=num_bumps,
                inputs=[reducer.contact_count, capacity_const],
                device=device,
            )

        # Replay twice and verify both replays give the same count.
        wp.capture_launch(capture.graph)
        count_a = int(reducer.contact_count.numpy()[0])
        wp.capture_launch(capture.graph)
        count_b = int(reducer.contact_count.numpy()[0])

    test.assertEqual(
        count_a,
        num_bumps,
        f"First graph replay: expected {num_bumps} atomic_adds past the old 1M cap, got {count_a}",
    )
    test.assertEqual(
        count_b,
        num_bumps,
        f"Second graph replay: count diverged ({count_a} vs {count_b}) — atomic_add is supposed to be deterministic in count",
    )


# =============================================================================
# Depth coverage: a bolt tipping onto the ground
# =============================================================================


class TestDepthCoverage(unittest.TestCase):
    pass


def _revolved_mesh(profile, segments):
    """Closed mesh of revolution about +z from ``(r, z)`` profile points that start and end on the axis."""
    ring_points = profile[1:-1]
    vertices = [(0.0, 0.0, profile[0][1])]
    for r, z in ring_points:
        for k in range(segments):
            angle = 2.0 * np.pi * k / segments
            vertices.append((r * np.cos(angle), r * np.sin(angle), z))
    vertices.append((0.0, 0.0, profile[-1][1]))
    top = len(vertices) - 1
    last_ring = 1 + (len(ring_points) - 1) * segments
    faces = []
    for k in range(segments):
        faces.append((0, 1 + (k + 1) % segments, 1 + k))
        faces.append((last_ring + k, last_ring + (k + 1) % segments, top))
    for i in range(len(ring_points) - 1):
        for k in range(segments):
            a = 1 + i * segments + k
            b = 1 + i * segments + (k + 1) % segments
            faces += [(a, b, b + segments), (a, b + segments, a + segments)]
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def test_tipping_bolt_is_not_launched(test, device):
    """A bolt dropped head-first at a steep tilt lands on its head rim and must not bounce off.

    When the head rim hits the ground, many contacts along the rim reach depth in
    the same frame while all of them share one normal bin. With only the bin's spatial
    extremes and single deepest slot, most of the rim's deep points are dropped,
    XPBD resolves the penetration over too few points, and the bolt is launched
    upward (about 0.6 m/s here). The voxel depth slots keep the deepest contact
    per region, so the rim stops on impact.
    """
    shank_radius, shank_length, head_radius, head_height = 0.01, 0.0525, 0.015, 0.0125
    profile = [(0.0, 0.0)]
    profile += [(shank_radius * k / 4, 0.0) for k in range(1, 5)]
    profile += [(shank_radius, shank_length * k / 24) for k in range(1, 25)]
    profile += [(shank_radius + (head_radius - shank_radius) * k / 4, shank_length) for k in range(1, 5)]
    profile += [(head_radius, shank_length + head_height * k / 6) for k in range(1, 7)]
    profile += [(head_radius * (4 - k) / 4, shank_length + head_height) for k in range(1, 4)]
    profile += [(0.0, shank_length + head_height)]
    vertices, faces = _revolved_mesh(profile, 48)
    # Head at the bottom.
    vertices[:, 2] = vertices[:, 2].max() - vertices[:, 2]
    faces = faces[:, ::-1]
    bolt = newton.Mesh(vertices, faces.flatten())
    bolt.build_sdf(max_resolution=128, narrow_band_range=(-0.005, 0.005), margin=0.005)
    ground = newton.Mesh.create_box(0.5, 0.5, 0.05, compute_inertia=False)
    ground.build_sdf(max_resolution=64, margin=0.005)

    builder = newton.ModelBuilder()
    ground_cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.005)
    builder.add_shape_mesh(-1, xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), mesh=ground, cfg=ground_cfg)
    tilt = np.radians(80.0)
    # Drop from 10 cm above the lowest point of the tilted bolt.
    lift = 0.1 - float((np.sin(tilt) * vertices[:, 1] + np.cos(tilt) * vertices[:, 2]).min())
    body = builder.add_body(
        xform=wp.transform((0.0, 0.0, lift), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(tilt)))
    )
    bolt_cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.005, margin=0.0, density=8000.0)
    builder.add_shape_mesh(body, mesh=bolt, cfg=bolt_cfg)
    model = builder.finalize(device=device)

    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverXPBD(model, iterations=10)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    substeps = 5
    dt = 1.0 / 120.0 / substeps

    # An odd substep count leaves the result in the other state; a fixed copy keeps the graph replayable.
    with wp.ScopedCapture(device=device) as capture:
        for i in range(substeps):
            src, dst = (state_0, state_1) if i % 2 == 0 else (state_1, state_0)
            pipeline.collide(src, contacts)
            src.clear_forces()
            solver.step(src, dst, control, contacts, dt)
        state_0.assign(state_1)

    com_local = wp.vec3(*model.body_com.numpy()[body])
    landed = False
    max_rebound_speed = 0.0
    for _ in range(90):
        wp.capture_launch(capture.graph)
        velocity = state_0.body_qd.numpy()[body]
        if velocity[2] < -0.2:
            landed = True
        elif landed:
            max_rebound_speed = max(max_rebound_speed, float(velocity[2]))
    pose = state_0.body_q.numpy()[body]
    com_height = pose[2] + wp.quat_rotate(wp.quat(*pose[3:7]), com_local)[2]

    test.assertTrue(landed)
    # Kept depth coverage: about 0.03 m/s; without it: about 0.6 m/s.
    test.assertLess(max_rebound_speed, 0.15)
    # Lying on its side the COM rests between the shank and head radii.
    test.assertLess(com_height, head_radius + 0.002)


# =============================================================================
# Test registration
# =============================================================================

devices = get_test_devices()
cuda_devices = [d for d in devices if wp.get_device(d).is_cuda]

# Register tests for all devices (CPU and CUDA)
add_function_test(TestGlobalContactReducer, "test_basic_contact_storage", test_basic_contact_storage, devices=devices)
add_function_test(
    TestGlobalContactReducer, "test_multiple_contacts_same_pair", test_multiple_contacts_same_pair, devices=devices
)
add_function_test(TestGlobalContactReducer, "test_different_shape_pairs", test_different_shape_pairs, devices=devices)
add_function_test(TestGlobalContactReducer, "test_clear", test_clear, devices=devices)
add_function_test(TestGlobalContactReducer, "test_stress_many_contacts", test_stress_many_contacts, devices=devices)
add_function_test(TestGlobalContactReducer, "test_clear_active", test_clear_active, devices=devices)
add_function_test(TestGlobalContactReducer, "test_clear_active_coalesced", test_clear_active_coalesced, devices=devices)
add_function_test(
    TestGlobalContactReducer,
    "test_export_reduced_contacts_kernel",
    test_export_reduced_contacts_kernel,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_basic_storage_and_reduction",
    test_centered_basic_storage_and_reduction,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_two_spatial_depths_prefers_inner_then_outer",
    test_centered_two_spatial_depths_prefers_inner_then_outer,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_two_spatial_depths_full_buffer_does_not_publish_voxel_key",
    test_centered_two_spatial_depths_full_buffer_does_not_publish_voxel_key,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_two_spatial_depths_voxel_only_claim",
    test_centered_two_spatial_depths_voxel_only_claim,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_different_pairs_independent",
    test_centered_different_pairs_independent,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_deepest_wins_max_depth_slot",
    test_centered_deepest_wins_max_depth_slot,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_coincident_normal_coverage",
    test_centered_coincident_normal_coverage,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_pre_pruning_reduces_buffer_usage",
    test_centered_pre_pruning_reduces_buffer_usage,
    devices=devices,
)
add_function_test(TestKeyConstruction, "test_key_uniqueness", test_key_uniqueness, devices=devices)
add_function_test(
    TestKeyConstruction,
    "test_oct_encode_decode_roundtrip",
    test_oct_encode_decode_roundtrip,
    devices=devices,
)
add_function_test(
    TestFloatFlipPrecision,
    "test_float_flip_roundtrip_precision",
    test_float_flip_roundtrip_precision,
    devices=devices,
)
add_function_test(
    TestFloatFlipPrecision,
    "test_float_flip_exact_inverse",
    test_float_flip_exact_inverse,
    devices=devices,
)

# make_contact_sort_key tests
add_function_test(
    TestMakeContactSortKey,
    "test_sort_key_layout",
    test_sort_key_layout,
    devices=devices,
)
add_function_test(TestMakeContactSortKey, "test_sort_key_bit_layout", test_sort_key_bit_layout, devices=devices)
add_function_test(
    TestMakeContactSortKey,
    "test_compact_sort_key_bit_layout",
    test_compact_sort_key_bit_layout,
    devices=devices,
)
add_function_test(
    TestMakeContactSortKey, "test_sort_key_overflow_masking", test_sort_key_overflow_masking, devices=devices
)

# Deterministic packing tests
add_function_test(
    TestDeterministicPacking, "test_det_pack_unpack_roundtrip", test_det_pack_unpack_roundtrip, devices=devices
)
add_function_test(
    TestDeterministicPacking, "test_wide_contact_id_packing", test_wide_contact_id_packing, devices=devices
)
add_function_test(
    TestDeterministicPacking,
    "test_spatial_value_fields_do_not_overlap",
    test_spatial_value_fields_do_not_overlap,
    devices=devices,
)
add_function_test(
    TestDeterministicPacking,
    "test_tied_scores_pick_same_winners_across_replays",
    test_tied_scores_pick_same_winners_across_replays,
    devices=cuda_devices,
)
add_function_test(
    TestDeterministicPacking, "test_det_packing_score_dominates", test_det_packing_score_dominates, devices=devices
)
add_function_test(
    TestDeterministicPacking,
    "test_det_packing_fingerprint_breaks_tie",
    test_det_packing_fingerprint_breaks_tie,
    devices=devices,
)
add_function_test(
    TestDeterministicPacking,
    "test_det_preprune_probe_is_ceiling",
    test_det_preprune_probe_is_ceiling,
    devices=devices,
)

# Large-capacity regression (CUDA-only + graph capture). Pre-fix, the
# deterministic packing's 20-bit contact_id cap made the ctor reject
# any capacity > ~1M, and the SDF narrow phase silently dropped
# contacts past 1M on dense mesh-mesh scenes.
add_function_test(
    TestLargeCapacity,
    "test_deterministic_capacity_above_1m",
    test_deterministic_capacity_above_1m,
    devices=cuda_devices,
)
add_function_test(
    TestLargeCapacity,
    "test_atomic_add_past_1m_under_graph_capture",
    test_atomic_add_past_1m_under_graph_capture,
    devices=cuda_devices,
)

# End-to-end deterministic test
add_function_test(
    TestDeterministicEndToEnd,
    "test_deterministic_identical_across_runs",
    test_deterministic_identical_across_runs,
    devices=[device for device in devices if device.is_cuda],  # deterministic mode targets CUDA
)

add_function_test(
    TestDepthCoverage, "test_tipping_bolt_is_not_launched", test_tipping_bolt_is_not_launched, devices=cuda_devices
)


if __name__ == "__main__":
    wp.init()
    unittest.main(verbosity=2)
