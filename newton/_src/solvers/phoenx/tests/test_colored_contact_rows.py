# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph tests for general color-ordered contact-row staging."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

from newton._src.solvers.phoenx.body import BodyContainer, body_load_inv_inertia_sym6, mat33_from_sym6
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    RIGID_CONTACT_SOLVE_DWORDS,
    ContactColumnContainer,
    contact_build_colored_row_offsets,
    contact_column_container_zeros,
    contact_gather_colored_rows,
    contact_get_body1,
    contact_get_body2,
    contact_get_count1,
    contact_get_count2,
    contact_pack_colored_headers,
    contact_scatter_colored_rows,
    contact_set_contact_count,
    contact_set_contact_first,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    CC_DERIVED_DWORDS_PER_CONTACT,
    CC_DWORDS_PER_CONTACT,
    CC_RIGID_DWORDS_PER_CONTACT,
    ContactContainer,
    cc_get_normal,
    cc_get_r0,
    cc_get_r1,
    cc_get_tangent1,
    contact_container_zeros,
    contact_solve_container_zeros,
    contact_tile_rows_numpy,
    contact_tile_shape,
    pack_contact_tiles,
)
from newton._src.solvers.phoenx.helpers.math_helpers import contact_mobility_scalar
from newton._src.solvers.phoenx.tests.test_stacking import _PhoenXScene


@wp.kernel(enable_backward=False)
def _set_contact_ranges(
    headers: ContactColumnContainer,
    first: wp.array[wp.int32],
    count: wp.array[wp.int32],
):
    cid = wp.tid()
    contact_set_contact_first(headers, cid, first[cid])
    contact_set_contact_count(headers, cid, count[cid])


@wp.kernel(enable_backward=False)
def _offset_packed_impulses(contacts: ContactContainer, total: wp.array[wp.int32]):
    k = wp.tid()
    if k >= total[0]:
        return
    for row in range(3):
        contacts.impulses[row, k] += wp.float32(10000.0)


@wp.kernel(enable_backward=False)
def _reconstruct_packed_tangent_mobility(
    headers: ContactColumnContainer,
    contacts: ContactContainer,
    bodies: BodyContainer,
    row_slots: wp.array[wp.int32],
    row_total: wp.array[wp.int32],
    expected: wp.array2d[wp.float32],
):
    k = wp.tid()
    if k >= row_total[0]:
        return
    cid = row_slots[k]
    body1 = contact_get_body1(headers, cid)
    body2 = contact_get_body2(headers, cid)
    factor1 = wp.float32(contact_get_count1(headers, cid))
    factor2 = wp.float32(contact_get_count2(headers, cid))
    inv_mass1 = bodies.inverse_mass[body1] * factor1
    inv_mass2 = bodies.inverse_mass[body2] * factor2
    inv_inertia1 = mat33_from_sym6(body_load_inv_inertia_sym6(bodies, body1)) * factor1
    inv_inertia2 = mat33_from_sym6(body_load_inv_inertia_sym6(bodies, body2)) * factor2
    normal = cc_get_normal(contacts, k)
    tangent1 = cc_get_tangent1(contacts, k)
    tangent2 = wp.cross(normal, tangent1)
    r0 = cc_get_r0(contacts, k)
    r1 = cc_get_r1(contacts, k)
    expected[0, k] = contact_mobility_scalar(tangent1, r0, r1, inv_mass1, inv_mass2, inv_inertia1, inv_inertia2)
    expected[1, k] = contact_mobility_scalar(tangent2, r0, r1, inv_mass1, inv_mass2, inv_inertia1, inv_inertia2)


@unittest.skipUnless(wp.is_cuda_available(), "colored contact-row tests require CUDA graph capture")
class TestColoredContactRows(unittest.TestCase):
    def test_packed_tangent_rows_store_mobility(self) -> None:
        """The coupled packed projector must receive K, not its reciprocal."""
        scene = _PhoenXScene(
            fps=120,
            substeps=2,
            solver_iterations=2,
            velocity_iterations=1,
            step_layout="single_world",
            mass_splitting=True,
            colored_contact_headers=True,
            colored_contact_rows=True,
            max_colored_partitions=8,
            mass_splitting_batch_size=1,
        )
        scene.add_ground_plane()
        scene.add_box((0.0, 0.0, 0.48), (0.5, 0.5, 0.5), mass=10.0)
        # Ground rows are solved per body in canonical order; the box pair is packed.
        scene.add_box((0.0, 0.0, 1.47), (0.5, 0.5, 0.5), mass=10.0)
        scene.finalize()
        scene.step()

        world = scene.world
        total = int(world._contact_row_total.numpy()[0])
        self.assertGreater(total, 0)
        expected = wp.zeros((2, world.rigid_contact_max), dtype=wp.float32, device=scene.device)
        wp.launch(
            _reconstruct_packed_tangent_mobility,
            dim=world.rigid_contact_max,
            inputs=[
                world._contact_cols_packed,
                world._contact_container_solve,
                world.bodies,
                world._contact_row_slots,
                world._contact_row_total,
                expected,
            ],
            device=scene.device,
        )
        stored = contact_tile_rows_numpy(world._contact_container_solve, "derived")[1:3, :total]
        predicted = expected.numpy()[:, :total]
        self.assertTrue(np.isfinite(stored).all())
        self.assertGreater(float(np.max(predicted)), 0.1)
        # A final pose integration may rotate inertia after the last prepare.
        np.testing.assert_allclose(stored, predicted, rtol=1.0e-3, atol=1.0e-5)

    def test_mass_split_rigid_scene_uses_direct_regular_colors(self) -> None:
        """Mass splitting keeps typed dispatch outside the overflow color."""
        scene = _PhoenXScene(
            fps=120,
            substeps=2,
            solver_iterations=2,
            velocity_iterations=1,
            step_layout="single_world",
            mass_splitting=True,
            colored_contact_headers=True,
            colored_contact_rows=True,
            max_colored_partitions=8,
            mass_splitting_batch_size=1,
        )
        scene.add_ground_plane()
        scene.add_box((0.0, 0.0, 0.55), (0.5, 0.5, 0.5))
        scene.finalize()

        self.assertTrue(scene.world.mass_splitting_enabled)
        self.assertTrue(scene.world._singleworld_rigid_direct())
        scene.step()
        self.assertTrue(np.isfinite(scene.bodies.position.numpy()).all())

    def test_zero_velocity_iterations_restores_canonical_rows(self) -> None:
        """Step-level packed state works when the relax phase is disabled."""
        scene = _PhoenXScene(
            fps=60,
            substeps=4,
            solver_iterations=3,
            velocity_iterations=0,
            step_layout="single_world",
            mass_splitting=True,
            colored_contact_headers=True,
            colored_contact_rows=True,
            max_colored_partitions=8,
            mass_splitting_batch_size=1,
        )
        scene.add_ground_plane()
        scene.add_box((0.0, 0.0, 0.55), (0.5, 0.5, 0.5))
        scene.add_box((0.0, 0.0, 1.55), (0.5, 0.5, 0.5))
        scene.finalize()
        for _ in range(30):
            scene.step()

        self.assertIsNotNone(scene._graph)
        self.assertTrue(np.isfinite(scene.bodies.position.numpy()).all())
        self.assertTrue(np.isfinite(scene.bodies.velocity.numpy()).all())

    def test_packed_rows_match_canonical_stack(self) -> None:
        """Packed headers and rows must preserve canonical stack dynamics."""

        def run(*, packed: bool) -> tuple[np.ndarray, ...]:
            scene = _PhoenXScene(
                fps=120,
                substeps=6,
                solver_iterations=6,
                velocity_iterations=1,
                step_layout="single_world",
                mass_splitting=True,
                colored_contact_headers=packed,
                colored_contact_rows=packed,
                max_thread_blocks=384,
                max_colored_partitions=8,
                mass_splitting_batch_size=1,
            )
            scene.add_ground_plane()
            # Start in resting contact. A stack dropped as one block can
            # settle into a lateral sway of about 1 mm/s; the two layouts then
            # drift out of phase and differ by the sway instead of by round-off.
            for i in range(4):
                scene.add_box((0.03 * (i % 2), 0.0, 0.2 + 0.4 * i), (0.4, 0.25, 0.2))
            scene.finalize()
            for _ in range(6):
                scene.step()
            early = scene.bodies.position.numpy(), scene.bodies.velocity.numpy()
            for _ in range(114):
                scene.step()
            return *early, scene.bodies.position.numpy(), scene.bodies.velocity.numpy()

        canonical_early_position, canonical_early_velocity, canonical_position, canonical_velocity = run(packed=False)
        packed_early_position, packed_early_velocity, packed_position, packed_velocity = run(packed=True)
        # The contacts compress at millimeters per second during the first
        # frames. Both layouts solve the same rows there, so they agree to
        # float32 resolution before contact switching amplifies round-off.
        self.assertGreater(float(np.abs(canonical_early_velocity).max()), 1.0e-4)
        np.testing.assert_allclose(packed_early_position, canonical_early_position, rtol=0.0, atol=1.0e-7)
        np.testing.assert_allclose(packed_early_velocity, canonical_early_velocity, rtol=0.0, atol=1.0e-7)
        # The tolerances below assume a stack that has come to rest.
        self.assertLess(float(np.abs(canonical_velocity).max()), 1.0e-4)
        # Packed and canonical schedules round the cached contact-frame mobility
        # at different kernel boundaries. Allow 15 micrometers and 0.032 mm/s
        # of accumulated divergence after 120 PGS steps.
        np.testing.assert_allclose(packed_position, canonical_position, rtol=1.0e-4, atol=1.5e-5)
        np.testing.assert_allclose(packed_velocity, canonical_velocity, rtol=1.0e-4, atol=3.2e-5)

    def test_packed_headers_keep_static_contacts_on_full_mass(self) -> None:
        """Packed layouts leave ground rows to the body's full-mass sweep.

        Under mass splitting, contacts against static bodies are solved per
        body on its full mass in canonical row order. Packed headers and rows
        must neither re-solve those rows by color nor rebase them after
        integration with split masses or the packed tangent-mobility layout.
        A lone box touches only the ground, so every row is static-owned and
        all three layouts must agree bit for bit through the relax phase.
        """

        def run(*, headers: bool, rows: bool) -> tuple[np.ndarray, np.ndarray]:
            scene = _PhoenXScene(
                fps=120,
                substeps=4,
                solver_iterations=4,
                velocity_iterations=1,
                step_layout="single_world",
                mass_splitting=True,
                colored_contact_headers=headers,
                colored_contact_rows=rows,
                max_colored_partitions=8,
                mass_splitting_batch_size=1,
            )
            scene.add_ground_plane()
            # Tilted slightly so the rows carry torque and friction.
            scene.add_box((0.0, 0.0, 0.205), (0.4, 0.25, 0.2), orientation=(0.01, 0.0, 0.0, 0.99995))
            scene.finalize()
            self.assertTrue(scene.world._separate_static_contacts)
            positions = []
            velocities = []
            for _ in range(20):
                scene.step()
                positions.append(scene.bodies.position.numpy())
                velocities.append(scene.bodies.velocity.numpy())
            if rows:
                self.assertEqual(int(scene.world._contact_row_total.numpy()[0]), 0)
            return np.stack(positions), np.stack(velocities)

        canonical_position, canonical_velocity = run(headers=False, rows=False)
        # The box settles within the 20 frames; compare every frame, while it still moves.
        self.assertGreater(float(np.abs(canonical_velocity).max()), 1.0e-4)
        for rows in (False, True):
            position, velocity = run(headers=True, rows=rows)
            np.testing.assert_array_equal(position, canonical_position)
            np.testing.assert_array_equal(velocity, canonical_velocity)

    def test_recording_impulses_keeps_packed_rows_in_color_order(self) -> None:
        """Reading contact impulses each substep must not change packed dynamics.

        Recording scatters the color-ordered rows to canonical rows after every
        substep. The packed headers must keep indexing the gathered rows until
        the last substep, or later substeps solve other columns' rows.
        """

        def run(*, record: bool) -> tuple[np.ndarray, np.ndarray]:
            scene = _PhoenXScene(
                fps=120,
                substeps=4,
                solver_iterations=4,
                velocity_iterations=1,
                step_layout="single_world",
                mass_splitting=True,
                colored_contact_headers=True,
                colored_contact_rows=True,
                max_colored_partitions=8,
                mass_splitting_batch_size=1,
            )
            scene.add_ground_plane()
            for i in range(3):
                scene.add_box((0.03 * (i % 2), 0.0, 0.2 + 0.4 * i), (0.4, 0.25, 0.2))
            scene.finalize()
            scene.world._set_record_contact_impulses(record)
            for _ in range(10):
                scene.step()
            self.assertGreater(int(scene.world._contact_row_total.numpy()[0]), 0)
            return scene.bodies.position.numpy(), scene.bodies.velocity.numpy()

        position, velocity = run(record=False)
        recorded_position, recorded_velocity = run(record=True)
        np.testing.assert_array_equal(recorded_position, position)
        np.testing.assert_array_equal(recorded_velocity, velocity)

    def test_arbitrary_contact_counts_round_trip_in_graph(self) -> None:
        """Interleaved columns with 1, 7, and 13 contacts have no row cap."""
        device = wp.get_device("cuda:0")
        source_headers = contact_column_container_zeros(3, device=device)
        packed_headers = contact_column_container_zeros(
            4,
            device=device,
            data_dwords=RIGID_CONTACT_SOLVE_DWORDS,
        )
        first = wp.array(np.array([0, 7, 8], dtype=np.int32), dtype=wp.int32, device=device)
        count = wp.array(np.array([7, 1, 13], dtype=np.int32), dtype=wp.int32, device=device)
        wp.launch(_set_contact_ranges, dim=3, inputs=[source_headers, first, count], device=device)

        row_capacity = 24
        source = contact_container_zeros(row_capacity, device=device)
        packed = contact_solve_container_zeros(row_capacity, device=device, rigid_only=True)
        impulse_np = np.arange(3 * row_capacity, dtype=np.float32).reshape(3, row_capacity)
        lambda_np = (1000.0 + np.arange(CC_DWORDS_PER_CONTACT * row_capacity, dtype=np.float32)).reshape(
            CC_DWORDS_PER_CONTACT, row_capacity
        )
        derived_np = (2000.0 + np.arange(CC_DERIVED_DWORDS_PER_CONTACT * row_capacity, dtype=np.float32)).reshape(
            CC_DERIVED_DWORDS_PER_CONTACT, row_capacity
        )
        source.impulses.assign(impulse_np)
        source.lambdas.assign(pack_contact_tiles(lambda_np))
        source.derived.assign(pack_contact_tiles(derived_np))

        # Color slots: source column 1, a non-contact joint, then columns 0 and 2.
        element_ids = wp.array(np.array([101, 5, 100, 102], dtype=np.int32), dtype=wp.int32, device=device)
        num_active = wp.array(np.array([4], dtype=np.int32), dtype=wp.int32, device=device)
        counts = wp.zeros(4, dtype=wp.int32, device=device)
        offsets = wp.zeros(4, dtype=wp.int32, device=device)
        source_indices = wp.zeros(row_capacity, dtype=wp.int32, device=device)
        slots = wp.zeros(row_capacity, dtype=wp.int32, device=device)
        total = wp.zeros(1, dtype=wp.int32, device=device)

        with wp.ScopedCapture(device=device) as capture:
            contact_pack_colored_headers(
                source_headers,
                packed_headers,
                element_ids,
                num_active,
                contact_offset=100,
                capacity=4,
                device=device,
            )
            contact_build_colored_row_offsets(
                packed_headers,
                element_ids,
                num_active,
                contact_offset=100,
                counts=counts,
                offsets=offsets,
                source_indices=source_indices,
                slots=slots,
                total=total,
                capacity=4,
                device=device,
            )
            contact_gather_colored_rows(
                source,
                packed,
                packed_headers,
                offsets,
                source_indices,
                slots,
                total,
                row_capacity,
                device=device,
                rigid_only=True,
            )
            wp.launch(_offset_packed_impulses, dim=row_capacity, inputs=[packed, total], device=device)
            contact_scatter_colored_rows(
                packed,
                source,
                packed_headers,
                offsets,
                source_indices,
                slots,
                total,
                row_capacity,
                device=device,
            )
        wp.capture_launch(capture.graph)

        expected_order = np.array([7, *range(7), *range(8, 21)], dtype=np.int32)
        np.testing.assert_array_equal(total.numpy(), np.array([21], dtype=np.int32))
        np.testing.assert_array_equal(source_indices.numpy()[:21], expected_order)
        np.testing.assert_array_equal(offsets.numpy(), np.array([0, 1, 1, 8], dtype=np.int32))
        self.assertEqual(packed.lambdas.shape, contact_tile_shape(CC_RIGID_DWORDS_PER_CONTACT, row_capacity))
        expected_packed_lambdas = lambda_np[:CC_RIGID_DWORDS_PER_CONTACT, expected_order].copy()
        np.testing.assert_array_equal(contact_tile_rows_numpy(packed, "lambdas")[:, :21], expected_packed_lambdas)
        expected_packed_derived = np.zeros_like(derived_np[:, expected_order])
        expected_packed_derived[-1] = derived_np[-1, expected_order]
        np.testing.assert_array_equal(contact_tile_rows_numpy(packed, "derived")[:, :21], expected_packed_derived)

        expected_impulses = impulse_np.copy()
        expected_impulses[:, :21] += 10000.0
        np.testing.assert_array_equal(source.impulses.numpy(), expected_impulses)
        np.testing.assert_array_equal(contact_tile_rows_numpy(source, "lambdas"), lambda_np)


if __name__ == "__main__":
    unittest.main()
