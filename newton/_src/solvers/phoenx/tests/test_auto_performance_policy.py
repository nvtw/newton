# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import inspect
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import warp as wp

import newton
from newton._src.solvers.phoenx.dispatch.multi_world import MultiWorldDispatcher
from newton._src.solvers.phoenx.examples.example_humanoid import Example as HumanoidExample
from newton._src.solvers.phoenx.simulation import PhoenXWorld
from newton._src.solvers.phoenx.solver import (
    _can_combine_direct_prepare_projection,
    _estimate_contact_column_max_phoenx,
    _resolve_auto_step_layout,
)


class TestPhoenXAutoPerformancePolicy(unittest.TestCase):
    def test_solver_exposes_one_explicit_joint_mode(self):
        parameters = inspect.signature(newton.solvers.SolverPhoenX).parameters
        self.assertEqual(parameters["joint_mode"].default, "maximal_direct")
        self.assertNotIn("articulation_mode", parameters)
        self.assertNotIn("joint_solver", parameters)

    def _resolve(self, **overrides):
        options = {
            "step_layout": "auto",
            "num_worlds": 1,
            "body_count": 64,
            "has_joints": False,
            "has_deformables": False,
            "has_shapes": True,
            "contact_friction_model": "point",
            "joint_mode": "maximal_direct",
        }
        options.update(overrides)
        return _resolve_auto_step_layout(**options)

    def test_maximal_pgs_auto_layout_with_joint(self):
        builder = newton.ModelBuilder()
        link = builder.add_link()
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        builder.add_articulation([builder.add_joint_revolute(-1, link)])
        model = builder.finalize(device="cpu")
        solver = newton.solvers.SolverPhoenX(model, joint_mode="maximal_pgs")
        self.assertEqual(solver.world.step_layout, "single_world")
        with self.assertRaisesRegex(ValueError, "requires single-world"):
            newton.solvers.SolverPhoenX(model, joint_mode="maximal_pgs", step_layout="multi_world")

    def test_large_rigid_contact_world_selects_single_world(self):
        self.assertEqual(self._resolve(), "single_world")

    def test_temporal_iterations_select_single_world(self):
        """Auto selects the single-world scheduler, on which temporal iterations are validated."""
        self.assertEqual(self._resolve(body_count=4, has_joints=True, temporal_iterations=True), "single_world")
        self.assertEqual(self._resolve(step_layout="multi_world", temporal_iterations=True), "multi_world")
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device="cpu")
        solver = newton.solvers.SolverPhoenX(model, solver_iterations=4, temporal_iterations=True)
        self.assertEqual(solver.world.step_layout, "single_world")
        self.assertTrue(solver.world.temporal_iterations)

    def test_single_world_only_features_select_single_world(self):
        """Auto selects the layout that requested single-world-only options need instead of raising."""
        self.assertEqual(self._resolve(num_worlds=2, has_joints=True, single_world_features=True), "single_world")
        self.assertEqual(self._resolve(step_layout="multi_world", single_world_features=True), "multi_world")
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        link = builder.add_link(xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        builder.add_articulation([builder.add_joint_revolute(-1, link)])
        if not wp.is_cuda_available():
            self.skipTest("mass-splitting color groups require CUDA")
        model = builder.finalize(device="cuda:0")
        solver = newton.solvers.SolverPhoenX(model, mass_splitting=True, mass_splitting_color_group_size=2)
        self.assertEqual(solver.world.step_layout, "single_world")

    def test_noneligible_topologies_keep_multi_world(self):
        for overrides in (
            {"body_count": 63},
            {"num_worlds": 2},
            {"has_joints": True},
            {"has_deformables": True},
        ):
            with self.subTest(**overrides):
                self.assertEqual(self._resolve(**overrides), "multi_world")

    @unittest.skipUnless(wp.is_cuda_available(), "requires CUDA")
    def test_reduced_single_world_ignores_global_gravity_slot(self):
        """Select scene scheduling without changing global-slot storage or contact grouping."""
        from newton._src.solvers.phoenx.tests.test_reduced_dense import _make_legged_fleet  # noqa: PLC0415

        for sleeping_threshold in (0.0, 0.05):
            for worlds in (1, 2):
                with self.subTest(worlds=worlds, sleeping_threshold=sleeping_threshold):
                    model = _make_legged_fleet("cuda:0", worlds=worlds)
                    self.assertEqual(model.world_count, worlds)
                    self.assertEqual(model.gravity.shape[0], worlds + 1)
                    solver = newton.solvers.SolverPhoenX(
                        model, joint_mode="reduced", sleeping_velocity_threshold=sleeping_threshold
                    )
                    world = solver.world
                    self.assertFalse(world._enable_body_pair_grouping)
                    # Keep the global slot for addressing; it is not another scene.
                    self.assertEqual(world.num_worlds, worlds + 1)
                    if worlds == 1:
                        self.assertEqual(world._multi_world_scheduler, "block_world")
                        self.assertEqual(world._body_group.shape[0], world.num_bodies)
                        self.assertGreater(world._partition_count, world.num_worlds)
                    else:
                        self.assertEqual(world._multi_world_scheduler, "fast_tail")
                        self.assertEqual(world._body_group.shape[0], 0)

    def test_requested_contact_capacity_sizes_the_solver_pipeline(self):
        """``rigid_contact_max`` sizes the pipeline the solver creates and its contact columns."""
        import warp as wp  # noqa: PLC0415

        import newton  # noqa: PLC0415

        def build() -> newton.Model:
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            builder.add_ground_plane()
            for i in range(8):
                body = builder.add_body(xform=wp.transform(wp.vec3(0.5 * i, 0.0, 0.2), wp.quat_identity()))
                builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            return builder.finalize(device="cuda:0" if wp.is_cuda_available() else "cpu")

        model = build()
        solver = newton.solvers.SolverPhoenX(model, rigid_contact_max=1234)
        self.assertEqual(int(model._collision_pipeline.rigid_contact_max), 1234)
        self.assertLessEqual(int(solver.world.max_contact_columns), 1234)

        model = build()
        pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
        with self.assertRaisesRegex(ValueError, "rigid_contact_max"):
            newton.solvers.SolverPhoenX(model, collision_pipeline=pipeline, rigid_contact_max=1234)
        with self.assertRaisesRegex(ValueError, "positive"):
            newton.solvers.SolverPhoenX(build(), rigid_contact_max=0)

    def test_large_contact_buffer_steps_like_a_small_one(self):
        """Kernels launched over a size class of the contacts in use give the result of full launches."""
        import numpy as np  # noqa: PLC0415
        import warp as wp  # noqa: PLC0415

        import newton  # noqa: PLC0415
        from newton._src.geometry.active_prefix_sort import ACTIVE_DISPATCH_MIN_ITEMS  # noqa: PLC0415

        if not wp.is_cuda_available():
            self.skipTest("size classes are chosen inside a captured CUDA graph")

        def settle(capacity: int) -> np.ndarray:
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            builder.add_ground_plane()
            for i in range(24):
                x, y, z = 0.3 * (i % 4), 0.02 * (i % 3), 0.11 + 0.21 * (i // 4)
                body = builder.add_body(xform=wp.transform(wp.vec3(x, y, z), wp.quat_identity()))
                builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            model = builder.finalize(device="cuda:0")
            # One substep per frame: the falling boxes must still lose contacts after their peak.
            solver = newton.solvers.SolverPhoenX(
                model, substeps=1, rigid_contact_max=capacity, enable_body_pair_grouping=True
            )
            self.assertIsNotNone(solver.world._ingest_scratch.body_pair_keys)
            pipeline = model._collision_pipeline
            contacts = pipeline.contacts()
            state, output = model.state(), model.state()
            with wp.ScopedCapture() as capture:
                pipeline.collide(state, contacts)
                solver.step(state, output, None, contacts, 1.0 / 60.0)
                wp.copy(state.body_q, output.body_q)
                wp.copy(state.body_qd, output.body_qd)
            peak = 0
            for _ in range(90):
                wp.capture_launch(capture.graph)
                peak = max(peak, int(contacts.rigid_contact_count.numpy()[0]))
            # Slots that held contacts earlier read as unmatched again, as after full launches.
            count = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(peak, count)
            np.testing.assert_array_equal(contacts.rigid_contact_match_index.numpy()[count:], -1)
            return np.concatenate((state.body_q.numpy().ravel(), state.body_qd.numpy().ravel()))

        small = settle(4096)
        large = settle(int(ACTIVE_DISPATCH_MIN_ITEMS))
        self.assertTrue(np.isfinite(small).all())
        np.testing.assert_array_equal(small, large)

    def test_contact_columns_are_bounded_by_the_candidate_pairs(self):
        """One large world sizes its columns by the broad phase's pair budget, not by the contacts."""
        from newton._src.solvers.phoenx.solver import _estimate_contact_column_max_phoenx  # noqa: PLC0415

        # 4096 warehouse robots: 19.9M contact slots overflowed the 2^24 limit of the partitioner.
        dense = SimpleNamespace(
            shape_contact_pair_count=40_000_000, _collision_pipeline=SimpleNamespace(shape_pairs_max=8_271_072)
        )
        self.assertEqual(_estimate_contact_column_max_phoenx(dense, 19_896_785), 8_271_072)
        listed = SimpleNamespace(
            shape_contact_pair_count=5000, _collision_pipeline=SimpleNamespace(shape_pairs_max=5000)
        )
        self.assertEqual(_estimate_contact_column_max_phoenx(listed, 50_000), 5000)
        unbounded = SimpleNamespace(shape_contact_pair_count=5000)
        self.assertEqual(_estimate_contact_column_max_phoenx(unbounded, 3000), 3000)

    def test_runtime_shapes_get_a_neighbor_budget(self):
        """Reserved runtime shapes size the default pipeline like one dense world.

        No pair list knows them, so the broad phase budgets 32 candidates per shape (a
        24k-monkey pile needs 25, Newton's runtime default is 16), contacts cover 10 pairs of
        10 contacts per runtime shape, and the columns cover every candidate pair.
        """
        if not wp.is_cuda_available():
            self.skipTest("the solver's pipeline is sized for CUDA")
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        hull = newton.Mesh.create_box(0.1, duplicate_vertices=False)
        prototype = builder.add_shape_convex_hull(-1, xform=wp.transform((5.0, 0.0, 0.0)), mesh=hull)
        builder.reserve_dynamic_capacity(bodies=400, shapes=400, prototype_shapes=[prototype])
        model = builder.finalize(device="cuda:0")
        solver = newton.solvers.SolverPhoenX(model)
        pipeline = model._collision_pipeline
        self.assertEqual(pipeline.broad_phase_mode, "sap")
        self.assertEqual(pipeline.shape_pairs_max, 32 * model.shape_count)
        self.assertGreaterEqual(pipeline.rigid_contact_max, 100 * 400)
        self.assertEqual(solver.world.max_contact_columns, pipeline.shape_pairs_max)

    def test_combined_projection_requires_velocity_invariant_prepare(self) -> None:
        """Combine direct projection only when row preparation ignores velocity."""
        self.assertTrue(_can_combine_direct_prepare_projection(False, "point", "maximal"))
        self.assertFalse(_can_combine_direct_prepare_projection(True, "point", "maximal"))
        self.assertFalse(_can_combine_direct_prepare_projection(False, "patch", "maximal"))
        self.assertFalse(_can_combine_direct_prepare_projection(False, "point", "reduced"))

    def test_combined_projection_follows_prepare_warm_start(self) -> None:
        """Project direct equalities once after velocity-invariant preparation."""
        events = []
        direct = SimpleNamespace(
            enabled=True,
            supports_async_factor=False,
            prepare_and_factor=lambda _idt: events.append("factor"),
            solve=lambda *, use_bias: events.append(("solve", use_bias)),
            resolve_bounded_drives=lambda _idt, *, use_bias: events.append(("bounds", use_bias)),
        )
        world = SimpleNamespace(
            _direct_equality_system=direct,
            _regular_pgs_active_this_step=True,
            _multi_world_scheduler="block_world",
            _combine_direct_prepare_projection=True,
            _block_world_supported=lambda: True,
            _solve_main_block_world=lambda **_kwargs: events.append("prepare"),
            solver_iterations=0,
            temporal_iterations=False,
            _solve_owned_contacts_after_sweeps=lambda: None,
            _warm_start_owned_contacts=lambda: events.append("warm"),
            _maximal_tree_projector=None,
            _reduced_constraints_active_this_step=False,
        )
        MultiWorldDispatcher(world).solve(wp.float32(1.0))
        self.assertEqual(events[:5], ["factor", "prepare", "warm", ("solve", False), ("bounds", False)])

    def test_direct_relax_always_refreshes_integrated_geometry(self) -> None:
        """Relaxation re-prepares the direct system even for one unconstrained sweep.

        Integration moves centers of mass, so reusing the biased solve's levers would apply
        paired impulses at stale world points and create angular momentum.
        """
        direct = SimpleNamespace(
            enabled=True,
            has_bounded_drives=False,
            supports_async_factor=True,
            refresh_geometry=Mock(),
            prepare_matrix=Mock(),
            factor_async=Mock(),
            prepare_and_factor=Mock(),
            prepare_and_factor_async=Mock(),
        )
        world = SimpleNamespace(
            _active_velocity_iterations=1,
            _contact_input_active_this_step=False,
            _temporal_contacts_active=lambda: False,
            num_particles=0,
            _contact_patch_enabled=False,
            _direct_equality_system=direct,
            mass_splitting_enabled=True,
            _regular_pgs_active_this_step=True,
            _combine_direct_prepare_projection=True,
            _direct_contact_response=None,
            _maximal_contact_response=None,
            _direct_factor_pending=False,
            _direct_tree_contacts=False,
            _current_substep_index=0,
            substeps=1,
            prepare_refresh_stride=1,
            _reduced_articulation=None,
        )
        PhoenXWorld._refresh_owned_relax_geometry(world, wp.float32(1.0))
        direct.refresh_geometry.assert_called_once()
        direct.prepare_and_factor_async.assert_called_once()

    def test_direct_contact_sweeps_share_one_launch(self) -> None:
        """Run all biased direct-contact iterations in one ordered sweep call."""
        response = SimpleNamespace(compute=Mock(), direct=None)
        schedule = SimpleNamespace(solve=Mock())
        world = SimpleNamespace(
            _contact_input_active_this_step=True,
            _direct_contact_response=response,
            _direct_contact_schedule=schedule,
            _direct_contact_response_current=False,
            _contact_container=object(),
            bodies=object(),
            solver_iterations=3,
            velocity_iterations=1,
            substep_dt=0.01,
            sor_boost=1.0,
            _direct_equality_system=None,
        )
        world._refresh_direct_contact_response = MethodType(PhoenXWorld._refresh_direct_contact_response, world)
        PhoenXWorld._solve_direct_contacts(world, use_bias=True, refresh_mobility=True)
        schedule.solve.assert_called_once()
        self.assertEqual(schedule.solve.call_args.kwargs["iterations"], 3)
        self.assertTrue(schedule.solve.call_args.kwargs["use_bias"])
        response.compute.assert_called_once()

    def test_direct_contact_response_reused_after_warm_start(self) -> None:
        """Reuse the warm start's mobility for the biased sweep of the same substep."""
        response = SimpleNamespace(compute=Mock(), direct=None)
        schedule = SimpleNamespace(solve=Mock())
        world = SimpleNamespace(
            _contact_input_active_this_step=True,
            _direct_contact_response=response,
            _direct_contact_schedule=schedule,
            _direct_contact_response_current=True,
            _contact_container=object(),
            bodies=object(),
            solver_iterations=2,
            substep_dt=0.01,
            sor_boost=1.0,
            _direct_equality_system=None,
        )
        world._refresh_direct_contact_response = MethodType(PhoenXWorld._refresh_direct_contact_response, world)
        PhoenXWorld._solve_direct_contacts(world, use_bias=True, refresh_mobility=True)
        response.compute.assert_not_called()
        self.assertFalse(world._direct_contact_response_current)
        PhoenXWorld._solve_direct_contacts(world, use_bias=True, refresh_mobility=True)
        response.compute.assert_called_once()

    def test_explicit_overrides_are_preserved(self):
        self.assertEqual(self._resolve(step_layout="multi_world"), "multi_world")
        self.assertEqual(self._resolve(step_layout="single_world"), "single_world")

    def test_overflow_only_mass_splitting_selects_its_configuration(self):
        """Overflow-only mass splitting alone selects the unrolled, colored fast path."""
        if not wp.get_device().is_cuda:
            self.skipTest("Overflow-only mass splitting requires CUDA")
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for i in range(4):
            body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.1 + 0.2 * i), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize()
        options = {"step_layout": "single_world", "mass_splitting": True, "mass_splitting_overflow_only": True}
        world = newton.solvers.SolverPhoenX(model, **options).world
        self.assertTrue(world.mass_splitting_unrolled)
        self.assertEqual(world.mass_splitting_batch_size, 1)
        self.assertEqual(world.partitioner_algorithm, "endpoint_owner")
        self.assertTrue(world._colored_contact_headers)
        self.assertTrue(world._colored_contact_rows)
        # Temporal iterations need uncolored contact headers.
        world = newton.solvers.SolverPhoenX(model, temporal_iterations=True, **options).world
        self.assertFalse(world._colored_contact_headers)
        self.assertFalse(world._colored_contact_rows)
        # Ordinary mass splitting keeps the batched dispatcher.
        world = newton.solvers.SolverPhoenX(model, step_layout="single_world", mass_splitting=True).world
        self.assertFalse(world.mass_splitting_unrolled)
        self.assertEqual(world.mass_splitting_batch_size, 8)
        self.assertEqual(world.partitioner_algorithm, "greedy")
        self.assertFalse(world._colored_contact_headers)

    def test_single_world_grid_occupancy_follows_the_rows(self):
        """Colored contact rows and deformable sweeps keep more blocks resident."""
        counts = {
            "num_particles": 0,
            "num_cloth_triangles": 0,
            "num_cloth_bending": 0,
            "num_soft_tetrahedra": 0,
            "num_soft_hexahedra": 0,
        }
        rigid = SimpleNamespace(_colored_contact_headers=False, **counts)
        self.assertEqual(PhoenXWorld._singleworld_blocks_per_sm(rigid), 4)
        colored = SimpleNamespace(_colored_contact_headers=True, **counts)
        self.assertEqual(PhoenXWorld._singleworld_blocks_per_sm(colored), 12)
        for field in counts:
            world = SimpleNamespace(_colored_contact_headers=False, **{**counts, field: 1})
            self.assertEqual(PhoenXWorld._singleworld_blocks_per_sm(world), 8)

    def test_bounded_drives_refresh_contact_mobility(self):
        """A motor cap that refactors the joint system refreshes the contact mobility it changed."""
        for use_bias in (True, False):
            with self.subTest(use_bias=use_bias):
                response = SimpleNamespace(compute=Mock())
                schedule = SimpleNamespace(solve=Mock())
                direct = SimpleNamespace(
                    has_bounded_drives=True,
                    compute_bias_velocity=Mock(),
                    bias_velocity=object(),
                    resolve_bounded_drives=Mock(),
                )
                response.direct = direct
                world = SimpleNamespace(
                    _contact_input_active_this_step=True,
                    _direct_contact_response=response,
                    _direct_contact_schedule=schedule,
                    _direct_equality_system=direct,
                    # The owned warm start computed this substep's mobility.
                    _direct_contact_response_current=True,
                    _contact_container=object(),
                    bodies=object(),
                    solver_iterations=4,
                    _active_velocity_iterations=1,
                    substep_dt=1.0 / 240.0,
                    sor_boost=1.0,
                )
                PhoenXWorld._solve_direct_contacts(world, use_bias=use_bias, refresh_mobility=use_bias)
                # The warm start's mobility is current; bound changes refresh it themselves.
                response.compute.assert_not_called()
                # The substep's first biased pass computes the joint bias velocity once.
                self.assertEqual(direct.compute_bias_velocity.call_count, int(use_bias))
                schedule.solve.assert_called_once()
                # The biased pass tests the motor caps against the contact load; a cap
                # change refreshes the mobility and sweeps the contacts again.
                self.assertEqual(direct.resolve_bounded_drives.call_count, int(use_bias))
                if use_bias:
                    self.assertIn("after_change", direct.resolve_bounded_drives.call_args.kwargs)

                # The direct system's bound-change hook refreshes the mobility and,
                # for biased solves, the joint bias velocity.
                direct.compute_bias_velocity.reset_mock()
                PhoenXWorld._refresh_direct_contact_response(world, use_bias)
                response.compute.assert_called_once()
                self.assertEqual(direct.compute_bias_velocity.call_count, int(use_bias))

    def test_temporal_sweep_tests_motor_caps_once(self):
        """A temporal sweep with owned contacts tests the caps of all joints once, after those contacts."""
        response = SimpleNamespace(compute=Mock(), direct=SimpleNamespace(bias_velocity=None))
        schedule = SimpleNamespace(solve=Mock())
        system = SimpleNamespace(has_bounded_drives=True, solve=Mock(), resolve_bounded_drives=Mock())
        for temporal, owned in ((True, True), (True, False), (False, True)):
            with self.subTest(temporal=temporal, owned=owned):
                system.solve.reset_mock()
                system.resolve_bounded_drives.reset_mock()
                world = SimpleNamespace(
                    temporal_iterations=temporal,
                    max_solver_iterations=4,
                    _temporal_owned_contacts=lambda owned=owned: owned,
                    _contact_input_active_this_step=True,
                    _direct_contact_response=response,
                )
                world._owned_contacts_resolve_bounds = lambda world=world: PhoenXWorld._owned_contacts_resolve_bounds(
                    world
                )
                PhoenXWorld._project_direct_after_sweep(world, system, 1, 240.0)
                system.solve.assert_called_once()
                self.assertEqual(system.resolve_bounded_drives.call_count, int(not (temporal and owned)))
        # The owned contact pass tests the whole joint system, not only the exact mechanisms.
        system.resolve_bounded_drives.reset_mock()
        world = SimpleNamespace(
            _contact_input_active_this_step=True,
            _direct_contact_response=response,
            _direct_contact_schedule=schedule,
            _direct_equality_system=system,
            _direct_contact_response_current=True,
            _contact_container=object(),
            bodies=object(),
            solver_iterations=4,
            _active_velocity_iterations=1,
            substep_dt=1.0 / 240.0,
            sor_boost=1.0,
        )
        PhoenXWorld._solve_direct_contacts(world, use_bias=True, refresh_mobility=False, iterations=1)
        system.resolve_bounded_drives.assert_called_once()
        self.assertIn("after_change", system.resolve_bounded_drives.call_args.kwargs)

    def test_contact_columns_use_shape_pair_capacity(self) -> None:
        """Size contact columns from shape pairs instead of contact points."""
        model = SimpleNamespace(shape_contact_pair_count=38_000)
        self.assertEqual(_estimate_contact_column_max_phoenx(model, 190_000), 38_000)
        self.assertEqual(_estimate_contact_column_max_phoenx(model, 20_000), 20_000)
        self.assertEqual(
            _estimate_contact_column_max_phoenx(SimpleNamespace(shape_contact_pair_count=4), 50_000), 1_000
        )
        self.assertEqual(_estimate_contact_column_max_phoenx(SimpleNamespace(), 50_000), 50_000)

    def test_humanoid_exposes_coordinate_mode_switch(self) -> None:
        """Select both full and reduced humanoid coordinate modes globally."""
        parser = HumanoidExample.create_parser()
        self.assertFalse(parser.parse_args([]).reduced_coordinates)
        self.assertTrue(parser.parse_args(["--reduced-coordinates"]).reduced_coordinates)
        self.assertFalse(parser.parse_args(["--no-reduced-coordinates"]).reduced_coordinates)


if __name__ == "__main__":
    unittest.main()
