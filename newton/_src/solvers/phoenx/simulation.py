# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""PhoenX world driver: direct joints with iterative inequalities and deformables."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from newton._src.geometry.types import GeoType
from newton._src.sim.collide import CollisionPipeline
from newton._src.sim.contacts import Contacts
from newton._src.sim.enums import FRICTION_ROLLING_BIT, FRICTION_TORSIONAL_BIT, JointType, ShapeFrictionMode
from newton._src.solvers.phoenx import diagnostics
from newton._src.solvers.phoenx.adapter_kernels import (
    _accumulate_contact_impulse_kernel,
    _accumulate_contact_moment_kernel,
    _accumulate_temporal_contact_impulse_kernel,
)
from newton._src.solvers.phoenx.articulations.direct_contact_gs import (
    DirectContactRunSchedule,
)
from newton._src.solvers.phoenx.articulations.direct_contact_response import DirectContactResponse
from newton._src.solvers.phoenx.articulations.maximal_contact_gs import (
    CONTACT_SPACE_SWEEP_WIDTH,
    MaximalContactRunSchedule,
    apply_maximal_contact_space_kernel,
    iterate_maximal_contact_runs_kernel,
    iterate_maximal_contact_space_kernel,
    prepare_maximal_contact_space_kernel,
    refresh_maximal_contact_mobility_kernel,
    warm_start_maximal_contact_runs_kernel,
)
from newton._src.solvers.phoenx.articulations.maximal_contact_response import MaximalContactResponse
from newton._src.solvers.phoenx.body import (
    MOTION_DYNAMIC,
    MOTION_KINEMATIC,
    BodyContainer,
)
from newton._src.solvers.phoenx.cloth_contact_response import ClothContactResponse
from newton._src.solvers.phoenx.cloth_step import (
    cloth_init_triangle_rows_kernel,
    cloth_predict_kernel,
    cloth_recover_kernel,
)
from newton._src.solvers.phoenx.constraints.constraint_cloth_bending import (
    CLOTH_BENDING_DWORDS,
    CLOTH_BENDING_OWNER_OFFSET,
    cloth_bending_init_rows_kernel,
)
from newton._src.solvers.phoenx.constraints.constraint_cloth_triangle import (
    CLOTH_TRIANGLE_DWORDS,
    CLOTH_TRIANGLE_HINGE0_OFFSET,
)
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    CONTACT_DWORDS,
    RIGID_CONTACT_SOLVE_DWORDS,
    ContactColumnContainer,
    ContactViews,
    contact_build_colored_row_offsets,
    contact_column_container_zeros,
    contact_gather_colored_rows,
    contact_pack_colored_headers,
    contact_scatter_colored_rows,
    contact_views_make,
    derive_side_witness_kernel,
    rebase_owned_contact_levers_kernel,
)
from newton._src.solvers.phoenx.constraints.constraint_contact_solve import (
    _get_parallel_contact_prepare_kernel,
    get_colored_point_prepare_kernel,
    rebase_ordinary_contact_relax_kernel,
)
from newton._src.solvers.phoenx.constraints.constraint_container import (
    CONSTRAINT_MULTIPLIER_VEC4S,
    ConstraintContainer,
    constraint_container_zeros,
)
from newton._src.solvers.phoenx.constraints.constraint_joint import (
    JOINT_CONSTRAINT_DWORDS,
    joint_constraint_initialize_kernel,
    prepare_joint_inequality_impulses_kernel,
)
from newton._src.solvers.phoenx.constraints.constraint_soft_hexahedron import (
    SOFT_HEX_DWORDS,
    SOFT_HEX_STRAIN_MODEL_ARAP,
    SOFT_HEX_STRAIN_MODEL_TRACE,
    soft_hex_init_rows_from_arrays_kernel,
)
from newton._src.solvers.phoenx.constraints.constraint_soft_tet_neohookean import (
    SOFT_TET_NEOHOOKEAN_DWORDS,
    SoftBodyConstraintType,
    soft_tet_neohookean_init_rows_kernel,
)
from newton._src.solvers.phoenx.constraints.constraint_soft_tetrahedron import (
    SOFT_TET_DWORDS,
    soft_tet_init_rows_kernel,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    CC_DERIVED_DWORDS_PER_CONTACT,
    CC_DWORDS_PER_CONTACT,
    CC_IMPULSE_DWORDS_PER_CONTACT,
    CC_RIGID_DWORDS_PER_CONTACT,
    ContactContainer,
    contact_container_copy_current_to_prev,
    contact_container_set_sweeps,
    contact_container_zeros,
    contact_solve_container_zeros,
    contact_tile_shape,
)
from newton._src.solvers.phoenx.constraints.contact_ingest import (
    IngestScratch,
    gather_contact_warmstart,
    ingest_contacts,
    keep_contact_history_maps,
    stamp_forward_contact_map,
)
from newton._src.solvers.phoenx.constraints.contact_patch_friction import (
    copy_contact_patch_impulses,
    gather_contact_patch_warmstart,
)
from newton._src.solvers.phoenx.constraints.contact_restitution import (
    accumulate_impact_pose_corrections,
    apply_impact_pose_corrections,
    prepare_restitution_targets,
)
from newton._src.solvers.phoenx.constraints.contact_tgs import advance_contact_tgs_generation, snapshot_contact_tgs
from newton._src.solvers.phoenx.constraints.contact_tgs_prepare import (
    friction_geometry,
    geometry,
    partition_groups,
    patches,
)
from newton._src.solvers.phoenx.constraints.contact_tgs_static import (
    build_static_contact_lists,
    get_average_and_soft_sweep,
    get_sweep,
)
from newton._src.solvers.phoenx.constraints.contact_warm_start import ContactBodyEntries
from newton._src.solvers.phoenx.contact_endpoints import (
    pack_contact_barycentric_kernel,
    pack_contact_endpoints_kernel,
    populate_shape_endpoints_kernel,
    shape_endpoints_zeros,
)
from newton._src.solvers.phoenx.dispatch.color_groups import DEFAULT_SWEEP_BLOCK_COUNT as COLOR_GROUP_SWEEP_BLOCK_COUNT
from newton._src.solvers.phoenx.dispatch.color_groups import get_sweep_block_dim as get_color_group_block_dim
from newton._src.solvers.phoenx.dispatch.color_groups import get_sweep_kernel as get_color_group_sweep_kernel
from newton._src.solvers.phoenx.dispatch.color_groups import use_cooperative_joint_rhs
from newton._src.solvers.phoenx.dispatch.color_groups_tgs import get_sweep_kernel
from newton._src.solvers.phoenx.dispatch.multi_world import MultiWorldDispatcher
from newton._src.solvers.phoenx.dispatch.multi_world_mass_splitting import (
    MultiWorldMassSplittingDispatcher,
)
from newton._src.solvers.phoenx.dispatch.single_world import SingleWorldDispatcher
from newton._src.solvers.phoenx.dispatch.single_world_mass_splitting import (
    SingleWorldMassSplittingDispatcher,
)
from newton._src.solvers.phoenx.dispatch.single_world_mass_splitting_unrolled import (
    SingleWorldMassSplittingUnrolledDispatcher,
)
from newton._src.solvers.phoenx.execution_policy import (
    _SINGLEWORLD_BLOCK_DIM,
    _choose_auto_prepare_refresh_stride,
    _choose_fast_tail_family_split_for_scene,
    _choose_fast_tail_solve_schedule,
    _choose_fast_tail_worlds_per_block_for_scene,
    _choose_initial_threads_per_world,
    _choose_multi_world_scheduler,
    _mass_splitting_copy_capacity,
    _singleworld_total_threads,
)
from newton._src.solvers.phoenx.graph_coloring.graph_coloring_common import (
    GREEDY_MAX_COLORS,
    ElementInteractionData,
)
from newton._src.solvers.phoenx.graph_coloring.graph_coloring_incremental import (
    MAX_COLORS,
    IncrementalContactPartitioner,
)
from newton._src.solvers.phoenx.islands.island_builder import (
    MAX_BODIES_PER_INTERACTION,
    UnionFindIslandBuilder,
)
from newton._src.solvers.phoenx.mass_splitting import (
    CopyStateContainer,
    InteractionGraphScratch,
    build_interaction_graph,
    copy_state_container_zeros,
    interaction_graph_scratch_zeros,
    launch_average_and_broadcast,
    launch_average_and_broadcast_grouped,
    launch_average_and_broadcast_rigid_velocity,
    launch_average_rigid_velocity_into_bodies,
    launch_broadcast_rigid_to_copy_states,
    launch_copy_state_into_rigids,
    record_all_interactions_kernel,
    record_all_interactions_multiworld_kernel,
)
from newton._src.solvers.phoenx.mass_splitting import color_groups as color_group_topology
from newton._src.solvers.phoenx.mass_splitting.slot_cache import (
    build_constraint_slot_cache,
    build_partition_slot_cache_kernel,
)
from newton._src.solvers.phoenx.materials import MaterialData
from newton._src.solvers.phoenx.official_contacts import (
    SOFT_ORDER_FEATURE,
    SOFT_ORDER_FEATURE_HIGH,
    SOFT_ORDER_FEATURE_LOW,
    SOFT_ORDER_WITNESS,
    advance_contact_count_kernel,
    keep_self_contacts_kernel,
    override_soft_contact_column_friction_kernel,
    overwrite_contact_barycentric_kernel,
    pack_rigid_contact_prefix_kernel,
    pack_self_edge_edge_kernel,
    pack_self_vertex_triangle_kernel,
    pack_soft_contact_suffix_kernel,
    soft_contact_order_keys_kernel,
)
from newton._src.solvers.phoenx.particle import ParticleContainer, particle_container_zeros
from newton._src.solvers.phoenx.penetration_free import PhoenXPenetrationFree
from newton._src.solvers.phoenx.simulation_kernels import (
    _BLOCK_WORLD_SOLVE_INNER_SWEEPS,
    _PER_WORLD_COLORING_BLOCK_DIM,
    _PER_WORLD_FAST_FAMILIES,
    _STRAGGLER_BLOCK_DIM,
    DEFORMABLE_FAMILY_CLOTH_BENDING,
    DEFORMABLE_FAMILY_CLOTH_TRIANGLES,
    DEFORMABLE_FAMILY_SOFT_HEXAHEDRA,
    DEFORMABLE_FAMILY_SOFT_TETRAHEDRA,
    ONE_LAUNCH_BLOCK_DIM,
    _add_scan_block_offsets_kernel,
    _collapse_direct_equality_elements_kernel,
    _constraints_to_elements_kernel,
    _count_and_mark_world_runs_kernel,
    _group_bodies_by_island_kernel,
    _initialize_rigid_topology_rebuild_kernel,
    _integrate_velocities_kernel,
    _kinematic_interpolate_substep_kernel,
    _kinematic_prepare_step_kernel,
    _merge_monotone_world_runs_kernel,
    _per_world_jp_coloring_kernel,
    _phoenx_apply_forces_and_gravity_kernel,
    _phoenx_apply_global_damping_kernel,
    _phoenx_refresh_world_inertia_kernel,
    _phoenx_update_inertia_and_clear_forces_kernel,
    _pick_threads_per_world_kernel,
    _reduce_total_colours_kernel,
    _scan_blocks_int_kernel,
    _scatter_monotone_world_run_starts_kernel,
    _set_kinematic_pose_batch_kernel,
    get_block_world_kernel,
    get_fast_tail_kernel,
    get_multiworld_mass_splitting_kernel,
    get_multiworld_mass_splitting_overflow_kernel,
    get_per_world_greedy_coloring_kernel,
    get_singleworld_kernel,
    get_singleworld_one_launch_kernel,
    max_body_speed_kernel,
    pack_body_xforms_kernel,
)
from newton._src.solvers.phoenx.sleeping_filter import (
    PhoenXSleepingFilterData,
    build_phoenx_sleeping_filter_data,
    phoenx_sleeping_filter,
)
from newton._src.solvers.phoenx.sleeping_kernels import (
    _phoenx_activity_wake_kernel,
    _phoenx_apply_island_wake_kernel,
    _phoenx_apply_wake_flag_kernel,
    _phoenx_begin_sleeping_pass_kernel,
    _phoenx_belt_island_kernel,
    _phoenx_clear_quiet_contact_warmstart_kernel,
    _phoenx_collapse_sleeping_elements_kernel,
    _phoenx_contact_motion_wake_kernel,
    _phoenx_copy_elements_to_int2d_kernel,
    _phoenx_detect_active_islands_kernel,
    _phoenx_detect_active_islands_reduced_kernel,
    _phoenx_finalize_body_aabb_diagonal_kernel,
    _phoenx_freeze_sleepers_kernel,
    _phoenx_inject_chain_edges_kernel,
    _phoenx_inject_reduced_contact_edges_kernel,
    _phoenx_island_max_velocity_kernel,
    _phoenx_island_root_and_activity_kernel,
    _phoenx_kinematic_contact_wake_kernel,
    _phoenx_propagate_sleep_to_bodies_kernel,
    _phoenx_seed_uf_num_interactions_kernel,
    _phoenx_self_wake_fanin_kernel,
    _phoenx_shape_aabb_fanin_kernel,
    _phoenx_surface_activity_kernel,
    _phoenx_thaw_sleepers_kernel,
)
from newton._src.solvers.phoenx.sleeping_motion import create_motion_sleep_history, score_island_motion
from newton._src.solvers.phoenx.solver_config import (
    FUSE_TAIL_BLOCK_DIM,
    FUSE_TAIL_MAX_COLOR_SIZE,
    PHOENX_USE_GREEDY_COLORING,
)
from newton._src.solvers.phoenx.temporal_contacts import (
    TEMPORAL_SURFACE_GAP_LANES,
    temporal_accumulate_velocity_kernel,
    temporal_apply_forces_kernel,
    temporal_clear_local_force_flags,
    temporal_contact_gap_kernel,
    temporal_count_body_rows_kernel,
    temporal_initialize_weld_components_kernel,
    temporal_mark_free_axis_bodies_kernel,
    temporal_mark_jointed_components_kernel,
    temporal_restore_velocity_kernel,
    temporal_scatter_jointed_kernel,
    temporal_select_local_joints,
    temporal_surface_gap_kernel,
    temporal_swap_average_velocity_kernel,
    temporal_sweep_entry_kernel,
    temporal_sweep_relaxation_kernel,
    temporal_union_contact_components,
    temporal_union_weld_components_kernel,
)

if TYPE_CHECKING:
    from newton._src.sim import Model, State
    from newton._src.solvers.phoenx.articulations.joint_coupling import MaximalJointCouplingSystem
    from newton._src.solvers.phoenx.articulations.reduced import ReducedPhoenXArticulation
    from newton._src.solvers.phoenx.islands.iteration_schedule import IslandIterationSchedule
    from newton._src.solvers.phoenx.penetration_free import PhoenXPenetrationFree
    from newton._src.solvers.phoenx.picking import Picking

__all__ = [
    "DEFAULT_SHAPE_GAP",
    "PhoenXWorld",
    "pack_body_xforms_kernel",
]


#: Default contact-detection gap [m]. 5 cm is generous so PhoenX's speculative
#: branch decelerates closing bodies while still apart. Override for MEMS/vehicles.
DEFAULT_SHAPE_GAP: float = 0.05


@wp.kernel(enable_backward=False)
def _tag_refresh_generation_kernel(substep: wp.int32, contact_generation: wp.array[wp.int32]):
    contact_generation[0] = contact_generation[0] ^ (wp.int32(0x40000000) | substep)


@wp.kernel(enable_backward=False)
def _update_contact_generation_reuse_kernel(
    contact_generation: wp.array[wp.int32],
    reuse_contact_indices: wp.array[wp.int32],
    last_contact_generation: wp.array[wp.int32],
):
    gen = contact_generation[0]
    if gen == last_contact_generation[0]:
        reuse_contact_indices[0] = wp.int32(1)
    else:
        reuse_contact_indices[0] = wp.int32(0)
    last_contact_generation[0] = gen


def _soft_hex_strain_model_value(strain_model: str | int) -> int:
    """Return the internal soft-hex strain model id."""
    if isinstance(strain_model, str):
        normalized = strain_model.strip().lower().replace("-", "_")
        if normalized in {"trace", "xpbd_fem", "xpbd_fem_trace", "invariant"}:
            return SOFT_HEX_STRAIN_MODEL_TRACE
        if normalized in {"arap", "integrated_arap"}:
            return SOFT_HEX_STRAIN_MODEL_ARAP
        raise ValueError(f"soft hex strain_model must be 'trace'/'xpbd_fem' or 'arap' (got {strain_model!r})")
    value = int(strain_model)
    if value in (SOFT_HEX_STRAIN_MODEL_TRACE, SOFT_HEX_STRAIN_MODEL_ARAP):
        return value
    raise ValueError(
        "soft hex strain_model must be SOFT_HEX_STRAIN_MODEL_TRACE "
        f"({SOFT_HEX_STRAIN_MODEL_TRACE}) or SOFT_HEX_STRAIN_MODEL_ARAP "
        f"({SOFT_HEX_STRAIN_MODEL_ARAP}) (got {strain_model!r})"
    )


def _build_gravity_array(
    gravity: Iterable[float] | Iterable[Iterable[float]], num_worlds: int, device: wp.DeviceLike
) -> wp.array[wp.vec3f]:
    """Coerce ``gravity`` into wp.array[wp.vec3f] of length ``num_worlds``.
    Accepts a 3-tuple (broadcast) or an iterable of num_worlds 3-tuples."""
    g_list = list(gravity) if hasattr(gravity, "__iter__") else None
    if g_list is not None and len(g_list) == 3 and not hasattr(g_list[0], "__iter__"):
        vec = (float(g_list[0]), float(g_list[1]), float(g_list[2]))
        data = [vec] * num_worlds
    else:
        if g_list is None:
            raise ValueError("gravity must be a tuple or an iterable of tuples")
        if len(g_list) != num_worlds:
            raise ValueError(f"gravity length {len(g_list)} != num_worlds {num_worlds}")
        data = []
        for row in g_list:
            r = tuple(row)
            if len(r) != 3:
                raise ValueError(f"per-world gravity entry must be 3 components; got {len(r)}")
            data.append((float(r[0]), float(r[1]), float(r[2])))
    arr_np = np.asarray(data, dtype=np.float32)
    return wp.array(arr_np, dtype=wp.vec3f, device=device)


#: Minimum solver blocks that the islands of one world are spread over.
_ISLAND_ROW_GROUPS = 64


#: Largest product of the sweep's soft mass coefficient and a contact column's coupling
#: that a single biased sweep corrects without overshooting; see
#: :func:`temporal_sweep_relaxation_kernel`.
_TEMPORAL_SWEEP_COUPLING_BUDGET = 6.0


@wp.kernel(enable_backward=False)
def _shuffle_color_classes_kernel(
    class_rank: wp.array[wp.int32], num_classes: wp.int32, build_counter: wp.array[wp.int32]
):
    """Draw a fresh deterministic permutation of the colour-class order (one thread)."""
    state = wp.rand_init(wp.int32(0x5EED), build_counter[0])
    for i in range(num_classes):
        class_rank[i] = i
    for k in range(num_classes - 1):
        i = num_classes - 1 - k
        j = wp.randi(state, wp.int32(0), i + wp.int32(1))
        tmp = class_rank[i]
        class_rank[i] = class_rank[j]
        class_rank[j] = tmp
    build_counter[0] = build_counter[0] + wp.int32(1)


@wp.kernel(enable_backward=False)
def _deformable_color_priorities_kernel(
    color_class: wp.array[wp.int32],
    tiebreak: wp.array[wp.int32],
    class_rank: wp.array[wp.int32],
    num_classes: wp.int32,
    begin: wp.int32,
    random_values: wp.array[wp.int32],
):
    """Encode each deformable row's colour-class rank in its colouring priority.

    Each class is an independent set, so a greedy colouring that visits the
    classes in any order needs at most ``num_classes`` colours.
    """
    i = wp.tid()
    rank = class_rank[color_class[i]]
    random_values[begin + i] = ((num_classes - rank) << wp.int32(18)) | tiebreak[i]


class PhoenXWorld:
    """PhoenX solver driver.

    Cids are joints, deformables, then contact columns. Contacts use
    :class:`ContactColumnContainer`; the rest use :class:`ConstraintContainer`.
    """

    StepReport = diagnostics.StepReport

    def __init__(
        self,
        bodies: BodyContainer,
        constraints: ConstraintContainer,
        substeps: int = 1,
        solver_iterations: int = 8,
        velocity_iterations: int = 1,
        velocity_relaxation: str = "each_substep",
        contact_hertz: float | None = None,
        gravity: tuple[float, float, float] | Iterable[tuple[float, float, float]] = (0.0, -9.81, 0.0),
        rigid_contact_max: int = 0,
        max_contact_columns: int | None = None,
        num_joints: int = 0,
        num_particles: int = 0,
        num_cloth_triangles: int = 0,
        num_cloth_bending: int = 0,
        num_soft_tetrahedra: int = 0,
        num_soft_hexahedra: int = 0,
        default_friction: float = 0.5,
        num_worlds: int = 1,
        step_layout: str = "multi_world",
        threads_per_world: int | str = "auto",
        multi_world_scheduler: str = "auto",
        max_thread_blocks: int | None = None,
        enable_body_pair_grouping: bool = False,
        colored_contact_headers: bool = False,
        colored_contact_rows: bool = False,
        mass_splitting: bool = False,
        max_colored_partitions: int = 12,
        mass_splitting_batch_size: int = 8,
        mass_splitting_color_group_size: int = 0,
        mass_splitting_overflow_only: bool = False,
        joint_refinement_iterations: int = 0,
        direct_joint_projection_passes: int | None = None,
        mass_splitting_unrolled: bool = False,
        partitioner_algorithm: str = "greedy",
        joint_coloring_priority: bool = False,
        sor_boost: float = 1.0,
        enable_column_timers: bool = False,
        sleeping_velocity_threshold: float = 0.0,
        sleeping_time_required: float = 0.5,
        sleeping_motion_threshold: float = 0.0,
        sleeping_granularity: str = "island",
        prepare_refresh_stride: int | str = "auto",
        parallel_contact_prepare: bool | None = None,
        island_parallel_iterations: bool | None = None,
        body_solver_iterations: np.ndarray | None = None,
        contact_chunk_size: int = 0,
        contact_friction_model: str = "point",
        combine_direct_prepare_projection: bool = False,
        temporal_iterations: bool = False,
        device: wp.context.Devicelike = None,
    ) -> None:
        """Take ownership of pre-built body and constraint containers.

        Args:
            bodies, constraints: Pre-built containers. Joints occupy
                cid ``[0, num_joints)``; contacts ``[num_joints, ...)``.
            substeps, solver_iterations, velocity_iterations: PGS
                schedule. ``velocity_iterations=1`` enables TGS-soft
                relax (recommended for tall stacks).
            velocity_relaxation: ``"each_substep"`` relaxes after every temporal
                substep; ``"final_substep"`` relaxes only at step end.
            contact_hertz: Natural frequency [Hz] of the rigid contact
                springs, or ``None`` for the stiffest spring the sweep
                schedule keeps stable. See :class:`SolverPhoenX`.
            prepare_refresh_stride: Refresh cached per-row prepare data
                every N substeps in rigid contact/joint scenes without
                deformables, mass splitting, or sleeping. ``"auto"``
                chooses a conservative stride from the substep count and
                falls back to ``1`` when cached prepare is unsupported.
                Pass ``1`` to force exact per-substep rebuilds. Contact
                worlds currently support up to ``3``; joint-only worlds
                may use larger values.
            gravity: 3-tuple or iterable of ``num_worlds`` 3-tuples.
            body_solver_iterations: Optional per-body minimum of biased
                sweeps per substep, indexed like the body container. An
                island sweeps as often as its most demanding dynamic body
                asks, at least ``solver_iterations`` times. Requires the
                island schedule and no temporal iterations.
            contact_friction_model: "point" uses per-contact tangent
                rows. Experimental "patch" uses one coupled central
                tangent block for each eligible convex shape pair.
            rigid_contact_max: Sizes per-contact state. ``0`` disables
                contacts.
            max_contact_columns: Optional cap for per-column state.
                Contact columns are grouped by shape or body pair, so
                broad-phase pair budgets can be much tighter than
                ``rigid_contact_max`` in manifold-heavy scenes.
            step_layout: ``"multi_world"`` (per-world fast-tail; scales
                past ~256 worlds) or ``"single_world"`` (global JP
                colouring; wins for a few big worlds).
            threads_per_world: ``"auto"`` (default), 32, 16, or 8.
            multi_world_scheduler: Static multi-world solver scheduler.
                ``"auto"`` resolves once at construction from scene
                topology; ``"fast_tail"`` preserves the legacy path;
                ``"block_world"``/``"block_world_32"``/``"block_world_64"``
                /``"block_world_128"`` force one physical CUDA block per
                world. The resolved choice must be stable before graph
                capture.
            max_thread_blocks: Cap on the single-world PGS persistent
                grid; ``None`` auto-sizes. No effect on multi-world.
            colored_contact_headers: Store rigid-contact column metadata in
                color-slot order for single- or multi-world mass splitting.
            colored_contact_rows: Store rigid-contact solve state in color-slot
                order across every substep. Requires colored_contact_headers.
            mass_splitting: Enable Tonge mass splitting -- coloring caps
                at ``max_colored_partitions`` and the overflow bucket
                is solved Jacobi-style on per-partition copy states.
            max_colored_partitions: Regular-colour cap when mass
                splitting is on.
            mass_splitting_batch_size: Overflow batch size (B). Within
                a batch, constraints process sequentially (one thread);
                across batches, parallel. ``8`` matches C# PhoenX.
            mass_splitting_color_group_size: Experimental sequential colors per
                mass-copy partition for small CUDA rigid mechanisms. Zero keeps
                the existing regular/overflow schedule. Requires one world,
                ordinary point contacts, block joints, and no packed contacts,
                sleeping, deformables, or unrolled dispatch.
            mass_splitting_overflow_only: Experimental single-world rigid path
                that updates regular colors directly and splits only overflow
                contacts and PGS joints. Requires the unrolled dispatcher, one
                constraint per overflow batch, and no deformables.
            joint_refinement_iterations: Additional joint-only sweeps with mass-copy
                reconciliation after the mixed iterations. Set by SolverPhoenX.
            direct_joint_projection_passes: Exact direct-joint projections distributed
                across the PGS contact iterations, or ``None`` for the dispatcher
                default. Set by SolverPhoenX.
            partitioner_algorithm: ``"greedy"`` (default) constructs the
                interaction graph; ``"endpoint_owner"`` uses adjacency-free
                endpoint elections for single-world mass splitting.
            joint_coloring_priority: Prefer joints in priority-based graph
                coloring. Defaults to ``False`` to preserve the established
                solve order; priority can worsen convergence of joint loops.
                Sequential per-world greedy ordering is unaffected.
            device: Warp device. Defaults to ``bodies.position.device``.
        """
        if device is None:
            self.device = bodies.position.device
        else:
            self.device = wp.get_device(device)

        valid_contact_friction_models = ("point", "patch")
        if contact_friction_model not in valid_contact_friction_models:
            raise ValueError(
                f"contact_friction_model must be one of {valid_contact_friction_models}, got {contact_friction_model!r}"
            )
        self.contact_friction_model = contact_friction_model
        self._contact_patch_enabled = contact_friction_model == "patch"
        self._combine_direct_prepare_projection = bool(combine_direct_prepare_projection)
        self._colored_contact_headers = bool(colored_contact_headers)
        self._colored_contact_rows = bool(colored_contact_rows)
        if self._colored_contact_rows and not self._colored_contact_headers:
            raise ValueError("colored_contact_rows requires colored_contact_headers")
        if self._colored_contact_rows and rigid_contact_max <= 0:
            raise ValueError("colored_contact_rows requires rigid_contact_max > 0")
        if self._colored_contact_headers and (
            step_layout not in ("single_world", "multi_world")
            or not mass_splitting
            or self._contact_patch_enabled
            or enable_column_timers
            or num_particles > 0
            or num_cloth_triangles > 0
            or num_cloth_bending > 0
            or num_soft_tetrahedra > 0
            or num_soft_hexahedra > 0
        ):
            raise NotImplementedError(
                "colored_contact_headers currently requires single_world or multi_world standard PGS with mass splitting "
                "and rigid point-friction contacts, without column timers"
            )
        if self._contact_patch_enabled and (
            mass_splitting
            or num_particles > 0
            or num_cloth_triangles > 0
            or num_cloth_bending > 0
            or num_soft_tetrahedra > 0
            or num_soft_hexahedra > 0
        ):
            raise NotImplementedError(
                "contact_friction_model='patch' currently supports maximal rigid standard-PGS worlds without mass splitting"
            )

        #: Opt-in per-column wall-clock profiler. When ``True``, PGS
        #: dispatches atomic-add their elapsed us into the column's
        #: ``time_us`` slot. Off by default to keep kernel cache stable.
        self.enable_column_timers: bool = bool(enable_column_timers)
        # Lazy 6-element scratch for per-type time_us reduction
        # (joints/cloth_tri/cloth_bend/soft_tet/contacts/soft_hex).
        # Slot ordering kept stable: contacts stays at index 4 so the
        # contact-side reduction kernel doesn't need rewiring.
        self._column_timer_totals: wp.array[wp.float32] | None = None

        self.bodies: BodyContainer = bodies
        self.constraints: ConstraintContainer = constraints

        self.num_bodies: int = int(bodies.position.shape[0])
        # Count kinematic bodies once so per-substep kinematic kernels
        # can short-circuit when no body is scripted. ``motion_type`` is
        # write-once at build time.
        if self.num_bodies > 0:
            mt = bodies.motion_type.numpy()
            self._num_kinematic_bodies: int = int((mt == int(MOTION_KINEMATIC)).sum())
        else:
            self._num_kinematic_bodies = 0
        if isinstance(contact_chunk_size, bool) or not isinstance(contact_chunk_size, int) or contact_chunk_size < 0:
            raise ValueError("contact_chunk_size must be a nonnegative integer")
        self.contact_chunk_size = contact_chunk_size
        if contact_chunk_size and (
            contact_friction_model != "point"
            or num_particles
            or num_cloth_triangles
            or num_cloth_bending
            or num_soft_tetrahedra
            or num_soft_hexahedra
        ):
            raise ValueError("contact_chunk_size requires rigid point contacts")
        self.rigid_contact_max: int = int(rigid_contact_max)
        if self.rigid_contact_max < 0:
            raise ValueError(f"rigid_contact_max must be >= 0 (got {self.rigid_contact_max})")
        if self.rigid_contact_max > 0:
            if max_contact_columns is None:
                self.max_contact_columns = max(1, self.rigid_contact_max)
            else:
                self.max_contact_columns = int(max_contact_columns)
                if self.max_contact_columns < 1:
                    raise ValueError(f"max_contact_columns must be >= 1 (got {self.max_contact_columns})")
        else:
            if max_contact_columns not in (None, 0):
                raise ValueError("max_contact_columns must be None or 0 when rigid_contact_max is 0")
            self.max_contact_columns = 0
        if self.contact_chunk_size and self.max_contact_columns < self.rigid_contact_max:
            raise ValueError("contact_chunk_size requires max_contact_columns >= rigid_contact_max")
        self.num_joints: int = int(num_joints)
        if self.num_joints < 0:
            raise ValueError(f"num_joints must be >= 0 (got {self.num_joints})")
        self.num_particles: int = int(num_particles)
        if self.num_particles < 0:
            raise ValueError(f"num_particles must be >= 0 (got {self.num_particles})")
        self.num_cloth_triangles: int = int(num_cloth_triangles)
        if self.num_cloth_triangles < 0:
            raise ValueError(f"num_cloth_triangles must be >= 0 (got {self.num_cloth_triangles})")
        self.num_cloth_bending: int = int(num_cloth_bending)
        if self.num_cloth_bending < 0:
            raise ValueError(f"num_cloth_bending must be >= 0 (got {self.num_cloth_bending})")
        self.num_soft_tetrahedra: int = int(num_soft_tetrahedra)
        if self.num_soft_tetrahedra < 0:
            raise ValueError(f"num_soft_tetrahedra must be >= 0 (got {self.num_soft_tetrahedra})")
        self.num_soft_hexahedra: int = int(num_soft_hexahedra)
        if self.num_soft_hexahedra < 0:
            raise ValueError(f"num_soft_hexahedra must be >= 0 (got {self.num_soft_hexahedra})")
        # Stamp the scene-wide ``has_position_level_writers`` flag on the
        # body container so :func:`body_set_access_mode` can warp-uniform
        # short-circuit in rigid-only scenes. Re-stamped by
        # :meth:`setup_official_deformable_contacts` and
        # :meth:`populate_soft_tetrahedra_from_model` whenever the cloth /
        # soft-tet counts change.
        self._refresh_has_position_level_writers()
        # Soft-tet constraint variant tracker. Stamped by
        # :meth:`populate_soft_tetrahedra_from_model`; dispatch uses it to
        # choose the ARAP or block Neo-Hookean soft-tet kernel statically.
        self._soft_tet_uses_neohookean: bool = False
        # Lazily allocate the particle store only when cloth is present;
        # rigid-only scenes pay zero memory for particles.
        self.particles: ParticleContainer | None = None
        if self.num_particles > 0:
            self.particles = particle_container_zeros(self.num_particles, device=self.device)
        # Scheduler-only particle world metadata. Keep it separate from
        # ParticleContainer so the hot particle SoA stays compact;
        # multi-world coloring uses it to resolve unified node ids
        # ``num_bodies + particle`` to a world.
        self._particle_world_id: wp.array[wp.int32] = wp.zeros(
            max(1, self.num_particles), dtype=wp.int32, device=self.device
        )
        # Length-1 sentinel :class:`ParticleContainer` for rigid-only
        # scenes -- kernels that take a particle parameter (cloth
        # element-emission, type-tag dispatch) need a non-empty SoA to
        # bind to even when the cloth branch is dead-eliminated. Allocated
        # here, not on first use: an array first allocated while a step is
        # captured belongs to that graph, so a later capture would bind
        # memory that exists only once the first graph has been launched.
        self._particle_sentinel: ParticleContainer | None = (
            particle_container_zeros(1, device=self.device) if self.particles is None else None
        )
        # Cloth-aware collision pipeline (constructed by
        # :meth:`setup_official_deformable_contacts`). ``None`` means the
        # world is rigid-only or cloth-only-with-no-contacts; in either
        # case :meth:`collide` is a no-op.
        self._collision_pipeline = None
        # Per-shape endpoint table -- length S + T, populated alongside
        # the collision pipeline. Read by the contact-ingest kernel to
        # translate ``(shape_a, shape_b)`` into unified body-or-particle
        # nodes + kind tags for the contact column header.
        self._shape_endpoints: wp.array | None = None
        # Per-shape filter id for the contact-ingest same-body filter.
        # ``None`` means rigid-only behaviour (ingest falls back to
        # ``shape_body``); cloth-aware setups install a custom array
        # so distinct cloth tris don't collapse into one filter group.
        self._shape_filter_id: wp.array | None = None
        # Standard Newton soft contacts are normalized into the existing
        # PhoenX contact-column representation. Rigid-only worlds leave these
        # fields unset and retain their direct zero-copy ingest path.
        self._official_contact_model = None
        self._normalized_contacts: Contacts | None = None
        self._official_soft_capacity: int = 0
        self._official_self_vertex_capacity: int = 0
        self._official_self_edge_capacity: int = 0
        # Self-contacts are re-detected before every substep after the first;
        # nonzero while such a refresh repacks the contacts.
        self._self_contact_refresh: bool = False
        self._refresh_substep: int = 0
        self._official_bary0 = None
        self._official_bary1 = None

        self.base_substeps = int(substeps)
        if self.base_substeps <= 0:
            raise ValueError(f"substeps must be >= 1 (got {self.base_substeps})")
        self.substeps = self.base_substeps
        self._temporal_sweep_worlds = 1
        self._temporal_joint_springs = False
        self._temporal_force_step = False
        self._temporal_contact_state = None
        self._temporal_shared_partition = True
        self._static_contact_heads = None
        self._static_contact_links = None
        self._static_contact_keys = None
        self._static_contact_values = None
        self._static_contact_phase = "prepare"
        #: Solve rigid contacts against static bodies per dynamic body on its
        #: full mass after each mass-splitting average instead of coloring them.
        self._separate_static_contacts = False
        #: Cylinder side witnesses moved onto the axis, see :func:`contact_side_witness`; empty
        #: unless :meth:`_enable_side_witnesses` found a cylinder on a body.
        self._side_witness0 = None
        self._side_witness1 = None
        self._side_shape_transform = None
        self._side_shape_scale = None
        #: Sum each contact's impulse over the step's substeps, for reported contact forces.
        self._record_contact_impulses = False
        self._contact_impulse_sum = None
        self._contact_moment_sum = None
        self.solver_iterations = int(solver_iterations)
        if self.solver_iterations < 1:
            raise ValueError(f"solver_iterations must be >= 1 (got {self.solver_iterations})")
        if velocity_relaxation not in ("each_substep", "final_substep"):
            raise ValueError("velocity_relaxation must be 'each_substep' or 'final_substep'")
        self.velocity_relaxation = velocity_relaxation
        #: Each biased sweep of a substep advances the contacts by ``1/solver_iterations``
        #: of the substep, see :mod:`~newton._src.solvers.phoenx.temporal_contacts`.
        self.temporal_iterations = bool(temporal_iterations) and int(solver_iterations) > 1
        if self.temporal_iterations and (colored_contact_headers or colored_contact_rows):
            raise ValueError("temporal_iterations requires uncolored contact headers and rows")
        # Between sweeps, contact impulses are replayed per body (see
        # :class:`ContactBodyEntries`). Only the single world without copy state
        # or with unrolled overflow-only copies also has a colored-sweep fallback.
        colored_replay = str(step_layout) == "single_world" and (
            not mass_splitting or (mass_splitting_overflow_only and mass_splitting_unrolled)
        )
        if (
            self.temporal_iterations
            and not colored_replay
            and self.max_contact_columns > 0
            and not self._temporal_gathered_replay_supported()
        ):
            raise ValueError(
                "temporal_iterations with step_layout='multi_world' or mass splitting requires CUDA, "
                "rigid bodies, and point contacts"
            )
        self._temporal_local_joints = None
        self._temporal_outer_joint_placeholder = wp.empty(0, dtype=wp.bool, device=self.device)
        self._temporal_velocity_sum = None
        self._temporal_jointed = None
        if self.temporal_iterations and self.num_bodies > 0:
            self._temporal_velocity_sum = wp.zeros(self.num_bodies, dtype=wp.vec3f, device=self.device)
            self._temporal_angular_velocity_sum = wp.zeros(self.num_bodies, dtype=wp.vec3f, device=self.device)
            self._temporal_kept_velocity = wp.zeros(self.num_bodies, dtype=wp.vec3f, device=self.device)
            self._temporal_kept_angular_velocity = wp.zeros(self.num_bodies, dtype=wp.vec3f, device=self.device)
            #: Nonzero for bodies receiving outer-step forces, see
            #: :meth:`update_temporal_jointed_bodies`.
            self._temporal_jointed = wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device)
            self._temporal_weld_entries = wp.empty(self.num_bodies, dtype=wp.int64, device=self.device)
            self._temporal_weld_marked = wp.empty(self.num_bodies, dtype=wp.int32, device=self.device)
        #: ``(substep_coefficients, sweep_coefficients, sweep_bias_rate, sweep_idt)``.
        self._temporal_contact_coefficients = None
        self._temporal_sweep_index = 0
        #: Velocity-sum reset flag of a sweep close deferred into the next sweep's fused entry.
        self._temporal_deferred_accumulate = None
        self._temporal_rows_refreshed = False
        self._temporal_record_contacts = None
        self._temporal_joint_enabled = None
        if contact_hertz is not None and not (math.isfinite(contact_hertz) and contact_hertz > 0.0):
            raise ValueError(f"contact_hertz must be None or a positive finite frequency (got {contact_hertz})")
        self.contact_hertz = None if contact_hertz is None else float(contact_hertz)
        self.velocity_iterations = int(velocity_iterations)
        if self.velocity_iterations < 0:
            raise ValueError(f"velocity_iterations must be >= 0 (got {self.velocity_iterations})")
        sleeping_requested = float(sleeping_velocity_threshold) > 0.0
        cached_prepare_unsupported = (
            self._contact_patch_enabled
            or bool(mass_splitting)
            or sleeping_requested
            or self.num_particles > 0
            or self.num_cloth_triangles > 0
            or self.num_cloth_bending > 0
            or self.num_soft_tetrahedra > 0
            or self.num_soft_hexahedra > 0
        )
        contact_capacity_hint = int(max_contact_columns if max_contact_columns is not None else rigid_contact_max)
        self._prepare_refresh_stride_policy: str = "fixed"
        if isinstance(prepare_refresh_stride, str):
            if prepare_refresh_stride != "auto":
                raise ValueError(
                    f"prepare_refresh_stride must be an integer >= 1 or 'auto' (got {prepare_refresh_stride!r})"
                )
            self._prepare_refresh_stride_policy = "auto"
            self.prepare_refresh_stride = _choose_auto_prepare_refresh_stride(
                substeps=self.substeps,
                contact_capacity_hint=contact_capacity_hint,
                cached_prepare_unsupported=cached_prepare_unsupported,
            )
        else:
            self.prepare_refresh_stride = int(prepare_refresh_stride)
        if self.prepare_refresh_stride < 1:
            raise ValueError(f"prepare_refresh_stride must be >= 1 (got {self.prepare_refresh_stride})")
        if self.prepare_refresh_stride > 3 and contact_capacity_hint > 0:
            raise NotImplementedError(
                "prepare_refresh_stride > 3 currently supports joint-only rigid worlds; "
                "contact worlds should refresh at least every third substep"
            )
        self._multi_world_scheduler_policy: str = str(multi_world_scheduler)
        self._multi_world_scheduler: str = "fast_tail"
        self._multi_world_block_dim: int = 128

        # SOR boost (successive over-relaxation): every iterate
        # multiplies its computed delta lambda by this factor before
        # clamp/apply. 1.0 = vanilla PGS. Values in (1.0, 2.0) trade
        # per-iteration aggression for fewer iters to converge on
        # smooth modes; >= 2.0 diverges on most rigid-body PGS
        # problems. Applies to every constraint type (joints,
        # contacts, cloth, soft tet) via the kernel-level sor_boost
        # arg threaded into each iterate.
        self.sor_boost: float = float(sor_boost)
        if not (0.1 <= self.sor_boost <= 2.0):
            raise ValueError(f"sor_boost must be in [0.1, 2.0] (got {self.sor_boost})")

        self._joint_pgs_enabled: wp.array[wp.int32] = wp.ones(
            max(1, self.num_joints), dtype=wp.int32, device=self.device
        )
        self._reduced_articulation = None
        self._maximal_tree_projector = None
        # Penetration-free certification data for the current step (see
        # :meth:`set_penetration_free`), and the per-world launch scratch.
        self._penetration_free_data = None
        self._penetration_free = None
        self._maximal_contact_response: MaximalContactResponse | None = None
        self._maximal_contact_schedule: MaximalContactRunSchedule | None = None
        self._direct_contact_response: DirectContactResponse | None = None
        self._direct_contact_schedule: DirectContactRunSchedule | None = None
        # Cloth-rigid contacts solved through the cloth's response; see
        # :meth:`enable_cloth_contact_response`.
        self._cloth_contact_response: ClothContactResponse | None = None
        self._direct_tree_contacts = False
        #: Every dynamic body belongs to an exact tree and each world holds at most
        #: one tree: the trees own every contact, so the colored sweeps skip them.
        self._trees_own_all_contacts = False
        self._direct_contact_response_current = False
        self._direct_factor_pending = False
        # SolverPhoenX enables reuse only for eligible static exact rows.
        self._reuse_exact_relax_factor = False
        self._reuse_direct_relax_factor_this_substep = False
        self._contact_input_active_this_step = False
        self._tree_response_factored = False
        self._regular_pgs_active_this_step = True
        self._reduced_contacts_active_this_step = False
        self._free_rigid_contacts_classic = False
        #: Counts contact ingests, so cached contact rows can tell whether they predate one.
        self._contact_ingest_count = 0
        self._reduced_constraints_active_this_step = False
        self._has_reduced_loops = False
        #: Per-world contact capacity flags, see :attr:`SolverPhoenX.constraint_overflow`.
        self._contact_overflow = wp.zeros(1, dtype=wp.bool, device=self.device)
        self._reduction_overflow_sentinel = wp.zeros(1, dtype=wp.int32, device=self.device)
        #: Mimic and joint-equality rows between maximal-coordinate joints; None without such rows.
        self._joint_couplings: MaximalJointCouplingSystem | None = None
        self._partition_active_this_step = True
        self._has_maximal_dynamic_bodies = True
        self._joint_pgs_ownership_active = False
        self._joint_pgs_all_disabled = False
        #: Set by the solver when joints are solved as blocks inside the contact sweeps.
        self.penetration_free_joint_sweeps = False

        self.num_worlds: int = int(num_worlds)
        if self.num_worlds <= 0:
            raise ValueError(f"num_worlds must be >= 1 (got {self.num_worlds})")
        if step_layout not in ("multi_world", "single_world"):
            raise ValueError(f"step_layout must be 'multi_world' or 'single_world' (got {step_layout!r})")
        self.step_layout: str = step_layout
        if (
            isinstance(mass_splitting_color_group_size, bool)
            or not isinstance(mass_splitting_color_group_size, int)
            or mass_splitting_color_group_size < 0
        ):
            raise ValueError("mass_splitting_color_group_size must be a nonnegative integer")
        self.joint_refinement_iterations = joint_refinement_iterations
        if direct_joint_projection_passes is not None and (
            isinstance(direct_joint_projection_passes, bool)
            or not isinstance(direct_joint_projection_passes, int)
            or not 1 <= direct_joint_projection_passes <= self.solver_iterations
        ):
            raise ValueError(
                "direct_joint_projection_passes must be None or an integer between 1 and solver_iterations"
            )
        self.direct_joint_projection_passes = direct_joint_projection_passes
        passes = direct_joint_projection_passes or 1
        self._direct_joint_projection_iterations = frozenset(
            block * self.solver_iterations // passes - 1 for block in range(1, passes + 1)
        )
        self.mass_splitting_color_group_size = mass_splitting_color_group_size
        if self.mass_splitting_color_group_size and (
            not mass_splitting
            or step_layout != "single_world"
            or not self.device.is_cuda
            or self.num_particles
            or self.num_cloth_triangles
            or self.num_cloth_bending
            or self.num_soft_tetrahedra
            or self.num_soft_hexahedra
            or colored_contact_headers
            or colored_contact_rows
            or contact_friction_model != "point"
            or sleeping_velocity_threshold > 0.0
            or mass_splitting_unrolled
            or sor_boost != 1.0
        ):
            raise ValueError(
                "mass_splitting_color_group_size requires CUDA single-world rigid "
                "mass splitting without packed contacts, deformables, sleeping, "
                "or unrolled mass splitting; sor_boost must be 1.0"
            )
        # Both schedules are pure performance choices: ``None`` enables them
        # wherever they apply, ``True`` insists and reports why one cannot.
        rigid_point_world = (
            self.device.is_cuda
            and not (
                self.num_particles
                or self.num_cloth_triangles
                or self.num_cloth_bending
                or self.num_soft_tetrahedra
                or self.num_soft_hexahedra
                or colored_contact_headers
                or colored_contact_rows
            )
            and contact_friction_model == "point"
        )
        rigid_single_world = rigid_point_world and step_layout == "single_world"
        island_eligible = rigid_single_world and not mass_splitting
        # The multi-world schedulers prepare a world's colors on one thread
        # group; the fused kernel then only applies the cached warm starts.
        prepare_eligible = (rigid_single_world and not mass_splitting_unrolled) or (
            rigid_point_world and step_layout != "single_world" and not cached_prepare_unsupported
        )
        if island_parallel_iterations is None:
            island_parallel_iterations = island_eligible
        elif island_parallel_iterations and not island_eligible:
            raise ValueError(
                "island_parallel_iterations requires CUDA single-world forward rigid point-contact sweeps "
                "without packed rows, mass splitting, or deformables"
            )
        if parallel_contact_prepare is None:
            parallel_contact_prepare = prepare_eligible
        elif parallel_contact_prepare and not prepare_eligible:
            raise ValueError(
                "parallel_contact_prepare requires CUDA rigid point contacts without packed rows, deformables, "
                "or unrolled mass splitting; the multi-world layouts also exclude patch friction, mass "
                "splitting, and sleeping"
            )
        self.parallel_contact_prepare = bool(parallel_contact_prepare)
        self.island_parallel_iterations = bool(island_parallel_iterations)

        if self.prepare_refresh_stride != 1 and cached_prepare_unsupported:
            raise NotImplementedError(
                "prepare_refresh_stride > 1 currently supports rigid contact/joint worlds "
                "without deformables, mass splitting, or sleeping"
            )
        self._current_substep_index: int = 0
        # Threads-per-world. ``"auto"`` lets the GPU picker decide every
        # step from colour stats; an int forces a fixed value (validated
        # against the {8, 16, 32} set the kernels have been tuned for).
        # ``_tpw_choice`` is a 1-element GPU buffer that the fast-tail
        # kernels read at the top of every launch -- see
        # :func:`_pick_threads_per_world_kernel` for the heuristic.
        if isinstance(threads_per_world, str):
            if threads_per_world != "auto":
                raise ValueError(f"threads_per_world must be 'auto' or one of (8, 16, 32) (got {threads_per_world!r})")
            # Host-side fast path: pin obvious topology/occupancy cases so
            # graph capture does not need guarded no-op fast-tail variants.
            # Small fleets still prefer 32; saturated simple robot fleets can
            # profit from 16 or 8 lanes per world depending on topology.
            self._tpw_auto, initial_tpw = _choose_initial_threads_per_world(
                num_worlds=self.num_worlds,
                num_joints=self.num_joints,
                max_contact_columns=self.max_contact_columns,
                sm_count=getattr(self.device, "sm_count", 0) or 1,
            )
        else:
            tpw_int = int(threads_per_world)
            if tpw_int not in (8, 16, 32):
                raise ValueError(f"threads_per_world must be 'auto' or one of (8, 16, 32) (got {tpw_int})")
            self._tpw_auto = False
            initial_tpw = tpw_int
        if self.device.is_cpu:
            # CPU lanes cannot synchronize between successive constraint colors.
            self._tpw_auto, initial_tpw = False, 1
        self._tpw_launch_bound: int = _STRAGGLER_BLOCK_DIM if self._tpw_auto else int(initial_tpw)
        self._tpw_choice: wp.array[wp.int32] = wp.array([initial_tpw], dtype=wp.int32, device=self.device)
        # Scratch for the picker's parallel colour-count reduction.
        # Reset to 0 each step before the reduction kernel runs.
        self._tpw_total_colours: wp.array[wp.int32] = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.gravity: wp.array[wp.vec3f] = _build_gravity_array(gravity, self.num_worlds, self.device)
        self.default_friction = float(default_friction)

        # Global per-substep damping; lazy-alloc on opt-in. Mid-simulation
        # opt-in requires re-capturing any existing CUDA graph.
        self._global_damping: wp.array[wp.float32] | None = None
        self._global_damping_host: np.ndarray | None = None

        # ----- Step time bookkeeping -----
        self.step_dt: float = 0.0
        self.substep_dt: float = 0.0

        # cid layout in the shared :class:`ConstraintContainer`:
        #   [0, num_joints):                                                                              joints
        #   [num_joints, +num_cloth_triangles):                                                           cloth tris
        #   [+num_cloth_triangles, +num_cloth_bending):                                                   cloth bending
        #   [+num_cloth_bending, +num_soft_tetrahedra):                                                   soft tets
        #   [+num_soft_tetrahedra, +num_soft_hexahedra):                                                  soft hexes
        #   [+num_soft_hexahedra, ...):                                                                   contacts
        self._cloth_bending_offset: int = self.num_joints + self.num_cloth_triangles
        self._soft_tet_offset: int = self._cloth_bending_offset + self.num_cloth_bending
        self._soft_hex_offset: int = self._soft_tet_offset + self.num_soft_tetrahedra
        self._contact_offset: int = self._soft_hex_offset + self.num_soft_hexahedra
        self._constraint_capacity: int = max(1, self._contact_offset + self.max_contact_columns)

        # Persistent grid fixed at construction (graph-capture stability).
        if max_thread_blocks is not None and int(max_thread_blocks) < 1:
            raise ValueError(f"max_thread_blocks must be >= 1 (got {max_thread_blocks})")
        self._max_thread_blocks: int | None = int(max_thread_blocks) if max_thread_blocks is not None else None
        self._singleworld_total_threads: int = _singleworld_total_threads(
            self._constraint_capacity,
            self.device,
            max_thread_blocks=self._max_thread_blocks,
            cuda_blocks_per_sm=self._singleworld_blocks_per_sm(),
        )

        self._fuse_threshold: int = int(FUSE_TAIL_MAX_COLOR_SIZE)
        self._fuse_tail_block_dim: int = int(FUSE_TAIL_BLOCK_DIM)
        # One-launch sweep: grid-barrier state (arrivals, generation, exits)
        # and the co-resident block count per kernel.
        self._one_launch_barrier: wp.array[wp.int32] = wp.zeros(4, dtype=wp.int32, device=self.device)
        self._one_launch_blocks: dict = {}

        # ----- Partitioner + per-world CSR buffers -----
        self._elements: wp.array[ElementInteractionData] = wp.zeros(
            self._constraint_capacity, dtype=ElementInteractionData, device=self.device
        )
        self._element_family: wp.array[wp.int32] = wp.zeros(
            self._constraint_capacity, dtype=wp.int32, device=self.device
        )
        self._reuse_rigid_coloring = bool(
            PHOENX_USE_GREEDY_COLORING
            and self.step_layout != "single_world"
            and not bool(mass_splitting)
            and self.device.is_cuda
            and wp.is_conditional_graph_supported()
            and self.num_particles == 0
            and self.num_cloth_triangles == 0
            and self.num_cloth_bending == 0
            and self.num_soft_tetrahedra == 0
            and self.num_soft_hexahedra == 0
        )
        self._conditional_world_coloring = self._reuse_rigid_coloring and float(sleeping_velocity_threshold) <= 0.0
        topology_capacity = self._constraint_capacity if self._reuse_rigid_coloring else 1
        self._previous_rigid_topology: wp.array[wp.int64] = wp.empty(
            topology_capacity, dtype=wp.int64, device=self.device
        )
        self._previous_topology_count: wp.array[wp.int32] = wp.array([-1], dtype=wp.int32, device=self.device)
        self._topology_rebuild: wp.array[wp.int32] = wp.ones(1, dtype=wp.int32, device=self.device)
        # Joints + cloth tris + cloth bending + soft tets are the
        # only active cids until the first contact ingest. Bending +
        # tets are populated by their respective ``populate_*`` methods.
        self._num_active_constraints: wp.array[int] = wp.array(
            [self._contact_offset],
            dtype=wp.int32,
            device=self.device,
        )
        # Mass splitting config. When ``True``, the partitioner caps at
        # ``max_colored_partitions`` colours and the overflow bucket is
        # solved with copy states (C# PhoenX behaviour). The
        # :class:`IncrementalContactPartitioner` ctor validates the cap
        # against ``GREEDY_MAX_COLORS`` / ``MAX_COLORS``.
        self.mass_splitting_enabled: bool = bool(mass_splitting)
        self.max_colored_partitions: int | None = int(max_colored_partitions) if self.mass_splitting_enabled else None
        if self.mass_splitting_enabled and int(mass_splitting_batch_size) < 1:
            raise ValueError(f"mass_splitting_batch_size must be >= 1 (got {mass_splitting_batch_size})")
        self.mass_splitting_batch_size: int = int(mass_splitting_batch_size) if self.mass_splitting_enabled else 1
        # Opt-in: drop both ``wp.capture_while`` loops on the mass-
        # splitting PGS hot path in favour of a host-side fixed
        # ``max_colored_partitions + 1`` unroll. Trade-off discussion in
        # :mod:`dispatch.single_world_mass_splitting_unrolled`.
        self.mass_splitting_unrolled: bool = bool(mass_splitting_unrolled) and self.mass_splitting_enabled
        self._configure_multi_world_scheduler(self._multi_world_scheduler_policy)
        self._dormant_contacts_allowed = True
        self._dormant_contact_dt = 0.0
        self._max_body_speed = wp.zeros(1, dtype=wp.float32, device=self.device)
        self._color_group_data = (
            color_group_topology.allocate(self._constraint_capacity, self.num_bodies, self.device)
            if self.mass_splitting_color_group_size
            else None
        )
        # Unified body-or-particle node space for the partitioner:
        # ``[0, num_bodies)`` are rigid bodies; ``[num_bodies,
        # num_bodies + num_particles)`` are particles.
        self.partitioner_algorithm: str = str(partitioner_algorithm)
        self.joint_coloring_priority = bool(joint_coloring_priority)
        if self.partitioner_algorithm == "endpoint_owner":
            if step_layout != "single_world" or not self.mass_splitting_enabled:
                raise ValueError("partitioner_algorithm=endpoint_owner requires single-world mass splitting")
        # The cache-stir defaults are needed for contact-heavy dynamic
        # rigid stacks, where a perfectly locked colouring can bias the
        # PGS fixed point over many frames. Deformable-only worlds pay
        # the recolouring cost but do not have that rigid-stack drift
        # mode, so let them reuse the cached colouring unless a caller
        # explicitly opts into stirring. Mixed rigid/deformable scenes
        # keep the rigid-stack defaults.
        _has_dynamic_rigid_rows = self.num_joints > 0
        if self.num_bodies > 0:
            motion_type = bodies.motion_type.numpy()
            inverse_mass = bodies.inverse_mass.numpy()
            _has_dynamic_rigid_rows = _has_dynamic_rigid_rows or bool(
                np.any((motion_type == int(MOTION_DYNAMIC)) & (inverse_mass > 0.0))
            )
        # The grouped average pays tile collective work for every node,
        # including single-slot rigid nodes. Use it only for particle-
        # dominant mass-splitting worlds where the cooperative slot
        # broadcast wins; keep rigid-heavy scenes on the scalar path.
        self._mass_splitting_grouped_average = bool(
            self.mass_splitting_enabled and self.device.is_cuda and self.num_particles > self.num_bodies
        )
        # Rigid contacts and joints are velocity-level constraints. Mixed
        # deformable worlds can contain position-level cloth/soft rows, so
        # they must keep the generic access-mode synchronization path.
        self._mass_splitting_velocity_only_average = bool(
            self.mass_splitting_enabled
            and self.num_particles == 0
            and self.num_cloth_triangles == 0
            and self.num_cloth_bending == 0
            and self.num_soft_tetrahedra == 0
            and self.num_soft_hexahedra == 0
        )
        if mass_splitting_overflow_only and (
            not self.mass_splitting_enabled
            or self.step_layout != "single_world"
            or not self.device.is_cuda
            or not self._mass_splitting_velocity_only_average
            or self.mass_splitting_color_group_size != 0
            or self.mass_splitting_batch_size != 1
            or not self.mass_splitting_unrolled
        ):
            raise ValueError("overflow-only mass splitting requires a rigid single world with unrolled dispatch")
        self._singleworld_overflow_only_mass_splitting = bool(mass_splitting_overflow_only)
        # One lane per one-point contact in eligible CUDA single-world rigid scenes.
        self._colored_singleton_contact_lanes = bool(
            self.device.is_cuda
            and step_layout == "single_world"
            and self._colored_contact_headers
            and self._colored_contact_rows
            and self._singleworld_overflow_only_mass_splitting
            and self.partitioner_algorithm in ("greedy", "endpoint_owner")
            and self.max_colored_partitions is not None
            and self.max_colored_partitions > 0
            and self.max_contact_columns > 0
            and self._reduced_articulation is None
            and self.num_bodies < (1 << 20)
            and float(sleeping_velocity_threshold) <= 0.0
            and not self._contact_patch_enabled
        )

        # Warm-start coloring only feeds the single-world greedy build;
        # the per-world multi-world path uses a different kernel that
        # never reads the cache. Skip the allocation in that case.
        _warm_start_active: bool = step_layout == "single_world" and self.partitioner_algorithm == "greedy"
        if self.partitioner_algorithm in ("greedy", "endpoint_owner"):
            self._partitioner = IncrementalContactPartitioner(
                max_num_interactions=self._constraint_capacity,
                max_num_nodes=max(1, self.num_bodies + self.num_particles),
                max_colored_partitions=self.max_colored_partitions,
                enable_warm_start=_warm_start_active,
                endpoint_owner_coloring=self.partitioner_algorithm == "endpoint_owner",
                device=self.device,
            )
            self._partitioner.set_locality_family(self._element_family)
            # Periodic and rotating warm-start invalidation break the coloring
            # lock-in that biases stacks of moving rigid rows.
            self._partitioner.set_warm_start_invalidate_period(4 if _has_dynamic_rigid_rows else 0)
            self._partitioner.set_warm_start_rotate_skip(_has_dynamic_rigid_rows)
            self._partitioner.set_capture_while_greedy(True)
            self._partitioner.set_speculative_coloring(True)
        else:
            raise ValueError(
                f"Unknown partitioner_algorithm '{self.partitioner_algorithm}'. Expected 'greedy' or 'endpoint_owner'."
            )

        # Mass-splitting data plane. Always allocated (sentinel-sized
        # when disabled) so the constraint kernels can take
        # :class:`CopyStateContainer` as a parameter unconditionally.
        # When ``mass_splitting_enabled`` is False the broadcast /
        # average / writeback kernels short-circuit on
        # ``highest_index_in_use[0] == 0``.
        if self.mass_splitting_enabled:
            # Worst-case emitted ``(node, partition)`` pairs for this
            # scene. Rigid-only worlds only need two endpoints per
            # contact/joint; deformable contact worlds keep the full
            # ``MAX_BODIES`` bound because soft-tet/cloth contacts can
            # touch up to eight nodes. This directly sizes the radix-sort
            # scratch used by the mass-splitting interaction graph.
            ms_capacity = _mass_splitting_copy_capacity(
                num_joints=self.num_joints,
                num_cloth_triangles=self.num_cloth_triangles,
                num_cloth_bending=self.num_cloth_bending,
                num_soft_tetrahedra=self.num_soft_tetrahedra,
                num_soft_hexahedra=self.num_soft_hexahedra,
                num_particles=self.num_particles,
                max_contact_columns=self.max_contact_columns,
            )
            ms_nodes = max(1, self.num_bodies + self.num_particles)
        else:
            # Sentinel containers — kernels see highest_index_in_use==0
            # and short-circuit. Memory cost is negligible.
            ms_capacity = 1
            ms_nodes = 1
        self._copy_state: CopyStateContainer = copy_state_container_zeros(
            capacity=ms_capacity, num_nodes=ms_nodes, device=self.device
        )
        self._interaction_graph_scratch: InteractionGraphScratch = interaction_graph_scratch_zeros(
            capacity=ms_capacity, device=self.device
        )
        # Live single-world coloring choice. Flipped to False (round-based JP)
        # if a non-captured greedy build overflows the 64-color bitmask; never
        # flipped back (JP has no chromatic bound).
        self._use_greedy_coloring: bool = bool(PHOENX_USE_GREEDY_COLORING)

        cap = self._constraint_capacity
        nw = self.num_worlds
        self._world_element_ids_by_color: wp.array[wp.int32] = wp.zeros(cap, dtype=wp.int32, device=self.device)
        self._fused_multiworld_mass_splitting = False
        self._overflow_only_mass_splitting = False
        self._world_body_ids = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._world_body_offsets = wp.zeros(nw + 1, dtype=wp.int32, device=self.device)
        if (
            self.mass_splitting_enabled
            and self.step_layout == "multi_world"
            and self._mass_splitting_velocity_only_average
        ):
            body_world = bodies.world_id.numpy()
            inverse_mass = bodies.inverse_mass.numpy()
            if not np.any((body_world < 0) & (inverse_mass > 0.0)):
                world_body_ids = [int(body) for world in range(nw) for body in np.flatnonzero(body_world == world)]
                world_body_offsets = [0]
                for world in range(nw):
                    world_body_offsets.append(world_body_offsets[-1] + int(np.count_nonzero(body_world == world)))
                self._world_body_ids = wp.array(world_body_ids or [0], dtype=wp.int32, device=self.device)
                self._world_body_offsets = wp.array(world_body_offsets, dtype=wp.int32, device=self.device)
                self._fused_multiworld_mass_splitting = True
                self._overflow_only_mass_splitting = self.num_joints == 0
        self._per_world_num_runs: wp.array[wp.int32] = wp.zeros(1, dtype=wp.int32, device=self.device)

        # Per-world coloring scratch. The first/second halves hold the stable
        # world stream/run starts and run flags/scanned run ids, respectively.
        # _per_world_assigned is 1-based colour (0 = unassigned).
        self._per_world_elements: wp.array[wp.int32] = wp.zeros(2 * cap, dtype=wp.int32, device=self.device)
        self._per_world_run_scan: wp.array[wp.int32] = wp.zeros(2 * cap, dtype=wp.int32, device=self.device)
        self._per_world_assigned: wp.array[wp.int32] = wp.zeros(cap, dtype=wp.int32, device=self.device)
        # Explicit copy-state partition for every row in a multi-world
        # mass-splitting schedule. Rigid contact-only worlds mark regular
        # colors -1 (direct body state); overflow rows use their world-local
        # batch index. Other worlds retain partition zero for regular colors.
        self._multiworld_row_partition: wp.array[wp.int32] = wp.zeros(cap, dtype=wp.int32, device=self.device)
        self._multiworld_row_batch_start: wp.array[wp.int32] = wp.zeros(cap, dtype=wp.int32, device=self.device)
        self._per_world_node_color_mask: wp.array[wp.uint64] = wp.zeros(
            max(1, self.num_bodies + self.num_particles), dtype=wp.uint64, device=self.device
        )
        #: Blocks the per-world coloring sorts the rows into: the worlds, or in one world the
        #: groups its islands are spread over, see :meth:`_group_rows_by_island`.
        self._partition_count = 0
        self._body_group: wp.array[wp.int32] = wp.empty(0, dtype=wp.int32, device=self.device)
        self._allocate_partition(nw)
        # Diagnostic flag for the serial greedy overflow bucket.
        self._per_world_greedy_overflow: wp.array[wp.int32] = wp.zeros(1, dtype=wp.int32, device=self.device)

        # Contact state split across two narrow containers:
        # ContactContainer: keyed by contact index k (warm-start, prev lambdas).
        # ContactColumnContainer: keyed by local cid (column header).
        self._contact_body_entries = None  # gathered warm start, allocated last when eligible
        self._temporal_body_rows = None
        if self.max_contact_columns > 0:
            # Substeps that reuse prepared rows advance each row's gap by the
            # substep's rigid motion, so its normal bias stays physical.
            track_gap = self.prepare_refresh_stride > 1 or self.temporal_iterations
            self._contact_container: ContactContainer = contact_container_zeros(
                self.rigid_contact_max, device=self.device, track_gap=track_gap and not self._colored_contact_rows
            )
            self._contact_cols: ContactColumnContainer = contact_column_container_zeros(
                self.max_contact_columns,
                enable_patch_friction=self._contact_patch_enabled,
                device=self.device,
            )
            self._contact_cols_packed = (
                contact_column_container_zeros(
                    self._constraint_capacity,
                    data_dwords=RIGID_CONTACT_SOLVE_DWORDS,
                    device=self.device,
                )
                if self._colored_contact_headers
                else self._contact_cols
            )
            # Packed headers use the same dynamic solver-ownership metadata.
            self._contact_cols_packed.articulation_owner = self._contact_cols.articulation_owner
            self._contact_cols_packed.static_owner = self._contact_cols.static_owner
            self._contact_container_solve = (
                contact_solve_container_zeros(
                    self.rigid_contact_max,
                    rigid_only=self._singleworld_rigid_direct(),
                    track_gap=track_gap,
                    device=self.device,
                )
                if self._colored_contact_rows
                else self._contact_container
            )
            if self.temporal_iterations and self.mass_splitting_enabled:
                # Split copies keep the physical contact compliance. Temporal contacts
                # use canonical rows; this scratch stays apart from previous-step history.
                assert self._contact_container_solve is self._contact_container
                self._contact_container.normal_compliance_scale = wp.empty(
                    self.rigid_contact_max, dtype=wp.float32, device=self.device
                )
            if self.temporal_iterations and self._contact_container_solve is self._contact_container:
                self._contact_container.sweep_relaxation = wp.ones(
                    self.rigid_contact_max, dtype=wp.float32, device=self.device
                )
                self._temporal_body_rows = wp.zeros(self.bodies.velocity.shape[0], dtype=wp.int32, device=self.device)
                #: Nonzero for body slots in weld components with an enabled free-axis
                #: joint; see :meth:`update_temporal_jointed_bodies`.
                self._temporal_joint_body = wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device)
            if self._colored_contact_rows:
                self._contact_row_counts = wp.zeros(self._constraint_capacity, dtype=wp.int32, device=self.device)
                self._contact_row_offsets = wp.zeros(self._constraint_capacity, dtype=wp.int32, device=self.device)
                self._contact_row_source_indices = wp.zeros(self.rigid_contact_max, dtype=wp.int32, device=self.device)
                self._contact_row_slots = wp.zeros(self.rigid_contact_max, dtype=wp.int32, device=self.device)
                self._contact_row_total = wp.zeros(1, dtype=wp.int32, device=self.device)
            self._enable_body_pair_grouping: bool = bool(enable_body_pair_grouping)
            self._ingest_scratch: IngestScratch | None = IngestScratch(
                rigid_contact_max=self.rigid_contact_max,
                max_contact_columns=self.max_contact_columns,
                enable_body_pair_grouping=self._enable_body_pair_grouping,
                device=self.device,
            )
            self._cid_of_contact_cur = wp.full(self.rigid_contact_max, -1, dtype=wp.int32, device=self.device)
            self._cid_of_contact_prev = wp.full(self.rigid_contact_max, -1, dtype=wp.int32, device=self.device)
            self._last_contact_generation = wp.full(1, -1, dtype=wp.int32, device=self.device)
            self._reuse_contact_indices = wp.zeros(1, dtype=wp.int32, device=self.device)
            # Number of contact slots holding live warm-start state (the prior
            # solve's contact count). Newton packs contacts into [0, count), so
            # the current->prev copy only needs to touch this many slots, not
            # the full ``rigid_contact_max`` capacity. Starts at 0 (cc zeroed).
            self._cc_valid_count = wp.zeros(1, dtype=wp.int32, device=self.device)
            # Mass splitting divides each split body's mass among its copies,
            # which would also dilute its support on static bodies. Those rows
            # need no copy: the rigid copy average solves them per body on its
            # full mass. Color-ordered rows leave those columns in canonical order.
            self._set_separate_static_contacts(
                self.mass_splitting_enabled
                and step_layout == "single_world"
                and not self.mass_splitting_unrolled
                and self._mass_splitting_velocity_only_average
                and self.device.is_cuda
                # Temporal sweeps replay colored contact impulses only.
                and not self.temporal_iterations
            )
        else:
            self._contact_container = contact_container_zeros(1, device=self.device)
            self._contact_container_solve = self._contact_container
            self._contact_cols = contact_column_container_zeros(1, device=self.device)
            self._contact_cols_packed = self._contact_cols
            self._ingest_scratch = None
            self._cid_of_contact_cur = None
            self._cid_of_contact_prev = None
            self._last_contact_generation = wp.full(1, -1, dtype=wp.int32, device=self.device)
            self._reuse_contact_indices = wp.zeros(1, dtype=wp.int32, device=self.device)
            self._cc_valid_count = wp.zeros(1, dtype=wp.int32, device=self.device)
            self._enable_body_pair_grouping = False

        self._shape_contact_compliance = None
        self._contact_views: ContactViews | None = None
        self._has_soft_contact_pd: bool = False
        self._temporal_separation_bounds = None
        self._moving_surface_only: bool = False
        self._contact_views_placeholder: ContactViews = self._make_placeholder_contact_views()

        # ----- Optional material table -----
        self._shape_material: wp.array[wp.int32] | None = None
        self._restitution_targets = None
        self._restitution_pose_corrections = None
        self._materials: wp.array[MaterialData] | None = None
        # Optional shape metadata installed for callers that do not pass it
        # directly to step(). Shape types let the solver keep SDF-specific
        # contact safeguards out of primitive stack contacts.
        self._shape_body_internal: wp.array[wp.int32] | None = None
        #: Per-shape mask of shapes whose contacts get no response (tracking volumes), or empty.
        self.shape_no_response: wp.array[wp.int32] = wp.empty(0, dtype=wp.int32, device=self.device)
        self._shape_type_internal: wp.array[wp.int32] | None = None
        # Lazy sentinel for optional per-contact stiffness/damping/friction.
        self._soft_contact_sentinel: wp.array[wp.float32] | None = None

        # Reference to the sleeping broad-phase filter data, kept alive
        # so the Warp ABI sees a stable wp.struct binding across steps.
        self._sleeping_filter_data: PhoenXSleepingFilterData | None = None

        # Sleeping pipeline. Activated by ``sleeping_velocity_threshold > 0``;
        # zero leaves every helper at ``None`` so the per-step hot path skips
        # the entire block (no kernel launches, no scratch resets).
        sleeping_threshold = float(sleeping_velocity_threshold)
        if sleeping_threshold < 0.0:
            raise ValueError(f"sleeping_velocity_threshold must be >= 0 (got {sleeping_threshold})")
        sleeping_time = float(sleeping_time_required)
        if not math.isfinite(sleeping_time) or sleeping_time < 0.0:
            raise ValueError(f"sleeping_time_required must be finite and >= 0 (got {sleeping_time})")
        self._sleeping_velocity_threshold: float = sleeping_threshold
        #: Seconds an island stays quiet before it sleeps; counted in steps of the current ``dt``.
        self._sleeping_time_required: float = sleeping_time
        self._sleeping_enabled: bool = sleeping_threshold > 0.0
        motion_threshold = float(sleeping_motion_threshold)
        if not math.isfinite(motion_threshold) or motion_threshold < 0.0:
            raise ValueError("sleeping_motion_threshold must be finite and nonnegative")
        if motion_threshold > 0.0 and not self._sleeping_enabled:
            raise ValueError("sleeping_motion_threshold requires a positive sleeping_velocity_threshold")
        self._sleeping_motion_threshold_squared = wp.float32(motion_threshold * motion_threshold)
        if sleeping_granularity not in ("island", "body"):
            raise ValueError(f"sleeping_granularity must be 'island' or 'body' (got {sleeping_granularity!r})")
        # Per-body sleeping: contacts do not join islands, so a body sleeps
        # with the bodies it shares joints with once they are all quiet.
        self._sleeping_per_body: bool = self._sleeping_enabled and sleeping_granularity == "body"
        self._sleeping_motion_history = (
            create_motion_sleep_history(self.num_bodies, self.device) if motion_threshold > 0.0 else None
        )
        self._sleeping_forced_awake = (
            wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device) if self._sleeping_enabled else None
        )
        self._sleeping_activity = (
            wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device) if self._sleeping_enabled else None
        )
        # Per body slot: a link of an actuated reduced articulation, which keeps what it touches
        # awake. Empty until :meth:`set_sleeping_load_bearing` marks links.
        self._sleeping_load_bearing = wp.zeros(0, dtype=wp.int32, device=self.device)
        # Per island root: the sleeping island touches a surface-velocity mesh.
        self._belt_island = (
            wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device) if self._sleeping_enabled else None
        )
        self._island_builder: UnionFindIslandBuilder | None = None
        self._island_interaction_bodies: wp.array2d[wp.int32] | None = None
        self._island_max_velocity: wp.array[wp.float32] | None = None
        # Per-root flag arrays, indexed by body id (the persistent
        # ``island_root`` label). Both are zeroed at the start of each
        # pass and raised by per-body atomic_max.
        #   * _island_has_external_input -- raised by sleeping bodies
        #     carrying a user wrench, consumed pre-collide by
        #     :meth:`wake_on_external_input`.
        #   * _wake_flag -- raised in-step by the self-wake kernel for
        #     sleeping bodies whose own predicted score exceeds the
        #     sleep threshold (host-side velocity / force injection).
        self._island_has_external_input: wp.array[wp.int32] | None = None
        self._runtime_joint_wake = None
        self._wake_flag: wp.array[wp.int32] | None = None
        # Per-compact-island scratch populated by
        # ``_phoenx_island_root_and_activity_kernel`` (atomic_min
        # of awake body ids per compact id). The propagate kernel reads
        # this slot when a body's hysteresis counter saturates so the
        # body can stamp ``island_root`` with a stable body-id label.
        self._island_root_per_compact: wp.array[wp.int32] | None = None
        # Per-root active flag, indexed by body id. A sleeping island
        # is "active" this step iff at least one member shares a
        # constraint with an awake dynamic body. Active islands get
        # chain edges injected into the union-find input so the awake
        # body bridging them pulls the entire sleeping group into one
        # compact island -- propagate then wakes everyone atomically.
        # Inactive sleeping islands stay filtered for free.
        self._island_active: wp.array[wp.int32] | None = None
        # Separate union-find interaction counter so chain-edge
        # injection can ``atomic_add`` past ``_num_active_constraints``
        # without affecting other consumers (collapse kernel, partitioner,
        # narrow phase). Seeded from ``_num_active_constraints[0]`` at
        # the top of each sleeping pass.
        self._uf_num_interactions: wp.array[wp.int32] | None = None
        # Per-rigid-body bounding box, unioned across every attached
        # shape's world-frame AABB. Used by the sleeping pipeline to
        # estimate a body's swept volume so the spin term in the
        # velocity score (0.5 * diagonal * |omega|) accounts for
        # off-COM shapes.
        self._body_aabb_lower: wp.array2d[wp.float32] | None = None
        self._body_aabb_upper: wp.array2d[wp.float32] | None = None
        self._body_aabb_diagonal: wp.array[wp.float32] | None = None
        self._island_num_bodies_device: wp.array[wp.int32] | None = None
        group_by_island = (
            self._multi_world_scheduler_policy == "one_world"
            and self._multi_world_scheduler == "block_world"
            and self.num_bodies > 0
        )
        if self._sleeping_enabled or group_by_island:
            if self.num_bodies <= 0:
                raise ValueError("sleeping_velocity_threshold > 0 requires num_bodies > 0")
            self._island_builder = UnionFindIslandBuilder(num_bodies_capacity=self.num_bodies, device=self.device)
            # Sleeping islands need extra chain edges to preserve their connectivity.
            capacity = self._constraint_capacity + (self.num_bodies if self._sleeping_enabled else 0)
            self._island_interaction_bodies = wp.full(
                shape=(capacity, int(MAX_BODIES_PER_INTERACTION)), value=-1, dtype=wp.int32, device=self.device
            )
            self._island_active = wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device)
            self._island_num_bodies_device = wp.array([self.num_bodies], dtype=wp.int32, device=self.device)
        if group_by_island:
            self._group_rows_by_island()
        if self._sleeping_enabled:
            self._island_max_velocity = wp.zeros(self.num_bodies, dtype=wp.float32, device=self.device)
            self._island_has_external_input = wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device)
            self._wake_flag = wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device)
            self._uf_num_interactions = wp.zeros(1, dtype=wp.int32, device=self.device)
            # Per-compact-island scratch: lowest awake body id per
            # compact id. Reset to num_bodies (a value past any real
            # body id) at the start of the sleeping pass so atomic_min
            # converges to the true minimum.
            self._island_root_per_compact = wp.full(
                self.num_bodies, value=self.num_bodies, dtype=wp.int32, device=self.device
            )
            self._body_aabb_lower = wp.zeros((self.num_bodies, 3), dtype=wp.float32, device=self.device)
            self._body_aabb_upper = wp.zeros((self.num_bodies, 3), dtype=wp.float32, device=self.device)
            self._body_aabb_diagonal = wp.zeros(self.num_bodies, dtype=wp.float32, device=self.device)
        # Per-body sleeping: per island root, the contact point of an awake
        # body on the island moves this step; and the mass properties set aside while a
        # sleeper is immovable during the substeps.
        self._contact_wake: wp.array[wp.int32] | None = None
        self._frozen_inverse_mass: wp.array[wp.float32] | None = None
        self._frozen_inverse_inertia: wp.array[wp.mat33f] | None = None
        if self._sleeping_per_body:
            self._contact_wake = wp.zeros(self.num_bodies, dtype=wp.int32, device=self.device)
            self._frozen_inverse_mass = wp.zeros(self.num_bodies, dtype=wp.float32, device=self.device)
            self._frozen_inverse_inertia = wp.zeros(self.num_bodies, dtype=wp.mat33f, device=self.device)

        # Cached references installed by :meth:`attach_collision_pipeline`.
        # When non-None, :meth:`step` falls back to them for the optional
        # ``shape_aabb_lower`` / ``shape_aabb_upper`` arguments (read only
        # when sleeping is enabled) so user code doesn't have to thread
        # the pipeline's narrow-phase AABBs through every step call.
        self._sleeping_shape_aabb_lower: wp.array[wp.vec3f] | None = None
        self._sleeping_shape_aabb_upper: wp.array[wp.vec3f] | None = None

        #: Per-body minimum biased sweeps, or ``None`` when every island runs
        #: ``solver_iterations``; see :class:`IslandIterationSchedule`.
        self.body_solver_iterations = None
        self._body_sweep_request = 0
        if body_solver_iterations is not None:
            requested = np.asarray(body_solver_iterations, dtype=np.int32).ravel()
            if requested.size > self.num_bodies:
                raise ValueError("body_solver_iterations has more entries than bodies")
            most = int(requested.max(initial=0))
            if most > self.solver_iterations:
                if self.temporal_iterations:
                    raise ValueError("body_solver_iterations does not support temporal_iterations")
                padded = np.zeros(self.num_bodies, dtype=np.int32)
                padded[: requested.size] = requested
                self.body_solver_iterations = wp.array(padded, dtype=wp.int32, device=self.device)
                self._body_sweep_request = most

        # Step-time dispatcher. Each (step_layout, mass_splitting)
        # combination has a dedicated class under :mod:`phoenx.dispatch`
        # so the hot path is straight-line with no capability checks.
        if self.step_layout == "single_world":
            if self.mass_splitting_enabled:
                if self.mass_splitting_unrolled:
                    self._dispatcher = SingleWorldMassSplittingUnrolledDispatcher(self)
                else:
                    self._dispatcher = SingleWorldMassSplittingDispatcher(self)
            else:
                self._dispatcher = SingleWorldDispatcher(self, island_parallel_iterations=island_parallel_iterations)
        else:
            self._dispatcher = (
                MultiWorldMassSplittingDispatcher(self) if self.mass_splitting_enabled else MultiWorldDispatcher(self)
            )

        if self.body_solver_iterations is not None and getattr(self._dispatcher, "_island_schedule", None) is None:
            raise ValueError(
                "body_solver_iterations above solver_iterations requires the island schedule "
                "(island_parallel_iterations)"
            )

        self._assert_invariants()

        self._pre_compile_dispatch_kernels()
        # Allocated last: eligibility depends on flags set throughout construction.
        if self._colored_contact_rows and self._gathered_warm_start_supported():
            self._contact_body_entries = ContactBodyEntries(
                self._constraint_capacity,
                self.rigid_contact_max,
                self.bodies.velocity.shape[0],
                self.device,
                joint_capacity=self.num_joints,
            )
        # Temporal warm starts only replay impulses; they need no color-order
        # dependency. Keep other layouts on their existing specialized paths.
        self._temporal_contact_body_entries = None
        if self.temporal_iterations and self.max_contact_columns > 0 and self._temporal_gathered_replay_supported():
            self._temporal_contact_body_entries = ContactBodyEntries(
                self._constraint_capacity, self.rigid_contact_max, self.bodies.velocity.shape[0], self.device
            )

    def _temporal_gathered_replay_supported(self) -> bool:
        """Whether temporal sweeps can replay contact impulses per body, see :class:`ContactBodyEntries`."""
        return bool(self.device.is_cuda and not self._contact_patch_enabled and self.num_particles == 0)

    @property
    def _colored_elements(self) -> tuple[wp.array, wp.array]:
        """The layout's colored constraint ids and their one-element count array.

        Multi-world coloring leaves out elements without a dynamic endpoint, so its
        colored prefix can be shorter than ``num_active_constraints``.
        """
        if self.step_layout == "multi_world":
            nw = self._partition_count
            return self._world_element_ids_by_color, self._world_csr_offsets[nw : nw + 1]
        return self._partitioner.element_ids_by_color, self._num_active_constraints

    def _fast_tail_fixed_tpw(self) -> int:
        """Static kernel axis for fixed-tpw launches; 0 keeps dynamic lookup."""
        return 0 if self._tpw_auto else int(self._tpw_launch_bound)

    def _fast_tail_auto_fixed_choices(self) -> tuple[int, ...]:
        """Static fast-tail variants captured for dynamic auto mode."""
        return (16, 32) if self._tpw_auto and self.step_layout != "single_world" else (self._fast_tail_fixed_tpw(),)

    def _pre_compile_dispatch_kernels(self) -> None:
        """Eagerly instantiate the factory-built PGS kernels for the current
        scene spec and parallel-compile their warp modules.

        Each ``module="unique"`` PGS dispatcher kernel (single-world
        head/fused prepare + iterate + relax, multi-world fast-tail
        prepare+iter + relax) is its own warp module and inlines the
        scene-specialised ``_dispatch_one_cid`` helper. On a cold cache
        each one costs ~10-15 s of NVRTC; loaded lazily on the first
        ``step()`` they serialise on a single Python thread.

        When ``wp.config.load_module_max_workers`` is set above 1 we
        instantiate every variant the active step layout will launch and
        hand the modules to :func:`wp.force_load`, which then drives
        codegen + NVRTC across a thread pool. The warp-side codegen
        phase is serialised on a module-level lock (see
        :func:`warp._src.context._codegen_lock`) so per-Adjoint state
        stays consistent; the heavy NVRTC step runs outside the lock.

        No-op when ``load_module_max_workers`` is unset, 0, or 1 — the
        kernels stay lazy and behaviour is bit-identical to the prior
        release.
        """
        max_workers = wp.config.load_module_max_workers
        if max_workers is None or max_workers <= 1:
            return

        kernels: list = []
        if self.step_layout == "single_world":
            kernels.extend(self._singleworld_precompile_kernels())
        else:
            include_cached_prepare = self.prepare_refresh_stride > 1
            direct = getattr(self, "_direct_equality_system", None)
            include_direct_iterate = direct is not None and direct.enabled
            if self._multi_world_scheduler == "block_world" and self._block_world_supported():
                prepare_kw = self._block_world_kernel_flags(self._multi_world_block_dim, cached_prepare=False)
                kernels.append(get_block_world_kernel(kind="prepare_plus_iterate", **prepare_kw))
                if include_cached_prepare:
                    cached_kw = self._block_world_kernel_flags(self._multi_world_block_dim, cached_prepare=True)
                    kernels.append(get_block_world_kernel(kind="prepare_plus_iterate", **cached_kw))
                relax_kw = self._block_world_kernel_flags(self._multi_world_block_dim)
                kernels.append(get_block_world_kernel(kind="relax", **relax_kw))
                if include_direct_iterate:
                    kernels.append(get_block_world_kernel(kind="iterate", **relax_kw))
            else:
                for fixed_tpw in self._fast_tail_auto_fixed_choices():
                    prepare_kw = self._fast_tail_kernel_flags(fixed_tpw, cached_prepare=False)
                    kernels.append(get_fast_tail_kernel(kind="prepare_plus_iterate", **prepare_kw))
                    if include_cached_prepare:
                        cached_kw = self._fast_tail_kernel_flags(fixed_tpw, cached_prepare=True)
                        kernels.append(get_fast_tail_kernel(kind="prepare_plus_iterate", **cached_kw))
                    relax_kw = self._fast_tail_kernel_flags(fixed_tpw)
                    kernels.append(get_fast_tail_kernel(kind="relax", **relax_kw))
                    if include_direct_iterate:
                        kernels.append(get_fast_tail_kernel(kind="iterate", **relax_kw))

        # De-duplicate by module; ``functools.cache`` already collapses
        # identical (axes-tuple) factory calls but cheap to be defensive.
        modules = list({kernel.module for kernel in kernels if kernel is not None})
        if not modules:
            return

        wp.force_load(device=self.device, modules=modules, max_workers=max_workers)

    def _singleworld_precompile_kernels(self) -> list:
        """Single-world sweep kernels the active dispatcher launches.

        CUDA sweeps run the one-launch kernel built from each prepare /
        iterate / relax head-tail pair, plus the fused tail where the head
        uses fast math; the unrolled mass-splitting dispatcher launches the
        heads. CPU sweeps launch the heads.
        """
        pairs = list(zip(*[iter(self._singleworld_kernels())] * 2, strict=True))
        if self.prepare_refresh_stride > 1:
            pairs.append(self._singleworld_cached_prepare_kernels())
        kernels = []
        for head, tail in pairs:
            if not self.device.is_cuda or self.mass_splitting_unrolled:
                kernels.append(head)
            if self.device.is_cuda:
                one_launch, drain_tail = get_singleworld_one_launch_kernel(head, tail)
                kernels.append(one_launch)
                if not drain_tail:
                    kernels.append(tail)
        return kernels

    def _singleworld_blocks_per_sm(self) -> int:
        """Resident blocks per SM of the persistent single-world grid.

        Color-ordered contact rows and dense deformable sweeps keep more
        blocks busy than rigid stacks do.
        """
        if self._colored_contact_headers:
            return 12
        if (
            self.num_particles
            or self.num_cloth_triangles
            or self.num_cloth_bending
            or self.num_soft_tetrahedra
            or self.num_soft_hexahedra
        ):
            return 8
        return 4

    def _assert_invariants(self) -> None:
        """Validate per-step buffer shapes against the documented schema."""
        expected_constraint_dwords = self.required_constraint_dwords(
            self.num_joints,
            self.num_cloth_triangles,
            self.num_soft_tetrahedra,
            self.num_cloth_bending,
            self.num_soft_hexahedra,
        )
        expected_constraint_cols = max(
            1,
            int(self.num_joints)
            + int(self.num_cloth_triangles)
            + int(self.num_cloth_bending)
            + int(self.num_soft_tetrahedra)
            + int(self.num_soft_hexahedra),
        )
        actual_constraint_shape = self.constraints.data.shape
        assert actual_constraint_shape == (expected_constraint_dwords, expected_constraint_cols), (
            f"ConstraintContainer.data has shape {actual_constraint_shape}, expected "
            f"({expected_constraint_dwords}, {expected_constraint_cols}); use "
            f"PhoenXWorld.make_constraint_container() to build it"
        )
        actual_multiplier_shape = self.constraints.multipliers.shape
        assert actual_multiplier_shape == (CONSTRAINT_MULTIPLIER_VEC4S, expected_constraint_cols), (
            f"ConstraintContainer.multipliers has shape {actual_multiplier_shape}, expected "
            f"({CONSTRAINT_MULTIPLIER_VEC4S}, {expected_constraint_cols}); use "
            f"PhoenXWorld.make_constraint_container() to build it"
        )

        expected_col_cols = max(1, int(self.max_contact_columns))
        actual_col_shape = self._contact_cols.data.shape
        assert actual_col_shape == (CONTACT_DWORDS, expected_col_cols), (
            f"ContactColumnContainer.data has shape {actual_col_shape}, "
            f"expected ({CONTACT_DWORDS}, {expected_col_cols})"
        )

        expected_cc_cols = max(1, int(self.rigid_contact_max))
        for name, expected_rows in (
            ("impulses", CC_IMPULSE_DWORDS_PER_CONTACT),
            ("prev_impulses", CC_IMPULSE_DWORDS_PER_CONTACT),
            ("lambdas", CC_DWORDS_PER_CONTACT),
            ("prev_lambdas", CC_RIGID_DWORDS_PER_CONTACT),
            ("derived", CC_DERIVED_DWORDS_PER_CONTACT),
        ):
            actual = getattr(self._contact_container, name).shape
            expected = (expected_rows, expected_cc_cols)
            if name in ("lambdas", "derived"):
                expected = contact_tile_shape(*expected)
            assert actual == expected, f"ContactContainer.{name} has shape {actual}, expected {expected}"

        gravity_n = int(self.gravity.shape[0])
        assert gravity_n == self.num_worlds, (
            f"gravity array has length {gravity_n}, expected num_worlds={self.num_worlds}"
        )

    # Material system / collision filters / placeholder contact views.

    def set_materials(
        self,
        materials: wp.array | None,
        shape_material: wp.array | None,
        *,
        has_restitution: bool | None = None,
    ) -> None:
        """Install per-shape friction and restitution materials."""
        self._materials = materials
        self._shape_material = shape_material
        if has_restitution is None:
            has_restitution = materials is not None and np.any(materials.numpy()["restitution"])
        if has_restitution and shape_material is not None:
            self._restitution_targets = wp.empty(self.rigid_contact_max, dtype=wp.vec2f, device=self.device)
            self._restitution_pose_corrections = wp.zeros((self.num_bodies, 6), dtype=wp.int64, device=self.device)
        else:
            self._restitution_targets = None
            self._restitution_pose_corrections = None

    def set_shape_body(self, shape_body: wp.array | None) -> None:
        """Install the shape->body map used by contact ingest. ``None`` clears."""
        self._shape_body_internal = shape_body

    def set_shape_type(self, shape_type: wp.array | None) -> None:
        """Install the shape type map used by contact prepare. ``None`` clears."""
        self._shape_type_internal = shape_type

    @staticmethod
    def broad_phase_filter() -> tuple:
        """Return the ``(filter_func, filter_data_type)`` tuple to pass
        as ``broad_phase_filter`` when constructing the Newton
        :class:`~newton.CollisionPipeline` that feeds this world.

        Required only when sleeping is enabled or the scene contains
        cloth / soft-body deformables (the same filter handles both
        rigid frozen-pair culling)::

            cp = newton.CollisionPipeline(
                model,
                contact_matching="sticky",
                broad_phase_filter=PhoenXWorld.broad_phase_filter(),
            )

        Pair with :meth:`attach_collision_pipeline` after constructing
        the world; that method installs the per-step filter data and
        caches the pipeline's narrow-phase AABB arrays so
        :meth:`step` doesn't need them as args.
        """
        return (phoenx_sleeping_filter, PhoenXSleepingFilterData)

    def attach_collision_pipeline(
        self,
        collision_pipeline: CollisionPipeline,
        *,
        num_rigid_shapes: int,
        shape_body: wp.array[wp.int32],
        phoenx_body_offset: int = 1,
    ) -> None:
        """Wire a rigid-only Newton :class:`~newton.CollisionPipeline`
        into PhoenX's sleeping pipeline.

        Builds the sleeping filter data with runtime fields
        populated, installs it on the pipeline, and caches the
        pipeline's per-shape AABB arrays + a PhoenX-offset shape_body
        map. After this call, the per-frame loop is the same regardless
        of whether sleeping is enabled::

            world.wake_on_external_input()  # no-op when disabled
            cp.collide(state, contacts)
            world.step(dt=dt, contacts=contacts)  # no shape_aabb args

        Pre-requisites:
          * ``collision_pipeline`` was constructed with
            ``broad_phase_filter=PhoenXWorld.broad_phase_filter()``.
          * Scene is rigid-only -- deformable scenes use the standard collision pipeline through
            :meth:`setup_official_deformable_contacts`.

        Args:
            collision_pipeline: The Newton CollisionPipeline.
            num_rigid_shapes: Total rigid shape count (= ``model.shape_count``).
            shape_body: Raw ``model.shape_body`` (Newton-index per shape;
                ``-1`` for world-anchored). PhoenX shifts each entry by
                ``+phoenx_body_offset`` internally for the contact ingest
                path; the filter sees the raw Newton array.
            phoenx_body_offset: Newton-id -> PhoenX-slot offset (1 for
                the typical "slot 0 = world anchor" convention).
        """
        if self.num_cloth_triangles > 0 or self.num_soft_tetrahedra > 0 or self.num_soft_hexahedra > 0:
            raise RuntimeError(
                "attach_collision_pipeline is rigid-only; cloth / soft-tet / soft-hex scenes "
                "use setup_official_deformable_contacts()"
            )

        shape_body_np = shape_body.numpy() if isinstance(shape_body, wp.array) else np.asarray(shape_body)
        shape_body_phx = np.where(shape_body_np < 0, 0, shape_body_np + int(phoenx_body_offset))
        shape_body_phx_arr = wp.array(shape_body_phx.astype(np.int32), dtype=wp.int32, device=self.device)
        self.set_shape_body(shape_body_phx_arr)
        if getattr(collision_pipeline, "unified_shape_type", None) is not None:
            self.set_shape_type(collision_pipeline.unified_shape_type)

        filter_data = build_phoenx_sleeping_filter_data(
            sleeping_enabled=self._sleeping_enabled,
            phoenx_body_offset=int(phoenx_body_offset),
            shape_mesh_properties=collision_pipeline.model._shape_mesh_properties
            if collision_pipeline._rigid_contact_surface_velocity
            else None,
            shape_body=shape_body if self._sleeping_enabled else None,
            body_island_root=self.bodies.island_root if self._sleeping_enabled else None,
            body_motion_type=self.bodies.motion_type if self._sleeping_enabled else None,
            device=self.device,
        )
        collision_pipeline.set_broad_phase_filter_data(filter_data)
        self._sleeping_filter_data = filter_data
        if collision_pipeline._rigid_contact_surface_velocity:
            self._enable_contact_surface_velocity()

        if self._sleeping_enabled:
            nphase = collision_pipeline.narrow_phase
            self._sleeping_shape_aabb_lower = nphase.shape_aabb_lower
            self._sleeping_shape_aabb_upper = nphase.shape_aabb_upper

    # Kinematic pose scripting.

    def set_kinematic_pose(
        self,
        body: int,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float],
    ) -> None:
        """Script a kinematic body's end-of-next-step pose. The next step
        infers velocity and lerps/slerps across substeps. Use
        :meth:`set_kinematic_poses_batch` for many bodies."""
        if body < 0 or body >= self.num_bodies:
            raise IndexError(f"set_kinematic_pose: body index {body} out of range [0, {self.num_bodies})")
        mt = int(self.bodies.motion_type.numpy()[body])
        if mt != int(MOTION_KINEMATIC):
            raise ValueError(
                f"set_kinematic_pose(body={body}): body motion_type is "
                f"{mt} (not MOTION_KINEMATIC={int(MOTION_KINEMATIC)}). "
                "Only kinematic bodies can be pose-scripted."
            )
        body_arr = wp.array([int(body)], dtype=wp.int32, device=self.device)
        pos_arr = wp.array([tuple(float(c) for c in position)], dtype=wp.vec3f, device=self.device)
        orient_arr = wp.array(
            [tuple(float(c) for c in orientation)],
            dtype=wp.quatf,
            device=self.device,
        )
        wp.launch(
            _set_kinematic_pose_batch_kernel,
            dim=1,
            inputs=[self.bodies, body_arr, pos_arr, orient_arr],
            device=self.device,
        )

    def set_kinematic_poses_batch(
        self,
        body_ids: wp.array,
        positions: wp.array,
        orientations: wp.array,
    ) -> None:
        """Batched :meth:`set_kinematic_pose`. Non-kinematic body_ids are
        silently ignored by the kernel; pre-filter on host for strict validation."""
        n = int(body_ids.shape[0])
        if n == 0:
            return
        if positions.shape[0] != n or orientations.shape[0] != n:
            raise ValueError(
                "set_kinematic_poses_batch: body_ids, positions, orientations "
                f"must share length (got {n}, {positions.shape[0]}, "
                f"{orientations.shape[0]})"
            )
        wp.launch(
            _set_kinematic_pose_batch_kernel,
            dim=n,
            inputs=[self.bodies, body_ids, positions, orientations],
            device=self.device,
        )

    # Joint initialisation.

    @staticmethod
    def required_constraint_dwords(
        num_joints: int,
        num_cloth_triangles: int = 0,
        num_soft_tetrahedra: int = 0,
        num_cloth_bending: int = 0,
        num_soft_hexahedra: int = 0,
    ) -> int:
        """Dword width for joint/cloth/soft rows; contacts use separate storage."""
        widths = [1]
        if int(num_joints) > 0:
            widths.append(int(JOINT_CONSTRAINT_DWORDS))
        if int(num_cloth_triangles) > 0:
            widths.append(int(CLOTH_TRIANGLE_DWORDS))
        if int(num_cloth_bending) > 0:
            widths.append(int(CLOTH_BENDING_DWORDS))
        if int(num_soft_tetrahedra) > 0:
            # Both ARAP and block Neo-Hookean variants share this cid
            # range; the choice is made at populate time. Reserve enough
            # dwords for either variant up-front so the container stays
            # static across runs.
            widths.append(int(SOFT_TET_DWORDS))
            widths.append(int(SOFT_TET_NEOHOOKEAN_DWORDS))
        if int(num_soft_hexahedra) > 0:
            widths.append(int(SOFT_HEX_DWORDS))
        return max(widths)

    @staticmethod
    def make_constraint_container(
        num_joints: int,
        device: wp.context.Devicelike = None,
        num_cloth_triangles: int = 0,
        num_soft_tetrahedra: int = 0,
        num_cloth_bending: int = 0,
        num_soft_hexahedra: int = 0,
    ) -> ConstraintContainer:
        """Factory for a correctly-sized :class:`ConstraintContainer`.

        cid layout:

        * ``[0, num_joints)`` -- joints
        * ``[num_joints, +num_cloth_triangles)`` -- cloth triangles
        * ``[..., +num_cloth_bending)`` -- cloth bending hinges
        * ``[..., +num_soft_tetrahedra)`` -- soft-body tets
        * ``[..., +num_soft_hexahedra)`` -- soft-body hexes
        """
        cap = max(
            1,
            int(num_joints)
            + int(num_cloth_triangles)
            + int(num_cloth_bending)
            + int(num_soft_tetrahedra)
            + int(num_soft_hexahedra),
        )
        return constraint_container_zeros(
            num_constraints=cap,
            num_dwords=PhoenXWorld.required_constraint_dwords(
                num_joints,
                num_cloth_triangles,
                num_soft_tetrahedra,
                num_cloth_bending,
                num_soft_hexahedra,
            ),
            device=device,
        )

    def initialize_joint_constraints(
        self,
        body1: wp.array,
        body2: wp.array,
        anchor1: wp.array,
        anchor2: wp.array,
        hertz: wp.array,
        damping_ratio: wp.array,
        joint_mode: wp.array,
        drive_mode: wp.array,
        target: wp.array,
        target_velocity: wp.array,
        max_force_drive: wp.array,
        stiffness_drive: wp.array,
        damping_drive: wp.array,
        min_value: wp.array,
        max_value: wp.array,
    ) -> None:
        """Pack ``num_joints`` actuated-DBS joint columns. Call once after
        :meth:`__init__`, before the first :meth:`step`. All input arrays must
        be length ``num_joints``.

        Args:
            body1, body2: ``wp.array[int32]`` per-joint body indices.
            anchor1, anchor2: ``wp.array[vec3f]`` world-space anchors
                at init. Line from ``anchor1`` to ``anchor2`` defines
                the joint axis for revolute / prismatic modes.
            hertz, damping_ratio: Positional-block soft-constraint
                frequency [Hz] and damping ratio.
            joint_mode: Per-joint ``JOINT_MODE_*`` tag
                (``wp.array[int32]``).
            drive_mode: Per-joint ``DRIVE_MODE_*`` tag.
            target, target_velocity: PD setpoints [rad / rad/s for
                revolute, m / m/s for prismatic].
            max_force_drive, stiffness_drive, damping_drive: Drive
                impulse cap and PD gains. ``stiffness_drive ==
                damping_drive == 0`` disables the drive row.
            min_value, max_value: Limit window (``min > max``
                disables).
        """
        if self.num_joints <= 0:
            return
        wp.launch(
            joint_constraint_initialize_kernel,
            dim=self.num_joints,
            inputs=[
                self.constraints,
                self.bodies,
                wp.int32(0),  # cid_offset -- joints start at cid 0
                body1,
                body2,
                anchor1,
                anchor2,
                hertz,
                damping_ratio,
                joint_mode,
                drive_mode,
                target,
                target_velocity,
                max_force_drive,
                stiffness_drive,
                damping_drive,
                min_value,
                max_value,
            ],
            device=self.device,
        )

    def set_joint_pgs_ownership(self, joint_pgs_enabled: np.ndarray) -> None:
        """Set joint ownership: 0 disabled, 1 prepare and iterate, 2 prepare only."""
        enabled = np.asarray(joint_pgs_enabled, dtype=np.int32)
        if enabled.shape != (self.num_joints,):
            raise ValueError(f"joint_pgs_enabled must have shape ({self.num_joints},), got {enabled.shape}")
        self._joint_pgs_enabled.assign(enabled)
        self._joint_pgs_ownership_active = True
        self._joint_pgs_all_disabled = not bool(enabled.any())

    def set_reduced_articulation(self, articulation: ReducedPhoenXArticulation, joint_pgs_enabled: np.ndarray) -> None:
        """Bind a reduced backend and transfer ownership of selected joint columns."""
        self.set_joint_pgs_ownership(joint_pgs_enabled)
        self._reduced_articulation = articulation
        articulation.contact_block_system.configure_schedule(
            self.max_contact_columns,
            self.num_worlds,
            body_pair_grouping=self._enable_body_pair_grouping,
            contact_capacity=self._contact_container.impulses.shape[1],
        )
        self._has_reduced_loops = articulation.loop_system.count > 0 or articulation.coupling_system is not None
        # Contacts that move a body but touch no tree go to the regular solver, which the
        # reduced system's fallback would solve far slower.
        self._free_rigid_contacts_classic = bool(articulation.contact_block_system.free_rigid_pairs_possible)
        self._has_maximal_dynamic_bodies = bool(np.any(self.bodies.motion_type.numpy() == int(MOTION_DYNAMIC)))

    def _particles_or_sentinel(self) -> ParticleContainer:
        """Return the particle SoA, allocating a length-1 sentinel for
        rigid-only scenes so kernels with a particle parameter still
        have something to bind."""
        if self.particles is not None:
            return self.particles
        return self._particle_sentinel

    def _copy_particle_world_ids_from_model(self, model: Model) -> None:
        """Copy model particle world ids into the scheduler metadata buffer."""
        if self.num_particles == 0:
            return
        particle_world = getattr(model, "particle_world", None)
        if particle_world is None:
            if self.num_worlds > 1:
                raise RuntimeError("multi-world PhoenX deformable scheduling requires model.particle_world")
            self._particle_world_id.fill_(0)
            return
        if int(particle_world.shape[0]) != self.num_particles:
            raise ValueError(
                f"model.particle_world length ({particle_world.shape[0]}) != world.num_particles ({self.num_particles})"
            )
        wp.copy(self._particle_world_id, particle_world)

    def _copy_particle_world_ids_from_array(self, particle_world: wp.array[wp.int32] | None) -> None:
        """Copy caller-supplied particle world ids for array-backed soft rows."""
        if self.num_particles == 0:
            return
        if particle_world is None:
            if self.num_worlds > 1:
                raise RuntimeError(
                    "multi-world PhoenX deformable scheduling requires particle_world for array-backed particles"
                )
            self._particle_world_id.fill_(0)
            return
        if int(particle_world.shape[0]) != self.num_particles:
            raise ValueError(
                f"particle_world length ({particle_world.shape[0]}) != world.num_particles ({self.num_particles})"
            )
        wp.copy(self._particle_world_id, particle_world)

    def _refresh_has_position_level_writers(self) -> None:
        """Stamp :attr:`BodyContainer.has_position_level_writers` from
        the current cloth-triangle / cloth-bending / soft-tet counts.

        Only those constraint types ever write
        ``ACCESS_MODE_POSITION_LEVEL``, so the flag is 1 iff any of
        them is present. :func:`body_set_access_mode` reads this single
        element first; in rigid-only scenes the load is warp-uniform
        and the whole flip dead-code-eliminates.
        """
        flag = int(
            self.num_cloth_triangles > 0
            or self.num_cloth_bending > 0
            or self.num_soft_tetrahedra > 0
            or self.num_soft_hexahedra > 0
        )
        self.bodies.has_position_level_writers.fill_(flag)

    def _refresh_deformable_color_order(self) -> None:
        """Order the partitioner's colouring of the deformable rows.

        Deformable rows have static topology, but the per-frame greedy
        colouring with random priorities and body-pair warm starts needs
        about 25% more colours than a good static colouring (cloth grid:
        27-28 vs 22, tet block: 44-48 vs 36). Every colour costs a grid-wide
        barrier per sweep, so colour the row conflict graph once on the host
        (MCS, as ``ModelBuilder.color``) and encode the colour classes in the
        rows' priorities: the speculative colouring then reproduces that
        colouring on every build. Rigid rows keep their random priorities.
        """
        partitioner = getattr(self, "_partitioner", None)
        begin = int(self.num_joints)
        end = int(self._contact_offset)
        if partitioner is None or end <= begin or self.particles is None:
            return
        if not hasattr(partitioner, "set_cold_element_range"):
            return
        num_rows = end - begin
        self._assign_hinges_to_triangles()
        data = self.constraints.data.numpy()
        nodes = data[1:9, begin:end].view(np.int32).T.copy()
        width = np.full(num_rows, 8, dtype=np.int32)
        tri_end = self.num_cloth_triangles
        bend_end = tri_end + self.num_cloth_bending
        tet_end = bend_end + self.num_soft_tetrahedra
        width[:tri_end] = 3
        width[tri_end:tet_end] = 4
        if tri_end > 0 and bend_end > tri_end:
            # Merged hinges: the triangle row also touches each owned hinge's
            # opposite vertex; the owned hinge row itself is not colored.
            owned = data[CLOTH_BENDING_OWNER_OFFSET, begin + tri_end : begin + bend_end].view(np.int32) >= 0
            width[tri_end:bend_end][owned] = 0
            hinge_nodes = nodes[tri_end:bend_end, :2]
            for k in range(3):
                h = data[CLOTH_TRIANGLE_HINGE0_OFFSET + k, begin : begin + tri_end].view(np.int32)
                has = h >= 0
                opp = hinge_nodes[h[has] - begin - tri_end]
                tri_nodes = nodes[:tri_end, :3][has]
                first_in_tri = (opp[:, :1] == tri_nodes).any(axis=1)
                extra = np.where(first_in_tri, opp[:, 1], opp[:, 0])
                nodes[np.flatnonzero(has), 3 + k] = extra
                nodes[np.flatnonzero(~has), 3 + k] = -1
            width[:tri_end] = 6
        particle = nodes - int(self.num_bodies)
        inv_mass = self.particles.inverse_mass.numpy()
        valid = (np.arange(8)[None, :] < width[:, None]) & (particle >= 0) & (particle < inv_mass.shape[0])
        valid[valid] &= inv_mass[particle[valid]] > 0.0
        rows = np.broadcast_to(np.arange(num_rows)[:, None], nodes.shape)[valid]
        keys = particle[valid]
        # A row can list a particle twice (a boundary hinge repeats its edge
        # vertex). Unique (particle, row) pairs keep self-loops out of the
        # conflict graph; the native colouring writes out of bounds on them.
        incidence = np.unique(np.stack([keys, rows], axis=1), axis=0)
        keys, rows = incidence[:, 0], incidence[:, 1]
        pairs = []
        for d in range(1, int(np.bincount(keys).max(initial=0))):
            same = keys[d:] == keys[:-d]
            pairs.append(np.stack([rows[:-d][same], rows[d:][same]], axis=1))
        colors = wp.zeros(num_rows, dtype=wp.int32, device="cpu")
        num_colors = 1
        if pairs:
            edges = np.unique(np.concatenate(pairs).astype(np.int64), axis=0)
            if edges.shape[0] > 0:
                num_colors = wp.utils.graph_coloring_assign(
                    wp.array(edges.astype(np.int32), dtype=wp.int32, device="cpu"),
                    colors,
                    wp.utils.GraphColoringAlgorithm.MCS,
                )
        # Priority bits 18..23 hold the colour class rank, the low bits keep
        # the random tiebreaker. The class order is reshuffled every build:
        # a fixed order biases the XPBD splitting in one direction (5% extra
        # stretch in a hanging tet bar at 8 substeps), a random one does not.
        top = min(int(num_colors), 63)
        cls = np.minimum(colors.numpy(), top - 1).astype(np.int32)
        random_values = partitioner._random_values.numpy()
        self._deformable_color_class = wp.array(cls, dtype=wp.int32, device=self.device)
        self._deformable_color_tiebreak = wp.array(
            (random_values[begin:end] & 0x3FFFF).astype(np.int32), dtype=wp.int32, device=self.device
        )
        self._deformable_color_classes = top
        self._deformable_color_begin = begin
        if getattr(self, "_deformable_color_counter", None) is None:
            self._deformable_color_counter = wp.zeros(1, dtype=wp.int32, device=self.device)
            self._deformable_color_rank = wp.zeros(63, dtype=wp.int32, device=self.device)
        self._rotate_deformable_color_order()
        partitioner.set_cold_element_range(begin, end)

    def _assign_hinges_to_triangles(self) -> None:
        """Merge each interior bending hinge into the row of an adjacent triangle.

        A hinge shares its edge with two triangles, and the hinge rows push a
        cloth grid from 7 colours (triangles alone) to 22. A triangle row that
        also solves up to three adjacent hinges needs 12. The rows keep their
        own math and multipliers; only the row grouping changes. Hinges go to
        the adjacent triangle with fewer hinges so far; boundary hinges and
        hinges whose triangles are full stay separate rows. Skipped with mass
        splitting, whose copy-state slots are per colored row.
        """
        tri_count = int(self.num_cloth_triangles)
        hinge_count = int(self.num_cloth_bending)
        if tri_count == 0 or hinge_count == 0:
            return
        begin = int(self.num_joints)
        tri_begin, hinge_begin = begin, begin + tri_count
        data = self.constraints.data.numpy()
        idata = data.view(np.int32)
        idata[CLOTH_BENDING_OWNER_OFFSET, hinge_begin : hinge_begin + hinge_count] = -1
        for k in range(3):
            idata[CLOTH_TRIANGLE_HINGE0_OFFSET + k, tri_begin : tri_begin + tri_count] = -1
        if not self.mass_splitting_enabled:
            tri = idata[1:4, tri_begin : tri_begin + tri_count].T
            hinge = idata[1:5, hinge_begin : hinge_begin + hinge_count].T
            tri_of = {frozenset(t): i for i, t in enumerate(tri.tolist())}
            load = np.zeros(tri_count, dtype=np.int32)
            for h, (o0, o1, v1, v2) in enumerate(hinge.tolist()):
                if o0 == v1 or o1 == v1:
                    continue  # boundary hinge (no-op row)
                a = tri_of.get(frozenset((o0, v1, v2)), -1)
                b = tri_of.get(frozenset((o1, v1, v2)), -1)
                free = [t for t in (a, b) if t >= 0 and load[t] < 3]
                if not free:
                    continue
                choice = min(free, key=lambda t: load[t])
                idata[CLOTH_TRIANGLE_HINGE0_OFFSET + load[choice], tri_begin + choice] = hinge_begin + h
                idata[CLOTH_BENDING_OWNER_OFFSET, hinge_begin + h] = tri_begin + choice
                load[choice] += 1
        self.constraints.data.assign(data)

    def _rotate_deformable_color_order(self) -> None:
        """Shuffle the deformable colour-class order for the next colouring build."""
        if getattr(self, "_deformable_color_class", None) is None:
            return
        wp.launch(
            _shuffle_color_classes_kernel,
            dim=1,
            inputs=[
                self._deformable_color_rank,
                wp.int32(self._deformable_color_classes),
                self._deformable_color_counter,
            ],
            device=self.device,
        )
        wp.launch(
            _deformable_color_priorities_kernel,
            dim=self._deformable_color_class.shape[0],
            inputs=[
                self._deformable_color_class,
                self._deformable_color_tiebreak,
                self._deformable_color_rank,
                wp.int32(self._deformable_color_classes),
                wp.int32(self._deformable_color_begin),
            ],
            outputs=[self._partitioner._random_values],
            device=self.device,
        )

    def populate_cloth_triangles_from_model(
        self,
        model: Model,
        *,
        beta_lambda: float = 0.1,
        beta_mu: float = 0.1,
    ) -> None:
        """Stamp cloth-triangle constraint rows from a Newton :class:`Model`.

        Reads ``model.particle_q`` / ``particle_qd`` / ``particle_inv_mass``
        / ``tri_indices`` / ``tri_materials``. Triangle cids occupy
        ``[num_joints, num_joints + num_cloth_triangles)`` in the
        :class:`ConstraintContainer`. Also runs a host-side greedy
        graph coloring pass (one-shot at populate time) so the
        per-substep iterate kernel can launch parallel-safe kernels
        per color group.
        """
        if self.num_cloth_triangles == 0:
            return
        if self.particles is None:
            raise RuntimeError("populate_cloth_triangles_from_model requires num_particles > 0")
        model_particle_count = int(model.particle_count)
        model_tri_count = int(model.tri_count)
        if model_particle_count != self.num_particles:
            raise ValueError(
                f"populate_cloth_triangles_from_model: model.particle_count "
                f"({model_particle_count}) != world.num_particles ({self.num_particles})"
            )
        if model_tri_count != self.num_cloth_triangles:
            raise ValueError(
                f"populate_cloth_triangles_from_model: model.tri_count "
                f"({model_tri_count}) != world.num_cloth_triangles ({self.num_cloth_triangles})"
            )
        wp.copy(self.particles.position, model.particle_q)
        wp.copy(self.particles.velocity, model.particle_qd)
        wp.copy(self.particles.inverse_mass, model.particle_inv_mass)
        self._copy_particle_world_ids_from_model(model)
        wp.launch(
            cloth_init_triangle_rows_kernel,
            dim=self.num_cloth_triangles,
            inputs=[
                self.constraints,
                wp.int32(self.num_joints),  # cid_offset
                wp.int32(self.num_bodies),
                model.tri_indices,
                model.particle_q,
                model.tri_materials,
                wp.float32(beta_lambda),
                wp.float32(beta_mu),
            ],
            device=self.device,
        )
        # Bump the active-constraint count so the partitioner sees the
        # cloth-triangle suffix from the very first step.
        self._num_active_constraints.fill_(self._contact_offset)
        self._refresh_deformable_color_order()

    def populate_cloth_bending_from_model(
        self,
        model: Model,
    ) -> None:
        """Stamp cloth-bending constraint rows from a Newton :class:`Model`.

        Reads ``model.particle_q`` / ``edge_indices`` /
        ``edge_bending_properties``. Cloth-bending cids occupy
        ``[num_joints + num_cloth_triangles, num_joints +
        num_cloth_triangles + num_cloth_bending)``.

        Newton's bending edges are stored as
        ``edge_indices[t] = (o0, o1, v1, v2)`` where ``v1, v2`` are the
        shared edge and ``o0, o1`` are the two opposite vertices.
        Boundary edges (``o0 < 0`` or ``o1 < 0``) are emitted as
        no-op constraints by the init kernel.
        """
        if self.num_cloth_bending == 0:
            return
        if self.particles is None:
            raise RuntimeError("populate_cloth_bending_from_model requires num_particles > 0")
        model_particle_count = int(model.particle_count)
        model_edge_count = int(model.edge_count)
        if model_particle_count != self.num_particles:
            raise ValueError(
                f"populate_cloth_bending_from_model: model.particle_count "
                f"({model_particle_count}) != world.num_particles ({self.num_particles})"
            )
        if model_edge_count != self.num_cloth_bending:
            raise ValueError(
                f"populate_cloth_bending_from_model: model.edge_count "
                f"({model_edge_count}) != world.num_cloth_bending ({self.num_cloth_bending})"
            )
        wp.copy(self.particles.position, model.particle_q)
        wp.copy(self.particles.velocity, model.particle_qd)
        wp.copy(self.particles.inverse_mass, model.particle_inv_mass)
        self._copy_particle_world_ids_from_model(model)
        wp.launch(
            cloth_bending_init_rows_kernel,
            dim=self.num_cloth_bending,
            inputs=[
                self.constraints,
                wp.int32(self._cloth_bending_offset),
                wp.int32(self.num_bodies),
                model.edge_indices,
                model.edge_rest_angle,
                model.edge_bending_properties,
                wp.float32(1.0e-6),  # alpha floor
            ],
            device=self.device,
        )
        self._num_active_constraints.fill_(self._contact_offset)
        self._refresh_deformable_color_order()

    def populate_soft_tetrahedra_from_model(
        self,
        model: Model,
        *,
        constraint_type: SoftBodyConstraintType = SoftBodyConstraintType.ARAP,
        beta_lambda: float = 0.1,
        beta_mu: float = 0.1,
    ) -> None:
        """Stamp soft-tetrahedron constraint rows from a Newton :class:`Model`.

        Reads ``model.particle_q`` / ``particle_qd`` / ``particle_inv_mass``
        / ``tet_indices`` / ``tet_poses`` / ``tet_materials``. Soft-tet cids
        occupy ``[num_joints + num_cloth_triangles, num_joints +
        num_cloth_triangles + num_soft_tetrahedra)`` in the
        :class:`ConstraintContainer`.

        ``tet_poses[t]`` is the pre-inverted rest-pose 3x3 stamped by
        :meth:`newton.ModelBuilder.add_tetrahedron`. ``tet_materials[t]``
        is ``(k_mu, k_lambda, k_damp)`` in SI Pa / Pa / dimensionless.

        Idempotent across multiple calls. May be combined with
        :meth:`populate_cloth_triangles_from_model` in the same scene;
        each populator stamps its own cid range and bumps
        ``_num_active_constraints`` to the joint + cloth + soft-tet sum.

        Args:
            constraint_type: Selects between the corotational ARAP shear
                row (:attr:`SoftBodyConstraintType.ARAP`) and the
                block-coupled stable Neo-Hookean variant
                (:attr:`SoftBodyConstraintType.BLOCK_NEOHOOKEAN`) from
                Ton-That, Kry & Andrews 2024. Both variants share the
                same row range; the per-row constraint type tag at dword
                0 routes the dispatcher to the matching kernel. Default
                preserves the prior single-row ARAP behaviour for
                backward compatibility.
            beta_mu: Macklin XPBD damping on the shear (ARAP) /
                deviatoric (Neo-Hookean) row [1/s]. Enters the lambda
                numerator as ``gamma_mu * grad . (x -
                position_prev_substep)`` with ``gamma_mu = beta_mu *
                substep_dt`` -- velocity-projected damping that does NOT
                damp at rest. ``0.0`` => bare XPBD; ``~0.1`` settles a
                free-falling soft cube within ~30 substeps.
            beta_lambda: Damping on the volume / hydrostatic row [1/s].
                Used by the block Neo-Hookean variant; reserved for the
                ARAP variant (volume row not implemented there).
        """
        if self.num_soft_tetrahedra == 0:
            return
        if self.particles is None:
            raise RuntimeError("populate_soft_tetrahedra_from_model requires num_particles > 0")
        model_particle_count = int(model.particle_count)
        model_tet_count = int(model.tet_count)
        if model_particle_count != self.num_particles:
            raise ValueError(
                f"populate_soft_tetrahedra_from_model: model.particle_count "
                f"({model_particle_count}) != world.num_particles ({self.num_particles})"
            )
        if model_tet_count != self.num_soft_tetrahedra:
            raise ValueError(
                f"populate_soft_tetrahedra_from_model: model.tet_count "
                f"({model_tet_count}) != world.num_soft_tetrahedra ({self.num_soft_tetrahedra})"
            )
        # Only re-copy particle SoA if cloth populate hasn't already done so;
        # both populators read the same model.particle_q so the result is
        # identical. Keeping the copy idempotent simplifies the call order.
        wp.copy(self.particles.position, model.particle_q)
        wp.copy(self.particles.velocity, model.particle_qd)
        wp.copy(self.particles.inverse_mass, model.particle_inv_mass)
        self._copy_particle_world_ids_from_model(model)
        if constraint_type == SoftBodyConstraintType.BLOCK_NEOHOOKEAN:
            wp.launch(
                soft_tet_neohookean_init_rows_kernel,
                dim=self.num_soft_tetrahedra,
                inputs=[
                    self.constraints,
                    wp.int32(self._soft_tet_offset),
                    wp.int32(self.num_bodies),
                    model.tet_indices,
                    model.particle_q,
                    model.tet_poses,
                    model.tet_materials,
                    wp.float32(beta_lambda),  # hydrostatic-row damping
                    wp.float32(beta_mu),  # deviatoric-row damping
                ],
                device=self.device,
            )
            self._soft_tet_uses_neohookean = True
        else:
            wp.launch(
                soft_tet_init_rows_kernel,
                dim=self.num_soft_tetrahedra,
                inputs=[
                    self.constraints,
                    wp.int32(self._soft_tet_offset),  # cid_offset (after joints, cloth tris, cloth bending)
                    wp.int32(self.num_bodies),
                    model.tet_indices,
                    model.particle_q,
                    model.tet_poses,
                    model.tet_materials,
                    wp.float32(beta_lambda),
                    wp.float32(beta_mu),
                ],
                device=self.device,
            )
            self._soft_tet_uses_neohookean = False
        self._num_active_constraints.fill_(self._contact_offset)
        self._refresh_deformable_color_order()

    def populate_soft_hexahedra_from_arrays(
        self,
        hex_indices: wp.array,  # wp.array2d[wp.int32], shape [num_hexahedra, 8]
        particle_q: wp.array,  # wp.array[wp.vec3f], rest particle positions
        hex_materials: wp.array,  # wp.array2d[wp.float32], shape [num_hexahedra, 4] = (k_mu, k_lambda, beta_h, beta_d)
        particle_qd: wp.array | None = None,  # wp.array[wp.vec3f], initial particle velocities (optional)
        particle_inv_mass: wp.array | None = None,  # wp.array[wp.float32], optional inverse masses
        particle_world: wp.array[wp.int32] | None = None,  # Optional particle world ids
        *,
        strain_model: str | int = "trace",
    ) -> None:
        """Stamp soft-hexahedron constraint rows from caller-supplied arrays.

        Hex constraints occupy ``[num_joints + num_cloth_triangles +
        num_cloth_bending + num_soft_tetrahedra, num_joints + ... +
        num_soft_hexahedra)`` in the :class:`ConstraintContainer`.
        Builds ``inv_rest = J^{-T}`` and ``rest_volume = 8 det(J)``
        from the rest corner positions of each hex; converts the per-
        element ``(k_mu, k_lambda)`` Lame pair into mixed strain/volume
        compliances ``alpha^H = 1/(k_lambda * V)``,
        ``alpha^D = 1/(k_mu * V)`` and the rest offset
        ``gamma = 1 + k_mu / k_lambda``. ``strain_model="trace"``
        uses the xpbd-fem-style integrated trace strain. ``"arap"``
        uses integrated per-Gauss-point ARAP strain coupled with the
        same center volume row.

        Caller is responsible for stamping ``hex_indices[h, 0..7]`` in
        canonical isoparametric 8-corner order (see
        :mod:`constraint_soft_hexahedron`).

        Args:
            hex_indices: ``[num_hexahedra, 8]`` int32 particle indices
                per hex, in canonical corner order.
            particle_q: ``[num_particles, 3]`` float32 rest positions.
                Copied into :attr:`particles.position`.
            hex_materials: ``[num_hexahedra, 4]`` float32
                ``(k_mu, k_lambda, beta_h, beta_d)`` per hex.
                ``k_mu`` / ``k_lambda`` are the second / first Lame
                parameters [Pa]; ``beta_h`` / ``beta_d`` are Macklin
                XPBD damping coefficients on the volume / strain rows
                [1/s] (``0`` => bare XPBD).
            particle_qd: Optional initial velocities. ``None`` leaves
                :attr:`particles.velocity` at its default (zeros from
                container construction).
            particle_inv_mass: Optional inverse-mass array. ``None``
                leaves :attr:`particles.inverse_mass` at its default.
                Pin a particle by setting its inv_mass to 0.
            particle_world: Optional particle world ids for multi-world
                scheduling. ``None`` maps particles to world 0 when
                ``num_worlds == 1``.
            strain_model: ``"trace"``/``"xpbd_fem"`` for the default
                integrated trace strain, or ``"arap"`` for integrated
                ARAP strain. Integer constants
                ``SOFT_HEX_STRAIN_MODEL_TRACE`` and
                ``SOFT_HEX_STRAIN_MODEL_ARAP`` are also accepted.

        Idempotent across repeated calls; safe to combine with
        :meth:`populate_soft_tetrahedra_from_model` in mixed scenes
        (each populator stamps its own cid range and
        ``_num_active_constraints`` is advanced to ``_contact_offset``
        so contacts append after).
        """
        if self.num_soft_hexahedra == 0:
            return
        if self.particles is None:
            raise RuntimeError("populate_soft_hexahedra_from_arrays requires num_particles > 0")
        if hex_indices.shape[0] != self.num_soft_hexahedra:
            raise ValueError(
                f"populate_soft_hexahedra_from_arrays: hex_indices.shape[0] "
                f"({hex_indices.shape[0]}) != world.num_soft_hexahedra ({self.num_soft_hexahedra})"
            )
        if hex_indices.shape[1] != 8:
            raise ValueError(
                f"populate_soft_hexahedra_from_arrays: hex_indices must be [N, 8] "
                f"(got shape {tuple(hex_indices.shape)})"
            )
        if hex_materials.shape[0] != self.num_soft_hexahedra or hex_materials.shape[1] != 4:
            raise ValueError(
                f"populate_soft_hexahedra_from_arrays: hex_materials must be "
                f"[N, 4] = (k_mu, k_lambda, beta_h, beta_d) (got shape {tuple(hex_materials.shape)})"
            )
        strain_model_value = _soft_hex_strain_model_value(strain_model)
        wp.copy(self.particles.position, particle_q)
        if particle_qd is not None:
            wp.copy(self.particles.velocity, particle_qd)
        if particle_inv_mass is not None:
            wp.copy(self.particles.inverse_mass, particle_inv_mass)
        self._copy_particle_world_ids_from_array(particle_world)
        wp.launch(
            soft_hex_init_rows_from_arrays_kernel,
            dim=self.num_soft_hexahedra,
            inputs=[
                self.constraints,
                wp.int32(self._soft_hex_offset),
                wp.int32(self.num_bodies),
                hex_indices,
                particle_q,
                hex_materials,
                wp.int32(strain_model_value),
            ],
            device=self.device,
        )
        self._num_active_constraints.fill_(self._contact_offset)
        self._refresh_deformable_color_order()

    def setup_official_deformable_contacts(self, model: Model, pipeline: CollisionPipeline) -> None:
        """Bind Newton's standard soft-contact buffers to PhoenX.

        The collision pipeline keeps its public rigid and soft buffers. A
        device-only normalization pass packs their live prefixes into PhoenX's
        common contact row space before PGS ingest.
        """
        if pipeline.model is not model:
            raise ValueError("pipeline must have been created for model")
        if not pipeline.contact_matching:
            raise ValueError("PhoenX deformable contacts require contact matching")
        if not pipeline.enable_rigid_soft_full_surface_contact:
            raise ValueError("PhoenX deformable contacts require enable_rigid_soft_full_surface_contact=True")
        soft_capacity = int(pipeline.soft_contact_max)
        shape_count = int(model.shape_count)
        detector = getattr(pipeline, "_soft_self_contact_detector", None)
        vertex_capacity = 0
        edge_capacity = 0
        if detector is not None:
            vertex_capacity = int(model.particle_count) * int(detector.vertex_collision_buffer_pre_alloc)
            edge_capacity = int(model.edge_count) * int(detector.edge_collision_buffer_pre_alloc)
        # Two transient feature descriptors are needed for each soft-soft
        # contact. Index them by canonical row so packing stays deterministic and
        # graph-safe without a second shape-id allocation pass.
        total_shapes = shape_count + soft_capacity + 2 * self.rigid_contact_max
        self._official_contact_model = model
        self._collision_pipeline = pipeline
        self._official_soft_capacity = soft_capacity
        self._official_self_vertex_capacity = vertex_capacity
        self._official_self_edge_capacity = edge_capacity
        # Deterministic packing: soft records are content-sorted, self-contact
        # rows follow detector slots through an exclusive scan.
        sort_count = max(1, soft_capacity)
        self._soft_order_keys = wp.empty(2 * sort_count, dtype=wp.uint64, device=self.device)
        self._soft_order = wp.empty(2 * sort_count, dtype=wp.int32, device=self.device)
        self._self_keep = wp.zeros(max(1, vertex_capacity + edge_capacity), dtype=wp.int32, device=self.device)
        self._self_keep_offsets = wp.zeros(max(1, vertex_capacity + edge_capacity), dtype=wp.int32, device=self.device)
        # Pack (shape, p0, p1, p2) into one key when the bits allow; meshes and
        # heightfields can emit several records per feature pair, which their
        # rigid witness then orders.
        particle_bits = max(1, (int(model.particle_count) + 1).bit_length())
        feature_bits = max(1, shape_count.bit_length()) + 3 * particle_bits
        if feature_bits <= 64:
            passes = [(SOFT_ORDER_FEATURE, feature_bits)]
        else:
            passes = [(SOFT_ORDER_FEATURE_LOW, 2 * particle_bits), (SOFT_ORDER_FEATURE_HIGH, 64)]
        heightfield_pairs = getattr(pipeline, "_soft_heightfield_face_pairs", None)
        if getattr(pipeline, "_soft_mesh_contact_data", None) is not None or (
            heightfield_pairs is not None and len(heightfield_pairs) > 0
        ):
            passes.insert(0, (SOFT_ORDER_WITNESS, 63))
        self._soft_order_passes = passes
        self._soft_order_particle_bits = particle_bits
        self._self_contact_refresh = detector is not None
        self._official_bary0 = wp.zeros(self.rigid_contact_max, dtype=wp.vec3f, device=self.device)
        self._official_bary1 = wp.zeros(self.rigid_contact_max, dtype=wp.vec3f, device=self.device)
        self._normalized_contacts = Contacts(
            rigid_contact_max=self.rigid_contact_max,
            soft_contact_max=0,
            per_contact_shape_properties=True,
            contact_matching=True,
        )

        shape_body_host = np.zeros(total_shapes, dtype=np.int32)
        if shape_count > 0:
            raw_body = model.shape_body.numpy()
            shape_body_host[:shape_count] = np.where(raw_body < 0, 0, raw_body + 1)
        for j in range(soft_capacity):
            shape_body_host[shape_count + j] = -(2 + j)
        self.set_shape_body(wp.array(shape_body_host, dtype=wp.int32, device=self.device))

        shape_type_host = np.full(total_shapes, int(GeoType.TRIANGLE), dtype=np.int32)
        if shape_count > 0:
            shape_type_host[:shape_count] = model.shape_type.numpy()
        self.set_shape_type(wp.array(shape_type_host, dtype=wp.int32, device=self.device))

        filter_host = np.zeros(total_shapes, dtype=np.int32)
        if shape_count > 0:
            filter_host[:shape_count] = model.shape_body.numpy()
        for j in range(total_shapes - shape_count):
            filter_host[shape_count + j] = -(2 + j)
        self._shape_filter_id = wp.array(filter_host, dtype=wp.int32, device=self.device)

        self._shape_endpoints = shape_endpoints_zeros(total_shapes, device=self.device)
        tri_sentinel = wp.zeros((1, 3), dtype=wp.int32, device=self.device)
        tet_sentinel = wp.zeros((1, 4), dtype=wp.int32, device=self.device)
        wp.launch(
            populate_shape_endpoints_kernel,
            dim=max(1, shape_count),
            inputs=[
                model.shape_body,
                tri_sentinel,
                tet_sentinel,
                wp.int32(shape_count),
                wp.int32(0),
                wp.int32(shape_count),
                wp.int32(0),
                wp.int32(self.num_bodies),
                wp.int32(1),
            ],
            outputs=[self._shape_endpoints],
            device=self.device,
        )

    def enable_cloth_contact_response(self, model: Model) -> None:
        """Solve contacts between cloth and dynamic rigid bodies through the cloth's response.

        A contact row on a cloth particle sees only that particle's mass, so a
        heavy body pushes through light cloth before Gauss-Seidel moves enough
        cloth. See :mod:`newton._src.solvers.phoenx.cloth_contact_response`.
        Applies to single-world CUDA solves of cloth triangles without mass
        splitting, temporal iterations, sleeping, or contact-owning articulation
        solvers; other configurations keep the colour-sweep contacts.
        """
        if not self.device.is_cuda or self.num_cloth_triangles == 0 or self.max_contact_columns == 0:
            return
        if not isinstance(self._dispatcher, SingleWorldDispatcher) or self._dispatcher._island_schedule is not None:
            return
        if self.temporal_iterations or self._sleeping_enabled or self.mass_splitting_enabled:
            return
        if self._colored_contact_rows or self._colored_contact_headers:
            return
        if (
            self._reduced_articulation is not None
            or self._direct_contact_schedule is not None
            or self._maximal_contact_schedule is not None
        ):
            return
        if model.body_count == 0 or not np.any(model.body_inv_mass.numpy() > 0.0):
            return
        self._cloth_contact_response = ClothContactResponse(self, model.tri_indices.numpy())

    def _normalize_official_contacts(self, contacts: Contacts) -> Contacts:
        normalized = self._normalized_contacts
        model = self._official_contact_model
        if normalized is None or model is None:
            return contacts

        wp.copy(normalized.contact_generation, contacts.contact_generation, count=1)
        refresh = wp.int32(self._refresh_substep)
        if self._refresh_substep > 0:
            # A refresh changes the self-contact records, so ingest must not
            # reuse the previous contact indices wholesale.
            wp.launch(
                _tag_refresh_generation_kernel,
                dim=1,
                inputs=[refresh, normalized.contact_generation],
                device=self.device,
            )
        wp.launch(
            pack_rigid_contact_prefix_kernel,
            dim=max(1, int(contacts.rigid_contact_max)),
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_point0,
                contacts.rigid_contact_point1,
                contacts.rigid_contact_normal,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contacts.rigid_contact_match_index,
                contacts.rigid_contact_margin0,
                contacts.rigid_contact_margin1,
                refresh,
            ],
            outputs=[
                normalized.rigid_contact_point0,
                normalized.rigid_contact_point1,
                normalized.rigid_contact_normal,
                normalized.rigid_contact_shape0,
                normalized.rigid_contact_shape1,
                normalized.rigid_contact_match_index,
                normalized.rigid_contact_margin0,
                normalized.rigid_contact_margin1,
            ],
            device=self.device,
        )
        sort_count = max(1, self._official_soft_capacity)
        # A substep refresh repacks the step's soft records, whose order is already sorted.
        passes = self._soft_order_passes if self._refresh_substep == 0 else []
        for pass_index, (sort_pass, end_bit) in enumerate(passes):
            wp.launch(
                soft_contact_order_keys_kernel,
                dim=sort_count,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_indices,
                    contacts.soft_contact_shape,
                    contacts.soft_contact_body_pos,
                    wp.int32(sort_pass),
                    wp.int32(1 if pass_index == 0 else 0),
                    wp.int32(self._soft_order_particle_bits),
                ],
                outputs=[self._soft_order_keys, self._soft_order],
                device=self.device,
            )
            wp.utils.radix_sort_pairs(self._soft_order_keys, self._soft_order, sort_count, end_bit=end_bit)
        wp.launch(
            pack_soft_contact_suffix_kernel,
            dim=max(1, self._official_soft_capacity),
            inputs=[
                contacts.rigid_contact_count,
                contacts.soft_contact_count,
                contacts.soft_contact_indices,
                contacts.soft_contact_barycentric,
                contacts.soft_contact_shape,
                contacts.soft_contact_body_pos,
                contacts.soft_contact_normal,
                self.particles.position,
                model.particle_radius,
                model.shape_margin,
                wp.int32(model.shape_count),
                wp.int32(self.num_bodies),
                wp.int32(self.rigid_contact_max),
                refresh,
                self._soft_order,
            ],
            outputs=[
                normalized.rigid_contact_count,
                normalized.rigid_contact_point0,
                normalized.rigid_contact_point1,
                normalized.rigid_contact_normal,
                normalized.rigid_contact_shape0,
                normalized.rigid_contact_shape1,
                normalized.rigid_contact_match_index,
                normalized.rigid_contact_margin0,
                normalized.rigid_contact_margin1,
                normalized.rigid_contact_stiffness,
                normalized.rigid_contact_damping,
                normalized.rigid_contact_friction,
                self._shape_endpoints,
                self._shape_body_internal,
                self._shape_type_internal,
                self._official_bary0,
                self._official_bary1,
            ],
            device=self.device,
        )

        self_data = contacts.soft_self_contact_data
        detector = getattr(self._collision_pipeline, "_soft_self_contact_detector", None)
        if self_data is not None and detector is not None:
            shape_base = int(model.shape_count) + self._official_soft_capacity
            common_outputs = [
                normalized.rigid_contact_count,
                normalized.rigid_contact_point0,
                normalized.rigid_contact_point1,
                normalized.rigid_contact_normal,
                normalized.rigid_contact_shape0,
                normalized.rigid_contact_shape1,
                normalized.rigid_contact_match_index,
                normalized.rigid_contact_margin0,
                normalized.rigid_contact_margin1,
                normalized.rigid_contact_stiffness,
                normalized.rigid_contact_damping,
                normalized.rigid_contact_friction,
                self._shape_endpoints,
                self._shape_body_internal,
                self._shape_type_internal,
                self._official_bary0,
                self._official_bary1,
            ]
            margin = float(self._collision_pipeline.soft_self_contact_margin)
            band = wp.float32(margin + float(self._collision_pipeline.soft_self_contact_gap))
            vertex_slots = self._official_self_vertex_capacity
            slot_count = vertex_slots + self._official_self_edge_capacity
            parallel_epsilon = wp.float32(detector.edge_edge_parallel_epsilon)
            if slot_count > 0:
                wp.launch(
                    keep_self_contacts_kernel,
                    dim=slot_count,
                    inputs=[
                        self_data.vertex_colliding_triangles,
                        model.tri_indices,
                        self_data.edge_colliding_edges,
                        model.edge_indices,
                        self.particles.position,
                        band,
                        parallel_epsilon,
                        wp.int32(vertex_slots),
                    ],
                    outputs=[self._self_keep],
                    device=self.device,
                )
                wp.utils.array_scan(self._self_keep, self._self_keep_offsets, inclusive=False)
            if vertex_slots > 0:
                wp.launch(
                    pack_self_vertex_triangle_kernel,
                    dim=self._official_self_vertex_capacity,
                    inputs=[
                        self_data.vertex_colliding_triangles,
                        model.tri_indices,
                        self.particles.position,
                        self._self_keep_offsets,
                        wp.int32(0),
                        wp.float32(self._collision_pipeline.soft_self_contact_margin),
                        wp.float32(self._collision_pipeline.soft_self_contact_gap),
                        wp.int32(shape_base),
                        wp.int32(self.num_bodies),
                        wp.int32(self.rigid_contact_max),
                    ],
                    outputs=common_outputs,
                    device=self.device,
                )
            if self._official_self_edge_capacity > 0:
                wp.launch(
                    pack_self_edge_edge_kernel,
                    dim=self._official_self_edge_capacity,
                    inputs=[
                        self_data.edge_colliding_edges,
                        model.edge_indices,
                        self.particles.position,
                        self._self_keep_offsets,
                        wp.int32(vertex_slots),
                        wp.float32(self._collision_pipeline.soft_self_contact_margin),
                        wp.float32(self._collision_pipeline.soft_self_contact_gap),
                        wp.float32(detector.edge_edge_parallel_epsilon),
                        wp.int32(shape_base),
                        wp.int32(self.num_bodies),
                        wp.int32(self.rigid_contact_max),
                    ],
                    outputs=common_outputs,
                    device=self.device,
                )
            if slot_count > 0:
                wp.launch(
                    advance_contact_count_kernel,
                    dim=1,
                    inputs=[self._self_keep, self._self_keep_offsets, wp.int32(slot_count)],
                    outputs=[normalized.rigid_contact_count],
                    device=self.device,
                )
        return normalized

    def collide(self, state: State, contacts: Contacts) -> None:
        """Run the configured standard Newton collision pipeline."""
        if self._collision_pipeline is None:
            raise RuntimeError("PhoenXWorld.collide requires setup_official_deformable_contacts()")
        if self.particles is not None and state.particle_q is not None:
            wp.copy(state.particle_q, self.particles.position)
            if state.particle_qd is not None:
                wp.copy(state.particle_qd, self.particles.velocity)
        self._collision_pipeline.collide(
            state,
            contacts,
            soft_self_contact=getattr(self._collision_pipeline, "_soft_self_contact_detector", None) is not None,
        )

    def _make_placeholder_contact_views(self) -> ContactViews:
        """Size-1 dummy ContactViews for contact-free steps."""
        dummy_int = wp.zeros(1, dtype=wp.int32, device=self.device)
        dummy_vec3 = wp.zeros(1, dtype=wp.vec3f, device=self.device)
        dummy_float = wp.zeros(1, dtype=wp.float32, device=self.device)
        # Length-0 soft-contact arrays; prepare kernel gates on shape per-contact.
        sentinel_float = wp.zeros(0, dtype=wp.float32, device=self.device)
        return contact_views_make(
            rigid_contact_count=dummy_int,
            rigid_contact_point0=dummy_vec3,
            rigid_contact_point1=dummy_vec3,
            rigid_contact_normal=dummy_vec3,
            rigid_contact_shape0=dummy_int,
            rigid_contact_shape1=dummy_int,
            rigid_contact_match_index=dummy_int,
            rigid_contact_margin0=dummy_float,
            rigid_contact_margin1=dummy_float,
            shape_body=dummy_int,
            shape_type=dummy_int,
            rigid_contact_stiffness=sentinel_float,
            rigid_contact_damping=sentinel_float,
            rigid_contact_friction=sentinel_float,
        )

    def _active_contact_views(self) -> ContactViews:
        """Current contacts or the graph-stable placeholder."""
        return self._contact_views if self._contact_views is not None else self._contact_views_placeholder

    def _refresh_prepare_this_substep(self) -> bool:
        """Return whether this substep should refresh cached row data."""
        return (
            self.prepare_refresh_stride <= 1
            or self._restitution_targets is not None
            or self._current_substep_index % self.prepare_refresh_stride == 0
        )

    def _run_cached_prepare_bookkeeping(self, idt: wp.float32) -> None:
        """Apply cached contact warm-start when prepare data is reused."""
        if (
            self.mass_splitting_enabled
            or self._sleeping_enabled
            or self.num_particles > 0
            or self.num_cloth_triangles > 0
            or self.num_cloth_bending > 0
            or self.num_soft_tetrahedra > 0
            or self.num_soft_hexahedra > 0
        ):
            raise NotImplementedError(
                "cached prepare bookkeeping currently supports rigid contact/joint worlds "
                "without deformables, mass splitting, or sleeping"
            )
        cached_head, cached_fused = self._singleworld_cached_prepare_kernels()
        self._partitioner.begin_sweep()
        self._singleworld_head_plus_tail_sweep(cached_head, cached_fused, idt)

    # ------------------------------------------------------------------
    # Temporal iterations: each biased sweep is a contact substep of dt / n.
    # See :mod:`newton._src.solvers.phoenx.temporal_contacts`.
    # ------------------------------------------------------------------

    def _temporal_contacts_active(self) -> bool:
        return bool(self.temporal_iterations and self.max_contact_columns > 0 and self._contact_input_active_this_step)

    def _temporal_contact_rows(self, advance_dt: float, *, refresh_warm_start: bool = False) -> bool:
        """Advance contact gaps by ``advance_dt`` of the current motion and refresh the sweep biases.

        With ``refresh_warm_start`` the same pass stores the rows' impulses for the
        fused sweep entry; returns whether it did.
        """
        _, _, bias_rate, sweep_idt = self._temporal_contact_coefficients
        use_bounds = self._moving_surface_only and self._temporal_separation_bounds is not None
        rows_per_column = 1
        column_stride = self.max_contact_columns
        if self.device.is_cuda:
            # Most columns hold one to five rows: four lanes per column keep twice
            # as many columns' loads in flight as eight.
            rows_per_column = TEMPORAL_SURFACE_GAP_LANES if use_bounds else 4
            column_stride = min(column_stride, self.device.sm_count * 1024 // rows_per_column)
        if use_bounds:
            self._contact_container.separation_bounds = self._temporal_separation_bounds
            wp.launch(
                temporal_surface_gap_kernel,
                dim=(column_stride, rows_per_column),
                inputs=[
                    self._contact_cols,
                    self._contact_container,
                    self.bodies,
                    self._ingest_scratch.num_contact_columns,
                    self._contact_cols.articulation_owner,
                    advance_dt,
                    sweep_idt,
                    bias_rate,
                    column_stride,
                ],
                device=self.device,
            )
            return False
        entries = self._temporal_contact_body_entries if refresh_warm_start else None
        empty = wp.empty(0, dtype=wp.vec3f, device=self.device)
        wp.launch(
            temporal_contact_gap_kernel,
            dim=(column_stride, rows_per_column),
            inputs=[
                self._contact_cols,
                self._contact_container,
                self.bodies,
                self._ingest_scratch.num_contact_columns,
                self._contact_cols.articulation_owner,
                wp.int32(rows_per_column),
                wp.float32(advance_dt),
                wp.float32(sweep_idt),
                wp.float32(bias_rate),
                wp.int32(column_stride),
                self._contact_views,
                self._restitution_pose_corrections,
                self.substep_dt,
                self._temporal_sweep_index + int(advance_dt > 0.0),
                self.solver_iterations,
                entries.row_linear if entries is not None else empty,
                entries.row_angular0 if entries is not None else empty,
                entries.row_angular1 if entries is not None else empty,
            ],
            device=self.device,
        )
        return entries is not None

    def _temporal_sweep_relaxation(self) -> None:
        """Relax the sweep update of strongly coupled contact columns; see :func:`temporal_sweep_relaxation_kernel`."""
        if self._temporal_body_rows is None:
            return
        mass_coeff = float(self._temporal_contact_coefficients[1][2])
        budget = _TEMPORAL_SWEEP_COUPLING_BUDGET / max(mass_coeff, 1.0e-6)
        self._temporal_body_rows.zero_()
        wp.launch(
            temporal_count_body_rows_kernel,
            dim=self.max_contact_columns,
            inputs=[
                self._contact_cols,
                self._contact_container,
                self.bodies,
                self._ingest_scratch.num_contact_columns,
                self._contact_cols.articulation_owner,
                self._temporal_body_rows,
            ],
            device=self.device,
        )
        wp.launch(
            temporal_sweep_relaxation_kernel,
            dim=self.max_contact_columns,
            inputs=[
                self._contact_cols,
                self.bodies,
                self._ingest_scratch.num_contact_columns,
                self._contact_cols.articulation_owner,
                self._temporal_body_rows,
                self._temporal_joint_body,
                wp.float32(budget),
                self._contact_container.sweep_relaxation,
            ],
            device=self.device,
        )

    def _temporal_accumulate_velocity(self, reset: bool) -> None:
        wp.launch(
            temporal_accumulate_velocity_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, wp.int32(1 if reset else 0)],
            outputs=[self._temporal_velocity_sum, self._temporal_angular_velocity_sum],
            device=self.device,
        )

    def _temporal_enter_sweep(self, iteration: int, idt: wp.float32) -> None:
        """Enter biased sweep ``iteration`` of the substep as a contact substep.

        Every dispatcher calls this before each biased sweep and
        :meth:`_temporal_close_sweep` after it, on physical body velocities.
        The first sweep starts after preparation and warm start.
        """
        if not self.temporal_iterations:
            return
        if iteration == 0:
            if self._temporal_contacts_active():
                self._temporal_contact_rows(0.0)
                self._temporal_sweep_relaxation()
                self._apply_contact_coefficients(self._temporal_contact_coefficients[1])
            return
        self._temporal_next_sweep(idt)
        if self._temporal_owned_contacts():
            self._reapply_owned_contact_impulses()

    def _sweep_order(self, iteration: int) -> int:
        """Color-order index of biased sweep ``iteration``; odd indices sweep the colors in reverse.

        Sweeps alternate their order within a substep. A temporal sweep is a
        contact substep with a single sweep, which runs in forward order like
        every substep's first sweep; alternating across contact substeps throws
        stiff masonry arches apart.
        """
        return 0 if self.temporal_iterations else iteration

    def _temporal_close_sweep(self, iteration: int) -> None:
        """Close biased sweep ``iteration``; see :meth:`_temporal_enter_sweep`.

        Owned contacts take one ordered pass at the contact substep's step.
        """
        if not self.temporal_iterations:
            return
        if self._temporal_owned_contacts():
            self._solve_direct_contacts(
                use_bias=True,
                refresh_mobility=iteration == 0,
                iterations=1,
                inverse_dt=self.solver_iterations / float(self.substep_dt),
            )
        self._temporal_end_sweep(iteration == self.solver_iterations - 1)

    def _temporal_enter_split_sweep(self, iteration: int, idt: wp.float32) -> None:
        """:meth:`_temporal_enter_sweep` for a sweep on mass-splitting copies.

        Requires every copy to hold its body's velocity. The entered contact
        substep's forces and impulses land on the bodies, so copies refresh.
        """
        if not self.temporal_iterations:
            return
        if iteration == 0:
            self._mass_splitting_writeback(already_averaged=True)
        self._temporal_enter_sweep(iteration, idt)
        if iteration > 0:
            self._mass_splitting_broadcast()

    def _temporal_close_split_sweep(self, iteration: int) -> None:
        """:meth:`_temporal_close_sweep` after a sweep on copies and their average."""
        if not self.temporal_iterations:
            return
        if iteration < self.solver_iterations - 1:
            # The closing contact substep tracks the averaged motion.
            self._mass_splitting_writeback(already_averaged=True)
        self._temporal_close_sweep(iteration)

    def _temporal_skip_sweeps(self) -> None:
        """Apply the substep's remaining forces when no contact substeps run."""
        if self.temporal_iterations:
            self._temporal_apply_forces(self.solver_iterations - 1)

    @property
    def max_solver_iterations(self) -> int:
        """Biased sweeps per substep; islands that request fewer skip the later ones."""
        return max(self.solver_iterations, self._body_sweep_request)

    def _project_direct_after_sweep(
        self, direct, iteration: int, idt: wp.float32, *, after_idle_sweep: bool = False
    ) -> None:
        """Project exact mechanisms after biased sweep ``iteration`` of a single- or multi-world substep.

        Every temporal sweep is a contact substep whose motion enters the integrated
        positions, so each one carries the joint recovery bias. Limits and contacts
        react to capped motors during iteration. ``after_idle_sweep`` marks a
        sweep that recorded :attr:`_sweep_changed`; see :meth:`_sweep_idle_begin`.
        """
        use_bias = self.temporal_iterations or iteration == self.max_solver_iterations - 1
        gate = {"skip_unless": self._sweep_changed} if after_idle_sweep and not use_bias else {}

        def project() -> None:
            direct.solve(use_bias=use_bias, **gate)
            if not self._owned_contacts_resolve_bounds():
                direct.resolve_bounded_drives(idt, use_bias=use_bias, **gate)

        if gate and getattr(direct, "_fused_projection", True) is None:
            # Every launch of an idle sweep's projection returns at once, so
            # one conditional node replaces them.
            wp.capture_if(self._sweep_changed, on_true=project)
        else:
            project()

    def _owned_contacts_resolve_bounds(self) -> bool:
        """Whether each temporal sweep's owned contact pass tests the motor caps.

        That pass follows the sweep's projection and tests them against the
        joint and contact loads together, so the projection skips its own test
        (one scan and graph conditional less per sweep). A cap that changes
        then also sweeps the owned contacts again; see :meth:`_solve_direct_contacts`.
        """
        response = self._direct_contact_response
        return bool(
            self.temporal_iterations
            and self._temporal_owned_contacts()
            and self._contact_input_active_this_step
            and response.direct is not None
        )

    def _solve_owned_contacts_after_sweeps(self) -> None:
        """Solve owned contacts once per substep unless the temporal sweeps solved them."""
        if not (self._regular_pgs_active_this_step and self._temporal_owned_contacts()):
            self._solve_direct_contacts(use_bias=True, refresh_mobility=True)

    def _temporal_fused_sweep_entry(self) -> bool:
        """Whether one per-body launch can close a contact substep and enter the next.

        Requires the cached contact warm start, whose per-body replay hosts the
        velocity sum, the force share and the local joint warm start.
        """
        entries = self._temporal_contact_body_entries
        if entries is None or not self._temporal_contacts_active() or self._temporal_velocity_sum is None:
            return False
        if self.num_bodies > entries.num_nodes:
            return False
        local = self._temporal_local_joints
        return local is None or int(local.model.body_count) + 1 <= entries.num_nodes

    def _temporal_next_sweep(self, idt: wp.float32) -> None:
        """Enter the next contact substep: apply its share of forces and re-apply contact impulses."""
        if self._temporal_local_joints is not None:
            self._temporal_local_joints.advance_temporal_iteration()
        reset = self._temporal_deferred_accumulate
        self._temporal_deferred_accumulate = None
        if reset is not None:
            self._temporal_fused_next_sweep(reset)
            return
        self._temporal_apply_forces()
        if self._temporal_contacts_active():
            if self._temporal_contact_body_entries is not None:
                self._temporal_contact_body_entries.apply_cached_warm_start(
                    self._contact_cols,
                    self.bodies,
                    self._contact_container,
                    *self._colored_elements,
                    self._contact_offset,
                )
            else:
                self._partitioner.begin_sweep()
                head, fused = self._singleworld_contact_warm_start_kernels()
                self._singleworld_head_plus_tail_sweep(head, fused, idt)

        if self._temporal_local_joints is not None:
            self._temporal_local_joints.warm_start_temporal_iteration()

    def _temporal_fused_next_sweep(self, reset: bool) -> None:
        """Fused :meth:`_temporal_next_sweep` after a deferred velocity accumulation.

        The local drive snapshot and the impulse refresh read no velocity the
        fused kernel writes, so they run first. The sweep's own
        ``begin_sweep`` resets the colour cursor.
        """
        entries = self._temporal_contact_body_entries
        if not self._temporal_rows_refreshed:
            entries.refresh_cached_warm_start(
                self._contact_cols,
                self._contact_container,
                *self._colored_elements,
                self._contact_offset,
            )
        self._temporal_rows_refreshed = False
        apply_forces = self.num_bodies > 0 and self._has_maximal_dynamic_bodies
        local = self._temporal_local_joints
        if local is not None:
            local_inputs = local.warm_start_temporal_iteration_inputs()
        else:
            empty_int = wp.empty(0, dtype=wp.int32, device=self.device)
            empty_float = wp.empty(0, dtype=wp.float32, device=self.device)
            empty_wrench = wp.empty(0, dtype=wp.spatial_vector, device=self.device)
            local_inputs = (
                0,
                empty_int,
                wp.empty(0, dtype=wp.vec2i, device=self.device),
                empty_wrench,
                empty_wrench,
                empty_float,
                empty_float,
            )
        wp.launch(
            temporal_sweep_entry_kernel,
            dim=8 * entries.num_nodes,
            inputs=[
                self.bodies,
                wp.int32(self.num_bodies),
                wp.int32(1 if reset else 0),
                self._temporal_velocity_sum,
                self._temporal_angular_velocity_sum,
                wp.int32(1 if apply_forces else 0),
                self.gravity,
                self._temporal_jointed,
                wp.float32(self.substep_dt / self.solver_iterations),
                wp.float32(0.0),
                self._contact_cols,
                entries.starts,
                entries.values,
                entries.row_linear,
                entries.row_angular0,
                entries.row_angular1,
                entries.joint_linear,
                entries.joint_angular,
                wp.int32(local_inputs[0]),
                *local_inputs[1:],
            ],
            device=self.device,
        )

    def _project_temporal_joints(self) -> None:
        """Project the integration-average motion without changing physical reactions."""
        system = self._direct_equality_system
        blocks = getattr(system, "blocks", system)
        if blocks is None or not blocks.enabled or not self.constraints.bilateral.enabled:
            return
        options = {
            **self._dispatch_specialization_flags(),
            "has_contacts": self._regular_solver_has_contacts(),
            "has_mass_splitting": self.mass_splitting_enabled,
            "packed_contact_headers": self._colored_contact_headers,
            "bilateral_joint_blocks": True,
            "cooperative_joints": self.device.is_cuda,
            "joint_row_capacity": int(self.constraints.bilateral.row_capacity) or 6,
        }
        head = get_singleworld_kernel(phase="joint_project", fused=False, **options)
        tail = get_singleworld_kernel(phase="joint_project", fused=True, **options)
        island_schedule = None
        if self._regular_pgs_active_this_step:
            island_schedule = getattr(self._dispatcher, "_island_schedule", None)
        if island_schedule is None:
            wp.copy(self._partitioner.color_cursor, self._partitioner.num_colors)
        self._singleworld_head_plus_tail_sweep(
            head,
            tail,
            wp.float32(1.0 / self.substep_dt),
            structural_projection=True,
            island_schedule=island_schedule,
        )

    def _temporal_end_sweep(self, last: bool) -> None:
        """Close a contact substep: track the contact gaps and the bodies' motion.

        The last contact substep's velocity enters the average at integration, after
        the substep's remaining solves.
        """
        if self._temporal_contacts_active():
            # Every contact substep advances the gaps, the last included: they then follow
            # the substep's integrated motion into the rows a following substep reuses.
            # A following fused sweep entry replays these rows' impulses.
            self._temporal_rows_refreshed = self._temporal_contact_rows(
                float(self.substep_dt) / self.solver_iterations,
                refresh_warm_start=not last and self._temporal_fused_sweep_entry(),
            )
            if last:
                self._contact_container.separation_bounds = None
                self._apply_contact_coefficients(self._temporal_contact_coefficients[0])
            elif self._temporal_record_contacts is not None:
                self._accumulate_contact_impulses(self._temporal_record_contacts, temporal_only=True)
        if not last:
            if self._temporal_fused_sweep_entry():
                # The next sweep's fused entry accumulates before it changes any velocity.
                self._temporal_deferred_accumulate = self._temporal_sweep_index == 0
            else:
                self._temporal_accumulate_velocity(reset=self._temporal_sweep_index == 0)
            self._temporal_sweep_index += 1

    def _temporal_apply_forces(self, shares: int = 1, jointed_dt: float = 0.0) -> None:
        """Apply ``shares`` contact substeps' worth of forces to bodies that receive them per substep.

        Bodies marked by :meth:`update_temporal_jointed_bodies` receive ``jointed_dt`` instead.
        """
        if self.num_bodies > 0 and self._has_maximal_dynamic_bodies and self._temporal_velocity_sum is not None:
            wp.launch(
                temporal_apply_forces_kernel,
                dim=self.num_bodies,
                inputs=[
                    self.bodies,
                    self.gravity,
                    self._temporal_jointed,
                    wp.float32(self.substep_dt * shares / self.solver_iterations),
                    wp.float32(jointed_dt),
                ],
                device=self.device,
            )

    def _integrate_positions_temporal(self) -> None:
        """Average sweep motion except for jointed bodies with late direct-contact reactions."""
        self._temporal_accumulate_velocity(reset=self._temporal_sweep_index == 0)
        self._temporal_sweep_index += 1
        wp.launch(
            temporal_swap_average_velocity_kernel,
            dim=self.num_bodies,
            inputs=[
                self.bodies,
                self._temporal_jointed,
                self._direct_contact_response.data.body_mechanism
                if self._direct_contact_response is not None
                else None,
                wp.float32(1.0 / max(self._temporal_sweep_index, 1)),
                self._temporal_velocity_sum,
                self._temporal_angular_velocity_sum,
            ],
            outputs=[self._temporal_kept_velocity, self._temporal_kept_angular_velocity],
            device=self.device,
        )
        # Project the virtual average used for integration, without adding
        # physical reaction impulses. Restore the kept physical velocity below.
        self._project_temporal_joints()
        self._integrate_positions()
        wp.launch(
            temporal_restore_velocity_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, self._temporal_kept_velocity, self._temporal_kept_angular_velocity],
            device=self.device,
        )

    def update_temporal_jointed_bodies(self, model: Model, *, local: bool = False) -> None:
        """Mark weld components attached to free-axis joints for the outer force schedule.

        Rebuild from live enabled joints so grasps and releases take effect during
        graph replay. Union-find avoids joint-order and weld-chain-depth limits.
        """
        if self._temporal_velocity_sum is None:
            return
        if not local:
            self._temporal_jointed.zero_()
            if self._temporal_body_rows is not None:
                self._temporal_joint_body.zero_()
        count = int(model.joint_count)
        if count == 0:
            return
        if self._temporal_joint_enabled is None:
            self._temporal_joint_enabled = (
                model.joint_enabled
                if model.joint_enabled is not None
                else wp.ones(count, dtype=wp.bool, device=self.device)
            )
        entries, marked = self._temporal_weld_entries, self._temporal_weld_marked
        wp.launch(
            temporal_initialize_weld_components_kernel,
            dim=self.num_bodies,
            inputs=[entries, marked],
            device=self.device,
        )
        joint_inputs = [
            self._temporal_joint_enabled,
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_dof_dim,
            int(JointType.FREE),
            entries,
        ]
        wp.launch(
            temporal_union_weld_components_kernel,
            dim=count,
            inputs=[*joint_inputs, self.bodies, wp.bool(local)],
            device=self.device,
        )
        outer = self._temporal_outer_joint_placeholder
        if local:
            outer = self._temporal_local_joints._microstep_outer
            wp.launch(
                temporal_union_contact_components,
                dim=self.max_contact_columns + self.num_joints,
                inputs=[
                    self.bodies,
                    self._contact_cols,
                    self._partitioner.element_ids_by_color,
                    self._num_active_constraints,
                    self._contact_offset,
                    entries,
                ],
                device=self.device,
            )
        wp.launch(
            temporal_mark_jointed_components_kernel,
            dim=count,
            inputs=[*joint_inputs, marked, outer],
            device=self.device,
        )
        if local:
            blocks = self._temporal_local_joints
            wp.launch(
                temporal_select_local_joints,
                dim=count,
                inputs=[
                    model.joint_enabled,
                    blocks._microstep_local,
                    model.joint_parent,
                    model.joint_child,
                    entries,
                    marked,
                    blocks._microstep_joint,
                    self.bodies,
                ],
                device=self.device,
            )
            wp.launch(
                temporal_clear_local_force_flags,
                dim=self.num_bodies,
                inputs=[entries, marked, self._temporal_jointed],
                device=self.device,
            )
        else:
            wp.launch(
                temporal_scatter_jointed_kernel,
                dim=self.num_bodies,
                inputs=[entries, marked, self._temporal_jointed],
                device=self.device,
            )
            if self._temporal_body_rows is not None:
                # Sweep relaxation skips bodies on free-axis joints, however their
                # drives are scheduled; see :func:`temporal_sweep_relaxation_kernel`.
                wp.copy(self._temporal_joint_body, self._temporal_jointed)
                wp.launch(
                    temporal_mark_free_axis_bodies_kernel,
                    dim=count,
                    inputs=[*joint_inputs[:5], int(JointType.FREE), self._temporal_joint_body],
                    device=self.device,
                )

    def _singleworld_contact_warm_start_kernels(self):
        """Return contact-only cached warm-start head/fused kernels (joint rows untouched)."""
        return tuple(
            get_singleworld_kernel(
                phase="cached_prepare",
                fused=fused,
                cloth_support=False,
                enable_column_timers=self.enable_column_timers,
                soft_tet_neohookean=False,
                has_joints=self.num_joints > 0,
                has_contacts=self.max_contact_columns > 0,
                skip_joint_pgs=True,
                has_mass_splitting=self.mass_splitting_enabled,
                packed_contact_headers=False,
                has_sleeping=False,
                has_soft_contact_pd=False,
                rigid_direct=self._singleworld_rigid_direct(),
                bilateral_joint_blocks=bool(self.constraints.bilateral.enabled),
                **({"spread_contact_lanes": self.device.is_cuda} if not fused else {}),
            )
            for fused in (False, True)
        )

    @property
    def _active_velocity_iterations(self) -> int:
        """Configured relaxation count for the current temporal substep."""
        if (
            self.velocity_relaxation == "final_substep"
            and getattr(self, "_current_substep_index", 0) != self.substeps - 1
        ):
            return 0
        return self.velocity_iterations

    def _set_contact_spring(self) -> None:
        """Match the contact spring to the configured sweeps.

        The stiffest spring that keeps a resting stack stable depends on how
        many biased and relax sweeps each substep runs; see
        :func:`contact_spring_omega_dt`. Substeps without relax bound it when
        relaxation runs only on the final substep. Its frequency stays within
        twice the step rate, at which contact gaps are measured; a requested
        :attr:`contact_hertz` softens it further.
        """
        relax = self.velocity_iterations
        if self.velocity_relaxation == "final_substep" and self.substeps > 1:
            relax = 0
        dt = float(self.substep_dt)
        step_dt = float(self.step_dt)
        contact_container_set_sweeps(
            self._contact_container, self.solver_iterations, relax, self.contact_hertz, dt, step_dt
        )
        if self._contact_container_solve is not self._contact_container:
            contact_container_set_sweeps(
                self._contact_container_solve, self.solver_iterations, relax, self.contact_hertz, dt, step_dt
            )
        if self.temporal_iterations:
            # Each biased sweep is a contact substep of ``dt / n`` with one sweep and no
            # relax; the substep's prepare, relax, and owned contacts keep the substep spring.
            cc = self._contact_container
            spring = ("spring_sweeps", "spring_relax", "spring_omega_dt")
            substep_coefficients = (
                cc.soft_capped,
                cc.soft_bias_dt,
                cc.soft_mass_coeff,
                cc.soft_impulse_coeff,
                *(getattr(cc, name) for name in spring),
            )
            n = self.solver_iterations
            sweep_dt = dt / n
            contact_container_set_sweeps(cc, 1, 0, self.contact_hertz, sweep_dt, step_dt)
            # Kernels scale ``soft_bias_dt`` by the substep rate; express the sweep's rate in it.
            sweep_coefficients = (
                1,
                cc.soft_bias_dt * n,
                cc.soft_mass_coeff,
                cc.soft_impulse_coeff,
                *(getattr(cc, name) for name in spring),
            )
            sweep_bias_rate = float(cc.soft_bias_dt) / sweep_dt
            self._temporal_contact_coefficients = (
                substep_coefficients,
                sweep_coefficients,
                sweep_bias_rate,
                1.0 / sweep_dt,
            )
            self._apply_contact_coefficients(substep_coefficients)

    def _apply_contact_coefficients(self, coefficients) -> None:
        """Set ``(capped, bias_dt, mass, impulse, sweeps, relax, omega_dt)`` soft contact coefficients on the solve containers."""
        containers = [self._contact_container]
        if self._contact_container_solve is not self._contact_container:
            containers.append(self._contact_container_solve)
        for cc in containers:
            (
                cc.soft_capped,
                cc.soft_bias_dt,
                cc.soft_mass_coeff,
                cc.soft_impulse_coeff,
                cc.spring_sweeps,
                cc.spring_relax,
                cc.spring_omega_dt,
            ) = coefficients

    def step(
        self,
        dt: float,
        contacts: Contacts | None = None,
        shape_body: wp.array[wp.int32] | None = None,
        shape_type: wp.array[wp.int32] | None = None,
        picking: Picking | None = None,
        shape_aabb_lower: wp.array[wp.vec3f] | None = None,
        shape_aabb_upper: wp.array[wp.vec3f] | None = None,
        reuse_partition: bool = False,
    ) -> None:
        """Advance the world by ``dt`` seconds.

        ``reuse_partition=True`` skips the contact ingest + element rebuild +
        graph colouring and reuses the colouring from the previous step. Valid
        only when the constraint graph is unchanged since the last step -- e.g.
        a caller that runs collision detection once and then takes several
        solver substeps against the same contact set (the Anymal RL env's
        ``collide_once_per_frame`` path). The per-substep solve still
        re-projects anchors from the current pose, so accuracy is unaffected;
        it just stops re-colouring an identical graph every substep.

        Phases: ingest contacts -> JP colouring -> substep loop (forces+gravity,
        main solve, integrate, relax) -> damping + inertia refresh -> clear forces.
        ``contacts`` requires non-disabled contact_matching ("sticky" recommended).

        ``shape_aabb_lower`` / ``shape_aabb_upper`` are read only when
        :attr:`sleeping_velocity_threshold` > 0. When ``None``, falls
        back to the arrays cached by :meth:`attach_collision_pipeline`
        (or :meth:`setup_official_deformable_contacts`); pass explicit
        arrays only if you need to point at a different pipeline.
        """
        if dt < 0.0:
            raise ValueError("Time step cannot be negative.")
        if dt < 1e-7:
            return
        if self._sleeping_enabled:
            if shape_aabb_lower is None:
                shape_aabb_lower = self._sleeping_shape_aabb_lower
            if shape_aabb_upper is None:
                shape_aabb_upper = self._sleeping_shape_aabb_upper

        self.step_dt = dt
        self.substep_dt = dt / self.substeps
        self._set_contact_spring()

        if self.enable_column_timers:
            self._zero_column_timers()

        has_deformable_rows = bool(
            self.num_cloth_triangles or self.num_cloth_bending or self.num_soft_tetrahedra or self.num_soft_hexahedra
        )
        has_enabled_joint_rows = self.num_joints > 0 and not self._skip_all_joint_pgs()
        has_contact_input = contacts is not None
        self._contact_input_active_this_step = has_contact_input
        self._reduced_contacts_active_this_step = self._reduced_articulation is not None and has_contact_input
        self._reduced_constraints_active_this_step = self._reduced_articulation is not None and (
            has_contact_input or self._has_reduced_loops
        )
        self._regular_pgs_active_this_step = bool(
            has_deformable_rows
            or has_enabled_joint_rows
            or (has_contact_input and (self._reduced_articulation is None or self._free_rigid_contacts_classic))
        )
        self._partition_active_this_step = self._regular_pgs_active_this_step

        direct_schedule_pending = False
        # Contact ingest + element rebuild + graph colouring all depend only
        # on the (unchanged) contact graph when ``reuse_partition`` is set, so
        # skip them and reuse the previous step's columns / elements / CSR. The
        # within-frame contact warm-start is preserved -- the lambdas in the
        # reused columns are exactly the prior substep's converged values.
        # A rebuilt partition leaves out the contact columns that cannot close
        # within this step. A reused partition would keep that choice for
        # longer, so a world that reuses partitions keeps every column.
        if reuse_partition:
            self._dormant_contacts_allowed = False
        dormant = self._dormant_contacts_allowed and self.parallel_contact_prepare
        self._dormant_contact_dt = float(dt) if dormant else 0.0
        if not reuse_partition:
            direct_schedule_pending = self._build_contact_graph(contacts, shape_body, shape_type)
        elif self._island_builder is not None and self.num_joints > 0:
            # The previous island pass collapsed direct-only joint edges after
            # island construction. Restore them even when the PGS partition is
            # reused so connected mechanisms keep sharing one island.
            self._rebuild_elements()
        # Kinematic prepare BEFORE the sleeping pass: the per-island
        # score kernel reads ``bodies.velocity`` and must see the
        # pose-target-derived velocity for kinematic movers, otherwise a
        # kinematic body moving into a sleeping island can't lift the
        # score above threshold and the island never wakes.
        self._kinematic_prepare_step()
        # Factor the first substep's exact joints on a side stream while the
        # sleeping pass runs. Neither changes the other's inputs; the join
        # precedes colouring's graph conditionals.
        direct = getattr(self, "_direct_equality_system", None)
        prefactor = getattr(direct, "prefactor_async", None)
        if direct is not None:
            direct.set_drive_target_start(0.0)
        prefactored = bool(
            prefactor is not None
            and self._constraint_capacity > 0
            and self._reduced_articulation is None
            and prefactor(wp.float32(1.0 / self.substep_dt))
        )
        if self._sleeping_enabled:
            if self._sleeping_per_body:
                self._contact_wake.zero_()
            self._run_sleeping_pass(shape_body, shape_aabb_lower, shape_aabb_upper)
            if self._contact_input_active_this_step:
                # Classify before clearing newly dormant impulses. Awake contacts
                # retain cross-frame history throughout their quiet hysteresis.
                wp.launch(
                    _phoenx_clear_quiet_contact_warmstart_kernel,
                    dim=max(self.rigid_contact_max, self.max_contact_columns),
                    inputs=[
                        self.bodies,
                        self._contact_views,
                        self._contact_container,
                        self._contact_cols,
                        self._ingest_scratch.num_contact_columns,
                        wp.int32(self._contact_patch_enabled),
                        wp.int32(self._sleeping_per_body),
                    ],
                    device=self.device,
                )
        elif self._island_builder is not None and self._constraint_capacity > 0:
            self._build_contact_islands()
        if prefactored:
            direct.wait_factor()
        if direct_schedule_pending:
            self._direct_contact_schedule.join()
        if self._sleeping_per_body:
            # After the side-stream factorization, which reads the masses.
            wp.launch(
                _phoenx_freeze_sleepers_kernel,
                dim=self.num_bodies,
                inputs=[self.bodies, self._frozen_inverse_mass, self._frozen_inverse_inertia],
                device=self.device,
            )
        self._color_contact_graph(reuse_partition)

        # Substep order: bias-on solve -> integrate -> bias-off relax. Reversing
        # would discard the positional bias's penetration recovery.
        inv_n = 1.0 / float(self.substeps)
        record_impulses = (
            self._record_contact_impulses and contacts is not None and self._cid_of_contact_cur is not None
        )
        if record_impulses:
            self._contact_impulse_sum.zero_()
            self._contact_moment_sum.zero_()
        # Cloth crosses the self-contact band within one step, so self-contacts
        # are re-detected for every substep. Sleeping decisions are per step.
        refresh_self_contacts = (
            self._self_contact_refresh and contacts is not None and not reuse_partition and not self._sleeping_enabled
        )
        if self._penetration_free_data is not None:
            self._penetration_free.begin_step(self._penetration_free_data, self.bodies)
        for k in range(self.substeps):
            self._current_substep_index = k
            if refresh_self_contacts and k > 0:
                self._refresh_self_contacts(contacts, shape_body, shape_type, k)
            if picking is not None:
                picking.apply_force()
            # A fused substep that solves contacts with free rigid bodies runs after the
            # regular solve, so that it meets those bodies with their other contacts solved.
            reduced_after_regular = (
                self._reduced_articulation is not None and self._reduced_articulation.external_rigid_rows
            )
            if self._reduced_articulation is not None and not reduced_after_regular:
                self._begin_reduced_substep()
            self._tree_response_factored = False
            direct = getattr(self, "_direct_equality_system", None)
            reuse_direct_factor = bool(
                self._reuse_exact_relax_factor
                and k > 0
                and self._active_velocity_iterations > 0
                and not self._direct_factor_pending
            )
            self._reuse_direct_relax_factor_this_substep = reuse_direct_factor
            if direct is not None and direct.enabled:
                # Moving drive setpoints advance from the step start, when the controls were written.
                direct.set_drive_target_start(k * self.substep_dt)
                direct.begin_substep(wp.float32(1.0 / self.substep_dt), reuse_geometry=reuse_direct_factor)
            self._integrate_forces_and_gravity()
            if self._temporal_local_joints is not None:
                self._temporal_local_joints.warm_start_temporal_iteration()
            # TGS-soft (Box2D-v3) substep order: solve-with-bias ->
            # integrate -> relax (bias=False). Reversing regresses
            # stacking / friction tests. Dispatcher owns:
            #   - solve(): pre-substep mass-splitting broadcast +
            #     prepare/iterate sweeps + post-solve writeback.
            #   - relax(): bias-off relax sweeps + post-relax writeback.
            # integrate_positions stays in step() -- identical for every
            # dispatcher.
            idt = wp.float32(1.0 / self.substep_dt)
            self._temporal_sweep_index = 0
            self._temporal_record_contacts = contacts if record_impulses else None
            if self._restitution_targets is not None and self._contact_views is not None:
                wp.launch(
                    prepare_restitution_targets,
                    dim=self.rigid_contact_max,
                    inputs=[
                        self._contact_views,
                        self.bodies,
                        self._materials,
                        self._shape_material,
                        self.gravity,
                        self.substep_dt,
                        self.substep_dt * self.substeps,
                        self.solver_iterations if self._temporal_velocity_sum is not None else 1,
                        self._cid_of_contact_cur,
                        self._contact_cols.articulation_owner,
                        self._contact_offset,
                        self._temporal_jointed,
                        self._contact_container,
                    ],
                    outputs=[self._restitution_targets],
                    device=self.device,
                )
            if self.max_contact_columns > 0 and self._contact_cols.angular_impulse.shape[0] > 0:
                # The rows start cold in each substep: one row per column converges in a sweep.
                self._contact_cols.angular_impulse.zero_()
            if self._joint_couplings is not None:
                # The joint and contact sweeps that follow restore the joints the rows push.
                self._joint_couplings.solve(self.bodies, idt, self.sor_boost, self.solver_iterations, relax=False)
            self._dispatcher.solve(idt)
            if self._restitution_targets is not None and self._contact_views is not None:
                self._scatter_colored_contact_rows(restore_headers=False)
                wp.launch(
                    accumulate_impact_pose_corrections,
                    dim=self.rigid_contact_max,
                    inputs=[
                        self._contact_views,
                        self.bodies,
                        self._contact_container,
                        self._cid_of_contact_cur,
                        self._restitution_pose_corrections,
                        self._contact_cols.articulation_owner,
                        self._contact_offset,
                        self._temporal_contacts_active(),
                        self.solver_iterations,
                        self.substep_dt,
                    ],
                    device=self.device,
                )
                wp.launch(
                    apply_impact_pose_corrections,
                    dim=self.num_bodies,
                    inputs=[self.bodies, self._restitution_pose_corrections],
                    device=self.device,
                )
            if reduced_after_regular:
                self._begin_reduced_substep()
            if self._penetration_free_data is not None:
                direct = getattr(self, "_direct_equality_system", None)
                projector = self._maximal_tree_projector
                project = None
                if self.penetration_free_joint_sweeps and self.num_joints > 0:
                    # Joint blocks live in the contact sweeps: a sweep carries the limiter's corrections
                    # through the joints, the last one with the position bias.
                    def project(last, idt=idt):
                        if last:
                            self._dispatcher.solve(idt)
                        else:
                            self._dispatcher.relax(idt)

                elif direct is not None and direct.enabled:

                    def project(last, direct=direct):
                        direct.solve(use_bias=last)

                elif projector is not None:

                    def project(last, projector=projector):
                        projector.project(use_bias=last)

                self._penetration_free.limit_velocities(
                    self._penetration_free_data, self.bodies, self.substep_dt, project=project
                )
            if self._temporal_velocity_sum is not None:
                self._integrate_positions_temporal()
            else:
                self._integrate_positions()
            if self._maximal_tree_projector is not None and not self._direct_tree_contacts:
                # Position-level tree projection: pull post-integrate poses
                # back onto the joint manifold so the prepare-time Baumgarte
                # bias only has to absorb one substep of drift.
                self._maximal_tree_projector.project_positions()
            if self._penetration_free_data is not None:
                # Commit only the certified fraction of every dynamic body's
                # substep motion, after all position writers have run.
                self._penetration_free.constrain_dynamic(self._penetration_free_data, self.bodies)
            if self._reduced_articulation is not None:
                certify_reduced = self._penetration_free_data is not None
                if certify_reduced:
                    self._penetration_free.begin_reduced_substep(
                        self._penetration_free_data, self.bodies, self._reduced_articulation
                    )
                self._reduced_articulation.end_substep(
                    self.substep_dt,
                    split_dynamics=True,
                )
                if certify_reduced:
                    # Commit only the certified fraction of every reduced tree's substep motion.
                    self._penetration_free.constrain_reduced(
                        self._penetration_free_data, self.bodies, self._reduced_articulation, self.substep_dt
                    )
            self._refresh_owned_relax_geometry(idt)
            if self._joint_couplings is not None:
                self._joint_couplings.solve(
                    self.bodies, idt, self.sor_boost, self._active_velocity_iterations, relax=True
                )
            self._dispatcher.relax(idt)
            if self._temporal_local_joints is not None:
                self._temporal_local_joints.finish_temporal_iterations()
            if (
                self._reduced_articulation is not None
                and self._active_velocity_iterations > 0
                and self._reduced_constraints_active_this_step
            ):
                self._reduced_articulation.finish_relax()
            if record_impulses:
                self._accumulate_contact_impulses(contacts)
            # Flip cloth particles' POSITION_LEVEL writes back to
            # VELOCITY_LEVEL. No-op for STATIC particles and rigid-only
            # scenes (num_particles == 0).
            self._recover_particle_velocities()
            self._refresh_world_inertia()
            alpha = float(k + 1) * inv_n
            self._kinematic_interpolate_substep(alpha)
            if self._penetration_free_data is not None and self._num_kinematic_bodies > 0:
                self._penetration_free.verify_kinematic(self._penetration_free_data, self.bodies)
            self._apply_global_damping()

        # Contact matching and the next ingest use canonical order, so publish
        # final persistent state once after every substep has completed.
        self._scatter_colored_contact_rows()
        if self._sleeping_per_body:
            self._wake_sleepers_near_motion()
        self._update_inertia_and_clear_forces()

    def _flag_sleepers_in_moving_contacts(self) -> None:
        """Flag the sleepers under a moving contact point of an awake body."""
        if self._contact_input_active_this_step and self.rigid_contact_max > 0:
            wp.launch(
                _phoenx_contact_motion_wake_kernel,
                dim=self.rigid_contact_max,
                inputs=[
                    self._contact_views,
                    self.bodies,
                    self._sleeping_activity,
                    wp.float32(self._sleeping_velocity_threshold),
                ],
                outputs=[self._contact_wake],
                device=self.device,
            )

    def _wake_sleepers_near_motion(self) -> None:
        """Return the sleepers' mass and wake those an awake body moves on.

        A sleeper flagged at the start or at the end of the step wakes
        after the substeps, so the next collision pass finds every contact of
        it, its supports included. During the step it stays an immovable
        support: its contacts with other sleepers were not detected.
        """
        wp.launch(
            _phoenx_thaw_sleepers_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, self._frozen_inverse_mass, self._frozen_inverse_inertia],
            device=self.device,
        )
        self._flag_sleepers_in_moving_contacts()
        wp.launch(
            _phoenx_apply_wake_flag_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, self._contact_wake],
            device=self.device,
        )

    def _build_contact_graph(
        self,
        contacts: Contacts | None,
        shape_body: wp.array[wp.int32] | None,
        shape_type: wp.array[wp.int32] | None,
    ) -> bool:
        """Ingest ``contacts`` into columns and rebuild the constraint elements.

        Returns whether the direct contact schedule still has to be joined.
        """
        direct_schedule_pending = False
        self._contact_ingest_count += 1
        self._ingest_and_warmstart_contacts(contacts, shape_body, shape_type)
        if self._colored_singleton_contact_lanes:
            # Soft-contact PD uses the existing contact iteration path.
            self._partitioner.set_regular_contact_count_sort(not self._has_soft_contact_pd, self.num_bodies)
        if (
            self._contact_input_active_this_step
            and self._direct_contact_schedule is not None
            and self._ingest_scratch is not None
        ):
            self._direct_contact_schedule.build(
                self._contact_cols,
                self._ingest_scratch.num_contact_columns,
                reset_owner=True,
            )
            # Later schedules rewrite ownership and static-contact lists read it.
            direct_schedule_pending = (
                self._maximal_contact_schedule is None
                and not self._reduced_contacts_active_this_step
                and not self._separate_static_contacts
            )
            if not direct_schedule_pending:
                self._direct_contact_schedule.join()
        if self._maximal_contact_schedule is not None and self._ingest_scratch is not None:
            self._maximal_contact_schedule.build(
                self._contact_cols,
                self.bodies,
                self._ingest_scratch.num_contact_columns,
                reset_owner=self._direct_contact_schedule is None,
            )
        if (
            self._reduced_contacts_active_this_step
            and self._ingest_scratch is not None
            and self.max_contact_columns > 0
        ):
            self._reduced_articulation.contact_block_system.build_schedule(
                self._contact_cols,
                self.bodies,
                self._ingest_scratch.pair_source_idx,
                self._ingest_scratch.num_contact_columns,
                self._num_active_constraints,
                self._contact_offset,
                partition_ownership=self._shape_endpoints is not None or self._free_rigid_contacts_classic,
                free_rigid_classic=self._shape_endpoints is None and self._free_rigid_contacts_classic,
            )
            # Column ownership is now stable-partitioned: classic deformable
            # contacts form the prefix consumed by regular PGS; reduced rigid
            # contacts form the suffix consumed by the articulation scheduler.
            if self._shape_endpoints is not None or self._free_rigid_contacts_classic:
                stamp_forward_contact_map(
                    cid_base=self._contact_offset,
                    scratch=self._ingest_scratch,
                    cid_of_contact=self._cid_of_contact_cur,
                    device=self.device,
                )
        if self._cloth_contact_response is not None and self._ingest_scratch is not None:
            self._cloth_contact_response.select()
        needs_island_joint_edges = self._island_builder is not None and self.num_joints > 0
        if self._partition_active_this_step or needs_island_joint_edges:
            self._rebuild_elements()
        return direct_schedule_pending

    def _refresh_self_contacts(
        self,
        contacts: Contacts,
        shape_body: wp.array[wp.int32] | None,
        shape_type: wp.array[wp.int32] | None,
        substep: int,
    ) -> None:
        """Re-detect self-contacts at the current particle positions and rebuild the
        contact graph. Rigid and rigid-soft records keep their rows and impulses."""
        self._scatter_colored_contact_rows()
        self._collision_pipeline._detect_soft_self_contact(self.particles.position, contacts)
        self._refresh_substep = substep
        direct_schedule_pending = self._build_contact_graph(contacts, shape_body, shape_type)
        self._refresh_substep = 0
        if self._island_builder is not None and self._constraint_capacity > 0:
            self._build_contact_islands()
        if direct_schedule_pending:
            self._direct_contact_schedule.join()
        self._color_contact_graph(reuse_partition=False)

    def _color_contact_graph(self, reuse_partition: bool) -> None:
        """Colour the constraint graph and gather the contact rows in colour order."""
        if self._constraint_capacity > 0 and self._partition_active_this_step:
            if not reuse_partition:
                if self._conditional_world_coloring and self._reuse_rigid_coloring:
                    wp.capture_if(
                        self._topology_rebuild,
                        on_true=self._rebuild_rigid_partition_conditional,
                        on_false=None,
                    )
                else:
                    self._rebuild_partition()

        # Keep complete contact solve state in color order across every
        # substep. Prepare maps immutable Newton inputs through the canonical
        # range stored in each packed column and updates packed state in place.
        self._gather_colored_contact_rows()
        if self._temporal_contact_body_entries is not None:
            self._temporal_contact_body_entries.build(
                self._contact_cols,
                *self._colored_elements,
                self._contact_offset,
                self._contact_cols.articulation_owner,
                packed_columns=False,
            )
        if self._use_gathered_warm_start():
            self._contact_body_entries.build(
                self._contact_cols_packed,
                self._partitioner.element_ids_by_color,
                self._num_active_constraints,
                self._contact_offset,
                self._contact_cols.articulation_owner,
                constraints=self.constraints if self._gathered_joints() else None,
            )

    def _ingest_and_warmstart_contacts(
        self,
        contacts: Contacts | None,
        shape_body: wp.array[wp.int32] | None,
        shape_type: wp.array[wp.int32] | None = None,
    ) -> None:
        """Translate Newton ``Contacts`` -> contact columns. Swap prev/current
        per-cid state, ingest -> warm-start -> forward-map stamp, fuse counts."""
        if self._temporal_contact_state is not None:
            snapshot_contact_tgs(self._temporal_contact_state)
            wp.launch(advance_contact_tgs_generation, 1, [self._temporal_contact_state], device=self.device)
        source_contacts = contacts
        if contacts is not None and self._normalized_contacts is not None:
            contacts = self._normalize_official_contacts(contacts)
        if contacts is None or self.max_contact_columns == 0 or self._ingest_scratch is None:
            self._num_active_constraints.fill_(self._contact_offset)
            self._contact_views = None
            self._has_soft_contact_pd = False
            self._moving_surface_only = False
            if self._temporal_contact_state is not None:
                self._contact_container.impulses.zero_()
                if self._ingest_scratch is not None:
                    self._ingest_scratch.num_contact_columns.zero_()
            return

        if getattr(contacts, "contact_matching", False) is False:
            raise ValueError('PhoenX requires Contacts with non-disabled contact_matching (use "sticky").')
        if shape_body is None:
            shape_body = self._shape_body_internal
        if shape_type is None:
            shape_type = self._shape_type_internal
        # When the cloth-aware pipeline is active, contact slots can
        # reference shape indices up to S + T. Use the PhoenX-indexed
        # full-length map stamped by setup_official_deformable_contacts.
        # Fall back to the pipeline map only for legacy callers; that
        # map remains Newton-indexed for narrow-phase contact generation.
        if (
            self._collision_pipeline is not None
            and getattr(self._collision_pipeline, "unified_shape_body", None) is not None
        ):
            if self._shape_body_internal is not None:
                shape_body = self._shape_body_internal
            else:
                shape_body = self._collision_pipeline.unified_shape_body
            if getattr(self._collision_pipeline, "unified_shape_type", None) is not None:
                shape_type = self._collision_pipeline.unified_shape_type
        if shape_body is None:
            raise ValueError(
                "step(contacts=...) requires shape_body. Pass model.shape_body or "
                "register shapes via WorldBuilder.add_shape_*."
            )
        if shape_type is None:
            # Backward-compatible fallback for direct world.step() callers: no
            # shape type metadata means no SDF-only start-gap safeguard.
            shape_type = self._contact_views_placeholder.shape_type

        # Soft-contact arrays are optional; length-0 sentinel short-circuits
        # the per-contact shape check in the kernels.
        if self._soft_contact_sentinel is None:
            self._soft_contact_sentinel = wp.zeros(0, dtype=wp.float32, device=self.device)
        contact_stiffness_src = getattr(contacts, "rigid_contact_stiffness", None)
        contact_damping_src = getattr(contacts, "rigid_contact_damping", None)
        surface_velocity_src = getattr(contacts, "rigid_contact_surface_velocity", None)
        has_material_coefficients = (contact_stiffness_src is not None and int(contact_stiffness_src.shape[0]) > 0) or (
            contact_damping_src is not None and int(contact_damping_src.shape[0]) > 0
        )
        has_surface_velocity = surface_velocity_src is not None and surface_velocity_src.shape[0] > 0
        has_normal_targets = (
            has_material_coefficients
            or self._shape_contact_compliance is not None
            or self._restitution_targets is not None
        )
        self._has_soft_contact_pd = has_normal_targets or has_surface_velocity
        self._moving_surface_only = has_surface_velocity and not has_normal_targets
        contact_stiffness = contact_stiffness_src if contact_stiffness_src is not None else self._soft_contact_sentinel
        contact_damping = contact_damping_src if contact_damping_src is not None else self._soft_contact_sentinel
        contact_friction = (
            contacts.rigid_contact_friction
            if getattr(contacts, "rigid_contact_friction", None) is not None
            else self._soft_contact_sentinel
        )

        wp.launch(
            _update_contact_generation_reuse_kernel,
            dim=1,
            inputs=[contacts.contact_generation],
            outputs=[self._reuse_contact_indices, self._last_contact_generation],
            device=self.device,
        )

        # Keep history pointers stable so one-step CUDA graphs replay correctly.
        # The copy uses the prior solve's contact count (the live range of the
        # cc buffers); we then refresh it to this frame's count, which is the
        # range the upcoming solve writes and the next copy must preserve.
        contact_container_copy_current_to_prev(self._contact_container, self._cc_valid_count, device=self.device)
        if self._contact_patch_enabled:
            copy_contact_patch_impulses(
                self._contact_cols.patch,
                self._ingest_scratch.num_contact_columns,
                device=self.device,
            )
        keep_contact_history_maps(
            self._ingest_scratch,
            self._cc_valid_count,
            self._cid_of_contact_cur,
            self._cid_of_contact_prev,
            device=self.device,
        )
        wp.copy(self._cc_valid_count, contacts.rigid_contact_count, count=1)

        ingest_contacts(
            contacts=contacts,
            shape_body=shape_body,
            bodies=self.bodies,
            contact_cols=self._contact_cols,
            scratch=self._ingest_scratch,
            max_contact_columns=self.max_contact_columns,
            default_friction=self.default_friction,
            device=self.device,
            num_bodies=self.num_bodies,
            shape_material=self._shape_material,
            materials=self._materials,
            enable_body_pair_grouping=self._enable_body_pair_grouping,
            shape_filter_id=self._shape_filter_id,
            cid_of_contact=self._cid_of_contact_cur,
            num_active_constraints=self._num_active_constraints,
            active_constraint_base=self._contact_offset,
            shape_no_response=self.shape_no_response,
            chunk_size=self.contact_chunk_size,
            world_overflow=self._contact_overflow,
        )

        # Compound grouping: views point at PhoenX's sorted scratch.
        # Otherwise: views point at Newton's narrow-phase arrays directly.
        if self._enable_body_pair_grouping:
            self._contact_views = contact_views_make(
                rigid_contact_count=contacts.rigid_contact_count,
                rigid_contact_point0=self._ingest_scratch.sorted_point0,
                rigid_contact_point1=self._ingest_scratch.sorted_point1,
                rigid_contact_normal=self._ingest_scratch.sorted_normal,
                rigid_contact_shape0=self._ingest_scratch.sorted_shape0,
                rigid_contact_shape1=self._ingest_scratch.sorted_shape1,
                rigid_contact_match_index=self._ingest_scratch.sorted_match_index,
                rigid_contact_margin0=self._ingest_scratch.sorted_margin0,
                rigid_contact_margin1=self._ingest_scratch.sorted_margin1,
                shape_body=shape_body,
                shape_type=shape_type,
                rigid_contact_stiffness=self._ingest_scratch.sorted_stiffness,
                rigid_contact_damping=self._ingest_scratch.sorted_damping,
                rigid_contact_friction=self._ingest_scratch.sorted_friction,
                rigid_contact_surface_velocity=self._ingest_scratch.sorted_surface_velocity,
                side_witness0=self._side_witness0,
                side_witness1=self._side_witness1,
            )
        else:
            self._contact_views = contact_views_make(
                rigid_contact_count=contacts.rigid_contact_count,
                rigid_contact_point0=contacts.rigid_contact_point0,
                rigid_contact_point1=contacts.rigid_contact_point1,
                rigid_contact_normal=contacts.rigid_contact_normal,
                rigid_contact_shape0=contacts.rigid_contact_shape0,
                rigid_contact_shape1=contacts.rigid_contact_shape1,
                rigid_contact_match_index=contacts.rigid_contact_match_index,
                rigid_contact_margin0=contacts.rigid_contact_margin0,
                rigid_contact_margin1=contacts.rigid_contact_margin1,
                shape_body=shape_body,
                shape_type=shape_type,
                rigid_contact_stiffness=contact_stiffness,
                rigid_contact_damping=contact_damping,
                rigid_contact_friction=contact_friction,
                rigid_contact_surface_velocity=contacts.rigid_contact_surface_velocity,
                side_witness0=self._side_witness0,
                side_witness1=self._side_witness1,
            )

        if self._shape_contact_compliance is not None:
            self._contact_views.shape_compliance, self._contact_views.default_shape_compliance = (
                self._shape_contact_compliance
            )

        if self._restitution_targets is not None:
            self._contact_views.restitution_target = self._restitution_targets

        if self._side_witness0 is not None:
            # Classify the contact sides at the pose the collision pass found them.
            wp.launch(
                derive_side_witness_kernel,
                dim=self.rigid_contact_max,
                inputs=[
                    self._contact_views,
                    self.bodies.orientation,
                    self._side_shape_transform,
                    self._side_shape_scale,
                    self._side_witness0,
                    self._side_witness1,
                ],
                device=self.device,
            )

        # match_index is already in prev-sorted-k for compound, Newton-order otherwise.
        gather_match_index = (
            self._ingest_scratch.sorted_match_index
            if self._enable_body_pair_grouping
            else contacts.rigid_contact_match_index
        )
        gather_contact_warmstart(
            scratch=self._ingest_scratch,
            rigid_contact_match_index=gather_match_index,
            prev_cid_of_contact=self._cid_of_contact_prev,
            reuse_contact_indices=self._reuse_contact_indices,
            bodies=self.bodies,
            contacts=self._contact_views,
            cid_base=self._contact_offset,
            cid_of_contact=self._cid_of_contact_cur,
            cc=self._contact_container,
            device=self.device,
            cid_map_stamped=not self._enable_body_pair_grouping or self.contact_chunk_size > 0,
            reduction_overflow=(
                source_contacts._reduction_overflow
                if getattr(source_contacts, "_reduction_overflow", None) is not None
                else self._reduction_overflow_sentinel
            ),
            world_overflow=self._contact_overflow,
        )

        if self._contact_patch_enabled:
            gather_contact_patch_warmstart(
                self._contact_cols.patch,
                self._ingest_scratch,
                gather_match_index,
                self._cid_of_contact_prev,
                self._reuse_contact_indices,
                self._contact_offset,
                shape_type,
                enable_body_pair_grouping=self._enable_body_pair_grouping,
                device=self.device,
            )

        # Cloth-aware overlay: when shape_endpoints is populated
        # (i.e. setup_official_deformable_contacts was called), re-stamp
        # the contact column header with unified-index nodes + kind
        # tags, and compute barycentric weights for any cloth-side
        # contacts. Rigid-only scenes skip this -- the existing
        # _contact_pack_columns_kernel above already wrote correct
        # rigid-rigid headers.
        if self._shape_endpoints is not None:
            wp.launch(
                pack_contact_endpoints_kernel,
                dim=max(1, self.max_contact_columns),
                inputs=[
                    self._ingest_scratch.pair_source_idx,
                    self._ingest_scratch.pair_shape_a,
                    self._ingest_scratch.pair_shape_b,
                    self._ingest_scratch.num_contact_columns,
                    self._shape_endpoints,
                ],
                outputs=[self._contact_cols],
                device=self.device,
            )
            wp.launch(
                override_soft_contact_column_friction_kernel,
                dim=max(1, self.max_contact_columns),
                inputs=[
                    self._ingest_scratch.pair_source_idx,
                    self._ingest_scratch.pair_shape_a,
                    self._ingest_scratch.pair_shape_b,
                    self._ingest_scratch.num_contact_columns,
                    wp.int32(self._official_contact_model.shape_count),
                    wp.float32(self._official_contact_model.soft_contact_mu),
                    self._contact_cols,
                ],
                device=self.device,
            )
            wp.launch(
                pack_contact_barycentric_kernel,
                dim=max(1, self.rigid_contact_max),
                inputs=[
                    self._contact_views,
                    self._shape_endpoints,
                    self._particles_or_sentinel(),
                    wp.int32(self.num_bodies),
                ],
                outputs=[self._contact_container],
                device=self.device,
            )
            if source_contacts is not None and source_contacts is not contacts:
                wp.launch(
                    overwrite_contact_barycentric_kernel,
                    dim=max(1, self.rigid_contact_max),
                    inputs=[
                        contacts.rigid_contact_count,
                        contacts.rigid_contact_shape0,
                        contacts.rigid_contact_shape1,
                        self._shape_endpoints,
                        self._official_bary0,
                        self._official_bary1,
                        wp.int32(self.rigid_contact_max),
                    ],
                    outputs=[self._contact_container],
                    device=self.device,
                )

        if self._temporal_contact_state is not None:
            # Cached contact matching must not rewarm a temporal collision step.
            # Retain these multipliers through every substep until the next ingest.
            self._contact_container.impulses.zero_()

    def _rebuild_partition(self, *, conditional_scan: bool = False) -> None:
        """Build coloring and dependent solver state for the active graph."""
        if self.step_layout == "single_world" or not self._use_greedy_coloring:
            self._partitioner.reset(self._elements, self._num_active_constraints)
        if self.step_layout == "single_world":
            compute_family_starts = self._singleworld_needs_family_starts()
            if self.partitioner_algorithm == "endpoint_owner":
                self._partitioner.build_csr_endpoint_owner(compute_family_starts=compute_family_starts)
            elif self.partitioner_algorithm == "greedy" and self._use_greedy_coloring:
                self._partitioner.build_csr_greedy_with_jp_fallback(compute_family_starts=compute_family_starts)
            else:
                self._partitioner.build_csr(compute_family_starts=compute_family_starts)
        else:
            self._build_per_world_coloring(
                conditional_scan=conditional_scan,
                unconditional_finish=conditional_scan,
            )

        if self._tpw_auto and self.step_layout != "single_world":
            self._pick_tpw()

        self._dispatcher.begin_step()
        if self._colored_contact_headers:
            colored_element_ids, colored_count = self._colored_elements
            contact_pack_colored_headers(
                self._contact_cols,
                self._contact_cols_packed,
                colored_element_ids,
                colored_count,
                self._contact_offset,
                self._constraint_capacity,
                device=self.device,
            )
            if self._colored_contact_rows:
                contact_build_colored_row_offsets(
                    self._contact_cols_packed,
                    colored_element_ids,
                    colored_count,
                    self._contact_offset,
                    self._contact_row_counts,
                    self._contact_row_offsets,
                    self._contact_row_source_indices,
                    self._contact_row_slots,
                    self._contact_row_total,
                    self._constraint_capacity,
                    device=self.device,
                )

    def _rebuild_rigid_partition_conditional(self) -> None:
        """Rebuild rigid multi-world coloring inside a CUDA graph branch."""
        self._rebuild_partition(conditional_scan=True)

    def _scan_inclusive_conditional(self, source: wp.array, destination: wp.array) -> None:
        """Inclusive int32 scan using only kernels legal in a graph conditional."""
        block_dim = 256
        count = int(source.shape[0])
        current_source = source
        current_destination = destination
        level_outputs = []
        scratch_offset = 0
        while True:
            num_blocks = (count + block_dim - 1) // block_dim
            block_sums = self._conditional_scan_scratch[scratch_offset : scratch_offset + num_blocks]
            wp.launch_tiled(
                _scan_blocks_int_kernel,
                dim=num_blocks,
                inputs=[current_source, current_destination, wp.int32(count), block_sums, wp.int32(block_dim)],
                block_dim=block_dim,
                device=self.device,
            )
            level_outputs.append((current_destination, count, block_sums))
            if num_blocks == 1:
                break
            scratch_offset += num_blocks
            current_source = block_sums
            current_destination = block_sums
            count = num_blocks

        for values, value_count, block_prefix in reversed(level_outputs[:-1]):
            wp.launch(
                _add_scan_block_offsets_kernel,
                dim=value_count,
                inputs=[values, wp.int32(value_count), block_prefix, wp.int32(block_dim)],
                device=self.device,
            )

    def _rebuild_elements(self) -> None:
        """Project active constraints and coloring priorities in one pass."""
        if self._constraint_capacity == 0:
            return
        pair_source_idx = self._element_family
        pair_shape_a = self._element_family
        pair_shape_b = self._element_family
        if self._ingest_scratch is not None:
            pair_source_idx = self._ingest_scratch.pair_source_idx
            pair_shape_a = self._ingest_scratch.pair_shape_a
            pair_shape_b = self._ingest_scratch.pair_shape_b
        if self._reuse_rigid_coloring:
            wp.launch(
                _initialize_rigid_topology_rebuild_kernel,
                dim=1,
                inputs=[
                    self._num_active_constraints,
                    self._previous_topology_count,
                ],
                outputs=[self._topology_rebuild],
                device=self.device,
            )
        if self._dormant_contact_dt > 0.0:
            self._max_body_speed.zero_()
            wp.launch(
                max_body_speed_kernel,
                dim=max(1, self.num_bodies),
                inputs=[self.bodies, wp.int32(self.num_bodies), self._max_body_speed],
                device=self.device,
            )
        self._rotate_deformable_color_order()
        wp.launch(
            _constraints_to_elements_kernel,
            dim=self._constraint_capacity,
            inputs=[
                self.constraints,
                self._contact_cols,
                self._contact_container,
                self.bodies,
                self._particles_or_sentinel(),
                self._num_active_constraints,
                wp.int32(self.num_joints),
                self._joint_pgs_enabled,
                wp.int32(1 if self._island_builder is not None else 0),
                wp.int32(self._sleeping_enabled),
                wp.int32(self.joint_coloring_priority),
                wp.int32(self.num_cloth_triangles),
                wp.int32(self.num_cloth_bending),
                wp.int32(self.num_soft_tetrahedra),
                wp.int32(self.num_soft_hexahedra),
                wp.int32(self.num_bodies),
                pair_source_idx,
                pair_shape_a,
                pair_shape_b,
                self._partitioner._random_values,
                wp.int32(1 if self._reuse_rigid_coloring else 0),
                wp.int32(self._separate_static_contacts),
                self._elements,
                self._element_family,
                self._partitioner._packed_priorities,
                self._previous_rigid_topology,
                self._topology_rebuild,
                self._active_contact_views(),
                wp.float32(self._dormant_contact_dt),
                self._max_body_speed,
            ],
            device=self.device,
        )
        if self._separate_static_contacts and self._ingest_scratch is not None:
            build_static_contact_lists(
                self._contact_cols,
                self._ingest_scratch.num_contact_columns,
                self._static_contact_heads,
                self._static_contact_links,
                self._static_contact_keys,
                self._static_contact_values,
                self.device,
            )

    def _wake_pending_joint_edits(self) -> None:
        flags = self._island_has_external_input
        if self._runtime_joint_wake is None or flags is None:
            return
        flags.zero_()
        self._runtime_joint_wake._mark_joint_wake(self, flags, pending=True, include_body_inputs=False)
        wp.launch(
            _phoenx_apply_island_wake_kernel, dim=self.num_bodies, inputs=[self.bodies, flags], device=self.device
        )

    def _self_wake_fanin(self, flags: wp.array[wp.int32], *, pending: bool) -> None:
        if self._runtime_joint_wake is not None:
            self._runtime_joint_wake._mark_joint_wake(self, flags, pending=pending)
        else:
            wp.launch(
                _phoenx_self_wake_fanin_kernel,
                dim=self.num_bodies,
                inputs=[self.bodies, self._body_aabb_diagonal, wp.float32(self._sleeping_velocity_threshold)],
                outputs=[flags],
                device=self.device,
            )

    def wake_on_external_input(self) -> None:
        """Wake islands with edited velocity, a user wrench, or moving kinematic support,
        *before* ``CollisionPipeline.collide()`` runs the broad phase.

        The per-step sleeping pass inside :meth:`step` cannot drive
        broad-phase decisions on the wake frame: by the time it clears
        ``island_root`` for a body that picking just pushed, the
        sleep-aware broad-phase filter has already dropped that body's
        contact pairs and the substep solve sees an empty stack. Call
        this between ``picking.apply_force()`` and ``CollisionPipeline.collide()``
        in the host loop so the wake decision arrives in time.

        Uses ``bodies.island_root`` -- a stable body-id label (the
        lowest body id in the island at the moment of sleep transition)
        -- to propagate the wake through the full original island, so
        picking a single plank wakes every plank that shared a contact
        island with it at sleep time. A no-op when the sleeping
        pipeline is disabled (no allocation, no kernel launches).
        """
        if not self._sleeping_enabled or self.num_bodies == 0 or self._island_builder is None:
            return
        if self._island_has_external_input is None:
            return
        self._island_has_external_input.zero_()
        self._self_wake_fanin(self._island_has_external_input, pending=True)
        if self._ingest_scratch is not None and self.max_contact_columns > 0:
            # These are the preceding collision's edges. Wake now, before a
            # departing kinematic support disappears from the next broad phase.
            wp.launch(
                _phoenx_kinematic_contact_wake_kernel,
                dim=self.max_contact_columns,
                inputs=[self.bodies, self._contact_cols, self._ingest_scratch.num_contact_columns],
                outputs=[self._island_has_external_input],
                device=self.device,
            )
        wp.launch(
            _phoenx_apply_island_wake_kernel,
            dim=self.num_bodies,
            inputs=[
                self.bodies,
                self._island_has_external_input,
            ],
            device=self.device,
        )

    def set_sleeping_load_bearing(self, load_bearing: np.ndarray) -> None:
        """Mark the body slots of links whose reduced articulation is actuated.

        Such a link carries the load of what it touches and never sleeps, so a
        body it touches stays awake with it instead of freezing in its grip.
        """
        if self._sleeping_enabled and np.any(load_bearing):
            self._sleeping_load_bearing = wp.array(load_bearing.astype(np.int32), device=self.device)

    def _reduced_contact_islands(self) -> bool:
        """Whether reduced-articulation contact columns must join the sleeping islands."""
        return (
            self._sleeping_enabled
            and self._reduced_articulation is not None
            and self.max_contact_columns > 0
            and self._ingest_scratch is not None
        )

    def _sleep_contact_row_start(self) -> int:
        """First constraint row whose island edges per-body sleeping gates, or past every row."""
        return self._contact_offset if self._sleeping_per_body else self._constraint_capacity

    def _build_contact_islands(self) -> None:
        """Build connectivity and distribute independent islands across solver blocks."""
        # --- Copy elements into the 2D UF input. ---
        # Chain-edge injection runs *after* this, atomically claiming
        # whole rows past num_active_constraints.
        wp.launch(
            _phoenx_copy_elements_to_int2d_kernel,
            dim=self._constraint_capacity,
            inputs=[
                self._elements,
                self._num_active_constraints,
                wp.int32(self.num_bodies),
                self.bodies,
                self._island_active,
                wp.int32(self._sleep_contact_row_start()),
                self._sleeping_load_bearing,
            ],
            outputs=[self._island_interaction_bodies],
            device=self.device,
        )

        if self._sleeping_enabled:
            wp.launch(
                _phoenx_inject_chain_edges_kernel,
                dim=self.num_bodies,
                inputs=[
                    self.bodies,
                    self._island_active,
                    wp.int32(self._island_interaction_bodies.shape[0]),
                ],
                outputs=[self._island_interaction_bodies, self._uf_num_interactions],
                device=self.device,
            )
            if self._reduced_contact_islands() and not self._sleeping_per_body:
                wp.launch(
                    _phoenx_inject_reduced_contact_edges_kernel,
                    dim=self.max_contact_columns,
                    inputs=[
                        self.bodies,
                        self._contact_cols,
                        self._ingest_scratch.num_contact_columns,
                        self._num_active_constraints,
                        wp.int32(self._contact_offset),
                        wp.int32(self.num_bodies),
                        self._island_active,
                        wp.int32(self._island_interaction_bodies.shape[0]),
                        self._sleeping_load_bearing,
                    ],
                    outputs=[self._island_interaction_bodies, self._uf_num_interactions],
                    device=self.device,
                )

        # --- Build islands. Single UF pass over (elements, chain and reduced-contact edges). ---
        # Sleeping reads island ids only as per-island buckets; block grouping
        # maps them to solver blocks and keeps the deterministic compact ids.
        self._island_builder.build_islands(
            self._island_interaction_bodies,
            self._uf_num_interactions if self._sleeping_enabled else self._num_active_constraints,
            self._island_num_bodies_device,
            labels_only=self._body_group.shape[0] == 0,
        )

        if self._body_group.shape[0] > 0:
            wp.launch(
                _group_bodies_by_island_kernel,
                dim=self.num_bodies,
                inputs=[self.bodies, self._island_builder.set_nr, wp.int32(self._partition_count)],
                outputs=[self._body_group],
                device=self.device,
            )

        if self.num_joints > 0:
            wp.launch(
                _collapse_direct_equality_elements_kernel,
                dim=self.num_joints,
                inputs=[
                    self._num_active_constraints,
                    wp.int32(self.num_joints),
                    self._joint_pgs_enabled,
                ],
                outputs=[self._elements],
                device=self.device,
            )

    def _run_sleeping_pass(
        self,
        shape_body: wp.array[wp.int32] | None,
        shape_aabb_lower: wp.array[wp.vec3f] | None,
        shape_aabb_upper: wp.array[wp.vec3f] | None,
    ) -> None:
        """Detect, mark, and wake sleeping islands. Sequence:

        1. AABB fanin (per-body union of attached shape AABBs).
        2. Self-wake: sleeping bodies whose own predicted score is high
           (host-side velocity / force injection) flag their root, and
           the apply kernel clears ``island_root`` for the whole group.
        3. Detect *active* sleeping islands -- any sleeping body sharing
           a constraint with an awake dynamic body marks its island as
           active for this frame.
        4. Inject chain edges ``(body, island_root)`` for every body
           in an active island so the awake bridging body pulls the
           entire sleeping island back into the live union-find.
        5. Copy ``_elements`` -> 2D union-find buffer (inactive
           sleeping bodies filtered to -1; active sleeping bodies
           kept).
        6. Build islands (regular elements + chain edges).
        7. Per-island max velocity and lowest awake body id, for the stamp.
        8. Propagate: sleeping body in awake compact island -> wake
           (clear root); awake body whose island stayed below threshold
           long enough -> stamp ``island_root``.
        9. Collapse sleeping body slots to -1 in ``_elements`` so the
           partitioner drops them from coloring / overflow.
        """
        if self._constraint_capacity == 0 or self.num_bodies == 0:
            return
        if self._island_builder is None:
            return
        if shape_body is None or shape_aabb_lower is None or shape_aabb_upper is None:
            # No broad-phase AABBs available -- can't compute spin score.
            return

        # Driven mechanisms and moving surfaces can receive new commands
        # without a change in rigid-body pose. Keep their islands active.
        wp.launch(
            _phoenx_begin_sleeping_pass_kernel,
            dim=self.num_bodies,
            inputs=[self._sleeping_forced_awake, wp.int32(self.num_bodies)],
            outputs=[
                self._sleeping_activity,
                self._island_max_velocity,
                self._wake_flag,
                self._island_active,
                self._island_root_per_compact,
                self._belt_island,
                self._body_aabb_lower,
                self._body_aabb_upper,
            ],
            device=self.device,
        )
        properties = (
            self._sleeping_filter_data.shape_mesh_properties if self._sleeping_filter_data is not None else None
        )
        if self._contact_input_active_this_step and properties is not None and properties.shape[0] > 0:
            wp.launch(
                _phoenx_surface_activity_kernel,
                dim=self.rigid_contact_max,
                inputs=[self._contact_views, self._sleeping_activity],
                device=self.device,
            )

        # --- Per-body union AABB (for the spin term of the score). ---
        # Cap to shape_body length: cloth setups pad with cloth-tri /
        # soft-tet suffix shapes not covered by the rigid-only array.
        num_shapes = min(int(shape_aabb_lower.shape[0]), int(shape_body.shape[0]))
        if num_shapes > 0:
            wp.launch(
                _phoenx_shape_aabb_fanin_kernel,
                dim=num_shapes,
                inputs=[shape_aabb_lower, shape_aabb_upper, shape_body],
                outputs=[self._body_aabb_lower, self._body_aabb_upper],
                device=self.device,
            )
        wp.launch(
            _phoenx_finalize_body_aabb_diagonal_kernel,
            dim=self.num_bodies,
            inputs=[self._body_aabb_lower, self._body_aabb_upper],
            outputs=[self._body_aabb_diagonal],
            device=self.device,
        )

        # --- Self-wake: velocity / force injection. ---
        self._self_wake_fanin(self._wake_flag, pending=False)
        wp.launch(
            _phoenx_activity_wake_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, self._sleeping_activity, self._wake_flag],
            device=self.device,
        )
        wp.launch(
            _phoenx_apply_wake_flag_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, self._wake_flag],
            device=self.device,
        )

        # --- Detect active sleeping islands + inject chain edges. ---
        wp.launch(
            _phoenx_detect_active_islands_kernel,
            dim=self._constraint_capacity,
            inputs=[
                self.bodies,
                self._elements,
                self._num_active_constraints,
                wp.int32(self.num_bodies),
                wp.int32(self._sleep_contact_row_start()),
            ],
            outputs=[self._island_active],
            device=self.device,
        )
        if self._reduced_contact_islands() and not self._sleeping_per_body:
            wp.launch(
                _phoenx_detect_active_islands_reduced_kernel,
                dim=self.max_contact_columns,
                inputs=[
                    self.bodies,
                    self._contact_cols,
                    self._ingest_scratch.num_contact_columns,
                    self._num_active_constraints,
                    wp.int32(self._contact_offset),
                    wp.int32(self.num_bodies),
                ],
                outputs=[self._island_active],
                device=self.device,
            )

        if self._sleeping_per_body:
            # Sleepers flagged at the start of the step wake after it.
            self._flag_sleepers_in_moving_contacts()

        # Seed the UF counter from the regular-element count so chain
        # edges atomically claim slots past it.
        wp.launch(
            _phoenx_seed_uf_num_interactions_kernel,
            dim=1,
            inputs=[self._num_active_constraints],
            outputs=[self._uf_num_interactions],
            device=self.device,
        )

        self._build_contact_islands()

        # --- Island activity score + lowest awake body id (for the stamp) + propagate. ---
        score_kernel = _phoenx_island_max_velocity_kernel
        score_inputs = [
            self.bodies,
            self._body_aabb_diagonal,
            self._island_builder.set_nr,
            wp.float32(self.step_dt),
            wp.float32(self._sleeping_velocity_threshold),
        ]
        if self._sleeping_motion_history is not None:
            score_kernel = score_island_motion
            score_inputs += [self._sleeping_motion_threshold_squared, self._sleeping_motion_history]
        wp.launch(
            score_kernel, self.num_bodies, inputs=score_inputs, outputs=[self._island_max_velocity], device=self.device
        )
        wp.launch(
            _phoenx_island_root_and_activity_kernel,
            dim=self.num_bodies,
            inputs=[
                self.bodies,
                self._island_builder.set_nr,
                self._sleeping_activity,
                self._sleeping_load_bearing,
                wp.float32(self._sleeping_velocity_threshold),
            ],
            outputs=[self._island_root_per_compact, self._island_max_velocity],
            device=self.device,
        )
        wp.launch(
            _phoenx_propagate_sleep_to_bodies_kernel,
            dim=self.num_bodies,
            inputs=[
                self.bodies,
                self._island_builder.set_nr,
                self._island_max_velocity,
                wp.float32(self._sleeping_velocity_threshold),
                self._island_root_per_compact,
                # Steps of this ``dt`` that span the quiet time (a tiny tolerance keeps
                # whole multiples of ``dt`` exact).
                wp.int32(math.ceil(self._sleeping_time_required / self.step_dt - 1.0e-6)),
            ],
            device=self.device,
        )
        # --- Mark sleeping islands on belts; the broad phase keeps their pairs. ---
        if self._contact_input_active_this_step and properties is not None and properties.shape[0] > 0:
            wp.launch(
                _phoenx_belt_island_kernel,
                dim=self.rigid_contact_max,
                inputs=[self._contact_views, properties, self.bodies, self._belt_island],
                device=self.device,
            )

        # --- Collapse sleeping body slots in _elements for the partitioner. ---
        wp.launch(
            _phoenx_collapse_sleeping_elements_kernel,
            dim=self._constraint_capacity,
            inputs=[
                self.bodies,
                self._num_active_constraints,
                wp.int32(self.num_bodies),
            ],
            outputs=[self._elements],
            device=self.device,
        )

    def _mass_splitting_broadcast(self) -> None:
        """Fan body / particle state into every copy-state slot at substep
        start. Once-per-substep cost; no-op when ``highest_index_in_use[0]
        == 0`` (the kernel short-circuits)."""
        launch_broadcast_rigid_to_copy_states(
            self._copy_state,
            self.bodies,
            self._particles_or_sentinel(),
            num_bodies=self.num_bodies,
            dt=self.substep_dt,
        )

    def _mass_splitting_average_and_broadcast(self, inv_dt: float | None = None) -> None:
        """Merge divergent mass-splitting slots after one PGS sweep."""
        if inv_dt is None:
            inv_dt = 1.0 / self.substep_dt
        if (
            self._separate_static_contacts
            and self._temporal_contact_state is None
            and self._static_contact_phase != "none"
        ):
            flags = self._dispatch_specialization_flags()
            phase = self._static_contact_phase
            if phase == "prepare" and self.parallel_contact_prepare:
                phase = "cached_prepare"
            wp.launch(
                get_average_and_soft_sweep(
                    phase,
                    soft_pd=bool(flags["has_soft_contact_pd"]),
                    sleeping=bool(self._sleeping_enabled),
                    patch=bool(self._contact_patch_enabled),
                ),
                self.num_bodies * 8,
                [
                    self._contact_cols,
                    self.bodies,
                    self._particles_or_sentinel(),
                    wp.int32(self.num_bodies),
                    self._contact_container,
                    self._active_contact_views(),
                    self._copy_state,
                    self._static_contact_heads,
                    self._static_contact_links,
                    wp.float32(1.0 / self.substep_dt),
                    wp.float32(self.sor_boost),
                ],
                block_dim=128,
                device=self.device,
            )
        elif self._mass_splitting_velocity_only_average:
            launch_average_and_broadcast_rigid_velocity(
                self._copy_state,
                self.bodies,
                self._particles_or_sentinel(),
                num_bodies=self.num_bodies,
                inv_dt=inv_dt,
            )
        elif self._mass_splitting_grouped_average:
            launch_average_and_broadcast_grouped(
                self._copy_state,
                self.bodies,
                self._particles_or_sentinel(),
                num_bodies=self.num_bodies,
                inv_dt=inv_dt,
            )
        else:
            launch_average_and_broadcast(
                self._copy_state,
                self.bodies,
                self._particles_or_sentinel(),
                num_bodies=self.num_bodies,
                inv_dt=inv_dt,
            )
        if self._temporal_contact_state is not None:
            wp.launch(
                get_sweep(
                    self._static_contact_phase, record_wrenches=bool(self._temporal_contact_state.record_wrenches)
                ),
                self.num_bodies,
                [
                    self._contact_cols,
                    self._temporal_contact_state,
                    self.bodies,
                    self._contact_container_solve,
                    self._copy_state,
                    self._static_contact_heads,
                    self._static_contact_links,
                    1.0 / self.substep_dt,
                ],
                device=self.device,
            )

    def _set_record_contact_impulses(self, enabled: bool) -> None:
        """Sum each rigid contact's impulse over the substeps of every step."""
        self._record_contact_impulses = bool(enabled) and self.rigid_contact_max > 0
        if self._record_contact_impulses and self._contact_impulse_sum is None:
            self._contact_impulse_sum = wp.zeros(self.rigid_contact_max, dtype=wp.vec3f, device=self.device)
            self._contact_moment_sum = wp.zeros(self.rigid_contact_max, dtype=wp.vec3f, device=self.device)

    def _accumulate_contact_impulses(self, contacts: Contacts, *, temporal_only: bool = False) -> None:
        """Add the substep's rigid contact impulses to their step totals."""
        # Color-ordered rows hold the substep's impulses until they are scattered back.
        self._scatter_colored_contact_rows(restore_headers=False)
        if temporal_only:
            wp.launch(
                _accumulate_temporal_contact_impulse_kernel,
                dim=self.rigid_contact_max,
                inputs=[
                    contacts.rigid_contact_count,
                    self._cid_of_contact_cur,
                    self._contact_container,
                    self._contact_offset,
                    self._contact_cols.articulation_owner,
                    self._temporal_owned_contacts(),
                ],
                outputs=[self._contact_impulse_sum],
                device=self.device,
            )
            return
        wp.launch(
            _accumulate_contact_impulse_kernel,
            dim=self.rigid_contact_max,
            inputs=[contacts.rigid_contact_count, self._cid_of_contact_cur, self._contact_container],
            outputs=[self._contact_impulse_sum],
            device=self.device,
        )
        if self.max_contact_columns > 0 and self._contact_cols.angular_impulse.shape[0] > 0:
            wp.launch(
                _accumulate_contact_moment_kernel,
                dim=self.rigid_contact_max,
                inputs=[
                    contacts.rigid_contact_count,
                    self._cid_of_contact_cur,
                    self._contact_offset,
                    self._contact_cols,
                ],
                outputs=[self._contact_moment_sum],
                device=self.device,
            )

    def _enable_side_witnesses(self, shape_transform: wp.array, shape_scale: wp.array) -> None:
        """Keep the witnesses of contacts on cylinder sides on their axes, see :func:`contact_side_witness`."""
        if self.rigid_contact_max <= 0:
            return
        self._side_witness0 = wp.zeros(self.rigid_contact_max, dtype=wp.vec4f, device=self.device)
        self._side_witness1 = wp.zeros(self.rigid_contact_max, dtype=wp.vec4f, device=self.device)
        self._side_shape_transform = shape_transform
        self._side_shape_scale = shape_scale

    def _set_separate_static_contacts(self, enabled: bool) -> None:
        """Solve rigid contacts against static bodies per dynamic body instead of by color."""
        self._separate_static_contacts = bool(enabled)
        if not enabled or self._static_contact_heads is not None:
            return
        columns = self._contact_cols.data.shape[1]
        self._static_contact_heads = wp.full(self.num_bodies, -1, dtype=int, device=self.device)
        self._static_contact_links = wp.full(columns, -1, dtype=int, device=self.device)
        self._static_contact_keys = wp.empty(2 * columns, dtype=wp.int64, device=self.device)
        self._static_contact_values = wp.empty(2 * columns, dtype=int, device=self.device)

    def _set_contact_length_scale(self, length_scale: float) -> None:
        """Set the scene length units per metre used by the contact rows' metric constants."""
        if not math.isfinite(length_scale) or length_scale <= 0.0:
            raise ValueError(f"length_scale must be finite and positive, got {length_scale}")
        for name in ("_contact_container", "_contact_container_solve"):
            container = getattr(self, name, None)
            if container is not None:
                container.length_scale = float(length_scale)

    def _set_contact_friction(self, modes: np.ndarray, coefficients: np.ndarray) -> None:
        """Apply per-shape :class:`~newton.ShapeFrictionMode` and ``(mu_torsional, mu_rolling)`` [m].

        Columns get the mode array only when a shape is not ``SLIDING``, and the
        torsional and rolling friction arrays only when a shape enables a component
        whose coefficient is nonzero somewhere.
        """
        columns = getattr(self, "_contact_cols", None)
        if columns is None:
            return
        # Modes are fixed after construction; keep the array a captured graph holds.
        if np.any(modes != int(ShapeFrictionMode.SLIDING)) and columns.shape_friction_mode.shape[0] != len(modes):
            columns.shape_friction_mode = wp.array(modes, dtype=wp.int32, device=self.device)
        enabled_bits = int(np.bitwise_or.reduce(modes, initial=0))
        coefficients = coefficients * np.array(
            [bool(enabled_bits & FRICTION_TORSIONAL_BIT), bool(enabled_bits & FRICTION_ROLLING_BIT)], dtype=np.float32
        )
        enabled = bool(np.any(coefficients > 0.0))
        count = columns.data.shape[1] if enabled else 0
        columns.angular_friction = wp.zeros(count, dtype=wp.vec2f, device=self.device)
        columns.angular_impulse = wp.zeros(count, dtype=wp.vec3f, device=self.device)
        columns.shape_angular_friction = (
            wp.array(coefficients, dtype=wp.vec2f, device=self.device)
            if count
            else wp.empty(0, dtype=wp.vec2f, device=self.device)
        )

    def _enable_contact_surface_velocity(self) -> None:
        """Carry the target slips of conveyor contacts in the contact container.

        Call before the first step. Without them, every contact solve skips the
        surface-velocity terms.
        """
        cc = self._contact_container
        if self._ingest_scratch is not None:
            self._ingest_scratch.reserve_surface_velocity()
        if self.max_contact_columns > 0 and cc.surface_target.shape[0] == 0:
            cc.surface_target = wp.zeros(max(1, int(self.rigid_contact_max)), dtype=wp.vec3f, device=self.device)
            if (
                self.device.is_cuda
                and self.temporal_iterations
                and self._contact_container_solve is cc
                and self._singleworld_rigid_direct()
                and not self.mass_splitting_enabled
                and not self._contact_patch_enabled
            ):
                self._temporal_separation_bounds = wp.empty(self.rigid_contact_max, dtype=wp.vec4f, device=self.device)

    def _mass_splitting_average_overflow_into_bodies(self) -> None:
        """Finish a rigid overflow pass without writing unused copy slots."""
        launch_average_rigid_velocity_into_bodies(self._copy_state, self.bodies)

    def _mass_splitting_writeback(self, *, already_averaged: bool = False) -> None:
        """Write each body / particle's slot-0 velocity back to storage.

        Unless ``already_averaged`` is true, first merge divergent
        overflow-bucket slots with the mass-splitting average pass.
        Dispatchers pass ``already_averaged=True`` only when the
        immediately preceding operation was that same average pass. The
        writeback kernel still synchronizes slot 0 to velocity level, so
        single-slot position-level writes are preserved.
        """
        inv_dt = 1.0 / self.substep_dt
        if not already_averaged:
            self._mass_splitting_average_and_broadcast(inv_dt)
        launch_copy_state_into_rigids(
            self._copy_state,
            self.bodies,
            self._particles_or_sentinel(),
            num_bodies=self.num_bodies,
            inv_dt=inv_dt,
        )

    def _rebuild_mass_splitting_graph(self) -> None:
        """Per-step emit + build of the (body, partition_key) interaction
        graph used by the copy-state read/write helpers.

        Reads the partitioner's current CSR layout
        (``element_ids_by_color`` / ``color_starts`` /
        ``interaction_id_to_partition``) and writes
        :attr:`_copy_state`'s ``section_end`` / ``partition_list`` /
        ``highest_index_in_use`` arrays.

        Single-world only. Graph-capture safe.
        """
        if self._color_group_data is not None:
            data = self._color_group_data
            color_group_topology.build(
                data,
                self._elements,
                self._num_active_constraints,
                self.mass_splitting_color_group_size,
                self.device,
                rigid_only=True,
            )
            wp.launch(
                color_group_topology.emit_partition_pairs,
                self._constraint_capacity,
                [self._elements, self._num_active_constraints, data["row_partition"], self._interaction_graph_scratch],
                device=self.device,
            )
            build_interaction_graph(self._interaction_graph_scratch, self._copy_state)
            wp.launch(
                build_partition_slot_cache_kernel,
                self._constraint_capacity,
                [
                    data["ids"],
                    data["row_partition"],
                    self._num_active_constraints,
                    self._copy_state,
                    self.constraints,
                    self._contact_cols,
                    self._contact_offset,
                ],
                device=self.device,
            )
            return
        # The emit kernel atomically appends one entry per non-static
        # endpoint; the previous step's build call has already left
        # ``scratch.num_pairs`` at 0 so the launch picks up clean.
        wp.launch(
            record_all_interactions_kernel,
            dim=self._constraint_capacity,
            inputs=[
                self._elements,
                self._contact_cols.articulation_owner,
                wp.int32(self._contact_offset),
                self._partitioner.element_ids_by_color,
                self._partitioner.color_starts,
                self._num_active_constraints,
                self._partitioner.interaction_id_to_partition,
                wp.int32(int(self.max_colored_partitions)),
                wp.int32(int(self.mass_splitting_batch_size)),
                wp.int32(int(self._singleworld_overflow_only_mass_splitting)),
                self._interaction_graph_scratch,
            ],
            device=self.device,
        )
        # Sort + dedup + sections; writes back into self._copy_state.
        build_interaction_graph(self._interaction_graph_scratch, self._copy_state)
        # Per-cid slot / count cache for the iterate hot path. Reads
        # ``copy_state.section_end`` / ``partition_list`` (just stamped)
        # plus the partitioner's CSR; writes ``constraints.slot_cache``
        # and ``constraints.count_cache``. Constraint iterates then
        # bypass :func:`get_state_index` on the inner loop.
        build_constraint_slot_cache(
            self._partitioner.element_ids_by_color,
            self._partitioner.color_starts,
            self._num_active_constraints,
            self._copy_state,
            self.constraints,
            self._contact_cols,
            self._contact_offset,
            max_colored_partitions=int(self.max_colored_partitions),
            ms_batch_size=int(self.mass_splitting_batch_size),
        )

    def _rebuild_multiworld_mass_splitting_graph(self) -> None:
        """Build copy ownership from the capped per-world CSR schedule."""
        wp.launch(
            record_all_interactions_multiworld_kernel,
            dim=(self.num_worlds, 128),
            block_dim=128,
            inputs=[
                self._elements,
                self._contact_cols.articulation_owner,
                wp.int32(self._contact_offset),
                self._world_element_ids_by_color,
                self._world_csr_offsets,
                self._world_color_starts,
                self._world_num_colors,
                wp.int32(int(self.max_colored_partitions)),
                wp.int32(self.mass_splitting_batch_size),
                wp.int32(int(self._overflow_only_mass_splitting)),
                self._multiworld_row_partition,
                self._multiworld_row_batch_start,
                self._interaction_graph_scratch,
            ],
            device=self.device,
        )
        build_interaction_graph(self._interaction_graph_scratch, self._copy_state)
        wp.launch(
            build_partition_slot_cache_kernel,
            dim=self._constraint_capacity,
            inputs=[
                self._world_element_ids_by_color,
                self._multiworld_row_partition,
                self._num_active_constraints,
                self._copy_state,
                self.constraints,
                self._contact_cols,
                wp.int32(self._contact_offset),
            ],
            device=self.device,
        )

    def _allocate_partition(self, count: int) -> None:
        """Allocate the per-world coloring's tables for ``count`` worlds or row groups."""
        cap = self._constraint_capacity
        nw = self._partition_count = int(count)
        self._world_color_starts: wp.array2d[wp.int32] = wp.zeros(
            (nw, MAX_COLORS + 1), dtype=wp.int32, device=self.device
        )
        family_width = (int(GREEDY_MAX_COLORS) + 1) * int(_PER_WORLD_FAST_FAMILIES)
        self._world_color_family_starts: wp.array2d[wp.int32] = wp.zeros(
            (nw, family_width),
            dtype=wp.int32,
            device=self.device,
        )
        self._world_csr_offsets: wp.array[wp.int32] = wp.zeros(nw + 1, dtype=wp.int32, device=self.device)
        # Sized nw+1 so the inclusive scan output lands in world_csr_offsets.
        self._world_totals_shifted: wp.array[wp.int32] = wp.zeros(nw + 1, dtype=wp.int32, device=self.device)
        self._world_num_colors: wp.array[wp.int32] = wp.zeros(nw, dtype=wp.int32, device=self.device)
        # Per-world "a row impulse changed" flags of the last two biased sweeps; see _sweep_idle_inputs.
        self._sweep_world_changed: wp.array2d[wp.int32] = wp.ones(
            (2, max(nw, int(getattr(self, "num_worlds", 0)), 1)), dtype=wp.int32, device=self.device
        )
        self._sweep_dirty_none: wp.array[wp.int32] = wp.ones(1, dtype=wp.int32, device=self.device)
        self._sweep_changed: wp.array[wp.int32] = wp.ones(1, dtype=wp.int32, device=self.device)
        self._sweep_flags_none: wp.array[wp.int32] = wp.empty(0, dtype=wp.int32, device=self.device)
        self._per_world_element_count: wp.array[wp.int32] = wp.zeros(nw, dtype=wp.int32, device=self.device)
        self._per_world_element_offsets: wp.array[wp.int32] = wp.zeros(nw + 1, dtype=wp.int32, device=self.device)
        scan_count = max(cap, nw + 1) if self._conditional_world_coloring else 1
        scan_blocks = (scan_count + 255) // 256
        self._conditional_scan_scratch: wp.array[wp.int32] = wp.zeros(
            2 * scan_blocks, dtype=wp.int32, device=self.device
        )
        self._per_world_greedy_color_family_count: wp.array2d[wp.int32] = wp.zeros(
            (nw, family_width),
            dtype=wp.int32,
            device=self.device,
        )
        self._per_world_greedy_color_family_offsets: wp.array2d[wp.int32] = wp.zeros(
            (nw, family_width),
            dtype=wp.int32,
            device=self.device,
        )

    def _build_per_world_coloring(self, *, conditional_scan: bool = False, unconditional_finish: bool = False) -> None:
        """Build deterministic per-world streams and color each world.

        The CID stream is split into monotone world-id runs and stable-merged
        in original order. Worlds are disjoint after static-null-out.
        """
        cap = self._constraint_capacity

        self._per_world_element_count.zero_()
        self._world_totals_shifted.zero_()
        run_flags = self._per_world_run_scan[:cap]
        run_ids = self._per_world_run_scan[cap:]
        wp.launch(
            _count_and_mark_world_runs_kernel,
            dim=cap,
            inputs=[
                self._elements,
                self._num_active_constraints,
                self.bodies,
                self._particle_world_id,
                wp.int32(self.num_bodies),
                self._body_group,
            ],
            outputs=[self._per_world_element_count, self._world_totals_shifted, run_flags],
            device=self.device,
        )

        if conditional_scan:
            self._scan_inclusive_conditional(self._world_totals_shifted, self._per_world_element_offsets)
        else:
            wp.utils.array_scan(self._world_totals_shifted, self._per_world_element_offsets, inclusive=True)

        # Stable linear bucketing without a global radix sort. Split the CID
        # stream at every world-id decrease, then merge those monotone runs in
        # original order so each world receives the same stable CID sequence.
        if conditional_scan:
            self._scan_inclusive_conditional(run_flags, run_ids)
        else:
            wp.utils.array_scan(run_flags, run_ids, inclusive=True)
        if unconditional_finish or not self._reuse_rigid_coloring:
            self._finish_per_world_coloring()
        else:
            wp.capture_if(
                self._topology_rebuild,
                on_true=self._finish_per_world_coloring,
                on_false=None,
            )

    def _finish_per_world_coloring(self) -> None:
        """Merge deterministic world streams and color changed topology."""
        nw = self._partition_count
        cap = self._constraint_capacity
        run_flags = self._per_world_run_scan[:cap]
        run_ids = self._per_world_run_scan[cap:]
        run_starts = self._per_world_elements[cap:]
        num_runs = self._per_world_num_runs
        wp.launch(
            _scatter_monotone_world_run_starts_kernel,
            dim=cap,
            inputs=[self._num_active_constraints, run_flags, run_ids],
            outputs=[run_starts, num_runs],
            device=self.device,
        )
        wp.launch(
            _merge_monotone_world_runs_kernel,
            dim=nw,
            inputs=[
                self._elements,
                self.bodies,
                self._particle_world_id,
                wp.int32(self.num_bodies),
                self._body_group,
                wp.int32(nw),
                self._per_world_element_offsets,
                self._num_active_constraints,
                run_starts,
                num_runs,
            ],
            outputs=[self._per_world_elements],
            device=self.device,
        )

        # Per-world JP/greedy clears assigned flags for each active world.
        wp.copy(self._world_csr_offsets, self._per_world_element_offsets)
        if self._use_greedy_coloring:
            self._per_world_greedy_overflow.zero_()
            self._per_world_node_color_mask.zero_()
            wp.launch(
                get_per_world_greedy_coloring_kernel(
                    self._multi_world_scheduler != "block_world",
                    self.mass_splitting_enabled,
                    self.mass_splitting_enabled and nw >= 32,
                ),
                dim=nw * 32 if self.mass_splitting_enabled and nw >= 32 else nw,
                block_dim=32 if self.mass_splitting_enabled and nw >= 32 else 256,
                inputs=[
                    self._per_world_element_offsets,
                    self._per_world_element_count,
                    self._per_world_elements,
                    self._elements,
                    self._element_family,
                    self._per_world_node_color_mask,
                    int(self.max_colored_partitions) if self.mass_splitting_enabled else int(GREEDY_MAX_COLORS),
                ],
                outputs=[
                    self._per_world_assigned,
                    self._per_world_greedy_color_family_count,
                    self._per_world_greedy_color_family_offsets,
                    self._world_element_ids_by_color,
                    self._world_color_starts,
                    self._world_color_family_starts,
                    self._world_num_colors,
                    self._per_world_greedy_overflow,
                ],
                device=self.device,
            )
        else:
            # Round-equals-colour JP. Cost-biased priorities: contacts use
            # contact_count, joints stay at cost 0.
            wp.launch_tiled(
                _per_world_jp_coloring_kernel,
                dim=[nw],
                inputs=[
                    self._per_world_element_offsets,
                    self._per_world_element_count,
                    self._per_world_elements,
                    self._elements,
                    self._partitioner._adjacency_section_end_indices,
                    self._partitioner._vertex_to_adjacent_elements,
                    self._partitioner._packed_priorities,
                    int(MAX_COLORS),
                ],
                outputs=[
                    self._per_world_assigned,
                    self._world_element_ids_by_color,
                    self._world_color_starts,
                    self._world_num_colors,
                ],
                block_dim=_PER_WORLD_COLORING_BLOCK_DIM,
                device=self.device,
            )

    def _begin_reduced_substep(self) -> None:
        self._reduced_articulation.begin_substep(
            self.substep_dt,
            target_time=(self._current_substep_index + 1) * self.substep_dt,
            split_dynamics=True,
            compute_impulse_response=(
                self._reduced_contacts_active_this_step
                and self._reduced_articulation.contact_block_system.requires_impulse_response
            ),
            world=self,
        )

    def _integrate_forces_and_gravity(self) -> None:
        """Apply force/torque + gravity in one per-substep launch.

        Bodies and particles share the same substep-entry semantics:
        snapshot pose into ``*_prev_substep``, set ``access_mode``,
        apply gravity. The two launches are independent and can fuse
        in CUDA-graph capture.
        """
        force_dt = self.substep_dt
        temporal = getattr(self, "_temporal_velocity_sum", None) is not None
        if temporal:
            force_dt = self.substep_dt / self.solver_iterations
        if self._temporal_force_step:
            # Retain the substep-entry launch for pose/access-state snapshots.
            # External force impulse is applied once per outer collision step.
            force_dt = self.step_dt if self._current_substep_index == 0 else 0.0
        if self.num_bodies > 0 and self._has_maximal_dynamic_bodies:
            # Temporal bodies on joints with free axes receive the whole substep's forces now.
            jointed = self._temporal_jointed if temporal else None
            jointed_dt = force_dt * (self.solver_iterations - 1) if temporal else 0.0
            wp.launch(
                _phoenx_apply_forces_and_gravity_kernel,
                dim=self.num_bodies,
                inputs=[
                    self.bodies,
                    self.gravity,
                    wp.float32(force_dt),
                    jointed if jointed is not None else wp.empty(0, dtype=wp.int32, device=self.device),
                    wp.float32(jointed_dt if jointed is not None else 0.0),
                ],
                device=self.device,
            )
        if self.num_particles > 0 and self.particles is not None:
            wp.launch(
                cloth_predict_kernel,
                dim=self.num_particles,
                inputs=[self.particles, self._particle_world_id, self.gravity, wp.float32(self.substep_dt)],
                device=self.device,
            )

    def _recover_particle_velocities(self) -> None:
        """Substep exit: flip every particle to ``VELOCITY_LEVEL``,
        which finite-diffs the position delta into velocity."""
        if self.num_particles == 0 or self.particles is None:
            return
        wp.launch(
            cloth_recover_kernel,
            dim=self.num_particles,
            inputs=[self.particles, wp.float32(1.0 / self.substep_dt)],
            device=self.device,
        )

    def _warm_start_owned_contacts(self) -> None:
        """Apply prepared cached loads before the first equality projection.

        The following equality sweeps also refine the projected response of
        redundant mechanisms. Applying these loads after those sweeps changes
        their residual recovery and can let supported objects sink.
        """
        if not self._contact_input_active_this_step:
            return
        response = self._direct_contact_response
        schedule = self._direct_contact_schedule
        if response is not None and schedule is not None:
            response.compute(self._contact_container)
            # The biased sweep of this substep reuses this response.
            self._direct_contact_response_current = True
            schedule.warm_start(self.bodies, self._contact_container)
        response = self._maximal_contact_response
        schedule = self._maximal_contact_schedule
        projector = self._maximal_tree_projector
        if self._direct_tree_contacts and response is not None and schedule is not None and projector is not None:
            projector.factor_contact_response()
            response.compute_mobility()
            # The post-sweep refactor of this substep may skip unchanged trees.
            self._tree_response_factored = True
            wp.launch(
                warm_start_maximal_contact_runs_kernel,
                dim=projector.contact_launch_dim,
                block_dim=projector.block_dim,
                inputs=[
                    projector.data,
                    response.data,
                    self.bodies,
                    projector.dynamic_accumulated_impulse,
                    self._contact_cols,
                    self._contact_container,
                    schedule.columns,
                    schedule.section_end,
                    wp.int32(projector.contact_tree_width),
                ],
                device=self.device,
            )

    def _refresh_owned_relax_geometry(self, idt: wp.float32) -> None:
        """Refresh maximal constraint responses at the integrated configuration."""
        # The next substep reuses this substep's prepared rows: advance their
        # gaps by the motion just integrated.
        next_substep = self._current_substep_index + 1
        # Temporal contact substeps advance the gaps themselves.
        advance_gap = (
            not self._temporal_contacts_active()
            and self.prepare_refresh_stride > 1
            and next_substep < self.substeps
            and next_substep % self.prepare_refresh_stride != 0
        )
        # Rows that are solved again before the next prepare must keep both
        # bodies' impulses at one world point; with stale levers the pair of
        # impulses separates by the relative body motion and leaks angular
        # momentum.
        rebase_levers = (
            (self._active_velocity_iterations > 0 or advance_gap)
            and not self.num_particles
            and not self._contact_patch_enabled
        )
        # A fused reduced substep owns every contact row and gathers them again at the
        # integrated pose, which rewrites the levers, biases, and effective masses.
        reduced = self._reduced_articulation
        fused_rows = reduced is not None and reduced.fused_substep is not None
        if self._contact_input_active_this_step and (rebase_levers or advance_gap) and not fused_rows:
            # Color-packed rigid manifolds are short. A lane per column avoids
            # loading both bodies' state once for every mostly idle row lane;
            # other columns hold one to five rows, which four lanes cover.
            rows_per_column = 1 if self._colored_contact_headers else (4 if self.device.is_cuda else 1)
            column_stride = self._constraint_capacity if self._colored_contact_headers else self.max_contact_columns
            if self.device.is_cuda:
                # A bounded grid strides over live columns rather than visiting unused capacity.
                column_stride = min(column_stride, self.device.sm_count * 1024 // rows_per_column)
            wp.launch(
                rebase_ordinary_contact_relax_kernel,
                dim=(column_stride, rows_per_column),
                inputs=[
                    self._contact_cols_packed if self._colored_contact_headers else self._contact_cols,
                    self._contact_container_solve if self._colored_contact_rows else self._contact_container,
                    self._contact_container,
                    self.bodies,
                    self._num_active_constraints
                    if self._colored_contact_headers
                    else self._ingest_scratch.num_contact_columns,
                    wp.bool(self.mass_splitting_enabled),
                    self._contact_cols.articulation_owner,
                    self._partitioner.element_ids_by_color,
                    wp.int32(self._contact_offset),
                    wp.bool(self._colored_contact_headers),
                    wp.int32(rows_per_column),
                    wp.bool(rebase_levers),
                    wp.bool(advance_gap),
                    idt,
                    wp.int32(column_stride),
                ],
                device=self.device,
            )
        direct = getattr(self, "_direct_equality_system", None)
        if direct is None or not direct.enabled or self._active_velocity_iterations <= 0:
            return
        # Integration moves centers of mass and rotates inertia. Reusing the
        # biased solve's levers would apply paired impulses at different world
        # points and create angular momentum during velocity relaxation.
        direct.refresh_geometry(idt)
        overlap_factor = bool(
            self.mass_splitting_enabled
            and self._regular_pgs_active_this_step
            and self._combine_direct_prepare_projection
            and direct.supports_async_factor
            and not direct.has_bounded_drives
            and self._direct_contact_response is None
            and self._maximal_contact_response is None
        )
        if overlap_factor:
            direct.prepare_and_factor_async(idt)
            self._direct_factor_pending = True
        elif (
            # Only the relaxation solves read this factor unless the direct contact
            # response or the next substep reuses it, so those factor at once.
            self._direct_contact_response is None
            and not self._reuse_exact_relax_factor
            and hasattr(direct, "prepare_and_defer_factor")
        ):
            direct.prepare_and_defer_factor(idt)
            self._direct_factor_pending = False
        else:
            direct.prepare_and_factor(idt)
            self._direct_factor_pending = False
        if self._contact_input_active_this_step:
            for schedule in (self._direct_contact_schedule, self._maximal_contact_schedule):
                if schedule is not None and schedule.section_end.size > 0:
                    wp.launch(
                        rebase_owned_contact_levers_kernel,
                        dim=self.max_contact_columns,
                        inputs=[
                            self._contact_cols,
                            self._contact_container,
                            self.bodies,
                            schedule.columns,
                            schedule.section_end,
                        ],
                        device=self.device,
                    )
        if self._direct_contact_response is not None:
            self._wait_direct_factor()
            self._direct_contact_response.compute(self._contact_container)
        if self._direct_tree_contacts and self._maximal_tree_projector is not None:
            self._maximal_tree_projector.factor_contact_response()
            # The relax sweep keeps the biased call's effective masses and
            # contact-space coupling; the tree pass that applies its impulses
            # uses this refactor, its root mobility and the rebased levers.
            self._maximal_contact_response.compute_mobility(root_only=True)

    def _wait_direct_factor(self) -> None:
        """Wait once for an asynchronously prepared direct factor."""
        if not self._direct_factor_pending:
            return
        direct = getattr(self, "_direct_equality_system", None)
        if direct is not None:
            direct.wait_factor()
        self._direct_factor_pending = False

    def _temporal_owned_contacts(self) -> bool:
        """Whether temporal sweeps solve the contacts that exact mechanisms own.

        Each temporal sweep is a contact substep: its rows and impulses describe
        ``dt / solver_iterations``. Owned contacts then take one sweep each, at that
        step, instead of all their sweeps over the whole substep after the others.
        Sweeps on split copies leave body velocities stale, so their owned contacts
        keep the substep schedule.
        """
        return (
            self._temporal_contacts_active()
            and self._direct_contact_response is not None
            and self._direct_contact_schedule is not None
            and (not self.mass_splitting_enabled or self._singleworld_overflow_only_mass_splitting)
        )

    def _reapply_owned_contact_impulses(self) -> None:
        """Enter a temporal sweep with the owned contacts' impulses of the previous one."""
        self._direct_contact_schedule.warm_start(self.bodies, self._contact_container)

    def _refresh_direct_contact_response(self, use_bias: bool) -> None:
        """Recompute the direct contact mobility and, for biased sweeps, the joint bias velocity.

        Both follow the factor and the substep's poses only, not velocities. The
        direct system also calls this after a bound change refactors it, so the
        contact solves always see the current motor response.
        """
        response = self._direct_contact_response
        if not self._contact_input_active_this_step or response is None or self._direct_contact_schedule is None:
            return
        response.compute(self._contact_container)
        if use_bias and response.direct is not None:
            response.direct.compute_bias_velocity()

    def _solve_direct_contacts(
        self,
        *,
        use_bias: bool,
        refresh_mobility: bool,
        iterations: int | None = None,
        inverse_dt: float | None = None,
    ) -> None:
        """Run deterministic contact sweeps through the direct equality mobility.

        ``iterations`` and ``inverse_dt`` default to the substep's sweep counts and
        step; a temporal sweep passes one sweep and its own step.
        """
        response = self._direct_contact_response
        schedule = self._direct_contact_schedule
        if not self._contact_input_active_this_step or response is None or schedule is None:
            return
        direct = response.direct

        if refresh_mobility and not self._direct_contact_response_current:
            self._refresh_direct_contact_response(use_bias)
        elif refresh_mobility and use_bias and direct is not None:
            # The owned warm start computed this substep's mobility.
            direct.compute_bias_velocity()
        self._direct_contact_response_current = False
        if iterations is None:
            iterations = self.solver_iterations if use_bias else self._active_velocity_iterations
        if inverse_dt is None:
            inverse_dt = 1.0 / self.substep_dt
        if iterations <= 0:
            return

        def sweep() -> None:
            # Contacts answer the joints' velocity, not their positional recovery.
            schedule.solve(
                self.bodies,
                self._contact_container,
                inverse_dt,
                self.sor_boost,
                iterations=iterations,
                use_bias=use_bias,
                bias_velocity=direct.bias_velocity if use_bias and direct is not None else None,
            )

        sweep()
        system = self._direct_equality_system
        if use_bias and direct is not None and system.has_bounded_drives:
            # Owned contacts load their mechanisms only here, so test the motor
            # caps of all joints against that load. A cap that changes removes or
            # adds motor impulse the contacts already answered: sweep them again
            # against the corrected motor before the substep integrates.
            system.resolve_bounded_drives(1.0 / self.substep_dt, use_bias=True, after_change=sweep)

    def _solve_maximal_articulated_contacts(
        self, *, use_bias: bool, refresh_mobility: bool, skip_unchanged: bool = False
    ) -> None:
        """Run one exact articulation-response contact correction sweep.

        ``skip_unchanged`` refreshes the mobility only of the trees that
        ``factor_contact_response(skip_unchanged=True)`` refactored.
        """
        response = self._maximal_contact_response
        schedule = self._maximal_contact_schedule
        projector = self._maximal_tree_projector
        if response is None or schedule is None or projector is None:
            return
        if refresh_mobility:
            response.compute_mobility(skip_unchanged=skip_unchanged)
        if refresh_mobility and not self._direct_tree_contacts:
            # With direct tree contacts the prepare pass below writes the
            # effective masses of the trees it rebuilds.
            wp.launch(
                refresh_maximal_contact_mobility_kernel,
                dim=projector.contact_launch_dim,
                block_dim=projector.block_dim,
                inputs=[
                    projector.data,
                    response.data,
                    self.bodies,
                    self._contact_cols,
                    self._contact_container,
                    schedule.columns,
                    schedule.section_end,
                    schedule.mobility,
                    wp.int32(projector.contact_tree_width),
                ],
                device=self.device,
            )
        if use_bias and refresh_mobility and not self._direct_tree_contacts:
            wp.launch(
                warm_start_maximal_contact_runs_kernel,
                dim=projector.contact_launch_dim,
                block_dim=projector.block_dim,
                inputs=[
                    projector.data,
                    response.data,
                    self.bodies,
                    projector.dynamic_accumulated_impulse,
                    self._contact_cols,
                    self._contact_container,
                    schedule.columns,
                    schedule.section_end,
                    wp.int32(projector.contact_tree_width),
                ],
                device=self.device,
            )
        iterations = (
            (self.solver_iterations if use_bias else self._active_velocity_iterations)
            if self._direct_tree_contacts
            else 1
        )
        direct = getattr(self, "_direct_equality_system", None)
        split_bias = use_bias and iterations > 0 and direct is not None and direct.enabled
        if split_bias:
            direct.compute_bias_velocity()
            direct.apply_bias_velocity(-1.0)
        # Trees marked by a mobility update or schedule rebuild (both happen before
        # this call) refresh their contact-space point table and Delassus block.
        wp.launch(
            prepare_maximal_contact_space_kernel,
            dim=projector.contact_launch_dim,
            block_dim=projector.block_dim,
            inputs=[
                projector.data,
                response.data,
                self.bodies,
                self._contact_cols,
                self._contact_container,
                schedule.columns,
                schedule.section_end,
                schedule.delassus,
                schedule.delassus_pairs,
                schedule.point_table,
                schedule.mobility,
                wp.bool(refresh_mobility and self._direct_tree_contacts),
                wp.int32(projector.contact_tree_width),
            ],
            device=self.device,
        )
        # The point loop runs on one warp per tree, two trees per block.
        wp.launch(
            iterate_maximal_contact_space_kernel,
            dim=projector.articulation_count * CONTACT_SPACE_SWEEP_WIDTH,
            block_dim=projector.block_dim,
            inputs=[
                projector.data,
                response.data,
                self.bodies,
                projector.dynamic_accumulated_impulse,
                self._contact_cols,
                self._contact_container,
                wp.float32(1.0 / self.substep_dt),
                wp.float32(self.sor_boost),
                schedule.mobility,
                schedule.delassus,
                schedule.point_table,
                schedule.slot_wrench,
                wp.bool(use_bias),
                wp.int32(iterations),
                wp.int32(CONTACT_SPACE_SWEEP_WIDTH),
            ],
            device=self.device,
        )
        wp.launch(
            apply_maximal_contact_space_kernel,
            dim=projector.contact_launch_dim,
            block_dim=projector.block_dim,
            inputs=[
                projector.data,
                response.data,
                self.bodies,
                projector.dynamic_accumulated_impulse,
                schedule.point_table,
                schedule.slot_wrench,
                wp.int32(projector.contact_tree_width),
            ],
            device=self.device,
        )
        if iterations > 0:
            wp.launch(
                iterate_maximal_contact_runs_kernel,
                dim=projector.contact_launch_dim,
                block_dim=projector.block_dim,
                inputs=[
                    projector.data,
                    response.data,
                    self.bodies,
                    projector.dynamic_accumulated_impulse,
                    self._contact_cols,
                    self._contact_container,
                    wp.float32(1.0 / self.substep_dt),
                    wp.float32(self.sor_boost),
                    schedule.columns,
                    schedule.section_end,
                    schedule.mobility,
                    schedule.point_table,
                    wp.bool(use_bias),
                    wp.int32(iterations),
                    wp.int32(projector.contact_tree_width),
                ],
                device=self.device,
            )
        if split_bias:
            direct.apply_bias_velocity(1.0)

    def _prepare_multi_world_contacts(self, idt: wp.float32) -> bool:
        """Prepare contact geometry in parallel when enabled; return whether the fused kernel reuses it."""
        if not self._refresh_prepare_this_substep():
            return True
        if not self.parallel_contact_prepare:
            return False
        self._launch_parallel_contact_prepare(
            idt, self._contact_container, False, self._dispatch_specialization_flags()["has_soft_contact_pd"]
        )
        return True

    def _solve_main(self, *, num_iterations: int | None = None, solve_direct: bool = True) -> None:
        """Run the fused multi-world prepare and biased iterate phase."""
        if self._constraint_capacity == 0:
            return
        idt = wp.float32(1.0 / self.substep_dt)
        contact_views = self._active_contact_views()
        cached_prepare = self._prepare_multi_world_contacts(idt)
        for fixed_tpw in self._fast_tail_auto_fixed_choices():
            kernel = get_fast_tail_kernel(
                kind="prepare_plus_iterate",
                **self._fast_tail_kernel_flags(fixed_tpw, cached_prepare=cached_prepare),
            )
            wp.launch(
                kernel,
                dim=self._fast_tail_launch_dim_for(fixed_tpw if fixed_tpw > 0 else self._tpw_launch_bound),
                block_dim=self._fast_tail_block_dim(),
                inputs=[
                    self.constraints,
                    self._contact_cols,
                    self.bodies,
                    self._particles_or_sentinel(),
                    idt,
                    wp.float32(self.sor_boost),
                    self._world_element_ids_by_color,
                    self._world_color_starts,
                    self._world_color_family_starts,
                    self._world_csr_offsets,
                    self._world_num_colors,
                    self._contact_container,
                    contact_views,
                    wp.int32(self.solver_iterations if num_iterations is None else num_iterations),
                    wp.int32(self.num_worlds),
                    wp.int32(self.num_joints),
                    self._joint_pgs_enabled,
                    wp.int32(self.num_cloth_triangles),
                    wp.int32(self.num_cloth_bending),
                    wp.int32(self.num_soft_tetrahedra),
                    wp.int32(self.num_soft_hexahedra),
                    wp.int32(self.num_bodies),
                    self._tpw_choice,
                    self._copy_state,
                ],
                device=self.device,
            )
        self._solve_direct_after_sweeps(solve_direct, use_bias=True)

    def _iterate_main(self, iteration: int, *, sweep: int | None = None) -> None:
        """Run one biased multi-world inequality sweep; ``sweep`` as in :meth:`_iterate_main_block_world`."""
        if self._constraint_capacity == 0:
            return
        idt = wp.float32(1.0 / self.substep_dt)
        contact_views = self._active_contact_views()
        self._sweep_idle_begin(sweep)
        for fixed_tpw in self._fast_tail_auto_fixed_choices():
            kernel = get_fast_tail_kernel(
                kind="iterate",
                **self._fast_tail_kernel_flags(fixed_tpw),
            )
            self._launch_fast_iter(
                kernel,
                1,
                idt,
                contact_views,
                launch_tpw_bound=fixed_tpw if fixed_tpw > 0 else self._tpw_launch_bound,
                iteration_offset=iteration,
                sweep=sweep,
            )
        self._sweep_idle_done(sweep)

    def _relax_velocities(
        self,
        *,
        num_iterations: int | None = None,
        solve_direct: bool = True,
        iteration_offset: int = 0,
    ) -> None:
        """Run the fused multi-world bias-off iterate phase."""
        if self._constraint_capacity == 0 or self._active_velocity_iterations <= 0:
            return
        idt = wp.float32(1.0 / self.substep_dt)
        contact_views = self._active_contact_views()
        for fixed_tpw in self._fast_tail_auto_fixed_choices():
            kernel = get_fast_tail_kernel(
                kind="relax",
                **self._fast_tail_kernel_flags(fixed_tpw),
            )
            self._launch_fast_iter(
                kernel,
                self._active_velocity_iterations if num_iterations is None else num_iterations,
                idt,
                contact_views,
                launch_tpw_bound=fixed_tpw if fixed_tpw > 0 else self._tpw_launch_bound,
                iteration_offset=iteration_offset,
            )
        self._solve_direct_after_sweeps(solve_direct, use_bias=False)

    def _solve_direct_after_sweeps(self, solve_direct: bool, *, use_bias: bool) -> None:
        """Project the direct equality system after a multi-world sweep phase when requested."""
        direct = getattr(self, "_direct_equality_system", None)
        if solve_direct and direct is not None and direct.enabled:
            direct.solve(use_bias=use_bias)

    def _parse_multi_world_scheduler_policy(self, policy: str) -> tuple[str, int]:
        """Normalize a construction-time multi-world scheduler policy."""
        normalized = str(policy).strip().lower().replace("-", "_")
        if normalized in ("auto", "fast_tail", "one_world"):
            return normalized, 128
        if normalized == "fasttail":
            return "fast_tail", 128
        if normalized == "block_world":
            return "block_world", 128

        prefix = "block_world_"
        if normalized.startswith(prefix):
            block_dim = self._validate_block_world_dim(int(normalized[len(prefix) :]))
            return "block_world", block_dim

        raise ValueError(
            "multi_world_scheduler must be 'auto', 'fast_tail', 'one_world', 'block_world', "
            "'block_world_32', 'block_world_64', or 'block_world_128' "
            f"(got {policy!r})"
        )

    def _auto_multi_world_scheduler(self) -> tuple[str, int]:
        """Choose a fixed scheduler from construction-time topology."""
        sm_count = max(1, int(getattr(self.device, "sm_count", 1)))
        if self._contact_patch_enabled and self.num_worlds < 32 * sm_count:
            return "fast_tail", 128
        return _choose_multi_world_scheduler(
            block_world_supported=self._block_world_supported(),
            num_worlds=self.num_worlds,
            num_joints=self.num_joints,
            max_contact_columns=self.max_contact_columns,
        )

    def _configure_multi_world_scheduler(self, policy: str) -> None:
        """Resolve the multi-world scheduler once before any graph capture."""
        kind, block_dim = self._parse_multi_world_scheduler_policy(policy)
        if getattr(self, "_partition_count", self.num_worlds) != self.num_worlds:
            # Rows were grouped by island for another policy.
            self._allocate_partition(self.num_worlds)
            self._body_group = wp.empty(0, dtype=wp.int32, device=self.device)
        if self.device.is_cpu:
            kind = "fast_tail"
        elif kind == "auto":
            kind, block_dim = self._auto_multi_world_scheduler()
        elif kind == "one_world":
            # Give each world a full block. The solver selects this policy for a single
            # scene, whose storage may also include the global-world slot.
            wide = self._block_world_supported() and not self._contact_patch_enabled
            kind = "block_world" if wide else "fast_tail"
            if wide and getattr(self, "_island_builder", None) is not None:
                self._group_rows_by_island()
        elif kind == "block_world" and not self._block_world_supported():
            raise NotImplementedError("block-world scheduler currently supports rigid multi-world scenes only")

        self._multi_world_scheduler_policy = str(policy)
        self._multi_world_scheduler = kind
        self._multi_world_block_dim = self._validate_block_world_dim(block_dim)

    def _group_rows_by_island(self) -> None:
        """Spread one world's islands over several solver blocks.

        Rows of different islands share no body that moves, so they need no common order.
        One block walks its colors at the pace of its slowest lane and reads every row
        from memory that many blocks' rows have pushed out of its cache; a block per
        island, as far as the groups go, sweeps its few rows on its own. Each island keeps
        the colors and the order it had.
        """
        # Two blocks per multiprocessor can hide each other's color-barrier stalls.
        groups = max(_ISLAND_ROW_GROUPS, 2 * self.device.sm_count if self.device.is_cuda else 0)
        self._allocate_partition(groups)
        self._body_group = wp.full(self.num_bodies, -1, dtype=wp.int32, device=self.device)

    def _block_world_supported(self) -> bool:
        """Return whether the private block-world scheduler can run this scene."""
        return bool(
            self.step_layout != "single_world"
            and not self.mass_splitting_enabled
            and self.num_particles == 0
            and self.num_cloth_triangles == 0
            and self.num_cloth_bending == 0
            and self.num_soft_tetrahedra == 0
            and self.num_soft_hexahedra == 0
            and self._contact_offset == self.num_joints
        )

    def _block_world_launch_dim(self, block_dim: int) -> int:
        """Launch one physical block per world for the block-world scheduler."""
        return max(1, int(self._partition_count) * int(block_dim))

    def _validate_block_world_dim(self, block_dim: int) -> int:
        block_dim = int(block_dim)
        if block_dim not in (32, 64, 128):
            raise ValueError(f"block_world block_dim must be one of (32, 64, 128), got {block_dim}")
        return block_dim

    def _block_world_dim(self, block_dim: int | None) -> int:
        """Check that the block-world scheduler can run this scene and resolve its block size."""
        if not self._block_world_supported():
            raise NotImplementedError("block-world scheduler currently supports rigid multi-world scenes only")
        return self._validate_block_world_dim(self._multi_world_block_dim if block_dim is None else block_dim)

    def _solve_main_block_world(
        self,
        block_dim: int | None = None,
        *,
        num_iterations: int | None = None,
        solve_direct: bool = True,
    ) -> None:
        """Run the block-world prepare and biased iterate phase."""
        if self._constraint_capacity == 0:
            return
        block_dim = self._block_world_dim(block_dim)
        contact_views = self._active_contact_views()
        cached_prepare = self._prepare_multi_world_contacts(wp.float32(1.0 / self.substep_dt))
        kernel = get_block_world_kernel(
            kind="prepare_plus_iterate",
            **self._block_world_kernel_flags(
                block_dim,
                cached_prepare=cached_prepare,
            ),
        )
        wp.launch(
            kernel,
            dim=self._block_world_launch_dim(block_dim),
            block_dim=block_dim,
            inputs=[
                self.constraints,
                self._contact_cols,
                self.bodies,
                self._particles_or_sentinel(),
                wp.float32(1.0 / self.substep_dt),
                wp.float32(self.sor_boost),
                self._world_element_ids_by_color,
                self._world_color_starts,
                self._world_csr_offsets,
                self._world_num_colors,
                self._contact_container,
                contact_views,
                wp.int32(self.solver_iterations if num_iterations is None else num_iterations),
                wp.int32(self._partition_count),
                wp.int32(self.num_joints),
                self._joint_pgs_enabled,
                wp.int32(self.num_bodies),
                self._copy_state,
            ],
            device=self.device,
        )
        self._solve_direct_after_sweeps(solve_direct, use_bias=True)

    def _iterate_main_block_world(
        self, iteration: int, block_dim: int | None = None, *, sweep: int | None = None
    ) -> None:
        """Run one biased inequality sweep with one block per world.

        ``sweep`` numbers the sweeps of a substep that alternate with exact
        mechanism projections; see :meth:`_sweep_idle_inputs`.
        """
        if self._constraint_capacity == 0:
            return
        block_dim = self._block_world_dim(block_dim)
        self._sweep_idle_begin(sweep)
        self._launch_block_world_iter("iterate", block_dim, 1, iteration, sweep)
        self._sweep_idle_done(sweep)

    def _relax_velocities_block_world(
        self,
        block_dim: int | None = None,
        *,
        num_iterations: int | None = None,
        solve_direct: bool = True,
        iteration_offset: int = 0,
    ) -> None:
        """Run the block-world bias-off iterate phase."""
        if self._constraint_capacity == 0 or self._active_velocity_iterations <= 0:
            return
        block_dim = self._block_world_dim(block_dim)
        num_iterations = self._active_velocity_iterations if num_iterations is None else num_iterations
        self._launch_block_world_iter("relax", block_dim, num_iterations, iteration_offset, None)
        self._solve_direct_after_sweeps(solve_direct, use_bias=False)

    def _launch_block_world_iter(
        self, kind: str, block_dim: int, num_iterations: int, iteration_offset: int, sweep: int | None
    ) -> None:
        """Launch a block-world iterate or relax kernel running ``num_iterations`` sweeps."""
        kernel = get_block_world_kernel(kind=kind, **self._block_world_kernel_flags(block_dim))
        wp.launch(
            kernel,
            dim=self._block_world_launch_dim(block_dim),
            block_dim=block_dim,
            inputs=[
                self.constraints,
                self._contact_cols,
                self.bodies,
                self._particles_or_sentinel(),
                wp.int32(self.num_bodies),
                wp.float32(1.0 / self.substep_dt),
                wp.float32(self.sor_boost),
                self._world_element_ids_by_color,
                self._world_color_starts,
                self._world_csr_offsets,
                self._world_num_colors,
                self._contact_container,
                self._active_contact_views(),
                wp.int32(num_iterations),
                wp.int32(iteration_offset),
                wp.int32(self._partition_count),
                wp.int32(self.num_joints),
                self._joint_pgs_enabled,
                self._copy_state,
                *self._sweep_idle_inputs(sweep),
            ],
            device=self.device,
        )

    # Single-world dispatch over the global colour CSR.

    def _singleworld_sweep_inputs(
        self, idt: wp.float32, contact_container: ContactContainer | None, thresholds: list
    ) -> list:
        """Inputs shared by the single-world head, tail, and one-launch sweeps.

        ``thresholds`` are the launch-specific thread-count and fuse-threshold
        arguments that sit between the body count and the copy state.
        """
        if contact_container is None:
            contact_container = self._contact_container
        return [
            self.constraints,
            self._contact_cols_packed if self._colored_contact_headers else self._contact_cols,
            self.bodies,
            self._particles_or_sentinel(),
            idt,
            wp.float32(self.sor_boost),
            self._partitioner.element_ids_by_color,
            self._partitioner.color_starts,
            self._partitioner.color_family_starts,
            (
                self._partitioner.color_singleton_end
                if self._colored_singleton_contact_lanes
                else self._partitioner.color_starts
            ),
            self._partitioner.num_colors,
            self._partitioner.color_cursor,
            contact_container,
            self._active_contact_views(),
            wp.int32(self.num_joints),
            self._joint_pgs_enabled,
            wp.int32(self.num_cloth_triangles),
            wp.int32(self.num_cloth_bending),
            wp.int32(self.num_soft_tetrahedra),
            wp.int32(self.num_soft_hexahedra),
            wp.int32(self.num_bodies),
            *thresholds,
            self._copy_state,
            wp.int32(-1 if self.max_colored_partitions is None else int(self.max_colored_partitions)),
            wp.int32(int(self.mass_splitting_batch_size)),
            self._partitioner.sweep_direction,
        ]

    def _launch_singleworld_head(
        self,
        kernel: wp.Kernel,
        idt: wp.float32,
        fuse_threshold: wp.int32,
        contact_container: ContactContainer | None = None,
        fixed_step_idx: int = 0,
    ) -> None:
        """Launch the persistent-grid kernel for the colour of sweep step ``fixed_step_idx``."""
        thresholds = [wp.int32(self._singleworld_total_threads), fuse_threshold]
        wp.launch(
            kernel,
            dim=self._singleworld_total_threads,
            inputs=[
                *self._singleworld_sweep_inputs(idt, contact_container, thresholds),
                wp.int32(fixed_step_idx),
            ],
            block_dim=_SINGLEWORLD_BLOCK_DIM,
            device=self.device,
        )

    def _capture_singleworld_tail_sweep(self, kernel: wp.Kernel, **kw) -> None:
        """Drain small colours from the cursor in one block via wp.launch_tiled,
        stopping at the first colour above ``fuse_threshold``."""
        idt = kw.get("idt", wp.float32(0.0))
        contact_container = kw.get("contact_container", self._contact_container)
        wp.launch_tiled(
            kernel,
            dim=[1],
            inputs=self._singleworld_sweep_inputs(idt, contact_container, [wp.int32(self._fuse_threshold)]),
            block_dim=self._fuse_tail_block_dim,
            device=self.device,
        )

    def _color_group_sweep(
        self,
        head_kernel: wp.Kernel,
        idt: wp.float32,
        contact_container: ContactContainer | None = None,
        *,
        joint_only: bool = False,
        reverse_colors: bool = False,
    ) -> None:
        """Sweep independent mass copies, keeping colors within each copy ordered."""
        heads = self._singleworld_kernels()[::2]
        phase = ("prepare", "iterate", "relax")[heads.index(head_kernel)]
        self._static_contact_phase = phase
        if joint_only and self._temporal_contact_state is None:
            self._static_contact_phase = "none"
        cc = self._contact_container if contact_container is None else contact_container
        soft_pd = bool(self._dispatch_specialization_flags()["has_soft_contact_pd"])
        if phase == "prepare" and self._temporal_contact_state is not None:
            if soft_pd:
                raise ValueError("Temporal rigid contacts do not support soft contact PD rows")
            if self.max_contact_columns:
                state = self._temporal_contact_state
                active = self._ingest_scratch.num_contact_columns
                wp.launch(
                    geometry,
                    (self.max_contact_columns, 128),
                    [self._contact_cols, state, active, self.bodies, cc, self._active_contact_views(), idt],
                    device=self.device,
                )
                if self.device.is_cuda and self._temporal_shared_partition:
                    wp.launch(
                        partition_groups,
                        (64, 128),
                        [self._contact_cols, state, active],
                        block_dim=128,
                        device=self.device,
                    )
                wp.launch(
                    patches,
                    self.max_contact_columns,
                    [self._contact_cols, state, active, self.bodies, cc],
                    device=self.device,
                )
                if state.prepared_friction:
                    wp.launch(
                        friction_geometry,
                        (state.patch_column.shape[0], 2),
                        [self._contact_cols, state, self.bodies],
                        device=self.device,
                    )
            phase = "cached_prepare"
        elif phase == "prepare" and self.parallel_contact_prepare:
            self._launch_parallel_contact_prepare(idt, cc, True, soft_pd)
            phase = "cached_prepare"
        cooperative_joints = use_cooperative_joint_rhs(
            phase=phase,
            is_cuda=self.device.is_cuda,
            has_bilateral_blocks=bool(self.constraints.bilateral.enabled),
        )
        joint_row_capacity = int(self.constraints.bilateral.row_capacity) or 6
        block_dim = get_color_group_block_dim(cooperative_joints, joint_row_capacity)
        block_count = COLOR_GROUP_SWEEP_BLOCK_COUNT
        if self._temporal_contact_state is None and self.mass_splitting_color_group_size == 1:
            # Single-color copy partitions have no inter-color dependencies.
            # Give their independent rows enough blocks to occupy the device.
            block_count = max(block_count, 4 * self.device.sm_count)
        data = self._color_group_data
        inputs = [
            self.constraints,
            self._contact_cols,
            self.bodies,
            self._particles_or_sentinel(),
            cc,
            self._active_contact_views(),
            self._copy_state,
            self.num_joints,
            self._joint_pgs_enabled,
            self.num_bodies,
            idt,
            data["ids"],
            data["starts"],
            data["num_colors"],
            self.mass_splitting_color_group_size,
        ]
        if self._temporal_contact_state is None:
            kernel = get_color_group_sweep_kernel(
                phase,
                soft_pd,
                block_count,
                cooperative_joints=cooperative_joints,
                joint_row_capacity=joint_row_capacity,
                temporal_springs=self._temporal_joint_springs,
                joint_only=joint_only,
                reverse_colors=reverse_colors,
            )
        else:
            if soft_pd:
                raise ValueError("Temporal rigid contacts do not support soft contact PD rows")
            kernel = get_sweep_kernel(
                phase,
                cooperative_joints=cooperative_joints,
                joint_row_capacity=joint_row_capacity,
                temporal_springs=self._temporal_joint_springs,
                record_wrenches=bool(self._temporal_contact_state.record_wrenches),
                world_count=self._temporal_sweep_worlds,
            )
            inputs.append(self._temporal_contact_state)
        wp.launch(
            kernel,
            (block_count * self._temporal_sweep_worlds, block_dim),
            inputs,
            block_dim=block_dim,
            device=self.device,
        )

    def _launch_parallel_contact_prepare(
        self, idt: wp.float32, cc: ContactContainer, mass_splitting: bool, soft_pd: bool
    ) -> None:
        if not self.max_contact_columns:
            return
        # Most columns hold a few rows; wider lane groups would idle while their
        # warps walk the column loop.
        row_lanes = 8
        # The active column count lives on the device. Bound the captured grid
        # and stride over active columns instead of launching for full capacity.
        column_stride = min(self.max_contact_columns, self.device.sm_count * 1024 // row_lanes)
        wp.launch(
            _get_parallel_contact_prepare_kernel(mass_splitting, soft_pd),
            dim=(column_stride, row_lanes),
            inputs=[
                self._contact_cols,
                self._ingest_scratch.num_contact_columns,
                self.bodies,
                self._particles_or_sentinel(),
                wp.int32(self.num_bodies),
                idt,
                cc,
                self._active_contact_views(),
                self._copy_state,
                wp.int32(column_stride),
                wp.int32(row_lanes),
            ],
            device=self.device,
        )

    def _singleworld_head_plus_tail_sweep(
        self,
        head_kernel: wp.Kernel,
        tail_kernel: wp.Kernel,
        idt: wp.float32,
        contact_container: ContactContainer | None = None,
        *,
        reverse_colors: bool = False,
        structural_projection: bool = False,
        island_schedule: IslandIterationSchedule | None = None,
        iteration: int = 0,
    ) -> None:
        """Run one colour sweep from the partitioner's cursor.

        On CUDA the sweep is one co-resident launch: every block solves the
        large colours (more than ``fuse_threshold`` work units), a grid barrier
        separates colours, and block 0 solves the small ones with
        ``__syncthreads``. The iterate head is compiled with fast math and the
        fused tail is not, so that phase runs the leading small colours, the
        large ones up to the next small colour, and the trailing small ones in
        three launches; only small colours between large ones enter the
        guarded loop. On CPU, launch threads run serially, so each colour gets
        its own launch. With an island schedule, independent components run in
        separate blocks across both large and small colors, and islands with
        fewer than ``iteration + 1`` requested sweeps skip the sweep.
        """
        heads = self._singleworld_kernels()[::2]
        if head_kernel in heads:
            self._static_contact_phase = ("prepare", "iterate", "relax")[heads.index(head_kernel)]

        if self._color_group_data is not None and not structural_projection:
            self._color_group_sweep(head_kernel, idt, contact_container, reverse_colors=reverse_colors)
            return

        if self.parallel_contact_prepare and head_kernel is self._singleworld_kernels()[0]:
            cc = self._contact_container if contact_container is None else contact_container
            self._launch_parallel_contact_prepare(
                idt, cc, self.mass_splitting_enabled, self._dispatch_specialization_flags()["has_soft_contact_pd"]
            )
            head_kernel, tail_kernel = self._singleworld_cached_prepare_kernels()

        if not self.device.is_cuda:
            num_colors = int(self._partitioner.num_colors.numpy()[0])
            cursor = int(self._partitioner.color_cursor.numpy()[0])
            for step in range(num_colors - cursor, num_colors):
                self._launch_singleworld_head(head_kernel, idt, wp.int32(-1), contact_container, step)
            return

        if island_schedule is not None:
            # Each island's block walks all of its colors in order, so the head
            # handles small colors too and no device-wide boundary separates them.
            island_schedule.iterate(self, head_kernel, idt, iteration)
            return
        kernel, drain_tail = get_singleworld_one_launch_kernel(head_kernel, tail_kernel)
        if drain_tail:
            self._launch_one_launch_sweep(kernel, idt, contact_container)
            return

        def _tail() -> None:
            self._capture_singleworld_tail_sweep(kernel=tail_kernel, idt=idt, contact_container=contact_container)

        def _round() -> None:
            self._launch_one_launch_sweep(kernel, idt, contact_container)
            _tail()

        _tail()
        _round()
        wp.capture_while(self._partitioner.color_cursor, _round)

    def _one_launch_grid_blocks(self, kernel: wp.Kernel) -> int:
        """Blocks of the one-launch sweep; all of them must be co-resident.

        The grid barrier needs every block resident at once (Warp has no
        cooperative launch). One block of ``ONE_LAUNCH_BLOCK_DIM`` = 256
        threads always fits an SM by itself: 255 registers x 256 threads is
        below the 64K register file, and the kernel uses 2 KB of static
        shared memory.
        So ``sm_count`` blocks are co-resident on an otherwise idle GPU. Work
        from other streams (OptiX) only delays block placement: those kernels
        terminate without waiting on this one, so every block of the sweep is
        eventually resident while the placed blocks spin. More than one block
        per SM is used only when the head grid has more warps than one block
        per SM provides and the kernel's registers allow it, capped to keep a
        margin of one block per SM below the register limit.
        """
        blocks = self._one_launch_blocks.get(kernel)
        if blocks is not None:
            return blocks
        block_dim = ONE_LAUNCH_BLOCK_DIM
        virtual_warps = max(1, self._singleworld_total_threads // 32)
        sm_count = max(1, int(self.device.sm_count))
        per_sm = 1
        needed = -(-virtual_warps // (sm_count * (block_dim // 32)))
        if needed > 1:
            try:
                regs = int(wp.get_cuda_kernel_properties(kernel, self.device, block_dim=block_dim)["register_count"])
            except Exception:
                regs = 255
            regs_per_block = (-(-max(regs, 1) // 8) * 8) * block_dim
            fit = min(65536 // regs_per_block, 1024 // block_dim)
            per_sm = max(1, min(needed, fit - 1))
        blocks = max(1, min(virtual_warps, sm_count * per_sm))
        self._one_launch_blocks[kernel] = blocks
        return blocks

    def _launch_one_launch_sweep(
        self, kernel: wp.Kernel, idt: wp.float32, contact_container: ContactContainer | None = None
    ) -> None:
        """Launch the one-launch sweep from the partitioner's colour cursor."""
        blocks = self._one_launch_grid_blocks(kernel)
        thresholds = [wp.int32(self._singleworld_total_threads), wp.int32(self._fuse_threshold)]
        wp.launch(
            kernel,
            dim=blocks * ONE_LAUNCH_BLOCK_DIM,
            inputs=[
                *self._singleworld_sweep_inputs(idt, contact_container, thresholds),
                self._one_launch_barrier,
                wp.int32(blocks),
            ],
            block_dim=ONE_LAUNCH_BLOCK_DIM,
            device=self.device,
        )

    def _gathered_warm_start_supported(self) -> bool:
        """Whether contact preparation can run row-parallel with a per-body warm start.

        Rigid point contacts in color order are the only rows that need
        preparing, and the per-body gather replaces both the colored sweep
        and its copy average.
        """
        return bool(
            self._colored_contact_headers
            and self._colored_contact_rows
            and self.device.is_cuda
            and self.step_layout == "single_world"
            and self.num_particles == 0
            and self.num_cloth_triangles == 0
            and self.num_cloth_bending == 0
            and self.num_soft_tetrahedra == 0
            and self.num_soft_hexahedra == 0
            and not self._contact_patch_enabled
            and not self._sleeping_enabled
            and (not self.mass_splitting_enabled or self._singleworld_overflow_only_mass_splitting)
        )

    def _use_gathered_warm_start(self) -> bool:
        """Whether this step's prepare pass uses the per-body warm start.

        With joints it needs the unrolled overflow-only sweeps.
        """
        return self._contact_body_entries is not None and (
            self.num_joints == 0
            or self._skip_all_joint_pgs()
            or (self._singleworld_overflow_only_mass_splitting and self._singleworld_rigid_direct())
        )

    def _gathered_joints(self) -> bool:
        """Whether the gathered prepare also prepares joint rows, see :meth:`_prepare_contacts_gathered`."""
        return self.num_joints > 0 and not self._skip_all_joint_pgs()

    def _prepare_contacts_gathered(self, idt: wp.float32) -> None:
        """Prepare contact and joint rows in parallel, then apply warm starts per body."""
        if self._gathered_joints():
            wp.launch(
                prepare_joint_inequality_impulses_kernel,
                dim=self._constraint_capacity,
                inputs=[
                    self.constraints,
                    self.bodies,
                    self._copy_state,
                    self._partitioner.element_ids_by_color,
                    self._num_active_constraints,
                    self._partitioner.color_starts,
                    wp.int32(int(self.max_colored_partitions)),
                    wp.int32(self.num_joints),
                    self._joint_pgs_enabled,
                    idt,
                    self._contact_body_entries.joint_linear,
                    self._contact_body_entries.joint_angular,
                ],
                device=self.device,
            )
        if self.max_contact_columns:
            wp.launch(
                get_colored_point_prepare_kernel(self._dispatch_specialization_flags()["has_soft_contact_pd"]),
                dim=self.rigid_contact_max,
                inputs=[
                    self._contact_cols_packed,
                    self._contact_row_total,
                    self._contact_row_slots,
                    self._partitioner.color_starts,
                    wp.int32(
                        int(self.max_colored_partitions) if self._singleworld_overflow_only_mass_splitting else -1
                    ),
                    self.bodies,
                    self._particles_or_sentinel(),
                    wp.int32(self.num_bodies),
                    idt,
                    self._contact_container_solve,
                    self._active_contact_views(),
                    self._copy_state,
                    self._contact_body_entries.row_linear,
                    self._contact_body_entries.row_angular0,
                    self._contact_body_entries.row_angular1,
                ],
                device=self.device,
            )
        self._contact_body_entries.apply_warm_start(self._contact_cols_packed, self.bodies)

    def _gather_colored_contact_rows(self) -> None:
        if not self._colored_contact_rows:
            return
        contact_gather_colored_rows(
            self._contact_container,
            self._contact_container_solve,
            self._contact_cols_packed,
            self._contact_row_offsets,
            self._contact_row_source_indices,
            self._contact_row_slots,
            self._contact_row_total,
            self.rigid_contact_max,
            device=self.device,
            rigid_only=self._singleworld_rigid_direct(),
        )

    def _scatter_colored_contact_rows(self, *, restore_headers: bool = True) -> None:
        """Publish color-ordered row impulses to canonical rows.

        Between substeps, ``restore_headers=False`` keeps the packed headers
        indexing the gathered rows that the remaining substeps solve.
        """
        if not self._colored_contact_rows:
            return
        contact_scatter_colored_rows(
            self._contact_container_solve,
            self._contact_container,
            self._contact_cols_packed,
            self._contact_row_offsets,
            self._contact_row_source_indices,
            self._contact_row_slots,
            self._contact_row_total,
            self.rigid_contact_max,
            device=self.device,
            restore_headers=restore_headers,
        )

    def _skip_all_joint_pgs(self) -> bool:
        """Return whether reduced coordinates own every joint column."""
        return self._joint_pgs_ownership_active and self._joint_pgs_all_disabled

    def _dispatch_specialization_flags(self) -> dict[str, bool]:
        """Static dispatch axes shared by single-world and fast-tail kernels."""
        cloth_on = (
            self.num_cloth_triangles > 0
            or self.num_soft_tetrahedra > 0
            or self.num_cloth_bending > 0
            or self.num_soft_hexahedra > 0
        )
        families = (
            (DEFORMABLE_FAMILY_CLOTH_TRIANGLES if self.num_cloth_triangles > 0 else 0)
            | (DEFORMABLE_FAMILY_CLOTH_BENDING if self.num_cloth_bending > 0 else 0)
            | (DEFORMABLE_FAMILY_SOFT_TETRAHEDRA if self.num_soft_tetrahedra > 0 else 0)
            | (DEFORMABLE_FAMILY_SOFT_HEXAHEDRA if self.num_soft_hexahedra > 0 else 0)
        )
        return {
            "cloth_support": cloth_on,
            "soft_tet_neohookean": bool(self._soft_tet_uses_neohookean),
            "deformable_families": families,
            "enable_column_timers": self.enable_column_timers,
            "has_joints": self.num_joints > 0,
            "skip_joint_pgs": self._skip_all_joint_pgs(),
            "has_sleeping": self._sleeping_enabled,
            "has_soft_contact_pd": bool(self._has_soft_contact_pd),
        }

    def _regular_solver_has_contacts(self) -> bool:
        """Whether the regular solver's kernels solve contact columns.

        Reduced trees own their contacts; free rigid bodies beside them leave theirs here.
        """
        return self.max_contact_columns > 0 and (
            self._reduced_articulation is None or self._free_rigid_contacts_classic
        )

    def _fast_tail_kernel_flags(self, fixed_tpw: int, *, cached_prepare: bool | None = None) -> dict[str, object]:
        """Factory flags for multi-world fast-tail kernels."""
        joint_sweeps, contact_sweeps, outer_chunk = _choose_fast_tail_solve_schedule(substeps=self.substeps)
        kw: dict[str, object] = {
            **self._dispatch_specialization_flags(),
            "has_contacts": self._regular_solver_has_contacts(),
            "contacts_owned": self._trees_own_all_contacts,
            "fixed_tpw": int(fixed_tpw),
            "guard_tpw": self._tpw_auto,
            "family_split": self._fast_tail_family_split(),
            "serialize_overflow": self._use_greedy_coloring and not self.mass_splitting_enabled,
            "solve_joint_inner_sweeps": joint_sweeps,
            "solve_contact_inner_sweeps": contact_sweeps,
            "solve_outer_iteration_chunk": outer_chunk,
            "patch_friction": self._contact_patch_enabled,
        }
        if cached_prepare is not None:
            kw["cached_prepare"] = bool(cached_prepare)
        return kw

    def _block_world_kernel_flags(self, block_dim: int, *, cached_prepare: bool | None = None) -> dict[str, object]:
        """Factory flags for rigid block-world kernels."""
        dispatch_kw = self._dispatch_specialization_flags()
        kw: dict[str, object] = {
            "has_joints": dispatch_kw["has_joints"],
            "has_contacts": self.max_contact_columns > 0,
            "contacts_owned": self._trees_own_all_contacts,
            "skip_joint_pgs": dispatch_kw["skip_joint_pgs"],
            "has_sleeping": dispatch_kw["has_sleeping"],
            "has_soft_contact_pd": dispatch_kw["has_soft_contact_pd"],
            "patch_friction": self._contact_patch_enabled,
            "enable_column_timers": dispatch_kw["enable_column_timers"],
            "block_dim": int(block_dim),
            "solve_inner_sweeps": int(_BLOCK_WORLD_SOLVE_INNER_SWEEPS),
            "serialize_overflow": self._use_greedy_coloring and not self.mass_splitting_enabled,
        }
        if cached_prepare is not None:
            kw["cached_prepare"] = bool(cached_prepare)
        return kw

    def _multiworld_mass_splitting_persistent(
        self,
        phase: str,
        idt: wp.float32,
        *,
        num_iterations: int,
        direct_regular_colors: bool,
        reverse_colors: bool = False,
    ) -> None:
        """Run complete rigid sweeps inside one world-owning block."""
        flags = self._dispatch_specialization_flags()
        kernel = get_multiworld_mass_splitting_kernel(
            phase=phase,
            **flags,
            has_contacts=self._regular_solver_has_contacts(),
            packed_contact_headers=self._colored_contact_headers,
            patch_friction=self._contact_patch_enabled,
            bilateral_joint_blocks=bool(self.constraints.bilateral.enabled),
            fused_iterations=phase == "iterate" and num_iterations > 1,
            direct_regular_colors=direct_regular_colors,
        )
        block_dim = 128
        wp.launch(
            kernel,
            dim=self.num_worlds * block_dim,
            block_dim=block_dim,
            inputs=[
                self.constraints,
                self._contact_cols_packed,
                self.bodies,
                self._particles_or_sentinel(),
                idt,
                wp.float32(self.sor_boost),
                self._world_element_ids_by_color,
                self._world_color_starts,
                self._world_csr_offsets,
                self._world_num_colors,
                self._contact_container_solve,
                self._active_contact_views(),
                wp.int32(self.num_worlds),
                wp.int32(self.num_joints),
                self._joint_pgs_enabled,
                wp.int32(self.num_cloth_triangles),
                wp.int32(self.num_cloth_bending),
                wp.int32(self.num_soft_tetrahedra),
                wp.int32(self.num_soft_hexahedra),
                wp.int32(self.num_bodies),
                self._copy_state,
                wp.int32(int(self.max_colored_partitions)),
                wp.int32(int(reverse_colors)),
                wp.int32(0),
                self._world_body_ids,
                self._world_body_offsets,
                wp.int32(num_iterations),
                wp.int32(self.mass_splitting_batch_size),
            ],
            device=self.device,
        )

    def _multiworld_mass_splitting_iterate_fused(self, idt: wp.float32) -> None:
        """Run all rigid biased sweeps with block-local copy reconciliation."""
        self._multiworld_mass_splitting_persistent(
            "iterate",
            idt,
            num_iterations=self.solver_iterations,
            direct_regular_colors=False,
        )

    def _multiworld_mass_splitting_direct_regular(
        self,
        phase: str,
        idt: wp.float32,
        *,
        num_iterations: int = 1,
        reverse_colors: bool = False,
    ) -> None:
        """Solve regular colors directly and mass split only overflow rows."""
        self._multiworld_mass_splitting_persistent(
            phase,
            idt,
            num_iterations=num_iterations,
            direct_regular_colors=True,
            reverse_colors=reverse_colors,
        )

    def _multiworld_mass_splitting_sweep(
        self, phase: str, idt: wp.float32, *, reverse_colors: bool = False, joint_only: bool = False
    ) -> None:
        """Launch one capped per-world sweep before copy-state reconciliation."""
        flags = self._dispatch_specialization_flags()
        kernel = get_multiworld_mass_splitting_kernel(
            phase=phase,
            **flags,
            has_contacts=self._regular_solver_has_contacts(),
            packed_contact_headers=self._colored_contact_headers,
            patch_friction=self._contact_patch_enabled,
            bilateral_joint_blocks=bool(self.constraints.bilateral.enabled),
        )
        block_dim = 128
        wp.launch(
            kernel,
            dim=self.num_worlds * block_dim,
            block_dim=block_dim,
            inputs=[
                self.constraints,
                self._contact_cols_packed,
                self.bodies,
                self._particles_or_sentinel(),
                idt,
                wp.float32(self.sor_boost),
                self._world_element_ids_by_color,
                self._world_color_starts,
                self._world_csr_offsets,
                self._world_num_colors,
                self._contact_container_solve,
                self._active_contact_views(),
                wp.int32(self.num_worlds),
                wp.int32(self.num_joints),
                self._joint_pgs_enabled,
                wp.int32(self.num_cloth_triangles),
                wp.int32(self.num_cloth_bending),
                wp.int32(self.num_soft_tetrahedra),
                wp.int32(self.num_soft_hexahedra),
                wp.int32(self.num_bodies),
                self._copy_state,
                wp.int32(int(self.max_colored_partitions)),
                wp.int32(int(reverse_colors)),
                wp.int32(int(joint_only)),
                self._world_body_ids,
                self._world_body_offsets,
                wp.int32(1),
                wp.int32(self.mass_splitting_batch_size),
            ],
            device=self.device,
        )
        overflow_kernel = get_multiworld_mass_splitting_overflow_kernel(
            phase=phase,
            **flags,
            has_contacts=self._regular_solver_has_contacts(),
            packed_contact_headers=self._colored_contact_headers,
            patch_friction=self._contact_patch_enabled,
            bilateral_joint_blocks=bool(self.constraints.bilateral.enabled),
        )
        wp.launch(
            overflow_kernel,
            dim=self._constraint_capacity,
            inputs=[
                self.constraints,
                self._contact_cols_packed,
                self.bodies,
                self._particles_or_sentinel(),
                idt,
                wp.float32(self.sor_boost),
                self._world_element_ids_by_color,
                self._per_world_assigned,
                self._multiworld_row_partition,
                self._multiworld_row_batch_start,
                self._num_active_constraints,
                self._contact_container_solve,
                self._active_contact_views(),
                wp.int32(self.num_joints),
                self._joint_pgs_enabled,
                wp.int32(self.num_cloth_triangles),
                wp.int32(self.num_cloth_bending),
                wp.int32(self.num_soft_tetrahedra),
                wp.int32(self.num_soft_hexahedra),
                wp.int32(self.num_bodies),
                self._copy_state,
                wp.int32(int(self.max_colored_partitions)),
                wp.int32(self.mass_splitting_batch_size),
                wp.int32(int(joint_only)),
            ],
            device=self.device,
        )

    def _singleworld_kernels(self):
        """Return ``(prepare_head, prepare_fused, iterate_head,
        iterate_fused, relax_head, relax_fused)``. Specialised via
        compile-time ``cloth_support`` and the
        scene-wide soft-tet variant."""
        kw = {
            **self._dispatch_specialization_flags(),
            "bilateral_joint_blocks": bool(self.constraints.bilateral.enabled),
            "has_contacts": self._regular_solver_has_contacts(),
            "has_mass_splitting": self.mass_splitting_enabled,
            "packed_contact_headers": self._colored_contact_headers,
            "rigid_direct": self._singleworld_rigid_direct(),
            "direct_regular_colors": self._singleworld_overflow_only_mass_splitting,
            "patch_friction": self._contact_patch_enabled,
        }
        cuda = self.device.is_cuda
        cooperative = {
            "moving_surface_only": self._moving_surface_only
            and not kw["cloth_support"]
            and not kw["has_mass_splitting"]
            and not kw["patch_friction"],
            "cooperative_joints": cuda and kw["bilateral_joint_blocks"],
            "joint_row_capacity": int(self.constraints.bilateral.row_capacity) or 6,
        }
        spread = {"spread_contact_lanes": self._spread_contact_lanes()}
        return (
            get_singleworld_kernel(phase="prepare", fused=False, **kw, **spread),
            get_singleworld_kernel(phase="prepare", fused=True, **kw, **spread),
            get_singleworld_kernel(
                phase="iterate",
                fused=False,
                **kw,
                **cooperative,
                **spread,
                cooperative_contacts=cuda,
                adaptive_singleton_contacts=cuda
                and self._colored_singleton_contact_lanes
                and not kw["has_soft_contact_pd"],
            ),
            get_singleworld_kernel(phase="iterate", fused=True, **kw, **cooperative, **spread),
            get_singleworld_kernel(phase="relax", fused=False, **kw, **cooperative, **spread),
            get_singleworld_kernel(phase="relax", fused=True, **kw, **cooperative, **spread),
        )

    def _spread_contact_lanes(self) -> bool:
        """Whether head launches hand consecutive contact columns to different warps.

        Unpacked columns scatter their loads over the contact arrays, so a
        warp filled with 32 of them mostly waits (Kapla arena: 7.10 -> 6.58
        ms/frame). Color-packed rows keep dense lanes: their neighbouring
        lanes share coalesced loads (Kapla+Hoberman: 13.6 -> 15.1 ms/frame
        when spread). The result is the same either way.
        """
        return self.device.is_cuda and not self._colored_contact_headers

    def _singleworld_cached_prepare_kernels(self):
        """Return cached-contact-warm-start head/fused kernels.

        Sleeping keeps frozen joint rows unsolved. Rows of frozen contacts may
        be prepared in parallel; the color CSR omits them from the sweep.
        """
        return (
            get_singleworld_kernel(
                phase="cached_prepare",
                fused=False,
                cloth_support=False,
                enable_column_timers=self.enable_column_timers,
                soft_tet_neohookean=False,
                has_joints=self.num_joints > 0,
                has_contacts=self.max_contact_columns > 0,
                skip_joint_pgs=self._skip_all_joint_pgs(),
                has_mass_splitting=self.mass_splitting_enabled,
                packed_contact_headers=False,
                has_sleeping=self._sleeping_enabled,
                has_soft_contact_pd=False,
                rigid_direct=self._singleworld_rigid_direct(),
                bilateral_joint_blocks=bool(self.constraints.bilateral.enabled),
                spread_contact_lanes=self.device.is_cuda,
            ),
            get_singleworld_kernel(
                phase="cached_prepare",
                fused=True,
                cloth_support=False,
                enable_column_timers=self.enable_column_timers,
                soft_tet_neohookean=False,
                has_joints=self.num_joints > 0,
                has_contacts=self.max_contact_columns > 0,
                skip_joint_pgs=self._skip_all_joint_pgs(),
                has_mass_splitting=self.mass_splitting_enabled,
                packed_contact_headers=False,
                has_sleeping=self._sleeping_enabled,
                has_soft_contact_pd=False,
                rigid_direct=self._singleworld_rigid_direct(),
                bilateral_joint_blocks=bool(self.constraints.bilateral.enabled),
            ),
        )

    def _singleworld_rigid_direct(self) -> bool:
        """Use typed rigid loops in single-world PGS kernels."""
        if self.step_layout != "single_world" or self._reduced_articulation is not None:
            return False
        if (
            self.num_cloth_triangles > 0
            or self.num_cloth_bending > 0
            or self.num_soft_tetrahedra > 0
            or self.num_soft_hexahedra > 0
        ):
            return False
        return self.num_joints > 0 or self.max_contact_columns > 0

    def _singleworld_needs_family_starts(self) -> bool:
        """Mixed rigid scenes need joint/contact subranges."""
        return self._singleworld_rigid_direct() and self.num_joints > 0 and self.max_contact_columns > 0

    def _fast_tail_family_split(self) -> bool:
        """Use solver-family subranges in multi-world fast-tail."""
        return _choose_fast_tail_family_split_for_scene(
            step_layout=self.step_layout,
            use_greedy_coloring=self._use_greedy_coloring,
            num_worlds=self.num_worlds,
            num_joints=self.num_joints,
            max_contact_columns=self.max_contact_columns,
            num_cloth_triangles=self.num_cloth_triangles,
            num_cloth_bending=self.num_cloth_bending,
            num_soft_tetrahedra=self.num_soft_tetrahedra,
            num_soft_hexahedra=self.num_soft_hexahedra,
        )

    def _fast_tail_worlds_per_block(self) -> int:
        """Return the selected fast-tail block packing for this world."""
        return _choose_fast_tail_worlds_per_block_for_scene(
            num_worlds=self.num_worlds,
            num_joints=self.num_joints,
            max_contact_columns=self.max_contact_columns,
            step_layout=self.step_layout,
            tpw_launch_bound=self._tpw_launch_bound,
        )

    def _fast_tail_block_dim(self) -> int:
        """``_STRAGGLER_BLOCK_DIM * worlds_per_block`` (integer warps for __syncwarp)."""
        return _STRAGGLER_BLOCK_DIM * self._fast_tail_worlds_per_block()

    def _fast_tail_launch_dim_for(self, tpw_bound: int) -> int:
        """Padded launch dim for a fast-tail tpw upper bound."""
        block_dim = self._fast_tail_block_dim()
        raw = self.num_worlds * int(tpw_bound)
        return ((raw + block_dim - 1) // block_dim) * block_dim

    def _pick_tpw(self) -> None:
        """Per-step GPU tpw picker: parallel reduction over _world_num_colors,
        then a 1-thread kernel writes _tpw_choice[0]. Captured-graph safe."""
        sm_count = getattr(self.device, "sm_count", 0) or 0
        self._tpw_total_colours.zero_()
        wp.launch(
            _reduce_total_colours_kernel,
            dim=self.num_worlds,
            inputs=[self._world_num_colors, wp.int32(self.num_worlds)],
            outputs=[self._tpw_total_colours],
            device=self.device,
        )
        wp.launch(
            _pick_threads_per_world_kernel,
            dim=1,
            inputs=[
                self._world_csr_offsets,
                self._tpw_total_colours,
                wp.int32(self.num_worlds),
                wp.int32(sm_count),
            ],
            outputs=[self._tpw_choice],
            device=self.device,
        )

    def _sweep_idle_inputs(self, sweep: int | None) -> list:
        """Idle-skip inputs of a multi-world iterate kernel for biased sweep ``sweep``.

        Between the biased sweeps of a substep only the exact mechanism
        projections change velocities, and the direct system flags each one
        that does (:attr:`DirectEqualitySystem.sweep_dirty`). A world whose
        sweep changed no row impulse is then at a fixed point of the next
        sweep, which skips it; its outcome is unchanged. ``None`` (and the
        first sweep, which records the flags) never skips.
        """
        direct = getattr(self, "_direct_equality_system", None)
        flags = self._sweep_world_changed
        if sweep is None or flags is None or direct is None or getattr(direct, "sweep_dirty", None) is None:
            none = self._sweep_flags_none
            return [wp.bool(False), self._sweep_dirty_none, none, none, none]
        return [
            wp.bool(sweep > 0),
            direct.sweep_dirty,
            flags[(sweep + 1) % 2],
            flags[sweep % 2],
            self._sweep_changed,
        ]

    def _sweep_idle_begin(self, sweep: int | None) -> None:
        """Clear :attr:`_sweep_changed` before biased sweep ``sweep`` records it.

        It ends up one when the sweep changed a row impulse or a projection
        changed velocities since the previous sweep; the projection after the
        sweep skips its right-hand side and bound scan otherwise.
        """
        if sweep is not None and self._sweep_world_changed is not None:
            self._sweep_changed.zero_()

    def _sweep_idle_done(self, sweep: int | None) -> None:
        """Start collecting the direct projections that follow biased sweep ``sweep``."""
        direct = getattr(self, "_direct_equality_system", None)
        if sweep is not None and self._sweep_world_changed is not None and direct is not None:
            dirty = getattr(direct, "sweep_dirty", None)
            if dirty is not None:
                dirty.zero_()

    def _launch_fast_iter(
        self,
        kernel: wp.Kernel,
        num_iterations: int,
        idt: wp.float32,
        contact_views: ContactViews,
        launch_tpw_bound: int | None = None,
        iteration_offset: int = 0,
        sweep: int | None = None,
    ) -> None:
        """Launch an iterate/relax kernel running ``num_iterations`` sweeps internally."""
        wp.launch(
            kernel,
            dim=self._fast_tail_launch_dim_for(launch_tpw_bound or self._tpw_launch_bound),
            block_dim=self._fast_tail_block_dim(),
            inputs=[
                self.constraints,
                self._contact_cols,
                self.bodies,
                self._particles_or_sentinel(),
                wp.int32(self.num_bodies),
                idt,
                wp.float32(self.sor_boost),
                self._world_element_ids_by_color,
                self._world_color_starts,
                self._world_color_family_starts,
                self._world_csr_offsets,
                self._world_num_colors,
                self._contact_container,
                contact_views,
                wp.int32(num_iterations),
                wp.int32(iteration_offset),
                wp.int32(self.num_worlds),
                wp.int32(self.num_joints),
                self._joint_pgs_enabled,
                wp.int32(self.num_cloth_triangles),
                wp.int32(self.num_cloth_bending),
                wp.int32(self.num_soft_tetrahedra),
                wp.int32(self.num_soft_hexahedra),
                self._tpw_choice,
                self._copy_state,
                *self._sweep_idle_inputs(sweep),
            ],
            device=self.device,
        )

    def prepare_penetration_free(self, body_group: np.ndarray | None = None) -> None:
        """Allocate the penetration-free scratch and joint groups ahead of the first, possibly captured, step."""
        if self._penetration_free is None:
            self._penetration_free = PhoenXPenetrationFree(self.num_bodies, self.device, body_group)

    def set_penetration_free(self, data, body_group: np.ndarray | None = None) -> None:
        """Certify rigid substep motion against ``data`` in subsequent steps, or stop when ``None``.

        Raises:
            ValueError: If the world contains position-level writers or
                a fused reduced substep, whose pose updates bypass the certification hook.
        """
        if data is None:
            self._penetration_free_data = None
            return
        if self._reduced_articulation is not None and self._reduced_articulation.fused_substep is not None:
            raise ValueError(
                "penetration-free collisions with reduced-coordinate articulations need the unfused substep: "
                "pass the penetration-free collision pipeline to the solver (collision_pipeline=...) or create it with reduced_backend='aba'"
            )
        if (
            self.num_cloth_triangles > 0
            or self.num_cloth_bending > 0
            or self.num_soft_tetrahedra > 0
            or self.num_soft_hexahedra > 0
        ):
            raise ValueError("penetration-free collisions do not support cloth or soft-body constraints")
        if self._penetration_free is None:
            self._penetration_free = PhoenXPenetrationFree(self.num_bodies, self.device, body_group)
        self._penetration_free_data = data

    def _integrate_positions(self) -> None:
        """x += v*dt; q = dq(w*dt) * q for dynamic bodies. Kinematic poses
        advance via :meth:`_kinematic_interpolate_substep`."""
        if self.num_bodies == 0 or not self._has_maximal_dynamic_bodies:
            return
        wp.launch(
            _integrate_velocities_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, wp.float32(self.substep_dt)],
            device=self.device,
        )

    def _kinematic_prepare_step(self) -> None:
        """Per-step kinematic prepare: snapshot prev, resolve target, infer
        velocity. Skipped when no kinematic bodies (saves ~4us)."""
        if self.num_bodies == 0 or self._num_kinematic_bodies == 0:
            return
        wp.launch(
            _kinematic_prepare_step_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, wp.float32(self.step_dt)],
            device=self.device,
        )

    def _kinematic_interpolate_substep(self, alpha: float) -> None:
        """Per-substep kinematic pose lerp/slerp. Skipped when no kinematic bodies."""
        if self.num_bodies == 0 or self._num_kinematic_bodies == 0:
            return
        wp.launch(
            _kinematic_interpolate_substep_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, wp.float32(alpha)],
            device=self.device,
        )

    def _refresh_world_inertia(self) -> None:
        """Per-substep refresh of inverse_inertia_world (R * I^-1 * R^T) after
        :meth:`_integrate_positions`."""
        if self.num_bodies == 0 or not self._has_maximal_dynamic_bodies:
            return
        wp.launch(
            _phoenx_refresh_world_inertia_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies],
            device=self.device,
        )

    def _zero_column_timers(self) -> None:
        """Clear optional per-column timers before a measured step."""
        diagnostics.zero_column_timers(self)

    def _update_inertia_and_clear_forces(self) -> None:
        """End-of-step: damping + inertia rebuild + force/torque zeroing (fused)."""
        if self.num_bodies == 0 or not self._has_maximal_dynamic_bodies:
            return
        wp.launch(
            _phoenx_update_inertia_and_clear_forces_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies],
            device=self.device,
        )

    def _apply_global_damping(self) -> None:
        """Per-substep global damping. No-op until user opts in."""
        if self._global_damping is None or self.num_bodies == 0:
            return
        wp.launch(
            _phoenx_apply_global_damping_kernel,
            dim=self.num_bodies,
            inputs=[self.bodies, self._global_damping],
            device=self.device,
        )

    # Global damping API.

    def _ensure_global_damping_allocated(self) -> None:
        """Lazy-allocate the device array on first opt-in."""
        if self._global_damping is None:
            self._global_damping = wp.zeros(2, dtype=wp.float32, device=self.device)
            self._global_damping_host = np.zeros(2, dtype=np.float32)

    def set_global_linear_damping(self, value: float) -> None:
        """v *= 1 - value at the end of every substep. Value in [0, 1].
        First opt-in mid-simulation invalidates already-captured graphs;
        call ``set_global_*_damping(0.0)`` before capture to lock the kernel in."""
        v = float(value)
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"global_linear_damping must be in [0, 1] (got {v})")
        self._ensure_global_damping_allocated()
        self._global_damping_host[0] = v
        self._global_damping.assign(self._global_damping_host)

    def set_global_angular_damping(self, value: float) -> None:
        """w *= 1 - value per substep. See :meth:`set_global_linear_damping`."""
        v = float(value)
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"global_angular_damping must be in [0, 1] (got {v})")
        self._ensure_global_damping_allocated()
        self._global_damping_host[1] = v
        self._global_damping.assign(self._global_damping_host)

    def get_global_linear_damping(self) -> float:
        """Current factor; 0.0 if never opted in."""
        if self._global_damping_host is None:
            return 0.0
        return float(self._global_damping_host[0])

    def get_global_angular_damping(self) -> float:
        """Current factor; 0.0 if never opted in."""
        if self._global_damping_host is None:
            return 0.0
        return float(self._global_damping_host[1])

    # Diagnostics.

    @property
    def num_constraints(self) -> int:
        """Total allocated cid capacity (joints + contact columns)."""
        return self._constraint_capacity

    def gather_constraint_wrenches(self, out: wp.array) -> None:
        """Per-cid world-frame wrench on body2 (last-substep average)."""
        diagnostics.gather_constraint_wrenches(self, out)

    def gather_constraint_errors(self, out: wp.array) -> None:
        """Per-cid position-level residual."""
        diagnostics.gather_constraint_errors(self, out)

    def num_colors_used(self) -> int:
        """Number of graph colours from the last PGS. Triggers D2H copy."""
        return diagnostics.num_colors_used(self)

    def step_report(self) -> diagnostics.StepReport:
        """Diagnostic snapshot of the last step. Triggers D2H copies."""
        return diagnostics.step_report(self)

    def gather_contact_wrenches(self, out: wp.array) -> None:
        """Per-contact wrench (force + torque) from the last substep."""
        diagnostics.gather_contact_wrenches(self, out)

    def gather_contact_pair_wrenches(
        self,
        wrenches: wp.array,
        body1: wp.array,
        body2: wp.array,
        contact_count: wp.array,
    ) -> None:
        """Per-contact-column wrench summary."""
        diagnostics.gather_contact_pair_wrenches(self, wrenches, body1, body2, contact_count)

    def gather_contact_errors(self, out: wp.array) -> None:
        """Per-individual-contact position-level residual."""
        diagnostics.gather_contact_errors(self, out)
