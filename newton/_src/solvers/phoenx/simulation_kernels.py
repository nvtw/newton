# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Warp kernels and dispatch factories for :class:`PhoenXWorld`."""

from __future__ import annotations

import functools

import warp as wp

from newton._src.solvers.phoenx.access_mode import (
    ACCESS_MODE_STATIC,
    ACCESS_MODE_VELOCITY_LEVEL,
)
from newton._src.solvers.phoenx.body import (
    MOTION_ARTICULATED,
    MOTION_DYNAMIC,
    MOTION_KINEMATIC,
    MOTION_STATIC,
    BodyContainer,
    body_set_access_mode,
    mat33_from_sym6,
    sym6_from_mat33,
)
from newton._src.solvers.phoenx.constraints.bilateral_joint import (
    get_bilateral_joint_tile_width,
    get_iterate_bilateral_joint_block,
    iterate_bilateral_joint_block,
    project_physical_bilateral_joint,
)
from newton._src.solvers.phoenx.constraints.constraint_cloth_bending import (
    CLOTH_BENDING_TIME_US_OFFSET,
    cloth_bending_is_owned,
    cloth_bending_iterate_at,
    cloth_bending_prepare_for_iteration_at,
)
from newton._src.solvers.phoenx.constraints.constraint_cloth_triangle import (
    CLOTH_TRIANGLE_TIME_US_OFFSET,
    cloth_triangle_hinge,
    cloth_triangle_iterate_at,
    cloth_triangle_prepare_for_iteration_at,
)
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    CONTACT_COLUMN_DORMANT,
    ContactColumnContainer,
    ContactViews,
    contact_accumulate_time_us,
    contact_get_body1,
    contact_get_body2,
    contact_get_contact_count,
    contact_get_contact_first,
    contact_get_side0_kind,
    contact_get_side0_nodes_extra,
    contact_get_side1_kind,
    contact_get_side1_nodes_extra,
    contact_get_slot1,
    contact_get_slot2,
    contact_iterate_multi,
    contact_iterate_multi_no_soft_pd,
    contact_owned_elsewhere,
    contact_per_k_error_at,
    contact_world_error,
    contact_world_wrench,
)
from newton._src.solvers.phoenx.constraints.constraint_contact_solve import (
    _contact_cached_warmstart_split,
    _make_contact_iterate_lean,
    contact_cached_warmstart_lean,
    contact_iterate,
    contact_iterate_cloth_aware,
    contact_iterate_cloth_aware_no_mass_splitting,
    contact_iterate_lean,
    contact_iterate_lean_mobility,
    contact_iterate_lean_no_sleep,
    contact_iterate_lean_no_sleep_mobility,
    contact_iterate_lean_no_sleep_no_soft_pd,
    contact_iterate_lean_no_sleep_no_soft_pd_cooperative,
    contact_iterate_lean_no_sleep_no_soft_pd_mobility,
    contact_iterate_lean_no_soft_pd,
    contact_iterate_lean_no_soft_pd_mobility,
    contact_iterate_no_sleep,
    contact_iterate_no_sleep_no_soft_pd,
    contact_iterate_no_soft_pd,
    contact_iterate_packed,
    contact_iterate_packed_no_sleep,
    contact_iterate_packed_no_sleep_no_soft_pd,
    contact_iterate_packed_no_soft_pd,
    contact_iterate_patch_lean_no_sleep,
    contact_iterate_patch_lean_no_sleep_no_soft_pd,
    contact_iterate_patch_multi,
    contact_iterate_patch_multi_no_soft_pd,
    contact_prepare_for_iteration,
    contact_prepare_for_iteration_cloth_aware,
    contact_prepare_for_iteration_cloth_aware_no_mass_splitting,
    contact_prepare_for_iteration_lean,
    contact_prepare_for_iteration_lean_no_soft_pd,
    contact_prepare_for_iteration_no_soft_pd,
    contact_prepare_for_iteration_packed_rows,
    contact_prepare_for_iteration_packed_rows_lean,
    contact_prepare_for_iteration_packed_rows_lean_no_soft_pd,
    contact_prepare_for_iteration_packed_rows_no_soft_pd,
    contact_prepare_for_iteration_patch_lean,
    contact_prepare_for_iteration_patch_lean_no_soft_pd,
)
from newton._src.solvers.phoenx.constraints.constraint_container import (
    ConstraintContainer,
    constraint_accumulate_time_us,
    constraint_bodies_make,
    constraint_get_body1,
    constraint_get_body2,
    read_int,
)
from newton._src.solvers.phoenx.constraints.constraint_joint import (
    JOINT_CONSTRAINT_TIME_US_OFFSET,
    joint_constraint_prepare_inequality,
    joint_constraint_world_error,
    joint_constraint_world_wrench,
)
from newton._src.solvers.phoenx.constraints.constraint_soft_hexahedron import (
    SOFT_HEX_TIME_US_OFFSET,
    soft_hexahedron_iterate_at,
    soft_hexahedron_prepare_for_iteration_at,
)
from newton._src.solvers.phoenx.constraints.constraint_soft_tet_neohookean import (
    SOFT_TET_NEOHOOKEAN_TIME_US_OFFSET,
    soft_tet_neohookean_iterate_at,
    soft_tet_neohookean_prepare_for_iteration_at,
)
from newton._src.solvers.phoenx.constraints.constraint_soft_tetrahedron import (
    SOFT_TET_TIME_US_OFFSET,
    soft_tetrahedron_iterate_at,
    soft_tetrahedron_prepare_for_iteration_at,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    ContactContainer,
    cc_get_normal_lambda,
    cc_get_side0_bary,
    cc_get_side1_bary,
    cc_get_tangent1_lambda,
    cc_get_tangent2_lambda,
)
from newton._src.solvers.phoenx.constraints.contact_static_ownership import static_owner
from newton._src.solvers.phoenx.constraints.joint_inequality import (
    joint_constraint_iterate_inequality,
)
from newton._src.solvers.phoenx.contact_endpoints import (
    SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE,
    SHAPE_ENDPOINT_KIND_RIGID,
    SHAPE_ENDPOINT_KIND_SOFT_TETRAHEDRON,
)
from newton._src.solvers.phoenx.graph_coloring.graph_coloring_common import (
    GREEDY_MAX_COLORS,
    MAX_BODIES,
    ElementInteractionData,
    _endpoint_owner_priority,
    _lowest_set_bit,
    _pack_constraint_priority,
    element_interaction_data_make,
)
from newton._src.solvers.phoenx.helpers.array_access import read1d_i32
from newton._src.solvers.phoenx.helpers.grid_barrier import grid_last_block, grid_sync
from newton._src.solvers.phoenx.helpers.lane_collectives import sync_block, sync_lane_mask, sync_lanes
from newton._src.solvers.phoenx.helpers.math_helpers import rotate_inertia
from newton._src.solvers.phoenx.mass_splitting.copy_state import CopyStateContainer
from newton._src.solvers.phoenx.mass_splitting.kernels import (
    initialize_rigid_overflow_copy,
    initialize_rigid_overflow_velocity_copy,
)
from newton._src.solvers.phoenx.particle import ParticleContainer
from newton._src.solvers.phoenx.solver_config import FUSE_TAIL_BLOCK_DIM
from newton._src.solvers.phoenx.timer import elapsed_us, read_global_timer_ns

# Former name, still imported by islands/iteration_schedule.py.

# A PGS iteration is one complete traversal of all colors. Repeating a local
# row before adjacent colors observe its update wastes propagation and changes
# the meaning of ``solver_iterations``.
_FAST_TAIL_SOLVE_JOINT_INNER_SWEEPS = 1
_FAST_TAIL_SOLVE_CONTACT_INNER_SWEEPS = 1
_FAST_TAIL_SOLVE_OUTER_ITERATION_CHUNK = 1
_BLOCK_WORLD_SOLVE_INNER_SWEEPS = 1

# Deformable row families present in a scene. Single-world sweeps compile
# only the families present, so a cloth scene does not carry the tet and
# hex row code (and its registers) and vice versa.
DEFORMABLE_FAMILY_CLOTH_TRIANGLES = 1
DEFORMABLE_FAMILY_CLOTH_BENDING = 2
DEFORMABLE_FAMILY_SOFT_TETRAHEDRA = 4
DEFORMABLE_FAMILY_SOFT_HEXAHEDRA = 8
DEFORMABLE_FAMILIES_ALL = 15

# Body-N dword offsets in the per-constraint header. Each constraint
# type stores (type, body1, body2) at dwords 0/1/2 then extra bodies
# at dwords 3/4 (cloth-tri uses body3 only; soft-tet and cloth-bend
# use body3 + body4).
_CLOTH_TRIANGLE_OFF_BODY3 = wp.constant(wp.int32(3))
_SOFT_TET_OFF_BODY3 = wp.constant(wp.int32(3))
_SOFT_TET_OFF_BODY4 = wp.constant(wp.int32(4))
_CLOTH_BENDING_OFF_BODY3 = wp.constant(wp.int32(3))
_CLOTH_BENDING_OFF_BODY4 = wp.constant(wp.int32(4))
# Soft hex stamps body1/body2 at dwords 1/2 (header) and body3..body8 at
# dwords 3..8. Used by ``_constraints_to_elements_kernel`` to emit the
# 8-body element interaction.
_SOFT_HEX_OFF_BODY3 = wp.constant(wp.int32(3))
_SOFT_HEX_OFF_BODY4 = wp.constant(wp.int32(4))
_SOFT_HEX_OFF_BODY5 = wp.constant(wp.int32(5))
_SOFT_HEX_OFF_BODY6 = wp.constant(wp.int32(6))
_SOFT_HEX_OFF_BODY7 = wp.constant(wp.int32(7))
_SOFT_HEX_OFF_BODY8 = wp.constant(wp.int32(8))


# Opt-in comparison for mixed rigid colors. Eight lanes solve the rows of one
# D6 block while the existing color launch still handles its contacts.


@wp.func
def _rigid_family_lane_allocation(
    count_joints: wp.int32, count_contacts: wp.int32, stride: wp.int32, joint_width: wp.int32
) -> wp.vec2i:
    """Return joint lane count and contact lane offset for one rigid color."""
    joint_lanes = stride
    contact_lane_base = wp.int32(0)
    if count_joints > wp.int32(0) and count_contacts > wp.int32(0):
        needed_joint_lanes = ((count_joints * joint_width + wp.int32(31)) / wp.int32(32)) * wp.int32(32)
        if needed_joint_lanes <= stride / wp.int32(2):
            joint_lanes = needed_joint_lanes
            contact_lane_base = joint_lanes
    return wp.vec2i(joint_lanes, contact_lane_base)


@wp.func
def _spread_lane(lane: wp.int32, lanes: wp.int32) -> wp.int32:
    """Return the work lane of physical ``lane`` in a warp-aligned range of ``lanes``.

    The items of one color occupy the first work lanes. Mapped to physical
    lanes in order, they fill whole warps, where up to 32 unrelated items
    wait for each other's scattered loads and branches while most warps of
    the launch stay empty. This bijection hands consecutive items to
    different warps instead.
    """
    return (lane % wp.int32(32)) * (lanes / wp.int32(32)) + lane / wp.int32(32)


@wp.func
def _rigid_singleton_lane_allocation(
    count_single: wp.int32, count_multi: wp.int32, contact_lanes: wp.int32
) -> wp.int32:
    """Allocate warp-aligned lanes for one-point contact columns."""
    if count_multi == wp.int32(0):
        return contact_lanes
    if count_single <= wp.int32(0) or contact_lanes < wp.int32(64):
        return wp.int32(0)
    weighted = count_single + wp.int32(4) * count_multi
    # A large single-world launch can exceed 250k lanes, so the product
    # overflows int32 even when both operands and the quotient fit.
    desired = wp.int32(
        (wp.int64(contact_lanes) * wp.int64(count_single) + wp.int64(weighted) / wp.int64(2)) / wp.int64(weighted)
    )
    single_lanes = ((desired + wp.int32(31)) / wp.int32(32)) * wp.int32(32)
    return wp.clamp(single_lanes, wp.int32(32), contact_lanes - wp.int32(32))


__all__ = [
    "DEFORMABLE_FAMILIES_ALL",
    "DEFORMABLE_FAMILY_CLOTH_BENDING",
    "DEFORMABLE_FAMILY_CLOTH_TRIANGLES",
    "DEFORMABLE_FAMILY_SOFT_HEXAHEDRA",
    "DEFORMABLE_FAMILY_SOFT_TETRAHEDRA",
    "_PER_WORLD_COLORING_BLOCK_DIM",
    "_PER_WORLD_FAST_FAMILIES",
    "_STRAGGLER_BLOCK_DIM",
    "_choose_fast_tail_worlds_per_block",
    "_collapse_direct_equality_elements_kernel",
    "_constraint_gather_errors_kernel",
    "_constraint_gather_wrenches_kernel",
    "_constraints_to_elements_kernel",
    "_count_and_mark_world_runs_kernel",
    "_group_bodies_by_island_kernel",
    "_initialize_rigid_topology_rebuild_kernel",
    "_integrate_velocities_kernel",
    "_kinematic_interpolate_substep_kernel",
    "_kinematic_prepare_step_kernel",
    "_merge_monotone_world_runs_kernel",
    "_per_world_jp_coloring_kernel",
    "_phoenx_apply_forces_and_gravity_kernel",
    "_phoenx_apply_global_damping_kernel",
    "_phoenx_refresh_world_inertia_kernel",
    "_phoenx_update_inertia_and_clear_forces_kernel",
    "_pick_threads_per_world_kernel",
    "_reduce_constraint_time_us_kernel",
    "_reduce_contact_time_us_kernel",
    "_reduce_total_colours_kernel",
    "_set_kinematic_pose_batch_kernel",
    "_zero_constraint_time_us_kernel",
    "_zero_contact_time_us_kernel",
    "get_block_world_kernel",
    "get_fast_tail_kernel",
    "get_per_world_greedy_coloring_kernel",
    "get_singleworld_kernel",
    "pack_body_xforms_kernel",
]


#: Warp size and default max threads-per-world for fast-tail kernels.
#: Dynamic auto launches keep this upper bound; fixed launches may use less.
_STRAGGLER_BLOCK_DIM: int = 32


def _choose_fast_tail_worlds_per_block(num_worlds: int) -> int:
    """Worlds per physical block in the fast-tail kernels.

    Dynamic launches reserve one warp (32 threads) per world; fixed-tpw
    launches can pack multiple worlds per warp. Block size is still an integer
    warp count, so ``__syncwarp()`` stays valid. Three-tier by world count,
    empirically tuned on RTX PRO 6000 (sm_120, 188 SMs):
    ``wpb = 2`` below 512 worlds, ``wpb = 4`` up to 2048, ``wpb = 8``
    above.
    """
    if num_worlds < 512:
        return 2
    if num_worlds < 2048:
        return 4
    return 8


# Adaptive threads-per-world picker for dynamic auto launches. The effective
# tpw is read from a 1-elem buffer per step; fixed-tpw kernels bypass it.


@wp.kernel(enable_backward=False)
def _reduce_total_colours_kernel(
    world_num_colors: wp.array[wp.int32],
    num_worlds: wp.int32,
    # out
    total_colours: wp.array[wp.int32],
):
    """Atomic-sum world_num_colors into a 1-elem scalar. Caller must zero ``total_colours``."""
    tid = wp.tid()
    if tid >= num_worlds:
        return
    nc = world_num_colors[tid]
    if nc > 0:
        wp.atomic_add(total_colours, 0, nc)


@wp.kernel(enable_backward=False)
def _pick_threads_per_world_kernel(
    world_csr_offsets: wp.array[wp.int32],
    total_colours: wp.array[wp.int32],
    num_worlds: wp.int32,
    sm_count: wp.int32,
    # out
    tpw_choice: wp.array[wp.int32],
):
    """One-thread pick of tpw in {16, 32}. tpw=16 wins when warps/SM >= 8 AND
    mean cids/colour <= 10 (sparse colours, saturated SMs); else tpw=32.
    Auto picker never emits tpw=8 (the static arg can)."""
    if wp.tid() != 0:
        return

    total_cids = world_csr_offsets[num_worlds]
    nc = total_colours[0]

    if nc <= 0 or num_worlds <= 0:
        tpw_choice[0] = 32
        return

    # Fixed-point x16 so thresholds stay int32.
    mean_x16 = (total_cids * wp.int32(16)) / nc
    warps_at_tpw32 = num_worlds  # 1 warp/world at tpw=32
    saturation_x16 = (warps_at_tpw32 * wp.int32(16)) / wp.max(sm_count, wp.int32(1))

    pick = wp.int32(32)
    if mean_x16 <= wp.int32(10 * 16) and saturation_x16 >= wp.int32(8 * 16):
        pick = wp.int32(16)

    tpw_choice[0] = pick


# Per-world JP MIS coloring: worlds are independent (static-body nullification),
# one block per world, output goes straight to per-world CSR.


_PER_WORLD_COLORING_BLOCK_DIM: int = 64
# Per-world color CSR subranges used to keep rows with the same solver
# dispatcher adjacent. Slot 0/1 must stay joint/contact for the rigid
# family-split fast path; slots 2..5 preserve cloth/soft family order for
# mixed scenes even when the solve loop consumes the full color range.
_PER_WORLD_FAST_FAMILIES: int = 6


@wp.func
def _element_fast_family(family: wp.int32) -> wp.int32:
    if family < wp.int32(0):
        return wp.int32(1)
    if family >= wp.int32(_PER_WORLD_FAST_FAMILIES):
        return wp.int32(_PER_WORLD_FAST_FAMILIES - 1)
    return family


@wp.func
def _node_world_id(
    node: wp.int32,
    bodies: BodyContainer,
    particle_world_id: wp.array[wp.int32],
    num_bodies: wp.int32,
) -> wp.int32:
    if node < wp.int32(0):
        return wp.int32(-1)
    if node < num_bodies:
        return bodies.world_id[node]
    return particle_world_id[node - num_bodies]


@wp.func
def _element_world_id(
    element: ElementInteractionData,
    bodies: BodyContainer,
    particle_world_id: wp.array[wp.int32],
    num_bodies: wp.int32,
    body_group: wp.array[wp.int32],
) -> wp.int32:
    """World of an element's nodes, or with ``body_group`` the group of its first body that has one."""
    seen_node = wp.int32(0)
    for i in range(MAX_BODIES):
        node = element.bodies[i]
        if node < wp.int32(0):
            break
        seen_node = wp.int32(1)
        world_id = _node_world_id(node, bodies, particle_world_id, num_bodies)
        if body_group.shape[0] > 0:
            if node < num_bodies and body_group[node] >= wp.int32(0):
                return body_group[node]
        elif world_id >= wp.int32(0):
            return world_id
    if seen_node != wp.int32(0):
        return wp.int32(0)
    return wp.int32(-1)


@wp.kernel(enable_backward=False)
def _group_bodies_by_island_kernel(
    bodies: BodyContainer, island: wp.array[wp.int32], group_count: wp.int32, body_group: wp.array[wp.int32]
):
    """Give each body that can move the solver block of its island; others have none."""
    body = wp.tid()
    group = wp.int32(-1)
    if bodies.inverse_mass[body] != wp.float32(0.0) and bodies.motion_type[body] != MOTION_KINEMATIC:
        group = island[body] % group_count
    body_group[body] = group


@wp.kernel(enable_backward=False)
def _count_and_mark_world_runs_kernel(
    elements: wp.array[ElementInteractionData],
    num_elements: wp.array[wp.int32],
    bodies: BodyContainer,
    particle_world_id: wp.array[wp.int32],
    num_bodies: wp.int32,
    body_group: wp.array[wp.int32],
    # out
    world_element_count: wp.array[wp.int32],  # [nw]
    world_element_offsets_shifted: wp.array[wp.int32],  # [nw+1], will be inclusive-scanned
    run_flags: wp.array[wp.int32],  # [constraint_capacity]
):
    """Count elements per world and mark nondecreasing world-id runs."""
    tid = wp.tid()
    n = num_elements[0]
    if tid == wp.int32(0):
        world_element_offsets_shifted[0] = wp.int32(0)
    if tid >= n:
        run_flags[tid] = wp.int32(0)
        return

    world_id = _element_world_id(elements[tid], bodies, particle_world_id, num_bodies, body_group)
    run_flags[tid] = wp.int32(0)
    if tid == wp.int32(0):
        run_flags[tid] = wp.int32(1)
    else:
        previous_world_id = _element_world_id(
            elements[tid - wp.int32(1)], bodies, particle_world_id, num_bodies, body_group
        )
        if world_id < previous_world_id:
            run_flags[tid] = wp.int32(1)

    if world_id < wp.int32(0):
        return
    wp.atomic_add(world_element_count, world_id, wp.int32(1))
    wp.atomic_add(world_element_offsets_shifted, world_id + wp.int32(1), wp.int32(1))


@wp.kernel(enable_backward=False)
def _scatter_monotone_world_run_starts_kernel(
    num_elements: wp.array[wp.int32],
    run_flags: wp.array[wp.int32],
    run_ids: wp.array[wp.int32],
    run_starts: wp.array[wp.int32],
    num_runs: wp.array[wp.int32],
):
    """Scatter scanned run boundaries and record the run count."""
    tid = wp.tid()
    n = num_elements[0]
    if n == wp.int32(0):
        if tid == wp.int32(0):
            run_starts[0] = wp.int32(0)
            num_runs[0] = wp.int32(0)
        return
    if tid >= n:
        return
    if run_flags[tid] != wp.int32(0):
        run_starts[run_ids[tid] - wp.int32(1)] = tid
    if tid == n - wp.int32(1):
        num_runs[0] = run_ids[tid]


@wp.func
def _lower_bound_element_world(
    elements: wp.array[ElementInteractionData],
    bodies: BodyContainer,
    particle_world_id: wp.array[wp.int32],
    num_bodies: wp.int32,
    body_group: wp.array[wp.int32],
    start: wp.int32,
    end: wp.int32,
    target_world: wp.int32,
) -> wp.int32:
    lo = start
    hi = end
    while lo < hi:
        mid = lo + (hi - lo) / wp.int32(2)
        world_id = _element_world_id(elements[mid], bodies, particle_world_id, num_bodies, body_group)
        if world_id < target_world:
            lo = mid + wp.int32(1)
        else:
            hi = mid
    return lo


@wp.kernel(enable_backward=False)
def _merge_monotone_world_runs_kernel(
    elements: wp.array[ElementInteractionData],
    bodies: BodyContainer,
    particle_world_id: wp.array[wp.int32],
    num_bodies: wp.int32,
    body_group: wp.array[wp.int32],
    num_worlds: wp.int32,
    world_element_offsets: wp.array[wp.int32],
    num_elements: wp.array[wp.int32],
    run_starts: wp.array[wp.int32],
    num_runs: wp.array[wp.int32],
    world_elements: wp.array[wp.int32],
):
    """Stable-merge monotone CID runs into deterministic world buckets."""
    world_id = wp.tid()
    if world_id >= num_worlds:
        return
    output = world_element_offsets[world_id]
    run_count = num_runs[0]
    run = wp.int32(0)
    while run < run_count:
        start = run_starts[run]
        end = num_elements[0]
        if run + wp.int32(1) < run_count:
            end = run_starts[run + wp.int32(1)]
        first = _lower_bound_element_world(
            elements, bodies, particle_world_id, num_bodies, body_group, start, end, world_id
        )
        last = _lower_bound_element_world(
            elements, bodies, particle_world_id, num_bodies, body_group, first, end, world_id + wp.int32(1)
        )
        cid = first
        while cid < last:
            world_elements[output] = cid
            output += wp.int32(1)
            cid += wp.int32(1)
        run += wp.int32(1)


@wp.func
def _cost_biased_priority(
    packed_priorities: wp.array[wp.int32],
    cid: wp.int32,
) -> wp.uint64:
    """Read prepacked (cost << 24) | (random & 0xFFFFFF) priority.

    The pack happens once per step in the partitioner; coloring just
    reads. See :func:`_pack_constraint_priority` in :mod:`graph_coloring_common`.
    Unsigned packed bits retain cost ordering across the sign bit. The cid
    breaks hash collisions with the same total order as endpoint elections.
    """
    return _endpoint_owner_priority(packed_priorities[cid], cid)


@wp.kernel(enable_backward=False)
def _per_world_jp_coloring_kernel(
    # per-world bucketing (input from the two kernels above)
    world_element_offsets: wp.array[wp.int32],  # [nw+1] (exclusive prefix of counts)
    world_element_count: wp.array[wp.int32],  # [nw] (raw per-world count)
    world_elements: wp.array[wp.int32],  # [total] flat cid stream, sorted by world
    # graph data
    elements: wp.array[ElementInteractionData],
    adjacency_end: wp.array[wp.int32],  # [num_bodies]
    vertex_to_elements: wp.array[wp.int32],  # [cap * MAX_BODIES]
    packed_priorities: wp.array[wp.int32],  # [capacity] (cost << 24) | (random & 0xFFFFFF)
    max_colors: wp.int32,
    # scratch (caller zeros each step)
    assigned: wp.array[wp.int32],  # [capacity] 0 unassigned, (c+1) = coloured
    # outputs
    world_element_ids_by_color: wp.array[wp.int32],  # [total] sorted-by-colour per world
    world_color_starts: wp.array2d[wp.int32],  # [nw, MAX_COLORS+1] per-world prefix
    world_num_colors: wp.array[wp.int32],  # [nw]
):
    """JP MIS coloring per world (one block per world). Each round picks
    local-priority maxima and commits them as the next colour, writing into
    world_element_ids_by_color via a tile-scan exclusive prefix."""
    block, lane = wp.tid()
    w = block
    base = world_element_offsets[w]
    count = world_element_count[w]

    if count == 0:
        if lane == wp.int32(0):
            world_num_colors[w] = wp.int32(0)
            world_color_starts[w, 0] = wp.int32(0)
        return

    # Phase 1: zero per-element assigned flags for this world's elements.
    stride = wp.block_dim()
    offset = wp.int32(0)
    while offset < count:
        slot = offset + lane
        if slot < count:
            eid = world_elements[base + slot]
            assigned[eid] = wp.int32(0)
        offset = offset + stride

    if lane == wp.int32(0):
        world_color_starts[w, 0] = wp.int32(0)

    sync_block()

    current_color = wp.int32(0)
    num_remaining = count
    color_base = wp.int32(0)

    while num_remaining > wp.int32(0) and current_color < max_colors:
        # Phase 2: find local maxima and commit them. All lanes run
        # the stride loop the same number of times so the
        # block-collective tile reduction/scan sees every lane at the
        # same point. Slot assignment uses ``tile_scan_exclusive``
        # (deterministic, depends only on ``committed_here``) rather
        # than an atomic cursor, at the same per-step cost.
        committed_this_round = wp.int32(0)
        offset = wp.int32(0)
        while offset < count:
            slot = offset + lane
            committed_here = wp.int32(0)
            committed_eid = wp.int32(0)
            if slot < count:
                eid = world_elements[base + slot]
                if assigned[eid] == wp.int32(0):
                    self_prio = _cost_biased_priority(packed_priorities, eid)
                    is_local_max = bool(True)
                    for j in range(MAX_BODIES):
                        if not is_local_max:
                            break
                        b = elements[eid].bodies[j]
                        if b < 0:
                            break
                        adj_start = wp.int32(0)
                        if b > 0:
                            adj_start = adjacency_end[b - 1]
                        adj_end_b = adjacency_end[b]
                        for k in range(adj_start, adj_end_b):
                            if not is_local_max:
                                break
                            neighbor = vertex_to_elements[k]
                            if neighbor == eid:
                                continue
                            a = assigned[neighbor]
                            # Settled in a prior colour -> skip
                            # (graph edge can't conflict).
                            if a != wp.int32(0) and a != current_color + wp.int32(1):
                                continue
                            if _cost_biased_priority(packed_priorities, neighbor) > self_prio:
                                is_local_max = bool(False)

                    if is_local_max:
                        assigned[eid] = current_color + wp.int32(1)
                        committed_here = wp.int32(1)
                        committed_eid = eid

            # Block-wide deterministic slot assignment for the lanes
            # that committed this iteration. ``tile_scan_exclusive``
            # turns the per-lane 0/1 ``committed_here`` flags into
            # per-lane prefix offsets; ``tile_sum`` gives the
            # iteration's total so we can advance the colour-base
            # offset for the next iteration.
            committed_tile = wp.tile(committed_here)
            iter_prefix = wp.tile_scan_exclusive(committed_tile)
            iter_total_tile = wp.tile_sum(committed_tile)
            iter_total = iter_total_tile[0]
            if committed_here == wp.int32(1):
                world_element_ids_by_color[base + color_base + committed_this_round + iter_prefix[lane]] = committed_eid
            committed_this_round = committed_this_round + iter_total
            offset = offset + stride

        sync_block()

        color_base = color_base + committed_this_round
        num_remaining = num_remaining - committed_this_round
        current_color = current_color + wp.int32(1)

        if lane == wp.int32(0):
            world_color_starts[w, current_color] = color_base

        if committed_this_round == wp.int32(0):
            break

    if lane == wp.int32(0):
        world_num_colors[w] = current_color


# All-ones int64; flips a forbidden-color mask without unary NOT (Warp's int64
# codegen is unreliable). Mirrors _FREE_COLOR_FLIP in graph_coloring_common.py.
_PER_WORLD_FREE_COLOR_FLIP = wp.constant(wp.int64(-1))


@functools.cache
def get_per_world_greedy_coloring_kernel(
    group_families: bool, mass_split_overflow: bool = False, spread_worlds: bool = False
):
    """Build the shared world-greedy colorer with optional family grouping.

    When ``spread_worlds`` is true, each world occupies its own warp so many
    independent serial passes can hide memory latency.

    Rows that exhaust the mask go into the final bucket. Regular PGS
    processes that bucket serially, while mass splitting assigns its rows
    private body state.
    """

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        # per-world bucketing (input from the two kernels above)
        world_element_offsets: wp.array[wp.int32],  # [nw+1] (exclusive prefix of counts)
        world_element_count: wp.array[wp.int32],  # [nw] (raw per-world count)
        world_elements: wp.array[wp.int32],  # [total] flat cid stream, sorted by world
        # graph data
        elements: wp.array[ElementInteractionData],
        element_family: wp.array[wp.int32],
        node_color_mask: wp.array[wp.uint64],  # one 64-color bit mask per body/particle
        max_colors: wp.int32,  # regular palette size
        # scratch
        assigned: wp.array[wp.int32],  # [capacity] one-based colour
        color_family_count: wp.array2d[wp.int32],  # [nw, (GREEDY_MAX_COLORS+1) * _PER_WORLD_FAST_FAMILIES]
        color_family_offsets: wp.array2d[wp.int32],  # [nw, (GREEDY_MAX_COLORS+1) * _PER_WORLD_FAST_FAMILIES]
        # outputs
        world_element_ids_by_color: wp.array[wp.int32],  # [total] sorted-by-colour per world
        world_color_starts: wp.array2d[wp.int32],  # [nw, MAX_COLORS+1] per-world prefix
        world_color_family_starts: wp.array2d[wp.int32],  # [nw, (GREEDY_MAX_COLORS+1) * _PER_WORLD_FAST_FAMILIES]
        world_num_colors: wp.array[wp.int32],  # [nw]
        overflow_flag: wp.array[wp.int32],  # [1] set if any world exceeds GREEDY_MAX_COLORS
    ):
        """Deterministic smallest-free-color greedy pass, one thread per world.

        RL workloads provide enough worlds to saturate the GPU without exposing
        the tiny graph inside each world as a cooperative block. Serial ownership
        removes MIS rounds, block barriers, and atomics while preserving parallel
        PGS correctness between body-disjoint colors.
        """
        tid = wp.tid()
        w = tid
        if wp.static(spread_worlds):
            if tid % wp.int32(32) != wp.int32(0):
                return
            w = tid / wp.int32(32)
        base = world_element_offsets[w]
        count = world_element_count[w]

        if count == 0:
            world_num_colors[w] = wp.int32(0)
            world_color_starts[w, 0] = wp.int32(0)
            return

        num_colors = wp.int32(0)
        offset = wp.int32(0)
        while offset < count:
            eid = world_elements[base + offset]
            forbidden_mask = wp.uint64(0)
            for j in range(MAX_BODIES):
                node = elements[eid].bodies[j]
                if node < wp.int32(0):
                    break
                forbidden_mask |= node_color_mask[node]

            color = _lowest_set_bit(wp.int64(forbidden_mask) ^ _PER_WORLD_FREE_COLOR_FLIP)
            if color < wp.int32(0) or color >= max_colors:
                color = max_colors
            # Smallest-free greedy produces a contiguous color range. Initialize
            # a bucket exactly once when its first element appears.
            if color >= num_colors:
                c = num_colors
                while c <= color:
                    family_base = c * wp.int32(_PER_WORLD_FAST_FAMILIES)
                    family_count = wp.int32(1)
                    if wp.static(group_families):
                        family_count = wp.int32(_PER_WORLD_FAST_FAMILIES)
                    for f in range(_PER_WORLD_FAST_FAMILIES):
                        if wp.int32(f) < family_count:
                            family_slot = family_base + wp.int32(f)
                            color_family_count[w, family_slot] = wp.int32(0)
                            color_family_offsets[w, family_slot] = wp.int32(0)
                            world_color_family_starts[w, family_slot] = wp.int32(0)
                    c += wp.int32(1)
                num_colors = color + wp.int32(1)

            assigned[eid] = color + wp.int32(1)
            if color < max_colors:
                color_bit = wp.uint64(1) << wp.uint64(color)
                for j in range(MAX_BODIES):
                    node = elements[eid].bodies[j]
                    if node < wp.int32(0):
                        break
                    node_color_mask[node] |= color_bit
            family = wp.int32(0)
            if wp.static(group_families):
                family = _element_fast_family(element_family[eid])
            family_slot = color * wp.int32(_PER_WORLD_FAST_FAMILIES) + family
            color_family_count[w, family_slot] += wp.int32(1)
            offset += wp.int32(1)

        # Build color/family prefixes, retaining one mutable cursor per family for
        # the deterministic scatter below.
        running = wp.int32(0)
        color = wp.int32(0)
        while color < num_colors:
            world_color_starts[w, color] = running
            family_base = color * wp.int32(_PER_WORLD_FAST_FAMILIES)
            family_count = wp.int32(1)
            if wp.static(group_families):
                family_count = wp.int32(_PER_WORLD_FAST_FAMILIES)
            family_running = wp.int32(0)
            for f in range(_PER_WORLD_FAST_FAMILIES):
                if wp.int32(f) < family_count:
                    family_slot = family_base + wp.int32(f)
                    family_start = running + family_running
                    color_family_offsets[w, family_slot] = family_start
                    world_color_family_starts[w, family_slot] = family_start
                    family_running += color_family_count[w, family_slot]
            running += family_running
            color += wp.int32(1)
        world_color_starts[w, num_colors] = running
        world_num_colors[w] = num_colors
        if wp.static(not mass_split_overflow) and num_colors > max_colors:
            wp.atomic_max(overflow_flag, 0, wp.int32(1))

        # Stable world/cid order inside every family bucket.
        offset = wp.int32(0)
        while offset < count:
            eid = world_elements[base + offset]
            color = assigned[eid] - wp.int32(1)
            family = wp.int32(0)
            if wp.static(group_families):
                family = _element_fast_family(element_family[eid])
            family_slot = color * wp.int32(_PER_WORLD_FAST_FAMILIES) + family
            local_slot = color_family_offsets[w, family_slot]
            color_family_offsets[w, family_slot] = local_slot + wp.int32(1)
            world_element_ids_by_color[base + local_slot] = eid
            offset += wp.int32(1)

    return kernel


# Fast-path single-block-per-world dispatchers. Each block walks its world's
# full CSR with __syncthreads between colours; same-colour cids never share a
# body so per-lane RMW is race-free.
#
# Multi-world fast-tail kernels.


def _lean_contact_prepare_func(*, patch_friction: bool, has_soft_contact_pd: bool):
    """Select the lean (no mass splitting, unpacked) contact prepare function."""
    if patch_friction:
        if has_soft_contact_pd:
            return contact_prepare_for_iteration_patch_lean
        return contact_prepare_for_iteration_patch_lean_no_soft_pd
    if has_soft_contact_pd:
        return contact_prepare_for_iteration_lean
    return contact_prepare_for_iteration_lean_no_soft_pd


@wp.func
def _joint_frozen(constraints: ConstraintContainer, bodies: BodyContainer, cid: wp.int32) -> bool:
    """Both endpoints are asleep or not dynamic, so the joint must not change them."""
    b0 = constraint_get_body1(constraints, cid)
    b1 = constraint_get_body2(constraints, cid)
    # Load the four fields together; the short-circuit tests would chain them.
    motion0 = bodies.motion_type[b0]
    motion1 = bodies.motion_type[b1]
    root0 = bodies.island_root[b0]
    root1 = bodies.island_root[b1]
    asleep0 = motion0 != MOTION_DYNAMIC or root0 >= 0
    asleep1 = motion1 != MOTION_DYNAMIC or root1 >= 0
    return asleep0 and asleep1


@functools.cache
def _make_joint_pgs_enabled_func(*, skip_frozen: bool, prepare: bool):
    """Build the per-joint PGS gate.

    Prepare phases run joints whose flag is nonzero; iterate phases only those
    flagged one. ``skip_frozen`` also skips joints whose endpoints are both asleep.
    """

    @wp.func
    def _joint_pgs_enabled(
        cid: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        constraints: ConstraintContainer,
        bodies: BodyContainer,
    ) -> bool:
        enabled = joint_pgs_enabled[cid]
        if wp.static(skip_frozen):
            # Sleeping islands keep their joint rows; solving them would move frozen bodies.
            if _joint_frozen(constraints, bodies, cid):
                return False
        if wp.static(prepare):
            return enabled != wp.int32(0)
        return enabled == wp.int32(1)

    return _joint_pgs_enabled


@functools.cache
def _make_multiworld_rigid_prepare_dispatch_func(
    *,
    has_joints: bool,
    has_contacts: bool,
    skip_joint_pgs: bool,
    has_soft_contact_pd: bool,
    cached_prepare: bool,
    enable_column_timers: bool,
    patch_friction: bool = False,
    direct_regular_colors: bool = False,
):
    """Generated rigid multi-world prepare dispatch."""

    _joint_pgs_enabled = _make_joint_pgs_enabled_func(skip_frozen=False, prepare=True)

    if cached_prepare:
        prepare_func = contact_cached_warmstart_lean
    else:
        prepare_func = _lean_contact_prepare_func(
            patch_friction=patch_friction, has_soft_contact_pd=has_soft_contact_pd
        )

    @wp.func
    def _dispatch_prepare_joint(
        constraints: ConstraintContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        copy_state: CopyStateContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        cid: wp.int32,
    ):
        t0 = wp.uint64(0)
        if wp.static(enable_column_timers):
            t0 = read_global_timer_ns()
        parallel_id = wp.int32(0)
        if wp.static(direct_regular_colors):
            parallel_id = wp.int32(-1)
        joint_constraint_prepare_inequality(
            constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, idt
        )
        if wp.static(enable_column_timers):
            constraint_accumulate_time_us(
                constraints, JOINT_CONSTRAINT_TIME_US_OFFSET, cid, elapsed_us(t0, read_global_timer_ns())
            )

    @wp.func
    def _dispatch_prepare_contact(
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        cc: ContactContainer,
        contacts: ContactViews,
        copy_state: CopyStateContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        local_cid: wp.int32,
    ):
        t0 = wp.uint64(0)
        if wp.static(enable_column_timers):
            t0 = read_global_timer_ns()
        prepare_func(
            contact_cols,
            local_cid,
            bodies,
            particles,
            num_bodies,
            idt,
            cc,
            contacts,
            copy_state,
            wp.int32(0),
        )
        if wp.static(enable_column_timers):
            contact_accumulate_time_us(contact_cols, local_cid, elapsed_us(t0, read_global_timer_ns()))

    @wp.func
    def _dispatch_prepare_cid(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        cc: ContactContainer,
        contacts: ContactViews,
        copy_state: CopyStateContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        cid: wp.int32,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
    ):
        if wp.static(has_joints and not has_contacts):
            if wp.static(not skip_joint_pgs):
                if _joint_pgs_enabled(cid, joint_pgs_enabled, constraints, bodies):
                    _dispatch_prepare_joint(constraints, bodies, particles, copy_state, num_bodies, idt, cid)
        elif cid < num_joints:
            if wp.static(not skip_joint_pgs):
                if _joint_pgs_enabled(cid, joint_pgs_enabled, constraints, bodies):
                    _dispatch_prepare_joint(constraints, bodies, particles, copy_state, num_bodies, idt, cid)
        else:
            local_cid = cid - num_joints
            _dispatch_prepare_contact(
                contact_cols,
                bodies,
                particles,
                cc,
                contacts,
                copy_state,
                num_bodies,
                idt,
                local_cid,
            )

    return _dispatch_prepare_cid, _dispatch_prepare_joint, _dispatch_prepare_contact


@functools.cache
def _make_multiworld_rigid_iterate_dispatch_funcs(
    *,
    has_joints: bool,
    has_contacts: bool,
    skip_joint_pgs: bool,
    has_sleeping: bool,
    has_soft_contact_pd: bool,
    enable_column_timers: bool,
    use_bias: bool,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
    direct_regular_colors: bool = False,
    contacts_owned: bool = False,
):
    """Generated rigid multi-world multi-sweep iterate dispatch.

    ``contacts_owned`` compiles out the contact solve for scenes whose
    contacts all belong to exact articulations (see
    :attr:`PhoenXWorld._trees_own_all_contacts`).
    """

    _joint_pgs_enabled = _make_joint_pgs_enabled_func(skip_frozen=False, prepare=False)

    if patch_friction:
        iterate_func = contact_iterate_patch_multi if has_soft_contact_pd else contact_iterate_patch_multi_no_soft_pd
    else:
        iterate_func = contact_iterate_multi if has_soft_contact_pd else contact_iterate_multi_no_soft_pd

    @wp.func
    def _dispatch_iterate_joint(
        constraints: ConstraintContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        copy_state: CopyStateContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        sor_boost: wp.float32,
        cid: wp.int32,
        num_sweeps: wp.int32,
    ):
        t0 = wp.uint64(0)
        if wp.static(enable_column_timers):
            t0 = read_global_timer_ns()
        parallel_id = wp.int32(0)
        if wp.static(direct_regular_colors):
            parallel_id = wp.int32(-1)
        # Whether any row impulse changed; bilateral blocks always count as a change.
        changed = wp.bool(wp.static(bilateral_joint_blocks))
        sweep = wp.int32(0)
        while sweep < num_sweeps:
            if wp.static(bilateral_joint_blocks):
                iterate_bilateral_joint_block(
                    constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, use_bias
                )
            row_changed = joint_constraint_iterate_inequality(
                constraints,
                cid,
                bodies,
                particles,
                copy_state,
                num_bodies,
                parallel_id,
                idt,
                sor_boost,
                use_bias,
            )
            changed = changed or row_changed
            sweep += wp.int32(1)
        if wp.static(enable_column_timers):
            constraint_accumulate_time_us(
                constraints, JOINT_CONSTRAINT_TIME_US_OFFSET, cid, elapsed_us(t0, read_global_timer_ns())
            )
        return changed

    @wp.func
    def _dispatch_iterate_contact(
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        cc: ContactContainer,
        contacts: ContactViews,
        copy_state: CopyStateContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        sor_boost: wp.float32,
        local_cid: wp.int32,
        num_sweeps: wp.int32,
    ):
        if wp.static(contacts_owned):
            return wp.bool(False)
        t0 = wp.uint64(0)
        if wp.static(enable_column_timers):
            t0 = read_global_timer_ns()
        skip_frozen = False
        if wp.static(has_sleeping):
            cb1 = contact_get_body1(contact_cols, local_cid)
            cb2 = contact_get_body2(contact_cols, local_cid)
            if cb1 >= 0 and cb1 < num_bodies and cb2 >= 0 and cb2 < num_bodies:
                fr1 = (bodies.motion_type[cb1] != MOTION_DYNAMIC) or (bodies.island_root[cb1] >= wp.int32(0))
                fr2 = (bodies.motion_type[cb2] != MOTION_DYNAMIC) or (bodies.island_root[cb2] >= wp.int32(0))
                if fr1 and fr2:
                    skip_frozen = True
        if not skip_frozen:
            iterate_func(
                contact_cols,
                local_cid,
                bodies,
                particles,
                num_bodies,
                idt,
                cc,
                contacts,
                use_bias,
                num_sweeps,
                copy_state,
                wp.int32(0),
                sor_boost,
            )
        if wp.static(enable_column_timers):
            contact_accumulate_time_us(contact_cols, local_cid, elapsed_us(t0, read_global_timer_ns()))
        # A solved contact counts as a change; owned and frozen ones stay untouched.
        return not skip_frozen and not contact_owned_elsewhere(contact_cols, local_cid)

    @wp.func
    def _dispatch_iterate_cid(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        cc: ContactContainer,
        contacts: ContactViews,
        copy_state: CopyStateContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        sor_boost: wp.float32,
        cid: wp.int32,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_sweeps: wp.int32,
    ):
        changed = wp.bool(False)
        if wp.static(has_joints and not has_contacts):
            if wp.static(not skip_joint_pgs):
                if _joint_pgs_enabled(cid, joint_pgs_enabled, constraints, bodies):
                    changed = _dispatch_iterate_joint(
                        constraints, bodies, particles, copy_state, num_bodies, idt, sor_boost, cid, num_sweeps
                    )
        elif cid < num_joints:
            if wp.static(not skip_joint_pgs):
                if _joint_pgs_enabled(cid, joint_pgs_enabled, constraints, bodies):
                    changed = _dispatch_iterate_joint(
                        constraints, bodies, particles, copy_state, num_bodies, idt, sor_boost, cid, num_sweeps
                    )
        else:
            changed = _dispatch_iterate_contact(
                contact_cols,
                bodies,
                particles,
                cc,
                contacts,
                copy_state,
                num_bodies,
                idt,
                sor_boost,
                cid - num_joints,
                num_sweeps,
            )
        return changed

    return _dispatch_iterate_cid, _dispatch_iterate_joint, _dispatch_iterate_contact


@wp.func
def _per_world_color_lanes(lane: int, stride: int, color: int, count: int, serialize_overflow: bool):
    # Only lane zero may mutate bodies in the final greedy bucket.
    if serialize_overflow and color == GREEDY_MAX_COLORS:
        return wp.where(lane == 0, 0, count), 1
    return lane, stride


@functools.cache
def _make_fast_tail_prepare_plus_iterate_kernel(
    *,
    has_joints: bool,
    has_contacts: bool,
    skip_joint_pgs: bool,
    has_sleeping: bool,
    has_soft_contact_pd: bool = False,
    cloth_support: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    cached_prepare: bool = False,
    enable_column_timers: bool = False,
    patch_friction: bool = False,
    fixed_tpw: int = 0,
    guard_tpw: bool = True,
    family_split: bool = False,
    serialize_overflow: bool = False,
    solve_joint_inner_sweeps: int = _FAST_TAIL_SOLVE_JOINT_INNER_SWEEPS,
    solve_contact_inner_sweeps: int = _FAST_TAIL_SOLVE_CONTACT_INNER_SWEEPS,
    solve_outer_iteration_chunk: int = _FAST_TAIL_SOLVE_OUTER_ITERATION_CHUNK,
):
    """Build the multi-world fused prepare + iterate fast-tail kernel."""
    (
        _dispatch_prepare_cid,
        _dispatch_prepare_joint,
        _dispatch_prepare_contact,
    ) = _make_multiworld_rigid_prepare_dispatch_func(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_soft_contact_pd=has_soft_contact_pd,
        cached_prepare=cached_prepare,
        enable_column_timers=enable_column_timers,
        patch_friction=patch_friction,
    )
    (
        _dispatch_iterate_cid,
        _dispatch_iterate_joint,
        _dispatch_iterate_contact,
    ) = _make_multiworld_rigid_iterate_dispatch_funcs(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        enable_column_timers=enable_column_timers,
        use_bias=True,
        patch_friction=patch_friction,
    )
    _dispatch_prepare_any_cid = None
    _dispatch_iterate_any_cid = None
    if cloth_support:
        _dispatch_prepare_any_cid = _make_singleworld_dispatch_func(
            cloth_support=cloth_support,
            enable_column_timers=enable_column_timers,
            soft_tet_neohookean=soft_tet_neohookean,
            deformable_families=deformable_families,
            has_joints=has_joints,
            skip_joint_pgs=skip_joint_pgs,
            has_mass_splitting=False,
            packed_contact_headers=False,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            is_prepare=True,
            is_cached_prepare=False,
            use_bias=True,
        )[0]
        _dispatch_iterate_any_cid = _make_singleworld_dispatch_func(
            cloth_support=cloth_support,
            enable_column_timers=enable_column_timers,
            soft_tet_neohookean=soft_tet_neohookean,
            deformable_families=deformable_families,
            has_joints=has_joints,
            skip_joint_pgs=skip_joint_pgs,
            has_mass_splitting=False,
            packed_contact_headers=False,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            is_prepare=False,
            is_cached_prepare=False,
            use_bias=True,
        )[0]

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        world_element_ids_by_color: wp.array[wp.int32],
        world_color_starts: wp.array2d[wp.int32],
        world_color_family_starts: wp.array2d[wp.int32],
        world_csr_offsets: wp.array[wp.int32],
        world_num_colors: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_iterations: wp.int32,
        num_worlds: wp.int32,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        tpw_buf: wp.array[wp.int32],
        copy_state: CopyStateContainer,
    ):
        tid = wp.tid()
        if wp.static(fixed_tpw > 0):
            if wp.static(guard_tpw):
                if tpw_buf[0] != wp.int32(fixed_tpw):
                    return
            tpw = wp.int32(fixed_tpw)
        else:
            tpw = tpw_buf[0]
        local_tid = tid % tpw
        world_id = tid / tpw
        if world_id >= num_worlds:
            return

        sync_mask = wp.uint32(0xFFFFFFFF)
        if wp.static(fixed_tpw == 8):
            warp_lane = tid & wp.int32(31)
            if warp_lane < wp.int32(8):
                sync_mask = wp.uint32(0x000000FF)
            elif warp_lane < wp.int32(16):
                sync_mask = wp.uint32(0x0000FF00)
            elif warp_lane < wp.int32(24):
                sync_mask = wp.uint32(0x00FF0000)
            else:
                sync_mask = wp.uint32(0xFF000000)
        elif wp.static(fixed_tpw == 16):
            if (tid & wp.int32(31)) < wp.int32(16):
                sync_mask = wp.uint32(0x0000FFFF)
            else:
                sync_mask = wp.uint32(0xFFFF0000)

        n_colors = world_num_colors[world_id]
        world_base = world_csr_offsets[world_id]

        # ---- Prepare phase ----------------------------------------
        c = wp.int32(0)
        while c < n_colors:
            start = world_base + world_color_starts[world_id, c]
            end = world_base + world_color_starts[world_id, c + 1]
            lane, stride = _per_world_color_lanes(local_tid, tpw, c, end - start, wp.static(serialize_overflow))

            if wp.static(family_split):
                family_base = c * wp.int32(_PER_WORLD_FAST_FAMILIES)
                if wp.static(cloth_support):
                    family = wp.int32(0)
                    while family < wp.int32(_PER_WORLD_FAST_FAMILIES):
                        family_start = world_base + world_color_family_starts[world_id, family_base + family]
                        family_end = end
                        if family + wp.int32(1) < wp.int32(_PER_WORLD_FAST_FAMILIES):
                            family_end = (
                                world_base + world_color_family_starts[world_id, family_base + family + wp.int32(1)]
                            )
                        family_count = family_end - family_start

                        base = lane
                        while base < family_count:
                            cid = world_element_ids_by_color[family_start + base]
                            _dispatch_prepare_any_cid(
                                constraints,
                                contact_cols,
                                bodies,
                                particles,
                                cc,
                                contacts,
                                copy_state,
                                num_joints,
                                joint_pgs_enabled,
                                num_cloth_triangles,
                                num_cloth_bending,
                                num_soft_tetrahedra,
                                num_soft_hexahedra,
                                num_bodies,
                                idt,
                                sor_boost,
                                cid,
                                family_start + base,
                                wp.int32(0),
                            )
                            base += stride
                        family += wp.int32(1)
                else:
                    joint_start = world_base + world_color_family_starts[world_id, family_base]
                    contact_start = world_base + world_color_family_starts[world_id, family_base + wp.int32(1)]
                    count_joints = contact_start - joint_start

                    if wp.static(not skip_joint_pgs):
                        base = lane
                        while base < count_joints:
                            cid = world_element_ids_by_color[joint_start + base]
                            if joint_pgs_enabled[cid] != wp.int32(0):
                                _dispatch_prepare_joint(
                                    constraints,
                                    bodies,
                                    particles,
                                    copy_state,
                                    num_bodies,
                                    idt,
                                    cid,
                                )
                            base += stride

                    count_contacts = end - contact_start
                    base = lane
                    while base < count_contacts:
                        cid = world_element_ids_by_color[contact_start + base]
                        _dispatch_prepare_contact(
                            contact_cols,
                            bodies,
                            particles,
                            cc,
                            contacts,
                            copy_state,
                            num_bodies,
                            idt,
                            cid - num_joints,
                        )
                        base += stride
            else:
                count = end - start
                base = lane
                while base < count:
                    cid = world_element_ids_by_color[start + base]
                    if wp.static(cloth_support):
                        _dispatch_prepare_any_cid(
                            constraints,
                            contact_cols,
                            bodies,
                            particles,
                            cc,
                            contacts,
                            copy_state,
                            num_joints,
                            joint_pgs_enabled,
                            num_cloth_triangles,
                            num_cloth_bending,
                            num_soft_tetrahedra,
                            num_soft_hexahedra,
                            num_bodies,
                            idt,
                            sor_boost,
                            cid,
                            start + base,
                            wp.int32(0),
                        )
                    else:
                        _dispatch_prepare_cid(
                            constraints,
                            contact_cols,
                            bodies,
                            particles,
                            cc,
                            contacts,
                            copy_state,
                            num_bodies,
                            idt,
                            cid,
                            num_joints,
                            joint_pgs_enabled,
                        )
                    base += stride

            sync_lane_mask(sync_mask)
            c += 1

        solve_outer_chunk = wp.int32(solve_outer_iteration_chunk)
        solve_outer_iterations = (num_iterations + solve_outer_chunk - wp.int32(1)) / solve_outer_chunk
        it_outer = wp.int32(0)
        while it_outer < solve_outer_iterations:
            c = wp.int32(0)
            while c < n_colors:
                color = c
                if (it_outer & wp.int32(1)) != wp.int32(0):
                    color = n_colors - wp.int32(1) - c
                start = world_base + world_color_starts[world_id, color]
                end = world_base + world_color_starts[world_id, color + 1]
                lane, stride = _per_world_color_lanes(local_tid, tpw, color, end - start, wp.static(serialize_overflow))
                count = end - start

                if wp.static(family_split):
                    family_base = color * wp.int32(_PER_WORLD_FAST_FAMILIES)
                    if wp.static(cloth_support):
                        family = wp.int32(0)
                        while family < wp.int32(_PER_WORLD_FAST_FAMILIES):
                            family_start = world_base + world_color_family_starts[world_id, family_base + family]
                            family_end = end
                            if family + wp.int32(1) < wp.int32(_PER_WORLD_FAST_FAMILIES):
                                family_end = (
                                    world_base + world_color_family_starts[world_id, family_base + family + wp.int32(1)]
                                )
                            family_count = family_end - family_start

                            base = lane
                            while base < family_count:
                                cid = world_element_ids_by_color[family_start + base]
                                _dispatch_iterate_any_cid(
                                    constraints,
                                    contact_cols,
                                    bodies,
                                    particles,
                                    cc,
                                    contacts,
                                    copy_state,
                                    num_joints,
                                    joint_pgs_enabled,
                                    num_cloth_triangles,
                                    num_cloth_bending,
                                    num_soft_tetrahedra,
                                    num_soft_hexahedra,
                                    num_bodies,
                                    idt,
                                    sor_boost,
                                    cid,
                                    family_start + base,
                                    wp.int32(0),
                                )
                                base += stride
                            family += wp.int32(1)
                    else:
                        joint_start = world_base + world_color_family_starts[world_id, family_base]
                        contact_start = world_base + world_color_family_starts[world_id, family_base + wp.int32(1)]
                        count_joints = contact_start - joint_start

                        if wp.static(not skip_joint_pgs):
                            base = lane
                            while base < count_joints:
                                cid = world_element_ids_by_color[joint_start + base]
                                if joint_pgs_enabled[cid] == wp.int32(1):
                                    _dispatch_iterate_joint(
                                        constraints,
                                        bodies,
                                        particles,
                                        copy_state,
                                        num_bodies,
                                        idt,
                                        sor_boost,
                                        cid,
                                        wp.int32(solve_joint_inner_sweeps),
                                    )
                                base += stride

                        count_contacts = end - contact_start
                        base = lane
                        while base < count_contacts:
                            cid = world_element_ids_by_color[contact_start + base]
                            local_cid = cid - num_joints
                            _dispatch_iterate_contact(
                                contact_cols,
                                bodies,
                                particles,
                                cc,
                                contacts,
                                copy_state,
                                num_bodies,
                                idt,
                                sor_boost,
                                local_cid,
                                wp.int32(solve_contact_inner_sweeps),
                            )
                            base += stride
                else:
                    base = lane
                    while base < count:
                        cid = world_element_ids_by_color[start + base]
                        if wp.static(cloth_support):
                            _dispatch_iterate_any_cid(
                                constraints,
                                contact_cols,
                                bodies,
                                particles,
                                cc,
                                contacts,
                                copy_state,
                                num_joints,
                                joint_pgs_enabled,
                                num_cloth_triangles,
                                num_cloth_bending,
                                num_soft_tetrahedra,
                                num_soft_hexahedra,
                                num_bodies,
                                idt,
                                sor_boost,
                                cid,
                                start + base,
                                wp.int32(0),
                            )
                        else:
                            if wp.static(has_joints and not has_contacts):
                                if wp.static(not skip_joint_pgs):
                                    if joint_pgs_enabled[cid] == wp.int32(1):
                                        _dispatch_iterate_joint(
                                            constraints,
                                            bodies,
                                            particles,
                                            copy_state,
                                            num_bodies,
                                            idt,
                                            sor_boost,
                                            cid,
                                            wp.int32(solve_joint_inner_sweeps),
                                        )
                            elif cid < num_joints:
                                if wp.static(not skip_joint_pgs):
                                    if joint_pgs_enabled[cid] == wp.int32(1):
                                        _dispatch_iterate_joint(
                                            constraints,
                                            bodies,
                                            particles,
                                            copy_state,
                                            num_bodies,
                                            idt,
                                            sor_boost,
                                            cid,
                                            wp.int32(solve_joint_inner_sweeps),
                                        )
                            else:
                                _dispatch_iterate_contact(
                                    contact_cols,
                                    bodies,
                                    particles,
                                    cc,
                                    contacts,
                                    copy_state,
                                    num_bodies,
                                    idt,
                                    sor_boost,
                                    cid - num_joints,
                                    wp.int32(solve_contact_inner_sweeps),
                                )
                        base += stride

                sync_lane_mask(sync_mask)
                c += 1

            it_outer += 1

    return kernel


@functools.cache
def _make_fast_tail_relax_kernel(
    *,
    has_joints: bool,
    has_contacts: bool,
    skip_joint_pgs: bool,
    has_sleeping: bool,
    has_soft_contact_pd: bool = False,
    cloth_support: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    enable_column_timers: bool = False,
    patch_friction: bool = False,
    fixed_tpw: int = 0,
    guard_tpw: bool = True,
    family_split: bool = False,
    serialize_overflow: bool = False,
    use_bias: bool = False,
    contacts_owned: bool = False,
):
    """Build a multi-world iterate kernel with global color sweep order."""
    (
        _dispatch_iterate_cid,
        _dispatch_iterate_joint,
        _dispatch_iterate_contact,
    ) = _make_multiworld_rigid_iterate_dispatch_funcs(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        enable_column_timers=enable_column_timers,
        use_bias=use_bias,
        patch_friction=patch_friction,
        contacts_owned=contacts_owned,
    )
    _dispatch_relax_any_cid = None
    if cloth_support:
        _dispatch_relax_any_cid = _make_singleworld_dispatch_func(
            cloth_support=cloth_support,
            enable_column_timers=enable_column_timers,
            soft_tet_neohookean=soft_tet_neohookean,
            deformable_families=deformable_families,
            has_joints=has_joints,
            skip_joint_pgs=skip_joint_pgs,
            has_mass_splitting=False,
            packed_contact_headers=False,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            is_prepare=False,
            is_cached_prepare=False,
            use_bias=use_bias,
        )[0]

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        sor_boost: wp.float32,
        world_element_ids_by_color: wp.array[wp.int32],
        world_color_starts: wp.array2d[wp.int32],
        world_color_family_starts: wp.array2d[wp.int32],
        world_csr_offsets: wp.array[wp.int32],
        world_num_colors: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_iterations: wp.int32,
        iteration_offset: wp.int32,
        num_worlds: wp.int32,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        tpw_buf: wp.array[wp.int32],
        copy_state: CopyStateContainer,
        idle_skip: wp.bool,
        sweep_dirty: wp.array[wp.int32],
        world_changed_in: wp.array[wp.int32],
        world_changed_out: wp.array[wp.int32],
        sweep_changed: wp.array[wp.int32],
    ):
        tid = wp.tid()
        if wp.static(fixed_tpw > 0):
            if wp.static(guard_tpw):
                if tpw_buf[0] != wp.int32(fixed_tpw):
                    return
            tpw = wp.int32(fixed_tpw)
        else:
            tpw = tpw_buf[0]
        local_tid = tid % tpw
        world_id = tid / tpw
        if world_id >= num_worlds:
            return

        # A world whose previous sweep changed no row impulse, with no direct
        # correction since, is at a fixed point of this sweep: skip it.
        if idle_skip:
            if sweep_dirty[0] == wp.int32(0) and world_changed_in[world_id] == wp.int32(0):
                if local_tid == wp.int32(0):
                    world_changed_out[world_id] = wp.int32(0)
                return
        if local_tid == wp.int32(0) and world_changed_out.shape[0] > 0:
            world_changed_out[world_id] = wp.int32(0)
        changed = wp.bool(False)
        if wp.static(cloth_support):
            changed = wp.bool(True)

        sync_mask = wp.uint32(0xFFFFFFFF)
        if wp.static(fixed_tpw == 8):
            warp_lane = tid & wp.int32(31)
            if warp_lane < wp.int32(8):
                sync_mask = wp.uint32(0x000000FF)
            elif warp_lane < wp.int32(16):
                sync_mask = wp.uint32(0x0000FF00)
            elif warp_lane < wp.int32(24):
                sync_mask = wp.uint32(0x00FF0000)
            else:
                sync_mask = wp.uint32(0xFF000000)
        elif wp.static(fixed_tpw == 16):
            if (tid & wp.int32(31)) < wp.int32(16):
                sync_mask = wp.uint32(0x0000FFFF)
            else:
                sync_mask = wp.uint32(0xFFFF0000)

        n_colors = world_num_colors[world_id]
        world_base = world_csr_offsets[world_id]

        relax_iterations = num_iterations
        sweeps_per_dispatch = wp.int32(1)

        # Every relax iteration visits all colors once before any color
        # repeats, matching the solve-phase PGS ordering.
        it = wp.int32(0)
        while it < relax_iterations:
            c = wp.int32(0)
            while c < n_colors:
                color = c
                if ((it + iteration_offset) & wp.int32(1)) != wp.int32(0):
                    color = n_colors - wp.int32(1) - c
                start = world_base + world_color_starts[world_id, color]
                end = world_base + world_color_starts[world_id, color + 1]
                lane, stride = _per_world_color_lanes(local_tid, tpw, color, end - start, wp.static(serialize_overflow))
                if wp.static(family_split):
                    family_base = color * wp.int32(_PER_WORLD_FAST_FAMILIES)
                    if wp.static(cloth_support):
                        family = wp.int32(0)
                        while family < wp.int32(_PER_WORLD_FAST_FAMILIES):
                            family_start = world_base + world_color_family_starts[world_id, family_base + family]
                            family_end = end
                            if family + wp.int32(1) < wp.int32(_PER_WORLD_FAST_FAMILIES):
                                family_end = (
                                    world_base + world_color_family_starts[world_id, family_base + family + wp.int32(1)]
                                )
                            family_count = family_end - family_start

                            base = lane
                            while base < family_count:
                                cid = world_element_ids_by_color[family_start + base]
                                _dispatch_relax_any_cid(
                                    constraints,
                                    contact_cols,
                                    bodies,
                                    particles,
                                    cc,
                                    contacts,
                                    copy_state,
                                    num_joints,
                                    joint_pgs_enabled,
                                    num_cloth_triangles,
                                    num_cloth_bending,
                                    num_soft_tetrahedra,
                                    num_soft_hexahedra,
                                    num_bodies,
                                    idt,
                                    sor_boost,
                                    cid,
                                    family_start + base,
                                    wp.int32(0),
                                )
                                base += stride
                            family += wp.int32(1)
                    else:
                        joint_start = world_base + world_color_family_starts[world_id, family_base]
                        contact_start = world_base + world_color_family_starts[world_id, family_base + wp.int32(1)]
                        count_joints = contact_start - joint_start

                        if wp.static(not skip_joint_pgs):
                            base = lane
                            while base < count_joints:
                                cid = world_element_ids_by_color[joint_start + base]
                                if joint_pgs_enabled[cid] == wp.int32(1):
                                    joint_changed = _dispatch_iterate_joint(
                                        constraints,
                                        bodies,
                                        particles,
                                        copy_state,
                                        num_bodies,
                                        idt,
                                        sor_boost,
                                        cid,
                                        sweeps_per_dispatch,
                                    )
                                    changed = changed or joint_changed
                                base += stride

                        count_contacts = end - contact_start
                        base = lane
                        while base < count_contacts:
                            cid = world_element_ids_by_color[contact_start + base]
                            local_cid = cid - num_joints
                            contact_changed = _dispatch_iterate_contact(
                                contact_cols,
                                bodies,
                                particles,
                                cc,
                                contacts,
                                copy_state,
                                num_bodies,
                                idt,
                                sor_boost,
                                local_cid,
                                sweeps_per_dispatch,
                            )
                            changed = changed or contact_changed
                            base += stride
                else:
                    count = end - start

                    base = lane
                    while base < count:
                        cid = world_element_ids_by_color[start + base]
                        if wp.static(cloth_support):
                            _dispatch_relax_any_cid(
                                constraints,
                                contact_cols,
                                bodies,
                                particles,
                                cc,
                                contacts,
                                copy_state,
                                num_joints,
                                joint_pgs_enabled,
                                num_cloth_triangles,
                                num_cloth_bending,
                                num_soft_tetrahedra,
                                num_soft_hexahedra,
                                num_bodies,
                                idt,
                                sor_boost,
                                cid,
                                start + base,
                                wp.int32(0),
                            )
                        else:
                            cid_changed = _dispatch_iterate_cid(
                                constraints,
                                contact_cols,
                                bodies,
                                particles,
                                cc,
                                contacts,
                                copy_state,
                                num_bodies,
                                idt,
                                sor_boost,
                                cid,
                                num_joints,
                                joint_pgs_enabled,
                                sweeps_per_dispatch,
                            )
                            changed = changed or cid_changed
                        base += stride

                sync_lane_mask(sync_mask)
                c += 1
            it += wp.int32(1)
        if changed and world_changed_out.shape[0] > 0:
            world_changed_out[world_id] = wp.int32(1)
        # Whether anything a direct right-hand side reads changed since the previous one.
        if sweep_changed.shape[0] > 0 and (changed or sweep_dirty[0] != wp.int32(0)):
            sweep_changed[0] = wp.int32(1)

    return kernel


@functools.cache
def _make_block_world_prepare_plus_iterate_kernel(
    *,
    has_joints: bool,
    has_contacts: bool,
    skip_joint_pgs: bool,
    has_sleeping: bool,
    has_soft_contact_pd: bool = False,
    patch_friction: bool = False,
    cached_prepare: bool = False,
    enable_column_timers: bool = False,
    block_dim: int = 128,
    serialize_overflow: bool = False,
    solve_inner_sweeps: int = 1,
):
    """Build a multi-world kernel where one physical block owns one world."""
    (
        _dispatch_prepare_cid,
        _dispatch_prepare_joint,
        _dispatch_prepare_contact,
    ) = _make_multiworld_rigid_prepare_dispatch_func(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_soft_contact_pd=has_soft_contact_pd,
        cached_prepare=cached_prepare,
        enable_column_timers=enable_column_timers,
        patch_friction=patch_friction,
    )
    (
        _dispatch_iterate_cid,
        _dispatch_iterate_joint,
        _dispatch_iterate_contact,
    ) = _make_multiworld_rigid_iterate_dispatch_funcs(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        enable_column_timers=enable_column_timers,
        use_bias=True,
        patch_friction=patch_friction,
    )

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        world_element_ids_by_color: wp.array[wp.int32],
        world_color_starts: wp.array2d[wp.int32],
        world_csr_offsets: wp.array[wp.int32],
        world_num_colors: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_iterations: wp.int32,
        num_worlds: wp.int32,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_bodies: wp.int32,
        copy_state: CopyStateContainer,
    ):
        tid = wp.tid()
        local_tid = tid % wp.int32(block_dim)
        world_id = tid / wp.int32(block_dim)
        if world_id >= num_worlds:
            return

        n_colors = world_num_colors[world_id]
        world_base = world_csr_offsets[world_id]

        c = wp.int32(0)
        while c < n_colors:
            start = world_base + world_color_starts[world_id, c]
            end = world_base + world_color_starts[world_id, c + wp.int32(1)]
            lane, stride = _per_world_color_lanes(
                local_tid, wp.int32(block_dim), c, end - start, wp.static(serialize_overflow)
            )
            count = end - start
            base = lane
            while base < count:
                cid = world_element_ids_by_color[start + base]
                _dispatch_prepare_cid(
                    constraints,
                    contact_cols,
                    bodies,
                    particles,
                    cc,
                    contacts,
                    copy_state,
                    num_bodies,
                    idt,
                    cid,
                    num_joints,
                    joint_pgs_enabled,
                )
                base += stride

            if wp.static(block_dim == 32):
                sync_lanes()
            else:
                sync_block()
            c += wp.int32(1)

        # Outer rounds run ``solve_inner_sweeps`` register-cached sweeps per
        # dispatch; a final short round mops up any remainder so the total
        # sweep count always equals ``num_iterations``. ``sweeps`` is uniform
        # across the block, so the per-colour barriers stay collective.
        done_sweeps = wp.int32(0)
        while done_sweeps < num_iterations:
            sweeps = wp.int32(solve_inner_sweeps)
            if done_sweeps + sweeps > num_iterations:
                sweeps = num_iterations - done_sweeps
            c = wp.int32(0)
            while c < n_colors:
                color = c
                if (done_sweeps & wp.int32(1)) != wp.int32(0):
                    color = n_colors - wp.int32(1) - c
                start = world_base + world_color_starts[world_id, color]
                end = world_base + world_color_starts[world_id, color + wp.int32(1)]
                lane, stride = _per_world_color_lanes(
                    local_tid, wp.int32(block_dim), color, end - start, wp.static(serialize_overflow)
                )

                count = end - start
                base = lane
                while base < count:
                    cid = world_element_ids_by_color[start + base]
                    _dispatch_iterate_cid(
                        constraints,
                        contact_cols,
                        bodies,
                        particles,
                        cc,
                        contacts,
                        copy_state,
                        num_bodies,
                        idt,
                        sor_boost,
                        cid,
                        num_joints,
                        joint_pgs_enabled,
                        sweeps,
                    )
                    base += stride

                if wp.static(block_dim == 32):
                    sync_lanes()
                else:
                    sync_block()
                c += wp.int32(1)
            done_sweeps += sweeps

    return kernel


@functools.cache
def _make_block_world_relax_kernel(
    *,
    has_joints: bool,
    has_contacts: bool,
    skip_joint_pgs: bool,
    has_sleeping: bool,
    has_soft_contact_pd: bool = False,
    patch_friction: bool = False,
    enable_column_timers: bool = False,
    block_dim: int = 128,
    serialize_overflow: bool = False,
    use_bias: bool = False,
    contacts_owned: bool = False,
):
    """Build a multi-world iterate kernel with one block per world."""
    (
        _dispatch_iterate_cid,
        _dispatch_iterate_joint,
        _dispatch_iterate_contact,
    ) = _make_multiworld_rigid_iterate_dispatch_funcs(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        enable_column_timers=enable_column_timers,
        use_bias=use_bias,
        patch_friction=patch_friction,
        contacts_owned=contacts_owned,
    )

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        sor_boost: wp.float32,
        world_element_ids_by_color: wp.array[wp.int32],
        world_color_starts: wp.array2d[wp.int32],
        world_csr_offsets: wp.array[wp.int32],
        world_num_colors: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_iterations: wp.int32,
        iteration_offset: wp.int32,
        num_worlds: wp.int32,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        copy_state: CopyStateContainer,
        idle_skip: wp.bool,
        sweep_dirty: wp.array[wp.int32],
        world_changed_in: wp.array[wp.int32],
        world_changed_out: wp.array[wp.int32],
        sweep_changed: wp.array[wp.int32],
    ):
        tid = wp.tid()
        local_tid = tid % wp.int32(block_dim)
        world_id = tid / wp.int32(block_dim)
        if world_id >= num_worlds:
            return

        # A world whose previous sweep changed no row impulse, with no direct
        # correction since, is at a fixed point of this sweep: skip it.
        if idle_skip:
            if sweep_dirty[0] == wp.int32(0) and world_changed_in[world_id] == wp.int32(0):
                if local_tid == wp.int32(0):
                    world_changed_out[world_id] = wp.int32(0)
                return
        if local_tid == wp.int32(0) and world_changed_out.shape[0] > 0:
            world_changed_out[world_id] = wp.int32(0)
        changed = wp.bool(False)

        n_colors = world_num_colors[world_id]
        world_base = world_csr_offsets[world_id]

        # Alternate forward and reverse color order between iterations.
        it = wp.int32(0)
        while it < num_iterations:
            c = wp.int32(0)
            while c < n_colors:
                color = c
                if ((it + iteration_offset) & wp.int32(1)) != wp.int32(0):
                    color = n_colors - wp.int32(1) - c
                start = world_base + world_color_starts[world_id, color]
                end = world_base + world_color_starts[world_id, color + wp.int32(1)]
                lane, stride = _per_world_color_lanes(
                    local_tid, wp.int32(block_dim), color, end - start, wp.static(serialize_overflow)
                )

                count = end - start
                base = lane
                while base < count:
                    cid = world_element_ids_by_color[start + base]
                    cid_changed = _dispatch_iterate_cid(
                        constraints,
                        contact_cols,
                        bodies,
                        particles,
                        cc,
                        contacts,
                        copy_state,
                        num_bodies,
                        idt,
                        sor_boost,
                        cid,
                        num_joints,
                        joint_pgs_enabled,
                        wp.int32(1),
                    )
                    changed = changed or cid_changed
                    base += stride

                if wp.static(block_dim == 32):
                    sync_lanes()
                else:
                    sync_block()
                c += wp.int32(1)
            it += wp.int32(1)
        if changed and world_changed_out.shape[0] > 0:
            world_changed_out[world_id] = wp.int32(1)
        # Whether anything a direct right-hand side reads changed since the previous one.
        if sweep_changed.shape[0] > 0 and (changed or sweep_dirty[0] != wp.int32(0)):
            sweep_changed[0] = wp.int32(1)

    return kernel


# Fast-tail kernels are built lazily so only the scene-specific
# revolute/generic variant gets compiled.


@wp.kernel(enable_backward=False, module="unique")
def _zero_constraint_time_us_kernel(
    constraints: ConstraintContainer,
    num_active: wp.array[wp.int32],
    joint_off: wp.int32,
    cloth_tri_off: wp.int32,
    cloth_bend_off: wp.int32,
    soft_tet_off: wp.int32,
    soft_hex_off: wp.int32,
    num_joints: wp.int32,
    num_cloth_triangles: wp.int32,
    num_cloth_bending: wp.int32,
    num_soft_tetrahedra: wp.int32,
    num_soft_hexahedra: wp.int32,
):
    """Zero every constraint column's ``time_us`` slot at step start.

    Walks ``[0, num_active)`` once and selects the correct per-schema
    dword offset from the constraint-type tag (dword 0)."""
    cid = wp.tid()
    total = num_active[0]
    if cid >= total:
        return
    if cid < num_joints:
        off = joint_off
    elif cid < num_joints + num_cloth_triangles:
        off = cloth_tri_off
    elif cid < num_joints + num_cloth_triangles + num_cloth_bending:
        off = cloth_bend_off
    elif cid < num_joints + num_cloth_triangles + num_cloth_bending + num_soft_tetrahedra:
        off = soft_tet_off
    elif cid < num_joints + num_cloth_triangles + num_cloth_bending + num_soft_tetrahedra + num_soft_hexahedra:
        off = soft_hex_off
    else:
        return
    constraints.data[off, cid] = wp.float32(0.0)


@wp.kernel(enable_backward=False, module="unique")
def _zero_contact_time_us_kernel(
    contact_cols: ContactColumnContainer,
    num_columns: wp.int32,
    off: wp.int32,
):
    """Zero every contact column's ``time_us`` slot at step start."""
    local_cid = wp.tid()
    if local_cid >= num_columns:
        return
    contact_cols.data[off, local_cid] = wp.float32(0.0)


@wp.kernel(enable_backward=False, module="unique")
def _reduce_constraint_time_us_kernel(
    constraints: ConstraintContainer,
    joint_off: wp.int32,
    cloth_tri_off: wp.int32,
    cloth_bend_off: wp.int32,
    soft_tet_off: wp.int32,
    soft_hex_off: wp.int32,
    num_joints: wp.int32,
    num_cloth_triangles: wp.int32,
    num_cloth_bending: wp.int32,
    num_soft_tetrahedra: wp.int32,
    num_soft_hexahedra: wp.int32,
    totals: wp.array[wp.float32],
):
    """Atomic-sum every constraint column's ``time_us`` slot into
    ``totals[0..5]`` = (joints, cloth_tri, cloth_bend, soft_tet, contacts, soft_hex).

    Slot 4 (contacts) is filled by :func:`_reduce_contact_time_us_kernel`."""
    cid = wp.tid()
    if cid < num_joints:
        wp.atomic_add(totals, 0, constraints.data[joint_off, cid])
    elif cid < num_joints + num_cloth_triangles:
        wp.atomic_add(totals, 1, constraints.data[cloth_tri_off, cid])
    elif cid < num_joints + num_cloth_triangles + num_cloth_bending:
        wp.atomic_add(totals, 2, constraints.data[cloth_bend_off, cid])
    elif cid < num_joints + num_cloth_triangles + num_cloth_bending + num_soft_tetrahedra:
        wp.atomic_add(totals, 3, constraints.data[soft_tet_off, cid])
    elif cid < num_joints + num_cloth_triangles + num_cloth_bending + num_soft_tetrahedra + num_soft_hexahedra:
        wp.atomic_add(totals, 5, constraints.data[soft_hex_off, cid])


@wp.kernel(enable_backward=False, module="unique")
def _reduce_contact_time_us_kernel(
    contact_cols: ContactColumnContainer,
    num_columns: wp.int32,
    off: wp.int32,
    totals: wp.array[wp.float32],
):
    """Atomic-sum every contact column's ``time_us`` slot into
    ``totals[4]``."""
    local_cid = wp.tid()
    if local_cid >= num_columns:
        return
    wp.atomic_add(totals, 4, contact_cols.data[off, local_cid])


def get_block_world_kernel(
    *,
    kind: str,
    contacts_owned: bool = False,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_sleeping: bool = False,
    has_soft_contact_pd: bool = False,
    patch_friction: bool = False,
    cached_prepare: bool = False,
    enable_column_timers: bool = False,
    serialize_overflow: bool = False,
    block_dim: int = 128,
    solve_inner_sweeps: int = 1,
):
    """Lazy block-per-world kernel builder.

    ``kind`` is ``"prepare_plus_iterate"``, ``"iterate"``, or ``"relax"``.
    This scheduler is intended for multi-world rigid scenes where one block
    can keep a world's colors busy without the short lane groups used by fast-tail.
    """
    if kind == "prepare_plus_iterate":
        return _make_block_world_prepare_plus_iterate_kernel(
            has_joints=has_joints,
            has_contacts=has_contacts,
            skip_joint_pgs=skip_joint_pgs,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            patch_friction=patch_friction,
            cached_prepare=cached_prepare,
            enable_column_timers=enable_column_timers,
            serialize_overflow=serialize_overflow,
            block_dim=block_dim,
            solve_inner_sweeps=solve_inner_sweeps,
        )
    if kind in ("iterate", "relax"):
        return _make_block_world_relax_kernel(
            has_joints=has_joints,
            has_contacts=has_contacts,
            skip_joint_pgs=skip_joint_pgs,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            patch_friction=patch_friction,
            enable_column_timers=enable_column_timers,
            serialize_overflow=serialize_overflow,
            block_dim=block_dim,
            use_bias=kind == "iterate",
            contacts_owned=contacts_owned,
        )
    raise ValueError(f"unknown block-world kernel kind: {kind!r}")


def get_fast_tail_kernel(
    *,
    kind: str,
    contacts_owned: bool = False,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_sleeping: bool = False,
    has_soft_contact_pd: bool = False,
    cloth_support: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    cached_prepare: bool = False,
    enable_column_timers: bool = False,
    serialize_overflow: bool = False,
    patch_friction: bool = False,
    fixed_tpw: int = 0,
    guard_tpw: bool = True,
    family_split: bool = False,
    solve_joint_inner_sweeps: int = _FAST_TAIL_SOLVE_JOINT_INNER_SWEEPS,
    solve_contact_inner_sweeps: int = _FAST_TAIL_SOLVE_CONTACT_INNER_SWEEPS,
    solve_outer_iteration_chunk: int = _FAST_TAIL_SOLVE_OUTER_ITERATION_CHUNK,
):
    """Lazy fast-tail kernel builder. ``kind`` is ``"prepare_plus_iterate"``,
    ``"iterate"``, or ``"relax"``. Each (kind, has_joints, has_contacts, has_sleeping, cached_prepare, enable_column_timers,
    fixed_tpw, guard_tpw) tuple is cached
    after first build by the underlying factory's ``functools.cache``. ``fixed_tpw=0``
    keeps the graph-capture-safe dynamic threads-per-world buffer read;
    ``guard_tpw`` keeps fixed variants selectable in auto mode."""
    if kind == "prepare_plus_iterate":
        return _make_fast_tail_prepare_plus_iterate_kernel(
            has_joints=has_joints,
            has_contacts=has_contacts,
            skip_joint_pgs=skip_joint_pgs,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            cloth_support=cloth_support,
            soft_tet_neohookean=soft_tet_neohookean,
            deformable_families=deformable_families,
            cached_prepare=cached_prepare,
            enable_column_timers=enable_column_timers,
            serialize_overflow=serialize_overflow,
            patch_friction=patch_friction,
            fixed_tpw=fixed_tpw,
            guard_tpw=guard_tpw,
            family_split=family_split,
            solve_joint_inner_sweeps=solve_joint_inner_sweeps,
            solve_contact_inner_sweeps=solve_contact_inner_sweeps,
            solve_outer_iteration_chunk=solve_outer_iteration_chunk,
        )
    if kind in ("iterate", "relax"):
        return _make_fast_tail_relax_kernel(
            has_joints=has_joints,
            has_contacts=has_contacts,
            skip_joint_pgs=skip_joint_pgs,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            cloth_support=cloth_support,
            soft_tet_neohookean=soft_tet_neohookean,
            deformable_families=deformable_families,
            enable_column_timers=enable_column_timers,
            serialize_overflow=serialize_overflow,
            patch_friction=patch_friction,
            fixed_tpw=fixed_tpw,
            guard_tpw=guard_tpw,
            family_split=family_split,
            use_bias=kind == "iterate",
            contacts_owned=contacts_owned,
        )
    raise ValueError(f"unknown fast-tail kernel kind: {kind!r}")


@wp.func
def _contact_soft_tet_active_nodes(
    cc: ContactContainer,
    contact_first: wp.int32,
    contact_count: wp.int32,
    is_side1: wp.bool,
):
    use0 = bool(False)
    use1 = bool(False)
    use2 = bool(False)
    use3 = bool(False)
    for i in range(contact_count):
        k = contact_first + i
        bary = cc_get_side1_bary(cc, k) if is_side1 else cc_get_side0_bary(cc, k)
        w0 = bary[0]
        w1 = bary[1]
        w2 = bary[2]
        w3 = wp.float32(1.0) - w0 - w1 - w2
        if w0 != wp.float32(0.0):
            use0 = bool(True)
        if w1 != wp.float32(0.0):
            use1 = bool(True)
        if w2 != wp.float32(0.0):
            use2 = bool(True)
        if w3 != wp.float32(0.0):
            use3 = bool(True)
    return use0, use1, use2, use3


@wp.func
def _rigid_graph_node(node: wp.int32, bodies: BodyContainer, preserve_kinematic: wp.int32):
    if node >= 0:
        if bodies.inverse_mass[node] == 0.0:
            if preserve_kinematic == 0 or bodies.motion_type[node] != MOTION_KINEMATIC:
                node = -1
        else:
            node = bodies.constraint_node[node]
    return node


@wp.func
def _particle_graph_node(node: wp.int32, particles: ParticleContainer, num_bodies: wp.int32):
    if node >= num_bodies and particles.inverse_mass[node - num_bodies] == 0.0:
        node = -1
    return node


@wp.func
def _contact_primary_graph_node(
    node: wp.int32,
    side_kind: wp.int32,
    use_node: wp.bool,
    bodies: BodyContainer,
    particles: ParticleContainer,
    num_bodies: wp.int32,
    preserve_kinematic: wp.int32,
):
    if node >= 0:
        if side_kind == wp.int32(SHAPE_ENDPOINT_KIND_SOFT_TETRAHEDRON) and not use_node:
            node = -1
        elif side_kind == wp.int32(SHAPE_ENDPOINT_KIND_RIGID):
            node = _rigid_graph_node(node, bodies, preserve_kinematic)
        else:
            if particles.inverse_mass[node - num_bodies] == 0.0:
                node = -1
    return node


@wp.func
def _contact_extra_graph_nodes(
    side_kind: wp.int32,
    extra: wp.vec3i,
    use1: wp.bool,
    use2: wp.bool,
    use3: wp.bool,
    particles: ParticleContainer,
    num_bodies: wp.int32,
):
    e0 = wp.int32(-1)
    e1 = wp.int32(-1)
    e2 = wp.int32(-1)
    if side_kind == wp.int32(SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE):
        e0 = _particle_graph_node(extra[0], particles, num_bodies)
        e1 = _particle_graph_node(extra[1], particles, num_bodies)
    elif side_kind == wp.int32(SHAPE_ENDPOINT_KIND_SOFT_TETRAHEDRON):
        if use1:
            e0 = extra[0]
        if use2:
            e1 = extra[1]
        if use3:
            e2 = extra[2]
        e0 = _particle_graph_node(e0, particles, num_bodies)
        e1 = _particle_graph_node(e1, particles, num_bodies)
        e2 = _particle_graph_node(e2, particles, num_bodies)
    return e0, e1, e2


@wp.func
def _element_data_compact2(v0: wp.int32, v1: wp.int32):
    s0 = wp.int32(-1)
    s1 = wp.int32(-1)
    if v0 >= 0:
        s0 = v0
    if v1 >= 0:
        if s0 < 0:
            s0 = v1
        else:
            s1 = v1
    return element_interaction_data_make(s0, s1, -1, -1, -1, -1, -1, -1)


@wp.func
def _element_data_compact3(v0: wp.int32, v1: wp.int32, v2: wp.int32):
    s0 = wp.int32(-1)
    s1 = wp.int32(-1)
    s2 = wp.int32(-1)
    cnt = wp.int32(0)
    for cand in range(3):
        v = v0
        if cand == 1:
            v = v1
        elif cand == 2:
            v = v2
        if v < 0:
            continue
        if cnt == 0:
            s0 = v
        elif cnt == 1:
            s1 = v
        else:
            s2 = v
        cnt = cnt + 1
    return element_interaction_data_make(s0, s1, s2, -1, -1, -1, -1, -1)


@wp.func
def _element_data_compact4(v0: wp.int32, v1: wp.int32, v2: wp.int32, v3: wp.int32):
    s0 = wp.int32(-1)
    s1 = wp.int32(-1)
    s2 = wp.int32(-1)
    s3 = wp.int32(-1)
    cnt = wp.int32(0)
    for cand in range(4):
        v = v0
        if cand == 1:
            v = v1
        elif cand == 2:
            v = v2
        elif cand == 3:
            v = v3
        if v < 0:
            continue
        if cnt == 0:
            s0 = v
        elif cnt == 1:
            s1 = v
        elif cnt == 2:
            s2 = v
        else:
            s3 = v
        cnt = cnt + 1
    return element_interaction_data_make(s0, s1, s2, s3, -1, -1, -1, -1)


@wp.func
def _element_data_compact8(
    v0: wp.int32,
    v1: wp.int32,
    v2: wp.int32,
    v3: wp.int32,
    v4: wp.int32,
    v5: wp.int32,
    v6: wp.int32,
    v7: wp.int32,
):
    s0 = wp.int32(-1)
    s1 = wp.int32(-1)
    s2 = wp.int32(-1)
    s3 = wp.int32(-1)
    s4 = wp.int32(-1)
    s5 = wp.int32(-1)
    s6 = wp.int32(-1)
    s7 = wp.int32(-1)
    cnt = wp.int32(0)
    for cand in range(8):
        v = v0
        if cand == 1:
            v = v1
        elif cand == 2:
            v = v2
        elif cand == 3:
            v = v3
        elif cand == 4:
            v = v4
        elif cand == 5:
            v = v5
        elif cand == 6:
            v = v6
        elif cand == 7:
            v = v7
        if v < 0:
            continue
        if cnt == 0:
            s0 = v
        elif cnt == 1:
            s1 = v
        elif cnt == 2:
            s2 = v
        elif cnt == 3:
            s3 = v
        elif cnt == 4:
            s4 = v
        elif cnt == 5:
            s5 = v
        elif cnt == 6:
            s6 = v
        else:
            s7 = v
        cnt = cnt + 1
    return element_interaction_data_make(s0, s1, s2, s3, s4, s5, s6, s7)


@wp.kernel(enable_backward=False)
def _initialize_rigid_topology_rebuild_kernel(
    num_constraints: wp.array[wp.int32],
    previous_num_constraints: wp.array[wp.int32],
    topology_rebuild: wp.array[wp.int32],
):
    n = num_constraints[0]
    rebuild = wp.int32(0)
    if previous_num_constraints[0] != n:
        rebuild = wp.int32(1)
    previous_num_constraints[0] = n
    topology_rebuild[0] = rebuild


@wp.func
def _record_rigid_topology(
    tid: wp.int32,
    body0: wp.int32,
    body1: wp.int32,
    previous_topology: wp.array[wp.int64],
    topology_rebuild: wp.array[wp.int32],
):
    key = (wp.int64(body0) << wp.int64(32)) | (wp.int64(body1) & wp.int64(0xFFFFFFFF))
    if previous_topology[tid] != key:
        wp.atomic_max(topology_rebuild, 0, wp.int32(1))
    previous_topology[tid] = key


@wp.kernel(enable_backward=False)
def _scan_blocks_int_kernel(
    source: wp.array[wp.int32],
    destination: wp.array[wp.int32],
    count: wp.int32,
    block_sums: wp.array[wp.int32],
    block_dim: wp.int32,
):
    block, lane = wp.tid()
    index = block * block_dim + lane
    value = wp.int32(0)
    if index < count:
        value = source[index]
    values = wp.tile(value)
    inclusive = wp.tile_scan_inclusive(values)
    if index < count:
        destination[index] = inclusive[lane]
    if lane == block_dim - wp.int32(1):
        block_sums[block] = inclusive[lane]


@wp.kernel(enable_backward=False)
def _add_scan_block_offsets_kernel(
    values: wp.array[wp.int32],
    count: wp.int32,
    block_prefix: wp.array[wp.int32],
    block_dim: wp.int32,
):
    index = wp.tid()
    block = index / block_dim
    if index < count and block > wp.int32(0):
        values[index] = values[index] + block_prefix[block - wp.int32(1)]


@wp.func
def _stable_contact_pair_priority(shape_a: wp.int32, shape_b: wp.int32) -> wp.int32:
    """Return a model-stable 24-bit priority for a contact shape pair."""
    lo = shape_a
    hi = shape_b
    if lo > hi:
        lo = shape_b
        hi = shape_a
    h = (lo + wp.int32(1)) * wp.int32(73856093)
    h = h ^ ((hi + wp.int32(1)) * wp.int32(19349663))
    h = h ^ (h >> wp.int32(13))
    h = h * wp.int32(83492791)
    return h & wp.int32(0x00FFFFFF)


@wp.func
def _contact_column_is_dormant(
    cc: ContactContainer,
    contacts: ContactViews,
    bodies: BodyContainer,
    b1: wp.int32,
    b2: wp.int32,
    contact_first: wp.int32,
    contact_count: wp.int32,
    dt: wp.float32,
    max_body_speed: wp.float32,
) -> wp.bool:
    """Whether no row of a rigid column can touch within a step of ``dt``.

    Every row must be unloaded and open by more than twice the distance the
    pair can close: its relative speed at the bodies' separation, the speed
    an impact within the step could give either body (at most the fastest
    body of the world), and a fall from rest. Such a column yields no impulse
    in this step, so the colored sweeps may skip it; it is decided again at
    every partition rebuild.
    """
    lever = wp.length(bodies.position[b2] - bodies.position[b1])
    speed = wp.length(bodies.velocity[b2] - bodies.velocity[b1]) + lever * (
        wp.length(bodies.angular_velocity[b1]) + wp.length(bodies.angular_velocity[b2])
    )
    speed += wp.float32(2.0) * max_body_speed
    reach = wp.float32(2.0) * (speed * dt + wp.float32(0.5 * 9.81) * dt * dt)
    pair_bodies = constraint_bodies_make(b1, b2)
    for i in range(contact_count):
        k = contact_first + i
        if (
            cc_get_normal_lambda(cc, k) != wp.float32(0.0)
            or cc_get_tangent1_lambda(cc, k) != wp.float32(0.0)
            or cc_get_tangent2_lambda(cc, k) != wp.float32(0.0)
        ):
            return False
        if contact_per_k_error_at(k, bodies, pair_bodies, cc, contacts)[0] <= reach:
            return False
    return True


@wp.kernel(enable_backward=False)
def max_body_speed_kernel(bodies: BodyContainer, num_bodies: wp.int32, max_speed: wp.array[wp.float32]):
    """Reduce the largest linear speed of the dynamic bodies into ``max_speed[0]``."""
    body = wp.tid()
    if body < num_bodies and bodies.motion_type[body] == MOTION_DYNAMIC:
        wp.atomic_max(max_speed, 0, wp.length(bodies.velocity[body]))


@wp.kernel(enable_backward=False, module="unique")
def _constraints_to_elements_kernel(
    constraints: ConstraintContainer,
    contact_cols: ContactColumnContainer,
    cc: ContactContainer,
    bodies: BodyContainer,
    particles: ParticleContainer,
    num_constraints: wp.array[wp.int32],
    num_joints: wp.int32,
    joint_pgs_enabled: wp.array[wp.int32],
    preserve_equality_island_edges: wp.int32,
    preserve_kinematic_island_edges: wp.int32,
    joint_coloring_priority: wp.int32,
    num_cloth_triangles: wp.int32,
    num_cloth_bending: wp.int32,
    num_soft_tetrahedra: wp.int32,
    num_soft_hexahedra: wp.int32,
    num_bodies: wp.int32,
    pair_source_idx: wp.array[wp.int32],
    pair_shape_a: wp.array[wp.int32],
    pair_shape_b: wp.array[wp.int32],
    random_values: wp.array[wp.int32],
    track_rigid_topology: wp.int32,
    separate_static_contacts: wp.int32,
    elements: wp.array[ElementInteractionData],
    element_family: wp.array[wp.int32],
    packed_priorities: wp.array[wp.int32],
    previous_topology: wp.array[wp.int64],
    topology_rebuild: wp.array[wp.int32],
    dormant_views: ContactViews,
    dormant_dt: wp.float32,
    max_body_speed: wp.array[wp.float32],
):
    """Project active constraints into ElementInteractionData. Static bodies
    collapse to -1; the dynamic body compacts to slot 0.

    Cloth-triangle, cloth-bending and soft-tetrahedron constraints
    emit 3- or 4-member elements with unified body-or-particle
    indices: rigid bodies live at ``[0, num_bodies)`` and particles at
    ``[num_bodies, num_bodies + num_particles)``. The partitioner sees
    the unified-index nodes uniformly so the same Jones-Plassmann /
    greedy coloring pass colours joints, contacts, cloth-triangles,
    cloth-bending, and soft-tetrahedra together.
    """
    tid = wp.tid()
    n = num_constraints[0]
    if tid >= n:
        return
    packed_priorities[tid] = _pack_constraint_priority(wp.int32(0), random_values[tid], False)
    if tid < num_joints:
        element_family[tid] = wp.int32(0)
        packed_priorities[tid] = _pack_constraint_priority(
            wp.int32(0),
            random_values[tid],
            joint_coloring_priority != wp.int32(0) and joint_pgs_enabled[tid] != wp.int32(0),
        )
        if joint_pgs_enabled[tid] == wp.int32(0) and preserve_equality_island_edges == wp.int32(0):
            elements[tid] = _element_data_compact2(wp.int32(-1), wp.int32(-1))
            if track_rigid_topology != wp.int32(0):
                _record_rigid_topology(tid, wp.int32(-1), wp.int32(-1), previous_topology, topology_rebuild)
            return
        b1 = constraint_get_body1(constraints, tid)
        b2 = constraint_get_body2(constraints, tid)
        b1 = _rigid_graph_node(b1, bodies, preserve_kinematic_island_edges)
        b2 = _rigid_graph_node(b2, bodies, preserve_kinematic_island_edges)
        elements[tid] = _element_data_compact2(b1, b2)
        if track_rigid_topology != wp.int32(0):
            _record_rigid_topology(tid, b1, b2, previous_topology, topology_rebuild)
        return
    if tid < num_joints + num_cloth_triangles:
        element_family[tid] = wp.int32(2)
        # Cloth-triangle: three unified-index particle endpoints already
        # stored in body1/body2/body3 (populate kernel did the +num_bodies
        # shift). Pinned particles (inverse_mass == 0) collapse to -1 so
        # the partitioner doesn't inflate adjacency for static anchors.
        b1 = constraint_get_body1(constraints, tid)
        b2 = constraint_get_body2(constraints, tid)
        b3 = read_int(constraints, _CLOTH_TRIANGLE_OFF_BODY3, tid)
        # Owned hinges add their opposite vertex across the triangle's edge.
        e0 = wp.int32(-1)
        e1 = wp.int32(-1)
        e2 = wp.int32(-1)
        for k in range(3):
            h = cloth_triangle_hinge(constraints, tid, wp.int32(k))
            if h >= wp.int32(0):
                o = constraint_get_body1(constraints, h)
                if o == b1 or o == b2 or o == b3:
                    o = constraint_get_body2(constraints, h)
                o = _particle_graph_node(o, particles, num_bodies)
                if k == 0:
                    e0 = o
                elif k == 1:
                    e1 = o
                else:
                    e2 = o
        b1 = _particle_graph_node(b1, particles, num_bodies)
        b2 = _particle_graph_node(b2, particles, num_bodies)
        b3 = _particle_graph_node(b3, particles, num_bodies)
        if e0 < wp.int32(0) and e1 < wp.int32(0) and e2 < wp.int32(0):
            elements[tid] = _element_data_compact3(b1, b2, b3)
        else:
            elements[tid] = _element_data_compact8(b1, b2, b3, e0, e1, e2, wp.int32(-1), wp.int32(-1))
        return
    if tid < num_joints + num_cloth_triangles + num_cloth_bending:
        element_family[tid] = wp.int32(3)
        if cloth_bending_is_owned(constraints, tid):
            # Solved inside its triangle's row; not a separate colour-graph node.
            elements[tid] = _element_data_compact4(wp.int32(-1), wp.int32(-1), wp.int32(-1), wp.int32(-1))
            return
        # Cloth-bending: 4 unified-index particle endpoints. body1 / body2
        # are the opposite vertices; body3 / body4 are the shared edge.
        b1 = constraint_get_body1(constraints, tid)
        b2 = constraint_get_body2(constraints, tid)
        b3 = read_int(constraints, _CLOTH_BENDING_OFF_BODY3, tid)
        b4 = read_int(constraints, _CLOTH_BENDING_OFF_BODY4, tid)
        b1 = _particle_graph_node(b1, particles, num_bodies)
        b2 = _particle_graph_node(b2, particles, num_bodies)
        b3 = _particle_graph_node(b3, particles, num_bodies)
        b4 = _particle_graph_node(b4, particles, num_bodies)
        elements[tid] = _element_data_compact4(b1, b2, b3, b4)
        return
    if tid < num_joints + num_cloth_triangles + num_cloth_bending + num_soft_tetrahedra:
        element_family[tid] = wp.int32(4)
        # Soft-tetrahedron: four unified-index particle endpoints stored
        # in body1/body2/body3/body4 (populate kernel did the +num_bodies
        # shift). Pinned particles collapse to -1 so the partitioner
        # doesn't inflate adjacency for static anchors.
        b1 = constraint_get_body1(constraints, tid)
        b2 = constraint_get_body2(constraints, tid)
        b3 = read_int(constraints, _SOFT_TET_OFF_BODY3, tid)
        b4 = read_int(constraints, _SOFT_TET_OFF_BODY4, tid)
        b1 = _particle_graph_node(b1, particles, num_bodies)
        b2 = _particle_graph_node(b2, particles, num_bodies)
        b3 = _particle_graph_node(b3, particles, num_bodies)
        b4 = _particle_graph_node(b4, particles, num_bodies)
        elements[tid] = _element_data_compact4(b1, b2, b3, b4)
        return
    if tid < num_joints + num_cloth_triangles + num_cloth_bending + num_soft_tetrahedra + num_soft_hexahedra:
        element_family[tid] = wp.int32(5)
        # Soft-hexahedron: 8 unified-index particle endpoints in body1..body8.
        # Pinned particles collapse to -1 (same convention as tet/cloth).
        # ElementInteractionData's vec8i slots fit a full hex without
        # compaction-overflow risk; we still compact -1s so the
        # partitioner's adjacency loop sees a contiguous prefix.
        h0 = constraint_get_body1(constraints, tid)
        h1 = constraint_get_body2(constraints, tid)
        h2 = read_int(constraints, _SOFT_HEX_OFF_BODY3, tid)
        h3 = read_int(constraints, _SOFT_HEX_OFF_BODY4, tid)
        h4 = read_int(constraints, _SOFT_HEX_OFF_BODY5, tid)
        h5 = read_int(constraints, _SOFT_HEX_OFF_BODY6, tid)
        h6 = read_int(constraints, _SOFT_HEX_OFF_BODY7, tid)
        h7 = read_int(constraints, _SOFT_HEX_OFF_BODY8, tid)
        h0 = _particle_graph_node(h0, particles, num_bodies)
        h1 = _particle_graph_node(h1, particles, num_bodies)
        h2 = _particle_graph_node(h2, particles, num_bodies)
        h3 = _particle_graph_node(h3, particles, num_bodies)
        h4 = _particle_graph_node(h4, particles, num_bodies)
        h5 = _particle_graph_node(h5, particles, num_bodies)
        h6 = _particle_graph_node(h6, particles, num_bodies)
        h7 = _particle_graph_node(h7, particles, num_bodies)
        elements[tid] = _element_data_compact8(h0, h1, h2, h3, h4, h5, h6, h7)
        return
    local_cid = tid - num_joints - num_cloth_triangles - num_cloth_bending - num_soft_tetrahedra - num_soft_hexahedra
    element_family[tid] = wp.int32(1)
    b1 = contact_get_body1(contact_cols, local_cid)
    b2 = contact_get_body2(contact_cols, local_cid)
    side0_kind = contact_get_side0_kind(contact_cols, local_cid)
    side1_kind = contact_get_side1_kind(contact_cols, local_cid)
    side0_extra = contact_get_side0_nodes_extra(contact_cols, local_cid)
    side1_extra = contact_get_side1_nodes_extra(contact_cols, local_cid)
    owner = wp.int32(-1)
    if separate_static_contacts != 0:
        if contact_cols.articulation_owner[local_cid] < wp.int32(0):
            owner = static_owner(contact_cols, local_cid, bodies)
        contact_cols.static_owner[local_cid] = owner
    if owner >= wp.int32(0):
        elements[tid] = _element_data_compact2(wp.int32(-1), wp.int32(-1))
        if track_rigid_topology != 0:
            _record_rigid_topology(tid, wp.int32(-1), wp.int32(-1), previous_topology, topology_rebuild)
        return

    contact_first = contact_get_contact_first(contact_cols, local_cid)
    contact_count = contact_get_contact_count(contact_cols, local_cid)
    if contact_cols.static_owner[local_cid] == CONTACT_COLUMN_DORMANT:
        contact_cols.static_owner[local_cid] = wp.int32(-1)
    if dormant_dt > wp.float32(0.0) and contact_count > 0 and contact_cols.articulation_owner[local_cid] < wp.int32(0):
        if (
            side0_kind == wp.int32(SHAPE_ENDPOINT_KIND_RIGID)
            and side1_kind == wp.int32(SHAPE_ENDPOINT_KIND_RIGID)
            and b1 >= 0
            and b2 >= 0
        ):
            if _contact_column_is_dormant(
                cc, dormant_views, bodies, b1, b2, contact_first, contact_count, dormant_dt, max_body_speed[0]
            ):
                # Out of the coloring: its bodies may share a color with it.
                contact_cols.static_owner[local_cid] = CONTACT_COLUMN_DORMANT
                elements[tid] = _element_data_compact2(wp.int32(-1), wp.int32(-1))
                if track_rigid_topology != 0:
                    _record_rigid_topology(tid, wp.int32(-1), wp.int32(-1), previous_topology, topology_rebuild)
                return
    pair = pair_source_idx[local_cid]
    priority_rand = _stable_contact_pair_priority(pair_shape_a[pair], pair_shape_b[pair])
    packed_priorities[tid] = _pack_constraint_priority(contact_count, priority_rand, False)
    side0_use0 = bool(True)
    side0_use1 = bool(True)
    side0_use2 = bool(True)
    side0_use3 = bool(True)
    side1_use0 = bool(True)
    side1_use1 = bool(True)
    side1_use2 = bool(True)
    side1_use3 = bool(True)
    if side0_kind == wp.int32(2):  # SOFT_TETRAHEDRON
        side0_use0, side0_use1, side0_use2, side0_use3 = _contact_soft_tet_active_nodes(
            cc, contact_first, contact_count, False
        )
    if side1_kind == wp.int32(2):  # SOFT_TETRAHEDRON
        side1_use0, side1_use1, side1_use2, side1_use3 = _contact_soft_tet_active_nodes(
            cc, contact_first, contact_count, True
        )

    # Resolve a unified-index node to ``-1`` when its inverse mass is
    # zero (anchored). The lookup container depends on the side's
    # kind: rigid -> bodies; cloth -> particles (subtract num_bodies
    # to land in the particle SoA). ``b < 0`` is the "no node" case
    # (rigid sides without a body, e.g. world-attached shapes).
    #
    # KINEMATIC rigid bodies have ``inverse_mass == 0`` (the solver
    # treats them as immovable rails) but we keep them as graph nodes
    # so the per-step sleeping pass can spot sleeping-vs-kinematic
    # contacts and wake the impacted island (e.g. a camera collider
    # moving into a sleeping stack). Pure STATIC bodies still
    # collapse to -1.
    b1 = _contact_primary_graph_node(
        b1, side0_kind, side0_use0, bodies, particles, num_bodies, preserve_kinematic_island_edges
    )
    b2 = _contact_primary_graph_node(
        b2, side1_kind, side1_use0, bodies, particles, num_bodies, preserve_kinematic_island_edges
    )

    # Resolve up to three extra nodes per side. Rigid sides leave all
    # extras at -1; cloth-tri sides populate two; soft-tet sides populate
    # only the nonzero-barycentric nodes the iterate can read or write.
    e0a, e0b, e0c = _contact_extra_graph_nodes(
        side0_kind, side0_extra, side0_use1, side0_use2, side0_use3, particles, num_bodies
    )
    e1a, e1b, e1c = _contact_extra_graph_nodes(
        side1_kind, side1_extra, side1_use1, side1_use2, side1_use3, particles, num_bodies
    )

    # Compact: drop -1s into a contiguous prefix (the partitioner's
    # adjacency loop stops on the first -1). Up to 8 nodes per contact:
    # tet-tet = 4+4; tet-cloth = 4+3; tet-rigid = 4+1; cloth-cloth =
    # 3+3; cloth-rigid = 3+1; rigid-rigid = 1+1.
    elements[tid] = _element_data_compact8(b1, b2, e0a, e0b, e0c, e1a, e1b, e1c)
    if track_rigid_topology != wp.int32(0):
        _record_rigid_topology(tid, b1, b2, previous_topology, topology_rebuild)


@wp.kernel(enable_backward=False)
def _collapse_direct_equality_elements_kernel(
    num_constraints: wp.array[wp.int32],
    num_joints: wp.int32,
    joint_pgs_enabled: wp.array[wp.int32],
    elements: wp.array[ElementInteractionData],
):
    """Remove equality-only island edges before graph coloring."""
    cid = wp.tid()
    if cid >= num_constraints[0] or cid >= num_joints:
        return
    if joint_pgs_enabled[cid] == wp.int32(0):
        elements[cid] = _element_data_compact2(wp.int32(-1), wp.int32(-1))


@wp.kernel(enable_backward=False)
def _constraint_gather_wrenches_kernel(
    constraints: ConstraintContainer,
    contact_cols: ContactColumnContainer,
    bodies: BodyContainer,
    num_constraints: wp.int32,
    num_joints: wp.int32,
    idt: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
    out: wp.array[wp.spatial_vector],
):
    """Per-cid world-frame wrench on ``body2``: ``top = force [N]``,
    ``bottom = torque [N·m]``. ``idt = 1 / substep_dt``."""
    cid = wp.tid()
    if cid >= num_constraints:
        return
    force = wp.vec3f(0.0, 0.0, 0.0)
    torque = wp.vec3f(0.0, 0.0, 0.0)
    if cid < num_joints:
        force, torque = joint_constraint_world_wrench(constraints, cid, idt)
    else:
        force, torque = contact_world_wrench(contact_cols, cid - num_joints, bodies, idt, cc, contacts)
    out[cid] = wp.spatial_vector(force, torque)


@wp.kernel(enable_backward=False)
def _constraint_gather_errors_kernel(
    constraints: ConstraintContainer,
    contact_cols: ContactColumnContainer,
    bodies: BodyContainer,
    num_constraints: wp.int32,
    num_joints: wp.int32,
    # out
    out: wp.array[wp.spatial_vector],
):
    """Per-cid position-level residual: top=linear [m], bottom=angular [rad]."""
    cid = wp.tid()
    if cid >= num_constraints:
        return
    zero = wp.spatial_vector(wp.vec3f(0.0, 0.0, 0.0), wp.vec3f(0.0, 0.0, 0.0))
    err = zero
    if cid < num_joints:
        err = joint_constraint_world_error(constraints, cid, bodies)
    else:
        err = contact_world_error(contact_cols, cid - num_joints)
    out[cid] = err


@wp.func
def _rotation_quaternion(omega: wp.vec3f, dt: wp.float32) -> wp.quatf:
    """Axis-angle rotation quaternion for ``omega * dt``. Unit norm by construction."""
    omega_len = wp.length(omega)
    theta = omega_len * dt
    if theta < 1.0e-9:
        return wp.quatf(0.0, 0.0, 0.0, 1.0)
    half = theta * 0.5
    s = wp.sin(half) / omega_len
    return wp.quatf(omega[0] * s, omega[1] * s, omega[2] * s, wp.cos(half))


@wp.kernel(enable_backward=False)
def _integrate_velocities_kernel(
    bodies: BodyContainer,
    dt: wp.float32,
):
    """Advance pose for dynamic bodies only. Kinematic bodies advance via
    lerp/slerp in :func:`_kinematic_interpolate_substep_kernel`."""
    i = wp.tid()
    mt = bodies.motion_type[i]
    if mt != MOTION_DYNAMIC:
        return
    # Sleeping bodies must not drift. They may carry a small residual
    # velocity (anywhere below the per-island sleep threshold) at the
    # moment ``island_root`` is stamped; integrating that for many
    # substeps would slide the whole sleeping island visibly.
    if bodies.island_root[i] >= wp.int32(0):
        return

    bodies.position[i] = bodies.position[i] + bodies.velocity[i] * dt

    # Integrate torque-free rotation with an implicit midpoint update. Contact
    # and external impulses have already changed omega, so preserve their
    # resulting world angular momentum while the anisotropic inertia rotates.
    q0 = bodies.orientation[i]
    inv_inertia0 = mat33_from_sym6(bodies.inverse_inertia_world[i])
    angular_momentum = wp.inverse(inv_inertia0) * bodies.angular_velocity[i]
    omega_mid = bodies.angular_velocity[i]
    for _ in range(3):
        q_half = wp.normalize(_rotation_quaternion(omega_mid, dt * wp.float32(0.5)) * q0)
        r_half = wp.quat_to_matrix(q_half)
        inv_inertia_half = rotate_inertia(r_half, bodies.inverse_inertia[i])
        omega_mid = inv_inertia_half * angular_momentum

    q1 = wp.normalize(_rotation_quaternion(omega_mid, dt) * q0)
    r1 = wp.quat_to_matrix(q1)
    inv_inertia1 = rotate_inertia(r1, bodies.inverse_inertia[i])
    bodies.orientation[i] = q1
    bodies.inverse_inertia_world[i] = sym6_from_mat33(inv_inertia1)
    bodies.angular_velocity[i] = inv_inertia1 * angular_momentum


@wp.kernel(enable_backward=False)
def _kinematic_prepare_step_kernel(
    bodies: BodyContainer,
    dt: wp.float32,
):
    """Per-step kinematic prepare. Resolves target (scripted vs constant-vel),
    snapshots prev pose for substep lerp/slerp, infers velocity via quaternion
    log-map (exact for large rotations)."""
    i = wp.tid()
    if bodies.motion_type[i] != MOTION_KINEMATIC:
        return

    pos_prev = bodies.position[i]
    orient_prev = bodies.orientation[i]
    bodies.position_prev[i] = pos_prev
    bodies.orientation_prev[i] = orient_prev

    if bodies.kinematic_target_valid[i] == 1:
        pos_target = bodies.kinematic_target_pos[i]
        orient_target = bodies.kinematic_target_orient[i]
        # One-shot: user must re-assert the target each step.
        bodies.kinematic_target_valid[i] = 0
    else:
        # Constant-velocity fallthrough: advance pose by velocity*dt.
        pos_target = pos_prev + bodies.velocity[i] * dt
        q_rot = _rotation_quaternion(bodies.angular_velocity[i], dt)
        orient_target = wp.normalize(q_rot * orient_prev)
        bodies.kinematic_target_pos[i] = pos_target
        bodies.kinematic_target_orient[i] = orient_target

    # Infer velocity from pose delta. Round-trips exactly on the constant-
    # velocity path; exposes pose derivative for the scripted path.
    inv_dt = wp.float32(1.0) / dt
    v = (pos_target - pos_prev) * inv_dt

    # Canonicalise to shortest-path hemisphere before the atan2.
    q_rel = orient_target * wp.quat_inverse(orient_prev)
    if q_rel[3] < 0.0:
        q_rel = -q_rel
    xyz = wp.vec3f(q_rel[0], q_rel[1], q_rel[2])
    xyz_len = wp.length(xyz)
    if xyz_len > 1.0e-9:
        angle = 2.0 * wp.atan2(xyz_len, q_rel[3])
        omega = xyz * (angle * inv_dt / xyz_len)
    else:
        omega = wp.vec3f(0.0, 0.0, 0.0)

    bodies.velocity[i] = v
    bodies.angular_velocity[i] = omega


@wp.kernel(enable_backward=False)
def _set_kinematic_pose_batch_kernel(
    bodies: BodyContainer,
    body_ids: wp.array[wp.int32],
    target_positions: wp.array[wp.vec3f],
    target_orientations: wp.array[wp.quatf],
):
    """Batched writeback for :meth:`PhoenXWorld.set_kinematic_pose`. Silently
    no-ops on non-kinematic bodies (host should validate and raise)."""
    k = wp.tid()
    b = body_ids[k]
    if bodies.motion_type[b] != MOTION_KINEMATIC:
        return
    bodies.kinematic_target_pos[b] = target_positions[k]
    bodies.kinematic_target_orient[b] = target_orientations[k]
    bodies.kinematic_target_valid[b] = 1


@wp.kernel(enable_backward=False)
def _kinematic_interpolate_substep_kernel(
    bodies: BodyContainer,
    alpha: wp.float32,
):
    """Per-substep kinematic pose: position = lerp(prev, target, alpha),
    orientation = slerp(prev, target, alpha). alpha = (substep+1)/num_substeps;
    at alpha=1 the body lands exactly on its target."""
    i = wp.tid()
    if bodies.motion_type[i] != MOTION_KINEMATIC:
        return
    prev_pos = bodies.position_prev[i]
    target_pos = bodies.kinematic_target_pos[i]
    prev_orient = bodies.orientation_prev[i]
    target_orient = bodies.kinematic_target_orient[i]
    bodies.position[i] = (1.0 - alpha) * prev_pos + alpha * target_pos
    bodies.orientation[i] = wp.quat_slerp(prev_orient, target_orient, alpha)


@wp.kernel(enable_backward=False)
def pack_body_xforms_kernel(
    bodies: BodyContainer,
    xforms: wp.array[wp.transform],
):
    """Pack ``(position, orientation)`` into a flat ``wp.transform``
    array for ``viewer.log_shapes``."""
    i = wp.tid()
    xforms[i] = wp.transform(bodies.position[i], bodies.orientation[i])


# Per-step body kernels driven from PhoenXWorld.step.


@wp.kernel(enable_backward=False)
def _phoenx_apply_forces_and_gravity_kernel(
    bodies: BodyContainer,
    gravity: wp.array[wp.vec3f],
    substep_dt: wp.float32,
    jointed: wp.array[wp.int32],
    jointed_dt: wp.float32,
):
    """Per-body substep entry: snapshot pose into ``*_prev_substep``,
    set :attr:`access_mode`, then apply external forces + gravity to
    velocity (dynamic only). Force accumulators are zeroed in
    :func:`_phoenx_update_inertia_and_clear_forces_kernel` at end-of-step.

    The substep-start pose snapshot is the finite-diff anchor used by
    :mod:`newton._src.solvers.phoenx.access_mode` when a constraint
    flips a body between velocity- and position-level. It must run
    once per substep regardless of motion type so non-dynamic bodies
    also have a valid anchor.

    Bodies flagged in ``jointed`` then receive ``jointed_dt`` more of their
    forces and gravity, as :func:`temporal_apply_forces_kernel` would apply.
    """
    i = wp.tid()
    bodies.position_prev_substep[i] = bodies.position[i]
    bodies.orientation_prev_substep[i] = bodies.orientation[i]
    if bodies.motion_type[i] != MOTION_DYNAMIC:
        bodies.access_mode[i] = ACCESS_MODE_STATIC
        if bodies.motion_type[i] == MOTION_STATIC:
            bodies.velocity[i] = wp.vec3f(0.0, 0.0, 0.0)
            bodies.angular_velocity[i] = wp.vec3f(0.0, 0.0, 0.0)
        return
    if bodies.inverse_mass[i] == 0.0:
        bodies.access_mode[i] = ACCESS_MODE_STATIC
        bodies.velocity[i] = wp.vec3f(0.0, 0.0, 0.0)
        bodies.angular_velocity[i] = wp.vec3f(0.0, 0.0, 0.0)
        return
    # Sleeping bodies: skip gravity + force application and present as
    # STATIC to the constraint solve so body_set_access_mode early-outs
    # on every constraint touch. Velocity stays at whatever value it
    # held when the island fell below the threshold (~ 0). ``island_root``
    # is always -1 (awake) when the sleeping pipeline is disabled.
    if bodies.island_root[i] >= 0:
        bodies.access_mode[i] = ACCESS_MODE_STATIC
        return
    bodies.access_mode[i] = ACCESS_MODE_VELOCITY_LEVEL
    v = bodies.velocity[i]
    w = bodies.angular_velocity[i]
    inv_mass = bodies.inverse_mass[i]
    inv_inertia_world = mat33_from_sym6(bodies.inverse_inertia_world[i])
    v = v + bodies.force[i] * (inv_mass * substep_dt)
    w = w + (inv_inertia_world * bodies.torque[i]) * substep_dt
    if bodies.affected_by_gravity[i] != 0:
        v = v + gravity[bodies.world_id[i]] * substep_dt
    if jointed_dt != wp.float32(0.0) and jointed[i] != wp.int32(0):
        v = v + bodies.force[i] * (inv_mass * jointed_dt)
        w = w + (inv_inertia_world * bodies.torque[i]) * jointed_dt
        if bodies.affected_by_gravity[i] != 0:
            v = v + gravity[bodies.world_id[i]] * jointed_dt
    bodies.velocity[i] = v
    bodies.angular_velocity[i] = w


@wp.kernel(enable_backward=False)
def _phoenx_update_inertia_and_clear_forces_kernel(
    bodies: BodyContainer,
):
    """End-of-step: per-body damping + world-inertia rebuild (R * I^-1 * R^T)
    + force/torque accumulator zeroing. Runs once per step."""
    i = wp.tid()
    # Damping + rotated inertia: dynamic-only.
    if bodies.motion_type[i] == MOTION_DYNAMIC:
        bodies.velocity[i] = bodies.velocity[i] * bodies.linear_damping[i]
        bodies.angular_velocity[i] = bodies.angular_velocity[i] * bodies.angular_damping[i]
        r = wp.quat_to_matrix(bodies.orientation[i])
        bodies.inverse_inertia_world[i] = sym6_from_mat33(rotate_inertia(r, bodies.inverse_inertia[i]))
    # Force / torque clear: every body slot, including kinematic / static.
    bodies.force[i] = wp.vec3f(0.0, 0.0, 0.0)
    bodies.torque[i] = wp.vec3f(0.0, 0.0, 0.0)


@wp.kernel(enable_backward=False)
def _phoenx_refresh_world_inertia_kernel(
    bodies: BodyContainer,
):
    """Refresh world inverse inertia after pose integration.

    Angular velocity is left unchanged. Transporting angular momentum through
    an explicitly integrated pose injects rotational energy into strongly
    anisotropic bodies such as Kapla planks.
    """
    i = wp.tid()
    if bodies.motion_type[i] == MOTION_DYNAMIC:
        r = wp.quat_to_matrix(bodies.orientation[i])
        bodies.inverse_inertia_world[i] = sym6_from_mat33(rotate_inertia(r, bodies.inverse_inertia[i]))


@wp.kernel(enable_backward=False)
def _phoenx_apply_global_damping_kernel(
    bodies: BodyContainer,
    global_damping: wp.array[wp.float32],
):
    """Per-substep global damping for dynamic bodies. ``global_damping`` is
    [linear, angular]; v *= 1 - linear, w *= 1 - angular. Device-stored so the
    host can rewrite without re-capture."""
    i = wp.tid()
    if bodies.motion_type[i] == MOTION_DYNAMIC:
        lin = 1.0 - global_damping[0]
        ang = 1.0 - global_damping[1]
        bodies.velocity[i] = bodies.velocity[i] * lin
        bodies.angular_velocity[i] = bodies.angular_velocity[i] * ang


# Single-world step path. On CUDA a sweep is one co-resident launch of
# :func:`_make_singleworld_one_launch_kernel`: all blocks solve the colours
# above ``fuse_threshold`` work units, separated by a grid barrier, and block 0
# solves the smaller ones with ``__syncthreads`` between colours. The iterate
# phase compiles its large colours with fast math and keeps the small ones in
# the separate IEEE :func:`_make_singleworld_fused_kernel`. The unrolled
# mass-splitting dispatcher and the CPU sweep launch
# :func:`_make_singleworld_persistent_kernel` once per colour.


@wp.func
def _color_for_step(
    step_idx: wp.int32,
    n_colors: wp.int32,
    direction: wp.int32,
    max_colored_partitions: wp.int32,
) -> wp.int32:
    """Map a 0-based forward step index into the actual color index
    for this sweep. ``direction == 0`` => ascending order
    (``c = step_idx``); ``!= 0`` => reverse for non-overflow colours
    (symmetric Gauss-Seidel). When mass splitting is on
    (``max_colored_partitions >= 0``) the overflow bucket at index
    ``max_colored_partitions`` always runs last regardless of
    direction.

    Symmetric sweep alone is not enough to fix Kapla-tower drift
    under warm-start (it only swaps edge colours; middle colours
    stay near the middle of the sweep). It's kept as a building
    block for future experimentation; the actual drift fix lives on
    the warm-start cache side (see
    ``warm_start_periodic_invalidate_kernel`` and ``set_warm_start
    _rotate_skip``).
    """
    if direction == wp.int32(0):
        return step_idx
    # Reverse path.
    if max_colored_partitions >= wp.int32(0) and step_idx == max_colored_partitions:
        return max_colored_partitions  # overflow stays last
    n_regular = n_colors
    if max_colored_partitions >= wp.int32(0) and n_colors > max_colored_partitions:
        n_regular = max_colored_partitions
    if n_regular <= wp.int32(1):
        return step_idx
    return n_regular - wp.int32(1) - step_idx


# Single-world fused-tail kernels: one 1D block walks trailing small colours,
# __syncthreads between colours. Hands off to the persistent kernel on the
# first colour > FUSE_TAIL_MAX_COLOR_SIZE without decrementing the cursor.


@wp.func
def _singleworld_color_range_from_cursor(
    color_starts: wp.array[wp.int32],
    num_colors: wp.array[wp.int32],
    cursor: wp.int32,
    sweep_direction: wp.array[wp.int32],
    max_colored_partitions: wp.int32,
):
    """Decode the colour at ``cursor``. Returns ``(start, count, c)`` where
    ``c`` is the direction-remapped colour index (see :func:`_color_for_step`):
    a reversed sweep visits regular colours in reverse order and keeps the
    overflow bucket last."""
    n_colors = num_colors[0]
    step_idx = n_colors - cursor
    c = _color_for_step(step_idx, n_colors, sweep_direction[0], max_colored_partitions)
    start = color_starts[c]
    end = color_starts[c + 1]
    count = end - start
    return start, count, c


# Single-world kernel factories: persistent (head) + single-block (fused tail)
# for prepare/iterate/relax.


@functools.cache
def _make_singleworld_rigid_contact_dispatch_func(
    *,
    has_mass_splitting: bool,
    packed_contact_headers: bool,
    has_sleeping: bool,
    has_soft_contact_pd: bool,
    moving_surface_only: bool = False,
    is_prepare: bool,
    is_cached_prepare: bool,
    use_bias: bool,
    patch_friction: bool = False,
):
    if is_prepare:
        if patch_friction or not (has_mass_splitting or packed_contact_headers):
            prepare_func = _lean_contact_prepare_func(
                patch_friction=patch_friction, has_soft_contact_pd=has_soft_contact_pd
            )
        elif has_mass_splitting:
            if packed_contact_headers:
                prepare_func = (
                    contact_prepare_for_iteration_packed_rows
                    if has_soft_contact_pd
                    else contact_prepare_for_iteration_packed_rows_no_soft_pd
                )
            else:
                prepare_func = (
                    contact_prepare_for_iteration if has_soft_contact_pd else contact_prepare_for_iteration_no_soft_pd
                )
        else:
            prepare_func = (
                contact_prepare_for_iteration_packed_rows_lean
                if has_soft_contact_pd
                else contact_prepare_for_iteration_packed_rows_lean_no_soft_pd
            )

        @wp.func
        def _dispatch_rigid_contact(
            contact_cols: ContactColumnContainer,
            bodies: BodyContainer,
            particles: ParticleContainer,
            cc: ContactContainer,
            contacts: ContactViews,
            copy_state: CopyStateContainer,
            num_bodies: wp.int32,
            idt: wp.float32,
            sor_boost: wp.float32,
            local_cid: wp.int32,
            colored_slot: wp.int32,
            parallel_id: wp.int32,
        ):
            # Static-owned contacts are prepared by their body's sweep.
            if contact_cols.static_owner[local_cid] >= wp.int32(0):
                return
            solve_cid = local_cid
            if wp.static(packed_contact_headers):
                solve_cid = colored_slot
            prepare_func(
                contact_cols,
                solve_cid,
                bodies,
                particles,
                num_bodies,
                idt,
                cc,
                contacts,
                copy_state,
                parallel_id,
            )

    elif is_cached_prepare:
        cached_warmstart = _contact_cached_warmstart_split if has_mass_splitting else contact_cached_warmstart_lean

        @wp.func
        def _dispatch_rigid_contact(
            contact_cols: ContactColumnContainer,
            bodies: BodyContainer,
            particles: ParticleContainer,
            cc: ContactContainer,
            contacts: ContactViews,
            copy_state: CopyStateContainer,
            num_bodies: wp.int32,
            idt: wp.float32,
            sor_boost: wp.float32,
            local_cid: wp.int32,
            colored_slot: wp.int32,
            parallel_id: wp.int32,
        ):
            # Static-owned contacts are prepared by their body's sweep; dormant
            # ones carry no impulse to warm-start.
            if contact_cols.static_owner[local_cid] != wp.int32(-1):
                return
            solve_cid = local_cid
            if wp.static(packed_contact_headers):
                solve_cid = colored_slot
            cached_warmstart(
                contact_cols,
                solve_cid,
                bodies,
                particles,
                num_bodies,
                idt,
                cc,
                contacts,
                copy_state,
                parallel_id,
            )

    else:
        # The iterate function checks the column owner with its other loads.
        owner_checked = False
        if patch_friction:
            iterate_func = (
                contact_iterate_patch_lean_no_sleep
                if has_soft_contact_pd
                else contact_iterate_patch_lean_no_sleep_no_soft_pd
            )
        elif has_mass_splitting:
            if packed_contact_headers:
                if has_sleeping:
                    iterate_func = contact_iterate_packed if has_soft_contact_pd else contact_iterate_packed_no_soft_pd
                else:
                    iterate_func = (
                        contact_iterate_packed_no_sleep
                        if has_soft_contact_pd
                        else contact_iterate_packed_no_sleep_no_soft_pd
                    )
            elif has_sleeping:
                iterate_func = contact_iterate if has_soft_contact_pd else contact_iterate_no_soft_pd
            else:
                iterate_func = contact_iterate_no_sleep if has_soft_contact_pd else contact_iterate_no_sleep_no_soft_pd
        elif moving_surface_only:
            iterate_func = _make_contact_iterate_lean(
                has_sleeping=has_sleeping,
                has_soft_contact_pd=False,
                moving_surface_only=True,
                tangent_mobility_layout=packed_contact_headers,
                check_owner=not packed_contact_headers,
            )
            owner_checked = not packed_contact_headers
        elif has_sleeping:
            if packed_contact_headers:
                iterate_func = (
                    contact_iterate_lean_mobility if has_soft_contact_pd else contact_iterate_lean_no_soft_pd_mobility
                )
            else:
                iterate_func = contact_iterate_lean if has_soft_contact_pd else contact_iterate_lean_no_soft_pd
        else:
            if packed_contact_headers:
                iterate_func = (
                    contact_iterate_lean_no_sleep_mobility
                    if has_soft_contact_pd
                    else contact_iterate_lean_no_sleep_no_soft_pd_mobility
                )
            else:
                iterate_func = (
                    contact_iterate_lean_no_sleep if has_soft_contact_pd else contact_iterate_lean_no_sleep_no_soft_pd
                )

        @wp.func
        def _dispatch_rigid_contact(
            contact_cols: ContactColumnContainer,
            bodies: BodyContainer,
            particles: ParticleContainer,
            cc: ContactContainer,
            contacts: ContactViews,
            copy_state: CopyStateContainer,
            num_bodies: wp.int32,
            idt: wp.float32,
            sor_boost: wp.float32,
            local_cid: wp.int32,
            colored_slot: wp.int32,
            parallel_id: wp.int32,
        ):
            solve_cid = local_cid
            if wp.static(packed_contact_headers):
                solve_cid = colored_slot
            if wp.static(not owner_checked):
                if contact_owned_elsewhere(contact_cols, local_cid):
                    return
            iterate_func(
                contact_cols,
                solve_cid,
                bodies,
                particles,
                num_bodies,
                idt,
                cc,
                contacts,
                use_bias,
                copy_state,
                parallel_id,
                sor_boost,
            )

    return _dispatch_rigid_contact


@functools.cache
def _make_singleworld_rigid_joint_dispatch_func(
    *,
    is_prepare: bool,
    is_cached_prepare: bool,
    use_bias: bool,
    enable_column_timers: bool,
    bilateral_joint_blocks: bool = False,
    temporal_springs: bool = False,
):
    """Generated rigid-joint dispatch for single-world kernels."""

    temporal_iterate = get_iterate_bilateral_joint_block(False, temporal_springs=True)

    @wp.func
    def _dispatch_rigid_joint(
        constraints: ConstraintContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        copy_state: CopyStateContainer,
        num_bodies: wp.int32,
        idt: wp.float32,
        sor_boost: wp.float32,
        cid: wp.int32,
        parallel_id: wp.int32,
    ):
        t0 = wp.uint64(0)
        if wp.static(enable_column_timers):
            t0 = read_global_timer_ns()

        if wp.static(is_prepare or is_cached_prepare):
            joint_constraint_prepare_inequality(
                constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, idt
            )
        else:
            if wp.static(bilateral_joint_blocks):
                if wp.static(temporal_springs):
                    temporal_iterate(
                        constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, use_bias, 0
                    )
                else:
                    iterate_bilateral_joint_block(
                        constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, use_bias
                    )
            joint_constraint_iterate_inequality(
                constraints,
                cid,
                bodies,
                particles,
                copy_state,
                num_bodies,
                parallel_id,
                idt,
                sor_boost,
                use_bias,
            )

        if wp.static(enable_column_timers):
            constraint_accumulate_time_us(
                constraints, JOINT_CONSTRAINT_TIME_US_OFFSET, cid, elapsed_us(t0, read_global_timer_ns())
            )

    return _dispatch_rigid_joint


@functools.cache
def _make_singleworld_dispatch_func(
    *,
    cloth_support: bool,
    soft_tet_neohookean: bool,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    enable_column_timers: bool,
    has_joints: bool,
    skip_joint_pgs: bool,
    has_mass_splitting: bool,
    packed_contact_headers: bool,
    has_sleeping: bool,
    has_soft_contact_pd: bool,
    moving_surface_only: bool = False,
    is_prepare: bool,
    is_cached_prepare: bool,
    use_bias: bool,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
    temporal_springs: bool = False,
):
    """Per-cid dispatch helper used by head and fused PGS kernels.

    Non-contact rows are stored in fixed family ranges, so dispatch uses
    ``cid`` bounds instead of reading the stamped type tag from global memory.
    """

    _dispatch_rigid_contact = _make_singleworld_rigid_contact_dispatch_func(
        has_mass_splitting=has_mass_splitting,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        moving_surface_only=moving_surface_only,
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=use_bias,
        patch_friction=patch_friction,
    )
    _dispatch_rigid_joint = _make_singleworld_rigid_joint_dispatch_func(
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=use_bias,
        enable_column_timers=enable_column_timers,
        bilateral_joint_blocks=bilateral_joint_blocks,
        temporal_springs=temporal_springs,
    )

    # Without mass splitting the particle-aware contact rows read no copy-state
    # slots, which keeps their endpoint vectors out of the register file.
    _cloth_aware_prepare = (
        contact_prepare_for_iteration_cloth_aware
        if has_mass_splitting
        else contact_prepare_for_iteration_cloth_aware_no_mass_splitting
    )
    _cloth_aware_iterate = (
        contact_iterate_cloth_aware if has_mass_splitting else contact_iterate_cloth_aware_no_mass_splitting
    )
    _joint_pgs_enabled = _make_joint_pgs_enabled_func(skip_frozen=has_sleeping, prepare=is_prepare or is_cached_prepare)
    has_triangles = bool(deformable_families & DEFORMABLE_FAMILY_CLOTH_TRIANGLES)
    has_bending = bool(deformable_families & DEFORMABLE_FAMILY_CLOTH_BENDING)
    has_tets = bool(deformable_families & DEFORMABLE_FAMILY_SOFT_TETRAHEDRA)
    has_hexes = bool(deformable_families & DEFORMABLE_FAMILY_SOFT_HEXAHEDRA)

    @wp.func
    def _dispatch_one_cid(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        cc: ContactContainer,
        contacts: ContactViews,
        copy_state: CopyStateContainer,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        idt: wp.float32,
        sor_boost: wp.float32,
        cid: wp.int32,
        colored_slot: wp.int32,
        parallel_id: wp.int32,
    ):
        t0 = wp.uint64(0)
        if wp.static(enable_column_timers):
            t0 = read_global_timer_ns()

        cloth_tri_end = num_joints + num_cloth_triangles
        cloth_bend_end = cloth_tri_end + num_cloth_bending
        soft_tet_end = cloth_bend_end + num_soft_tetrahedra
        contact_start = soft_tet_end + num_soft_hexahedra

        dispatched = False
        if cid >= contact_start:
            local_cid = cid - contact_start
            # Static-owned contacts are prepared and solved by their body's sweep;
            # dormant ones cannot close within the step.
            if contact_cols.static_owner[local_cid] != wp.int32(-1):
                return
            if wp.static(not is_prepare and not is_cached_prepare):
                # Schur-owned contacts are solved through the constrained mobility.
                # Ordinary PGS must not update the same rows a second time.
                if contact_cols.articulation_owner[local_cid] >= wp.int32(0):
                    return
            if wp.static(cloth_support):
                side0_kind = contact_get_side0_kind(contact_cols, local_cid)
                side1_kind = contact_get_side1_kind(contact_cols, local_cid)
                use_endpoint_path = side0_kind != wp.int32(0) or side1_kind != wp.int32(0)
                if not use_endpoint_path:
                    b1 = contact_get_body1(contact_cols, local_cid)
                    b2 = contact_get_body2(contact_cols, local_cid)
                    use_endpoint_path = (
                        bodies.motion_type[b1] == MOTION_ARTICULATED or bodies.motion_type[b2] == MOTION_ARTICULATED
                    )
                if use_endpoint_path:
                    if wp.static(is_prepare):
                        _cloth_aware_prepare(
                            contact_cols,
                            local_cid,
                            bodies,
                            particles,
                            num_bodies,
                            idt,
                            cc,
                            contacts,
                            copy_state,
                            parallel_id,
                        )
                    else:
                        _cloth_aware_iterate(
                            contact_cols,
                            local_cid,
                            bodies,
                            particles,
                            num_bodies,
                            idt,
                            cc,
                            contacts,
                            use_bias,
                            copy_state,
                            parallel_id,
                            sor_boost,
                        )
                else:
                    _dispatch_rigid_contact(
                        contact_cols,
                        bodies,
                        particles,
                        cc,
                        contacts,
                        copy_state,
                        num_bodies,
                        idt,
                        sor_boost,
                        local_cid,
                        colored_slot,
                        parallel_id,
                    )
            else:
                _dispatch_rigid_contact(
                    contact_cols,
                    bodies,
                    particles,
                    cc,
                    contacts,
                    copy_state,
                    num_bodies,
                    idt,
                    sor_boost,
                    local_cid,
                    colored_slot,
                    parallel_id,
                )
            dispatched = True
            if wp.static(enable_column_timers):
                contact_accumulate_time_us(contact_cols, local_cid, elapsed_us(t0, read_global_timer_ns()))

        if not dispatched:
            if cid < num_joints:
                dispatched = True
                if wp.static(has_joints and not skip_joint_pgs):
                    if _joint_pgs_enabled(cid, joint_pgs_enabled, constraints, bodies):
                        if wp.static(cloth_support):
                            b1 = constraint_get_body1(constraints, cid)
                            b2 = constraint_get_body2(constraints, cid)
                            body_set_access_mode(bodies, b1, ACCESS_MODE_VELOCITY_LEVEL, idt)
                            body_set_access_mode(bodies, b2, ACCESS_MODE_VELOCITY_LEVEL, idt)
                        _dispatch_rigid_joint(
                            constraints, bodies, particles, copy_state, num_bodies, idt, sor_boost, cid, parallel_id
                        )

        if not dispatched:
            if wp.static(cloth_support):
                if cid < cloth_tri_end:
                    if wp.static(not has_triangles):
                        return
                    if wp.static(is_prepare):
                        cloth_triangle_prepare_for_iteration_at(
                            constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, idt
                        )
                    else:
                        cloth_triangle_iterate_at(
                            constraints,
                            cid,
                            bodies,
                            particles,
                            copy_state,
                            num_bodies,
                            parallel_id,
                            idt,
                            sor_boost,
                        )
                    # Hinges merged into this triangle's row, solved after it.
                    if wp.static(has_bending):
                        for k in range(3):
                            hinge = cloth_triangle_hinge(constraints, cid, wp.int32(k))
                            if hinge >= wp.int32(0):
                                if wp.static(is_prepare):
                                    cloth_bending_prepare_for_iteration_at(
                                        constraints, hinge, bodies, particles, copy_state, num_bodies, parallel_id, idt
                                    )
                                else:
                                    cloth_bending_iterate_at(
                                        constraints,
                                        hinge,
                                        bodies,
                                        particles,
                                        copy_state,
                                        num_bodies,
                                        parallel_id,
                                        idt,
                                        sor_boost,
                                    )
                    if wp.static(enable_column_timers):
                        constraint_accumulate_time_us(
                            constraints,
                            CLOTH_TRIANGLE_TIME_US_OFFSET,
                            cid,
                            elapsed_us(t0, read_global_timer_ns()),
                        )
                elif cid < cloth_bend_end:
                    if wp.static(not has_bending):
                        return
                    if cloth_bending_is_owned(constraints, cid):
                        pass  # solved inside its triangle's row
                    elif wp.static(is_prepare):
                        cloth_bending_prepare_for_iteration_at(
                            constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, idt
                        )
                    else:
                        cloth_bending_iterate_at(
                            constraints,
                            cid,
                            bodies,
                            particles,
                            copy_state,
                            num_bodies,
                            parallel_id,
                            idt,
                            sor_boost,
                        )
                    if wp.static(enable_column_timers):
                        constraint_accumulate_time_us(
                            constraints,
                            CLOTH_BENDING_TIME_US_OFFSET,
                            cid,
                            elapsed_us(t0, read_global_timer_ns()),
                        )
                elif cid < soft_tet_end:
                    if wp.static(not has_tets):
                        return
                    if wp.static(soft_tet_neohookean):
                        if wp.static(is_prepare):
                            soft_tet_neohookean_prepare_for_iteration_at(
                                constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, idt
                            )
                        else:
                            soft_tet_neohookean_iterate_at(
                                constraints,
                                cid,
                                bodies,
                                particles,
                                copy_state,
                                num_bodies,
                                parallel_id,
                                idt,
                                sor_boost,
                            )
                        if wp.static(enable_column_timers):
                            constraint_accumulate_time_us(
                                constraints,
                                SOFT_TET_NEOHOOKEAN_TIME_US_OFFSET,
                                cid,
                                elapsed_us(t0, read_global_timer_ns()),
                            )
                    else:
                        if wp.static(is_prepare):
                            soft_tetrahedron_prepare_for_iteration_at(
                                constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, idt
                            )
                        else:
                            soft_tetrahedron_iterate_at(
                                constraints,
                                cid,
                                bodies,
                                particles,
                                copy_state,
                                num_bodies,
                                parallel_id,
                                idt,
                                sor_boost,
                            )
                        if wp.static(enable_column_timers):
                            constraint_accumulate_time_us(
                                constraints, SOFT_TET_TIME_US_OFFSET, cid, elapsed_us(t0, read_global_timer_ns())
                            )
                else:
                    if wp.static(not has_hexes):
                        return
                    if wp.static(is_prepare):
                        soft_hexahedron_prepare_for_iteration_at(
                            constraints, cid, bodies, particles, copy_state, num_bodies, parallel_id, idt
                        )
                    else:
                        soft_hexahedron_iterate_at(
                            constraints,
                            cid,
                            bodies,
                            particles,
                            copy_state,
                            num_bodies,
                            parallel_id,
                            idt,
                            sor_boost,
                        )
                    if wp.static(enable_column_timers):
                        constraint_accumulate_time_us(
                            constraints, SOFT_HEX_TIME_US_OFFSET, cid, elapsed_us(t0, read_global_timer_ns())
                        )

    return _dispatch_one_cid, _dispatch_rigid_contact


@functools.cache
def _make_singleworld_rigid_direct_color_func(
    *,
    has_joints: bool,
    has_contacts: bool,
    skip_joint_pgs: bool,
    has_mass_splitting: bool,
    packed_contact_headers: bool,
    has_sleeping: bool,
    has_soft_contact_pd: bool,
    moving_surface_only: bool = False,
    is_prepare: bool,
    is_cached_prepare: bool,
    use_bias: bool,
    enable_column_timers: bool,
    bilateral_joint_blocks: bool = False,
    direct_regular_colors: bool = False,
    patch_friction: bool = False,
    cooperative_joints: bool = False,
    joint_row_capacity: int = 6,
    cooperative_contacts: bool = False,
    adaptive_singleton_contacts: bool = False,
    spread_contact_lanes: bool = False,
):
    """Generated rigid-only color dispatch for single-world kernels.

    ``cooperative_joints`` solves each bilateral joint block with four or eight lanes
    in iterate/relax and runs joint and contact families of a color on
    disjoint lanes. ``cooperative_contacts`` solves eligible regular-color
    contact columns with four lanes in iterate. Both require CUDA warp shuffles.
    ``spread_contact_lanes`` distributes the scalar contact columns of a color
    over the warps of a 32-lane-block launch (:func:`_spread_lane`); a color
    is an independent set, so the result is unchanged.
    """
    if spread_contact_lanes and packed_contact_headers:
        # Color-ordered rows coalesce the loads of neighbouring lanes, and
        # cooperative columns need their lanes side by side.
        raise ValueError("Spread contact lanes require unpacked contact columns")

    _dispatch_rigid_contact = _make_singleworld_rigid_contact_dispatch_func(
        has_mass_splitting=has_mass_splitting,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        moving_surface_only=moving_surface_only,
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=use_bias,
    )
    _, _dispatch_prepare_rigid_joint, _ = _make_multiworld_rigid_prepare_dispatch_func(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_soft_contact_pd=has_soft_contact_pd,
        cached_prepare=is_cached_prepare,
        enable_column_timers=enable_column_timers,
        direct_regular_colors=direct_regular_colors,
    )
    _, _dispatch_iterate_rigid_joint, _ = _make_multiworld_rigid_iterate_dispatch_funcs(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        enable_column_timers=enable_column_timers,
        use_bias=use_bias,
        bilateral_joint_blocks=bilateral_joint_blocks,
        direct_regular_colors=direct_regular_colors,
    )
    joint_width = get_bilateral_joint_tile_width(joint_row_capacity)
    cooperative_iterate = get_iterate_bilateral_joint_block(True, row_capacity=joint_row_capacity)

    _joint_pgs_enabled = _make_joint_pgs_enabled_func(skip_frozen=has_sleeping, prepare=is_prepare or is_cached_prepare)

    @wp.func
    def _dispatch_rigid_direct_color(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        cc: ContactContainer,
        contacts: ContactViews,
        copy_state: CopyStateContainer,
        element_ids_by_color: wp.array[wp.int32],
        color_family_starts: wp.array[wp.int32],
        color_singleton_end: wp.array[wp.int32],
        start: wp.int32,
        count: wp.int32,
        c: wp.int32,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_bodies: wp.int32,
        idt: wp.float32,
        sor_boost: wp.float32,
        lane: wp.int32,
        stride: wp.int32,
    ):
        color_end = start + count
        joint_start = start
        contact_start = start
        if wp.static(has_joints and has_contacts):
            family_base = c * wp.int32(_PER_WORLD_FAST_FAMILIES)
            joint_start = color_family_starts[family_base]
            contact_start = color_family_starts[family_base + wp.int32(1)]
        elif wp.static(has_joints):
            contact_start = color_end

        joint_lanes = stride
        contact_lane_base = wp.int32(0)
        # Mixed colors are independent sets: give joint tiles and contacts
        # disjoint warp-aligned lanes so the families run concurrently.
        if wp.static(
            cooperative_joints
            and bilateral_joint_blocks
            and not is_prepare
            and not is_cached_prepare
            and has_joints
            and has_contacts
            and not skip_joint_pgs
        ):
            count_joints = contact_start - joint_start
            count_contacts = color_end - contact_start
            allocation = _rigid_family_lane_allocation(count_joints, count_contacts, stride, wp.static(joint_width))
            joint_lanes = allocation[0]
            contact_lane_base = allocation[1]

        if wp.static(has_joints and not skip_joint_pgs):
            count_joints = contact_start - joint_start
            if wp.static(cooperative_joints and bilateral_joint_blocks and not is_prepare and not is_cached_prepare):
                # A warp contains independent topology-sized joint tiles.
                # The color is an independent set, so the leader can scatter
                # its paired impulse while other tiles progress independently.
                tile_lane = lane % wp.static(joint_width)
                base = lane / wp.static(joint_width)
                while base < count_joints:
                    cid = read1d_i32(element_ids_by_color, joint_start + base)
                    if _joint_pgs_enabled(cid, joint_pgs_enabled, constraints, bodies):
                        parallel_id = wp.int32(0)
                        if wp.static(direct_regular_colors):
                            parallel_id = wp.int32(-1)
                        cooperative_iterate(
                            constraints,
                            cid,
                            bodies,
                            particles,
                            copy_state,
                            num_bodies,
                            parallel_id,
                            use_bias,
                            tile_lane,
                        )
                        if tile_lane == wp.int32(0):
                            joint_constraint_iterate_inequality(
                                constraints,
                                cid,
                                bodies,
                                particles,
                                copy_state,
                                num_bodies,
                                parallel_id,
                                idt,
                                sor_boost,
                                use_bias,
                            )
                    base = base + joint_lanes / wp.static(joint_width)
            else:
                base = lane
                while base < count_joints:
                    cid = read1d_i32(element_ids_by_color, joint_start + base)
                    if _joint_pgs_enabled(cid, joint_pgs_enabled, constraints, bodies):
                        if wp.static(is_prepare or is_cached_prepare):
                            _dispatch_prepare_rigid_joint(
                                constraints, bodies, particles, copy_state, num_bodies, idt, cid
                            )
                        else:
                            _dispatch_iterate_rigid_joint(
                                constraints,
                                bodies,
                                particles,
                                copy_state,
                                num_bodies,
                                idt,
                                sor_boost,
                                cid,
                                wp.int32(1),
                            )
                    base = base + stride

        if wp.static(has_contacts):
            count_contacts = color_end - contact_start
            base = lane - contact_lane_base
            if wp.static(spread_contact_lanes):
                # Joint-family lanes stay negative and skip the contacts.
                if base >= wp.int32(0):
                    base = _spread_lane(base, stride - contact_lane_base)
            if wp.static(
                adaptive_singleton_contacts
                and cooperative_contacts
                and direct_regular_colors
                and not is_prepare
                and not is_cached_prepare
                and use_bias
                and not has_sleeping
                and not has_soft_contact_pd
                and not patch_friction
                and packed_contact_headers
            ):
                # One lane per count-1 column, four lanes per larger column.
                # Both spans start on warp boundaries so shuffle groups stay
                # disjoint from scalar contacts and any concurrent joint tile.
                singleton_end = wp.clamp(color_singleton_end[c], contact_start, color_end)
                count_single = singleton_end - contact_start
                count_multi = color_end - singleton_end
                contact_lanes = stride - contact_lane_base
                # Lanes only help while the color fits in one pass; a full
                # color gains more from one column per lane. Both schedules
                # are bitwise identical.
                if count_single + wp.int32(4) * count_multi > contact_lanes:
                    while base >= wp.int32(0) and base < count_contacts:
                        cid = read1d_i32(element_ids_by_color, contact_start + base)
                        _dispatch_rigid_contact(
                            contact_cols,
                            bodies,
                            particles,
                            cc,
                            contacts,
                            copy_state,
                            num_bodies,
                            idt,
                            sor_boost,
                            cid - num_joints,
                            contact_start + base,
                            wp.int32(0),
                        )
                        base = base + contact_lanes
                    return
                if count_single > wp.int32(0) and count_multi > wp.int32(0) and contact_lanes < wp.int32(64):
                    singleton_end = contact_start
                    count_single = wp.int32(0)
                    count_multi = count_contacts
                single_lanes = _rigid_singleton_lane_allocation(count_single, count_multi, contact_lanes)

                # Select a contact range and point lane, then use one solver
                # call site for both schedules to avoid duplicating its large
                # inlined body in the generated CUDA kernel.
                if base >= wp.int32(0):
                    contact_slot = contact_start + base
                    contact_step = single_lanes
                    span_end = singleton_end
                    point_lane = wp.int32(0)
                    if base >= single_lanes:
                        multi_lane = base - single_lanes
                        contact_slot = singleton_end + multi_lane / wp.int32(4)
                        contact_step = (contact_lanes - single_lanes) / wp.int32(4)
                        span_end = color_end
                        point_lane = multi_lane % wp.int32(4)
                    while contact_slot < span_end:
                        cid = read1d_i32(element_ids_by_color, contact_slot)
                        if not contact_owned_elsewhere(contact_cols, cid - num_joints):
                            contact_iterate_lean_no_sleep_no_soft_pd_cooperative(
                                contact_cols,
                                contact_slot,
                                bodies,
                                particles,
                                num_bodies,
                                idt,
                                cc,
                                contacts,
                                copy_state,
                                wp.int32(0),
                                sor_boost,
                                point_lane,
                            )
                        contact_slot += contact_step
            elif wp.static(
                cooperative_contacts
                and direct_regular_colors
                and not is_prepare
                and not is_cached_prepare
                and use_bias
                and not has_sleeping
                and not has_soft_contact_pd
                and not patch_friction
                and packed_contact_headers
            ):
                # Keep joint-family lanes out before integer division, which
                # would otherwise round -1..-3 to zero on CUDA.
                if base >= wp.int32(0):
                    point_lane = base % wp.int32(4)
                    base = base / wp.int32(4)
                    while base < count_contacts:
                        cid = read1d_i32(element_ids_by_color, contact_start + base)
                        if not contact_owned_elsewhere(contact_cols, cid - num_joints):
                            contact_iterate_lean_no_sleep_no_soft_pd_cooperative(
                                contact_cols,
                                contact_start + base,
                                bodies,
                                particles,
                                num_bodies,
                                idt,
                                cc,
                                contacts,
                                copy_state,
                                wp.int32(0),
                                sor_boost,
                                point_lane,
                            )
                        base = base + (stride - contact_lane_base) / wp.int32(4)
            else:
                while base >= wp.int32(0) and base < count_contacts:
                    cid = read1d_i32(element_ids_by_color, contact_start + base)
                    _dispatch_rigid_contact(
                        contact_cols,
                        bodies,
                        particles,
                        cc,
                        contacts,
                        copy_state,
                        num_bodies,
                        idt,
                        sor_boost,
                        cid - num_joints,
                        contact_start + base,
                        wp.int32(0),
                    )
                    base = base + stride - contact_lane_base

    return _dispatch_rigid_direct_color


@functools.cache
def _make_structural_projection_color(cooperative: bool, row_capacity: int):
    """Project live local joint rows on physical bodies in existing color order."""
    iterate = get_iterate_bilateral_joint_block(
        cooperative, row_capacity=row_capacity, structural_only=True, accumulate=False
    )
    width = get_bilateral_joint_tile_width(row_capacity) if cooperative else 1

    @wp.func
    def project(
        constraints: ConstraintContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        copies: CopyStateContainer,
        elements: wp.array[wp.int32],
        ownership: wp.array[wp.int32],
        start: wp.int32,
        count: wp.int32,
        num_joints: wp.int32,
        num_bodies: wp.int32,
        overflow: wp.bool,
        lane: wp.int32,
        stride: wp.int32,
    ):
        tile = lane / wp.static(width)
        tile_lane = lane % wp.static(width)
        advance = stride / wp.static(width)
        if overflow:
            # Overflow colors are not independent in physical body storage.
            # One tile visits their joint rows in the existing stable CSR order.
            if tile != 0:
                return
            advance = wp.int32(1)
        entry = tile
        while entry < count:
            cid = elements[start + entry]
            if cid < num_joints:
                # Both tests load together; a short-circuit would chain them.
                owned = ownership[cid]
                frozen = _joint_frozen(constraints, bodies, cid)
                if owned == 1 and not frozen:
                    if overflow:
                        if tile_lane == 0:
                            project_physical_bilateral_joint(constraints, bodies, cid)
                    else:
                        iterate(constraints, cid, bodies, particles, copies, num_bodies, -1, True, tile_lane)
            entry += advance

    return project


@functools.cache
def _make_singleworld_head_color_func(
    *,
    phase: str,
    cloth_support: bool,
    enable_column_timers: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_mass_splitting: bool = True,
    packed_contact_headers: bool = False,
    has_sleeping: bool = True,
    has_soft_contact_pd: bool = True,
    moving_surface_only: bool = False,
    rigid_direct: bool = False,
    direct_regular_colors: bool = False,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
    cooperative_joints: bool = False,
    joint_row_capacity: int = 6,
    cooperative_contacts: bool = False,
    adaptive_singleton_contacts: bool = False,
    spread_contact_lanes: bool = False,
):
    """One large colour of :func:`_make_singleworld_persistent_kernel` as a function of
    the (virtual) thread id and grid size; same code path, same lane decomposition."""
    is_prepare = phase == "prepare"
    is_cached_prepare = phase == "cached_prepare"
    is_iterate = phase == "iterate"
    projection = phase == "joint_project"
    project_color = _make_structural_projection_color(cooperative_joints, joint_row_capacity)
    use_bias = is_iterate or projection

    _dispatch_one_cid, _ = _make_singleworld_dispatch_func(
        cloth_support=cloth_support,
        enable_column_timers=enable_column_timers,
        soft_tet_neohookean=soft_tet_neohookean,
        deformable_families=deformable_families,
        has_joints=has_joints,
        skip_joint_pgs=skip_joint_pgs,
        has_mass_splitting=has_mass_splitting,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        moving_surface_only=moving_surface_only,
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=use_bias,
        patch_friction=patch_friction,
        bilateral_joint_blocks=bilateral_joint_blocks,
    )
    _dispatch_rigid_direct_color = _make_singleworld_rigid_direct_color_func(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_mass_splitting=has_mass_splitting,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        moving_surface_only=moving_surface_only,
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=use_bias,
        enable_column_timers=enable_column_timers,
        bilateral_joint_blocks=bilateral_joint_blocks,
        patch_friction=patch_friction,
        cooperative_joints=cooperative_joints,
        joint_row_capacity=joint_row_capacity,
        cooperative_contacts=cooperative_contacts,
        adaptive_singleton_contacts=adaptive_singleton_contacts,
        spread_contact_lanes=spread_contact_lanes,
    )
    if direct_regular_colors:
        _dispatch_rigid_direct_color = _make_singleworld_rigid_direct_color_func(
            has_joints=has_joints,
            has_contacts=has_contacts,
            skip_joint_pgs=skip_joint_pgs,
            has_mass_splitting=False,
            packed_contact_headers=packed_contact_headers,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            moving_surface_only=moving_surface_only,
            is_prepare=is_prepare,
            is_cached_prepare=is_cached_prepare,
            use_bias=use_bias,
            enable_column_timers=enable_column_timers,
            bilateral_joint_blocks=bilateral_joint_blocks,
            direct_regular_colors=True,
            patch_friction=patch_friction,
            cooperative_joints=cooperative_joints,
            joint_row_capacity=joint_row_capacity,
            cooperative_contacts=cooperative_contacts,
            adaptive_singleton_contacts=adaptive_singleton_contacts,
            spread_contact_lanes=spread_contact_lanes,
        )

    @wp.func
    def head_color(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        element_ids_by_color: wp.array[wp.int32],
        color_family_starts: wp.array[wp.int32],
        color_singleton_end: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        copy_state: CopyStateContainer,
        ms_batch_size: wp.int32,
        start: wp.int32,
        count: wp.int32,
        c: wp.int32,
        is_overflow_color: wp.bool,
        tid: wp.int32,
        total_num_threads: wp.int32,
    ):
        thread_start = tid
        stride = total_num_threads
        if is_overflow_color:
            thread_start = tid * ms_batch_size
            stride = total_num_threads * ms_batch_size

        if wp.static(projection):
            project_color(
                constraints,
                bodies,
                particles,
                copy_state,
                element_ids_by_color,
                joint_pgs_enabled,
                start,
                count,
                num_joints,
                num_bodies,
                is_overflow_color,
                tid,
                total_num_threads,
            )
            return

        if wp.static(rigid_direct):
            if not is_overflow_color:
                _dispatch_rigid_direct_color(
                    constraints,
                    contact_cols,
                    bodies,
                    particles,
                    cc,
                    contacts,
                    copy_state,
                    element_ids_by_color,
                    color_family_starts,
                    color_singleton_end,
                    start,
                    count,
                    c,
                    num_joints,
                    joint_pgs_enabled,
                    num_bodies,
                    idt,
                    sor_boost,
                    tid,
                    total_num_threads,
                )
                return

        for t in range(thread_start, count, stride):
            inner_end = wp.int32(1)
            if is_overflow_color:
                inner_end = ms_batch_size
            for inner in range(inner_end):
                t_slot = t + inner
                if t_slot >= count:
                    break
                parallel_id = wp.int32(0)
                if is_overflow_color:
                    parallel_id = t_slot / ms_batch_size
                cid = read1d_i32(element_ids_by_color, start + t_slot)
                if wp.static(direct_regular_colors):
                    if is_overflow_color:
                        body1 = wp.int32(-1)
                        body2 = wp.int32(-1)
                        if cid < num_joints:
                            body1 = constraint_get_body1(constraints, cid)
                            body2 = constraint_get_body2(constraints, cid)
                        else:
                            contact_cid = cid - num_joints
                            if wp.static(packed_contact_headers):
                                contact_cid = start + t_slot
                            body1 = contact_get_body1(contact_cols, contact_cid)
                            body2 = contact_get_body2(contact_cols, contact_cid)
                        if wp.static(has_joints or is_prepare or is_cached_prepare):
                            dt = wp.float32(1.0) / idt
                            initialize_rigid_overflow_copy(copy_state, bodies, body1, parallel_id, dt)
                            initialize_rigid_overflow_copy(copy_state, bodies, body2, parallel_id, dt)
                        else:
                            # Without joints every overflow element is a contact column, whose
                            # sweep reads only the copy velocities at the slots stamped on it.
                            contact_cid = cid - num_joints
                            if wp.static(packed_contact_headers):
                                contact_cid = start + t_slot
                            initialize_rigid_overflow_velocity_copy(
                                copy_state, bodies, body1, contact_get_slot1(contact_cols, contact_cid)
                            )
                            initialize_rigid_overflow_velocity_copy(
                                copy_state, bodies, body2, contact_get_slot2(contact_cols, contact_cid)
                            )
                _dispatch_one_cid(
                    constraints,
                    contact_cols,
                    bodies,
                    particles,
                    cc,
                    contacts,
                    copy_state,
                    num_joints,
                    joint_pgs_enabled,
                    num_cloth_triangles,
                    num_cloth_bending,
                    num_soft_tetrahedra,
                    num_soft_hexahedra,
                    num_bodies,
                    idt,
                    sor_boost,
                    cid,
                    start + t_slot,
                    parallel_id,
                )

    return head_color


@functools.cache
def _make_singleworld_tail_color_func(
    *,
    phase: str,
    cloth_support: bool,
    enable_column_timers: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_mass_splitting: bool = True,
    packed_contact_headers: bool = False,
    has_sleeping: bool = True,
    has_soft_contact_pd: bool = True,
    moving_surface_only: bool = False,
    rigid_direct: bool = False,
    direct_regular_colors: bool = False,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
    cooperative_joints: bool = False,
    joint_row_capacity: int = 6,
    spread_contact_lanes: bool = False,
):
    """One small colour of :func:`_make_singleworld_fused_kernel` (without the trailing
    ``__syncthreads``); same code path, same lane decomposition."""
    del direct_regular_colors  # the fused tail ignores it as well
    is_prepare = phase == "prepare"
    is_cached_prepare = phase == "cached_prepare"
    is_iterate = phase == "iterate"
    projection = phase == "joint_project"
    project_color = _make_structural_projection_color(cooperative_joints, joint_row_capacity)
    use_bias = is_iterate or projection

    _dispatch_one_cid, _ = _make_singleworld_dispatch_func(
        cloth_support=cloth_support,
        enable_column_timers=enable_column_timers,
        soft_tet_neohookean=soft_tet_neohookean,
        deformable_families=deformable_families,
        has_joints=has_joints,
        skip_joint_pgs=skip_joint_pgs,
        has_mass_splitting=has_mass_splitting,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        moving_surface_only=moving_surface_only,
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=use_bias,
        patch_friction=patch_friction,
        bilateral_joint_blocks=bilateral_joint_blocks,
    )
    _dispatch_rigid_direct_color = _make_singleworld_rigid_direct_color_func(
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_mass_splitting=has_mass_splitting,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        moving_surface_only=moving_surface_only,
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=use_bias,
        enable_column_timers=enable_column_timers,
        bilateral_joint_blocks=bilateral_joint_blocks,
        cooperative_joints=cooperative_joints,
        joint_row_capacity=joint_row_capacity,
        spread_contact_lanes=spread_contact_lanes,
    )

    @wp.func
    def tail_color(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        element_ids_by_color: wp.array[wp.int32],
        color_family_starts: wp.array[wp.int32],
        color_singleton_end: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        copy_state: CopyStateContainer,
        ms_batch_size: wp.int32,
        start: wp.int32,
        count: wp.int32,
        c: wp.int32,
        is_overflow_color: wp.bool,
        num_units: wp.int32,
        lane: wp.int32,
        block_dim: wp.int32,
    ):
        inner_steps = wp.int32(1)
        if is_overflow_color:
            inner_steps = ms_batch_size
        if wp.static(projection):
            project_color(
                constraints,
                bodies,
                particles,
                copy_state,
                element_ids_by_color,
                joint_pgs_enabled,
                start,
                count,
                num_joints,
                num_bodies,
                is_overflow_color,
                lane,
                block_dim,
            )
            return
        if wp.static(rigid_direct):
            if not is_overflow_color:
                _dispatch_rigid_direct_color(
                    constraints,
                    contact_cols,
                    bodies,
                    particles,
                    cc,
                    contacts,
                    copy_state,
                    element_ids_by_color,
                    color_family_starts,
                    color_singleton_end,
                    start,
                    count,
                    c,
                    num_joints,
                    joint_pgs_enabled,
                    num_bodies,
                    idt,
                    sor_boost,
                    lane,
                    block_dim,
                )
                return
        if lane < num_units:
            parallel_id = wp.int32(0)
            if is_overflow_color:
                parallel_id = lane
            t_slot_base = lane * inner_steps
            for inner in range(inner_steps):
                t_slot = t_slot_base + inner
                if t_slot >= count:
                    break
                cid = read1d_i32(element_ids_by_color, start + t_slot)
                _dispatch_one_cid(
                    constraints,
                    contact_cols,
                    bodies,
                    particles,
                    cc,
                    contacts,
                    copy_state,
                    num_joints,
                    joint_pgs_enabled,
                    num_cloth_triangles,
                    num_cloth_bending,
                    num_soft_tetrahedra,
                    num_soft_hexahedra,
                    num_bodies,
                    idt,
                    sor_boost,
                    cid,
                    start + t_slot,
                    parallel_id,
                )

    return tail_color


@functools.cache
def _make_singleworld_persistent_kernel(
    *,
    phase: str,
    cloth_support: bool,
    enable_column_timers: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_mass_splitting: bool = True,
    packed_contact_headers: bool = False,
    has_sleeping: bool = True,
    has_soft_contact_pd: bool = True,
    moving_surface_only: bool = False,
    rigid_direct: bool = False,
    direct_regular_colors: bool = False,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
    cooperative_joints: bool = False,
    joint_row_capacity: int = 6,
    cooperative_contacts: bool = False,
    adaptive_singleton_contacts: bool = False,
    spread_contact_lanes: bool = False,
):
    """Persistent-grid PGS kernel that solves the colour of one fixed sweep step.

    Used by the unrolled mass-splitting dispatcher and by the CPU sweep; CUDA
    sweeps run the same per-colour code inside
    :func:`_make_singleworld_one_launch_kernel`. A colour with at most
    ``fuse_threshold`` work units is skipped (pass ``-1`` to solve every colour).

    ``enable_column_timers`` brackets each per-cid dispatch with
    ``%globaltimer`` and atomic-adds elapsed microseconds to ``time_us``.
    """
    head_color = _make_singleworld_head_color_func(
        phase=phase,
        cloth_support=cloth_support,
        enable_column_timers=enable_column_timers,
        soft_tet_neohookean=soft_tet_neohookean,
        deformable_families=deformable_families,
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_mass_splitting=has_mass_splitting,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        moving_surface_only=moving_surface_only,
        rigid_direct=rigid_direct,
        direct_regular_colors=direct_regular_colors,
        patch_friction=patch_friction,
        bilateral_joint_blocks=bilateral_joint_blocks,
        cooperative_joints=cooperative_joints,
        joint_row_capacity=joint_row_capacity,
        cooperative_contacts=cooperative_contacts,
        adaptive_singleton_contacts=adaptive_singleton_contacts,
        spread_contact_lanes=spread_contact_lanes,
    )

    # Approximate float32 division and square roots shorten the latency-bound
    # contact chain of the iterate sweep (+4% Kapla). Prepare stays IEEE: its
    # mesh-manifold effective masses degrade the bicycle drivetrain.
    @wp.kernel(
        name=f"phoenx_singleworld_{phase}",
        enable_backward=False,
        module="unique",
        grid_stride=False,
        module_options={"fast_math": phase == "iterate"},
    )
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        element_ids_by_color: wp.array[wp.int32],
        color_starts: wp.array[wp.int32],
        color_family_starts: wp.array[wp.int32],
        color_singleton_end: wp.array[wp.int32],
        num_colors: wp.array[wp.int32],
        color_cursor: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        total_num_threads: wp.int32,
        fuse_threshold: wp.int32,
        copy_state: CopyStateContainer,
        max_colored_partitions: wp.int32,
        ms_batch_size: wp.int32,
        sweep_direction: wp.array[wp.int32],
        fixed_step_idx: wp.int32,
    ):
        tid = wp.tid()
        # The dispatcher knows this launch's colour index. No CTA reads the
        # cursor, so thread 0 may publish it while others still run.
        n_colors = num_colors[0]
        if fixed_step_idx >= n_colors:
            if tid == 0:
                color_cursor[0] = 0
            return
        cursor = n_colors - fixed_step_idx
        c = _color_for_step(fixed_step_idx, n_colors, sweep_direction[0], max_colored_partitions)
        start = color_starts[c]
        count = color_starts[c + wp.int32(1)] - start
        is_overflow_color = max_colored_partitions >= wp.int32(0) and c == max_colored_partitions
        num_units = count
        if is_overflow_color:
            num_units = (count + ms_batch_size - wp.int32(1)) / ms_batch_size
        if num_units <= fuse_threshold:
            return
        head_color(
            constraints,
            contact_cols,
            bodies,
            particles,
            idt,
            sor_boost,
            element_ids_by_color,
            color_family_starts,
            color_singleton_end,
            cc,
            contacts,
            num_joints,
            joint_pgs_enabled,
            num_cloth_triangles,
            num_cloth_bending,
            num_soft_tetrahedra,
            num_soft_hexahedra,
            num_bodies,
            copy_state,
            ms_batch_size,
            start,
            count,
            c,
            is_overflow_color,
            tid,
            total_num_threads,
        )
        if tid == 0:
            color_cursor[0] = cursor - 1

    return kernel


@functools.cache
def _make_singleworld_fused_kernel(
    *,
    phase: str,
    cloth_support: bool,
    enable_column_timers: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_mass_splitting: bool = True,
    packed_contact_headers: bool = False,
    has_sleeping: bool = True,
    has_soft_contact_pd: bool = True,
    moving_surface_only: bool = False,
    rigid_direct: bool = False,
    direct_regular_colors: bool = False,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
    cooperative_joints: bool = False,
    joint_row_capacity: int = 6,
    spread_contact_lanes: bool = False,
):
    """Single-block kernel that drains small colours from the cursor with
    ``__syncthreads`` between colours, stopping at the first colour above
    ``fuse_threshold``; same axes as :func:`_make_singleworld_persistent_kernel`."""
    tail_color = _make_singleworld_tail_color_func(
        phase=phase,
        cloth_support=cloth_support,
        enable_column_timers=enable_column_timers,
        soft_tet_neohookean=soft_tet_neohookean,
        deformable_families=deformable_families,
        has_joints=has_joints,
        has_contacts=has_contacts,
        skip_joint_pgs=skip_joint_pgs,
        has_mass_splitting=has_mass_splitting,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        moving_surface_only=moving_surface_only,
        rigid_direct=rigid_direct,
        direct_regular_colors=direct_regular_colors,
        patch_friction=patch_friction,
        bilateral_joint_blocks=bilateral_joint_blocks,
        cooperative_joints=cooperative_joints,
        joint_row_capacity=joint_row_capacity,
        spread_contact_lanes=spread_contact_lanes,
    )

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        element_ids_by_color: wp.array[wp.int32],
        color_starts: wp.array[wp.int32],
        color_family_starts: wp.array[wp.int32],
        color_singleton_end: wp.array[wp.int32],
        num_colors: wp.array[wp.int32],
        color_cursor: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        fuse_threshold: wp.int32,
        copy_state: CopyStateContainer,
        max_colored_partitions: wp.int32,
        ms_batch_size: wp.int32,
        sweep_direction: wp.array[wp.int32],
    ):
        _block, lane = wp.tid()
        cursor = color_cursor[0]
        while cursor > 0:
            start, count, c = _singleworld_color_range_from_cursor(
                color_starts, num_colors, cursor, sweep_direction, max_colored_partitions
            )
            is_overflow_color = max_colored_partitions >= wp.int32(0) and c == max_colored_partitions
            num_units = count
            if is_overflow_color:
                num_units = (count + ms_batch_size - wp.int32(1)) / ms_batch_size
            if num_units > fuse_threshold:
                break
            tail_color(
                constraints,
                contact_cols,
                bodies,
                particles,
                idt,
                sor_boost,
                element_ids_by_color,
                color_family_starts,
                color_singleton_end,
                cc,
                contacts,
                num_joints,
                joint_pgs_enabled,
                num_cloth_triangles,
                num_cloth_bending,
                num_soft_tetrahedra,
                num_soft_hexahedra,
                num_bodies,
                copy_state,
                ms_batch_size,
                start,
                count,
                c,
                is_overflow_color,
                num_units,
                lane,
                wp.block_dim(),
            )
            sync_block()
            cursor = cursor - 1
        if lane == 0:
            color_cursor[0] = cursor

    return kernel


def get_singleworld_kernel(
    *,
    phase: str,
    fused: bool,
    cloth_support: bool,
    enable_column_timers: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_mass_splitting: bool = True,
    packed_contact_headers: bool = False,
    has_sleeping: bool = True,
    has_soft_contact_pd: bool = True,
    moving_surface_only: bool = False,
    rigid_direct: bool = False,
    direct_regular_colors: bool = False,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
    cooperative_joints: bool = False,
    joint_row_capacity: int = 6,
    cooperative_contacts: bool = False,
    adaptive_singleton_contacts: bool = False,
    spread_contact_lanes: bool = False,
):
    """Lazy singleworld kernel builder. Each axis combination is cached
    after first build by the underlying factory's ``functools.cache``."""
    factory = _make_singleworld_fused_kernel if fused else _make_singleworld_persistent_kernel
    # Contact tiles remain on the head path; joint tiles also fit the fused block.
    extra = (
        {
            "cooperative_joints": cooperative_joints,
            "joint_row_capacity": joint_row_capacity,
            "spread_contact_lanes": spread_contact_lanes,
        }
        if fused
        else {
            "cooperative_joints": cooperative_joints,
            "joint_row_capacity": joint_row_capacity,
            "cooperative_contacts": cooperative_contacts,
            "adaptive_singleton_contacts": adaptive_singleton_contacts,
            "spread_contact_lanes": spread_contact_lanes,
        }
    )
    axes = {
        **extra,
        "phase": phase,
        "cloth_support": cloth_support,
        "enable_column_timers": enable_column_timers,
        "soft_tet_neohookean": soft_tet_neohookean,
        "deformable_families": deformable_families,
        "has_joints": has_joints,
        "has_contacts": has_contacts,
        "skip_joint_pgs": skip_joint_pgs,
        "has_mass_splitting": has_mass_splitting,
        "packed_contact_headers": packed_contact_headers,
        "has_sleeping": has_sleeping,
        "has_soft_contact_pd": has_soft_contact_pd,
        "rigid_direct": rigid_direct,
        "direct_regular_colors": direct_regular_colors,
        "patch_friction": patch_friction,
        "bilateral_joint_blocks": bilateral_joint_blocks,
    }
    if moving_surface_only:
        axes["moving_surface_only"] = True
    kernel = factory(**axes)
    # Lets the one-launch sweep rebuild the same per-colour code paths.
    kernel.phoenx_axes = tuple(sorted(axes.items()))
    return kernel


# ---------------------------------------------------------------------------
# One-launch single-world sweep: a co-resident persistent grid walks the
# large colours with a software grid barrier between colours and block 0
# drains the small colours with ``__syncthreads``, exactly like the fused
# tail. See ``PhoenXWorld._singleworld_head_plus_tail_sweep``.
# ---------------------------------------------------------------------------

#: Threads per block of the one-launch sweep. Equal to the fused tail's block
#: so block 0 runs the small colours with the tail's lane decomposition.
ONE_LAUNCH_BLOCK_DIM: int = FUSE_TAIL_BLOCK_DIM
_ONE_LAUNCH_WARPS_PER_BLOCK: int = ONE_LAUNCH_BLOCK_DIM // 32


@wp.func
def _singleworld_color_units(
    color_starts: wp.array[wp.int32],
    num_colors: wp.array[wp.int32],
    cursor: wp.int32,
    sweep_direction: wp.array[wp.int32],
    max_colored_partitions: wp.int32,
    ms_batch_size: wp.int32,
) -> wp.int32:
    """Work units of the colour at ``cursor``, as the head and the fused tail count them."""
    _start, count, c = _singleworld_color_range_from_cursor(
        color_starts, num_colors, cursor, sweep_direction, max_colored_partitions
    )
    if max_colored_partitions >= wp.int32(0) and c == max_colored_partitions:
        return (count + ms_batch_size - wp.int32(1)) / ms_batch_size
    return count


@functools.cache
def _make_singleworld_one_launch_kernel(head_axes: tuple, tail_axes: tuple, drain_tail: bool, fast_math: bool):
    """Persistent single-world sweep in one launch.

    Every block walks the colour cursor. A large colour (more work units than
    ``fuse_threshold``) runs on all blocks with the head's code path; each
    physical warp plays one or more of the head's virtual 32-lane blocks
    (virtual thread id ``vw * 32 + lane``, grid ``total_num_threads``), so the
    lane decomposition matches the persistent head launch exactly. A run of
    small colours runs on block 0 with the fused tail's code path and lane
    decomposition (``ONE_LAUNCH_BLOCK_DIM`` lanes, ``__syncthreads`` between
    colours). A grid barrier separates consecutive phases. Blocks other than
    block 0 leave once no large colour remains.

    With ``drain_tail`` false the kernel stops at the first small colour and
    leaves the cursor there for the fused tail kernel. The iterate head is
    compiled with fast math and the fused tail is not; one module cannot hold
    both, so that phase keeps the small colours in the separate tail kernel.

    The launch must be fully co-resident; see
    ``PhoenXWorld._one_launch_grid_blocks``.
    """
    head_color = _make_singleworld_head_color_func(**dict(head_axes))
    tail_color = _make_singleworld_tail_color_func(**dict(tail_axes))
    phase = dict(head_axes)["phase"]
    block_dim = ONE_LAUNCH_BLOCK_DIM
    warps_per_block = _ONE_LAUNCH_WARPS_PER_BLOCK

    @wp.kernel(
        name=f"phoenx_singleworld_one_launch_{phase}",
        enable_backward=False,
        module="unique",
        grid_stride=False,
        module_options={"fast_math": fast_math},
    )
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        element_ids_by_color: wp.array[wp.int32],
        color_starts: wp.array[wp.int32],
        color_family_starts: wp.array[wp.int32],
        color_singleton_end: wp.array[wp.int32],
        num_colors: wp.array[wp.int32],
        color_cursor: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        total_num_threads: wp.int32,
        fuse_threshold: wp.int32,
        copy_state: CopyStateContainer,
        max_colored_partitions: wp.int32,
        ms_batch_size: wp.int32,
        sweep_direction: wp.array[wp.int32],
        barrier: wp.array[wp.int32],
        num_blocks: wp.int32,
    ):
        tid = wp.tid()
        block = tid / wp.static(block_dim)
        lane = tid - block * wp.static(block_dim)
        warp_lane = lane % wp.int32(32)
        first_virtual_warp = block + num_blocks * (lane / wp.int32(32))
        virtual_warp_step = num_blocks * wp.static(warps_per_block)
        num_virtual_warps = total_num_threads / wp.int32(32)

        cursor = color_cursor[0]
        # Whether any block may have written since the last barrier.
        pending = wp.int32(0)
        while cursor > 0:
            # Colour ranges do not change during the sweep: decode the next one
            # before the barrier so its loads overlap the wait for other blocks.
            start, count, c = _singleworld_color_range_from_cursor(
                color_starts, num_colors, cursor, sweep_direction, max_colored_partitions
            )
            units = count
            if max_colored_partitions >= wp.int32(0) and c == max_colored_partitions:
                units = (count + ms_batch_size - wp.int32(1)) / ms_batch_size
            if units > fuse_threshold:
                if pending != 0:
                    grid_sync(barrier, num_blocks)
                is_overflow_color = max_colored_partitions >= wp.int32(0) and c == max_colored_partitions
                vw = first_virtual_warp
                while vw < num_virtual_warps:
                    head_color(
                        constraints,
                        contact_cols,
                        bodies,
                        particles,
                        idt,
                        sor_boost,
                        element_ids_by_color,
                        color_family_starts,
                        color_singleton_end,
                        cc,
                        contacts,
                        num_joints,
                        joint_pgs_enabled,
                        num_cloth_triangles,
                        num_cloth_bending,
                        num_soft_tetrahedra,
                        num_soft_hexahedra,
                        num_bodies,
                        copy_state,
                        ms_batch_size,
                        start,
                        count,
                        c,
                        is_overflow_color,
                        vw * wp.int32(32) + warp_lane,
                        total_num_threads,
                    )
                    vw += virtual_warp_step
                pending = wp.int32(1)
                cursor -= 1
            else:
                if wp.static(not drain_tail):
                    break
                # The small run ends at the next large colour, or ends the sweep.
                run_end = cursor - 1
                while run_end > 0:
                    if (
                        _singleworld_color_units(
                            color_starts, num_colors, run_end, sweep_direction, max_colored_partitions, ms_batch_size
                        )
                        > fuse_threshold
                    ):
                        break
                    run_end -= 1
                if pending != 0:
                    grid_sync(barrier, num_blocks)
                if block == 0:
                    while cursor > run_end:
                        start, count, c = _singleworld_color_range_from_cursor(
                            color_starts, num_colors, cursor, sweep_direction, max_colored_partitions
                        )
                        is_overflow_color = max_colored_partitions >= wp.int32(0) and c == max_colored_partitions
                        units = count
                        if is_overflow_color:
                            units = (count + ms_batch_size - wp.int32(1)) / ms_batch_size
                        tail_color(
                            constraints,
                            contact_cols,
                            bodies,
                            particles,
                            idt,
                            sor_boost,
                            element_ids_by_color,
                            color_family_starts,
                            color_singleton_end,
                            cc,
                            contacts,
                            num_joints,
                            joint_pgs_enabled,
                            num_cloth_triangles,
                            num_cloth_bending,
                            num_soft_tetrahedra,
                            num_soft_hexahedra,
                            num_bodies,
                            copy_state,
                            ms_batch_size,
                            start,
                            count,
                            c,
                            is_overflow_color,
                            units,
                            lane,
                            wp.static(block_dim),
                        )
                        sync_block()
                        cursor -= 1
                cursor = run_end
                pending = wp.int32(1)

        # Publish the cursor only after every block has read it.
        if grid_last_block(barrier, num_blocks) != 0:
            color_cursor[0] = cursor

    return kernel


def get_singleworld_one_launch_kernel(head_kernel, tail_kernel):
    """One-launch sweep for a head/fused-tail kernel pair from :func:`get_singleworld_kernel`.

    Returns ``(kernel, drain_tail)``, or ``None`` when the pair has no recorded axes.
    """
    head_axes = getattr(head_kernel, "phoenx_axes", None)
    tail_axes = getattr(tail_kernel, "phoenx_axes", None)
    if head_axes is None or tail_axes is None:
        return None
    head_fast = dict(head_axes)["phase"] == "iterate"
    # The fused tail is compiled without fast math; it can share a module
    # with the head only when the head is too.
    drain_tail = not head_fast
    return _make_singleworld_one_launch_kernel(head_axes, tail_axes, drain_tail, head_fast), drain_tail


@functools.cache
def get_multiworld_mass_splitting_kernel(
    *,
    phase: str,
    cloth_support: bool,
    enable_column_timers: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_sleeping: bool = True,
    has_soft_contact_pd: bool = True,
    packed_contact_headers: bool = False,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
    fused_iterations: bool = False,
    direct_regular_colors: bool = False,
):
    """Build a block-per-world mass-splitting sweep kernel.

    The standard path performs one prepare, biased iterate, or relaxation
    sweep. Rigid multi-world scenes may fuse all biased iterations: one block
    owns a complete world, including its overflow batches and copy-state
    reconciliation, so every momentum-preserving average remains ordered
    without a device-wide launch boundary.
    """
    if fused_iterations and phase != "iterate":
        raise ValueError("fused mass-splitting iterations require phase='iterate'")
    if direct_regular_colors and cloth_support:
        raise ValueError("direct regular colors require rigid-only worlds")
    is_prepare = phase == "prepare"
    is_cached_prepare = phase == "cached_prepare"
    use_bias = phase == "iterate"
    dispatch_one_cid, _ = _make_singleworld_dispatch_func(
        cloth_support=cloth_support,
        enable_column_timers=enable_column_timers,
        soft_tet_neohookean=soft_tet_neohookean,
        deformable_families=deformable_families,
        has_joints=has_joints,
        skip_joint_pgs=skip_joint_pgs,
        has_mass_splitting=True,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=use_bias,
        patch_friction=patch_friction,
        bilateral_joint_blocks=bilateral_joint_blocks,
    )
    dispatch_regular = dispatch_one_cid
    if direct_regular_colors:
        dispatch_regular, _ = _make_singleworld_dispatch_func(
            cloth_support=False,
            enable_column_timers=enable_column_timers,
            soft_tet_neohookean=False,
            has_joints=has_joints,
            skip_joint_pgs=skip_joint_pgs,
            has_mass_splitting=False,
            packed_contact_headers=packed_contact_headers,
            has_sleeping=has_sleeping,
            has_soft_contact_pd=has_soft_contact_pd,
            is_prepare=is_prepare,
            is_cached_prepare=is_cached_prepare,
            use_bias=use_bias,
            patch_friction=patch_friction,
            bilateral_joint_blocks=bilateral_joint_blocks,
        )

    @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        element_ids_by_color: wp.array[wp.int32],
        world_color_starts: wp.array2d[wp.int32],
        world_csr_offsets: wp.array[wp.int32],
        world_num_colors: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_worlds: wp.int32,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        copy_state: CopyStateContainer,
        max_colored_partitions: wp.int32,
        reverse: wp.int32,
        joint_only: wp.int32,
        world_body_ids: wp.array[wp.int32],
        world_body_offsets: wp.array[wp.int32],
        num_iterations: wp.int32,
        batch_size: wp.int32,
    ):
        tid = wp.tid()
        block_dim = wp.block_dim()
        world = tid / block_dim
        lane = tid - world * block_dim
        if world >= num_worlds:
            return

        num_colors = world_num_colors[world]
        world_base = world_csr_offsets[world]
        iteration_count = wp.int32(1)
        if wp.static(fused_iterations):
            iteration_count = num_iterations
        iteration = wp.int32(0)
        while iteration < iteration_count:
            direction = reverse
            if wp.static(fused_iterations):
                direction = iteration & wp.int32(1)
            step = wp.int32(0)
            while step < num_colors:
                color = _color_for_step(step, num_colors, direction, max_colored_partitions)
                start = world_color_starts[world, color]
                end = world_color_starts[world, color + wp.int32(1)]
                count = end - start
                if color != max_colored_partitions:
                    local = lane
                    while local < count:
                        slot = world_base + start + local
                        cid = element_ids_by_color[slot]
                        if joint_only == wp.int32(0) or cid < num_joints:
                            dispatch_regular(
                                constraints,
                                contact_cols,
                                bodies,
                                particles,
                                cc,
                                contacts,
                                copy_state,
                                num_joints,
                                joint_pgs_enabled,
                                num_cloth_triangles,
                                num_cloth_bending,
                                num_soft_tetrahedra,
                                num_soft_hexahedra,
                                num_bodies,
                                idt,
                                sor_boost,
                                cid,
                                slot,
                                wp.int32(0),
                            )
                        local += block_dim
                elif wp.static(fused_iterations or direct_regular_colors):
                    if wp.static(direct_regular_colors):
                        body_slot = world_body_offsets[world] + lane
                        body_end = world_body_offsets[world + wp.int32(1)]
                        while body_slot < body_end:
                            node = world_body_ids[body_slot]
                            copy_count = copy_state.count_per_node[node]
                            copy_start = wp.int32(0)
                            if node > wp.int32(0):
                                copy_start = copy_state.section_end[node - wp.int32(1)]
                            copy = copy_start
                            while copy < copy_start + copy_count:
                                copy_state.velocity[copy] = bodies.velocity[node]
                                copy_state.angular_velocity[copy] = bodies.angular_velocity[node]
                                copy += wp.int32(1)
                            body_slot += block_dim
                        sync_block()
                    batch = lane
                    num_batches = (count + batch_size - wp.int32(1)) / batch_size
                    while batch < num_batches:
                        inner = wp.int32(0)
                        while inner < batch_size:
                            local = batch * batch_size + inner
                            if local >= count:
                                break
                            slot = world_base + start + local
                            cid = element_ids_by_color[slot]
                            dispatch_one_cid(
                                constraints,
                                contact_cols,
                                bodies,
                                particles,
                                cc,
                                contacts,
                                copy_state,
                                num_joints,
                                joint_pgs_enabled,
                                num_cloth_triangles,
                                num_cloth_bending,
                                num_soft_tetrahedra,
                                num_soft_hexahedra,
                                num_bodies,
                                idt,
                                sor_boost,
                                cid,
                                slot,
                                batch,
                            )
                            inner += wp.int32(1)
                        batch += block_dim
                sync_block()
                step += wp.int32(1)

            if wp.static(fused_iterations or direct_regular_colors):
                body_slot = world_body_offsets[world] + lane
                body_end = world_body_offsets[world + wp.int32(1)]
                while body_slot < body_end:
                    node = world_body_ids[body_slot]
                    copy_count = copy_state.count_per_node[node]
                    reconcile = copy_count > wp.int32(1)
                    if wp.static(direct_regular_colors):
                        reconcile = copy_count > wp.int32(0)
                    if reconcile:
                        copy_start = wp.int32(0)
                        if node > wp.int32(0):
                            copy_start = copy_state.section_end[node - wp.int32(1)]
                        copy_end = copy_start + copy_count
                        sum_v = wp.vec3f(0.0)
                        sum_w = wp.vec3f(0.0)
                        copy = copy_start
                        while copy < copy_end:
                            sum_v += copy_state.velocity[copy]
                            sum_w += copy_state.angular_velocity[copy]
                            copy += wp.int32(1)
                        inv_count = wp.float32(1.0) / wp.float32(copy_count)
                        avg_v = sum_v * inv_count
                        avg_w = sum_w * inv_count
                        if wp.static(direct_regular_colors):
                            bodies.velocity[node] = avg_v
                            bodies.angular_velocity[node] = avg_w
                        else:
                            copy = copy_start
                            while copy < copy_end:
                                copy_state.velocity[copy] = avg_v
                                copy_state.angular_velocity[copy] = avg_w
                                copy += wp.int32(1)
                    body_slot += block_dim
                sync_block()
            iteration += wp.int32(1)

    return kernel


@functools.cache
def get_multiworld_mass_splitting_overflow_kernel(
    *,
    phase: str,
    cloth_support: bool,
    enable_column_timers: bool = False,
    soft_tet_neohookean: bool = False,
    deformable_families: int = DEFORMABLE_FAMILIES_ALL,
    has_joints: bool = True,
    has_contacts: bool = True,
    skip_joint_pgs: bool = False,
    has_sleeping: bool = True,
    has_soft_contact_pd: bool = True,
    packed_contact_headers: bool = False,
    patch_friction: bool = False,
    bilateral_joint_blocks: bool = False,
):
    """Build the global one-thread-per-overflow-row sweep kernel."""
    is_prepare = phase == "prepare"
    is_cached_prepare = phase == "cached_prepare"
    dispatch_one_cid, _ = _make_singleworld_dispatch_func(
        cloth_support=cloth_support,
        enable_column_timers=enable_column_timers,
        soft_tet_neohookean=soft_tet_neohookean,
        deformable_families=deformable_families,
        has_joints=has_joints,
        skip_joint_pgs=skip_joint_pgs,
        has_mass_splitting=True,
        packed_contact_headers=packed_contact_headers,
        has_sleeping=has_sleeping,
        has_soft_contact_pd=has_soft_contact_pd,
        is_prepare=is_prepare,
        is_cached_prepare=is_cached_prepare,
        use_bias=phase == "iterate",
        patch_friction=patch_friction,
        bilateral_joint_blocks=bilateral_joint_blocks,
    )

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        constraints: ConstraintContainer,
        contact_cols: ContactColumnContainer,
        bodies: BodyContainer,
        particles: ParticleContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        element_ids_by_color: wp.array[wp.int32],
        assigned: wp.array[wp.int32],
        row_partition: wp.array[wp.int32],
        row_batch_start: wp.array[wp.int32],
        num_active_constraints: wp.array[wp.int32],
        cc: ContactContainer,
        contacts: ContactViews,
        num_joints: wp.int32,
        joint_pgs_enabled: wp.array[wp.int32],
        num_cloth_triangles: wp.int32,
        num_cloth_bending: wp.int32,
        num_soft_tetrahedra: wp.int32,
        num_soft_hexahedra: wp.int32,
        num_bodies: wp.int32,
        copy_state: CopyStateContainer,
        overflow_color: wp.int32,
        batch_size: wp.int32,
        joint_only: wp.int32,
    ):
        slot = wp.tid()
        if slot >= num_active_constraints[0]:
            return
        cid = element_ids_by_color[slot]
        if assigned[cid] != overflow_color + wp.int32(1):
            return
        partition = row_partition[cid]
        if row_batch_start[cid] == wp.int32(0):
            return

        inner = wp.int32(0)
        while inner < batch_size:
            current_slot = slot + inner
            if current_slot >= num_active_constraints[0]:
                break
            current_cid = element_ids_by_color[current_slot]
            if assigned[current_cid] != overflow_color + wp.int32(1) or row_partition[current_cid] != partition:
                break
            if joint_only == wp.int32(0) or current_cid < num_joints:
                dispatch_one_cid(
                    constraints,
                    contact_cols,
                    bodies,
                    particles,
                    cc,
                    contacts,
                    copy_state,
                    num_joints,
                    joint_pgs_enabled,
                    num_cloth_triangles,
                    num_cloth_bending,
                    num_soft_tetrahedra,
                    num_soft_hexahedra,
                    num_bodies,
                    idt,
                    sor_boost,
                    current_cid,
                    current_slot,
                    partition,
                )
            inner += wp.int32(1)

    return kernel
