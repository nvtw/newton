# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp-cooperative contact-space blocks for reduced articulations."""

from __future__ import annotations

import functools
import itertools

import numpy as np
import warp as wp

from newton._src.geometry.active_prefix_sort import (
    ACTIVE_DISPATCH_MIN_ITEMS,
    active_prefix_sort_levels,
    dispatch_active_prefix,
    radix_sort_active_prefix,
)
from newton._src.geometry.flags import ShapeFlags
from newton._src.sim import Model
from newton._src.solvers.phoenx.articulations.reduced_contact import (
    _deferred_link_delta_twist,
    _deferred_point_velocity,
    _external_owner,
    _point_velocity,
    _prepare_contact_bias_geometry,
    flush_deferred_articulation,
    reduced_contact_can_stage,
    reduced_contact_commit,
    reduced_contact_iterate,
    reduced_contact_iterate_staged,
    reduced_contact_keep_biased,
    reduced_contact_packed_owner,
    reduced_contact_prepare,
    reduced_contact_stage,
)
from newton._src.solvers.phoenx.body import (
    EXTERNAL_SHARED,
    MOTION_KINEMATIC,
    BodyContainer,
    ReducedArticulationData,
    contact_point_weight,
    mat33_from_sym6,
)
from newton._src.solvers.phoenx.constraints.constraint_block import (
    BLOCK_LAMBDA_INF,
    BlockVector2Update,
    block_project_friction_delta_sor_2,
    block_solve_accumulated_inverse_bounded_1,
)
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    CONTACT_DWORDS,
    ContactColumnContainer,
    ContactViews,
    contact_get_body1,
    contact_get_body2,
    contact_get_contact_count,
    contact_get_contact_first,
    contact_get_friction,
    contact_get_friction_dynamic,
    contact_get_side0_kind,
    contact_get_side1_kind,
    contact_side_witness,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    ContactContainer,
    cc_get_bias,
    cc_get_bias_t1,
    cc_get_bias_t2,
    cc_get_eff_n,
    cc_get_eff_t1,
    cc_get_eff_t2,
    cc_get_normal,
    cc_get_normal_lambda,
    cc_get_surface_target,
    cc_get_tangent1,
    cc_get_tangent1_lambda,
    cc_get_tangent2_lambda,
    cc_reduced_soft_coefficients,
    cc_set_bias,
    cc_set_eff_n,
    cc_set_eff_t1,
    cc_set_eff_t2,
    cc_set_normal_lambda,
    cc_set_tangent1_lambda,
    cc_set_tangent2_lambda,
)
from newton._src.solvers.phoenx.constraints.contact_patch_friction import (
    contact_patch_project_torsion,
    contact_patch_project_velocity_update,
)
from newton._src.solvers.phoenx.constraints.contact_projection import (
    contact_project_coupled_velocity_update_no_soft_pd,
    contact_project_friction_metric,
)
from newton._src.solvers.phoenx.contact_endpoints import SHAPE_ENDPOINT_KIND_RIGID
from newton._src.solvers.phoenx.graph_coloring.graph_coloring_common import (
    ElementInteractionData,
    element_interaction_data_make,
)
from newton._src.solvers.phoenx.graph_coloring.graph_coloring_incremental import IncrementalContactPartitioner
from newton._src.solvers.phoenx.helpers.data_packing import (
    reinterpret_float_as_int,
    reinterpret_int_as_float,
)
from newton._src.solvers.phoenx.helpers.lane_collectives import (
    lane_ballot,
    masked_shuffle_spatial,
    shuffle_lane_float,
    subgroup_shuffle_int,
    sync_lane_mask,
    sync_lanes,
)
from newton._src.solvers.phoenx.helpers.scan_and_sort import sort_variable_length_int64

_POINTS_PER_PAGE = 32
_MAX_ROWS = 3 * _POINTS_PER_PAGE
_CACHED_PAGE_COUNT = 2
_BLOCK_DIM = 32
_PATCH_SOLVE_MIN_BLOCKS_PER_SM = 24
_PACKED_GATHER_TILE_WIDTH = 8
_RESPONSE_TILE = 32
_RESPONSE_ROW_TILES = _MAX_ROWS // _RESPONSE_TILE
_RESPONSE_DOF_TILES = 2
_RESPONSE_TILES_PER_ARTICULATION = _RESPONSE_ROW_TILES * _RESPONSE_DOF_TILES
_MAX_DOFS = 64
_FALLBACK_MAX_COLORED_PARTITIONS = 63
_FALLBACK_BLOCK_DIM = 256
_FALLBACK_SERIAL_WORLDS_PER_SM = 16
_vec6 = wp.types.vector(length=6, dtype=wp.float32)

_INT64_MAX = 9223372036854775807


def _fallback_world_block_dim(world_count: int, sm_count: int) -> int:
    """Expose more blocks while serial world work cannot fill the GPU."""
    return 1 if world_count < _FALLBACK_SERIAL_WORLDS_PER_SM * sm_count else 32


#: Shape pairs per shape above which a pair list is a large world's all-against-all list.
_DENSE_PAIR_LIST_RATIO = 64


def shape_pairs_are_dense(model: Model) -> bool:
    """Return whether the model's shape pairs grow with the square of its shapes.

    Replicated worlds list a few pairs per shape. One large world lists nearly
    every shape against every other: walking, or even building, that list
    costs more than finding the touching pairs spatially.
    """
    return int(model.shape_contact_pair_count or 0) > _DENSE_PAIR_LIST_RATIO * int(model.shape_count)


def _model_pair_endpoints(model: Model):
    """Return the bodies, articulations, and static flags of the model's shape pairs, or ``None``."""
    capacity = getattr(model, "_dynamic_capacity", None)
    if capacity is not None and capacity.shape_count:
        return None  # runtime shapes create pairs the model never listed
    if shape_pairs_are_dense(model):
        return None  # any shape may meet any other: the per-step schedule decides
    pairs_array = getattr(model, "shape_contact_pairs", None)
    if pairs_array is None or model.shape_body is None:
        return None
    pairs = pairs_array.numpy()
    body_articulation = np.full(int(model.body_count), -1, dtype=np.int32)
    articulation_start = model.articulation_start.numpy()
    articulation_end = model.articulation_end.numpy()
    joint_child = model.joint_child.numpy()
    for articulation in range(int(model.articulation_count)):
        start = int(articulation_start[articulation])
        end = int(articulation_end[articulation])
        body_articulation[joint_child[start:end]] = articulation

    shape_body = model.shape_body.numpy()
    body0 = shape_body[pairs[:, 0]]
    body1 = shape_body[pairs[:, 1]]
    articulation0 = np.where(body0 >= 0, body_articulation[np.maximum(body0, 0)], -1)
    articulation1 = np.where(body1 >= 0, body_articulation[np.maximum(body1, 0)], -1)
    inverse_mass = model.body_inv_mass.numpy()
    static0 = (body0 < 0) | (inverse_mass[np.maximum(body0, 0)] == 0.0)
    static1 = (body1 < 0) | (inverse_mass[np.maximum(body1, 0)] == 0.0)
    return pairs, body0, body1, articulation0, articulation1, static0, static1


def _external_rigid_owners(model: Model, allow_internal: bool) -> tuple[np.ndarray, bool] | None:
    """Assign each free rigid body that pairs with a tree to that tree's fused substep.

    Returns the articulation per model body, -1 for the others, and whether
    two links of one tree may touch; or ``None`` unless every pair is a tree against
    static geometry, a tree against a free body that pairs with no other tree, two
    links of one tree where ``allow_internal``, or free of trees.
    """
    endpoints = _model_pair_endpoints(model)
    if endpoints is None:
        return None
    _pairs, body0, body1, articulation0, articulation1, static0, static1 = endpoints
    reduced0 = articulation0 >= 0
    reduced1 = articulation1 >= 0
    internal = reduced0 & reduced1 & (articulation0 == articulation1)
    if np.any(reduced0 & reduced1 & ~internal) or (np.any(internal) and not allow_internal):
        return None
    owners = np.full(int(model.body_count), -1, dtype=np.int32)
    coupled = ((reduced0 & ~static1) | (reduced1 & ~static0)) & ~internal
    bodies = np.where(reduced0, body1, body0)[coupled]
    articulations = np.where(reduced0, articulation0, articulation1)[coupled]
    for body, articulation in zip(bodies.tolist(), articulations.tolist(), strict=True):
        if owners[body] >= 0 and owners[body] != articulation:
            return None
        owners[body] = articulation
    return owners, bool(np.any(internal))


def _links_of_a_tree_may_touch(model: Model) -> bool:
    """Return whether the collision groups and filters let two links of one tree collide."""
    capacity = getattr(model, "_dynamic_capacity", None)
    if capacity is not None and capacity.shape_count:
        return True  # shapes created at runtime may join any link
    shape_body = model.shape_body.numpy()
    flags = model.shape_flags.numpy()
    group = model.shape_collision_group.numpy()
    body_articulation = np.full(int(model.body_count), -1, dtype=np.int64)
    articulation_start = model.articulation_start.numpy()
    articulation_end = model.articulation_end.numpy()
    joint_child = model.joint_child.numpy()
    for articulation in range(int(model.articulation_count)):
        body_articulation[joint_child[articulation_start[articulation] : articulation_end[articulation]]] = articulation
    shapes = np.flatnonzero((shape_body >= 0) & ((flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0) & (group != 0))
    shapes = shapes[body_articulation[shape_body[shapes]] >= 0]
    owner = body_articulation[shape_body[shapes]]
    order = np.argsort(owner, kind="stable")
    shapes, owner = shapes[order], owner[order]
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1], True])
    upper: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    first, second = [], []
    for begin, end in itertools.pairwise(starts):
        count = int(end - begin)
        if count not in upper:
            upper[count] = np.triu_indices(count, 1)
        rows, columns = upper[count]
        first.append(shapes[begin + rows])
        second.append(shapes[begin + columns])
    if not first:
        return False
    a = np.concatenate(first)
    b = np.concatenate(second)
    # Positive groups meet themselves and negative ones; negative groups meet all but themselves.
    meet = np.where(group[a] > 0, (group[a] == group[b]) | (group[b] < 0), group[a] != group[b])
    meet &= shape_body[a] != shape_body[b]
    a, b = a[meet], b[meet]
    if a.size == 0:
        return False
    return not bool(np.all(model.shape_collision_filter_mask(np.stack((a, b), axis=1))))


def _free_bodies_may_touch_trees(model: Model) -> tuple[bool, bool]:
    """Return whether free rigid bodies may touch trees, and whether two links of one tree may.

    Without a pair list, as with shapes created at runtime, any free body may; two links of
    one tree may unless the collision filters keep all of its shapes apart.
    """
    endpoints = _model_pair_endpoints(model)
    if endpoints is None:
        return True, _links_of_a_tree_may_touch(model)
    _pairs, _body0, _body1, articulation0, articulation1, static0, static1 = endpoints
    reduced0 = articulation0 >= 0
    reduced1 = articulation1 >= 0
    internal = reduced0 & reduced1 & (articulation0 == articulation1)
    free = (reduced0 & ~reduced1 & ~static1) | (reduced1 & ~reduced0 & ~static0)
    return bool(np.any(free)), bool(np.any(internal))


@wp.kernel(enable_backward=False)
def _reset_external_owner_kernel(lowest: wp.array[wp.int32], highest: wp.array[wp.int32]):
    body = wp.tid()
    lowest[body] = wp.int32(2147483647)
    highest[body] = wp.int32(-1)


@wp.kernel(enable_backward=False)
def _mark_external_owner_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    num_columns: wp.array[wp.int32],
    lowest: wp.array[wp.int32],
    highest: wp.array[wp.int32],
):
    """Record the trees that touch each free rigid body in this step's contact columns."""
    column = wp.tid()
    if column >= num_columns[0]:
        return
    if contact_get_side0_kind(columns, column) != wp.int32(SHAPE_ENDPOINT_KIND_RIGID) or contact_get_side1_kind(
        columns, column
    ) != wp.int32(SHAPE_ENDPOINT_KIND_RIGID):
        return
    body0 = contact_get_body1(columns, column)
    body1 = contact_get_body2(columns, column)
    articulation0 = bodies.reduced.body_articulation[body0]
    articulation1 = bodies.reduced.body_articulation[body1]
    if (articulation0 >= wp.int32(0)) == (articulation1 >= wp.int32(0)):
        return
    tree = articulation0
    other = body1
    if articulation1 >= wp.int32(0):
        tree = articulation1
        other = body0
    if bodies.inverse_mass[other] == wp.float32(0.0) or bodies.motion_type[other] == MOTION_KINEMATIC:
        return
    wp.atomic_min(lowest, other, tree)
    wp.atomic_max(highest, other, tree)


@wp.kernel(enable_backward=False)
def _mark_third_external_owner_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    num_columns: wp.array[wp.int32],
    lowest: wp.array[wp.int32],
    highest: wp.array[wp.int32],
    crowded: wp.array[wp.int32],
):
    """Flag the free rigid bodies that more than two trees touch."""
    column = wp.tid()
    if column >= num_columns[0]:
        return
    if contact_get_side0_kind(columns, column) != wp.int32(SHAPE_ENDPOINT_KIND_RIGID) or contact_get_side1_kind(
        columns, column
    ) != wp.int32(SHAPE_ENDPOINT_KIND_RIGID):
        return
    body0 = contact_get_body1(columns, column)
    body1 = contact_get_body2(columns, column)
    articulation0 = bodies.reduced.body_articulation[body0]
    articulation1 = bodies.reduced.body_articulation[body1]
    if (articulation0 >= wp.int32(0)) == (articulation1 >= wp.int32(0)):
        return
    tree = articulation0
    other = body1
    if articulation1 >= wp.int32(0):
        tree = articulation1
        other = body0
    if tree != lowest[other] and tree != highest[other]:
        crowded[other] = wp.int32(1)


@wp.kernel(enable_backward=False)
def _resolve_external_owner_kernel(
    lowest: wp.array[wp.int32],
    highest: wp.array[wp.int32],
    crowded: wp.array[wp.int32],
    external_owner: wp.array[wp.int32],
):
    """Decide which fused substeps solve each free body's contacts in this step.

    A body touched by one tree joins that tree. One touched by two is solved by both, each
    with half of its mass. More trees leave it to the solve between the fused kernels.
    """
    body = wp.tid()
    owner = wp.int32(-1)
    if highest[body] >= wp.int32(0):
        if lowest[body] == highest[body]:
            owner = lowest[body]
        elif crowded[body] == wp.int32(0):
            owner = EXTERNAL_SHARED
    external_owner[body] = owner
    crowded[body] = wp.int32(0)


@wp.kernel(enable_backward=False)
def _combine_shared_external_kernel(bodies: BodyContainer):
    """Give a shared free body the mean velocity change of its two halves.

    Each half has half the mass, so the mean is the change the sum of both impulses gives
    the whole body. The two terms always add in the same order.
    """
    body = wp.tid()
    data = bodies.reduced
    if data.external_owner[body] != EXTERNAL_SHARED:
        return
    low = 2 * body
    high = low + 1
    bodies.velocity[body] += 0.5 * (data.external_delta_linear[low] + data.external_delta_linear[high])
    bodies.angular_velocity[body] += 0.5 * (data.external_delta_angular[low] + data.external_delta_angular[high])
    data.external_delta_linear[low] = wp.vec3(0.0)
    data.external_delta_linear[high] = wp.vec3(0.0)
    data.external_delta_angular[low] = wp.vec3(0.0)
    data.external_delta_angular[high] = wp.vec3(0.0)


def _fallback_impossible_from_model_pairs(
    model: Model, external_owner: np.ndarray | None = None
) -> tuple[bool, bool, bool, bool, bool]:
    """Prove whether model-generated rigid pairs can require fallback.

    ``external_owner`` are the free bodies a fused substep solves with, see
    :func:`_external_rigid_owners`; their pairs and the pairs free of trees need no
    fallback. The last entry tells whether a pair without an articulated endpoint can
    move a body, which makes it a contact for the regular solver.
    """
    endpoints = _model_pair_endpoints(model)
    if endpoints is None:
        return False, False, False, False, True
    pairs, body0, body1, articulation0, articulation1, static0, static1 = endpoints
    if pairs.size == 0:
        return True, True, True, True, False
    reduced0 = articulation0 >= 0
    reduced1 = articulation1 >= 0
    block_owned = (reduced0 & ~reduced1 & static1) | (reduced1 & ~reduced0 & static0)
    free_rigid = bool(np.any(~reduced0 & ~reduced1 & ~(static0 & static1)))
    safe = not bool(np.any(~block_owned))
    # The regular solver and the fused substep own every pair that is not a tree's own.
    impossible = safe or external_owner is not None
    owner = np.where(reduced0, articulation0, articulation1)
    shape_order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    shape_owner = owner[shape_order]
    shape_grouped = bool(np.all(shape_owner[1:] >= shape_owner[:-1]))
    body_lo = np.minimum(body0, body1).astype(np.int64)
    body_hi = np.maximum(body0, body1).astype(np.int64)
    body_key = body_lo * np.int64(max(1, int(model.body_count))) + body_hi
    body_order = np.argsort(body_key, kind="stable")
    body_owner = owner[body_order]
    body_grouped = bool(np.all(body_owner[1:] >= body_owner[:-1]))
    return impossible, impossible, safe and shape_grouped, safe and body_grouped, free_rigid


@wp.kernel(enable_backward=False)
def _clear_contact_schedule_counts_kernel(section_end: wp.array[wp.int32]):
    section_end[wp.tid()] = wp.int32(0)


@wp.kernel(enable_backward=False)
def _clear_contact_ownership_counts_kernel(
    classic_count: wp.array[wp.int32],
    reduced_count: wp.array[wp.int32],
):
    classic_count[0] = wp.int32(0)
    reduced_count[0] = wp.int32(0)


@wp.kernel(enable_backward=False)
def _classify_contact_ownership_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    free_rigid_classic: wp.bool,
    num_columns: wp.array[wp.int32],
    keys: wp.array[wp.int64],
    values: wp.array[wp.int32],
    classic_count: wp.array[wp.int32],
    reduced_count: wp.array[wp.int32],
    pair_source: wp.array[wp.int32],
    snapshot_data: wp.array2d[wp.float32],
    snapshot_pair: wp.array[wp.int32],
):
    column = wp.tid()
    values[column] = column
    if column >= num_columns[0]:
        keys[column] = wp.int64(_INT64_MAX)
        return
    # Snapshot the active columns for the reorder that follows the sort.
    for row in range(snapshot_data.shape[0]):
        snapshot_data[row, column] = columns.data[row, column]
    snapshot_pair[column] = pair_source[column]
    is_rigid = contact_get_side0_kind(columns, column) == wp.int32(
        SHAPE_ENDPOINT_KIND_RIGID
    ) and contact_get_side1_kind(columns, column) == wp.int32(SHAPE_ENDPOINT_KIND_RIGID)
    if free_rigid_classic:
        # Contacts without an articulated endpoint need no reduced response.
        is_rigid = bodies.reduced.body_articulation[contact_get_body1(columns, column)] >= wp.int32(
            0
        ) or bodies.reduced.body_articulation[contact_get_body2(columns, column)] >= wp.int32(0)
    ownership = wp.int32(1) if is_rigid else wp.int32(0)
    # The sorts are stable: columns of one owner keep their order.
    keys[column] = wp.int64(ownership)
    if is_rigid:
        wp.atomic_add(reduced_count, 0, wp.int32(1))
    else:
        wp.atomic_add(classic_count, 0, wp.int32(1))


@wp.kernel(enable_backward=False)
def _mark_cross_trees_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    reduced_column_count: wp.array[wp.int32],
    articulation_count: wp.int32,
    section_end: wp.array[wp.int32],
    schedule_columns: wp.array[wp.int32],
    cross_tree: wp.array[wp.int32],
):
    """Flag the trees of the columns that no articulation owns."""
    offset, side = wp.tid()
    first = wp.int32(0)
    if articulation_count > 0:
        first = section_end[articulation_count - 1]
    if first + offset >= reduced_column_count[0]:
        return
    column = schedule_columns[first + offset]
    body = contact_get_body1(columns, column)
    if side == 1:
        body = contact_get_body2(columns, column)
    articulation = bodies.reduced.body_articulation[body]
    if articulation >= wp.int32(0):
        cross_tree[articulation] = wp.int32(1)


@wp.kernel(enable_backward=False)
def _count_cross_columns_kernel(
    section_end: wp.array[wp.int32], articulation_count: wp.int32, cross_column_count: wp.array[wp.int32]
):
    """Count the scheduled columns that no articulation owns: the sections after the articulations'."""
    owned = wp.int32(0)
    if articulation_count > 0:
        owned = section_end[articulation_count - 1]
    cross_column_count[0] = section_end[section_end.shape[0] - 1] - owned


@wp.kernel(enable_backward=False)
def _reorder_contact_columns_kernel(
    source_data: wp.array2d[wp.float32],
    source_pair: wp.array[wp.int32],
    num_columns: wp.array[wp.int32],
    permutation: wp.array[wp.int32],
    destination_data: wp.array2d[wp.float32],
    destination_pair: wp.array[wp.int32],
):
    column = wp.tid()
    if column >= num_columns[0]:
        return
    source = permutation[column]
    for row in range(source_data.shape[0]):
        destination_data[row, column] = source_data[row, source]
    destination_pair[column] = source_pair[source]


@wp.kernel(enable_backward=False)
def _set_rigid_only_ownership_kernel(
    num_columns: wp.array[wp.int32],
    contact_offset: wp.int32,
    classic_count: wp.array[wp.int32],
    reduced_count: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
):
    classic_count[0] = wp.int32(0)
    reduced_count[0] = num_columns[0]
    num_active_constraints[0] = contact_offset


@wp.kernel(enable_backward=False)
def _set_regular_constraint_count_kernel(
    contact_offset: wp.int32,
    classic_contact_count: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
):
    num_active_constraints[0] = contact_offset + classic_contact_count[0]


@wp.kernel(enable_backward=False)
def _classify_reduced_contact_columns_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    num_columns: wp.array[wp.int32],
    classic_column_count: wp.array[wp.int32],
    articulation_count: wp.int32,
    allow_internal: wp.bool,
    keys: wp.array[wp.int64],
    values: wp.array[wp.int32],
    section_end: wp.array[wp.int32],
):
    """Assign each active column to one deterministic articulation/world run."""
    column = wp.tid()
    values[column] = column
    if column >= num_columns[0]:
        keys[column] = wp.int64(_INT64_MAX)
        return

    # The classic prefix belongs to the regular solver.
    if column < classic_column_count[0] or (
        contact_get_side0_kind(columns, column) != wp.int32(SHAPE_ENDPOINT_KIND_RIGID)
        or contact_get_side1_kind(columns, column) != wp.int32(SHAPE_ENDPOINT_KIND_RIGID)
    ):
        keys[column] = wp.int64(_INT64_MAX)
        return

    owner = reduced_contact_packed_owner(columns, column, bodies, allow_internal)
    group = owner
    if owner < wp.int32(0):
        body0 = contact_get_body1(columns, column)
        body1 = contact_get_body2(columns, column)
        group = articulation_count + wp.max(bodies.world_id[body0], bodies.world_id[body1])
    # The sorts are stable: columns of one run keep their order.
    keys[column] = wp.int64(group)
    wp.atomic_add(section_end, group, wp.int32(1))


@wp.kernel(enable_backward=False, grid_stride=False)
def _classify_grouped_reduced_contact_columns_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    num_columns: wp.array[wp.int32],
    classic_column_count: wp.array[wp.int32],
    allow_internal: wp.bool,
    values: wp.array[wp.int32],
    section_end: wp.array[wp.int32],
):
    column = wp.tid()
    if column >= num_columns[0]:
        return
    if column < classic_column_count[0] or (
        contact_get_side0_kind(columns, column) != wp.int32(SHAPE_ENDPOINT_KIND_RIGID)
        or contact_get_side1_kind(columns, column) != wp.int32(SHAPE_ENDPOINT_KIND_RIGID)
    ):
        return
    owner = reduced_contact_packed_owner(columns, column, bodies, allow_internal)
    if owner < wp.int32(0):
        return
    values[column - classic_column_count[0]] = column
    wp.atomic_add(section_end, owner, wp.int32(1))


@wp.func
def _fallback_contact_nodes(columns: ContactColumnContainer, bodies: BodyContainer, column: wp.int32) -> wp.vec2i:
    """Coloring nodes of one fallback column; a reduced articulation is one node."""
    body0 = contact_get_body1(columns, column)
    body1 = contact_get_body2(columns, column)
    node0 = wp.int32(-1)
    node1 = wp.int32(-1)
    if bodies.inverse_mass[body0] != wp.float32(0.0):
        node0 = bodies.constraint_node[body0]
    if bodies.inverse_mass[body1] != wp.float32(0.0):
        node1 = bodies.constraint_node[body1]
    if node1 == node0:
        node1 = wp.int32(-1)
    if node0 < wp.int32(0):
        node0 = node1
        node1 = wp.int32(-1)
    return wp.vec2i(node0, node1)


@wp.kernel(enable_backward=False)
def _key_fallback_contact_columns_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    reduced_column_count: wp.array[wp.int32],
    articulation_count: wp.int32,
    schedule_section_end: wp.array[wp.int32],
    scheduled_column: wp.array[wp.int32],
    fallback_count: wp.array[wp.int32],
    fallback_key: wp.array[wp.int64],
    fallback_column: wp.array[wp.int32],
):
    """Key fallback columns by node pair so one pair's columns become one run."""
    fallback = wp.tid()
    start = schedule_section_end[articulation_count - wp.int32(1)]
    count = reduced_column_count[0] - start
    if fallback == wp.int32(0):
        fallback_count[0] = count
    if fallback >= count:
        # The sort wants the sentinel behind the keys in use.
        fallback_key[fallback] = wp.int64(_INT64_MAX)
        return
    column = scheduled_column[start + fallback]
    nodes = _fallback_contact_nodes(columns, bodies, column)
    low = wp.min(nodes[0], nodes[1]) + wp.int32(1)
    high = wp.max(nodes[0], nodes[1]) + wp.int32(1)
    # Ties keep the deterministic schedule order because the radix sort is stable.
    fallback_key[fallback] = (wp.int64(high) << wp.int64(32)) | wp.int64(low)
    fallback_column[fallback] = column


@wp.kernel(enable_backward=False)
def _mark_fallback_runs_kernel(
    fallback_count: wp.array[wp.int32],
    fallback_key: wp.array[wp.int64],
    run_head: wp.array[wp.int32],
):
    fallback = wp.tid()
    head = wp.int32(0)
    if fallback < fallback_count[0]:
        if fallback == wp.int32(0) or fallback_key[fallback] != fallback_key[fallback - wp.int32(1)]:
            head = wp.int32(1)
    run_head[fallback] = head


@wp.kernel(enable_backward=False)
def _compact_fallback_runs_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    fallback_count: wp.array[wp.int32],
    fallback_key: wp.array[wp.int64],
    fallback_column: wp.array[wp.int32],
    run_index: wp.array[wp.int32],
    run_count: wp.array[wp.int32],
    run_start: wp.array[wp.int32],
    fallback_element: wp.array[ElementInteractionData],
):
    """Turn each run of equal node pairs into one coloring element."""
    fallback = wp.tid()
    count = fallback_count[0]
    if fallback == wp.int32(0):
        runs = wp.int32(0)
        if count > wp.int32(0):
            runs = run_index[count - wp.int32(1)]
        run_count[0] = runs
        run_start[runs] = count
    if fallback >= count:
        return
    if fallback > wp.int32(0) and fallback_key[fallback] == fallback_key[fallback - wp.int32(1)]:
        return
    run = run_index[fallback] - wp.int32(1)
    run_start[run] = fallback
    nodes = _fallback_contact_nodes(columns, bodies, fallback_column[fallback])
    fallback_element[run] = element_interaction_data_make(
        nodes[0], nodes[1], wp.int32(-1), wp.int32(-1), wp.int32(-1), wp.int32(-1), wp.int32(-1), wp.int32(-1)
    )


@wp.func
def _solve_fallback_contact_column(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    sor_boost: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
    cross_mobility: wp.array[wp.vec3],
    column: wp.int32,
    phase: wp.int32,
    use_bias: wp.bool,
):
    # Contacts between different articulations or rigid bodies defer their articulated
    # impulses, which costs one root path per endpoint. Contacts inside one
    # articulation need the exact coupled response, so they flush pending impulses first.
    articulation0 = bodies.reduced.body_articulation[contact_get_body1(columns, column)]
    articulation1 = bodies.reduced.body_articulation[contact_get_body2(columns, column)]
    internal = articulation0 >= wp.int32(0) and articulation0 == articulation1
    if internal:
        flush_deferred_articulation(bodies, articulation0)
    if phase == wp.int32(0):
        reduced_contact_prepare(
            columns, column, bodies, idt, cc, contacts, not internal, use_bias, wp.bool(True), cross_mobility
        )
    else:
        reduced_contact_iterate(
            columns, column, bodies, idt, sor_boost, cc, contacts, use_bias, not internal, cross_mobility
        )


@wp.kernel(enable_backward=False, module="unique")
def _flush_fallback_contacts_kernel(bodies: BodyContainer):
    flush_deferred_articulation(bodies, wp.tid())


@wp.kernel(enable_backward=False, module="unique")
def _solve_fallback_single_color_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    sor_boost: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
    cross_mobility: wp.array[wp.vec3],
    fallback_column: wp.array[wp.int32],
    fallback_run_start: wp.array[wp.int32],
    element_ids_by_color: wp.array[wp.int32],
    color_starts: wp.array[wp.int32],
    worker_count: wp.int32,
    prepare: wp.bool,
    sweeps: wp.int32,
    use_bias: wp.bool,
    relax_sweeps: wp.int32,
):
    """Prepare and sweep the runs of the only color in one launch.

    Runs of one color share no body, so each run takes all its sweeps on its own with the
    result of one launch per sweep. A nonnegative ``relax_sweeps`` records the links'
    wrenches after the sweeps and adds that many sweeps without bias.
    """
    # One run per warp: runs differ in their points, paths and branches, and a warp walks
    # the branches of its lanes one after the other.
    tid = wp.tid()
    if tid % wp.int32(32) != wp.int32(0):
        return
    stride = wp.max(worker_count / wp.int32(32), wp.int32(1))
    index = color_starts[0] + tid / wp.int32(32)
    end = color_starts[1]
    while index < end:
        run = element_ids_by_color[index]
        first = fallback_run_start[run]
        last = fallback_run_start[run + wp.int32(1)]
        column = fallback_column[first]
        # The only column between these two trees: their links' deferred state stays in
        # registers over all sweeps instead of being read from each root path again.
        staged = last == first + wp.int32(1) and reduced_contact_can_stage(columns, column, bodies)
        # Pass -1 prepares; passes below ``sweeps`` sweep with bias; pass ``sweeps`` records the
        # biased wrenches when ``relax_sweeps`` is nonnegative; later passes relax without bias.
        # One call site per solve keeps the inlined code, and with it the compile, small.
        passes = sweeps + wp.max(relax_sweeps, wp.int32(0)) + wp.int32(1)
        for solve_pass in range(wp.where(prepare, wp.int32(-1), wp.int32(0)), wp.where(staged, wp.int32(0), passes)):
            if solve_pass == sweeps:
                if relax_sweeps >= wp.int32(0):
                    for fallback in range(first, last):
                        reduced_contact_keep_biased(
                            columns, fallback_column[fallback], bodies, wp.spatial_vector(), wp.spatial_vector()
                        )
                continue
            for fallback in range(first, last):
                _solve_fallback_contact_column(
                    columns,
                    bodies,
                    idt,
                    sor_boost,
                    cc,
                    contacts,
                    cross_mobility,
                    fallback_column[fallback],
                    wp.where(solve_pass < wp.int32(0), wp.int32(0), wp.int32(1)),
                    use_bias and solve_pass < sweeps,
                )
        if staged:
            twist0, twist1 = reduced_contact_stage(columns, column, bodies)
            wrench0 = wp.spatial_vector()
            wrench1 = wp.spatial_vector()
            for solve_pass in range(passes):
                if solve_pass == sweeps:
                    if relax_sweeps >= wp.int32(0):
                        reduced_contact_keep_biased(columns, column, bodies, wrench0, wrench1)
                    continue
                twist0, twist1, wrench0, wrench1 = reduced_contact_iterate_staged(
                    columns,
                    column,
                    bodies,
                    idt,
                    sor_boost,
                    cc,
                    contacts,
                    use_bias and solve_pass < sweeps,
                    wp.bool(True),
                    cross_mobility,
                    wp.bool(True),
                    twist0,
                    twist1,
                    wrench0,
                    wrench1,
                )
            reduced_contact_commit(columns, column, bodies, wrench0, wrench1)
        index += stride


@wp.kernel(enable_backward=False)
def _single_color_kernel(num_colors: wp.array[wp.int32], single: wp.array[wp.int32]):
    single[0] = wp.where(num_colors[0] == 1, 1, 0)


@wp.kernel(enable_backward=False, module="unique")
def _solve_fallback_contact_color_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    sor_boost: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
    cross_mobility: wp.array[wp.vec3],
    fallback_column: wp.array[wp.int32],
    fallback_run_start: wp.array[wp.int32],
    element_ids_by_color: wp.array[wp.int32],
    color_starts: wp.array[wp.int32],
    num_colors: wp.array[wp.int32],
    color_cursor: wp.array[wp.int32],
    sweep_direction: wp.array[wp.int32],
    max_colored_partitions: wp.int32,
    worker_count: wp.int32,
    phase: wp.int32,
    use_bias: wp.bool,
):
    tid = wp.tid()
    cursor = color_cursor[0]
    if cursor <= wp.int32(0):
        return
    color_count = num_colors[0]
    step = color_count - cursor
    color = step
    has_overflow = color_count > max_colored_partitions
    if sweep_direction[0] != wp.int32(0):
        if has_overflow and step == max_colored_partitions:
            color = max_colored_partitions
        else:
            regular_count = wp.min(color_count, max_colored_partitions)
            color = regular_count - wp.int32(1) - step
    start = color_starts[color]
    end = color_starts[color + wp.int32(1)]
    # The overflow color's runs may share bodies, so thread 0 takes them one after the
    # other; a regular color spreads its runs over the threads. One loop serves both, so the
    # contact solve is inlined once.
    serial = has_overflow and color == max_colored_partitions
    index = start + wp.where(serial, wp.int32(0), tid)
    stride = wp.where(serial, wp.int32(1), worker_count)
    if serial and tid != wp.int32(0):
        index = end
    while index < end:
        run = element_ids_by_color[index]
        for fallback in range(fallback_run_start[run], fallback_run_start[run + wp.int32(1)]):
            _solve_fallback_contact_column(
                columns,
                bodies,
                idt,
                sor_boost,
                cc,
                contacts,
                cross_mobility,
                fallback_column[fallback],
                phase,
                use_bias,
            )
        index += stride
    if tid == wp.int32(0):
        color_cursor[0] = cursor - wp.int32(1)


@wp.kernel(enable_backward=False, module="unique")
def _solve_fallback_contact_world_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    sor_boost: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
    cross_mobility: wp.array[wp.vec3],
    articulation_count: wp.int32,
    schedule_section_end: wp.array[wp.int32],
    scheduled_column: wp.array[wp.int32],
    sweep_direction: wp.array[wp.int32],
    phase: wp.int32,
    use_bias: wp.bool,
):
    world = wp.tid()
    section = articulation_count + world
    start = schedule_section_end[section - wp.int32(1)]
    end = schedule_section_end[section]
    forward = sweep_direction[0] == wp.int32(0)
    for offset in range(end - start):
        # One loop for both directions inlines the contact solve once.
        index = wp.where(forward, start + offset, end - wp.int32(1) - offset)
        _solve_fallback_contact_column(
            columns, bodies, idt, sor_boost, cc, contacts, cross_mobility, scheduled_column[index], phase, use_bias
        )


@wp.kernel(enable_backward=False)
def _count_reduced_contact_pages_kernel(
    schedule_section_end: wp.array[wp.int32],
    scheduled_column: wp.array[wp.int32],
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    enabled: wp.array[wp.int32],
    total_point_count: wp.array[wp.int32],
    max_page_count: wp.array[wp.int32],
    multi_page_active: wp.array[wp.int32],
    overflow_page_active: wp.array[wp.int32],
    transpose_active: wp.array[wp.int32],
    deferred_active: wp.array[wp.int32],
):
    articulation = wp.tid()
    start = wp.int32(0)
    if articulation > wp.int32(0):
        start = schedule_section_end[articulation - wp.int32(1)]
    end = schedule_section_end[articulation]

    count = wp.int32(0)
    for index in range(start, end):
        column = scheduled_column[index]
        count += contact_get_contact_count(columns, column)

    articulation_start = bodies.reduced.articulation_start[articulation]
    articulation_end = bodies.reduced.articulation_end[articulation]
    articulation_dofs = (
        bodies.reduced.joint_qd_start[articulation_end] - bodies.reduced.joint_qd_start[articulation_start]
    )
    use_block = count > wp.int32(0) and articulation_dofs <= wp.int32(_MAX_DOFS)
    enabled[articulation] = wp.int32(1) if use_block else wp.int32(0)
    total_point_count[articulation] = count
    if use_block:
        pages = (count + wp.int32(_POINTS_PER_PAGE - 1)) // wp.int32(_POINTS_PER_PAGE)
        wp.atomic_max(max_page_count, wp.int32(0), pages)
        if pages > wp.int32(1):
            wp.atomic_max(multi_page_active, wp.int32(0), wp.int32(1))
        if pages > wp.int32(_CACHED_PAGE_COUNT):
            wp.atomic_max(overflow_page_active, wp.int32(0), wp.int32(1))
        if count * wp.int32(3) > wp.int32(_RESPONSE_TILE):
            wp.atomic_max(transpose_active, wp.int32(0), wp.int32(1))
    elif count > wp.int32(0):
        wp.atomic_max(deferred_active, wp.int32(0), wp.int32(1))


@wp.kernel(enable_backward=False)
def _reset_reduced_contact_page_cursor_kernel(
    max_page_count: wp.array[wp.int32],
    page_cursor: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
):
    page_cursor[0] = max_page_count[0]
    page_index[0] = wp.int32(0)


@wp.kernel(enable_backward=False)
def _advance_reduced_contact_page_cursor_kernel(
    page_cursor: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
):
    page_cursor[0] -= wp.int32(1)
    page_index[0] += wp.int32(1)


@wp.func
def _store_packed_contact_wrenches(
    bodies: BodyContainer,
    packed_articulation: wp.int32,
    row: wp.int32,
    body0: wp.int32,
    body1: wp.int32,
    point: wp.vec3,
    normal: wp.vec3,
    tangent0: wp.vec3,
    tangent1: wp.vec3,
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    row_body_pair: wp.array2d[wp.int32],
    row_wrench_pair: wp.array2d[wp.spatial_vector],
):
    """Store one- or two-link row wrenches about the articulation origin."""
    articulation0 = bodies.reduced.body_articulation[body0]
    articulation1 = bodies.reduced.body_articulation[body1]
    primary = body0
    secondary = wp.int32(-1)
    if articulation0 < wp.int32(0):
        primary = body1
    elif articulation0 == articulation1:
        secondary = body1
    for axis in range(3):
        direction = normal
        if axis == 1:
            direction = tangent0
        elif axis == 2:
            direction = tangent1
        primary_impulse = direction
        if primary == body0:
            primary_impulse = -direction
        primary_local = (
            wp.transform_get_translation(bodies.reduced.body_q_com[primary - wp.int32(1)])
            + point
            - bodies.position[primary]
        )
        row_index = row + wp.int32(axis)
        row_body[packed_articulation, row_index] = primary - wp.int32(1)
        row_wrench[packed_articulation, row_index] = wp.spatial_vector(
            primary_impulse, wp.cross(primary_local, primary_impulse)
        )
        row_body_pair[packed_articulation, row_index] = wp.int32(-1)
        row_wrench_pair[packed_articulation, row_index] = wp.spatial_vector()
        if secondary >= wp.int32(0):
            secondary_local = (
                wp.transform_get_translation(bodies.reduced.body_q_com[secondary - wp.int32(1)])
                + point
                - bodies.position[secondary]
            )
            row_body_pair[packed_articulation, row_index] = secondary - wp.int32(1)
            row_wrench_pair[packed_articulation, row_index] = wp.spatial_vector(
                direction, wp.cross(secondary_local, direction)
            )


@wp.kernel(enable_backward=False, module="reduced_contact_gather")
def _gather_reduced_contact_blocks_kernel(
    schedule_section_end: wp.array[wp.int32],
    scheduled_column: wp.array[wp.int32],
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    prepare: wp.bool,
    cc: ContactContainer,
    contacts: ContactViews,
    enabled: wp.array[wp.int32],
    total_point_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    point_count: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    point_contact: wp.array2d[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    point1: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    row_body_pair: wp.array2d[wp.int32],
    row_wrench_pair: wp.array2d[wp.spatial_vector],
    row_velocity: wp.array2d[wp.float32],
):
    articulation, lane = wp.tid()
    bias_rate = wp.float32(0.0)
    if prepare:
        bias_rate, _mass_coeff, _impulse_coeff = cc_reduced_soft_coefficients(cc, idt)
    start = wp.int32(0)
    if articulation > wp.int32(0):
        start = schedule_section_end[articulation - wp.int32(1)]
    end = schedule_section_end[articulation]

    page = page_index[0]
    page_start = page * wp.int32(_POINTS_PER_PAGE)
    storage_page = wp.min(page, wp.int32(_CACHED_PAGE_COUNT - 1))
    packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
    remaining = total_point_count[articulation] - page_start
    count = wp.min(wp.max(remaining, wp.int32(0)), wp.int32(_POINTS_PER_PAGE))
    if lane == wp.int32(0):
        active_count = count if enabled[articulation] != wp.int32(0) else wp.int32(0)
        point_count[packed_articulation] = active_count
        row_count[packed_articulation] = wp.int32(3) * active_count
    if enabled[articulation] == wp.int32(0) or count <= wp.int32(0):
        return

    page_end = page_start + count
    global_point = page_start + lane
    point_offset = wp.int32(0)
    for index in range(start, end):
        column = scheduled_column[index]
        column_count = contact_get_contact_count(columns, column)
        column_end = point_offset + column_count
        if global_point >= point_offset and global_point < column_end and global_point < page_end:
            point = lane
            offset = global_point - point_offset
            contact = contact_get_contact_first(columns, column) + offset
            body0 = contact_get_body1(columns, column)
            body1 = contact_get_body2(columns, column)
            n = cc_get_normal(cc, contact)
            t0 = cc_get_tangent1(cc, contact)
            t1 = wp.cross(n, t0)
            local0, extra0 = contact_side_witness(contacts, contact, wp.int32(0))
            local1, extra1 = contact_side_witness(contacts, contact, wp.int32(1))
            offset0 = (
                wp.quat_rotate(bodies.orientation[body0], local0 - bodies.body_com[body0])
                + (contacts.rigid_contact_margin0[contact] + extra0) * n
            )
            offset1 = (
                wp.quat_rotate(bodies.orientation[body1], local1 - bodies.body_com[body1])
                - (contacts.rigid_contact_margin1[contact] + extra1) * n
            )
            position0 = bodies.position[body0]
            position1 = bodies.position[body1]
            p0 = position0 + offset0
            p1 = position1 + offset1
            separation = p1 - p0
            weight0 = contact_point_weight(bodies, body0, body1)
            contact_point = weight0 * p0 + (wp.float32(1.0) - weight0) * p1
            if prepare:
                bias_contact_point = contact_point
                _prepare_contact_bias_geometry(
                    bodies,
                    body0,
                    body1,
                    wp.bool(False),
                    cc,
                    contacts,
                    contact,
                    idt,
                    bias_rate,
                    n,
                    t0,
                    t1,
                    separation,
                    bias_contact_point - position0,
                    bias_contact_point - position1,
                )
            point_contact[packed_articulation, point] = contact
            point_column[packed_articulation, point] = column
            point0[packed_articulation, point] = contact_point
            point1[packed_articulation, point] = contact_point
            normal[packed_articulation, point] = n
            tangent0[packed_articulation, point] = t0

            relative = _deferred_point_velocity(bodies, body1, contact_point) - _deferred_point_velocity(
                bodies, body0, contact_point
            )
            row = wp.int32(3) * point
            row_velocity[packed_articulation, row] = wp.dot(relative, n)
            row_velocity[packed_articulation, row + wp.int32(1)] = wp.dot(relative, t0)
            row_velocity[packed_articulation, row + wp.int32(2)] = wp.dot(relative, t1)
            _store_packed_contact_wrenches(
                bodies,
                packed_articulation,
                row,
                body0,
                body1,
                contact_point,
                n,
                t0,
                t1,
                row_body,
                row_wrench,
                row_body_pair,
                row_wrench_pair,
            )
        point_offset = column_end


@wp.func
def _deferred_angular_velocity(bodies: BodyContainer, body: wp.int32) -> wp.vec3:
    """Angular velocity of a body, with a link's pending generalized change."""
    omega = bodies.angular_velocity[body]
    if bodies.reduced.body_articulation[body] >= wp.int32(0):
        omega += wp.spatial_bottom(_deferred_link_delta_twist(bodies, body))
    return omega


@wp.func
def _patch_spin_velocity(
    bodies: BodyContainer, body0: wp.int32, body1: wp.int32, axis: wp.vec3, link_velocity: wp.bool
) -> wp.float32:
    """Start velocity of a patch torsion row: the spin of ``body1`` against ``body0`` about ``axis``.

    Without ``link_velocity`` it leaves out the articulations' links and the free bodies
    a fused substep solves, as the point rows do.
    """
    spin = wp.vec3(0.0)
    if link_velocity:
        spin = _deferred_angular_velocity(bodies, body1) - _deferred_angular_velocity(bodies, body0)
    else:
        if bodies.reduced.body_articulation[body1] < wp.int32(0) and _external_owner(bodies, body1) == wp.int32(-1):
            spin += bodies.angular_velocity[body1]
        if bodies.reduced.body_articulation[body0] < wp.int32(0) and _external_owner(bodies, body0) == wp.int32(-1):
            spin -= bodies.angular_velocity[body0]
    return wp.dot(spin, axis)


@wp.func
def _patch_twists(
    packed_articulation: wp.int32,
    first: wp.int32,
    count: wp.int32,
    point0: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    point_twist: wp.array2d[wp.vec3],
) -> wp.vec3:
    """Store the twist of each of a column's points and return the column's mean unit normal.

    A point's twist is ``(t0 . v, t1 . v, |rho|)`` with ``v = a x rho``, its lever ``rho``
    about the centroid in the plane of the mean normal ``a``: a couple ``tau`` about ``a``
    spreads over the points as the forces ``tau v / sum |rho|^2``, and the points' tangent
    impulses ``(l0, l1)`` add up to the couple ``sum l0 t0 . v + l1 t1 . v``.
    """
    center = wp.vec3(0.0)
    axis = wp.vec3(0.0)
    for offset in range(count):
        center += point0[packed_articulation, first + offset]
        axis += normal[packed_articulation, first + offset]
    center = center / wp.float32(count)
    length = wp.length(axis)
    if length > wp.float32(0.0):
        axis = axis / length
    for offset in range(count):
        point = first + offset
        lever = point0[packed_articulation, point] - center
        lever = lever - wp.dot(lever, axis) * axis
        twist = wp.cross(axis, lever)
        tangent_0 = tangent0[packed_articulation, point]
        tangent_1 = wp.cross(normal[packed_articulation, point], tangent_0)
        point_twist[packed_articulation, point] = wp.vec3(
            wp.dot(tangent_0, twist), wp.dot(tangent_1, twist), wp.length(lever)
        )
    return axis


@wp.func
def _patch_has_torsion(
    packed_articulation: wp.int32, point: wp.int32, point_total: wp.int32, point_column: wp.array2d[wp.int32]
) -> wp.bool:
    """Return whether the column that starts at ``point`` has a torsion row: whether it has a
    second point in the page. A single point has no lever about its patch's centroid."""
    result = wp.bool(False)
    if point + wp.int32(1) < point_total:
        result = point_column[packed_articulation, point + wp.int32(1)] == point_column[packed_articulation, point]
    return result


@wp.func
def _patch_warm_impulse(
    cc: ContactContainer,
    packed_articulation: wp.int32,
    first: wp.int32,
    count: wp.int32,
    point_contact: wp.array2d[wp.int32],
    point_twist: wp.array2d[wp.vec3],
) -> wp.vec3:
    """Return a column's patch impulse ``(tangent0, tangent1, torsion)`` from its points' accumulated impulses.

    The points share the tangent impulse evenly and carry the torsion as forces about the
    centroid, see :func:`_store_patch_point_impulses`.
    """
    result = wp.vec3(0.0)
    for offset in range(count):
        point = first + offset
        contact = point_contact[packed_articulation, point]
        lambda1 = cc_get_tangent1_lambda(cc, contact)
        lambda2 = cc_get_tangent2_lambda(cc, contact)
        twist = point_twist[packed_articulation, point]
        result += wp.vec3(lambda1, lambda2, lambda1 * twist[0] + lambda2 * twist[1])
    return result


@wp.func
def _store_patch_point_impulses(
    cc: ContactContainer,
    packed_articulation: wp.int32,
    first: wp.int32,
    count: wp.int32,
    point_contact: wp.array2d[wp.int32],
    point_twist: wp.array2d[wp.vec3],
    patch_impulse: wp.vec3,
    inv_lever_sq: wp.float32,
):
    """Spread a column's patch impulse over its points: the tangent impulse evenly and the couple
    ``tau`` as the forces ``tau v_i / sum |rho|^2`` of the points' twists, given ``1 / sum |rho|^2``
    (zero for a column without a torsion row).
    """
    inv_count = wp.float32(1.0) / wp.float32(count)
    spread = patch_impulse[2] * inv_lever_sq
    torsion = inv_lever_sq > wp.float32(0.0)
    for offset in range(count):
        point = first + offset
        contact = point_contact[packed_articulation, point]
        lambda1 = patch_impulse[0] * inv_count
        lambda2 = patch_impulse[1] * inv_count
        if torsion:
            twist = point_twist[packed_articulation, point]
            lambda1 += spread * twist[0]
            lambda2 += spread * twist[1]
        cc_set_tangent1_lambda(cc, contact, lambda1)
        cc_set_tangent2_lambda(cc, contact, lambda2)


@wp.func
def _patch_torsion_terms(
    cc: ContactContainer,
    packed_articulation: wp.int32,
    first: wp.int32,
    count: wp.int32,
    point_contact: wp.array2d[wp.int32],
    point_twist: wp.array2d[wp.vec3],
    use_bias: wp.bool,
) -> wp.vec2:
    """Return a column's torsion bias, the spin that recovers its points' tangent drift
    about the centroid, and ``1 / sum |rho|^2``."""
    moment = wp.float32(0.0)
    lever_sq = wp.float32(0.0)
    for offset in range(count):
        point = first + offset
        twist = point_twist[packed_articulation, point]
        if use_bias:
            contact = point_contact[packed_articulation, point]
            moment += cc_get_bias_t1(cc, contact) * twist[0] + cc_get_bias_t2(cc, contact) * twist[1]
        lever_sq += twist[2] * twist[2]
    if lever_sq > wp.float32(1.0e-12):
        inv_lever_sq = wp.float32(1.0) / lever_sq
        return wp.vec2(moment * inv_lever_sq, inv_lever_sq)
    return wp.vec2(0.0)


@wp.func
def _patch_torsion_update(
    torsion_old: wp.float32,
    velocity: wp.float32,
    bias: wp.float32,
    inverse_mass: wp.float32,
    load_lever: wp.float32,
    friction: wp.float32,
    friction_dynamic: wp.float32,
) -> wp.float32:
    """Solve a patch torsion row; ``load_lever`` is ``sum(N_i |rho_i|)`` of the column's points."""
    if not (inverse_mass > wp.float32(1.0e-12)):
        return torsion_old
    return contact_patch_project_torsion(
        torsion_old, velocity + bias, wp.float32(1.0) / inverse_mass, load_lever, friction, friction_dynamic
    )


@wp.func
def _gather_packed_patch_points(
    articulation: wp.int32,
    lane: wp.int32,
    lane_count: wp.int32,
    page: wp.int32,
    page_points: wp.int32,
    enabled: wp.bool,
    total_points: wp.int32,
    link_velocity: wp.bool,
    schedule_section_end: wp.array[wp.int32],
    scheduled_column: wp.array[wp.int32],
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    prepare: wp.bool,
    cc: ContactContainer,
    contacts: ContactViews,
    point_count: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    point_contact: wp.array2d[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    point1: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    row_body_pair: wp.array2d[wp.int32],
    row_wrench_pair: wp.array2d[wp.spatial_vector],
    row_velocity: wp.array2d[wp.float32],
):
    """Gather one page of an articulation's contact points into normal rows and per-column tangent rows.

    Pages hold ``page_points`` points; ``lane_count`` lanes stride over them. Each
    column's two tangent rows average its points' tangent wrenches and velocities;
    :func:`_gather_patch_torsion_rows` adds the columns' torsion rows after them.
    Without ``link_velocity``, row velocities leave out the articulation's links,
    which callers add from the generalized rates.
    """
    bias_rate = wp.float32(0.0)
    if prepare:
        bias_rate, _mass_coeff, _impulse_coeff = cc_reduced_soft_coefficients(cc, idt)
    start = wp.int32(0)
    if articulation > wp.int32(0):
        start = schedule_section_end[articulation - wp.int32(1)]
    end = schedule_section_end[articulation]

    page_start = page * page_points
    storage_page = wp.min(page, wp.int32(_CACHED_PAGE_COUNT - 1))
    packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
    remaining = total_points - page_start
    count = wp.min(wp.max(remaining, wp.int32(0)), page_points)
    if lane == wp.int32(0):
        active_count = count if enabled else wp.int32(0)
        point_count[packed_articulation] = active_count
        row_count[packed_articulation] = active_count
    active = enabled and count > wp.int32(0)

    if active:
        page_end = page_start + count
        point_offset = wp.int32(0)
        for index in range(start, end):
            column = scheduled_column[index]
            column_count = contact_get_contact_count(columns, column)
            column_end = point_offset + column_count
            global_point = wp.max(point_offset, page_start) + lane
            column_page_end = wp.min(column_end, page_end)
            while global_point < column_page_end:
                point = global_point - page_start
                offset = global_point - point_offset
                contact = contact_get_contact_first(columns, column) + offset
                body0 = contact_get_body1(columns, column)
                body1 = contact_get_body2(columns, column)
                articulation_body = body0
                sign = wp.float32(-1.0)
                if bodies.reduced.body_articulation[body0] < wp.int32(0):
                    articulation_body = body1
                    sign = wp.float32(1.0)

                n = cc_get_normal(cc, contact)
                t0 = cc_get_tangent1(cc, contact)
                t1 = wp.cross(n, t0)
                local0, extra0 = contact_side_witness(contacts, contact, wp.int32(0))
                local1, extra1 = contact_side_witness(contacts, contact, wp.int32(1))
                offset0 = (
                    wp.quat_rotate(bodies.orientation[body0], local0 - bodies.body_com[body0])
                    + (contacts.rigid_contact_margin0[contact] + extra0) * n
                )
                offset1 = (
                    wp.quat_rotate(bodies.orientation[body1], local1 - bodies.body_com[body1])
                    - (contacts.rigid_contact_margin1[contact] + extra1) * n
                )
                position0 = bodies.position[body0]
                position1 = bodies.position[body1]
                p0 = position0 + offset0
                p1 = position1 + offset1
                separation = p1 - p0
                weight0 = contact_point_weight(bodies, body0, body1)
                contact_point = weight0 * p0 + (wp.float32(1.0) - weight0) * p1
                if prepare:
                    bias_contact_point = contact_point
                    _prepare_contact_bias_geometry(
                        bodies,
                        body0,
                        body1,
                        wp.bool(False),
                        cc,
                        contacts,
                        contact,
                        idt,
                        bias_rate,
                        n,
                        t0,
                        t1,
                        separation,
                        bias_contact_point - position0,
                        bias_contact_point - position1,
                    )
                point_contact[packed_articulation, point] = contact
                point_column[packed_articulation, point] = column
                point0[packed_articulation, point] = contact_point
                point1[packed_articulation, point] = contact_point
                normal[packed_articulation, point] = n
                tangent0[packed_articulation, point] = t0

                relative = wp.vec3(0.0)
                if link_velocity:
                    relative = _deferred_point_velocity(bodies, body1, contact_point) - _deferred_point_velocity(
                        bodies, body0, contact_point
                    )
                else:
                    # A free body the fused substep solves with moves during the solve.
                    if bodies.reduced.body_articulation[body1] < wp.int32(0) and _external_owner(
                        bodies, body1
                    ) == wp.int32(-1):
                        relative += _point_velocity(bodies, body1, contact_point)
                    if bodies.reduced.body_articulation[body0] < wp.int32(0) and _external_owner(
                        bodies, body0
                    ) == wp.int32(-1):
                        relative -= _point_velocity(bodies, body0, contact_point)
                row_velocity[packed_articulation, point] = wp.dot(relative, n)

                local_com_position = wp.transform_get_translation(
                    bodies.reduced.body_q_com[articulation_body - wp.int32(1)]
                )
                point_local = local_com_position + offset0 + wp.float32(0.5) * separation
                if sign > wp.float32(0.0):
                    point_local = local_com_position + offset1 - wp.float32(0.5) * separation

                # Two links of one tree: the row acts reversed on the second link.
                pair_body = wp.int32(-1)
                pair_local = wp.vec3(0.0)
                pair_scale = wp.float32(0.0)
                if (
                    bodies.reduced.body_articulation[body0] >= wp.int32(0)
                    and bodies.reduced.body_articulation[body0] == bodies.reduced.body_articulation[body1]
                ):
                    pair_body = body1 - wp.int32(1)
                    pair_local = (
                        wp.transform_get_translation(bodies.reduced.body_q_com[pair_body])
                        + offset1
                        - wp.float32(0.5) * separation
                    )
                    pair_scale = wp.float32(1.0)

                impulse = sign * n
                row_body[packed_articulation, point] = articulation_body - wp.int32(1)
                row_wrench[packed_articulation, point] = wp.spatial_vector(impulse, wp.cross(point_local, impulse))
                impulse = pair_scale * n
                row_body_pair[packed_articulation, point] = pair_body
                row_wrench_pair[packed_articulation, point] = wp.spatial_vector(impulse, wp.cross(pair_local, impulse))
                tangent_row = wp.int32(_POINTS_PER_PAGE) + wp.int32(2) * point
                impulse = sign * t0
                row_body[packed_articulation, tangent_row] = articulation_body - wp.int32(1)
                row_wrench[packed_articulation, tangent_row] = wp.spatial_vector(
                    impulse, wp.cross(point_local, impulse)
                )
                impulse = pair_scale * t0
                row_body_pair[packed_articulation, tangent_row] = pair_body
                row_wrench_pair[packed_articulation, tangent_row] = wp.spatial_vector(
                    impulse, wp.cross(pair_local, impulse)
                )
                row_velocity[packed_articulation, tangent_row] = wp.dot(relative, t0)
                impulse = sign * t1
                row_body[packed_articulation, tangent_row + wp.int32(1)] = articulation_body - wp.int32(1)
                row_wrench[packed_articulation, tangent_row + wp.int32(1)] = wp.spatial_vector(
                    impulse, wp.cross(point_local, impulse)
                )
                impulse = pair_scale * t1
                row_body_pair[packed_articulation, tangent_row + wp.int32(1)] = pair_body
                row_wrench_pair[packed_articulation, tangent_row + wp.int32(1)] = wp.spatial_vector(
                    impulse, wp.cross(pair_local, impulse)
                )
                row_velocity[packed_articulation, tangent_row + wp.int32(1)] = wp.dot(relative, t1)
                global_point += lane_count
            point_offset = column_end

    sync_lanes()
    if lane_count >= page_points:
        # A lane per point: each column's first lane sums its points' scratch rows, and every
        # lane has read them before any writes the column rows over them.
        column_first = active and lane < count
        if column_first and lane > wp.int32(0):
            column_first = point_column[packed_articulation, lane] != point_column[packed_articulation, lane - 1]
        tangent1_sum = wp.spatial_vector()
        tangent2_sum = wp.spatial_vector()
        pair1_sum = wp.spatial_vector()
        pair2_sum = wp.spatial_vector()
        velocity1_sum = wp.float32(0.0)
        velocity2_sum = wp.float32(0.0)
        column_ordinal = wp.int32(0)
        column_total = wp.int32(0)
        inv_count = wp.float32(0.0)
        source = wp.int32(_POINTS_PER_PAGE) + wp.int32(2) * lane
        body1 = wp.int32(0)
        body2 = wp.int32(0)
        body_pair = wp.int32(0)
        for earlier in range(count):
            starts = earlier == 0
            if earlier > 0:
                starts = (
                    point_column[packed_articulation, earlier]
                    != point_column[packed_articulation, earlier - wp.int32(1)]
                )
            if starts:
                column_total += wp.int32(1)
                if earlier < lane:
                    column_ordinal += wp.int32(1)
        if column_first:
            column = point_column[packed_articulation, lane]
            point = lane
            while point < count and point_column[packed_articulation, point] == column:
                scratch = wp.int32(_POINTS_PER_PAGE) + wp.int32(2) * point
                tangent1_sum += row_wrench[packed_articulation, scratch]
                tangent2_sum += row_wrench[packed_articulation, scratch + wp.int32(1)]
                pair1_sum += row_wrench_pair[packed_articulation, scratch]
                pair2_sum += row_wrench_pair[packed_articulation, scratch + wp.int32(1)]
                velocity1_sum += row_velocity[packed_articulation, scratch]
                velocity2_sum += row_velocity[packed_articulation, scratch + wp.int32(1)]
                point += wp.int32(1)
            inv_count = wp.float32(1.0) / wp.float32(point - lane)
            body1 = row_body[packed_articulation, source]
            body2 = row_body[packed_articulation, source + wp.int32(1)]
            body_pair = row_body_pair[packed_articulation, source]
        sync_lanes()
        if column_first:
            target = count + wp.int32(2) * column_ordinal
            row_body[packed_articulation, target] = body1
            row_wrench[packed_articulation, target] = tangent1_sum * inv_count
            row_body_pair[packed_articulation, target] = body_pair
            row_wrench_pair[packed_articulation, target] = pair1_sum * inv_count
            row_body_pair[packed_articulation, target + wp.int32(1)] = body_pair
            row_wrench_pair[packed_articulation, target + wp.int32(1)] = pair2_sum * inv_count
            row_velocity[packed_articulation, target] = velocity1_sum * inv_count
            row_body[packed_articulation, target + wp.int32(1)] = body2
            row_wrench[packed_articulation, target + wp.int32(1)] = tangent2_sum * inv_count
            row_velocity[packed_articulation, target + wp.int32(1)] = velocity2_sum * inv_count
        if active and lane == wp.int32(0):
            row_count[packed_articulation] = count + wp.int32(2) * column_total
    elif active and lane == wp.int32(0):
        point = wp.int32(0)
        column_ordinal = wp.int32(0)
        while point < count:
            column = point_column[packed_articulation, point]
            tangent1_sum = wp.spatial_vector()
            tangent2_sum = wp.spatial_vector()
            pair1_sum = wp.spatial_vector()
            pair2_sum = wp.spatial_vector()
            velocity1_sum = wp.float32(0.0)
            velocity2_sum = wp.float32(0.0)
            column_start = point
            while point < count and point_column[packed_articulation, point] == column:
                source = wp.int32(_POINTS_PER_PAGE) + wp.int32(2) * point
                tangent1_sum += row_wrench[packed_articulation, source]
                tangent2_sum += row_wrench[packed_articulation, source + wp.int32(1)]
                pair1_sum += row_wrench_pair[packed_articulation, source]
                pair2_sum += row_wrench_pair[packed_articulation, source + wp.int32(1)]
                velocity1_sum += row_velocity[packed_articulation, source]
                velocity2_sum += row_velocity[packed_articulation, source + wp.int32(1)]
                point += wp.int32(1)
            inv_count = wp.float32(1.0) / wp.float32(point - column_start)
            target = count + wp.int32(2) * column_ordinal
            source = wp.int32(_POINTS_PER_PAGE) + wp.int32(2) * column_start
            row_body[packed_articulation, target] = row_body[packed_articulation, source]
            row_wrench[packed_articulation, target] = tangent1_sum * inv_count
            row_body_pair[packed_articulation, target] = row_body_pair[packed_articulation, source]
            row_wrench_pair[packed_articulation, target] = pair1_sum * inv_count
            row_body_pair[packed_articulation, target + wp.int32(1)] = row_body_pair[packed_articulation, source]
            row_wrench_pair[packed_articulation, target + wp.int32(1)] = pair2_sum * inv_count
            row_velocity[packed_articulation, target] = velocity1_sum * inv_count
            row_body[packed_articulation, target + wp.int32(1)] = row_body[packed_articulation, source + wp.int32(1)]
            row_wrench[packed_articulation, target + wp.int32(1)] = tangent2_sum * inv_count
            row_velocity[packed_articulation, target + wp.int32(1)] = velocity2_sum * inv_count
            column_ordinal += wp.int32(1)
        row_count[packed_articulation] = count + wp.int32(2) * column_ordinal


@wp.func
def _gather_patch_torsion_rows(
    articulation: wp.int32,
    lane: wp.int32,
    lane_count: wp.int32,
    page: wp.int32,
    link_velocity: wp.bool,
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    point_count: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    point_twist: wp.array2d[wp.vec3],
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    row_body_pair: wp.array2d[wp.int32],
    row_wrench_pair: wp.array2d[wp.spatial_vector],
    row_velocity: wp.array2d[wp.float32],
):
    """Add a gathered page's torsion rows after its tangent rows, one per column of two or more points.

    A torsion row is the couple about the column's mean normal on the articulated link (and its
    pair link), with the spin of the bodies as start velocity. The columns' points keep their
    twists, see :func:`_patch_twists`. ``lane_count`` lanes call this after the page's gather,
    each for the columns that start at its points; then one lane adds the rows to the page's row
    count with :func:`_count_patch_torsion_rows`.
    """
    packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + wp.min(page, wp.int32(_CACHED_PAGE_COUNT - 1))
    count = point_count[packed_articulation]
    base = row_count[packed_articulation]
    point = lane
    while point < count:
        first_in_column = point == wp.int32(0)
        if point > wp.int32(0):
            first_in_column = (
                point_column[packed_articulation, point] != point_column[packed_articulation, point - wp.int32(1)]
            )
        if first_in_column:
            if not _patch_has_torsion(packed_articulation, point, count, point_column):
                point_twist[packed_articulation, point] = wp.vec3(0.0)
            else:
                column = point_column[packed_articulation, point]
                # The row follows those of the columns with torsion that start earlier.
                row = base
                for earlier in range(point):
                    if earlier == 0 or (
                        point_column[packed_articulation, earlier]
                        != point_column[packed_articulation, earlier - wp.int32(1)]
                    ):
                        if _patch_has_torsion(packed_articulation, earlier, count, point_column):
                            row += wp.int32(1)
                end = point + wp.int32(1)
                while end < count and point_column[packed_articulation, end] == column:
                    end += wp.int32(1)
                axis = _patch_twists(packed_articulation, point, end - point, point0, normal, tangent0, point_twist)
                body0 = contact_get_body1(columns, column)
                body1 = contact_get_body2(columns, column)
                # As the point rows: the couple acts reversed on the articulated link when it is the
                # column's first body, and forward on the second link of a pair within one tree.
                articulation_body = body0
                sign = wp.float32(-1.0)
                if bodies.reduced.body_articulation[body0] < wp.int32(0):
                    articulation_body = body1
                    sign = wp.float32(1.0)
                pair_body = wp.int32(-1)
                pair_scale = wp.float32(0.0)
                if (
                    bodies.reduced.body_articulation[body0] >= wp.int32(0)
                    and bodies.reduced.body_articulation[body0] == bodies.reduced.body_articulation[body1]
                ):
                    pair_body = body1 - wp.int32(1)
                    pair_scale = wp.float32(1.0)
                row_body[packed_articulation, row] = articulation_body - wp.int32(1)
                row_wrench[packed_articulation, row] = wp.spatial_vector(wp.vec3(0.0), sign * axis)
                row_body_pair[packed_articulation, row] = pair_body
                row_wrench_pair[packed_articulation, row] = wp.spatial_vector(wp.vec3(0.0), pair_scale * axis)
                row_velocity[packed_articulation, row] = _patch_spin_velocity(bodies, body0, body1, axis, link_velocity)
        point += lane_count


@wp.func
def _count_patch_torsion_rows(
    articulation: wp.int32,
    page: wp.int32,
    point_count: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    point_column: wp.array2d[wp.int32],
):
    """Add a page's torsion rows to its row count, after :func:`_gather_patch_torsion_rows`."""
    packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + wp.min(page, wp.int32(_CACHED_PAGE_COUNT - 1))
    count = point_count[packed_articulation]
    rows = row_count[packed_articulation]
    for point in range(count):
        if point == 0 or (
            point_column[packed_articulation, point] != point_column[packed_articulation, point - wp.int32(1)]
        ):
            if _patch_has_torsion(packed_articulation, point, count, point_column):
                rows += wp.int32(1)
    row_count[packed_articulation] = rows


@wp.kernel(enable_backward=False, module="reduced_contact_gather_patch_packed")
def _gather_reduced_contact_patch_blocks_packed_kernel(
    schedule_section_end: wp.array[wp.int32],
    scheduled_column: wp.array[wp.int32],
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    prepare: wp.bool,
    cc: ContactContainer,
    contacts: ContactViews,
    enabled: wp.array[wp.int32],
    total_point_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    point_count: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    point_contact: wp.array2d[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    point1: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    row_body_pair: wp.array2d[wp.int32],
    row_wrench_pair: wp.array2d[wp.spatial_vector],
    row_velocity: wp.array2d[wp.float32],
    point_twist: wp.array2d[wp.vec3],
):
    articulation, lane = wp.tid()
    _gather_packed_patch_points(
        articulation,
        lane,
        wp.int32(_PACKED_GATHER_TILE_WIDTH),
        page_index[0],
        wp.int32(_POINTS_PER_PAGE),
        enabled[articulation] != wp.int32(0),
        total_point_count[articulation],
        wp.bool(True),
        schedule_section_end,
        scheduled_column,
        columns,
        bodies,
        idt,
        prepare,
        cc,
        contacts,
        point_count,
        row_count,
        point_contact,
        point_column,
        point0,
        point1,
        normal,
        tangent0,
        row_body,
        row_wrench,
        row_body_pair,
        row_wrench_pair,
        row_velocity,
    )
    sync_lanes()
    _gather_patch_torsion_rows(
        articulation,
        lane,
        wp.int32(_PACKED_GATHER_TILE_WIDTH),
        page_index[0],
        wp.bool(True),
        columns,
        bodies,
        point_count,
        row_count,
        point_column,
        point0,
        normal,
        tangent0,
        point_twist,
        row_body,
        row_wrench,
        row_body_pair,
        row_wrench_pair,
        row_velocity,
    )
    # The page's torsion rows follow its tangent rows once every lane has read their count.
    sync_lanes()
    if lane == wp.int32(0):
        _count_patch_torsion_rows(articulation, page_index[0], point_count, row_count, point_column)


@wp.func
def _gather_packed_contact_points(
    articulation: wp.int32,
    lane: wp.int32,
    lane_count: wp.int32,
    page: wp.int32,
    page_points: wp.int32,
    enabled: wp.bool,
    total_points: wp.int32,
    link_velocity: wp.bool,
    schedule_section_end: wp.array[wp.int32],
    scheduled_column: wp.array[wp.int32],
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    prepare: wp.bool,
    cc: ContactContainer,
    contacts: ContactViews,
    point_count: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    point_contact: wp.array2d[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    point1: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    row_body_pair: wp.array2d[wp.int32],
    row_wrench_pair: wp.array2d[wp.spatial_vector],
    row_velocity: wp.array2d[wp.float32],
):
    """Gather one page of an articulation's contact points into three packed rows each.

    Pages hold ``page_points`` points; ``lane_count`` lanes stride over them.
    Without ``link_velocity``, row velocities leave out the articulation's
    links, which callers add from the generalized rates.
    """
    bias_rate = wp.float32(0.0)
    if prepare:
        bias_rate, _mass_coeff, _impulse_coeff = cc_reduced_soft_coefficients(cc, idt)
    start = wp.int32(0)
    if articulation > wp.int32(0):
        start = schedule_section_end[articulation - wp.int32(1)]
    end = schedule_section_end[articulation]

    page_start = page * page_points
    storage_page = wp.min(page, wp.int32(_CACHED_PAGE_COUNT - 1))
    packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
    remaining = total_points - page_start
    count = wp.min(wp.max(remaining, wp.int32(0)), page_points)
    if lane == wp.int32(0):
        active_count = count if enabled else wp.int32(0)
        point_count[packed_articulation] = active_count
        row_count[packed_articulation] = wp.int32(3) * active_count
    if not enabled or count <= wp.int32(0):
        return

    page_end = page_start + count
    # The lanes load the point counts of up to lane_count columns at once and scan them; each
    # lane then forms its points of those columns, so a page's points are formed in one pass
    # instead of one pass per column.
    batch = start
    point_offset = wp.int32(0)
    while batch < end and point_offset < page_end:
        batch_column = wp.int32(-1)
        batch_count = wp.int32(0)
        if batch + lane < end:
            batch_column = scheduled_column[batch + lane]
            batch_count = contact_get_contact_count(columns, batch_column)
        # Inclusive scan of the counts over the lanes.
        batch_end = batch_count
        shift = wp.int32(1)
        while shift < lane_count:
            below = subgroup_shuffle_int(batch_end, wp.max(lane - shift, wp.int32(0)), lane_count)
            if lane >= shift:
                batch_end += below
            shift += shift
        batch_total = subgroup_shuffle_int(batch_end, lane_count - wp.int32(1), lane_count)
        first_point = wp.max(point_offset, page_start)
        last_point = wp.min(point_offset + batch_total, page_end)
        round_point = first_point
        while round_point < last_point:
            global_point = round_point + lane
            # The batch column of the lane's point: the count of columns that end at or before it.
            source = wp.int32(0)
            for other in range(lane_count):
                if point_offset + subgroup_shuffle_int(batch_end, other, lane_count) <= global_point:
                    source += wp.int32(1)
            source = wp.min(source, lane_count - wp.int32(1))
            column = subgroup_shuffle_int(batch_column, source, lane_count)
            column_start = point_offset + subgroup_shuffle_int(batch_end - batch_count, source, lane_count)
            if global_point < last_point:
                point = global_point - page_start
                offset = global_point - column_start
                contact = contact_get_contact_first(columns, column) + offset
                body0 = contact_get_body1(columns, column)
                body1 = contact_get_body2(columns, column)
                n = cc_get_normal(cc, contact)
                t0 = cc_get_tangent1(cc, contact)
                t1 = wp.cross(n, t0)
                local0, extra0 = contact_side_witness(contacts, contact, wp.int32(0))
                local1, extra1 = contact_side_witness(contacts, contact, wp.int32(1))
                offset0 = (
                    wp.quat_rotate(bodies.orientation[body0], local0 - bodies.body_com[body0])
                    + (contacts.rigid_contact_margin0[contact] + extra0) * n
                )
                offset1 = (
                    wp.quat_rotate(bodies.orientation[body1], local1 - bodies.body_com[body1])
                    - (contacts.rigid_contact_margin1[contact] + extra1) * n
                )
                position0 = bodies.position[body0]
                position1 = bodies.position[body1]
                p0 = position0 + offset0
                p1 = position1 + offset1
                separation = p1 - p0
                weight0 = contact_point_weight(bodies, body0, body1)
                contact_point = weight0 * p0 + (wp.float32(1.0) - weight0) * p1
                if prepare:
                    bias_contact_point = contact_point
                    _prepare_contact_bias_geometry(
                        bodies,
                        body0,
                        body1,
                        wp.bool(False),
                        cc,
                        contacts,
                        contact,
                        idt,
                        bias_rate,
                        n,
                        t0,
                        t1,
                        separation,
                        bias_contact_point - position0,
                        bias_contact_point - position1,
                    )
                point_contact[packed_articulation, point] = contact
                point_column[packed_articulation, point] = column
                point0[packed_articulation, point] = contact_point
                point1[packed_articulation, point] = contact_point
                normal[packed_articulation, point] = n
                tangent0[packed_articulation, point] = t0

                relative = wp.vec3(0.0)
                if link_velocity:
                    relative = _deferred_point_velocity(bodies, body1, contact_point) - _deferred_point_velocity(
                        bodies, body0, contact_point
                    )
                else:
                    if bodies.reduced.body_articulation[body1] < wp.int32(0) and _external_owner(
                        bodies, body1
                    ) == wp.int32(-1):
                        relative += _point_velocity(bodies, body1, contact_point)
                    if bodies.reduced.body_articulation[body0] < wp.int32(0) and _external_owner(
                        bodies, body0
                    ) == wp.int32(-1):
                        relative -= _point_velocity(bodies, body0, contact_point)
                row = wp.int32(3) * point
                row_velocity[packed_articulation, row] = wp.dot(relative, n)
                row_velocity[packed_articulation, row + wp.int32(1)] = wp.dot(relative, t0)
                row_velocity[packed_articulation, row + wp.int32(2)] = wp.dot(relative, t1)

                _store_packed_contact_wrenches(
                    bodies,
                    packed_articulation,
                    row,
                    body0,
                    body1,
                    contact_point,
                    n,
                    t0,
                    t1,
                    row_body,
                    row_wrench,
                    row_body_pair,
                    row_wrench_pair,
                )
            round_point += lane_count
        point_offset += batch_total
        batch += lane_count


@wp.kernel(enable_backward=False, module="reduced_contact_gather_packed")
def _gather_reduced_contact_blocks_packed_kernel(
    schedule_section_end: wp.array[wp.int32],
    scheduled_column: wp.array[wp.int32],
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    idt: wp.float32,
    prepare: wp.bool,
    cc: ContactContainer,
    contacts: ContactViews,
    enabled: wp.array[wp.int32],
    total_point_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    point_count: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    point_contact: wp.array2d[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    point1: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    row_body_pair: wp.array2d[wp.int32],
    row_wrench_pair: wp.array2d[wp.spatial_vector],
    row_velocity: wp.array2d[wp.float32],
):
    articulation, lane = wp.tid()
    _gather_packed_contact_points(
        articulation,
        lane,
        wp.int32(_PACKED_GATHER_TILE_WIDTH),
        page_index[0],
        wp.int32(_POINTS_PER_PAGE),
        enabled[articulation] != wp.int32(0),
        total_point_count[articulation],
        wp.bool(True),
        schedule_section_end,
        scheduled_column,
        columns,
        bodies,
        idt,
        prepare,
        cc,
        contacts,
        point_count,
        row_count,
        point_contact,
        point_column,
        point0,
        point1,
        normal,
        tangent0,
        row_body,
        row_wrench,
        row_body_pair,
        row_wrench_pair,
        row_velocity,
    )


@wp.func
def _finalize_reduced_contact_rows_device(
    articulation: wp.int32,
    point: wp.int32,
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    enabled: wp.array[wp.int32],
    point_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    point1: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    row_velocity: wp.array2d[wp.float32],
):
    storage_page = wp.min(page_index[0], wp.int32(_CACHED_PAGE_COUNT - 1))
    packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
    if enabled[articulation] == wp.int32(0) or point >= point_count[packed_articulation]:
        return
    column = point_column[packed_articulation, point]
    body0 = contact_get_body1(columns, column)
    body1 = contact_get_body2(columns, column)
    p0 = point0[packed_articulation, point]
    p1 = point1[packed_articulation, point]
    relative = _deferred_point_velocity(bodies, body1, p1) - _deferred_point_velocity(bodies, body0, p0)
    n = normal[packed_articulation, point]
    t0 = tangent0[packed_articulation, point]
    row = wp.int32(3) * point
    row_velocity[packed_articulation, row] = wp.dot(relative, n)
    row_velocity[packed_articulation, row + wp.int32(1)] = wp.dot(relative, t0)
    row_velocity[packed_articulation, row + wp.int32(2)] = wp.dot(relative, wp.cross(n, t0))


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    const unsigned mask = __ballot_sync(0xffffffffu, value);
    const unsigned lower = mask & ((1u << (threadIdx.x & 31)) - 1u);
    return wp::vec2i(__popc(lower), __popc(mask));
#else
    return wp::vec2i(0, 0);
#endif
    """
)
def _warp_bool_prefix_count(value: wp.bool) -> wp.vec2i: ...


@wp.kernel(enable_backward=False, module="reduced_contact_finalize_patch_rows")
def _finalize_reduced_contact_patch_rows_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    enabled: wp.array[wp.int32],
    point_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    point1: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    row_velocity: wp.array2d[wp.float32],
):
    articulation, point = wp.tid()
    storage_page = wp.min(page_index[0], wp.int32(_CACHED_PAGE_COUNT - 1))
    packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
    active_count = point_count[packed_articulation]
    active = enabled[articulation] != wp.int32(0) and point < active_count
    first_in_column = active and point == wp.int32(0)
    if active and point > wp.int32(0):
        first_in_column = (
            point_column[packed_articulation, point] != point_column[packed_articulation, point - wp.int32(1)]
        )
    column_counts = _warp_bool_prefix_count(first_in_column)

    if active:
        column = point_column[packed_articulation, point]
        body0 = contact_get_body1(columns, column)
        body1 = contact_get_body2(columns, column)
        p0 = point0[packed_articulation, point]
        p1 = point1[packed_articulation, point]
        relative = _deferred_point_velocity(bodies, body1, p1) - _deferred_point_velocity(bodies, body0, p0)
        n = normal[packed_articulation, point]
        t0 = tangent0[packed_articulation, point]
        row_velocity[packed_articulation, point] = wp.dot(relative, n)
        scratch = wp.int32(_POINTS_PER_PAGE) + wp.int32(2) * point
        row_velocity[packed_articulation, scratch] = wp.dot(relative, t0)
        row_velocity[packed_articulation, scratch + wp.int32(1)] = wp.dot(relative, wp.cross(n, t0))

    has_torsion = first_in_column and _patch_has_torsion(packed_articulation, point, active_count, point_column)
    torsion_counts = _warp_bool_prefix_count(has_torsion)
    sync_lanes()
    velocity1_sum = wp.float32(0.0)
    velocity2_sum = wp.float32(0.0)
    spin = wp.float32(0.0)
    column_points = wp.int32(0)
    if first_in_column:
        column = point_column[packed_articulation, point]
        column_point = point
        while column_point < active_count and point_column[packed_articulation, column_point] == column:
            scratch = wp.int32(_POINTS_PER_PAGE) + wp.int32(2) * column_point
            velocity1_sum += row_velocity[packed_articulation, scratch]
            velocity2_sum += row_velocity[packed_articulation, scratch + wp.int32(1)]
            column_points += wp.int32(1)
            column_point += wp.int32(1)
        if has_torsion:
            axis = wp.vec3(0.0)
            for offset in range(column_points):
                axis += normal[packed_articulation, point + offset]
            spin = _patch_spin_velocity(
                bodies,
                contact_get_body1(columns, column),
                contact_get_body2(columns, column),
                wp.normalize(axis),
                wp.bool(True),
            )
    # The column rows overwrite the points' scratch rows: every lane has read them first.
    sync_lanes()
    if first_in_column:
        target = active_count + wp.int32(2) * column_counts[0]
        inv_count = wp.float32(1.0) / wp.float32(column_points)
        row_velocity[packed_articulation, target] = velocity1_sum * inv_count
        row_velocity[packed_articulation, target + wp.int32(1)] = velocity2_sum * inv_count
        if has_torsion:
            torsion_row = active_count + wp.int32(2) * column_counts[1] + torsion_counts[0]
            row_velocity[packed_articulation, torsion_row] = spin


@wp.kernel(enable_backward=False)
def _finalize_reduced_contact_rows_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    enabled: wp.array[wp.int32],
    point_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    point_column: wp.array2d[wp.int32],
    point0: wp.array2d[wp.vec3],
    point1: wp.array2d[wp.vec3],
    normal: wp.array2d[wp.vec3],
    tangent0: wp.array2d[wp.vec3],
    row_velocity: wp.array2d[wp.float32],
):
    articulation, point = wp.tid()
    _finalize_reduced_contact_rows_device(
        articulation,
        point,
        columns,
        bodies,
        enabled,
        point_count,
        page_index,
        point_column,
        point0,
        point1,
        normal,
        tangent0,
        row_velocity,
    )


@wp.kernel(enable_backward=False, module="reduced_contact_rows")
def _build_generalized_contact_rows_kernel(
    bodies: BodyContainer,
    enabled: wp.array[wp.int32],
    point_count: wp.array[wp.int32],
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    jacobian: wp.array3d[wp.float32],
    response: wp.array3d[wp.float32],
    joint_work: wp.array2d[wp.float32],
    body_response: wp.array2d[wp.spatial_vector],
):
    articulation, row = wp.tid()
    data = bodies.reduced
    start = data.articulation_start[articulation]
    end = data.articulation_end[articulation]
    dof_start_articulation = data.joint_qd_start[start]
    dof_end_articulation = data.joint_qd_start[end]
    dof_count_articulation = dof_end_articulation - dof_start_articulation
    row_count = wp.int32(3) * point_count[articulation]
    if enabled[articulation] == wp.int32(0) or row >= row_count or dof_count_articulation > wp.int32(jacobian.shape[2]):
        return

    # Response overwrites every topology-owned DOF below; its zero-allocated tile tail is immutable.
    for local_dof in range(dof_count_articulation):
        jacobian[articulation, row, local_dof] = wp.float32(0.0)
        joint_work[dof_start_articulation + local_dof, row] = wp.float32(0.0)

    source_body = row_body[articulation, row]
    source_wrench = row_wrench[articulation, row]
    path_start = data.body_path_start[source_body]
    path_end = data.body_path_start[source_body + wp.int32(1)]

    propagated_wrench = source_wrench
    for reverse in range(path_end - path_start):
        path_index = path_end - wp.int32(1) - reverse
        joint = data.body_path_joint[path_index]
        dof_start = data.joint_qd_start[joint]
        dof_end = data.joint_qd_start[joint + wp.int32(1)]
        dof_count = dof_end - dof_start
        projected = _vec6(0.0)
        reduced = _vec6(0.0)
        for dof_row in range(6):
            if wp.int32(dof_row) < dof_count:
                dof = dof_start + wp.int32(dof_row)
                projected[dof_row] = wp.dot(data.joint_s[dof], propagated_wrench)
                joint_work[dof, row] = projected[dof_row]
                jacobian[articulation, row, dof - dof_start_articulation] = wp.dot(data.joint_s[dof], source_wrench)
        for dof_row in range(6):
            if wp.int32(dof_row) < dof_count:
                for dof_column in range(6):
                    if wp.int32(dof_column) < dof_count:
                        reduced[dof_row] += (
                            data.joint_d_inv[dof_start + wp.int32(dof_row), dof_column] * projected[dof_column]
                        )
                propagated_wrench -= data.joint_u[dof_start + wp.int32(dof_row)] * reduced[dof_row]

    for joint in range(start, end):
        parent = data.joint_parent[joint]
        parent_delta = wp.spatial_vector()
        if parent >= wp.int32(0):
            parent_delta = body_response[data.body_joint[parent], row]
        dof_start = data.joint_qd_start[joint]
        dof_end = data.joint_qd_start[joint + wp.int32(1)]
        dof_count = dof_end - dof_start
        rhs = _vec6(0.0)
        generalized_delta = _vec6(0.0)
        for dof_row in range(6):
            if wp.int32(dof_row) < dof_count:
                dof = dof_start + wp.int32(dof_row)
                rhs[dof_row] = joint_work[dof, row] - wp.dot(data.joint_u[dof], parent_delta)
        for dof_row in range(6):
            if wp.int32(dof_row) < dof_count:
                for dof_column in range(6):
                    if wp.int32(dof_column) < dof_count:
                        generalized_delta[dof_row] += (
                            data.joint_d_inv[dof_start + wp.int32(dof_row), dof_column] * rhs[dof_column]
                        )
                dof = dof_start + wp.int32(dof_row)
                response[articulation, row, dof - dof_start_articulation] = generalized_delta[dof_row]
                parent_delta += data.joint_s[dof] * generalized_delta[dof_row]
        body_response[joint, row] = parent_delta


def _bind_rows_dtype_annotations(func, rows_dtype, *names):
    """Bind row-array annotations to the variant dtype.

    ``from __future__ import annotations`` stringizes annotations, and closure
    variables that only appear in annotations are not captured, so the dtype
    is patched in as a concrete type before the Warp decorator runs.
    """
    for name in names:
        func.__annotations__[name] = wp.array2d[rows_dtype]
    return func


@wp.func
def _store_point_row_effective_mass(
    bodies: BodyContainer,
    cc: ContactContainer,
    point_contact: wp.array2d[wp.int32],
    packed_articulation: wp.int32,
    row: wp.int32,
    body: wp.int32,
    wrench: wp.spatial_vector,
    body_pair: wp.int32,
    wrench_pair: wp.spatial_vector,
    inverse_mass: wp.float32,
    prepare: wp.bool,
):
    """Store a point row's effective mass from its articulated inverse mass ``J M^-1 J^T``."""
    unconstrained = wp.float32(0.0)
    for side in range(2):
        side_body = body
        side_wrench = wrench
        if side == 1:
            side_body = body_pair
            side_wrench = wrench_pair
        if side_body >= wp.int32(0):
            slot = side_body + wp.int32(1)
            linear = wp.spatial_top(side_wrench)
            com = wp.transform_get_translation(bodies.reduced.body_q_com[side_body])
            angular = wp.spatial_bottom(side_wrench) - wp.cross(com, linear)
            inertia = mat33_from_sym6(bodies.inverse_inertia_world[slot])
            unconstrained += bodies.inverse_mass[slot] * wp.dot(linear, linear) + wp.dot(angular, inertia * angular)
    # Mobility is quadratic in the generalized contact Jacobian. Allow
    # 64 float32 ULPs of Jacobian cancellation, squared, so real small
    # mobility survives while a blocked row cannot acquire huge mass.
    tolerance = wp.float32(5.820766091346741e-11) * unconstrained
    effective_mass = wp.float32(0.0)
    if inverse_mass > wp.max(tolerance, wp.float32(1.0e-12)):
        effective_mass = wp.float32(1.0) / inverse_mass
    point = row // wp.int32(3)
    axis = row - wp.int32(3) * point
    contact = point_contact[packed_articulation, point]
    if axis == wp.int32(0):
        if prepare:
            bias = cc_get_bias(cc, contact)
            if bias < wp.float32(0.0) and unconstrained > wp.float32(1.0e-12):
                # Reuse the response already built for the normal row.
                bias *= wp.clamp(inverse_mass / unconstrained, wp.float32(0.0), wp.float32(1.0))
                cc_set_bias(cc, contact, bias)
        cc_set_eff_n(cc, contact, effective_mass)
        if effective_mass == wp.float32(0.0):
            cc_set_normal_lambda(cc, contact, wp.float32(0.0))
    elif axis == wp.int32(1):
        cc_set_eff_t1(cc, contact, effective_mass)
        if effective_mass == wp.float32(0.0):
            cc_set_tangent1_lambda(cc, contact, wp.float32(0.0))
    else:
        cc_set_eff_t2(cc, contact, effective_mass)
        if effective_mass == wp.float32(0.0):
            cc_set_tangent2_lambda(cc, contact, wp.float32(0.0))


def _make_build_packed_rows_ops(patch_rows: bool = False):
    _rows_dtype = wp.float32
    module = wp.get_module("reduced_contact_rows_packed" + ("_patch" if patch_rows else ""))

    def _build_packed_generalized_row(
        articulation: wp.int32,
        row: wp.int32,
        row_count: wp.int32,
        packed_articulation: wp.int32,
        packed_row: wp.int32,
        data: ReducedArticulationData,
        start: wp.int32,
        end: wp.int32,
        dof_start_articulation: wp.int32,
        dof_count_articulation: wp.int32,
        row_body: wp.array2d[wp.int32],
        row_wrench: wp.array2d[wp.spatial_vector],
        packed_jacobian: wp.array2d[_rows_dtype],
        packed_response: wp.array2d[_rows_dtype],
        joint_work: wp.array2d[wp.float32],
        body_response: wp.array2d[wp.spatial_vector],
    ) -> wp.float32:
        source_body = row_body[packed_articulation, row]
        source_wrench = row_wrench[packed_articulation, row]
        path_start = data.body_path_start[source_body]
        path_end = data.body_path_start[source_body + wp.int32(1)]

        propagated_wrench = source_wrench
        for reverse in range(path_end - path_start):
            path_index = path_end - wp.int32(1) - reverse
            joint = data.body_path_joint[path_index]
            dof_start = data.joint_qd_start[joint]
            dof_end = data.joint_qd_start[joint + wp.int32(1)]
            dof_count = dof_end - dof_start
            if dof_count == wp.int32(1):
                projected_scalar = wp.dot(data.joint_s[dof_start], propagated_wrench)
                joint_work[dof_start, row] = projected_scalar
                packed_jacobian[packed_row, dof_start] = _rows_dtype(wp.dot(data.joint_s[dof_start], source_wrench))
                reduced_scalar = data.joint_d_inv[dof_start, 0] * projected_scalar
                propagated_wrench -= data.joint_u[dof_start] * reduced_scalar
                continue
            projected = _vec6(0.0)
            reduced = _vec6(0.0)
            for dof_row in range(6):
                if wp.int32(dof_row) < dof_count:
                    dof = dof_start + wp.int32(dof_row)
                    projected[dof_row] = wp.dot(data.joint_s[dof], propagated_wrench)
                    joint_work[dof, row] = projected[dof_row]
                    packed_jacobian[packed_row, dof] = _rows_dtype(wp.dot(data.joint_s[dof], source_wrench))
            for dof_row in range(6):
                if wp.int32(dof_row) < dof_count:
                    for dof_column in range(6):
                        if wp.int32(dof_column) < dof_count:
                            reduced[dof_row] += (
                                data.joint_d_inv[dof_start + wp.int32(dof_row), dof_column] * projected[dof_column]
                            )
                    propagated_wrench -= data.joint_u[dof_start + wp.int32(dof_row)] * reduced[dof_row]

        inverse_mass = wp.float32(0.0)
        # Parent-first joint ordering makes the root-to-leaf path a monotone cursor through this forward pass.
        path_cursor = path_start
        next_path_joint = wp.int32(-1)
        if path_cursor < path_end:
            next_path_joint = data.body_path_joint[path_cursor]
        for joint in range(start, end):
            on_source_path = joint == next_path_joint
            parent = data.joint_parent[joint]
            parent_delta = wp.spatial_vector()
            if parent >= wp.int32(0):
                parent_delta = body_response[data.body_joint[parent], row]
            dof_start = data.joint_qd_start[joint]
            dof_end = data.joint_qd_start[joint + wp.int32(1)]
            dof_count = dof_end - dof_start
            if dof_count == wp.int32(1):
                rhs_scalar = -wp.dot(data.joint_u[dof_start], parent_delta)
                if on_source_path:
                    rhs_scalar += joint_work[dof_start, row]
                response_value = data.joint_d_inv[dof_start, 0] * rhs_scalar
                if row_count > wp.int32(_RESPONSE_TILE):
                    joint_work[dof_start, row] = response_value
                else:
                    packed_response[packed_row, dof_start] = _rows_dtype(response_value)
                if on_source_path:
                    inverse_mass += wp.dot(data.joint_s[dof_start], source_wrench) * response_value
                parent_delta += data.joint_s[dof_start] * response_value
                body_response[joint, row] = parent_delta
                if on_source_path:
                    path_cursor += wp.int32(1)
                    next_path_joint = wp.int32(-1)
                    if path_cursor < path_end:
                        next_path_joint = data.body_path_joint[path_cursor]
                continue
            rhs = _vec6(0.0)
            generalized_delta = _vec6(0.0)
            for dof_row in range(6):
                if wp.int32(dof_row) < dof_count:
                    dof = dof_start + wp.int32(dof_row)
                    rhs[dof_row] = -wp.dot(data.joint_u[dof], parent_delta)
                    if on_source_path:
                        rhs[dof_row] += joint_work[dof, row]
            for dof_row in range(6):
                if wp.int32(dof_row) < dof_count:
                    for dof_column in range(6):
                        if wp.int32(dof_column) < dof_count:
                            generalized_delta[dof_row] += (
                                data.joint_d_inv[dof_start + wp.int32(dof_row), dof_column] * rhs[dof_column]
                            )
                    dof = dof_start + wp.int32(dof_row)
                    response_value = generalized_delta[dof_row]
                    if row_count > wp.int32(_RESPONSE_TILE):
                        joint_work[dof, row] = response_value
                    else:
                        packed_response[packed_row, dof] = _rows_dtype(response_value)
                    if on_source_path:
                        # The Jacobian row is nonzero only on the source path; the
                        # recomputed dot matches the stored entry bit-exactly and
                        # avoids a 144-byte-strided reload per DOF.
                        inverse_mass += wp.dot(data.joint_s[dof], source_wrench) * response_value
                    parent_delta += data.joint_s[dof] * response_value
            body_response[joint, row] = parent_delta
            if on_source_path:
                path_cursor += wp.int32(1)
                next_path_joint = wp.int32(-1)
                if path_cursor < path_end:
                    next_path_joint = data.body_path_joint[path_cursor]

        return inverse_mass

    def _build_packed_generalized_pair_row(
        articulation: wp.int32,
        row: wp.int32,
        row_count: wp.int32,
        packed_row: wp.int32,
        data: ReducedArticulationData,
        start: wp.int32,
        end: wp.int32,
        dof_start_articulation: wp.int32,
        body0: wp.int32,
        wrench0: wp.spatial_vector,
        body1: wp.int32,
        wrench1: wp.spatial_vector,
        packed_jacobian: wp.array2d[_rows_dtype],
        packed_response: wp.array2d[_rows_dtype],
        joint_work: wp.array2d[wp.float32],
        body_response: wp.array2d[wp.spatial_vector],
    ) -> wp.float32:
        """Build one deterministic generalized row from two internal wrenches."""

        for joint in range(start, end):
            body_response[joint, row] = wp.spatial_vector()

        for side in range(2):
            body = body0
            wrench = wrench0
            if side == 1:
                body = body1
                wrench = wrench1
            target_joint = data.body_joint[body]
            body_response[target_joint, row] -= wrench
            path_start = data.body_path_start[body]
            path_end = data.body_path_start[body + wp.int32(1)]
            for path_index in range(path_start, path_end):
                joint = data.body_path_joint[path_index]
                dof_start = data.joint_qd_start[joint]
                dof_end = data.joint_qd_start[joint + wp.int32(1)]
                for dof in range(dof_start, dof_end):
                    packed_jacobian[packed_row, dof] += _rows_dtype(wp.dot(data.joint_s[dof], wrench))

        for reverse in range(end - start):
            joint = end - wp.int32(1) - reverse
            parent = data.joint_parent[joint]
            dof_start = data.joint_qd_start[joint]
            dof_end = data.joint_qd_start[joint + wp.int32(1)]
            dof_count = dof_end - dof_start
            propagated = body_response[joint, row]
            reduced_force = _vec6(0.0)
            reduced = _vec6(0.0)
            for dof_row in range(6):
                if wp.int32(dof_row) < dof_count:
                    dof = dof_start + wp.int32(dof_row)
                    reduced_force[dof_row] = -wp.dot(data.joint_s[dof], propagated)
                    joint_work[dof, row] = reduced_force[dof_row]
            for dof_row in range(6):
                if wp.int32(dof_row) < dof_count:
                    for dof_column in range(6):
                        if wp.int32(dof_column) < dof_count:
                            reduced[dof_row] += (
                                data.joint_d_inv[dof_start + wp.int32(dof_row), dof_column] * reduced_force[dof_column]
                            )
                    propagated += data.joint_u[dof_start + wp.int32(dof_row)] * reduced[dof_row]
            if parent >= wp.int32(0):
                body_response[data.body_joint[parent], row] += propagated

        for joint in range(start, end):
            parent = data.joint_parent[joint]
            parent_delta = wp.spatial_vector()
            if parent >= wp.int32(0):
                parent_delta = body_response[data.body_joint[parent], row]
            dof_start = data.joint_qd_start[joint]
            dof_end = data.joint_qd_start[joint + wp.int32(1)]
            dof_count = dof_end - dof_start
            rhs = _vec6(0.0)
            response = _vec6(0.0)
            for dof_row in range(6):
                if wp.int32(dof_row) < dof_count:
                    dof = dof_start + wp.int32(dof_row)
                    rhs[dof_row] = joint_work[dof, row] - wp.dot(data.joint_u[dof], parent_delta)
            child_delta = parent_delta
            for dof_row in range(6):
                if wp.int32(dof_row) < dof_count:
                    for dof_column in range(6):
                        if wp.int32(dof_column) < dof_count:
                            response[dof_row] += (
                                data.joint_d_inv[dof_start + wp.int32(dof_row), dof_column] * rhs[dof_column]
                            )
                    dof = dof_start + wp.int32(dof_row)
                    response_value = response[dof_row]
                    if row_count > wp.int32(_RESPONSE_TILE):
                        joint_work[dof, row] = response_value
                    else:
                        packed_response[packed_row, dof] = _rows_dtype(response_value)
                    child_delta += data.joint_s[dof] * response_value
            body_response[joint, row] = child_delta

        # Form the diagonal in generalized coordinates. The two body-space
        # wrench products can cancel common ancestor motion before summation.
        inverse_mass = wp.float64(0.0)
        for dof in range(dof_start_articulation, data.joint_qd_start[end]):
            response_scalar = wp.float32(packed_response[packed_row, dof])
            if row_count > wp.int32(_RESPONSE_TILE):
                response_scalar = joint_work[dof, row]
            inverse_mass += wp.float64(packed_jacobian[packed_row, dof]) * wp.float64(response_scalar)
        return wp.float32(inverse_mass)

    _build_packed_generalized_row = wp.func(
        _bind_rows_dtype_annotations(_build_packed_generalized_row, _rows_dtype, "packed_jacobian", "packed_response")
    )
    _build_packed_generalized_pair_row = wp.func(
        _bind_rows_dtype_annotations(
            _build_packed_generalized_pair_row, _rows_dtype, "packed_jacobian", "packed_response"
        )
    )

    def _build_packed_generalized_contact_rows_kernel(
        bodies: BodyContainer,
        enabled: wp.array[wp.int32],
        point_count: wp.array[wp.int32],
        row_count_array: wp.array[wp.int32],
        row_body: wp.array2d[wp.int32],
        row_wrench: wp.array2d[wp.spatial_vector],
        row_body_pair: wp.array2d[wp.int32],
        row_wrench_pair: wp.array2d[wp.spatial_vector],
        point_contact: wp.array2d[wp.int32],
        cc: ContactContainer,
        max_page_count: wp.array[wp.int32],
        page_index: wp.array[wp.int32],
        prepare: wp.bool,
        previous_row_body: wp.array[wp.int32],
        previous_row_body_pair: wp.array[wp.int32],
        packed_jacobian: wp.array2d[_rows_dtype],
        packed_response: wp.array2d[_rows_dtype],
        joint_work: wp.array2d[wp.float32],
        body_response: wp.array2d[wp.spatial_vector],
    ):
        articulation, row = wp.tid()
        data = bodies.reduced
        start = data.articulation_start[articulation]
        end = data.articulation_end[articulation]
        dof_start_articulation = data.joint_qd_start[start]
        dof_end_articulation = data.joint_qd_start[end]
        dof_count_articulation = dof_end_articulation - dof_start_articulation
        page = page_index[0]
        storage_page = wp.min(page, wp.int32(_CACHED_PAGE_COUNT - 1))
        packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
        row_count = row_count_array[packed_articulation]
        if enabled[articulation] == wp.int32(0) or dof_count_articulation > wp.int32(_MAX_DOFS):
            return
        if not prepare and (
            page == wp.int32(0) or (page == wp.int32(1) and max_page_count[0] <= wp.int32(_CACHED_PAGE_COUNT))
        ):
            return

        if row >= row_count:
            return
        cache_row = packed_articulation * wp.int32(_MAX_ROWS) + row
        packed_row = storage_page * wp.int32(_MAX_ROWS) + row
        current_body = row_body[packed_articulation, row]
        current_body_pair = row_body_pair[packed_articulation, row]
        previous_body = previous_row_body[cache_row]
        previous_body_pair = previous_row_body_pair[cache_row]
        if current_body_pair >= wp.int32(0) or previous_body_pair >= wp.int32(0):
            for local_dof in range(dof_count_articulation):
                packed_jacobian[packed_row, dof_start_articulation + local_dof] = _rows_dtype(0.0)
        elif previous_body >= wp.int32(0) and previous_body != current_body:
            previous_path_start = data.body_path_start[previous_body]
            previous_path_end = data.body_path_start[previous_body + wp.int32(1)]
            for path_index in range(previous_path_start, previous_path_end):
                previous_joint = data.body_path_joint[path_index]
                previous_dof_start = data.joint_qd_start[previous_joint]
                previous_dof_end = data.joint_qd_start[previous_joint + wp.int32(1)]
                for dof in range(previous_dof_start, previous_dof_end):
                    packed_jacobian[packed_row, dof] = _rows_dtype(0.0)
        previous_row_body[cache_row] = current_body
        previous_row_body_pair[cache_row] = current_body_pair

        inverse_mass = wp.float32(0.0)
        if current_body_pair >= wp.int32(0):
            inverse_mass = _build_packed_generalized_pair_row(
                articulation,
                row,
                row_count,
                packed_row,
                data,
                start,
                end,
                dof_start_articulation,
                current_body,
                row_wrench[packed_articulation, row],
                current_body_pair,
                row_wrench_pair[packed_articulation, row],
                packed_jacobian,
                packed_response,
                joint_work,
                body_response,
            )
        else:
            inverse_mass = _build_packed_generalized_row(
                articulation,
                row,
                row_count,
                packed_articulation,
                packed_row,
                data,
                start,
                end,
                dof_start_articulation,
                dof_count_articulation,
                row_body,
                row_wrench,
                packed_jacobian,
                packed_response,
                joint_work,
                body_response,
            )
        if wp.static(not patch_rows):
            _store_point_row_effective_mass(
                bodies,
                cc,
                point_contact,
                packed_articulation,
                row,
                current_body,
                row_wrench[packed_articulation, row],
                current_body_pair,
                row_wrench_pair[packed_articulation, row],
                inverse_mass,
                prepare,
            )

    return wp.kernel(enable_backward=False, module=module)(
        _bind_rows_dtype_annotations(
            _build_packed_generalized_contact_rows_kernel, _rows_dtype, "packed_jacobian", "packed_response"
        )
    )


@functools.cache
def _make_build_packed_patch_rows_warp_kernel():
    module = wp.get_module("reduced_contact_patch_rows_depth_warp")

    @wp.kernel(enable_backward=False, module=module)
    def _build_packed_patch_rows_warp_kernel(
        bodies: BodyContainer,
        enabled: wp.array[wp.int32],
        row_count_array: wp.array[wp.int32],
        row_body: wp.array2d[wp.int32],
        row_wrench: wp.array2d[wp.spatial_vector],
        max_page_count: wp.array[wp.int32],
        page_index: wp.array[wp.int32],
        prepare: wp.bool,
        max_depth: wp.int32,
        tile_width: wp.int32,
        articulation_depth_start: wp.array2d[wp.int32],
        articulation_depth_joint: wp.array[wp.int32],
        joint_parent_lane: wp.array[wp.int32],
        previous_row_body: wp.array[wp.int32],
        packed_jacobian: wp.array2d[wp.float32],
        packed_response: wp.array2d[wp.float32],
        joint_work: wp.array2d[wp.float32],
    ):
        articulation, local_thread = wp.tid()
        row = local_thread // tile_width
        lane = local_thread - row * tile_width
        data = bodies.reduced
        start = data.articulation_start[articulation]
        end = data.articulation_end[articulation]
        dof_start_articulation = data.joint_qd_start[start]
        dof_count_articulation = data.joint_qd_start[end] - dof_start_articulation
        page = page_index[0]
        storage_page = wp.min(page, wp.int32(_CACHED_PAGE_COUNT - 1))
        packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
        row_count = row_count_array[packed_articulation]
        if enabled[articulation] == wp.int32(0) or dof_count_articulation > wp.int32(_MAX_DOFS):
            return
        if not prepare and (
            page == wp.int32(0) or (page == wp.int32(1) and max_page_count[0] <= wp.int32(_CACHED_PAGE_COUNT))
        ):
            return
        if row >= row_count:
            return

        flat_thread = articulation * wp.int32(_MAX_ROWS) * tile_width + local_thread
        warp_lane = flat_thread & wp.int32(31)
        group = warp_lane // tile_width
        group_mask = wp.uint32(4294967295)
        if tile_width < wp.int32(32):
            group_mask = ((wp.uint32(1) << wp.uint32(tile_width)) - wp.uint32(1)) << wp.uint32(group * tile_width)
        cache_row = packed_articulation * wp.int32(_MAX_ROWS) + row
        packed_row = storage_page * wp.int32(_MAX_ROWS) + row
        source_body = row_body[packed_articulation, row]
        source_wrench = row_wrench[packed_articulation, row]
        path_start = data.body_path_start[source_body]
        path_end = data.body_path_start[source_body + wp.int32(1)]
        path_length = path_end - path_start

        if lane == wp.int32(0):
            previous_body = previous_row_body[cache_row]
            if previous_body >= wp.int32(0) and previous_body != source_body:
                previous_path_start = data.body_path_start[previous_body]
                previous_path_end = data.body_path_start[previous_body + wp.int32(1)]
                for path_index in range(previous_path_start, previous_path_end):
                    previous_joint = data.body_path_joint[path_index]
                    previous_dof_start = data.joint_qd_start[previous_joint]
                    previous_dof_end = data.joint_qd_start[previous_joint + wp.int32(1)]
                    for dof in range(previous_dof_start, previous_dof_end):
                        packed_jacobian[packed_row, dof] = wp.float32(0.0)
            previous_row_body[cache_row] = source_body

            propagated_wrench = source_wrench
            for reverse in range(path_end - path_start):
                path_index = path_end - wp.int32(1) - reverse
                joint = data.body_path_joint[path_index]
                dof_start = data.joint_qd_start[joint]
                dof_end = data.joint_qd_start[joint + wp.int32(1)]
                dof_count = dof_end - dof_start
                if dof_count == wp.int32(1):
                    projected_scalar = wp.dot(data.joint_s[dof_start], propagated_wrench)
                    joint_work[dof_start, row] = projected_scalar
                    packed_jacobian[packed_row, dof_start] = wp.dot(data.joint_s[dof_start], source_wrench)
                    reduced_scalar = data.joint_d_inv[dof_start, 0] * projected_scalar
                    propagated_wrench -= data.joint_u[dof_start] * reduced_scalar
                    continue
                projected = _vec6(0.0)
                reduced = _vec6(0.0)
                for dof_row in range(6):
                    if wp.int32(dof_row) < dof_count:
                        dof = dof_start + wp.int32(dof_row)
                        projected[dof_row] = wp.dot(data.joint_s[dof], propagated_wrench)
                        joint_work[dof, row] = projected[dof_row]
                        packed_jacobian[packed_row, dof] = wp.dot(data.joint_s[dof], source_wrench)
                for dof_row in range(6):
                    if wp.int32(dof_row) < dof_count:
                        for dof_column in range(6):
                            if wp.int32(dof_column) < dof_count:
                                reduced[dof_row] += (
                                    data.joint_d_inv[dof_start + wp.int32(dof_row), dof_column] * projected[dof_column]
                                )
                        propagated_wrench -= data.joint_u[dof_start + wp.int32(dof_row)] * reduced[dof_row]
        sync_lane_mask(group_mask)

        previous_delta = wp.spatial_vector()
        for depth in range(max_depth + wp.int32(1)):
            index = articulation_depth_start[articulation, depth] + lane
            depth_end = articulation_depth_start[articulation, depth + wp.int32(1)]
            active = index < depth_end
            joint = wp.int32(-1)
            parent_lane = wp.int32(0)
            if active:
                joint = articulation_depth_joint[index]
                parent_lane = joint_parent_lane[joint]
            parent_delta = masked_shuffle_spatial(previous_delta, parent_lane, tile_width, group_mask)
            child_delta = wp.spatial_vector()
            if active:
                child_delta = parent_delta
                dof_start = data.joint_qd_start[joint]
                dof_end = data.joint_qd_start[joint + wp.int32(1)]
                dof_count = dof_end - dof_start
                on_source_path = depth < path_length and joint == data.body_path_joint[path_start + depth]
                if dof_count == wp.int32(1):
                    rhs_scalar = -wp.dot(data.joint_u[dof_start], parent_delta)
                    if on_source_path:
                        rhs_scalar += joint_work[dof_start, row]
                    response_value = data.joint_d_inv[dof_start, 0] * rhs_scalar
                    if row_count > wp.int32(_RESPONSE_TILE):
                        joint_work[dof_start, row] = response_value
                    else:
                        packed_response[packed_row, dof_start] = response_value
                    child_delta += data.joint_s[dof_start] * response_value
                    previous_delta = child_delta
                    sync_lane_mask(group_mask)
                    continue
                rhs = _vec6(0.0)
                generalized_delta = _vec6(0.0)
                for dof_row in range(6):
                    if wp.int32(dof_row) < dof_count:
                        dof = dof_start + wp.int32(dof_row)
                        rhs[dof_row] = -wp.dot(data.joint_u[dof], parent_delta)
                        if on_source_path:
                            rhs[dof_row] += joint_work[dof, row]
                for dof_row in range(6):
                    if wp.int32(dof_row) < dof_count:
                        for dof_column in range(6):
                            if wp.int32(dof_column) < dof_count:
                                generalized_delta[dof_row] += (
                                    data.joint_d_inv[dof_start + wp.int32(dof_row), dof_column] * rhs[dof_column]
                                )
                        dof = dof_start + wp.int32(dof_row)
                        response_value = generalized_delta[dof_row]
                        if row_count > wp.int32(_RESPONSE_TILE):
                            joint_work[dof, row] = response_value
                        else:
                            packed_response[packed_row, dof] = response_value
                        child_delta += data.joint_s[dof] * response_value
            previous_delta = child_delta
            sync_lane_mask(group_mask)

    return _build_packed_patch_rows_warp_kernel


_BUILD_PACKED_ROWS_KERNELS = {False: _make_build_packed_rows_ops(False)}
_build_packed_generalized_contact_rows_kernel = _BUILD_PACKED_ROWS_KERNELS[False]


def _get_build_packed_rows_kernel(patch_rows: bool = False):
    if patch_rows not in _BUILD_PACKED_ROWS_KERNELS:
        _BUILD_PACKED_ROWS_KERNELS[patch_rows] = _make_build_packed_rows_ops(patch_rows)
    return _BUILD_PACKED_ROWS_KERNELS[patch_rows]


def _make_transpose_response_kernel():
    _rows_dtype = wp.float32
    module = wp.get_module("reduced_contact_response_transpose")

    def _transpose_generalized_contact_response_kernel(
        bodies: BodyContainer,
        enabled: wp.array[wp.int32],
        point_count: wp.array[wp.int32],
        row_count_array: wp.array[wp.int32],
        page_index: wp.array[wp.int32],
        max_page_count: wp.array[wp.int32],
        prepare: wp.bool,
        joint_work: wp.array2d[wp.float32],
        packed_response: wp.array2d[_rows_dtype],
    ):
        tile, lane = wp.tid()
        page = page_index[0]
        if not prepare and (
            page == wp.int32(0) or (page == wp.int32(1) and max_page_count[0] <= wp.int32(_CACHED_PAGE_COUNT))
        ):
            return
        articulation = tile // wp.int32(_RESPONSE_TILES_PER_ARTICULATION)
        local_tile = tile - articulation * wp.int32(_RESPONSE_TILES_PER_ARTICULATION)
        dof_tile = local_tile // wp.int32(_RESPONSE_ROW_TILES)
        row_tile = local_tile - dof_tile * wp.int32(_RESPONSE_ROW_TILES)
        storage_page = wp.min(page, wp.int32(_CACHED_PAGE_COUNT - 1))
        packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
        data = bodies.reduced
        start = data.articulation_start[articulation]
        end = data.articulation_end[articulation]
        dof_start = data.joint_qd_start[start]
        dof_count = data.joint_qd_start[end] - dof_start
        row_count = row_count_array[packed_articulation]
        if (
            enabled[articulation] == wp.int32(0)
            or row_count <= wp.int32(_RESPONSE_TILE)
            or dof_tile * wp.int32(_RESPONSE_TILE) >= dof_count
            or row_tile * wp.int32(_RESPONSE_TILE) >= row_count
        ):
            return
        source = wp.tile_load(
            joint_work,
            shape=(_RESPONSE_TILE, _RESPONSE_TILE),
            offset=(dof_start + dof_tile * wp.int32(_RESPONSE_TILE), row_tile * wp.int32(_RESPONSE_TILE)),
            storage="shared",
        )
        transposed = wp.tile_transpose(source)
        # Articulations share packed rows in disjoint DOF columns, so write only this
        # articulation's columns and rows; a whole-tile store would overwrite its neighbors.
        row0 = row_tile * wp.int32(_RESPONSE_TILE)
        dof0 = dof_tile * wp.int32(_RESPONSE_TILE)
        for col in range(lane, _RESPONSE_TILE, wp.block_dim()):
            for row in range(_RESPONSE_TILE):
                value = transposed[row, col]
                if row0 + wp.int32(row) < row_count and dof0 + col < dof_count:
                    packed_response[
                        storage_page * wp.int32(_MAX_ROWS) + row0 + wp.int32(row), dof_start + dof0 + col
                    ] = value

    return wp.kernel(enable_backward=False, module=module)(
        _bind_rows_dtype_annotations(_transpose_generalized_contact_response_kernel, _rows_dtype, "packed_response")
    )


_transpose_generalized_contact_response_kernel = _make_transpose_response_kernel()


@wp.func
def _dof_lane_mask(index: wp.float32, count: wp.float32) -> wp.float32:
    return wp.where(index < count, wp.float32(1.0), wp.float32(0.0))


@wp.func
def _solve_reduced_contact_point(
    columns: ContactColumnContainer,
    cc: ContactContainer,
    contact: wp.int32,
    column: wp.int32,
    n: wp.vec3,
    t0: wp.vec3,
    velocity: wp.vec3,
    mobility: wp.vec3,
    use_bias: wp.bool,
    idt: wp.float32,
    mass_coeff: wp.float32,
    impulse_coeff: wp.float32,
    sor_boost: wp.float32,
) -> wp.vec3:
    """Project one point's coupled normal and friction rows and update its accumulated impulses.

    ``velocity`` holds the normal and tangent row velocities and ``mobility`` the
    cross terms ``J_n M^-1 J_t1^T``, ``J_n M^-1 J_t2^T`` and ``J_t1 M^-1 J_t2^T``.
    Returns the impulse increments along the normal and both tangents.
    """
    t1 = wp.cross(n, t0)
    bias = cc_get_bias(cc, contact)
    speculative = bias > wp.float32(0.0)
    if speculative and not use_bias:
        return wp.vec3(0.0)
    bias_t0 = cc_get_bias_t1(cc, contact) if use_bias else wp.float32(0.0)
    bias_t1 = cc_get_bias_t2(cc, contact) if use_bias else wp.float32(0.0)
    if not use_bias:
        bias = wp.float32(0.0)
    row_mass_coeff = mass_coeff
    row_impulse_coeff = impulse_coeff
    mu_static = contact_get_friction(columns, column)
    mu_dynamic = contact_get_friction_dynamic(columns, column)
    if speculative:
        row_mass_coeff = wp.float32(1.0)
        row_impulse_coeff = wp.float32(0.0)
        if bias > idt * wp.float32(0.002):
            mu_static = wp.float32(0.0)
            mu_dynamic = wp.float32(0.0)
    surface_target = cc_get_surface_target(cc, contact)
    impulse = contact_project_coupled_velocity_update_no_soft_pd(
        cc,
        contact,
        n,
        t0,
        t1,
        velocity[0] + surface_target[2],
        velocity[1] + surface_target[0],
        velocity[2] + surface_target[1],
        cc_get_eff_n(cc, contact),
        cc_get_eff_t1(cc, contact),
        cc_get_eff_t2(cc, contact),
        bias,
        bias_t0,
        bias_t1,
        mu_static,
        mu_dynamic,
        row_mass_coeff,
        row_impulse_coeff,
        sor_boost,
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        mobility[0],
        mobility[1],
        mobility[2],
    )
    return wp.vec3(wp.dot(impulse, n), wp.dot(impulse, t0), wp.dot(impulse, t1))


@wp.struct
class _PointSweepState:
    """A point's per-sweep constants, which its lane keeps in registers through a chunk visit."""

    skip: wp.int32
    bias: wp.float32
    bias_t0: wp.float32
    bias_t1: wp.float32
    mu_static: wp.float32
    mu_dynamic: wp.float32
    mass_coeff: wp.float32
    impulse_coeff: wp.float32
    surface: wp.vec3
    eff: wp.vec3


@wp.struct
class _PointSweepResult:
    delta: wp.vec3
    lam: wp.vec3


@wp.func
def _load_point_sweep_state(
    valid: wp.bool,
    columns: ContactColumnContainer,
    cc: ContactContainer,
    contact: wp.int32,
    column: wp.int32,
    use_bias: wp.bool,
    idt: wp.float32,
    mass_coeff: wp.float32,
    impulse_coeff: wp.float32,
) -> _PointSweepState:
    """Read what :func:`_solve_reduced_contact_point` reads of a point, once per chunk visit."""
    state = _PointSweepState()
    state.skip = wp.int32(1)
    if not valid:
        return state
    bias = cc_get_bias(cc, contact)
    speculative = bias > wp.float32(0.0)
    if speculative and not use_bias:
        return state
    state.skip = wp.int32(0)
    state.bias_t0 = cc_get_bias_t1(cc, contact) if use_bias else wp.float32(0.0)
    state.bias_t1 = cc_get_bias_t2(cc, contact) if use_bias else wp.float32(0.0)
    if not use_bias:
        bias = wp.float32(0.0)
    state.bias = bias
    state.mass_coeff = mass_coeff
    state.impulse_coeff = impulse_coeff
    state.mu_static = contact_get_friction(columns, column)
    state.mu_dynamic = contact_get_friction_dynamic(columns, column)
    if speculative:
        state.mass_coeff = wp.float32(1.0)
        state.impulse_coeff = wp.float32(0.0)
        if bias > idt * wp.float32(0.002):
            state.mu_static = wp.float32(0.0)
            state.mu_dynamic = wp.float32(0.0)
    state.surface = cc_get_surface_target(cc, contact)
    state.eff = wp.vec3(cc_get_eff_n(cc, contact), cc_get_eff_t1(cc, contact), cc_get_eff_t2(cc, contact))
    return state


@wp.func
def _solve_point_sweep(
    state: _PointSweepState,
    lam: wp.vec3,
    n: wp.vec3,
    t0: wp.vec3,
    velocity: wp.vec3,
    mobility: wp.vec3,
    sor_boost: wp.float32,
) -> _PointSweepResult:
    """:func:`_solve_reduced_contact_point` on a point's registers, operation for operation.

    ``lam`` holds the accumulated normal and tangent impulses; the result carries their
    increments along the normal and both tangents, and the new impulses.
    """
    result = _PointSweepResult()
    result.lam = lam
    if state.skip != wp.int32(0):
        return result
    t1 = wp.cross(n, t0)
    jv_n = velocity[0] + state.surface[2]
    jv_t1 = velocity[1] + state.surface[0]
    jv_t2 = velocity[2] + state.surface[1]
    lam_n_old = lam[0]
    lam_t1_old = lam[1]
    lam_t2_old = lam[2]
    normal_update = block_solve_accumulated_inverse_bounded_1(
        state.eff[0],
        jv_n + state.bias,
        lam_n_old,
        state.mass_coeff,
        state.impulse_coeff,
        sor_boost,
        wp.float32(0.0),
        BLOCK_LAMBDA_INF,
    )
    lambda_n_friction = normal_update.lambda_new
    mu_s = state.mu_static
    mu_k = state.mu_dynamic
    impulse = wp.vec3(0.0)
    if lambda_n_friction == wp.float32(0.0) or (mu_s == wp.float32(0.0) and mu_k == wp.float32(0.0)):
        # An unloaded contact has a zero Coulomb disk; its stale tangent impulses are removed.
        impulse = normal_update.delta * n - lam_t1_old * t0 - lam_t2_old * t1
        result.lam = wp.vec3(normal_update.lambda_new, wp.float32(0.0), wp.float32(0.0))
    else:
        rhs_t1 = jv_t1 + state.bias_t0 + mobility[0] * normal_update.delta
        rhs_t2 = jv_t2 + state.bias_t1 + mobility[1] * normal_update.delta
        eff_t1 = state.eff[1]
        eff_t2 = state.eff[2]
        mobility_t1 = wp.float32(1.0) / eff_t1 if eff_t1 > wp.float32(0.0) else wp.float32(0.0)
        mobility_t2 = wp.float32(1.0) / eff_t2 if eff_t2 > wp.float32(0.0) else wp.float32(0.0)
        friction = contact_project_friction_metric(
            mobility_t1,
            mobility[2],
            mobility_t2,
            rhs_t1,
            rhs_t2,
            lam_t1_old,
            lam_t2_old,
            mu_s * lambda_n_friction,
            mu_k * lambda_n_friction,
        )
        d_lambda_t1 = friction[0] - lam_t1_old
        d_lambda_t2 = friction[1] - lam_t2_old
        if sor_boost == wp.float32(1.0):
            impulse = normal_update.delta * n + d_lambda_t1 * t0 + d_lambda_t2 * t1
            result.lam = wp.vec3(normal_update.lambda_new, friction[0], friction[1])
        else:
            tangents = block_project_friction_delta_sor_2(
                lam_t1_old,
                lam_t2_old,
                d_lambda_t1,
                d_lambda_t2,
                sor_boost,
                mu_s * lambda_n_friction,
                mu_k * lambda_n_friction,
            )
            impulse = normal_update.delta * n + tangents.delta[0] * t0 + tangents.delta[1] * t1
            result.lam = wp.vec3(normal_update.lambda_new, tangents.lambda_new[0], tangents.lambda_new[1])
    result.delta = wp.vec3(wp.dot(impulse, n), wp.dot(impulse, t0), wp.dot(impulse, t1))
    return result


def _make_solve_generalized_contact_tile_ops(max_dofs: int):
    _rows_dtype = wp.float32
    module = wp.get_module(f"reduced_contact_generalized_solve_{max_dofs}")

    def _solve_generalized_contact_tile_device(
        articulation: wp.int32,
        lane: wp.int32,
        columns: ContactColumnContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        cc: ContactContainer,
        iterations: wp.int32,
        use_bias: wp.bool,
        warmstart: wp.bool,
        enabled: wp.array[wp.int32],
        point_count: wp.array[wp.int32],
        point_contact: wp.array2d[wp.int32],
        point_column: wp.array2d[wp.int32],
        normal: wp.array2d[wp.vec3],
        tangent0: wp.array2d[wp.vec3],
        row_velocity: wp.array2d[wp.float32],
        page_index: wp.array[wp.int32],
        packed_jacobian: wp.array2d[_rows_dtype],
        packed_response: wp.array2d[_rows_dtype],
        bodies: BodyContainer,
        fuse_apply: wp.bool,
        max_depth: wp.int32,
        articulation_depth_start: wp.array2d[wp.int32],
        articulation_depth_joint: wp.array[wp.int32],
        generalized_delta_out: wp.array2d[wp.float32],
        body_delta: wp.array2d[wp.spatial_vector],
    ):
        if enabled[articulation] == wp.int32(0):
            return
        storage_page = wp.min(page_index[0], wp.int32(_CACHED_PAGE_COUNT - 1))
        packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
        data = bodies.reduced
        start = data.articulation_start[articulation]
        dof_start_articulation = data.joint_qd_start[start]
        # Articulations share packed rows in disjoint DOF columns. The max_dofs-wide window also covers
        # a neighbor's columns, which every product with a Jacobian row must drop.
        dof_count_articulation = data.joint_qd_start[data.articulation_end[articulation]] - dof_start_articulation
        own_dofs = wp.tile_map(
            _dof_lane_mask,
            wp.tile_arange(max_dofs, dtype=wp.float32, storage="register"),
            wp.tile_full(max_dofs, wp.float32(dof_count_articulation), dtype=wp.float32, storage="register"),
        )
        # Reuse across every contact row; registers avoid shared-memory round trips.
        generalized_delta = wp.tile_zeros(shape=max_dofs, dtype=wp.float32, storage="register")
        generalized_velocity = wp.tile_load(
            data.joint_qd, shape=max_dofs, offset=dof_start_articulation, storage="register"
        )
        active_point_count = point_count[packed_articulation]
        if warmstart:
            for point_offset in range(active_point_count):
                point = wp.int32(point_offset)
                lambda0 = wp.float32(0.0)
                lambda1 = wp.float32(0.0)
                lambda2 = wp.float32(0.0)
                if lane == wp.int32(0):
                    contact = point_contact[packed_articulation, point]
                    lambda0 = cc_get_normal_lambda(cc, contact)
                    lambda1 = cc_get_tangent1_lambda(cc, contact)
                    lambda2 = cc_get_tangent2_lambda(cc, contact)
                lambda0 = shuffle_lane_float(lambda0, 0)
                lambda1 = shuffle_lane_float(lambda1, 0)
                lambda2 = shuffle_lane_float(lambda2, 0)
                row = wp.int32(3) * point
                packed_row = storage_page * wp.int32(_MAX_ROWS) + row
                response0 = wp.tile_load(
                    packed_response[packed_row], shape=max_dofs, offset=dof_start_articulation, storage="register"
                )
                response1 = wp.tile_load(
                    packed_response[packed_row + wp.int32(1)],
                    shape=max_dofs,
                    offset=dof_start_articulation,
                    storage="register",
                )
                response2 = wp.tile_load(
                    packed_response[packed_row + wp.int32(2)],
                    shape=max_dofs,
                    offset=dof_start_articulation,
                    storage="register",
                )
                generalized_delta += lambda0 * response0 + lambda1 * response1 + lambda2 * response2
        mass_coeff = wp.float32(1.0)
        impulse_coeff = wp.float32(0.0)
        if use_bias:
            _bias_rate, mass_coeff, impulse_coeff = cc_reduced_soft_coefficients(cc, idt)

        # One three-component mobility per point, valid only for this invocation.
        # Rows and response are immutable throughout its alternating sweeps.
        cross_mobility_cache = wp.tile_zeros(shape=_POINTS_PER_PAGE, dtype=wp.vec3, storage="register")
        # A point's lane keeps its constants and accumulated impulses through the sweeps,
        # projects the point, and stores the impulses after them.
        own = lane < active_point_count and iterations > wp.int32(0)
        own_contact = wp.int32(0)
        own_normal = wp.vec3(0.0)
        own_tangent = wp.vec3(0.0)
        own_internal = wp.bool(False)
        point_lam = wp.vec3(0.0)
        if own:
            own_contact = point_contact[packed_articulation, lane]
            own_normal = normal[packed_articulation, lane]
            own_tangent = tangent0[packed_articulation, lane]
            point_lam = wp.vec3(
                cc_get_normal_lambda(cc, own_contact),
                cc_get_tangent1_lambda(cc, own_contact),
                cc_get_tangent2_lambda(cc, own_contact),
            )
            own_column = point_column[packed_articulation, lane]
            own_internal = (
                data.body_articulation[contact_get_body1(columns, own_column)] == articulation
                and data.body_articulation[contact_get_body2(columns, own_column)] == articulation
            )
        point_state = _load_point_sweep_state(
            own,
            columns,
            cc,
            own_contact,
            point_column[packed_articulation, wp.min(lane, wp.max(active_point_count - wp.int32(1), wp.int32(0)))],
            use_bias,
            idt,
            mass_coeff,
            impulse_coeff,
        )
        # Contacts between two links of the tree read their velocity from the rates.
        internal = lane_ballot(own_internal)
        for iteration in range(iterations):
            # Between the first and the last sweep, skip the points that are apart and carry no
            # normal impulse, as the fused sweep does; the last sweep projects every point.
            resting = wp.int32(0)
            if iteration > wp.int32(0) and iteration < iterations - wp.int32(1):
                resting = lane_ballot(
                    own
                    and point_state.skip == wp.int32(0)
                    and point_state.bias > wp.float32(0.0)
                    and point_lam[0] == wp.float32(0.0)
                )
            for point_offset in range(active_point_count):
                point = wp.int32(point_offset)
                if (iteration & wp.int32(1)) != wp.int32(0):
                    point = active_point_count - wp.int32(1) - wp.int32(point_offset)
                if ((resting >> point) & wp.int32(1)) != wp.int32(0):
                    continue
                delta0 = wp.float32(0.0)
                delta1 = wp.float32(0.0)
                delta2 = wp.float32(0.0)
                row = wp.int32(3) * point
                packed_row = storage_page * wp.int32(_MAX_ROWS) + row
                jacobian0 = wp.tile_load(
                    packed_jacobian[packed_row], shape=max_dofs, offset=dof_start_articulation, storage="register"
                )
                jacobian0 = jacobian0 * own_dofs
                jacobian1 = wp.tile_load(
                    packed_jacobian[packed_row + wp.int32(1)],
                    shape=max_dofs,
                    offset=dof_start_articulation,
                    storage="register",
                )
                jacobian1 = jacobian1 * own_dofs
                jacobian2 = wp.tile_load(
                    packed_jacobian[packed_row + wp.int32(2)],
                    shape=max_dofs,
                    offset=dof_start_articulation,
                    storage="register",
                )
                jacobian2 = jacobian2 * own_dofs
                response0 = wp.tile_load(
                    packed_response[packed_row], shape=max_dofs, offset=dof_start_articulation, storage="register"
                )
                response1 = wp.tile_load(
                    packed_response[packed_row + wp.int32(1)],
                    shape=max_dofs,
                    offset=dof_start_articulation,
                    storage="register",
                )
                response2 = wp.tile_load(
                    packed_response[packed_row + wp.int32(2)],
                    shape=max_dofs,
                    offset=dof_start_articulation,
                    storage="register",
                )
                if iteration == wp.int32(0):
                    mobility_nt1 = wp.tile_extract(wp.tile_sum(jacobian0 * response1), 0)
                    mobility_nt2 = wp.tile_extract(wp.tile_sum(jacobian0 * response2), 0)
                    mobility_t1t2 = wp.tile_extract(wp.tile_sum(jacobian1 * response2), 0)
                    cross_mobility_cache[point] = wp.vec3(mobility_nt1, mobility_nt2, mobility_t1t2)
                mobility = wp.tile_extract(cross_mobility_cache, point)
                mobility_nt1 = mobility[0]
                mobility_nt2 = mobility[1]
                mobility_t1t2 = mobility[2]
                jv0 = row_velocity[packed_articulation, row] + wp.tile_extract(
                    wp.tile_sum(jacobian0 * generalized_delta), 0
                )
                jv1 = row_velocity[packed_articulation, row + wp.int32(1)] + wp.tile_extract(
                    wp.tile_sum(jacobian1 * generalized_delta), 0
                )
                jv2 = row_velocity[packed_articulation, row + wp.int32(2)] + wp.tile_extract(
                    wp.tile_sum(jacobian2 * generalized_delta), 0
                )
                if ((internal >> point) & wp.int32(1)) != wp.int32(0):
                    velocity = generalized_velocity + generalized_delta
                    jv0 = wp.tile_extract(wp.tile_sum(jacobian0 * velocity), 0)
                    jv1 = wp.tile_extract(wp.tile_sum(jacobian1 * velocity), 0)
                    jv2 = wp.tile_extract(wp.tile_sum(jacobian2 * velocity), 0)
                if lane == point:
                    solved = _solve_point_sweep(
                        point_state,
                        point_lam,
                        own_normal,
                        own_tangent,
                        wp.vec3(jv0, jv1, jv2),
                        wp.vec3(mobility_nt1, mobility_nt2, mobility_t1t2),
                        sor_boost,
                    )
                    delta0 = solved.delta[0]
                    delta1 = solved.delta[1]
                    delta2 = solved.delta[2]
                    point_lam = solved.lam

                delta0 = shuffle_lane_float(delta0, point)
                delta1 = shuffle_lane_float(delta1, point)
                delta2 = shuffle_lane_float(delta2, point)
                generalized_delta += delta0 * response0 + delta1 * response1 + delta2 * response2
        if own and point_state.skip == wp.int32(0):
            cc_set_normal_lambda(cc, own_contact, point_lam[0])
            cc_set_tangent1_lambda(cc, own_contact, point_lam[1])
            cc_set_tangent2_lambda(cc, own_contact, point_lam[2])

        wp.tile_store(generalized_delta_out[articulation], generalized_delta)
        if not fuse_apply:
            return
        sync_lanes()

        for depth in range(max_depth + wp.int32(1)):
            index = articulation_depth_start[articulation, depth] + lane
            depth_end = articulation_depth_start[articulation, depth + wp.int32(1)]
            while index < depth_end:
                joint = articulation_depth_joint[index]
                local_joint = joint - start
                parent = data.joint_parent[joint]
                delta = wp.spatial_vector()
                if parent >= wp.int32(0):
                    delta = body_delta[articulation, data.body_joint[parent] - start]
                for dof in range(data.joint_qd_start[joint], data.joint_qd_start[joint + wp.int32(1)]):
                    local_dof = dof - dof_start_articulation
                    dof_delta = generalized_delta_out[articulation, local_dof]
                    data.joint_qd[dof] += dof_delta
                    delta += data.joint_s[dof] * dof_delta
                body_delta[articulation, local_joint] = delta
                child = data.joint_child[joint]
                slot = child + wp.int32(1)
                delta_omega = wp.spatial_bottom(delta)
                bodies.angular_velocity[slot] += delta_omega
                local_com_position = wp.transform_get_translation(data.body_q_com[child])
                bodies.velocity[slot] += wp.spatial_top(delta) + wp.cross(delta_omega, local_com_position)
                index += wp.int32(_BLOCK_DIM)
            sync_lanes()

    _solve_generalized_contact_tile_device.__annotations__["generalized_delta_out"] = wp.array2d[wp.float32]
    _solve_generalized_contact_tile_device = wp.func(
        _bind_rows_dtype_annotations(
            _solve_generalized_contact_tile_device, _rows_dtype, "packed_jacobian", "packed_response"
        )
    )

    def _solve_generalized_contact_tile_kernel(
        columns: ContactColumnContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        cc: ContactContainer,
        iterations: wp.int32,
        use_bias: wp.bool,
        warmstart: wp.bool,
        enabled: wp.array[wp.int32],
        point_count: wp.array[wp.int32],
        point_contact: wp.array2d[wp.int32],
        point_column: wp.array2d[wp.int32],
        point0: wp.array2d[wp.vec3],
        point1: wp.array2d[wp.vec3],
        normal: wp.array2d[wp.vec3],
        tangent0: wp.array2d[wp.vec3],
        row_velocity: wp.array2d[wp.float32],
        page_index: wp.array[wp.int32],
        packed_jacobian: wp.array2d[_rows_dtype],
        packed_response: wp.array2d[_rows_dtype],
        bodies: BodyContainer,
        refresh_velocity: wp.bool,
        fuse_apply: wp.bool,
        max_depth: wp.int32,
        articulation_depth_start: wp.array2d[wp.int32],
        articulation_depth_joint: wp.array[wp.int32],
        generalized_delta_out: wp.array2d[wp.float32],
        body_delta: wp.array2d[wp.spatial_vector],
    ):
        articulation, lane = wp.tid()
        if (
            refresh_velocity
            and lane
            < point_count[
                articulation * wp.int32(_CACHED_PAGE_COUNT) + wp.min(page_index[0], wp.int32(_CACHED_PAGE_COUNT - 1))
            ]
        ):
            _finalize_reduced_contact_rows_device(
                articulation,
                lane,
                columns,
                bodies,
                enabled,
                point_count,
                page_index,
                point_column,
                point0,
                point1,
                normal,
                tangent0,
                row_velocity,
            )
        if refresh_velocity:
            sync_lanes()
        _solve_generalized_contact_tile_device(
            articulation,
            lane,
            columns,
            idt,
            sor_boost,
            cc,
            iterations,
            use_bias,
            warmstart,
            enabled,
            point_count,
            point_contact,
            point_column,
            normal,
            tangent0,
            row_velocity,
            page_index,
            packed_jacobian,
            packed_response,
            bodies,
            fuse_apply,
            max_depth,
            articulation_depth_start,
            articulation_depth_joint,
            generalized_delta_out,
            body_delta,
        )

    _solve_generalized_contact_tile_kernel.__annotations__["generalized_delta_out"] = wp.array2d[wp.float32]
    _solve_generalized_contact_tile_kernel = wp.kernel(enable_backward=False, module=module)(
        _bind_rows_dtype_annotations(
            _solve_generalized_contact_tile_kernel, _rows_dtype, "packed_jacobian", "packed_response"
        )
    )
    return _solve_generalized_contact_tile_device, _solve_generalized_contact_tile_kernel


@wp.func
def _patch_normal_row_update(
    bias: wp.float32,
    lambda_old: wp.float32,
    velocity: wp.float32,
    inverse_mass: wp.float32,
    use_bias: wp.bool,
    idt: wp.float32,
    mass_coeff: wp.float32,
    impulse_coeff: wp.float32,
    sor_boost: wp.float32,
) -> wp.vec3:
    """Project one point's normal row of a friction patch from its stored bias and impulse.

    ``inverse_mass`` is the row's ``J M^-1 J^T``. Returns the impulse increment, the
    new accumulated impulse, and the normal load the patch's friction cone sees.
    """
    speculative = bias > wp.float32(0.0)
    if (speculative and not use_bias) or not (inverse_mass > wp.float32(1.0e-12)):
        return wp.vec3(0.0, lambda_old, 0.0)
    if not use_bias:
        bias = wp.float32(0.0)
    row_mass_coeff = mass_coeff
    row_impulse_coeff = impulse_coeff
    if speculative:
        row_mass_coeff = wp.float32(1.0)
        row_impulse_coeff = wp.float32(0.0)
    effective_mass = wp.float32(1.0) / inverse_mass
    normal_update = block_solve_accumulated_inverse_bounded_1(
        effective_mass,
        velocity + bias,
        lambda_old,
        row_mass_coeff,
        row_impulse_coeff,
        sor_boost,
        wp.float32(0.0),
        BLOCK_LAMBDA_INF,
    )
    load = normal_update.lambda_new
    if speculative and bias > idt * wp.float32(0.002):
        load = wp.float32(0.0)
    return wp.vec3(normal_update.delta, normal_update.lambda_new, load)


@wp.func
def _solve_patch_normal_row(
    cc: ContactContainer,
    contact: wp.int32,
    velocity: wp.float32,
    inverse_mass: wp.float32,
    use_bias: wp.bool,
    idt: wp.float32,
    mass_coeff: wp.float32,
    impulse_coeff: wp.float32,
    sor_boost: wp.float32,
) -> wp.vec2:
    """Project one point's normal row of a friction patch and update its accumulated impulse.

    ``inverse_mass`` is the row's ``J M^-1 J^T``. Returns the impulse increment and
    the normal load the patch's friction cone sees.
    """
    lambda_old = cc_get_normal_lambda(cc, contact)
    update = _patch_normal_row_update(
        cc_get_bias(cc, contact),
        lambda_old,
        velocity,
        inverse_mass,
        use_bias,
        idt,
        mass_coeff,
        impulse_coeff,
        sor_boost,
    )
    if update[1] != lambda_old:
        cc_set_normal_lambda(cc, contact, update[1])
    return wp.vec2(update[0], update[2])


@wp.func
def _patch_tangent_rows_update(
    lambda_old: wp.vec2f,
    velocity: wp.vec2f,
    bias_t: wp.vec2f,
    inverse_mass: wp.vec3,
    normal_load_sum: wp.float32,
    friction: wp.float32,
    friction_dynamic: wp.float32,
    sor_boost: wp.float32,
) -> BlockVector2Update:
    """Project the two tangent rows of a friction patch from its accumulated impulse.

    ``inverse_mass`` holds the tangent block ``J M^-1 J^T`` as ``(k00, k01, k11)`` and
    ``bias_t`` the mean tangent bias of the patch's points.
    """
    k00 = inverse_mass[0]
    k01 = inverse_mass[1]
    k11 = inverse_mass[2]
    det = k00 * k11 - k01 * k01
    effective = wp.mat22f(0.0, 0.0, 0.0, 0.0)
    # A tangent the links cannot move along against each other, as between two links of a
    # planar mechanism, has no mobility beyond rounding; it must not take the friction budget.
    floor = wp.max(wp.float32(1.0e-12), wp.float32(1.0e-5) * wp.max(k00, k11))
    if det > wp.float32(1.0e-12) and wp.min(k00, k11) > floor and det > wp.float32(1.0e-5) * k00 * k11:
        inv_det = wp.float32(1.0) / det
        effective = wp.mat22f(
            k11 * inv_det,
            -k01 * inv_det,
            -k01 * inv_det,
            k00 * inv_det,
        )
    else:
        # The remaining tangent still carries friction on its own.
        if k00 > floor:
            effective[0, 0] = wp.float32(1.0) / k00
        if k11 > floor:
            effective[1, 1] = wp.float32(1.0) / k11
    return contact_patch_project_velocity_update(
        lambda_old, velocity, bias_t, effective, normal_load_sum, friction, friction_dynamic, sor_boost
    )


@wp.func
def _solve_patch_tangent_rows(
    columns: ContactColumnContainer,
    cc: ContactContainer,
    column: wp.int32,
    point: wp.int32,
    active_point_count: wp.int32,
    packed_articulation: wp.int32,
    column_ordinal: wp.int32,
    point_contact: wp.array2d[wp.int32],
    point_column: wp.array2d[wp.int32],
    normal_load: wp.array2d[wp.float32],
    patch_lambda: wp.array2d[wp.vec3],
    velocity: wp.vec2f,
    inverse_mass: wp.vec3,
    use_bias: wp.bool,
    sor_boost: wp.float32,
) -> wp.vec2f:
    """Project the two tangent rows of the friction patch whose points start at ``point``.

    ``inverse_mass`` holds the tangent block ``J M^-1 J^T`` as ``(k00, k01, k11)``.
    Returns the impulse increments along both tangents.
    """
    normal_load_sum = wp.float32(0.0)
    bias_t = wp.vec2f(0.0, 0.0)
    column_points = wp.int32(0)
    column_point = point
    while column_point < active_point_count and point_column[packed_articulation, column_point] == column:
        contact = point_contact[packed_articulation, column_point]
        normal_load_sum += normal_load[packed_articulation, column_point]
        if use_bias:
            bias_t[0] += cc_get_bias_t1(cc, contact)
            bias_t[1] += cc_get_bias_t2(cc, contact)
        column_points += wp.int32(1)
        column_point += wp.int32(1)
    inv_count = wp.float32(1.0) / wp.float32(column_points)
    bias_t *= inv_count
    patch_impulse = patch_lambda[packed_articulation, column_ordinal]
    tangent_update = _patch_tangent_rows_update(
        wp.vec2f(patch_impulse[0], patch_impulse[1]),
        velocity,
        bias_t,
        inverse_mass,
        normal_load_sum,
        contact_get_friction(columns, column),
        contact_get_friction_dynamic(columns, column),
        sor_boost,
    )
    patch_lambda[packed_articulation, column_ordinal] = wp.vec3(
        tangent_update.lambda_new[0], tangent_update.lambda_new[1], patch_impulse[2]
    )
    if not _patch_has_torsion(packed_articulation, point, active_point_count, point_column):
        # A column without a torsion row stores its points' impulses here, others in that row's solve.
        point_lambda = tangent_update.lambda_new * inv_count
        for column_point_offset in range(column_points):
            contact = point_contact[packed_articulation, point + wp.int32(column_point_offset)]
            cc_set_tangent1_lambda(cc, contact, point_lambda[0])
            cc_set_tangent2_lambda(cc, contact, point_lambda[1])
    return tangent_update.delta


@wp.func
def _solve_patch_torsion_row(
    columns: ContactColumnContainer,
    cc: ContactContainer,
    column: wp.int32,
    point: wp.int32,
    active_point_count: wp.int32,
    packed_articulation: wp.int32,
    column_ordinal: wp.int32,
    point_contact: wp.array2d[wp.int32],
    point_column: wp.array2d[wp.int32],
    point_twist: wp.array2d[wp.vec3],
    normal_load: wp.array2d[wp.float32],
    patch_lambda: wp.array2d[wp.vec3],
    velocity: wp.float32,
    inverse_mass: wp.float32,
    use_bias: wp.bool,
) -> wp.float32:
    """Project the torsion row of the friction patch whose points start at ``point``.

    It is bounded by ``mu * sum(N_i |rho_i|)``, the moment the column's point rows could
    carry, and stores the patch impulse on the points. Returns the torsion increment.
    """
    column_points = wp.int32(0)
    load_lever = wp.float32(0.0)
    while (
        point + column_points < active_point_count
        and point_column[packed_articulation, point + column_points] == column
    ):
        load_lever += (
            normal_load[packed_articulation, point + column_points]
            * point_twist[packed_articulation, point + column_points][2]
        )
        column_points += wp.int32(1)
    terms = _patch_torsion_terms(cc, packed_articulation, point, column_points, point_contact, point_twist, use_bias)
    patch_impulse = patch_lambda[packed_articulation, column_ordinal]
    torsion = _patch_torsion_update(
        patch_impulse[2],
        velocity,
        terms[0],
        inverse_mass,
        load_lever,
        contact_get_friction(columns, column),
        contact_get_friction_dynamic(columns, column),
    )
    delta = torsion - patch_impulse[2]
    patch_impulse[2] = torsion
    patch_lambda[packed_articulation, column_ordinal] = patch_impulse
    _store_patch_point_impulses(
        cc, packed_articulation, point, column_points, point_contact, point_twist, patch_impulse, terms[1]
    )
    return delta


@functools.cache
def _make_solve_patch_contact_tile_kernel(
    max_dofs: int, build_rows: bool, shuffle_apply: bool, occupancy_bound: bool = False
):
    packed_width = max_dofs
    module = wp.get_module(
        f"reduced_contact_patch_solve_{max_dofs}_{int(build_rows)}_{int(shuffle_apply)}_{int(occupancy_bound)}_fp32"
    )

    def _solve_patch_contact_tile_kernel(
        columns: ContactColumnContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        cc: ContactContainer,
        iterations: wp.int32,
        use_bias: wp.bool,
        warmstart: wp.bool,
        enabled: wp.array[wp.int32],
        point_count: wp.array[wp.int32],
        point_contact: wp.array2d[wp.int32],
        point_column: wp.array2d[wp.int32],
        row_velocity: wp.array2d[wp.float32],
        page_index: wp.array[wp.int32],
        packed_jacobian: wp.array2d[wp.float32],
        packed_response: wp.array2d[wp.float32],
        patch_lambda: wp.array2d[wp.vec3],
        normal_load: wp.array2d[wp.float32],
        point_twist: wp.array2d[wp.vec3],
        row_body_cache: wp.array2d[wp.int32],
        row_cross_mass_cache: wp.array2d[wp.spatial_vector],
        bodies: BodyContainer,
        max_depth: wp.int32,
        articulation_depth_start: wp.array2d[wp.int32],
        articulation_depth_joint: wp.array[wp.int32],
        joint_parent_lane: wp.array[wp.int32],
        generalized_delta_out: wp.array2d[wp.float32],
        body_delta: wp.array2d[wp.spatial_vector],
    ):
        articulation, lane = wp.tid()
        if enabled[articulation] == wp.int32(0):
            return
        storage_page = wp.min(page_index[0], wp.int32(_CACHED_PAGE_COUNT - 1))
        packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + storage_page
        data = bodies.reduced
        start = data.articulation_start[articulation]
        dof_start_articulation = data.joint_qd_start[start]
        # Articulations share packed rows in disjoint DOF columns. The packed_width-wide window also covers
        # a neighbor's columns, which every product with a Jacobian row must drop.
        dof_count_articulation = data.joint_qd_start[data.articulation_end[articulation]] - dof_start_articulation
        own_dofs = wp.tile_map(
            _dof_lane_mask,
            wp.tile_arange(packed_width, dtype=wp.float32, storage="register"),
            wp.tile_full(packed_width, wp.float32(dof_count_articulation), dtype=wp.float32, storage="register"),
        )
        active_point_count = point_count[packed_articulation]
        generalized_delta = wp.tile_zeros(shape=packed_width, dtype=wp.float32, storage="register")
        # The columns' torsion rows follow all their tangent rows.
        column_total = wp.int32(0)
        for point_offset in range(active_point_count):
            if point_offset == 0 or (
                point_column[packed_articulation, point_offset]
                != point_column[packed_articulation, point_offset - wp.int32(1)]
            ):
                column_total += wp.int32(1)
        torsion_base = active_point_count + wp.int32(2) * column_total

        if warmstart:
            for point_offset in range(active_point_count):
                point = wp.int32(point_offset)
                lambda_n = wp.float32(0.0)
                if lane == wp.int32(0):
                    contact = point_contact[packed_articulation, point]
                    lambda_n = cc_get_normal_lambda(cc, contact)
                packed_row = storage_page * wp.int32(_MAX_ROWS) + point
                response = wp.tile_load(
                    packed_response[packed_row],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                lambda_n = shuffle_lane_float(lambda_n, 0)
                generalized_delta += response * lambda_n

            point = wp.int32(0)
            column_ordinal = wp.int32(0)
            torsion_row = torsion_base
            while point < active_point_count:
                column = point_column[packed_articulation, point]
                has_torsion = _patch_has_torsion(packed_articulation, point, active_point_count, point_column)
                lambda_t = wp.vec3(0.0)
                if lane == wp.int32(0):
                    column_point = point
                    while (
                        column_point < active_point_count and point_column[packed_articulation, column_point] == column
                    ):
                        column_point += wp.int32(1)
                    lambda_t = _patch_warm_impulse(
                        cc, packed_articulation, point, column_point - point, point_contact, point_twist
                    )
                    patch_lambda[packed_articulation, column_ordinal] = lambda_t
                row = active_point_count + wp.int32(2) * column_ordinal
                packed_row = storage_page * wp.int32(_MAX_ROWS) + row
                response1 = wp.tile_load(
                    packed_response[packed_row],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                response2 = wp.tile_load(
                    packed_response[packed_row + wp.int32(1)],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                lambda_t[0] = shuffle_lane_float(lambda_t[0], 0)
                lambda_t[1] = shuffle_lane_float(lambda_t[1], 0)
                lambda_t[2] = shuffle_lane_float(lambda_t[2], 0)
                generalized_delta += response1 * lambda_t[0]
                generalized_delta += response2 * lambda_t[1]
                if has_torsion:
                    response3 = wp.tile_load(
                        packed_response[storage_page * wp.int32(_MAX_ROWS) + torsion_row],
                        shape=packed_width,
                        offset=dof_start_articulation,
                        storage="register",
                    )
                    generalized_delta += response3 * lambda_t[2]
                    torsion_row += wp.int32(1)
                column_ordinal += wp.int32(1)
                while point < active_point_count and point_column[packed_articulation, point] == column:
                    point += wp.int32(1)

        mass_coeff = wp.float32(1.0)
        impulse_coeff = wp.float32(0.0)
        if use_bias:
            _bias_rate, mass_coeff, impulse_coeff = cc_reduced_soft_coefficients(cc, idt)

        # Row body/wrench scratch is dead after construction, so resident pages cache their invariant contact mass there.
        for iteration in range(iterations):
            for point_offset in range(active_point_count):
                point = wp.int32(point_offset)
                if (iteration & wp.int32(1)) != wp.int32(0):
                    point = active_point_count - wp.int32(1) - wp.int32(point_offset)
                packed_row = storage_page * wp.int32(_MAX_ROWS) + point
                jacobian = wp.tile_load(
                    packed_jacobian[packed_row],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                jacobian = jacobian * own_dofs
                response = wp.tile_load(
                    packed_response[packed_row],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                jv = row_velocity[packed_articulation, point] + wp.tile_extract(
                    wp.tile_sum(jacobian * generalized_delta), 0
                )
                inverse_mass = wp.float32(0.0)
                if wp.static(build_rows):
                    if iteration == wp.int32(0):
                        inverse_mass = wp.tile_extract(wp.tile_sum(jacobian * response), 0)
                        if lane == wp.int32(0):
                            row_body_cache[packed_articulation, point] = reinterpret_float_as_int(inverse_mass)
                    elif lane == wp.int32(0):
                        inverse_mass = reinterpret_int_as_float(row_body_cache[packed_articulation, point])
                elif lane == wp.int32(0):
                    inverse_mass = reinterpret_int_as_float(row_body_cache[packed_articulation, point])
                delta_n = wp.float32(0.0)
                if lane == wp.int32(0):
                    normal_update = _solve_patch_normal_row(
                        cc,
                        point_contact[packed_articulation, point],
                        jv,
                        inverse_mass,
                        use_bias,
                        idt,
                        mass_coeff,
                        impulse_coeff,
                        sor_boost,
                    )
                    delta_n = normal_update[0]
                    normal_load[packed_articulation, point] = normal_update[1]
                delta_n = shuffle_lane_float(delta_n, 0)
                generalized_delta += response * delta_n

            point = wp.int32(0)
            column_ordinal = wp.int32(0)
            torsion_row = torsion_base
            while point < active_point_count:
                column = point_column[packed_articulation, point]
                row = active_point_count + wp.int32(2) * column_ordinal
                packed_row = storage_page * wp.int32(_MAX_ROWS) + row
                jacobian1 = wp.tile_load(
                    packed_jacobian[packed_row],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                jacobian1 = jacobian1 * own_dofs
                jacobian2 = wp.tile_load(
                    packed_jacobian[packed_row + wp.int32(1)],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                jacobian2 = jacobian2 * own_dofs
                response1 = wp.tile_load(
                    packed_response[packed_row],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                response2 = wp.tile_load(
                    packed_response[packed_row + wp.int32(1)],
                    shape=packed_width,
                    offset=dof_start_articulation,
                    storage="register",
                )
                jv1 = row_velocity[packed_articulation, row] + wp.tile_extract(
                    wp.tile_sum(jacobian1 * generalized_delta), 0
                )
                jv2 = row_velocity[packed_articulation, row + wp.int32(1)] + wp.tile_extract(
                    wp.tile_sum(jacobian2 * generalized_delta), 0
                )
                k00 = wp.float32(0.0)
                k01 = wp.float32(0.0)
                k11 = wp.float32(0.0)
                if wp.static(build_rows):
                    if iteration == wp.int32(0):
                        k00 = wp.tile_extract(wp.tile_sum(jacobian1 * response1), 0)
                        k01 = wp.tile_extract(wp.tile_sum(jacobian1 * response2), 0)
                        k11 = wp.tile_extract(wp.tile_sum(jacobian2 * response2), 0)
                        if lane == wp.int32(0):
                            row_body_cache[packed_articulation, row] = reinterpret_float_as_int(k00)
                            row_body_cache[packed_articulation, row + wp.int32(1)] = reinterpret_float_as_int(k11)
                            row_cross_mass_cache[packed_articulation, row] = wp.spatial_vector(
                                wp.vec3(k01, 0.0, 0.0), wp.vec3(0.0)
                            )
                    elif lane == wp.int32(0):
                        k00 = reinterpret_int_as_float(row_body_cache[packed_articulation, row])
                        k01 = wp.spatial_top(row_cross_mass_cache[packed_articulation, row])[0]
                        k11 = reinterpret_int_as_float(row_body_cache[packed_articulation, row + wp.int32(1)])
                elif lane == wp.int32(0):
                    k00 = reinterpret_int_as_float(row_body_cache[packed_articulation, row])
                    k01 = wp.spatial_top(row_cross_mass_cache[packed_articulation, row])[0]
                    k11 = reinterpret_int_as_float(row_body_cache[packed_articulation, row + wp.int32(1)])

                delta_t = wp.vec2f(0.0, 0.0)
                if lane == wp.int32(0):
                    delta_t = _solve_patch_tangent_rows(
                        columns,
                        cc,
                        column,
                        point,
                        active_point_count,
                        packed_articulation,
                        column_ordinal,
                        point_contact,
                        point_column,
                        normal_load,
                        patch_lambda,
                        wp.vec2f(jv1, jv2),
                        wp.vec3(k00, k01, k11),
                        use_bias,
                        sor_boost,
                    )
                delta_t[0] = shuffle_lane_float(delta_t[0], 0)
                delta_t[1] = shuffle_lane_float(delta_t[1], 0)
                generalized_delta += response1 * delta_t[0]
                generalized_delta += response2 * delta_t[1]

                # The torsion row about the patch normal, after the tangents, if the column has one.
                if _patch_has_torsion(packed_articulation, point, active_point_count, point_column):
                    packed_torsion_row = storage_page * wp.int32(_MAX_ROWS) + torsion_row
                    jacobian3 = wp.tile_load(
                        packed_jacobian[packed_torsion_row],
                        shape=packed_width,
                        offset=dof_start_articulation,
                        storage="register",
                    )
                    jacobian3 = jacobian3 * own_dofs
                    response3 = wp.tile_load(
                        packed_response[packed_torsion_row],
                        shape=packed_width,
                        offset=dof_start_articulation,
                        storage="register",
                    )
                    jv3 = row_velocity[packed_articulation, torsion_row] + wp.tile_extract(
                        wp.tile_sum(jacobian3 * generalized_delta), 0
                    )
                    k22 = wp.float32(0.0)
                    if wp.static(build_rows):
                        if iteration == wp.int32(0):
                            k22 = wp.tile_extract(wp.tile_sum(jacobian3 * response3), 0)
                            if lane == wp.int32(0):
                                row_body_cache[packed_articulation, torsion_row] = reinterpret_float_as_int(k22)
                        elif lane == wp.int32(0):
                            k22 = reinterpret_int_as_float(row_body_cache[packed_articulation, torsion_row])
                    elif lane == wp.int32(0):
                        k22 = reinterpret_int_as_float(row_body_cache[packed_articulation, torsion_row])
                    delta_tau = wp.float32(0.0)
                    if lane == wp.int32(0):
                        delta_tau = _solve_patch_torsion_row(
                            columns,
                            cc,
                            column,
                            point,
                            active_point_count,
                            packed_articulation,
                            column_ordinal,
                            point_contact,
                            point_column,
                            point_twist,
                            normal_load,
                            patch_lambda,
                            jv3,
                            k22,
                            use_bias,
                        )
                    delta_tau = shuffle_lane_float(delta_tau, 0)
                    generalized_delta += response3 * delta_tau
                    torsion_row += wp.int32(1)
                column_ordinal += wp.int32(1)
                while point < active_point_count and point_column[packed_articulation, point] == column:
                    point += wp.int32(1)

        wp.tile_store(generalized_delta_out[articulation], generalized_delta)
        sync_lanes()

        if wp.static(shuffle_apply):
            previous_delta = wp.spatial_vector()
            for depth in range(max_depth + wp.int32(1)):
                index = articulation_depth_start[articulation, depth] + lane
                depth_end = articulation_depth_start[articulation, depth + wp.int32(1)]
                active = index < depth_end
                joint = wp.int32(-1)
                parent_lane = wp.int32(0)
                if active:
                    joint = articulation_depth_joint[index]
                    parent_lane = joint_parent_lane[joint]
                parent_delta = masked_shuffle_spatial(previous_delta, parent_lane, wp.int32(32), wp.uint32(4294967295))
                child_delta = wp.spatial_vector()
                if active:
                    child_delta = parent_delta
                    for dof in range(data.joint_qd_start[joint], data.joint_qd_start[joint + wp.int32(1)]):
                        local_dof = dof - dof_start_articulation
                        dof_delta = generalized_delta_out[articulation, local_dof]
                        data.joint_qd[dof] += dof_delta
                        child_delta += data.joint_s[dof] * dof_delta
                    child = data.joint_child[joint]
                    slot = child + wp.int32(1)
                    delta_omega = wp.spatial_bottom(child_delta)
                    bodies.angular_velocity[slot] += delta_omega
                    local_com_position = wp.transform_get_translation(data.body_q_com[child])
                    bodies.velocity[slot] += wp.spatial_top(child_delta) + wp.cross(delta_omega, local_com_position)
                previous_delta = child_delta
                sync_lanes()
        else:
            for depth in range(max_depth + wp.int32(1)):
                index = articulation_depth_start[articulation, depth] + lane
                depth_end = articulation_depth_start[articulation, depth + wp.int32(1)]
                while index < depth_end:
                    joint = articulation_depth_joint[index]
                    local_joint = joint - start
                    parent = data.joint_parent[joint]
                    delta = wp.spatial_vector()
                    if parent >= wp.int32(0):
                        delta = body_delta[articulation, data.body_joint[parent] - start]
                    for dof in range(data.joint_qd_start[joint], data.joint_qd_start[joint + wp.int32(1)]):
                        local_dof = dof - dof_start_articulation
                        dof_delta = generalized_delta_out[articulation, local_dof]
                        data.joint_qd[dof] += dof_delta
                        delta += data.joint_s[dof] * dof_delta
                    body_delta[articulation, local_joint] = delta
                    child = data.joint_child[joint]
                    slot = child + wp.int32(1)
                    delta_omega = wp.spatial_bottom(delta)
                    bodies.angular_velocity[slot] += delta_omega
                    local_com_position = wp.transform_get_translation(data.body_q_com[child])
                    bodies.velocity[slot] += wp.spatial_top(delta) + wp.cross(delta_omega, local_com_position)
                    index += wp.int32(_BLOCK_DIM)
                sync_lanes()

    if occupancy_bound:
        return wp.kernel(enable_backward=False, launch_bounds=(32, _PATCH_SOLVE_MIN_BLOCKS_PER_SM), module=module)(
            _solve_patch_contact_tile_kernel
        )
    return wp.kernel(enable_backward=False, module=module)(_solve_patch_contact_tile_kernel)


_SOLVE_GENERALIZED_CONTACT_TILE_OPS = {
    width: _make_solve_generalized_contact_tile_ops(width) for width in range(4, _MAX_DOFS + 1, 4)
}
_SOLVE_GENERALIZED_CONTACT_TILE_KERNELS = {
    width: operations[1] for width, operations in _SOLVE_GENERALIZED_CONTACT_TILE_OPS.items()
}


def _aligned_contact_dof_width(max_dof_count: int) -> int:
    return min(_MAX_DOFS, 4 * ((max_dof_count + 3) // 4))


@wp.kernel(enable_backward=False)
def _apply_generalized_contact_delta_kernel(
    bodies: BodyContainer,
    enabled: wp.array[wp.int32],
    generalized_delta: wp.array2d[wp.float32],
    body_delta: wp.array2d[wp.spatial_vector],
):
    articulation = wp.tid()
    if enabled[articulation] == wp.int32(0):
        return
    data = bodies.reduced
    start = data.articulation_start[articulation]
    end = data.articulation_end[articulation]
    dof_start_articulation = data.joint_qd_start[start]
    for joint in range(start, end):
        local_joint = joint - start
        parent = data.joint_parent[joint]
        delta = wp.spatial_vector()
        if parent >= wp.int32(0):
            delta = body_delta[articulation, data.body_joint[parent] - start]
        for dof in range(data.joint_qd_start[joint], data.joint_qd_start[joint + wp.int32(1)]):
            dof_delta = generalized_delta[articulation, dof - dof_start_articulation]
            data.joint_qd[dof] += dof_delta
            delta += data.joint_s[dof] * dof_delta
        body_delta[articulation, local_joint] = delta
        child = data.joint_child[joint]
        slot = child + wp.int32(1)
        delta_omega = wp.spatial_bottom(delta)
        bodies.angular_velocity[slot] += delta_omega
        local_com_position = wp.transform_get_translation(data.body_q_com[child])
        bodies.velocity[slot] += wp.spatial_top(delta) + wp.cross(delta_omega, local_com_position)


class ReducedContactBlockSystem:
    """Graph-stable generalized contact blocks with selectively colored fallback."""

    def __init__(
        self,
        model: Model,
        *,
        articulation_depth_start: wp.array2d[wp.int32],
        articulation_depth_joint: wp.array[wp.int32],
        joint_parent_lane: wp.array[wp.int32],
        row_tile_width: int,
        max_depth: int,
        use_depth_warp: bool,
        use_patch_rows: bool = False,
        external_rigid_rows: bool = False,
    ):
        self.device = model.device
        #: Per model body, the fused substep that solves its contacts, see
        #: :func:`_external_rigid_owners`; ``None`` without such a substep.
        self.external_owner = None
        #: Whether the tree that solves a free body's contacts is chosen per step on the device.
        self.dynamic_external_owner = False
        #: Whether fallback sweeps end by applying the deferred wrenches with the articulated-body
        #: recurrences. A fused substep applies them itself, see ``link_response``.
        self.flush_fallback = True
        #: Per articulation, nonzero in steps in which a column between trees touches it.
        self.cross_tree = wp.zeros(max(1, int(model.articulation_count)), dtype=wp.int32, device=self.device)
        #: Nonzero while the fallback runs share one color.
        self.fallback_single_color = wp.zeros(1, dtype=wp.int32, device=self.device)
        #: Whether the fused substep solves rows between two links of one tree.
        self.internal_rows = False
        self._external_rigid_rows = external_rigid_rows
        self.articulation_depth_start = articulation_depth_start
        self.articulation_depth_joint = articulation_depth_joint
        self.joint_parent_lane = joint_parent_lane
        self.row_tile_width = int(row_tile_width)
        self.max_depth = int(max_depth)
        self.fuse_apply = bool(self.device.is_cuda)
        #: Called as ``row_projector(system, bodies, cc, prepare)`` after a page's rows are
        #: built, to project them onto constraints the rows leave out, such as the loop joints
        #: of a reduced tree; ``None`` keeps the rows as built.
        self.row_projector = None
        self._skip_fallback_coloring = False
        self._schedule_already_grouped = False
        self._body_pair_grouping = False
        articulation_count = max(1, int(model.articulation_count))
        articulation_start = model.articulation_start.numpy()
        articulation_end = model.articulation_end.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        max_dof_count = max(
            1,
            *(
                int(joint_qd_start[int(articulation_end[articulation])])
                - int(joint_qd_start[int(articulation_start[articulation])])
                for articulation in range(int(model.articulation_count))
            ),
        )
        self.contact_dof_width = _aligned_contact_dof_width(max_dof_count)
        self.articulation_count = int(model.articulation_count)
        self.joint_dof_count = int(model.joint_dof_count)
        sm_count = max(1, int(getattr(self.device, "sm_count", 1)))
        self.patch_rows = self.device.is_cuda and bool(use_patch_rows)
        # The fused substep also solves patch rows between two links; the patch tile does not.
        self.packed_internal_contacts = not self.patch_rows or self._external_rigid_rows
        if self._external_rigid_rows:
            census = _external_rigid_owners(model, self.packed_internal_contacts)
            if census is not None:
                self.external_owner, self.internal_rows = census
            else:
                # Several trees may reach one free body, or each other: which tree a free body
                # joins is then decided in every step, see build_schedule.
                free_bodies, self.internal_rows = _free_bodies_may_touch_trees(model)
                if free_bodies:
                    self.dynamic_external_owner = True
                    body_slots = int(model.body_count) + 1
                    self._external_owner_crowded = wp.zeros(body_slots, dtype=wp.int32, device=self.device)
        (
            self._fallback_impossible_partitioned,
            self._fallback_impossible_rigid_only,
            self._shape_schedule_already_grouped,
            self._body_schedule_already_grouped,
            self.free_rigid_pairs_possible,
        ) = _fallback_impossible_from_model_pairs(model, self.external_owner)
        if self.patch_rows:
            occupancy_bound = self.articulation_count >= _PATCH_SOLVE_MIN_BLOCKS_PER_SM * sm_count
            self.solve_kernel = {
                build_rows: _make_solve_patch_contact_tile_kernel(
                    self.contact_dof_width, build_rows, use_depth_warp, occupancy_bound
                )
                for build_rows in (False, True)
            }
        else:
            self.solve_kernel = _SOLVE_GENERALIZED_CONTACT_TILE_KERNELS[self.contact_dof_width]
        self.build_rows_kernel = _get_build_packed_rows_kernel(self.patch_rows)
        self.build_patch_rows_warp_kernel = (
            _make_build_packed_patch_rows_warp_kernel() if self.patch_rows and use_depth_warp else None
        )
        self.transpose_kernel = _transpose_generalized_contact_response_kernel
        # Dense-backend row builder, see DenseTreeOperator.build_contact_rows.
        self.dense_rows = None
        self.requires_impulse_response = not (
            self._fallback_impossible_partitioned
            and self._fallback_impossible_rigid_only
            and max_dof_count <= _MAX_DOFS
        )
        max_body_count = max(
            1,
            *(
                int(articulation_end[articulation] - articulation_start[articulation])
                for articulation in range(int(model.articulation_count))
            ),
        )
        if self.patch_rows:
            self.gather_kernel = _gather_reduced_contact_patch_blocks_packed_kernel
            self.gather_tile_width = _PACKED_GATHER_TILE_WIDTH
        elif self.articulation_count >= 8 * sm_count:
            self.gather_kernel = _gather_reduced_contact_blocks_packed_kernel
            self.gather_tile_width = _PACKED_GATHER_TILE_WIDTH
        else:
            self.gather_kernel = _gather_reduced_contact_blocks_kernel
            self.gather_tile_width = _POINTS_PER_PAGE
        self.body_count = int(model.body_count) + 1
        self.cross_mobility: wp.array[wp.vec3] | None = None
        self.schedule_capacity = 0
        self.schedule_world_count = 0
        self.fallback_worker_count = 1
        self.fallback_world_block_dim = 32
        self._solve_fallback_by_world = False
        self.schedule_keys: wp.array[wp.int64] | None = None
        self.schedule_columns: wp.array[wp.int32] | None = None
        self.schedule_section_end: wp.array[wp.int32] | None = None
        self.classic_column_count: wp.array[wp.int32] | None = None
        self.reduced_column_count: wp.array[wp.int32] | None = None
        self.reorder_data: wp.array2d[wp.float32] | None = None
        self.reorder_pair_source: wp.array[wp.int32] | None = None
        self.fallback_count: wp.array[wp.int32] | None = None
        self.fallback_column: wp.array[wp.int32] | None = None
        self.fallback_key: wp.array[wp.int64] | None = None
        self.fallback_run_head: wp.array[wp.int32] | None = None
        self.fallback_run_index: wp.array[wp.int32] | None = None
        self.fallback_run_count: wp.array[wp.int32] | None = None
        self.fallback_run_start: wp.array[wp.int32] | None = None
        self.packed_previous_row_body_pair: wp.array[wp.int32] | None = None
        self.fallback_element: wp.array[ElementInteractionData] | None = None
        self.fallback_partitioner: IncrementalContactPartitioner | None = None
        self.packed_jacobian: wp.array2d[wp.float32] | None = None
        self.packed_response: wp.array2d[wp.float32] | None = None
        self.packed_previous_row_body: wp.array[wp.int32] | None = None
        self.enabled = wp.zeros(articulation_count, dtype=wp.int32, device=self.device)
        self.total_point_count = wp.zeros(articulation_count, dtype=wp.int32, device=self.device)
        self.max_page_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.multi_page_active = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.overflow_page_active = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.transpose_active = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.page_cursor = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.page_index = wp.zeros(1, dtype=wp.int32, device=self.device)
        packed_articulation_count = articulation_count * _CACHED_PAGE_COUNT
        self.point_count = wp.zeros(packed_articulation_count, dtype=wp.int32, device=self.device)
        self.row_count = wp.zeros(packed_articulation_count, dtype=wp.int32, device=self.device)
        self.point_contact = wp.zeros((packed_articulation_count, _POINTS_PER_PAGE), dtype=wp.int32, device=self.device)
        self.point_column = wp.zeros_like(self.point_contact)
        self.point0 = wp.zeros((packed_articulation_count, _POINTS_PER_PAGE), dtype=wp.vec3, device=self.device)
        self.point1 = wp.zeros_like(self.point0)
        self.normal = wp.zeros_like(self.point0)
        self.tangent0 = wp.zeros_like(self.point0)
        self.row_body = wp.zeros((packed_articulation_count, _MAX_ROWS), dtype=wp.int32, device=self.device)
        self.row_body_pair = wp.full_like(self.row_body, value=-1)
        self.patch_lambda = wp.zeros((packed_articulation_count, _POINTS_PER_PAGE), dtype=wp.vec3, device=self.device)
        #: Each patch point's twist ``(t0 . v, t1 . v, |rho|)`` about its column's centroid, see :func:`_patch_twists`.
        self.point_twist = wp.zeros_like(self.point0)
        self.normal_load = wp.zeros((packed_articulation_count, _POINTS_PER_PAGE), dtype=wp.float32, device=self.device)
        #: Products between the rows of each point, kept from a chunk's first visit in a solve.
        self.point_coupling = wp.zeros_like(self.point0)
        self.row_wrench = wp.zeros((packed_articulation_count, _MAX_ROWS), dtype=wp.spatial_vector, device=self.device)
        self.row_wrench_pair = wp.zeros_like(self.row_wrench)
        self.row_velocity = wp.zeros((packed_articulation_count, _MAX_ROWS), dtype=wp.float32, device=self.device)
        self.deferred_active = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.generalized_delta = wp.zeros(
            (articulation_count, self.contact_dof_width), dtype=wp.float32, device=self.device
        )
        self.aba_joint_work = wp.zeros((int(model.joint_dof_count), _MAX_ROWS), dtype=wp.float32, device=self.device)
        self.aba_body_response = wp.zeros(
            (int(model.joint_count), _MAX_ROWS), dtype=wp.spatial_vector, device=self.device
        )
        self.generalized_body_delta = wp.zeros(
            (articulation_count, max_body_count), dtype=wp.spatial_vector, device=self.device
        )

    def configure_schedule(
        self, capacity: int, world_count: int, *, body_pair_grouping: bool, contact_capacity: int | None = None
    ) -> None:
        """Allocate the fixed schedule and bounded two-page contact cache."""
        capacity = max(1, int(capacity))
        world_count = max(1, int(world_count))
        body_pair_grouping = bool(body_pair_grouping)
        if self.schedule_keys is not None:
            if capacity != self.schedule_capacity or world_count != self.schedule_world_count:
                raise RuntimeError("Reduced contact schedule cannot be resized after binding")
            if body_pair_grouping != self._body_pair_grouping:
                raise RuntimeError("Reduced contact ordering cannot be changed after binding")
            return
        self.cross_mobility = wp.zeros(
            contact_capacity if contact_capacity is not None else capacity, dtype=wp.vec3, device=self.device
        )
        self.schedule_capacity = capacity
        self.schedule_world_count = world_count
        self._body_pair_grouping = body_pair_grouping
        # Articulations share row slots but occupy disjoint global-DOF columns,
        # avoiding padding every row to the widest articulation.
        packed_row_capacity = _CACHED_PAGE_COUNT * _MAX_ROWS
        self.packed_jacobian = wp.zeros(
            (packed_row_capacity, self.joint_dof_count), dtype=wp.float32, device=self.device
        )
        self.packed_response = wp.zeros_like(self.packed_jacobian)
        cache_row_capacity = self.articulation_count * _CACHED_PAGE_COUNT * _MAX_ROWS
        self.packed_previous_row_body = wp.full(cache_row_capacity, value=-1, dtype=wp.int32, device=self.device)
        self.packed_previous_row_body_pair = wp.full_like(self.packed_previous_row_body, value=-1)
        worker_blocks = max(1, int(getattr(self.device, "sm_count", 1)))
        self.fallback_worker_count = min(capacity, worker_blocks * _FALLBACK_BLOCK_DIM)
        self.fallback_world_block_dim = _fallback_world_block_dim(world_count, worker_blocks)
        self._solve_fallback_by_world = world_count >= worker_blocks
        self.schedule_keys = wp.empty(2 * capacity, dtype=wp.int64, device=self.device)
        self.schedule_columns = wp.empty(2 * capacity, dtype=wp.int32, device=self.device)
        # A captured graph sorts only the smallest prefix that holds the active columns.
        self.schedule_prefix_flags = wp.zeros(active_prefix_sort_levels(capacity), dtype=wp.int32, device=self.device)
        self.schedule_section_end = wp.zeros(self.articulation_count + world_count, dtype=wp.int32, device=self.device)
        #: Columns of the current schedule that cross between articulations or reach unowned bodies.
        self.cross_column_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.classic_column_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.reduced_column_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.reorder_data = wp.empty((CONTACT_DWORDS, capacity), dtype=wp.float32, device=self.device)
        self.reorder_pair_source = wp.empty(capacity, dtype=wp.int32, device=self.device)
        self.fallback_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        # Radix-sort buffers need twice the capacity.
        self.fallback_key = wp.empty(2 * capacity, dtype=wp.int64, device=self.device)
        self.fallback_column = wp.empty(2 * capacity, dtype=wp.int32, device=self.device)
        self.fallback_run_head = wp.zeros(capacity, dtype=wp.int32, device=self.device)
        self.fallback_run_index = wp.empty(capacity, dtype=wp.int32, device=self.device)
        self.fallback_run_count = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.fallback_run_start = wp.zeros(capacity + 1, dtype=wp.int32, device=self.device)
        self.fallback_element = wp.empty(capacity, dtype=ElementInteractionData, device=self.device)
        self.fallback_partitioner = IncrementalContactPartitioner(
            max_num_interactions=capacity,
            max_num_nodes=self.body_count,
            device=self.device,
            seed=0,
            max_colored_partitions=_FALLBACK_MAX_COLORED_PARTITIONS,
            enable_warm_start=True,
        )
        self.fallback_partitioner.set_symmetric_sweep(True)

    def _schedule_sort_flags(self) -> wp.array[wp.int32] | None:
        """Return the prefix-sort flags inside a captured graph, where the branch costs no readback."""
        return self.schedule_prefix_flags if self.device.is_cuda and self.device.is_capturing else None

    def build_schedule(
        self,
        columns: ContactColumnContainer,
        bodies: BodyContainer,
        pair_source: wp.array[wp.int32],
        num_columns: wp.array[wp.int32],
        num_active_constraints: wp.array[wp.int32],
        contact_offset: int,
        *,
        partition_ownership: bool,
        free_rigid_classic: bool = False,
    ) -> None:
        """Partition classic/reduced ownership, then build reduced contact runs.

        ``free_rigid_classic`` leaves rigid contacts without an articulated endpoint
        to the regular solver as well.
        """
        if self.schedule_keys is None or self.schedule_columns is None or self.schedule_section_end is None:
            raise RuntimeError("Reduced contact schedule has not been configured")
        assert self.classic_column_count is not None
        assert self.reduced_column_count is not None
        assert self.reorder_data is not None
        assert self.reorder_pair_source is not None

        self._skip_fallback_coloring = (
            self._fallback_impossible_partitioned if partition_ownership else self._fallback_impossible_rigid_only
        )
        self._schedule_already_grouped = (
            self._body_schedule_already_grouped if self._body_pair_grouping else self._shape_schedule_already_grouped
        )
        # Every kernel below reads and writes entries below its count, or fills a tail behind
        # it that only the sort of the same call reads. A captured graph picks the size class
        # per step; small buffers are not worth the branch.
        dispatched = (
            self.device.is_cuda and self.device.is_capturing and self.schedule_capacity >= ACTIVE_DISPATCH_MIN_ITEMS
        )

        def over_active(count: wp.array[wp.int32], body) -> None:
            if dispatched:
                dispatch_active_prefix(count, self.schedule_capacity, self.schedule_prefix_flags, body)
            else:
                body(self.schedule_capacity)

        def sort(keys, values, count, dim: int, end_bit: int | None) -> None:
            if dispatched:
                # The kernel before wrote the sentinel behind the keys in use.
                radix_sort_active_prefix(keys, values, count, self.schedule_prefix_flags, end_bit, prefix=dim)
            else:
                sort_variable_length_int64(
                    keys, values, count, end_bit=end_bit, prefix_flags=self._schedule_sort_flags(), tail_masked=True
                )

        def assign(dim: int) -> None:
            """Split the columns by solver and give each of the robots' columns its run."""
            if self.dynamic_external_owner:
                lowest = bodies.reduced.external_lowest
                highest = bodies.reduced.external_highest
                wp.launch(
                    _reset_external_owner_kernel, dim=lowest.shape[0], outputs=[lowest, highest], device=self.device
                )
                wp.launch(
                    _mark_external_owner_kernel,
                    dim=dim,
                    inputs=[columns, bodies, num_columns],
                    outputs=[lowest, highest],
                    device=self.device,
                )
                wp.launch(
                    _mark_third_external_owner_kernel,
                    dim=dim,
                    inputs=[columns, bodies, num_columns, lowest, highest],
                    outputs=[self._external_owner_crowded],
                    device=self.device,
                )
                wp.launch(
                    _resolve_external_owner_kernel,
                    dim=lowest.shape[0],
                    inputs=[lowest, highest, self._external_owner_crowded],
                    outputs=[bodies.reduced.external_owner],
                    device=self.device,
                )
            if partition_ownership:
                wp.launch(
                    _clear_contact_ownership_counts_kernel,
                    dim=1,
                    outputs=[self.classic_column_count, self.reduced_column_count],
                    device=self.device,
                )
                wp.launch(
                    _classify_contact_ownership_kernel,
                    dim=dim,
                    inputs=[
                        columns,
                        bodies,
                        wp.bool(free_rigid_classic),
                        num_columns,
                    ],
                    outputs=[
                        self.schedule_keys,
                        self.schedule_columns,
                        self.classic_column_count,
                        self.reduced_column_count,
                        pair_source,
                        self.reorder_data,
                        self.reorder_pair_source,
                    ],
                    device=self.device,
                )
                # The classify kernel wrote the sentinel to every inactive key. Keys are an
                # ownership bit: one radix pass sorts it and keeps the sentinel last.
                sort(self.schedule_keys, self.schedule_columns, num_columns, dim, 2)
                wp.launch(
                    _reorder_contact_columns_kernel,
                    dim=dim,
                    inputs=[self.reorder_data, self.reorder_pair_source, num_columns, self.schedule_columns],
                    outputs=[columns.data, pair_source],
                    device=self.device,
                )
                wp.launch(
                    _set_regular_constraint_count_kernel,
                    dim=1,
                    inputs=[wp.int32(contact_offset), self.classic_column_count],
                    outputs=[num_active_constraints],
                    device=self.device,
                )
            else:
                wp.launch(
                    _set_rigid_only_ownership_kernel,
                    dim=1,
                    inputs=[num_columns, wp.int32(contact_offset)],
                    outputs=[self.classic_column_count, self.reduced_column_count, num_active_constraints],
                    device=self.device,
                )

            wp.launch(
                _clear_contact_schedule_counts_kernel,
                dim=self.schedule_section_end.shape[0],
                inputs=[self.schedule_section_end],
                device=self.device,
            )
            if self._schedule_already_grouped:
                wp.launch(
                    _classify_grouped_reduced_contact_columns_kernel,
                    dim=dim,
                    inputs=[
                        columns,
                        bodies,
                        num_columns,
                        self.classic_column_count,
                        wp.bool(self.packed_internal_contacts),
                    ],
                    outputs=[self.schedule_columns, self.schedule_section_end],
                    device=self.device,
                )
            else:
                wp.launch(
                    _classify_reduced_contact_columns_kernel,
                    dim=dim,
                    inputs=[
                        columns,
                        bodies,
                        num_columns,
                        self.classic_column_count,
                        wp.int32(self.articulation_count),
                        wp.bool(self.packed_internal_contacts),
                    ],
                    outputs=[self.schedule_keys, self.schedule_columns, self.schedule_section_end],
                    device=self.device,
                )
                # The classify kernel wrote the sentinel to every inactive key. Keys are a
                # section index: sort only the bits they use, and one more for the sentinel.
                sections = self.articulation_count + self.schedule_world_count
                sort(self.schedule_keys, self.schedule_columns, num_columns, dim, sections.bit_length() + 1)

        over_active(num_columns, assign)
        wp.utils.array_scan(self.schedule_section_end, self.schedule_section_end, inclusive=True)
        wp.launch(
            _count_cross_columns_kernel,
            dim=1,
            inputs=[self.schedule_section_end, wp.int32(self.articulation_count)],
            outputs=[self.cross_column_count],
            device=self.device,
        )
        self.cross_tree.zero_()

        def mark_cross_trees() -> None:
            def mark(dim: int) -> None:
                wp.launch(
                    _mark_cross_trees_kernel,
                    dim=(dim, 2),
                    inputs=[
                        columns,
                        bodies,
                        self.reduced_column_count,
                        wp.int32(self.articulation_count),
                        self.schedule_section_end,
                        self.schedule_columns,
                    ],
                    outputs=[self.cross_tree],
                    device=self.device,
                )

            over_active(self.cross_column_count, mark)

        # Once per step, and only in steps that have such columns.
        wp.capture_if(self.cross_column_count, on_true=mark_cross_trees)
        assert self.fallback_count is not None
        assert self.fallback_column is not None
        assert self.fallback_element is not None
        if self._skip_fallback_coloring or self._solve_fallback_by_world:
            self.fallback_count.zero_()
            return
        # Color one element per node pair: an articulation is one node, so per-column
        # elements would need a color for every column it touches. ``cross_column_count``
        # counts the columns no articulation owns, unless the schedule came grouped.
        fallback_columns = num_columns if self._schedule_already_grouped else self.cross_column_count

        def key(dim: int) -> None:
            wp.launch(
                _key_fallback_contact_columns_kernel,
                dim=dim,
                inputs=[
                    columns,
                    bodies,
                    self.reduced_column_count,
                    wp.int32(self.articulation_count),
                    self.schedule_section_end,
                    self.schedule_columns,
                ],
                outputs=[self.fallback_count, self.fallback_key, self.fallback_column],
                device=self.device,
            )
            # Keys are two node indices, the higher one above bit 32.
            sort(
                self.fallback_key,
                self.fallback_column,
                self.fallback_count,
                dim,
                32 + self.body_count.bit_length() + 1,
            )
            wp.launch(
                _mark_fallback_runs_kernel,
                dim=dim,
                inputs=[self.fallback_count, self.fallback_key],
                outputs=[self.fallback_run_head],
                device=self.device,
            )

        over_active(fallback_columns, key)
        # The heads behind the launched ones are stale; so are their sums, which nothing reads.
        wp.utils.array_scan(self.fallback_run_head, self.fallback_run_index, inclusive=True)

        def compact(dim: int) -> None:
            wp.launch(
                _compact_fallback_runs_kernel,
                dim=dim,
                inputs=[
                    columns,
                    bodies,
                    self.fallback_count,
                    self.fallback_key,
                    self.fallback_column,
                    self.fallback_run_index,
                ],
                outputs=[self.fallback_run_count, self.fallback_run_start, self.fallback_element],
                device=self.device,
            )

        over_active(fallback_columns, compact)
        self._build_fallback_coloring()

    def _build_fallback_coloring(self) -> None:
        assert self.fallback_partitioner is not None
        assert self.fallback_element is not None
        assert self.fallback_count is not None
        self.fallback_partitioner.reset(self.fallback_element, self.fallback_run_count)
        self.fallback_partitioner.build_csr()
        wp.launch(
            _single_color_kernel,
            dim=1,
            inputs=[self.fallback_partitioner.num_colors],
            outputs=[self.fallback_single_color],
            device=self.device,
        )

    def solve_fallback(
        self,
        columns: ContactColumnContainer,
        bodies: BodyContainer,
        idt: wp.float32,
        sor_boost: float,
        cc: ContactContainer,
        contacts: ContactViews,
        iterations: int,
        *,
        use_bias: bool,
        prepare: bool,
        relax_iterations: int | None = None,
    ) -> None:
        """Solve only conflicting fallback contacts with deterministic coloring.

        With ``relax_iterations`` the links' wrenches are recorded as the biased ones after
        the sweeps, and that many sweeps without bias follow.
        """
        if self._skip_fallback_coloring:
            return
        assert self.fallback_count is not None
        self._solve_fallback_coloring(
            columns=columns,
            bodies=bodies,
            idt=idt,
            sor_boost=sor_boost,
            cc=cc,
            contacts=contacts,
            iterations=iterations,
            use_bias=use_bias,
            prepare=prepare,
            relax_iterations=relax_iterations,
        )

    def _solve_fallback_coloring(
        self,
        *,
        columns: ContactColumnContainer,
        bodies: BodyContainer,
        idt: wp.float32,
        sor_boost: float,
        cc: ContactContainer,
        contacts: ContactViews,
        iterations: int,
        use_bias: bool,
        prepare: bool,
        relax_iterations: int | None,
    ) -> None:
        assert self.fallback_partitioner is not None
        assert self.fallback_column is not None
        partitioner = self.fallback_partitioner

        def flush() -> None:
            # With link responses the wrenches stay collected for the fused relax kernel.
            if self.flush_fallback:
                wp.launch(
                    _flush_fallback_contacts_kernel, dim=self.articulation_count, inputs=[bodies], device=self.device
                )

        def sweep(phase: int, use_bias: bool = use_bias) -> None:
            partitioner.begin_sweep()
            if self._solve_fallback_by_world:
                assert self.schedule_section_end is not None
                assert self.schedule_columns is not None
                wp.launch(
                    _solve_fallback_contact_world_kernel,
                    dim=self.schedule_world_count,
                    block_dim=self.fallback_world_block_dim,
                    inputs=[
                        columns,
                        bodies,
                        idt,
                        wp.float32(sor_boost),
                        cc,
                        contacts,
                        self.cross_mobility,
                        wp.int32(self.articulation_count),
                        self.schedule_section_end,
                        self.schedule_columns,
                        partitioner.sweep_direction,
                        wp.int32(phase),
                        wp.bool(use_bias),
                    ],
                    device=self.device,
                )
                flush()
                return

            def solve_color() -> None:
                wp.launch(
                    _solve_fallback_contact_color_kernel,
                    dim=self.fallback_worker_count,
                    block_dim=_FALLBACK_BLOCK_DIM,
                    inputs=[
                        columns,
                        bodies,
                        idt,
                        wp.float32(sor_boost),
                        cc,
                        contacts,
                        self.cross_mobility,
                        self.fallback_column,
                        self.fallback_run_start,
                        partitioner.element_ids_by_color,
                        partitioner.color_starts,
                        partitioner.num_colors,
                        partitioner.color_cursor,
                        partitioner.sweep_direction,
                        wp.int32(_FALLBACK_MAX_COLORED_PARTITIONS),
                        wp.int32(self.fallback_worker_count),
                        wp.int32(phase),
                        wp.bool(use_bias),
                    ],
                    device=self.device,
                )

            wp.capture_while(partitioner.color_cursor, solve_color)
            flush()

        def stepped() -> None:
            if prepare:
                sweep(0)
            for _ in range(iterations):
                sweep(1)
            if relax_iterations is not None:
                # Sweeps leave the wrenches of the links outside these columns as they were.
                wp.copy(bodies.reduced.biased_wrench, bodies.reduced.deferred_wrench)
                for _ in range(relax_iterations):
                    sweep(1, use_bias=False)

        def fused() -> None:
            wp.launch(
                _solve_fallback_single_color_kernel,
                dim=self.fallback_worker_count,
                block_dim=32,
                inputs=[
                    columns,
                    bodies,
                    idt,
                    wp.float32(sor_boost),
                    cc,
                    contacts,
                    self.cross_mobility,
                    self.fallback_column,
                    self.fallback_run_start,
                    partitioner.element_ids_by_color,
                    partitioner.color_starts,
                    wp.int32(self.fallback_worker_count),
                    wp.bool(prepare),
                    wp.int32(iterations),
                    wp.bool(use_bias),
                    wp.int32(-1 if relax_iterations is None else relax_iterations),
                ],
                device=self.device,
            )

        if self.flush_fallback or self._solve_fallback_by_world:
            stepped()
        else:
            # With link responses nothing is flushed between sweeps: one color, the usual
            # case of a few touching trees, needs one launch instead of one per sweep.
            wp.capture_if(self.fallback_single_color, on_true=fused, on_false=stepped)

    def solve(
        self,
        columns: ContactColumnContainer,
        bodies: BodyContainer,
        idt: wp.float32,
        sor_boost: float,
        cc: ContactContainer,
        contacts: ContactViews,
        iterations: int,
        *,
        use_bias: bool,
        prepare: bool,
    ) -> None:
        if prepare:
            self.deferred_active.zero_()
            self.max_page_count.zero_()
            self.multi_page_active.zero_()
            self.overflow_page_active.zero_()
            self.transpose_active.zero_()
            wp.launch(
                _count_reduced_contact_pages_kernel,
                dim=self.articulation_count,
                inputs=[
                    self.schedule_section_end,
                    self.schedule_columns,
                    columns,
                    bodies,
                ],
                outputs=[
                    self.enabled,
                    self.total_point_count,
                    self.max_page_count,
                    self.multi_page_active,
                    self.overflow_page_active,
                    self.transpose_active,
                    self.deferred_active,
                ],
                device=self.device,
            )

        def solve_resident_page(*, gathered: bool = False, build_rows: bool = True) -> None:
            assert self.packed_jacobian is not None
            assert self.packed_response is not None
            assert self.packed_previous_row_body is not None
            assert self.packed_previous_row_body_pair is not None
            # Cached point rows are consumed immediately, so refresh them in the solve block.
            fused_point_refresh = not prepare and not gathered and not self.patch_rows
            if not gathered and not fused_point_refresh:
                finalize_kernel = (
                    _finalize_reduced_contact_patch_rows_kernel
                    if self.patch_rows
                    else _finalize_reduced_contact_rows_kernel
                )
                wp.launch(
                    finalize_kernel,
                    dim=(self.articulation_count, _POINTS_PER_PAGE),
                    block_dim=_BLOCK_DIM,
                    inputs=[
                        columns,
                        bodies,
                        self.enabled,
                        self.point_count,
                        self.page_index,
                        self.point_column,
                        self.point0,
                        self.point1,
                        self.normal,
                        self.tangent0,
                    ],
                    outputs=[self.row_velocity],
                    device=self.device,
                )
            if build_rows and (self.dense_rows is None or self.dense_rows.has_fallback):
                rows_enabled = self.enabled
                if self.dense_rows is not None:
                    # Articulated-body rows serve only the trees the dense backend cannot hold.
                    rows_enabled = self.dense_rows.fallback_enabled(self.enabled)
                if self.build_patch_rows_warp_kernel is not None:
                    wp.launch(
                        self.build_patch_rows_warp_kernel,
                        dim=(self.articulation_count, _MAX_ROWS * self.row_tile_width),
                        block_dim=128,
                        inputs=[
                            bodies,
                            rows_enabled,
                            self.row_count,
                            self.row_body,
                            self.row_wrench,
                            self.max_page_count,
                            self.page_index,
                            wp.bool(prepare),
                            wp.int32(self.max_depth),
                            wp.int32(self.row_tile_width),
                            self.articulation_depth_start,
                            self.articulation_depth_joint,
                            self.joint_parent_lane,
                            self.packed_previous_row_body,
                        ],
                        outputs=[self.packed_jacobian, self.packed_response, self.aba_joint_work],
                        device=self.device,
                    )
                else:
                    wp.launch(
                        self.build_rows_kernel,
                        dim=(self.articulation_count, _MAX_ROWS),
                        block_dim=48,
                        inputs=[
                            bodies,
                            rows_enabled,
                            self.point_count,
                            self.row_count,
                            self.row_body,
                            self.row_wrench,
                            self.row_body_pair,
                            self.row_wrench_pair,
                            self.point_contact,
                            cc,
                            self.max_page_count,
                            self.page_index,
                            wp.bool(prepare),
                            self.packed_previous_row_body,
                            self.packed_previous_row_body_pair,
                        ],
                        outputs=[
                            self.packed_jacobian,
                            self.packed_response,
                            self.aba_joint_work,
                            self.aba_body_response,
                        ],
                        device=self.device,
                    )

                def transpose_response() -> None:
                    wp.launch_tiled(
                        self.transpose_kernel,
                        dim=[self.articulation_count * _RESPONSE_TILES_PER_ARTICULATION],
                        block_dim=_RESPONSE_TILE,
                        inputs=[
                            bodies,
                            rows_enabled,
                            self.point_count,
                            self.row_count,
                            self.page_index,
                            self.max_page_count,
                            wp.bool(prepare),
                            self.aba_joint_work,
                        ],
                        outputs=[self.packed_response],
                        device=self.device,
                    )

                wp.capture_if(self.transpose_active, on_true=transpose_response)
            if build_rows and self.dense_rows is not None:
                # Dense trees overwrite the articulated-body rows of a mixed fleet.
                self.dense_rows.build_contact_rows(self, bodies, cc, prepare)
            if build_rows and self.row_projector is not None:
                self.row_projector(self, bodies, cc, prepare)
            if self.patch_rows:
                wp.launch_tiled(
                    self.solve_kernel[build_rows],
                    dim=[self.articulation_count],
                    inputs=[
                        columns,
                        idt,
                        wp.float32(sor_boost),
                        cc,
                        wp.int32(iterations),
                        wp.bool(use_bias),
                        wp.bool(prepare and use_bias),
                        self.enabled,
                        self.point_count,
                        self.point_contact,
                        self.point_column,
                        self.row_velocity,
                        self.page_index,
                        self.packed_jacobian,
                        self.packed_response,
                        self.patch_lambda,
                        self.normal_load,
                        self.point_twist,
                        self.row_body,
                        self.row_wrench,
                        bodies,
                        wp.int32(self.max_depth),
                        self.articulation_depth_start,
                        self.articulation_depth_joint,
                        self.joint_parent_lane,
                    ],
                    outputs=[self.generalized_delta, self.generalized_body_delta],
                    block_dim=_BLOCK_DIM,
                    device=self.device,
                )
            else:
                wp.launch_tiled(
                    self.solve_kernel,
                    dim=[self.articulation_count],
                    inputs=[
                        columns,
                        idt,
                        wp.float32(sor_boost),
                        cc,
                        wp.int32(iterations),
                        wp.bool(use_bias),
                        wp.bool(prepare and use_bias),
                        self.enabled,
                        self.point_count,
                        self.point_contact,
                        self.point_column,
                        self.point0,
                        self.point1,
                        self.normal,
                        self.tangent0,
                        self.row_velocity,
                        self.page_index,
                        self.packed_jacobian,
                        self.packed_response,
                        bodies,
                        wp.bool(fused_point_refresh),
                        wp.bool(self.fuse_apply),
                        wp.int32(self.max_depth),
                        self.articulation_depth_start,
                        self.articulation_depth_joint,
                    ],
                    outputs=[self.generalized_delta, self.generalized_body_delta],
                    block_dim=_BLOCK_DIM,
                    device=self.device,
                )
            if not self.fuse_apply:
                wp.launch(
                    _apply_generalized_contact_delta_kernel,
                    dim=self.articulation_count,
                    inputs=[
                        bodies,
                        self.enabled,
                        self.generalized_delta,
                    ],
                    outputs=[self.generalized_body_delta],
                    device=self.device,
                )

        def run_page_loop(*, gather: bool, build_rows: bool) -> None:
            wp.launch(
                _reset_reduced_contact_page_cursor_kernel,
                dim=1,
                inputs=[self.max_page_count],
                outputs=[self.page_cursor, self.page_index],
                device=self.device,
            )

            def solve_page() -> None:
                if gather:
                    wp.launch(
                        self.gather_kernel,
                        dim=(self.articulation_count, self.gather_tile_width),
                        block_dim=_BLOCK_DIM,
                        inputs=[
                            self.schedule_section_end,
                            self.schedule_columns,
                            columns,
                            bodies,
                            idt,
                            wp.bool(prepare),
                            cc,
                            contacts,
                            self.enabled,
                            self.total_point_count,
                            self.page_index,
                        ],
                        outputs=[
                            self.point_count,
                            self.row_count,
                            self.point_contact,
                            self.point_column,
                            self.point0,
                            self.point1,
                            self.normal,
                            self.tangent0,
                            self.row_body,
                            self.row_wrench,
                            self.row_body_pair,
                            self.row_wrench_pair,
                            self.row_velocity,
                            *([self.point_twist] if self.patch_rows else []),
                        ],
                        device=self.device,
                    )
                solve_resident_page(gathered=gather, build_rows=build_rows)
                wp.launch(
                    _advance_reduced_contact_page_cursor_kernel,
                    dim=1,
                    inputs=[self.page_cursor, self.page_index],
                    device=self.device,
                )

            wp.capture_while(self.page_cursor, solve_page)

        if prepare:
            run_page_loop(gather=True, build_rows=True)
        else:

            def solve_single_cached_page() -> None:
                # Prepare leaves the cursor one past the last page.
                wp.launch(
                    _reset_reduced_contact_page_cursor_kernel,
                    dim=1,
                    inputs=[self.max_page_count],
                    outputs=[self.page_cursor, self.page_index],
                    device=self.device,
                )
                solve_resident_page(gathered=False, build_rows=False)

            def solve_cached_pages() -> None:
                wp.capture_if(
                    self.multi_page_active,
                    on_true=lambda: run_page_loop(gather=False, build_rows=False),
                    on_false=solve_single_cached_page,
                )

            wp.capture_if(
                self.overflow_page_active,
                on_true=lambda: run_page_loop(gather=True, build_rows=True),
                on_false=solve_cached_pages,
            )


__all__ = ["ReducedContactBlockSystem"]
