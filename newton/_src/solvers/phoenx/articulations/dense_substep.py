# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fused substep of dense reduced trees whose contacts are all private.

When every contact of a reduced articulation touches static or kinematic
geometry, a substep needs nothing from other articulations, so one warp per
articulation can run it end to end. :class:`DenseSubstep` launches two kernels
per substep and dense bucket:

* the biased kernel forms the kinematics, motion subspaces, spatial inertias,
  and implicit joint diagonal at the current coordinates, factors
  ``M = L^T L`` into shared memory, applies the joint, external, and gravity
  forces, solves the contacts with bias, applies the velocity-product step,
  and integrates and publishes the new pose;
* the relax kernel repeats the factorization at the integrated pose, solves
  the contacts without bias, and publishes the corrected velocities.

Each lane owns one joint and its child body. Trees of at most 16 joints and 32
DOFs run two to a warp, one per half warp, with point friction. Trees of 33 to
64 joints run on two warps: thread ``t`` owns joint ``t`` in the per-joint
phases, and the first warp alone factors, solves, and sweeps the contacts while
the second waits.
Tree recurrences run by depth levels on shared memory, and subtree sums read
the shared per-body values directly, so no pass chains global loads level
after level.

Contacts are solved in contact space. Each lane owns one row ``r`` with
Jacobian ``J_r``, and ``z_r = L^-T J_r^T`` is supported on the root path of the
row's body, so ``A = J M^-1 J^T`` has entries ``z_r . z_s`` over the common
prefix of two root paths. The projected Gauss-Seidel sweep updates every row
velocity with one column of ``A`` per impulse, and the generalized velocity
change ``M^-1 J^T lambda = L^-1 sum_r lambda_r z_r`` is one triangular solve.
Points beyond one page of rows are solved page after page, each page seeing
the velocity changes of the previous ones.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import warp as wp

from newton._src.sim import JointTargetMode, JointType
from newton._src.solvers.featherstone.kernels import (
    integrate_body_pose_from_com_twist,
    jcalc_integrate,
    jcalc_motion,
    jcalc_transform,
    spatial_cross,
    spatial_cross_dual,
)
from newton._src.solvers.phoenx.articulations.dense_tree import (
    _INERTIA_STRIDE,
    _LANES,
    _MOTION_STRIDE,
    _load,
    _load_motion,
    _load_u8,
    _load_u16,
    _make_shared_base,
    _shared_handle,
    _store,
    _store_u8,
    _unrolled_module,
    dense_unroll,
    make_dense_tree_ops,
)
from newton._src.solvers.phoenx.articulations.reduced import (
    _MIDPOINT_MAX_ITERATIONS,
    _boost_root_coordinates,
    _carry_floating_root_twist,
    _explicit_step_drift_terms,
    _explicit_step_drifts,
    _floating_root_frame,
    _joint_dissipation,
    _midpoint_momentum_step,
    _MidpointTree,
    _MidpointWorkspace,
    _pack_transformed_body_inertia,
    _restore_incoming_rates,
    _sum_reduced_group_float,
    _sum_reduced_group_vec4,
    _sym_mat66,
    _transport_root_twist,
    _unpack_symmetric_mat66,
    _vec6,
    _vec8,
    initialize_reduced_joint,
    initialize_reduced_rates,
    saturate_joint_drive,
)
from newton._src.solvers.phoenx.articulations.reduced_contact_block import (
    _CACHED_PAGE_COUNT,
    _POINTS_PER_PAGE,
    _combine_shared_external_kernel,
    _gather_packed_contact_points,
    _gather_packed_patch_points,
    _gather_patch_torsion_rows,
    _load_point_sweep_state,
    _patch_has_torsion,
    _patch_normal_row_update,
    _patch_tangent_rows_update,
    _patch_torsion_update,
    _patch_warm_impulse,
    _PointSweepState,
    _solve_point_sweep,
    _store_patch_point_impulses,
    _store_point_row_effective_mass,
)
from newton._src.solvers.phoenx.body import EXTERNAL_SHARED, BodyContainer, DenseTreeData, mat33_from_sym6
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    ContactColumnContainer,
    ContactViews,
    contact_get_body1,
    contact_get_body2,
    contact_get_contact_count,
    contact_get_friction,
    contact_get_friction_dynamic,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    ContactContainer,
    cc_get_bias,
    cc_get_bias_t1,
    cc_get_bias_t2,
    cc_get_normal_lambda,
    cc_get_tangent1_lambda,
    cc_get_tangent2_lambda,
    cc_reduced_soft_coefficients,
    cc_set_normal_lambda,
    cc_set_tangent1_lambda,
    cc_set_tangent2_lambda,
)
from newton._src.solvers.phoenx.helpers.lane_collectives import (
    masked_shuffle_spatial,
    subgroup_any,
    subgroup_ballot,
    subgroup_mask,
    subgroup_shuffle_float,
    subgroup_shuffle_int,
    subgroup_shuffle_vec3,
    subgroup_sum_float,
    subgroup_sum_int,
    sync_block,
    sync_subgroup,
)

CHUNK_POINTS = 24
"""Contact points one chunk solves at once with point friction.

A point's lane projects it, and the lanes form the chunk's three rows per point 32 at a time.
A humanoid standing on two flat feet reports up to 24 points with the speculative ones of its
shins: in smaller chunks such robots swept two chunks in alternating rounds, which set the
kernels' time. Larger chunks cost shared memory, and with it blocks per SM, for every tree.
"""

PACKED_CHUNK_POINTS = 12
"""Contact points one chunk solves at once with point friction for trees that run two to a warp.

A quadruped standing on four feet reports 12 points. Larger chunks would cost the pair of
trees in a block the shared memory that lets sm_86 run as many blocks per SM as their
registers allow.
"""

PATCH_CHUNK_POINTS = 16
"""Most contact points one chunk solves at once with patch friction, whose rows take one lane each.

A patch chunk takes the page's next points while their rows fit the lanes: a point's normal
row, and the two tangent rows and the torsion row of each column that starts at it. Points
of single-point columns take three lanes each, ten to a chunk; points of two-point columns
with torsion five lanes per two.
"""
_PATCH_CHUNK_ROWS = 32
"""Rows of a patch chunk: one per lane."""
_PATCH_MAX_CHUNKS = (_POINTS_PER_PAGE + 6) // 7
"""Most patch chunks of a page: a full chunk holds more than 28 rows, at most 4 per point."""
_chunk_bounds_vector = wp.types.vector(length=_PATCH_MAX_CHUNKS + 1, dtype=wp.int32)

_BLOCKS_PER_SM = 11
"""Most blocks per SM the fused kernels are compiled for; more add little, see PERF_NOTES."""

_SM_SHARED_BYTES = 84 * 1024
"""Shared memory an SM gives the blocks of one kernel (measured on an RTX PRO 6000 Blackwell)."""


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __syncthreads_or(value) != 0;
#else
    return value;
#endif
"""
)
def _block_any(value: wp.bool) -> wp.bool:
    """Return whether any thread of the block holds ``value``; also a block barrier."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
#else
    return 0;
#endif
"""
)
def _block_index() -> wp.int32:
    """Return the block of a lean launch, which the compiler knows is uniform across the block."""
    ...


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return threadIdx.x;
#else
    return 0;
#endif
"""
)
def _lane_index() -> wp.int32: ...


@wp.func
def _store_spatial(shared: _shared_handle, index: wp.int32, value: wp.spatial_vector):
    for component in range(6):
        _store(shared, index + wp.int32(component), value[component])


@wp.func
def _store_transform(shared: _shared_handle, index: wp.int32, value: wp.transform):
    translation = wp.transform_get_translation(value)
    rotation = wp.transform_get_rotation(value)
    for component in range(3):
        _store(shared, index + wp.int32(component), translation[component])
    for component in range(4):
        _store(shared, index + wp.int32(3 + component), rotation[component])


@wp.func
def _load_transform(shared: _shared_handle, index: wp.int32) -> wp.transform:
    return wp.transform(
        wp.vec3(_load(shared, index), _load(shared, index + wp.int32(1)), _load(shared, index + wp.int32(2))),
        wp.quat(
            _load(shared, index + wp.int32(3)),
            _load(shared, index + wp.int32(4)),
            _load(shared, index + wp.int32(5)),
            _load(shared, index + wp.int32(6)),
        ),
    )


@wp.struct
class _TreeJoint:
    """One lane's joint, its child body, and their model data; ``joint < 0`` marks an idle lane."""

    joint: wp.int32
    kind: wp.int32
    parent: wp.int32
    depth: wp.int32
    child: wp.int32
    q_start: wp.int32
    qd_start: wp.int32
    dof_count: wp.int32
    lin: wp.int32
    ang: wp.int32
    x_p: wp.transform
    x_c: wp.transform
    com: wp.vec3
    mass: wp.float32


@wp.func
def _load_tree_joint(
    lane: wp.int32,
    joint_start: wp.int32,
    joint_count: wp.int32,
    joint_base: wp.int32,
    joint_type: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_dof_dim: wp.array2d[wp.int32],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[wp.float32],
    joint_parent_local: wp.array[wp.int32],
    joint_depth: wp.array[wp.int32],
) -> _TreeJoint:
    tree = _TreeJoint()
    tree.joint = wp.int32(-1)
    tree.parent = wp.int32(-1)
    tree.depth = wp.int32(-1)
    tree.child = wp.int32(0)
    if lane < joint_count:
        joint = joint_start + lane
        child = joint_child[joint]
        tree.joint = joint
        tree.kind = joint_type[joint]
        tree.parent = joint_parent_local[joint_base + lane]
        tree.depth = joint_depth[joint_base + lane]
        tree.child = child
        tree.q_start = joint_q_start[joint]
        tree.qd_start = joint_qd_start[joint]
        tree.dof_count = joint_qd_start[joint + wp.int32(1)] - tree.qd_start
        tree.lin = joint_dof_dim[joint, 0]
        tree.ang = joint_dof_dim[joint, 1]
        tree.x_p = joint_x_p[joint]
        tree.x_c = joint_x_c[joint]
        tree.com = body_com[child]
        tree.mass = body_mass[child]
    return tree


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __popc((unsigned int)bits);
#else
    unsigned int value = (unsigned int)bits;
    int count = 0;
    while (value) { value &= value - 1u; ++count; }
    return count;
#endif
""")
def _bit_count(bits: wp.int32) -> wp.int32:
    """Return the number of set bits of ``bits``."""
    ...


@wp.func_native("""
    unsigned int value = (unsigned int)bits;
    for (int skip = 0; skip < n; ++skip) value &= value - 1u;
#if defined(__CUDA_ARCH__)
    return __ffs(value) - 1;
#else
    int bit = 0;
    if (!value) return -1;
    while (!(value & 1u)) { value >>= 1; ++bit; }
    return bit;
#endif
""")
def _nth_set_bit(bits: wp.int32, n: wp.int32) -> wp.int32:
    """Return the position of the ``n``-th set bit of ``bits``, counted from 0, or -1."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    int total = value;
    const int lane = threadIdx.x & 31;
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, total, offset);
        if (lane >= offset) total += other;
    }
    return total;
#else
    return value;
#endif
""")
def _subgroup_inclusive_sum_int(value: wp.int32) -> wp.int32:
    """Return the sum of ``value`` over the warp's lanes up to and including the caller's."""
    ...


@wp.func
def _root_path_sum(
    value: wp.spatial_vector, parent: wp.int32, max_depth: wp.int32, width: wp.int32
) -> wp.spatial_vector:
    """Return the sum of ``value`` over the lane's joint and its ancestors.

    Lanes of an aligned ``width``-lane group are joints and ``parent`` is the
    parent joint's lane, negative at a root. Each round adds the sum held by the
    lane's current ancestor and then doubles the distance to that ancestor, so the
    sums along paths of up to ``max_depth`` edges complete in ``log2(max_depth)``
    rounds of shuffles.
    """
    total = value
    ancestor = parent
    reach = wp.int32(1)
    while reach <= max_depth:
        source = wp.max(ancestor, wp.int32(0))
        above = masked_shuffle_spatial(total, source, width, subgroup_mask(width))
        next_ancestor = subgroup_shuffle_int(ancestor, source, width)
        total += wp.where(ancestor >= wp.int32(0), above, wp.spatial_vector())
        ancestor = wp.where(ancestor >= wp.int32(0), next_ancestor, ancestor)
        reach += reach
    return total


@wp.func
def _in_first_tree(parent: wp.int32, lane: wp.int32, max_depth: wp.int32, width: wp.int32) -> wp.bool:
    """Return whether a lane's joint hangs below the first root, lane 0 of its ``width``-lane group."""
    root = lane
    ancestor = parent
    for _level in range(max_depth + wp.int32(1)):
        above = subgroup_shuffle_int(parent, wp.max(ancestor, wp.int32(0)), width)
        root = wp.where(ancestor >= wp.int32(0), ancestor, root)
        ancestor = wp.where(ancestor >= wp.int32(0), above, ancestor)
    return root == wp.int32(0)


#: Columns of the packed per-DOF joint parameters, see _pack_dof_parameters_kernel.
_DOF_PARAMETERS = 10


@wp.kernel(enable_backward=False)
def _pack_dof_parameters_kernel(
    joint_target_ke: wp.array[wp.float32],
    joint_target_kd: wp.array[wp.float32],
    joint_target_mode: wp.array[wp.int32],
    joint_limit_lower: wp.array[wp.float32],
    joint_limit_upper: wp.array[wp.float32],
    joint_limit_ke: wp.array[wp.float32],
    joint_limit_kd: wp.array[wp.float32],
    joint_damping: wp.array[wp.float32],
    joint_armature: wp.array[wp.float32],
    joint_effort_limit: wp.array[wp.float32],
    parameters: wp.array2d[wp.float32],
):
    """Copy the drive, limit, damping, armature, and effort limit parameters of each DOF into one row.

    The fused kernels read them for every DOF in every substep; from ten separate
    arrays that is ten cache lines per DOF, from one row it is one.
    """
    dof = wp.tid()
    parameters[dof, 0] = joint_target_ke[dof]
    parameters[dof, 1] = joint_target_kd[dof]
    parameters[dof, 2] = wp.float32(joint_target_mode[dof])
    parameters[dof, 3] = joint_limit_lower[dof]
    parameters[dof, 4] = joint_limit_upper[dof]
    parameters[dof, 5] = joint_limit_ke[dof]
    parameters[dof, 6] = joint_limit_kd[dof]
    parameters[dof, 7] = joint_damping[dof]
    parameters[dof, 8] = joint_armature[dof]
    parameters[dof, 9] = joint_effort_limit[dof]


@wp.func
def _configure_implicit_joint_dynamics_packed(
    joint: wp.int32,
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_target_q_start: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    joint_target_q: wp.array[wp.float32],
    joint_target_qd: wp.array[wp.float32],
    params: wp.array2d[wp.float32],
    mass_diagonal: wp.array[wp.float32],
    drive_error: wp.array[wp.float32],
    drive_bound: wp.array[wp.float32],
    decide_bounds: wp.bool,
    dt: wp.float32,
    factor_diagonal: wp.array[wp.float32],
    implicit_force: wp.array[wp.float32],
):
    """Build one joint's implicit-Euler operator diagonal and right-hand side from packed parameters.

    The arithmetic of :func:`configure_implicit_joint_dynamics`, reading the rows of
    :func:`_pack_dof_parameters_kernel`, the previous factor's mass diagonal, and the
    drives' previous position errors and effort bounds, which it updates.
    """
    dof_start = joint_qd_start[joint]
    dof_end = joint_qd_start[joint + wp.int32(1)]
    coord_start = joint_q_start[joint]
    target_start = joint_target_q_start[joint]
    kind = joint_type[joint]
    for dof in range(dof_start, dof_end):
        diagonal = params[dof, 8]
        force = wp.float32(0.0)
        if kind == JointType.REVOLUTE or kind == JointType.PRISMATIC or kind == JointType.D6:
            local = dof - dof_start
            q = joint_q[coord_start + local]
            qd = joint_qd[dof]
            stiffness = params[dof, 0]
            drive_damping = params[dof, 1]
            target_position = joint_target_q[target_start + local]
            target_velocity = joint_target_qd[dof]
            target_mode = wp.int32(params[dof, 2])
            if target_mode == JointTargetMode.NONE or target_mode == JointTargetMode.EFFORT:
                stiffness = wp.float32(0.0)
                drive_damping = wp.float32(0.0)
                target_velocity = wp.float32(0.0)
            elif target_mode == JointTargetMode.POSITION:
                target_velocity = wp.float32(0.0)
            elif target_mode == JointTargetMode.VELOCITY:
                stiffness = wp.float32(0.0)
            inertia = wp.float32(0.0)
            if mass_diagonal[dof] > wp.float32(0.0):
                inertia = params[dof, 8] + mass_diagonal[dof]
            stiffness, drive_damping, drive_effort, bound = saturate_joint_drive(
                stiffness,
                drive_damping,
                target_position,
                target_velocity,
                q,
                qd,
                dt,
                params[dof, 9],
                inertia,
                drive_error[dof],
                drive_bound[dof],
                decide_bounds,
            )
            if decide_bounds:
                drive_error[dof] = target_position - q
                drive_bound[dof] = bound
            predicted_q = q + dt * qd
            lower = params[dof, 3]
            upper = params[dof, 4]
            if q < lower or predicted_q < lower:
                stiffness = params[dof, 5]
                drive_damping = params[dof, 6]
                target_position = lower
                target_velocity = wp.float32(0.0)
                drive_effort = wp.float32(0.0)
            elif q > upper or predicted_q > upper:
                stiffness = params[dof, 5]
                drive_damping = params[dof, 6]
                target_position = upper
                target_velocity = wp.float32(0.0)
                drive_effort = wp.float32(0.0)
            passive_damping = params[dof, 7]
            damping = drive_damping + passive_damping
            diagonal += dt * damping + dt * dt * stiffness
            force = (
                drive_effort
                + stiffness * (target_position - q)
                + drive_damping * (target_velocity - qd)
                - passive_damping * qd
                - dt * stiffness * qd
            )
        factor_diagonal[dof] = diagonal
        implicit_force[dof] = force


@wp.func
def _is_floating(kind: wp.int32) -> wp.bool:
    return kind == JointType.FREE or kind == JointType.DISTANCE


@wp.func
def _cholesky3(matrix: wp.mat33) -> wp.mat33:
    """Return the lower factor ``C`` of a symmetric positive semidefinite ``C C^T``."""
    tiny = wp.float32(1.0e-30)
    c00 = wp.sqrt(wp.max(matrix[0, 0], wp.float32(0.0)))
    c10 = matrix[1, 0] / wp.max(c00, tiny)
    c20 = matrix[2, 0] / wp.max(c00, tiny)
    c11 = wp.sqrt(wp.max(matrix[1, 1] - c10 * c10, wp.float32(0.0)))
    c21 = (matrix[2, 1] - c20 * c10) / wp.max(c11, tiny)
    c22 = wp.sqrt(wp.max(matrix[2, 2] - c20 * c20 - c21 * c21, wp.float32(0.0)))
    return wp.mat33(c00, 0.0, 0.0, c10, c11, 0.0, c20, c21, c22)


@functools.cache
def make_dense_substep_kernel(
    max_dofs: int,
    joint_capacity: int,
    entry_capacity: int,
    path_capacity: int,
    subtree_capacity: int,
    patch: bool,
    relax: bool,
    external: bool = False,
    pairs: bool = False,
    forest: bool = False,
    coupled: bool = False,
):
    """Build the biased or the relax substep kernel of one dense bucket.

    Args:
        max_dofs: DOF capacity of the bucket.
        joint_capacity: Joint capacity of the bucket, at most two warps of joints. Trees
            beyond one warp's joints run on two warps: thread ``t`` owns joint ``t`` in the
            per-joint phases, and the first warp alone factors, solves, and sweeps the contacts.
            Trees of at most 16 joints and 32 DOFs with point friction run two to a warp.
        entry_capacity: Factor entries of the bucket's largest template.
        path_capacity: Longest root-to-DOF path of the bucket's templates.
        subtree_capacity: Longest subtree list of the bucket's templates.
        patch: Solve patch friction rows instead of point friction rows.
        relax: Build the relax kernel instead of the biased one.
        external: Solve contact rows against free rigid bodies, whose six velocity
            components join the rows' DOFs.
        pairs: Solve contact rows between two links of the tree, whose second root
            path takes a second block of path positions.
        forest: Run blocks that hold several trees: a floating-base tree first, if any,
            then trees on fixed roots. Frames stay about the first root's COM.
    """
    warps = (joint_capacity + _LANES - 1) // _LANES
    if warps > 2:
        raise ValueError(f"the fused dense substep runs trees of at most {2 * _LANES} joints")
    threads = _LANES * warps
    # Trees of at most 16 joints and 32 DOFs run two to a warp, one per half warp, so that an
    # SM keeps more trees in flight. Patch rows keep a whole warp: a chunk's columns take a
    # lane each.
    width = _LANES // 2 if joint_capacity <= _LANES // 2 and max_dofs <= _LANES and not patch else _LANES
    trees = _LANES // width
    tree_threads = width * warps

    @wp.func
    def sync_group():
        sync_subgroup(wp.int32(width))

    @wp.func
    def group_sum(value: wp.float32) -> wp.float32:
        return subgroup_sum_float(value, wp.int32(width))

    @wp.func
    def lane_float(value: wp.float32, source: wp.int32) -> wp.float32:
        return subgroup_shuffle_float(value, source, wp.int32(width))

    # The per-joint phases synchronize every thread of the tree; the warp's own phases its lanes.
    sync_tree = sync_block if warps > 1 else sync_group
    # Scratch after the factor's tables: the composite inertias while factoring, then the tree
    # recurrences and the contact pages share one region; the rates and a solve vector follow,
    # and with two warps the words that pass the warps' partial sums and broadcasts.
    tree_words = 3 * _MOTION_STRIDE * tree_threads
    # A chunk's rows: their vectors z by path position, the DOFs of those positions as bytes,
    # their start velocities, z . z, and the points' normal loads. Lane l forms rows l,
    # l + width, ... The solve vector ends with a spare DOF that the padding of short paths
    # addresses. A row against a free rigid body carries that body's six whitened components
    # after its path. A point takes a lane.
    chunk_capacity = PATCH_CHUNK_POINTS if patch else (CHUNK_POINTS if trees == 1 else PACKED_CHUNK_POINTS)
    # Patch rows: a point's normal, a column's two tangents, and the torsion of a column of two
    # or more points, as many as the lanes.
    page_rows = _PATCH_CHUNK_ROWS if patch else 3 * chunk_capacity
    # A point's normal and tangent rows share their body: in trees that run two to a warp, whose
    # chunks often have more rows than lanes, each point's lane then forms its three rows as one
    # group. Elsewhere, and for patch rows, a lane forms a row.
    row_group = 3 if trees > 1 else 1
    ext_position = path_capacity * (2 if pairs else 1)
    z_positions = ext_position + (6 if external else 0)
    # Each free body of a chunk takes six components, which lane l keeps at l + width g.
    external_dofs = 6 * chunk_capacity if external else 0
    external_groups = (external_dofs + width - 1) // width
    lane_vector = wp.types.vector(length=2 + external_groups, dtype=wp.float32)
    lane_indices = wp.types.vector(length=2 + external_groups, dtype=wp.int32)
    # The DOF bytes of z: a point's three rows act on the same links and share them, while
    # patch rows each take their own.
    byte_rows = page_rows if patch else chunk_capacity
    row_words = page_rows * z_positions
    byte_words = (byte_rows * z_positions + 3) // 4
    # Patch points also keep their normal loads times their levers about the column centroids.
    contact_words = row_words + byte_words + 2 * page_rows + (2 if patch else 1) * chunk_capacity
    # A chunk's formed rows, their DOF bytes, start velocities and z . z, which a chunk that
    # does not fit beside the others keeps in global memory between its visits of a kernel.
    row_cache_words = row_words + byte_words + 2 * page_rows
    row_cache_slots = _PATCH_MAX_CHUNKS if patch else (_POINTS_PER_PAGE + chunk_capacity - 1) // chunk_capacity
    qd_offset = max(tree_words, contact_words, _INERTIA_STRIDE * joint_capacity)
    scratch_words = qd_offset + 2 * max_dofs + 1 + external_dofs
    # The broadcast words are loaded as float4 words.
    broadcast_offset = 4 * ((scratch_words + 3) // 4)
    if warps > 1:
        scratch_words = broadcast_offset + 8
    ops = make_dense_tree_ops(max_dofs, joint_capacity, entry_capacity, subtree_capacity, scratch_words, width)
    layout = ops.layout
    # Each tree of a block takes its own float4-aligned workspace.
    tree_stride = 4 * ((layout.size + 3) // 4)
    block_words = tree_stride * (trees - 1) + layout.size
    shared_base = _make_shared_base(block_words, layout.tables)
    stage = ops.stage
    factor = ops.factor
    restore = ops.restore
    solve_mass = ops.solve
    solve_lower = ops.solve_lower
    # The link frames are formed before and after the recurrences on the three spatial arrays.
    pose_base = layout.scratch
    first_base = layout.scratch
    second_base = first_base + _MOTION_STRIDE * tree_threads
    third_base = second_base + _MOTION_STRIDE * tree_threads
    z_base = layout.scratch
    z_dof_byte = 4 * (z_base + row_words)
    start_velocity_base = z_base + row_words + byte_words
    row_mass_base = start_velocity_base + page_rows
    point_load_base = row_mass_base + page_rows
    point_moment_base = point_load_base + chunk_capacity
    gather = _gather_packed_patch_points if patch else _gather_packed_contact_points
    qd_base = layout.scratch + qd_offset
    rhs_base = qd_base + max_dofs
    broadcast_base = layout.scratch + broadcast_offset
    motion_base = layout.motion
    dof_entry = layout.dof_entry
    path = layout.path
    subtree_start = layout.subtree_start
    subtree_joint = layout.subtree_joint
    joint_last_dof = layout.joint_last_dof
    module = _unrolled_module(
        f"dense_substep_{max_dofs}_{joint_capacity}_{entry_capacity}_{path_capacity}_{subtree_capacity}"
        f"_{int(patch)}_{int(relax)}_{int(external)}_{int(pairs)}_{int(forest)}_{int(coupled)}",
        dense_unroll(layout, joint_capacity, width),
    )

    @wp.func
    def broadcast_spatial(shared: _shared_handle, value: wp.spatial_vector, lane: wp.int32) -> wp.spatial_vector:
        """Return the ``value`` of the tree's first thread to every thread of the tree."""
        result = wp.spatial_vector()
        if wp.static(warps == 1):
            result = masked_shuffle_spatial(value, wp.int32(0), wp.int32(width), subgroup_mask(wp.int32(width)))
        else:
            if lane == wp.int32(0):
                _store_spatial(shared, wp.int32(broadcast_base), value)
            sync_block()
            result = _load_motion(shared, wp.int32(broadcast_base))
            sync_block()
        return result

    @wp.func
    def tree_sum(shared: _shared_handle, value: wp.vec4, lane: wp.int32) -> wp.vec4:
        """Return the sum of ``value`` over the threads of the tree, the first warp's part first."""
        total = _sum_reduced_group_vec4(value, wp.int32(width), subgroup_mask(wp.int32(width)))
        if wp.static(warps > 1):
            if (lane & wp.int32(_LANES - 1)) == wp.int32(0):
                for component in range(4):
                    _store(shared, wp.int32(broadcast_base + component) + (lane >> wp.int32(3)), total[component])
            sync_block()
            for component in range(4):
                total[component] = _load(shared, wp.int32(broadcast_base + component)) + _load(
                    shared, wp.int32(broadcast_base + 4 + component)
                )
            sync_block()
        return total

    @wp.func
    def root_path_sum(
        shared: _shared_handle, value: wp.spatial_vector, parent: wp.int32, lane: wp.int32, max_depth: wp.int32
    ) -> wp.spatial_vector:
        """Return the sum of ``value`` over a thread's joint and its ancestors, see :func:`_root_path_sum`.

        Across two warps the sums chain from the parents' stored sums level by level.
        """
        total = value
        if wp.static(warps == 1):
            total = _root_path_sum(value, parent, max_depth, wp.int32(width))
        else:
            has_parent = parent >= wp.int32(0)
            parent_offset = wp.int32(_MOTION_STRIDE) * wp.max(parent, wp.int32(0))
            for _level in range(max_depth + wp.int32(1)):
                total = value + wp.where(
                    has_parent, _load_motion(shared, wp.int32(second_base) + parent_offset), wp.spatial_vector()
                )
                _store_spatial(shared, wp.int32(second_base) + wp.int32(_MOTION_STRIDE) * lane, total)
                sync_block()
        return total

    @wp.func
    def in_first_tree(
        parent: wp.int32,
        lane: wp.int32,
        max_depth: wp.int32,
        joint_parent_local: wp.array[wp.int32],
        joint_base: wp.int32,
    ) -> wp.bool:
        """Return whether a thread's joint hangs below the block's first root, see :func:`_in_first_tree`."""
        first = wp.bool(False)
        if wp.static(warps == 1):
            first = _in_first_tree(parent, lane, max_depth, wp.int32(width))
        else:
            root = lane
            ancestor = parent
            for _level in range(max_depth + wp.int32(1)):
                if ancestor >= wp.int32(0):
                    root = ancestor
                    ancestor = joint_parent_local[joint_base + ancestor]
            first = root == wp.int32(0)
        return first

    @wp.func
    def local_kinematics(
        shared: _shared_handle,
        tree: _TreeJoint,
        lane: wp.int32,
        articulation: wp.int32,
        max_depth: wp.int32,
        joint_transform: wp.transform,
        floating_world: wp.transform,
        floating_child: wp.bool,
        joint_q: wp.array[wp.float32],
        body_x_com: wp.array[wp.transform],
        articulation_origin: wp.array[wp.vec3],
        body_q_local: wp.array[wp.transform],
        body_q_com: wp.array[wp.transform],
        joint_anchor_local: wp.array[wp.transform],
    ):
        """Form the link frames about the root COM from the joint transforms and publish them.

        Matches the local kinematics of :func:`_finish_and_publish_reduced_warp_device`.
        ``floating_child`` marks a floating joint below the root whose child was
        integrated to the world pose ``floating_world``; its joint transform
        follows from its parent's frame and is stored in the coordinates.
        Returns the child's link frame, the world position of the root COM, and the
        joint's parent anchor.
        """
        world = wp.transform_identity()
        if tree.joint >= wp.int32(0) and tree.parent < wp.int32(0):
            world = tree.x_p * joint_transform * wp.transform_inverse(tree.x_c)
        origin = wp.transform_point(world, tree.com)
        if wp.static(warps == 1):
            origin = subgroup_shuffle_vec3(origin, wp.int32(0), wp.int32(width))
        else:
            origin = wp.spatial_top(broadcast_spatial(shared, wp.spatial_vector(origin, wp.vec3(0.0)), lane))
        # A root's frame and anchor follow from its own pose.
        rotation = wp.transform_get_rotation(world)
        root_local = wp.transform(-wp.quat_rotate(rotation, tree.com), rotation)
        if wp.static(forest):
            # A further root sits where its joint puts it, relative to the first root's COM.
            if lane > wp.int32(0):
                root_local = wp.transform(wp.transform_get_translation(world) - origin, rotation)
        root_transform = joint_transform
        if _is_floating(tree.kind):
            root_transform = wp.transform(wp.vec3(0.0), wp.transform_get_rotation(joint_transform))
        root_anchor = root_local * tree.x_c * wp.transform_inverse(root_transform)
        is_root = tree.parent < wp.int32(0)
        parent_slot = wp.int32(pose_base) + wp.int32(_MOTION_STRIDE) * wp.max(tree.parent, wp.int32(0))
        local = root_local
        anchor = root_anchor
        relative = joint_transform
        child_anchor_inverse = wp.transform_inverse(tree.x_c)
        # Every lane chains from its parent's stored frame at every level: a joint at depth d
        # is final after d levels and repeats that value, so no lane branches on its depth.
        for _level in range(max_depth + wp.int32(1)):
            chained_anchor = _load_transform(shared, parent_slot) * tree.x_p
            if floating_child:
                anchor_world = wp.transform(
                    origin + wp.transform_get_translation(chained_anchor), wp.transform_get_rotation(chained_anchor)
                )
                relative = wp.transform_inverse(anchor_world) * floating_world * tree.x_c
            anchor = wp.where(is_root, root_anchor, chained_anchor)
            local = wp.where(is_root, root_local, chained_anchor * relative * child_anchor_inverse)
            _store_transform(shared, wp.int32(pose_base) + wp.int32(_MOTION_STRIDE) * lane, local)
            sync_tree()
        if tree.joint >= wp.int32(0):
            if floating_child:
                position = wp.transform_get_translation(relative)
                orientation = wp.transform_get_rotation(relative)
                for component in range(3):
                    joint_q[tree.q_start + component] = position[component]
                for component in range(4):
                    joint_q[tree.q_start + 3 + component] = orientation[component]
            joint_anchor_local[tree.joint] = anchor
            body_q_local[tree.child] = local
            body_q_com[tree.child] = local * body_x_com[tree.child]
        if lane == wp.int32(0):
            articulation_origin[articulation] = origin
        return local, origin, anchor

    @wp.func
    def joint_twist(shared: _shared_handle, tree: _TreeJoint, dof_start: wp.int32) -> wp.spatial_vector:
        """Return ``sum S qd`` over the joint's DOFs from the shared motion subspaces and rates."""
        twist = wp.spatial_vector()
        for offset in range(tree.dof_count):
            local = tree.qd_start + offset - dof_start
            twist += _load_motion(shared, wp.int32(motion_base) + wp.int32(_MOTION_STRIDE) * local) * _load(
                shared, wp.int32(qd_base) + local
            )
        return twist

    @wp.func
    def solve_forces(
        shared: _shared_handle,
        tree: _TreeJoint,
        lane: wp.int32,
        dof_start: wp.int32,
        force_base: wp.int32,
        applied: wp.array[wp.float32],
        implicit_force: wp.array[wp.float32],
        n: wp.int32,
    ):
        """Solve ``M qdd = tau - S^T F`` into the shared right-hand side.

        ``F`` sums each subtree's shared body bias forces at ``force_base``; ``tau``
        holds ``applied`` for jointed DOFs and ``implicit_force`` for driven ones.
        """
        if tree.joint >= wp.int32(0):
            force = wp.spatial_vector()
            for index in range(
                _load_u16(shared, wp.int32(subtree_start) + lane),
                _load_u16(shared, wp.int32(subtree_start) + lane + wp.int32(1)),
            ):
                force += _load_motion(
                    shared, force_base + wp.int32(_MOTION_STRIDE) * _load_u8(shared, wp.int32(subtree_joint) + index)
                )
            driven = tree.kind == JointType.REVOLUTE or tree.kind == JointType.PRISMATIC or tree.kind == JointType.D6
            for offset in range(tree.dof_count):
                dof = tree.qd_start + offset
                local = dof - dof_start
                value = -wp.dot(_load_motion(shared, wp.int32(motion_base) + wp.int32(_MOTION_STRIDE) * local), force)
                if not _is_floating(tree.kind):
                    value += applied[dof]
                if driven:
                    value += implicit_force[dof]
                _store(shared, wp.int32(rhs_base) + local, value)
        sync_tree()
        if wp.static(warps == 1):
            solve_mass(shared, wp.int32(rhs_base), n, lane)
        else:
            if lane < wp.int32(_LANES):
                solve_mass(shared, wp.int32(rhs_base), n, lane)
            sync_block()

    @wp.func
    def dof_byte(position: wp.int32, row: wp.int32) -> wp.int32:
        """Return the shared byte address of the DOF of row ``row``'s ``z`` at ``position``."""
        byte_row = row
        if wp.static(not patch):
            byte_row = row // wp.int32(3)
        return wp.int32(z_dof_byte) + wp.int32(byte_rows) * position + byte_row

    @wp.func
    def row_entries(shared: _shared_handle, row: wp.int32, positions: Any, dofs: Any):
        """Return ``z_row`` at a lane's DOFs ``dofs``, zero where a DOF is off the row's path.

        A DOF sits at the same position, its depth, of every row through it, so the
        row's DOF byte at that position tells whether the row passes it.
        """
        entries = lane_vector()
        index = wp.int32(page_rows) * positions[0] + row
        if _load_u8(shared, dof_byte(positions[0], row)) == dofs[0]:
            entries[0] = _load(shared, wp.int32(z_base) + index)
        if wp.static(pairs):
            # The second link's path may pass the DOF too; both parts add.
            index += wp.int32(page_rows * path_capacity)
            if _load_u8(shared, dof_byte(positions[0] + wp.int32(path_capacity), row)) == dofs[0]:
                entries[0] += _load(shared, wp.int32(z_base) + index)
        if wp.static(max_dofs > width):
            index = wp.int32(page_rows) * positions[1] + row
            if _load_u8(shared, dof_byte(positions[1], row)) == dofs[1]:
                entries[1] = _load(shared, wp.int32(z_base) + index)
            if wp.static(pairs):
                index += wp.int32(page_rows * path_capacity)
                if _load_u8(shared, dof_byte(positions[1] + wp.int32(path_capacity), row)) == dofs[1]:
                    entries[1] += _load(shared, wp.int32(z_base) + index)
        for group in range(wp.static(external_groups)):
            index = wp.int32(page_rows) * positions[2 + group] + row
            if _load_u8(shared, dof_byte(positions[2 + group], row)) == dofs[2 + group]:
                entries[2 + group] = _load(shared, wp.int32(z_base) + index)
        return entries

    @wp.func
    def point_entries(shared: _shared_handle, point: wp.int32, positions: Any, dofs: Any):
        """Return :func:`row_entries` of a point's normal and tangent rows, which share DOF bytes."""
        row = wp.int32(3) * point
        normal_entries = lane_vector()
        tangent0_entries = lane_vector()
        tangent1_entries = lane_vector()
        for entry in range(wp.static(2 + external_groups)):
            if wp.static(entry == 1 and max_dofs <= width):
                continue
            for part in range(wp.static(2 if pairs and entry < 2 else 1)):
                position = positions[entry] + wp.int32(part * path_capacity)
                if _load_u8(shared, dof_byte(position, row)) == dofs[entry]:
                    index = wp.int32(z_base) + wp.int32(page_rows) * position + row
                    normal_entries[entry] += _load(shared, index)
                    tangent0_entries[entry] += _load(shared, index + wp.int32(1))
                    tangent1_entries[entry] += _load(shared, index + wp.int32(2))
        return normal_entries, tangent0_entries, tangent1_entries

    @wp.func
    def row_product(shared: _shared_handle, lane: wp.int32, row: wp.int32, other: wp.int32) -> wp.float32:
        """Return ``z_row . z_other``, summed over the common prefix of the two root paths."""
        total = wp.float32(0.0)
        position = lane
        while position < wp.int32(z_positions):
            if _load_u8(shared, dof_byte(position, row)) == _load_u8(shared, dof_byte(position, other)):
                total += _load(shared, wp.int32(z_base) + wp.int32(page_rows) * position + row) * _load(
                    shared, wp.int32(z_base) + wp.int32(page_rows) * position + other
                )
            position += wp.int32(width)
        if wp.static(pairs):
            # One row's first path against the other row's second path, and the reverse.
            position = lane
            while position < wp.int32(path_capacity):
                second = position + wp.int32(path_capacity)
                if _load_u8(shared, dof_byte(position, row)) == _load_u8(shared, dof_byte(second, other)):
                    total += _load(shared, wp.int32(z_base) + wp.int32(page_rows) * position + row) * _load(
                        shared, wp.int32(z_base) + wp.int32(page_rows) * second + other
                    )
                if _load_u8(shared, dof_byte(second, row)) == _load_u8(shared, dof_byte(position, other)):
                    total += _load(shared, wp.int32(z_base) + wp.int32(page_rows) * second + row) * _load(
                        shared, wp.int32(z_base) + wp.int32(page_rows) * position + other
                    )
                position += wp.int32(width)
        return group_sum(total)

    @wp.func
    def group_wrench(
        wrench0: wp.spatial_vector, wrench1: wp.spatial_vector, wrench2: wp.spatial_vector, part: wp.int32
    ) -> wp.spatial_vector:
        """Return the wrench of row ``part`` of a row group, see :func:`group_path`."""
        if part == wp.int32(0):
            return wrench0
        if part == wp.int32(1):
            return wrench1
        return wrench2

    @wp.func
    def group_path(
        shared: _shared_handle,
        first_row: wp.int32,
        joint_start: wp.int32,
        bodies: BodyContainer,
        body: wp.int32,
        wrench0: wp.spatial_vector,
        wrench1: wp.spatial_vector,
        wrench2: wp.spatial_vector,
        offset: wp.int32,
        parts: wp.int32,
    ):
        """Form ``z = L^-T J^T`` of a row group's rows at the path positions from ``offset``.

        The group's ``parts`` rows, from ``first_row``, act with ``wrench0``, ``wrench1``,
        ... on ``body``, so they share its root path and the factor entries along it; they
        are formed together. Returns their ``J qd`` and ``z . z``. ``J`` runs
        along the root path of the body; ``z`` solves leaves first and pads the positions
        beyond the path with zeros on a DOF no lane holds.
        """
        velocity = wp.vec3(0.0)
        inverse_mass = wp.vec3(0.0)
        leaf = _load_u8(shared, wp.int32(joint_last_dof) + bodies.reduced.body_joint[body] - joint_start) - 1
        path_length = wp.int32(0)
        if leaf >= wp.int32(0):
            path_entry = _load_u16(shared, wp.int32(dof_entry) + leaf)
            path_length = _load_u16(shared, wp.int32(dof_entry) + leaf + wp.int32(1)) - path_entry
            for position in range(path_length):
                k = _load_u8(shared, wp.int32(path) + path_entry + position)
                subspace = _load_motion(shared, wp.int32(motion_base) + wp.int32(_MOTION_STRIDE) * k)
                rate = _load(shared, wp.int32(qd_base) + k)
                index = wp.int32(z_base) + wp.int32(page_rows) * (offset + position) + first_row
                for part in range(wp.static(row_group)):
                    if wp.int32(part) < parts:
                        value = wp.dot(subspace, group_wrench(wrench0, wrench1, wrench2, part))
                        velocity[part] += value * rate
                        _store(shared, index + wp.int32(part), value)
                _store_u8(shared, dof_byte(offset + position, first_row), k)
            for reverse in range(path_length):
                position = path_length - wp.int32(1) - reverse
                index = wp.int32(z_base) + wp.int32(page_rows) * (offset + position) + first_row
                values = wp.vec3(0.0)
                for part in range(wp.static(row_group)):
                    if wp.int32(part) < parts:
                        values[part] = _load(shared, index + wp.int32(part))
                for later in range(position + wp.int32(1), path_length):
                    i = _load_u8(shared, wp.int32(path) + path_entry + later)
                    entry = _load(shared, _load_u16(shared, wp.int32(dof_entry) + i) + position)
                    later_index = wp.int32(z_base) + wp.int32(page_rows) * (offset + later) + first_row
                    for part in range(wp.static(row_group)):
                        if wp.int32(part) < parts:
                            values[part] -= entry * _load(shared, later_index + wp.int32(part))
                k = _load_u8(shared, wp.int32(path) + path_entry + position)
                pivot = _load(shared, _load_u16(shared, wp.int32(dof_entry) + k + wp.int32(1)) - wp.int32(1))
                for part in range(wp.static(row_group)):
                    if wp.int32(part) < parts:
                        value = values[part] / pivot
                        _store(shared, index + wp.int32(part), value)
                        inverse_mass[part] += value * value
        for position in range(path_length, wp.int32(path_capacity)):
            index = wp.int32(z_base) + wp.int32(page_rows) * (offset + position) + first_row
            for part in range(wp.static(row_group)):
                if wp.int32(part) < parts:
                    _store(shared, index + wp.int32(part), wp.float32(0.0))
            # The padding of the two paths must not match each other.
            _store_u8(
                shared,
                dof_byte(offset + position, first_row),
                wp.where(offset > wp.int32(0), wp.int32(max_dofs + 1), wp.int32(max_dofs)),
            )
        return velocity, inverse_mass

    @wp.func
    def group_path_velocity(
        shared: _shared_handle,
        joint_start: wp.int32,
        bodies: BodyContainer,
        body: wp.int32,
        wrench0: wp.spatial_vector,
        wrench1: wp.spatial_vector,
        wrench2: wp.spatial_vector,
        parts: wp.int32,
    ) -> wp.vec3:
        """Return ``J qd`` of :func:`group_path` for rows whose ``z`` is already formed."""
        velocity = wp.vec3(0.0)
        leaf = _load_u8(shared, wp.int32(joint_last_dof) + bodies.reduced.body_joint[body] - joint_start) - 1
        if leaf >= wp.int32(0):
            path_entry = _load_u16(shared, wp.int32(dof_entry) + leaf)
            path_length = _load_u16(shared, wp.int32(dof_entry) + leaf + wp.int32(1)) - path_entry
            for position in range(path_length):
                k = _load_u8(shared, wp.int32(path) + path_entry + position)
                subspace = _load_motion(shared, wp.int32(motion_base) + wp.int32(_MOTION_STRIDE) * k)
                rate = _load(shared, wp.int32(qd_base) + k)
                for part in range(wp.static(row_group)):
                    if wp.int32(part) < parts:
                        velocity[part] += wp.dot(subspace, group_wrench(wrench0, wrench1, wrench2, part)) * rate
        return velocity

    @wp.func
    def packed_row(chunk: wp.vec4i, torsion: wp.vec2i, point_total: wp.int32, local: wp.int32) -> wp.int32:
        """Return the gathered row of a chunk's local row ``local``."""
        if wp.static(patch):
            chunk_points = chunk[1] - chunk[0]
            if local < chunk_points:
                return chunk[0] + local
            tangent = local - chunk_points
            if tangent < wp.int32(2) * (chunk[3] - chunk[2]):
                return point_total + wp.int32(2) * chunk[2] + tangent
            return torsion[0] + tangent - wp.int32(2) * (chunk[3] - chunk[2])
        return wp.int32(3) * chunk[0] + local

    @wp.func
    def solve_chunk(
        shared: _shared_handle,
        articulation: wp.int32,
        lane: wp.int32,
        page: wp.int32,
        chunk: wp.vec4i,
        torsion: wp.vec2i,
        joint_start: wp.int32,
        dof_start: wp.int32,
        n: wp.int32,
        bodies: BodyContainer,
        columns: ContactColumnContainer,
        cc: ContactContainer,
        idt: wp.float32,
        sor_boost: wp.float32,
        first_sweep: wp.int32,
        sweeps: wp.int32,
        use_bias: wp.bool,
        warm_start: wp.bool,
        prepare: wp.bool,
        point_count: wp.array[wp.int32],
        point_contact: wp.array2d[wp.int32],
        point_column: wp.array2d[wp.int32],
        point0: wp.array2d[wp.vec3],
        normal: wp.array2d[wp.vec3],
        tangent0: wp.array2d[wp.vec3],
        row_body: wp.array2d[wp.int32],
        row_wrench: wp.array2d[wp.spatial_vector],
        row_body_pair: wp.array2d[wp.int32],
        row_wrench_pair: wp.array2d[wp.spatial_vector],
        row_velocity: wp.array2d[wp.float32],
        patch_lambda: wp.array2d[wp.vec3],
        normal_load: wp.array2d[wp.float32],
        point_twist: wp.array2d[wp.vec3],
        joint_qd: wp.array[wp.float32],
        point_coupling: wp.array2d[wp.vec3],
        first_visit: wp.bool,
        row_cache: wp.array2d[wp.float32],
        cache_row: wp.int32,
        store_rows: wp.bool,
        total_sweeps: wp.int32,
    ):
        """Sweep one chunk of gathered contact rows and add its velocity change to the shared and global rates.

        A chunk holds the points ``chunk[0]`` to ``chunk[1]`` and, with patch friction,
        the columns ``chunk[2]`` to ``chunk[3]`` that start among them, whose torsion rows
        are the ``torsion[1]`` gathered rows from ``torsion[0]``. Lane ``r`` forms local
        row ``r`` and lane ``q`` projects the chunk's point ``q``. The sweep keeps
        ``w = sum_r lambda_r z_r`` by DOF, so a row's velocity is its start velocity
        plus ``z_r . w`` and ``M^-1 J^T lambda = L^-1 w`` needs no matrix. Point friction
        rows are each point's normal and tangents; patch friction rows are one normal
        per point, two tangents per column and a torsion row per column of several
        points, projected after the normals as in the articulated patch tile.
        ``warm_start`` applies the accumulated impulses first, which the following velocity change includes, and ``prepare`` marks the first
        sweep of the chunk's rows, which scales their biases once.
        """
        packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + wp.min(
            page, wp.int32(_CACHED_PAGE_COUNT - 1)
        )
        point_total = point_count[packed_articulation]
        chunk_points = chunk[1] - chunk[0]
        row_count = wp.int32(3) * chunk_points
        torsion_lane = row_count
        if wp.static(patch):
            torsion_lane = chunk_points + wp.int32(2) * (chunk[3] - chunk[2])
            row_count = torsion_lane + torsion[1]
        contact = wp.int32(0)
        column = wp.int32(0)
        point_normal = wp.vec3(0.0)
        point_tangent = wp.vec3(0.0)
        if lane < chunk_points:
            contact = point_contact[packed_articulation, chunk[0] + lane]
            column = point_column[packed_articulation, chunk[0] + lane]
            point_normal = normal[packed_articulation, chunk[0] + lane]
            point_tangent = tangent0[packed_articulation, chunk[0] + lane]
        # Patch friction sweeps without global memory: a point's lane keeps its normal row's
        # bias and impulse, and the lane of a column's first tangent row keeps the column's
        # points, mean tangent bias, friction, and impulse.
        bias_n = wp.float32(0.0)
        lambda_n = wp.float32(0.0)
        column_first = wp.int32(0)
        column_points = wp.int32(0)
        column_ordinal = wp.int32(0)
        column_owner = wp.bool(False)
        # The column and the application point of the lane's row, for rows against a free body.
        row_column = wp.int32(0)
        row_point = wp.vec3(0.0)
        bias_t = wp.vec2f(0.0, 0.0)
        friction = wp.float32(0.0)
        friction_dynamic = wp.float32(0.0)
        lambda_t = wp.vec2f(0.0, 0.0)
        # A column's first tangent lane reads its torsion impulse and spin bias, if it has a
        # torsion row, for that row's lane; a point's lane keeps its lever about the centroid.
        column_torsion = wp.bool(False)
        lambda_tau = wp.float32(0.0)
        torsion_bias = wp.float32(0.0)
        inv_lever_sq = wp.float32(0.0)
        point_lever = wp.float32(0.0)
        if wp.static(patch):
            if lane < chunk_points:
                bias_n = cc_get_bias(cc, contact)
                lambda_n = cc_get_normal_lambda(cc, contact)
                row_column = column
                point_lever = point_twist[packed_articulation, chunk[0] + lane][2]
                if wp.static(external):
                    row_point = point0[packed_articulation, chunk[0] + lane]
            elif lane < row_count and (wp.static(external) or ((lane - chunk_points) & wp.int32(1)) == wp.int32(0)):
                # With free bodies the second tangent lane walks its column too, for its point.
                column_owner = ((lane - chunk_points) & wp.int32(1)) == wp.int32(0)
                column_ordinal = chunk[2] + ((lane - chunk_points) >> wp.int32(1))
                # The chunk's columns start after the points of a column that began earlier.
                walk = chunk[0]
                while walk < chunk[1] and walk > wp.int32(0):
                    if point_column[packed_articulation, walk] != point_column[packed_articulation, walk - 1]:
                        break
                    walk += wp.int32(1)
                for _earlier in range(column_ordinal - chunk[2]):
                    earlier_column = point_column[packed_articulation, walk]
                    while walk < point_total and point_column[packed_articulation, walk] == earlier_column:
                        walk += wp.int32(1)
                column_first = walk
                patch_column = point_column[packed_articulation, walk]
                # The walk also sums the points' twists: the torsion bias and 1 / sum |rho|^2.
                torsion_moment = wp.float32(0.0)
                lever_sq = wp.float32(0.0)
                while walk < point_total and point_column[packed_articulation, walk] == patch_column:
                    twist = point_twist[packed_articulation, walk]
                    lever_sq += twist[2] * twist[2]
                    if use_bias:
                        column_contact = point_contact[packed_articulation, walk]
                        bias_t1 = cc_get_bias_t1(cc, column_contact)
                        bias_t2 = cc_get_bias_t2(cc, column_contact)
                        bias_t[0] += bias_t1
                        bias_t[1] += bias_t2
                        torsion_moment += bias_t1 * twist[0] + bias_t2 * twist[1]
                    if wp.static(external):
                        row_point += point0[packed_articulation, walk]
                    column_points += wp.int32(1)
                    walk += wp.int32(1)
                bias_t *= wp.float32(1.0) / wp.float32(column_points)
                row_point *= wp.float32(1.0) / wp.float32(column_points)
                row_column = patch_column
                friction = contact_get_friction(columns, patch_column)
                friction_dynamic = contact_get_friction_dynamic(columns, patch_column)
                patch_impulse = patch_lambda[packed_articulation, column_ordinal]
                lambda_t = wp.vec2f(patch_impulse[0], patch_impulse[1])
                lambda_tau = patch_impulse[2]
                column_torsion = column_owner and _patch_has_torsion(
                    packed_articulation, column_first, point_total, point_column
                )
                if column_torsion and lever_sq > wp.float32(1.0e-12):
                    inv_lever_sq = wp.float32(1.0) / lever_sq
                    torsion_bias = torsion_moment * inv_lever_sq
        # The chunk's columns with a torsion row, by their first tangent lane; a torsion row's
        # lane takes its column's points, friction, impulse and bias from there.
        torsion_mask = wp.int32(0)
        if wp.static(patch):
            torsion_mask = subgroup_ballot(column_torsion, wp.int32(width))
            torsion_owner = wp.int32(0)
            if lane >= torsion_lane and lane < row_count:
                torsion_owner = _nth_set_bit(torsion_mask, lane - torsion_lane)
            # A torsion row's lane solves it beside its column's tangents and keeps its state.
            owner_column = subgroup_shuffle_int(row_column, torsion_owner, wp.int32(width))
            owner_first = subgroup_shuffle_int(column_first, torsion_owner, wp.int32(width))
            owner_points = subgroup_shuffle_int(column_points, torsion_owner, wp.int32(width))
            owner_lambda = subgroup_shuffle_float(lambda_tau, torsion_owner, wp.int32(width))
            owner_bias = subgroup_shuffle_float(torsion_bias, torsion_owner, wp.int32(width))
            owner_friction = subgroup_shuffle_float(friction, torsion_owner, wp.int32(width))
            owner_friction_dynamic = subgroup_shuffle_float(friction_dynamic, torsion_owner, wp.int32(width))
            if lane >= torsion_lane and lane < row_count:
                row_column = owner_column
                column_first = owner_first
                column_points = owner_points
                lambda_tau = owner_lambda
                torsion_bias = owner_bias
                friction = owner_friction
                friction_dynamic = owner_friction_dynamic

        # The free rigid body that a lane's point touches, if this tree solves it, with its half
        # when two trees share it: with patch friction the body of the lane's row, which may be
        # a tangent row of a column that began in an earlier chunk. A chunk's free bodies take
        # the slot of the first such lane that touches them, and that lane applies the body's
        # velocity change.
        point_external = wp.int32(-1)
        point_half = wp.int32(-1)
        external_slot = wp.int32(-1)
        if wp.static(external):
            external_column = column
            external_lanes = chunk_points
            if wp.static(patch):
                external_column = row_column
                external_lanes = row_count
            if lane < external_lanes:
                other = contact_get_body1(columns, external_column)
                if bodies.reduced.body_articulation[other] >= wp.int32(0):
                    other = contact_get_body2(columns, external_column)
                owner = bodies.reduced.external_owner[other]
                if owner != wp.int32(-1):
                    point_external = other
                    if owner == EXTERNAL_SHARED:
                        # Two trees solve this body, each with half of its mass and its own
                        # copy of the velocity, which a later kernel averages.
                        tree = wp.max(
                            bodies.reduced.body_articulation[contact_get_body1(columns, external_column)],
                            bodies.reduced.body_articulation[contact_get_body2(columns, external_column)],
                        )
                        point_half = wp.int32(2) * other
                        if tree != bodies.reduced.external_lowest[other]:
                            point_half += wp.int32(1)
            for point_offset in range(chunk_capacity):
                candidate = subgroup_shuffle_int(point_external, wp.int32(point_offset), wp.int32(width))
                if external_slot < wp.int32(0) and point_external >= wp.int32(0) and candidate == point_external:
                    external_slot = wp.int32(point_offset)

        # Row r: J_r along the root path of its body, its velocity J_r qd plus the gathered
        # external part, then z_r = L^-T J_r^T leaves first, padded with zeros on the spare DOF.
        # Lane l forms the row groups l, l + width, ... in a loop the warp runs in step:
        # unrolled, every slot inlined the row paths again and the registers grew with the
        # chunk. When the rows outnumber the lanes, a point's three rows are one group, formed on
        # its lane: they share the path loads and their solves overlap, and one slot does.
        velocity = wp.float32(0.0)
        inverse_mass = wp.float32(0.0)
        # A later visit of a chunk in the same kernel finds its rows in the cache: the pose,
        # factor and wrenches are those of the first visit, only the rates have changed.
        cached = not first_visit
        if cached:
            word = lane
            while word < wp.int32(row_cache_words):
                _store(shared, wp.int32(z_base) + word, row_cache[cache_row, word])
                word += wp.int32(width)
            sync_group()
        parts = wp.int32(1)
        if wp.static(row_group > 1):
            if row_count > wp.int32(width):
                parts = wp.int32(row_group)
        group_count = row_count // parts
        group_slot = wp.int32(0)
        while group_slot * wp.int32(width) < group_count:
            group = lane + wp.int32(width) * group_slot
            first_row = parts * group
            # The free body of the group's point and its slot.
            group_external = point_external
            group_half = point_half
            group_external_slot = external_slot
            if wp.static(external and not patch):
                source = wp.min(first_row // wp.int32(3), wp.int32(width - 1))
                group_external = subgroup_shuffle_int(point_external, source, wp.int32(width))
                group_half = subgroup_shuffle_int(point_half, source, wp.int32(width))
                group_external_slot = subgroup_shuffle_int(external_slot, source, wp.int32(width))
            gathered_row = packed_row(chunk, torsion, point_total, first_row)
            if group < group_count:
                body = row_body[packed_articulation, gathered_row]
                wrench0 = row_wrench[packed_articulation, gathered_row]
                wrench1 = wp.spatial_vector()
                wrench2 = wp.spatial_vector()
                group_velocity = wp.vec3(0.0)
                for part in range(wp.static(row_group)):
                    if wp.int32(part) < parts:
                        group_velocity[part] = row_velocity[packed_articulation, gathered_row + wp.int32(part)]
                if parts > wp.int32(1):
                    wrench1 = row_wrench[packed_articulation, gathered_row + wp.int32(1)]
                    wrench2 = row_wrench[packed_articulation, gathered_row + wp.int32(2)]
                group_inverse_mass = wp.vec3(0.0)
                body_pair = wp.int32(-1)
                pair0 = wp.spatial_vector()
                pair1 = wp.spatial_vector()
                pair2 = wp.spatial_vector()
                if wp.static(pairs):
                    body_pair = row_body_pair[packed_articulation, gathered_row]
                    pair0 = row_wrench_pair[packed_articulation, gathered_row]
                    if parts > wp.int32(1):
                        pair1 = row_wrench_pair[packed_articulation, gathered_row + wp.int32(1)]
                        pair2 = row_wrench_pair[packed_articulation, gathered_row + wp.int32(2)]
                if cached:
                    group_velocity += group_path_velocity(
                        shared, joint_start, bodies, body, wrench0, wrench1, wrench2, parts
                    )
                    if wp.static(pairs):
                        if body_pair >= wp.int32(0):
                            group_velocity += group_path_velocity(
                                shared, joint_start, bodies, body_pair, pair0, pair1, pair2, parts
                            )
                else:
                    first_velocity, group_inverse_mass = group_path(
                        shared, first_row, joint_start, bodies, body, wrench0, wrench1, wrench2, wp.int32(0), parts
                    )
                    group_velocity += first_velocity
                    if wp.static(pairs):
                        # A row between two links is the sum of one row per link; their z add on the
                        # DOFs both root paths share, which sit at equal positions.
                        if body_pair >= wp.int32(0):
                            second_velocity, _second_mass = group_path(
                                shared,
                                first_row,
                                joint_start,
                                bodies,
                                body_pair,
                                pair0,
                                pair1,
                                pair2,
                                wp.int32(path_capacity),
                                parts,
                            )
                            group_velocity += second_velocity
                            # z . z with the two parts added on shared DOFs before squaring: links that
                            # cannot move against each other then cancel to rounding squared, not to the
                            # rounding of the two parts' squares.
                            group_inverse_mass = wp.vec3(0.0)
                            for position in range(path_capacity):
                                shared_dof = _load_u8(shared, dof_byte(position, first_row)) == _load_u8(
                                    shared, dof_byte(position + path_capacity, first_row)
                                )
                                for part in range(wp.static(row_group)):
                                    if wp.int32(part) < parts:
                                        slot = wp.int32(page_rows * position) + first_row + wp.int32(part)
                                        first_value = _load(shared, wp.int32(z_base) + slot)
                                        second_value = _load(
                                            shared, wp.int32(z_base) + slot + wp.int32(page_rows * path_capacity)
                                        )
                                        if shared_dof:
                                            group_inverse_mass[part] += (first_value + second_value) * (
                                                first_value + second_value
                                            )
                                        else:
                                            group_inverse_mass[part] += (
                                                first_value * first_value + second_value * second_value
                                            )
                        else:
                            for position in range(path_capacity, 2 * path_capacity):
                                for part in range(wp.static(row_group)):
                                    if wp.int32(part) < parts:
                                        _store(
                                            shared,
                                            wp.int32(z_base)
                                            + wp.int32(page_rows * position)
                                            + first_row
                                            + wp.int32(part),
                                            wp.float32(0.0),
                                        )
                                _store_u8(shared, dof_byte(position, first_row), wp.int32(max_dofs + 1))
                if wp.static(external):
                    # The other endpoint, if a free rigid body of this tree: the row's impulse acts
                    # on it reversed, and its mass is diagonal after whitening by the factor of its
                    # inverse inertia. Its components take the DOFs after the spare one.
                    if wp.static(not patch):
                        row_point = point0[packed_articulation, gathered_row // wp.int32(3)]
                    first_dof = wp.int32(max_dofs)
                    stride = wp.int32(0)
                    if group_external_slot >= wp.int32(0):
                        first_dof = wp.int32(max_dofs + 1) + wp.int32(6) * group_external_slot
                        stride = wp.int32(1)
                    for part in range(wp.static(row_group)):
                        if wp.int32(part) < parts:
                            wrench = group_wrench(wrench0, wrench1, wrench2, part)
                            external_linear = wp.vec3(0.0)
                            external_angular = wp.vec3(0.0)
                            if group_external >= wp.int32(0):
                                direction = -wp.spatial_top(wrench)
                                moment = wp.cross(row_point - bodies.position[group_external], direction)
                                if wp.static(patch):
                                    if first_row >= torsion_lane:
                                        # A torsion row: a pure couple about the patch normal.
                                        moment = -wp.spatial_bottom(wrench)
                                linear_velocity = bodies.velocity[group_external]
                                angular_velocity = bodies.angular_velocity[group_external]
                                whitening = wp.float32(1.0)
                                if group_half >= wp.int32(0):
                                    linear_velocity += bodies.reduced.external_delta_linear[group_half]
                                    angular_velocity += bodies.reduced.external_delta_angular[group_half]
                                    whitening = wp.float32(1.4142135623730951)
                                group_velocity[part] += wp.dot(direction, linear_velocity) + wp.dot(
                                    moment, angular_velocity
                                )
                                if not cached:
                                    external_linear = (
                                        whitening * wp.sqrt(bodies.inverse_mass[group_external]) * direction
                                    )
                                    external_angular = whitening * (
                                        wp.transpose(
                                            _cholesky3(mat33_from_sym6(bodies.inverse_inertia_world[group_external]))
                                        )
                                        * moment
                                    )
                                    group_inverse_mass[part] += wp.dot(external_linear, external_linear) + wp.dot(
                                        external_angular, external_angular
                                    )
                            if not cached:
                                row = first_row + wp.int32(part)
                                for axis in range(3):
                                    position = wp.int32(ext_position + axis)
                                    _store(
                                        shared,
                                        wp.int32(z_base) + wp.int32(page_rows) * position + row,
                                        external_linear[axis],
                                    )
                                    _store_u8(shared, dof_byte(position, row), first_dof + stride * wp.int32(axis))
                                    position += wp.int32(3)
                                    _store(
                                        shared,
                                        wp.int32(z_base) + wp.int32(page_rows) * position + row,
                                        external_angular[axis],
                                    )
                                    _store_u8(shared, dof_byte(position, row), first_dof + stride * wp.int32(axis + 3))
                for part in range(wp.static(row_group)):
                    if wp.int32(part) < parts:
                        _store(shared, wp.int32(start_velocity_base) + first_row + wp.int32(part), group_velocity[part])
                        if not cached:
                            _store(
                                shared, wp.int32(row_mass_base) + first_row + wp.int32(part), group_inverse_mass[part]
                            )
                if group_slot == wp.int32(0):
                    velocity = group_velocity[0]
                    if cached:
                        inverse_mass = _load(shared, wp.int32(row_mass_base) + first_row)
                    else:
                        inverse_mass = group_inverse_mass[0]
                if wp.static(not patch):
                    if not cached:
                        for part in range(3):
                            if wp.int32(part) < parts:
                                _store_point_row_effective_mass(
                                    bodies,
                                    cc,
                                    point_contact,
                                    packed_articulation,
                                    gathered_row + wp.int32(part),
                                    body,
                                    group_wrench(wrench0, wrench1, wrench2, part),
                                    body_pair,
                                    group_wrench(pair0, pair1, pair2, part),
                                    group_inverse_mass[part],
                                    prepare,
                                )
            group_slot += wp.int32(1)
        sync_group()
        if store_rows:
            word = lane
            while word < wp.int32(row_cache_words):
                row_cache[cache_row, word] = _load(shared, wp.int32(z_base) + word)
                word += wp.int32(width)

        # Each lane keeps w = sum_r lambda_r z_r at its own DOFs in registers: lane l holds DOF l
        # and, in trees of more DOFs than lanes, DOF l + width; with free bodies also their
        # components l + width g. A DOF never on a path keeps the impossible id -1.
        positions = lane_indices()
        dofs = lane_indices()
        for entry in range(2 + external_groups):
            dofs[entry] = wp.int32(-1)
        if lane < n:
            dofs[0] = lane
            positions[0] = (
                _load_u16(shared, wp.int32(dof_entry) + lane + wp.int32(1))
                - wp.int32(1)
                - _load_u16(shared, wp.int32(dof_entry) + lane)
            )
        if wp.static(max_dofs > width):
            if lane + wp.int32(width) < n:
                dofs[1] = lane + wp.int32(width)
                positions[1] = (
                    _load_u16(shared, wp.int32(dof_entry) + lane + wp.int32(width + 1))
                    - wp.int32(1)
                    - _load_u16(shared, wp.int32(dof_entry) + lane + wp.int32(width))
                )
        for group in range(external_groups):
            component = lane + wp.int32(width * group)
            if component < wp.int32(external_dofs):
                dofs[2 + group] = wp.int32(max_dofs + 1) + component
                positions[2 + group] = wp.int32(ext_position) + component - wp.int32(6) * (component // wp.int32(6))
        w = lane_vector()

        # Biased solves restart from the accumulated impulses, relax solves add to them.
        if warm_start:
            if wp.static(patch):
                lambda_row = wp.float32(0.0)
                if lane < chunk_points:
                    lambda_row = cc_get_normal_lambda(cc, contact)
                elif lane < torsion_lane:
                    tangent = lane - chunk_points
                    lambda_row = patch_lambda[packed_articulation, chunk[2] + (tangent >> wp.int32(1))][
                        tangent & wp.int32(1)
                    ]
                elif lane < row_count:
                    lambda_row = lambda_tau
                for r in range(row_count):
                    w += lane_float(lambda_row, r) * row_entries(shared, r, positions, dofs)
            else:
                # A point's lane holds its three impulses.
                point_lambda = wp.vec3(0.0)
                if lane < chunk_points:
                    point_lambda = wp.vec3(
                        cc_get_normal_lambda(cc, contact),
                        cc_get_tangent1_lambda(cc, contact),
                        cc_get_tangent2_lambda(cc, contact),
                    )
                for point in range(chunk_points):
                    entries_n, entries_t0, entries_t1 = point_entries(shared, point, positions, dofs)
                    w += lane_float(point_lambda[0], point) * entries_n
                    w += lane_float(point_lambda[1], point) * entries_t0
                    w += lane_float(point_lambda[2], point) * entries_t1
        mass_coeff = wp.float32(1.0)
        impulse_coeff = wp.float32(0.0)
        if use_bias:
            _bias_rate, mass_coeff, impulse_coeff = cc_reduced_soft_coefficients(cc, idt)
        # The products between a point's rows, or a column's tangent rows, hold for every sweep;
        # the lane that projects them keeps them.
        coupling = wp.vec3(0.0)
        if wp.static(patch):
            if sweeps > wp.int32(0):
                for column_offset in range(chunk[3] - chunk[2]):
                    row = chunk_points + wp.int32(2) * wp.int32(column_offset)
                    product = row_product(shared, lane, row, row + wp.int32(1))
                    if lane == row:
                        coupling[0] = product
        elif first_visit:
            # A chunk's first visit may only apply its impulses; its later visits read these.
            # A point's rows act on the same links and share their DOF bytes, so its lane sums
            # their products position by position. A DOF on both paths of a row between two
            # links adds the products of the two parts too.
            if lane < chunk_points:
                row = wp.int32(3) * lane
                for position in range(z_positions):
                    index = wp.int32(z_base + page_rows * position) + row
                    z_n = _load(shared, index)
                    z_t0 = _load(shared, index + wp.int32(1))
                    z_t1 = _load(shared, index + wp.int32(2))
                    coupling += wp.vec3(z_n * z_t0, z_n * z_t1, z_t0 * z_t1)
                if wp.static(pairs):
                    for position in range(path_capacity):
                        if _load_u8(shared, dof_byte(wp.int32(position), row)) == _load_u8(
                            shared, dof_byte(wp.int32(position + path_capacity), row)
                        ):
                            first = wp.int32(z_base + page_rows * position) + row
                            second = first + wp.int32(page_rows * path_capacity)
                            n_first = _load(shared, first)
                            t0_first = _load(shared, first + wp.int32(1))
                            t1_first = _load(shared, first + wp.int32(2))
                            n_second = _load(shared, second)
                            t0_second = _load(shared, second + wp.int32(1))
                            t1_second = _load(shared, second + wp.int32(2))
                            coupling += wp.vec3(
                                n_first * t0_second + n_second * t0_first,
                                n_first * t1_second + n_second * t1_first,
                                t0_first * t1_second + t0_second * t1_first,
                            )
                point_coupling[packed_articulation, chunk[0] + lane] = coupling
        elif lane < chunk_points:
            # The rows are those of the chunk's first visit: so are their products.
            coupling = point_coupling[packed_articulation, chunk[0] + lane]
        # Point friction sweeps without global memory: a point's lane keeps its constants and
        # accumulated impulses in registers and stores the impulses after the sweeps.
        point_state = _PointSweepState()
        point_lam = wp.vec3(0.0)
        if wp.static(not patch):
            point_state = _load_point_sweep_state(
                lane < chunk_points and sweeps > wp.int32(0),
                columns,
                cc,
                contact,
                column,
                use_bias,
                idt,
                mass_coeff,
                impulse_coeff,
            )
            if lane < chunk_points and sweeps > wp.int32(0):
                point_lam = wp.vec3(
                    cc_get_normal_lambda(cc, contact),
                    cc_get_tangent1_lambda(cc, contact),
                    cc_get_tangent2_lambda(cc, contact),
                )
        for sweep in range(sweeps):
            iteration = first_sweep + sweep
            # Active set: between the first and the last sweep, skip the points that are apart
            # (positive bias) and carry no normal impulse. The last sweep projects every point
            # again, so a point that closes in still acts.
            resting = wp.int32(0)
            if wp.static(not patch):
                if iteration > wp.int32(0) and iteration < total_sweeps - wp.int32(1):
                    resting = subgroup_ballot(
                        lane < chunk_points
                        and point_state.skip == wp.int32(0)
                        and point_state.bias > wp.float32(0.0)
                        and point_lam[0] == wp.float32(0.0),
                        wp.int32(width),
                    )
            for point_offset in range(chunk_points):
                point = wp.int32(point_offset)
                if (iteration & wp.int32(1)) != wp.int32(0):
                    point = chunk_points - wp.int32(1) - wp.int32(point_offset)
                if ((resting >> point) & wp.int32(1)) != wp.int32(0):
                    continue
                if wp.static(patch):
                    delta_n = wp.float32(0.0)
                    entries = row_entries(shared, point, positions, dofs)
                    change = group_sum(wp.dot(entries, w))
                    if lane == point:
                        update = _patch_normal_row_update(
                            bias_n,
                            lambda_n,
                            velocity + change,
                            inverse_mass,
                            use_bias,
                            idt,
                            mass_coeff,
                            impulse_coeff,
                            sor_boost,
                        )
                        delta_n = update[0]
                        lambda_n = update[1]
                        _store(shared, wp.int32(point_load_base) + point, update[2])
                        _store(shared, wp.int32(point_moment_base) + point, update[2] * point_lever)
                        # Columns that continue in another chunk read the load from there.
                        normal_load[packed_articulation, chunk[0] + point] = update[2]
                    w += lane_float(delta_n, point) * entries
                else:
                    row = wp.int32(3) * point
                    delta = wp.vec3(0.0)
                    entries_n, entries_t0, entries_t1 = point_entries(shared, point, positions, dofs)
                    change = wp.vec3(
                        group_sum(wp.dot(entries_n, w)),
                        group_sum(wp.dot(entries_t0, w)),
                        group_sum(wp.dot(entries_t1, w)),
                    )
                    if lane == point:
                        solved = _solve_point_sweep(
                            point_state,
                            point_lam,
                            point_normal,
                            point_tangent,
                            wp.vec3(
                                _load(shared, wp.int32(start_velocity_base) + row) + change[0],
                                _load(shared, wp.int32(start_velocity_base) + row + wp.int32(1)) + change[1],
                                _load(shared, wp.int32(start_velocity_base) + row + wp.int32(2)) + change[2],
                            ),
                            coupling,
                            sor_boost,
                        )
                        delta = solved.delta
                        point_lam = solved.lam
                    w += (
                        lane_float(delta[0], point) * entries_n
                        + lane_float(delta[1], point) * entries_t0
                        + lane_float(delta[2], point) * entries_t1
                    )
            if wp.static(patch):
                # The chunk's columns' tangent rows, after the normals; they read the normal loads.
                # A column's torsion row is solved beside its tangents, on its own lane, from the
                # same velocities: the tangent block and the torsion row form a Jacobi step.
                for column_offset in range(chunk[3] - chunk[2]):
                    row = chunk_points + wp.int32(2) * wp.int32(column_offset)
                    twisting = ((torsion_mask >> row) & wp.int32(1)) != wp.int32(0)
                    torsion_row = row
                    if twisting:
                        torsion_row = torsion_lane + _bit_count(torsion_mask & ((wp.int32(1) << row) - wp.int32(1)))
                    delta_t = wp.vec2f(0.0, 0.0)
                    delta_tau = wp.float32(0.0)
                    entries_t0 = row_entries(shared, row, positions, dofs)
                    entries_t1 = row_entries(shared, row + wp.int32(1), positions, dofs)
                    change_t = wp.vec2f(group_sum(wp.dot(entries_t0, w)), group_sum(wp.dot(entries_t1, w)))
                    entries_tau = lane_vector()
                    change_tau = wp.float32(0.0)
                    if twisting:
                        entries_tau = row_entries(shared, torsion_row, positions, dofs)
                        change_tau = group_sum(wp.dot(entries_tau, w))
                    if lane == row or (twisting and lane == torsion_row):
                        load_sum = wp.float32(0.0)
                        for offset in range(column_points):
                            column_point = column_first + wp.int32(offset)
                            if column_point < chunk[1]:
                                if lane == row:
                                    load_sum += _load(shared, wp.int32(point_load_base) + column_point - chunk[0])
                                else:
                                    load_sum += _load(shared, wp.int32(point_moment_base) + column_point - chunk[0])
                            else:
                                load = normal_load[packed_articulation, column_point]
                                if lane != row:
                                    load *= point_twist[packed_articulation, column_point][2]
                                load_sum += load
                        if lane == row:
                            tangent_update = _patch_tangent_rows_update(
                                lambda_t,
                                wp.vec2f(
                                    _load(shared, wp.int32(start_velocity_base) + row) + change_t[0],
                                    _load(shared, wp.int32(start_velocity_base) + row + wp.int32(1)) + change_t[1],
                                ),
                                bias_t,
                                wp.vec3(
                                    _load(shared, wp.int32(row_mass_base) + row),
                                    coupling[0],
                                    _load(shared, wp.int32(row_mass_base) + row + wp.int32(1)),
                                ),
                                load_sum,
                                friction,
                                friction_dynamic,
                                sor_boost,
                            )
                            delta_t = tangent_update.delta
                            lambda_t = tangent_update.lambda_new
                        else:
                            torsion_impulse = _patch_torsion_update(
                                lambda_tau,
                                _load(shared, wp.int32(start_velocity_base) + torsion_row) + change_tau,
                                torsion_bias,
                                _load(shared, wp.int32(row_mass_base) + torsion_row),
                                load_sum,
                                friction,
                                friction_dynamic,
                            )
                            delta_tau = torsion_impulse - lambda_tau
                            lambda_tau = torsion_impulse
                    w += lane_float(delta_t[0], row) * entries_t0 + lane_float(delta_t[1], row) * entries_t1
                    if twisting:
                        w += lane_float(delta_tau, torsion_row) * entries_tau
        if wp.static(not patch):
            if lane < chunk_points and sweeps > wp.int32(0) and point_state.skip == wp.int32(0):
                cc_set_normal_lambda(cc, contact, point_lam[0])
                cc_set_tangent1_lambda(cc, contact, point_lam[1])
                cc_set_tangent2_lambda(cc, contact, point_lam[2])
        if wp.static(patch):
            # Store the swept impulses: a patch shares its tangent impulse evenly among its
            # points, which carry its torsion as forces about its centroid.
            if sweeps > wp.int32(0):
                own_torsion_lane = torsion_lane + _bit_count(torsion_mask & ((wp.int32(1) << lane) - wp.int32(1)))
                swept_tau = subgroup_shuffle_float(
                    lambda_tau, wp.min(own_torsion_lane, wp.int32(width - 1)), wp.int32(width)
                )
                if column_torsion:
                    lambda_tau = swept_tau
                if lane < chunk_points:
                    cc_set_normal_lambda(cc, contact, lambda_n)
                elif column_owner:
                    patch_impulse = wp.vec3(lambda_t[0], lambda_t[1], lambda_tau)
                    patch_lambda[packed_articulation, column_ordinal] = patch_impulse
                    _store_patch_point_impulses(
                        cc,
                        packed_articulation,
                        column_first,
                        column_points,
                        point_contact,
                        point_twist,
                        patch_impulse,
                        inv_lever_sq,
                    )

        # M^-1 J^T lambda = L^-1 w.
        if dofs[0] >= wp.int32(0):
            _store(shared, wp.int32(rhs_base) + lane, w[0])
        if wp.static(max_dofs > width):
            if dofs[1] >= wp.int32(0):
                _store(shared, wp.int32(rhs_base) + lane + wp.int32(width), w[1])
        for group in range(external_groups):
            if dofs[2 + group] >= wp.int32(0):
                _store(shared, wp.int32(rhs_base + max_dofs + 1 + width * group) + lane, w[2 + group])
        sync_group()
        solve_lower(shared, wp.int32(rhs_base), n, lane)
        k = lane
        while k < n:
            rate = _load(shared, wp.int32(qd_base) + k) + _load(shared, wp.int32(rhs_base) + k)
            _store(shared, wp.int32(qd_base) + k, rate)
            joint_qd[dof_start + k] = rate
            k += wp.int32(width)
        if wp.static(external):
            # The free bodies' velocity changes, unwhitened, by the lane that named each slot.
            if external_slot == lane:
                first = wp.int32(rhs_base + max_dofs + 1) + wp.int32(6) * external_slot
                delta_linear = wp.sqrt(bodies.inverse_mass[point_external]) * wp.vec3(
                    _load(shared, first), _load(shared, first + wp.int32(1)), _load(shared, first + wp.int32(2))
                )
                delta_angular = _cholesky3(mat33_from_sym6(bodies.inverse_inertia_world[point_external])) * wp.vec3(
                    _load(shared, first + wp.int32(3)),
                    _load(shared, first + wp.int32(4)),
                    _load(shared, first + wp.int32(5)),
                )
                if point_half >= wp.int32(0):
                    half_scale = wp.float32(1.4142135623730951)
                    bodies.reduced.external_delta_linear[point_half] += half_scale * delta_linear
                    bodies.reduced.external_delta_angular[point_half] += half_scale * delta_angular
                else:
                    bodies.velocity[point_external] += delta_linear
                    bodies.angular_velocity[point_external] += delta_angular
        sync_group()

    @wp.func
    def publish_rates(
        shared: _shared_handle,
        tree: _TreeJoint,
        lane: wp.int32,
        dof_start: wp.int32,
        max_depth: wp.int32,
        x_com: wp.vec3,
        dt: wp.float32,
        update_configuration: wp.bool,
        integrated: wp.bool,
        root_twist: wp.spatial_vector,
        target_linear_momentum: wp.vec3,
        joint_axis: wp.array[wp.vec3],
        joint_q: wp.array[wp.float32],
        joint_qd: wp.array[wp.float32],
        joint_qd_public: wp.array[wp.float32],
        joint_x_p: wp.array[wp.transform],
        joint_qd_start: wp.array[wp.int32],
        motion_array: wp.array[wp.spatial_vector],
        bodies: BodyContainer,
        joint_parent_local: wp.array[wp.int32],
        joint_base: wp.int32,
    ):
        """Publish the public rates and link COM twists from the shared rates and motion subspaces.

        Matches the rate publication of :func:`_finish_and_publish_reduced_warp_device`;
        ``update_configuration`` re-references a floating root's twist, which the
        caller formed with the motion subspaces of the start pose, to the integrated
        pose and restores the tree's incoming linear momentum.
        """
        if tree.joint >= wp.int32(0):
            if not _is_floating(tree.kind):
                for offset in range(tree.dof_count):
                    dof = tree.qd_start + offset
                    joint_qd_public[dof] = _load(shared, wp.int32(qd_base) + dof - dof_start)
            elif tree.parent < wp.int32(0):
                if not integrated:
                    twist = joint_twist(shared, tree, dof_start)
                    if update_configuration:
                        twist = _carry_floating_root_twist(joint_qd, tree.qd_start, root_twist, dt)
                        for axis in range(3):
                            dof = tree.qd_start + axis
                            _store(shared, wp.int32(qd_base) + dof - dof_start, joint_qd[dof])
                    parent_rotation = wp.transform_get_rotation(tree.x_p)
                    velocity_parent = wp.quat_rotate_inv(parent_rotation, wp.spatial_top(twist))
                    omega_parent = wp.quat_rotate_inv(parent_rotation, wp.spatial_bottom(twist))
                    for axis in range(3):
                        joint_qd_public[tree.qd_start + axis] = velocity_parent[axis]
                        joint_qd_public[tree.qd_start + 3 + axis] = omega_parent[axis]
            else:
                joint_transform = jcalc_transform(
                    tree.kind, joint_axis, tree.qd_start, tree.lin, tree.ang, joint_q, tree.q_start
                )
                child_com_parent = wp.transform_point(joint_transform * wp.transform_inverse(tree.x_c), tree.com)
                local = tree.qd_start - dof_start
                velocity_origin = wp.vec3(
                    _load(shared, wp.int32(qd_base) + local),
                    _load(shared, wp.int32(qd_base) + local + wp.int32(1)),
                    _load(shared, wp.int32(qd_base) + local + wp.int32(2)),
                )
                omega_parent = wp.vec3(
                    _load(shared, wp.int32(qd_base) + local + wp.int32(3)),
                    _load(shared, wp.int32(qd_base) + local + wp.int32(4)),
                    _load(shared, wp.int32(qd_base) + local + wp.int32(5)),
                )
                velocity_com = velocity_origin + wp.cross(omega_parent, child_com_parent)
                for axis in range(3):
                    joint_qd_public[tree.qd_start + axis] = velocity_com[axis]
                    joint_qd_public[tree.qd_start + 3 + axis] = omega_parent[axis]
        sync_tree()
        twist = wp.spatial_vector()
        if tree.joint >= wp.int32(0):
            twist = joint_twist(shared, tree, dof_start)
        twist = root_path_sum(shared, twist, tree.parent, lane, max_depth)
        omega = wp.spatial_bottom(twist)
        velocity_com = wp.spatial_top(twist) + wp.cross(omega, x_com)
        # A floating tree gets its incoming linear momentum back through a uniform boost,
        # see ReducedPhoenXArticulation.end_substep.
        root_kind = wp.int32(0)
        if wp.static(warps == 1):
            root_kind = subgroup_shuffle_int(tree.kind, wp.int32(0), wp.int32(width))
        elif update_configuration and not integrated:
            root_kind = wp.int32(
                broadcast_spatial(shared, wp.spatial_vector(wp.float32(tree.kind), 0.0, 0.0, 0.0, 0.0, 0.0), lane)[0]
            )
        if update_configuration and not integrated and _is_floating(root_kind):
            # Only the floating tree, the block's first, carries momentum to restore.
            boosted = wp.bool(True)
            if wp.static(forest):
                boosted = in_first_tree(tree.parent, lane, max_depth, joint_parent_local, joint_base)
            local_momentum = wp.vec4(0.0)
            if tree.joint >= wp.int32(0) and boosted:
                local_momentum = wp.vec4(
                    tree.mass * velocity_com[0], tree.mass * velocity_com[1], tree.mass * velocity_com[2], tree.mass
                )
            total = tree_sum(shared, local_momentum, lane)
            if total[3] > wp.float32(0.0):
                boost = (target_linear_momentum - wp.vec3(total[0], total[1], total[2])) / total[3]
                if boosted:
                    velocity_com += boost
                if lane == wp.int32(0):
                    _boost_root_coordinates(
                        tree.joint, joint_qd_start, joint_x_p, motion_array, boost, joint_qd, joint_qd_public
                    )
        if tree.joint >= wp.int32(0):
            slot = tree.child + wp.int32(1)
            bodies.velocity[slot] = velocity_com
            bodies.angular_velocity[slot] = omega

    # The kernels' time is their rounds of blocks per SM: bound the registers so that as many
    # blocks fit an SM as its shared memory holds. The biased kernel's spills cost less than
    # the round they save.
    blocks_per_sm = max(1, min(_BLOCKS_PER_SM, _SM_SHARED_BYTES // (4 * block_words)))

    @wp.kernel(enable_backward=False, module=module, grid_stride=False, launch_bounds=(threads, blocks_per_sm))
    def dense_substep_kernel(
        bucket_articulation: wp.array[wp.int32],
        dt: wp.float32,
        sor_boost: wp.float32,
        iterations: wp.int32,
        contacts_active: wp.bool,
        reuse_factor: wp.bool,
        reuse_rows: wp.bool,
        joint_type: wp.array[wp.int32],
        joint_parent: wp.array[wp.int32],
        joint_child: wp.array[wp.int32],
        joint_q_start: wp.array[wp.int32],
        joint_qd_start: wp.array[wp.int32],
        joint_target_q_start: wp.array[wp.int32],
        joint_x_p: wp.array[wp.transform],
        joint_x_c: wp.array[wp.transform],
        joint_axis: wp.array[wp.vec3],
        joint_dof_dim: wp.array2d[wp.int32],
        body_com: wp.array[wp.vec3],
        body_mass: wp.array[wp.float32],
        body_inertia: wp.array[wp.mat33],
        body_world: wp.array[wp.int32],
        gravity: wp.array[wp.vec3],
        joint_f: wp.array[wp.float32],
        joint_target_q: wp.array[wp.float32],
        joint_target_qd: wp.array[wp.float32],
        joint_q: wp.array[wp.float32],
        joint_qd_public: wp.array[wp.float32],
        body_q: wp.array[wp.transform],
        body_f: wp.array[wp.spatial_vector],
        joint_qd: wp.array[wp.float32],
        factor_diagonal: wp.array[wp.float32],
        implicit_force: wp.array[wp.float32],
        drive_error: wp.array[wp.float32],
        drive_bound: wp.array[wp.float32],
        joint_s: wp.array[wp.spatial_vector],
        body_i_s: wp.array[_sym_mat66],
        motion: wp.array[wp.float32],
        body_inertia_flat: wp.array[wp.float32],
        body_x_com: wp.array[wp.transform],
        articulation_origin: wp.array[wp.vec3],
        body_q_local: wp.array[wp.transform],
        body_q_com: wp.array[wp.transform],
        joint_anchor_local: wp.array[wp.transform],
        joint_s_publish: wp.array[wp.spatial_vector],
        zero_generalized_force: wp.array[wp.float32],
        body_velocity: wp.array[wp.spatial_vector],
        midpoint: _MidpointWorkspace,
        max_depth_all: wp.int32,
        depth_start: wp.array2d[wp.int32],
        depth_joint: wp.array[wp.int32],
        template_joint_start: wp.array[wp.int32],
        template_max_depth: wp.array[wp.int32],
        joint_parent_local: wp.array[wp.int32],
        joint_depth: wp.array[wp.int32],
        template_image: wp.array[wp.uint32],
        template_image_start: wp.array[wp.int32],
        dense: DenseTreeData,
        schedule_section_end: wp.array[wp.int32],
        schedule_columns: wp.array[wp.int32],
        columns: ContactColumnContainer,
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
        patch_lambda: wp.array2d[wp.vec3],
        normal_load: wp.array2d[wp.float32],
        point_twist: wp.array2d[wp.vec3],
        point_coupling: wp.array2d[wp.vec3],
        row_cache: wp.array2d[wp.float32],
        dof_parameters: wp.array2d[wp.float32],
        bodies: BodyContainer,
    ):
        block = _block_index()
        lane = _lane_index()
        # The tree's slot in the bucket, which also indexes its row cache.
        slot = block
        if wp.static(trees > 1):
            slot = block * wp.int32(trees) + lane // wp.int32(width)
            lane = lane & wp.int32(width - 1)
            if slot >= bucket_articulation.shape[0]:
                return
        articulation = bucket_articulation[slot]
        data = bodies.reduced
        joint_start = data.articulation_start[articulation]
        joint_end = data.articulation_end[articulation]
        joint_count = joint_end - joint_start
        if joint_count <= wp.int32(0):
            # A runtime instance that is not in the scene: its whole block leaves.
            return
        dof_start = joint_qd_start[joint_start]
        n = joint_qd_start[joint_end] - dof_start
        template = dense.articulation_template[articulation]
        joint_base = template_joint_start[template]
        max_depth = template_max_depth[template]
        shared = shared_base(template_image, template_image_start[template])
        if wp.static(trees > 1):
            shared = _shared_handle(
                shared[0] + wp.uint64(4 * tree_stride) * wp.uint64(slot - block * wp.int32(trees)), shared[1]
            )
        idt = wp.float32(1.0) / dt
        heights = wp.int32(0)
        if wp.static(warps == 1):
            heights = stage(shared, articulation, lane, dense, template_image, template_image_start)
        else:
            if lane < wp.int32(_LANES):
                heights = stage(shared, articulation, lane, dense, template_image, template_image_start)
            sync_block()
        tree = _load_tree_joint(
            lane,
            joint_start,
            joint_count,
            joint_base,
            joint_type,
            joint_child,
            joint_q_start,
            joint_qd_start,
            joint_x_p,
            joint_x_c,
            joint_dof_dim,
            body_com,
            body_mass,
            joint_parent_local,
            joint_depth,
        )

        # Frames, implicit joint operator, motion subspaces, and spatial inertias at the coordinates.
        # The biased step leaves the frames, motion subspaces, and spatial inertias of its
        # integrated pose, which the relax step and a following biased step at that pose reuse.
        frames_current = reuse_factor or wp.static(relax)
        local = wp.transform_identity()
        origin = wp.vec3(0.0)
        if frames_current:
            if tree.joint >= wp.int32(0):
                local = body_q_local[tree.child]
            origin = articulation_origin[articulation]
        else:
            start_transform = wp.transform_identity()
            if tree.joint >= wp.int32(0):
                start_transform = jcalc_transform(
                    tree.kind, joint_axis, tree.qd_start, tree.lin, tree.ang, joint_q, tree.q_start
                )
            local, origin, _anchor = local_kinematics(
                shared,
                tree,
                lane,
                articulation,
                max_depth,
                start_transform,
                wp.transform_identity(),
                wp.bool(False),
                joint_q,
                body_x_com,
                articulation_origin,
                body_q_local,
                body_q_com,
                joint_anchor_local,
            )
        diagonal_changed = wp.bool(False)
        if tree.joint >= wp.int32(0):
            previous_diagonal = _vec6()
            for offset in range(6):
                if wp.int32(offset) < tree.dof_count:
                    previous_diagonal[offset] = factor_diagonal[tree.qd_start + offset]
            _configure_implicit_joint_dynamics_packed(
                tree.joint,
                joint_type,
                joint_q_start,
                joint_qd_start,
                joint_target_q_start,
                joint_q,
                joint_qd_public,
                joint_target_q,
                joint_target_qd,
                dof_parameters,
                dense.mass_diagonal,
                drive_error,
                drive_bound,
                wp.bool(not wp.static(relax)),
                dt,
                factor_diagonal,
                implicit_force,
            )
            for offset in range(6):
                if wp.int32(offset) < tree.dof_count:
                    if factor_diagonal[tree.qd_start + offset] != previous_diagonal[offset]:
                        diagonal_changed = wp.bool(True)
            if frames_current:
                initialize_reduced_rates(
                    tree.joint,
                    joint_type,
                    joint_child,
                    joint_qd_start,
                    joint_qd_public,
                    joint_anchor_local,
                    body_q_com,
                    joint_qd,
                )
            else:
                initialize_reduced_joint(
                    tree.joint,
                    joint_type,
                    joint_child,
                    joint_q,
                    joint_q_start,
                    joint_qd_start,
                    joint_axis,
                    joint_dof_dim,
                    joint_qd_public,
                    joint_anchor_local,
                    body_q_com,
                    body_mass,
                    body_inertia,
                    joint_qd,
                    body_i_s,
                    joint_s,
                )
        sync_tree()
        k = lane
        while k < n:
            _store(shared, wp.int32(qd_base) + k, joint_qd[dof_start + k])
            k += wp.int32(tree_threads)
        refactor = wp.bool(True)
        factor_lanes = wp.bool(True)
        if wp.static(warps == 1):
            refactor = not (reuse_factor and not subgroup_any(diagonal_changed, wp.int32(width)))
        else:
            refactor = not (reuse_factor and not _block_any(diagonal_changed))
            factor_lanes = lane < wp.int32(_LANES)
        if factor_lanes:
            if not refactor:
                restore(shared, articulation, lane, dof_start, n, motion, dense)
            else:
                # The relax step stores its factor for the next biased step.
                factor(
                    shared,
                    articulation,
                    lane,
                    joint_start,
                    joint_count,
                    dof_start,
                    n,
                    heights,
                    joint_child,
                    motion,
                    body_inertia_flat,
                    factor_diagonal,
                    dense,
                    wp.bool(relax),
                )
        sync_tree()
        x_com = wp.transform_get_translation(local * body_x_com[tree.child])

        held = wp.spatial_vector()
        held_origin = origin
        if wp.static(not relax):
            # Free rates under joint, drive, external, and gravity forces.
            if tree.joint >= wp.int32(0):
                gravity_force = tree.mass * gravity[wp.max(body_world[tree.child], wp.int32(0))]
                force_com = body_f[tree.child]
                force = wp.spatial_top(force_com)
                bias = -wp.spatial_vector(gravity_force, wp.cross(x_com, gravity_force)) - wp.spatial_vector(
                    force, wp.spatial_bottom(force_com) + wp.cross(x_com, force)
                )
                if _is_floating(tree.kind):
                    control_force = wp.vec3(
                        joint_f[tree.qd_start], joint_f[tree.qd_start + 1], joint_f[tree.qd_start + 2]
                    )
                    control_torque = wp.vec3(
                        joint_f[tree.qd_start + 3], joint_f[tree.qd_start + 4], joint_f[tree.qd_start + 5]
                    )
                    bias -= wp.spatial_vector(control_force, control_torque + wp.cross(x_com, control_force))
                if wp.static(coupled):
                    # The contacts between trees act with the impulses of their last biased
                    # sweeps, push-out included, so that this tree's own contacts and its
                    # integration answer them. The sweeps after this kernel solve for the
                    # change: they start from the opposite of what is applied here and add
                    # the impulses the contacts still hold.
                    held = bodies.reduced.carried_wrench[tree.child]
                    if wp.length_sq(held) > wp.float32(0.0):
                        bias -= idt * held
                        bodies.reduced.deferred_pending[articulation] = wp.int32(1)
                _store_spatial(shared, wp.int32(first_base) + wp.int32(_MOTION_STRIDE) * lane, bias)
            sync_tree()
            solve_forces(shared, tree, lane, dof_start, wp.int32(first_base), joint_f, implicit_force, n)
            k = lane
            while k < n:
                rate = _load(shared, wp.int32(qd_base) + k) + dt * _load(shared, wp.int32(rhs_base) + k)
                _store(shared, wp.int32(qd_base) + k, rate)
                joint_qd[dof_start + k] = rate
                k += wp.int32(tree_threads)
            sync_tree()

        if wp.static(relax and coupled):
            # Changes of the impulses between trees against what the biased kernel applied,
            # see ReducedPhoenXArticulation._solve_cross_contacts: this tree's rates change by
            # M^-1 J^T of the change after the relax sweeps, and the next biased kernel
            # applies the impulses after the biased sweeps.
            if bodies.reduced.deferred_pending[articulation] != wp.int32(0):
                if tree.joint >= wp.int32(0):
                    _store_spatial(
                        shared,
                        wp.int32(first_base) + wp.int32(_MOTION_STRIDE) * lane,
                        -bodies.reduced.deferred_wrench[tree.child],
                    )
                    bodies.reduced.carried_wrench[tree.child] = (
                        bodies.reduced.carried_wrench[tree.child] + bodies.reduced.biased_wrench[tree.child]
                    )
                    bodies.reduced.deferred_wrench[tree.child] = wp.spatial_vector()
                    bodies.reduced.biased_wrench[tree.child] = wp.spatial_vector()
                sync_tree()
                solve_forces(
                    shared,
                    tree,
                    lane,
                    dof_start,
                    wp.int32(first_base),
                    zero_generalized_force,
                    zero_generalized_force,
                    n,
                )
                k = lane
                while k < n:
                    rate = _load(shared, wp.int32(qd_base) + k) + _load(shared, wp.int32(rhs_base) + k)
                    _store(shared, wp.int32(qd_base) + k, rate)
                    joint_qd[dof_start + k] = rate
                    k += wp.int32(tree_threads)
                sync_tree()
                if lane == wp.int32(0):
                    bodies.reduced.deferred_pending[articulation] = wp.int32(0)

        # The first warp sweeps the contacts.
        solve_contacts = contacts_active
        if wp.static(warps > 1):
            solve_contacts = contacts_active and lane < wp.int32(_LANES)
        if solve_contacts:
            section_start = wp.int32(0)
            if articulation > wp.int32(0):
                section_start = schedule_section_end[articulation - wp.int32(1)]
            local_points = wp.int32(0)
            index = section_start + lane
            while index < schedule_section_end[articulation]:
                local_points += contact_get_contact_count(columns, schedule_columns[index])
                index += wp.int32(width)
            total_points = subgroup_sum_int(local_points, wp.int32(width))
            pages = (total_points + wp.int32(_POINTS_PER_PAGE - 1)) // wp.int32(_POINTS_PER_PAGE)
            # The relax step before left the rows of every page that has storage of its own.
            gathered = reuse_rows and pages <= wp.int32(_CACHED_PAGE_COUNT)
            for page in range(pages):
                if not gathered:
                    gather(
                        articulation,
                        lane,
                        wp.int32(width),
                        page,
                        wp.int32(_POINTS_PER_PAGE),
                        wp.bool(True),
                        total_points,
                        wp.bool(False),
                        schedule_section_end,
                        schedule_columns,
                        columns,
                        bodies,
                        idt,
                        wp.bool(True),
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
                sync_group()
                packed_articulation = articulation * wp.int32(_CACHED_PAGE_COUNT) + wp.min(
                    page, wp.int32(_CACHED_PAGE_COUNT - 1)
                )
                page_points = point_count[packed_articulation]
                column_start = wp.bool(False)
                torsion_start = wp.bool(False)
                torsion_base = wp.int32(0)
                if wp.static(patch):
                    if lane < page_points:
                        column_start = lane == wp.int32(0)
                        if lane > wp.int32(0):
                            column_start = (
                                point_column[packed_articulation, lane] != point_column[packed_articulation, lane - 1]
                            )
                        if column_start:
                            torsion_start = _patch_has_torsion(packed_articulation, lane, page_points, point_column)
                    column_mask = subgroup_ballot(column_start, wp.int32(width))
                    # The page's torsion rows follow its points' normals and columns' tangents.
                    torsion_base = page_points + wp.int32(2) * _bit_count(column_mask)
                    if not gathered:
                        _gather_patch_torsion_rows(
                            articulation,
                            lane,
                            wp.int32(width),
                            page,
                            wp.bool(False),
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
                        torsion_rows = _bit_count(subgroup_ballot(torsion_start, wp.int32(width)))
                        sync_group()
                        if lane == wp.int32(0):
                            row_count[packed_articulation] = torsion_base + torsion_rows
                    if wp.static(not relax):
                        # Each column's first lane sets the column's patch impulse from its points'.
                        if column_start:
                            end = lane + wp.int32(1)
                            while end < page_points and (
                                point_column[packed_articulation, end] == point_column[packed_articulation, lane]
                            ):
                                end += wp.int32(1)
                            patch_lambda[
                                packed_articulation, _bit_count(column_mask & ((wp.int32(1) << lane) - wp.int32(1)))
                            ] = _patch_warm_impulse(
                                cc, packed_articulation, lane, end - lane, point_contact, point_twist
                            )
                    sync_group()
                # Chunks of rows that fit the lanes; several chunks alternate within each sweep.
                chunks = (page_points + wp.int32(chunk_capacity - 1)) // wp.int32(chunk_capacity)
                chunk_bounds = _chunk_bounds_vector()
                if wp.static(patch):
                    # Each patch chunk takes the next points while their rows fit the lanes.
                    point_rows = wp.int32(0)
                    if lane < page_points:
                        point_rows = wp.int32(1)
                        if column_start:
                            point_rows += wp.int32(2)
                        if torsion_start:
                            point_rows += wp.int32(1)
                    rows_through = _subgroup_inclusive_sum_int(point_rows)
                    chunks = wp.int32(0)
                    chunk_start = wp.int32(0)
                    while chunk_start < page_points:
                        rows_before = subgroup_shuffle_int(
                            rows_through, wp.max(chunk_start - wp.int32(1), wp.int32(0)), wp.int32(width)
                        )
                        if chunk_start == wp.int32(0):
                            rows_before = wp.int32(0)
                        fits = (
                            lane >= chunk_start
                            and lane < page_points
                            and lane < chunk_start + wp.int32(chunk_capacity)
                            and rows_through - rows_before <= wp.int32(_PATCH_CHUNK_ROWS)
                        )
                        chunk_start += _bit_count(subgroup_ballot(fits, wp.int32(width)))
                        chunks += wp.int32(1)
                        chunk_bounds[chunks] = chunk_start
                # Several chunks first apply every chunk's accumulated impulses, then sweep in turn.
                rounds = wp.int32(1)
                sweeps = iterations
                warm_rounds = wp.int32(0)
                if chunks > wp.int32(1):
                    rounds = iterations
                    sweeps = wp.int32(1)
                    if wp.static(not relax):
                        warm_rounds = wp.int32(1)
                # Rounds alternate their direction, so the chunk that ends a round starts the
                # next one: it stays for that sweep too instead of being formed again.
                for round_offset in range(rounds + warm_rounds):
                    round_index = round_offset - warm_rounds
                    for chunk_offset in range(chunks):
                        if chunks > wp.int32(1) and round_offset > wp.int32(0) and chunk_offset == wp.int32(0):
                            continue
                        stays = (
                            chunks > wp.int32(1)
                            and chunk_offset == chunks - wp.int32(1)
                            and round_offset < rounds + warm_rounds - wp.int32(1)
                        )
                        chunk_index = wp.int32(chunk_offset)
                        if (round_index & wp.int32(1)) != wp.int32(0):
                            chunk_index = chunks - wp.int32(1) - wp.int32(chunk_offset)
                        first = wp.int32(chunk_capacity) * chunk_index
                        last = wp.min(first + wp.int32(chunk_capacity), page_points)
                        if wp.static(patch):
                            first = chunk_bounds[chunk_index]
                            last = chunk_bounds[chunk_index + wp.int32(1)]
                        chunk = wp.vec4i(
                            first,
                            last,
                            subgroup_sum_int(wp.where(column_start and lane < first, 1, 0), wp.int32(width)),
                            subgroup_sum_int(wp.where(column_start and lane < last, 1, 0), wp.int32(width)),
                        )
                        chunk_torsion = wp.vec2i(0, 0)
                        if wp.static(patch):
                            torsion_first = subgroup_sum_int(
                                wp.where(torsion_start and lane < first, 1, 0), wp.int32(width)
                            )
                            chunk_torsion = wp.vec2i(
                                torsion_base + torsion_first,
                                subgroup_sum_int(wp.where(torsion_start and lane < last, 1, 0), wp.int32(width))
                                - torsion_first,
                            )
                        solve_chunk(
                            shared,
                            articulation,
                            lane,
                            page,
                            chunk,
                            chunk_torsion,
                            joint_start,
                            dof_start,
                            n,
                            bodies,
                            columns,
                            cc,
                            idt,
                            sor_boost,
                            wp.max(round_index, wp.int32(0)),
                            wp.where(round_index < wp.int32(0), wp.int32(0), sweeps) + wp.where(stays, 1, 0),
                            wp.bool(not relax),
                            wp.bool(not relax) and round_offset == wp.int32(0),
                            # Reused rows keep the biases the relax step already projected.
                            round_offset == wp.int32(0) and not gathered,
                            point_count,
                            point_contact,
                            point_column,
                            point0,
                            normal,
                            tangent0,
                            row_body,
                            row_wrench,
                            row_body_pair,
                            row_wrench_pair,
                            row_velocity,
                            patch_lambda,
                            normal_load,
                            point_twist,
                            joint_qd,
                            point_coupling,
                            round_offset == wp.int32(0),
                            row_cache,
                            slot * wp.int32(row_cache_slots) + chunk_index,
                            round_offset == wp.int32(0) and rounds + warm_rounds > wp.int32(1),
                            iterations,
                        )
        if wp.static(warps > 1):
            sync_block()

        if wp.static(relax):
            publish_rates(
                shared,
                tree,
                lane,
                dof_start,
                max_depth,
                x_com,
                wp.float32(0.0),
                wp.bool(False),
                wp.bool(False),
                wp.spatial_vector(),
                wp.vec3(0.0),
                joint_axis,
                joint_q,
                joint_qd,
                joint_qd_public,
                joint_x_p,
                joint_qd_start,
                joint_s,
                bodies,
                joint_parent_local,
                joint_base,
            )
            return

        # Velocity-product step: twists, Coriolis accelerations, and bias forces root to leaf.
        twist = wp.spatial_vector()
        coriolis = wp.spatial_vector()
        root_velocity = wp.spatial_vector()
        rates = wp.spatial_vector()
        if tree.joint >= wp.int32(0):
            rates = joint_twist(shared, tree, dof_start)
        # Every lane adds its parent's stored values at every level, see local_kinematics.
        has_parent = tree.parent >= wp.int32(0)
        parent_offset = wp.int32(_MOTION_STRIDE) * wp.max(tree.parent, wp.int32(0))
        for _level in range(max_depth + wp.int32(1)):
            twist = rates + wp.where(
                has_parent, _load_motion(shared, wp.int32(first_base) + parent_offset), wp.spatial_vector()
            )
            coriolis = wp.where(
                has_parent, _load_motion(shared, wp.int32(second_base) + parent_offset), wp.spatial_vector()
            ) + spatial_cross(twist, rates)
            _store_spatial(shared, wp.int32(first_base) + wp.int32(_MOTION_STRIDE) * lane, twist)
            _store_spatial(shared, wp.int32(second_base) + wp.int32(_MOTION_STRIDE) * lane, coriolis)
            sync_tree()
        if tree.joint >= wp.int32(0) and not has_parent and _is_floating(tree.kind):
            root_velocity = twist
        momentum = wp.spatial_vector()
        if tree.joint >= wp.int32(0):
            inertia = _unpack_symmetric_mat66(
                _pack_transformed_body_inertia(local * body_x_com[tree.child], tree.mass, body_inertia[tree.child])
            )
            momentum = inertia * twist
            midpoint.body_momentum[tree.child] = momentum
            _store_spatial(
                shared,
                wp.int32(third_base) + wp.int32(_MOTION_STRIDE) * lane,
                inertia * coriolis + spatial_cross_dual(twist, momentum),
            )
        sync_tree()
        solve_forces(
            shared, tree, lane, dof_start, wp.int32(third_base), zero_generalized_force, zero_generalized_force, n
        )
        # The explicit step and its energy drift in the frame of a floating root, see
        # _explicit_step_drift_terms.
        frame = broadcast_spatial(shared, _floating_root_frame(root_velocity), lane)
        first_tree = wp.bool(True)
        if wp.static(forest):
            # Trees on fixed roots step in the frame at rest and hold no momentum to restore.
            first_tree = in_first_tree(tree.parent, lane, max_depth, joint_parent_local, joint_base)
            if not first_tree:
                frame = wp.spatial_vector()
        drift = wp.float32(0.0)
        energy = wp.float32(0.0)
        dissipation = wp.float32(0.0)
        velocity_com = wp.vec3(0.0)
        omega = wp.vec3(0.0)
        # A joint's own share of the step needs no parent: kick its rates and sum its twists.
        joint_velocity = wp.spatial_vector()
        joint_acceleration = wp.spatial_vector()
        joint_new_twist = wp.spatial_vector()
        if tree.joint >= wp.int32(0):
            for offset in range(tree.dof_count):
                dof = tree.qd_start + offset
                local_dof = dof - dof_start
                subspace = _load_motion(shared, wp.int32(motion_base) + wp.int32(_MOTION_STRIDE) * local_dof)
                rate = _load(shared, wp.int32(qd_base) + local_dof)
                acceleration = _load(shared, wp.int32(rhs_base) + local_dof)
                midpoint.joint_qd_mid[dof] = rate
                dissipation += _joint_dissipation(midpoint, dof, rate)
                joint_velocity += subspace * rate
                joint_acceleration += subspace * acceleration
                rate += acceleration * dt
                _store(shared, wp.int32(qd_base) + local_dof, rate)
                joint_qd[dof] = rate
                joint_new_twist += subspace * rate
        # The twists, accelerations, and Coriolis rates chain from the parents' stored values
        # at every level, see local_kinematics.
        new_twist = wp.spatial_vector()
        terms = _vec8()
        for _level in range(max_depth + wp.int32(1)):
            new_twist = (
                wp.where(has_parent, _load_motion(shared, wp.int32(first_base) + parent_offset), wp.spatial_vector())
                + joint_new_twist
            )
            child_acceleration = (
                wp.where(has_parent, _load_motion(shared, wp.int32(second_base) + parent_offset), wp.spatial_vector())
                + joint_acceleration
            )
            terms = _explicit_step_drift_terms(
                new_twist - dt * child_acceleration,
                child_acceleration,
                joint_velocity,
                joint_acceleration,
                tree.depth == wp.int32(0),
                frame,
                momentum,
                tree.mass,
                x_com,
                wp.where(has_parent, _load_motion(shared, wp.int32(third_base) + parent_offset), wp.spatial_vector()),
            )
            _store_spatial(shared, wp.int32(first_base) + wp.int32(_MOTION_STRIDE) * lane, new_twist)
            _store_spatial(shared, wp.int32(second_base) + wp.int32(_MOTION_STRIDE) * lane, child_acceleration)
            _store_spatial(
                shared,
                wp.int32(third_base) + wp.int32(_MOTION_STRIDE) * lane,
                wp.spatial_vector(terms[0], terms[1], terms[2], terms[3], terms[4], terms[5]),
            )
            sync_tree()
        if tree.joint >= wp.int32(0):
            drift = terms[6]
            energy = terms[7]
            body_velocity[tree.child] = new_twist
            omega = wp.spatial_bottom(new_twist)
            velocity_com = wp.spatial_top(new_twist) + wp.cross(omega, x_com)
        linear = wp.spatial_top(momentum)
        if not first_tree:
            linear = wp.vec3(0.0)
        totals = tree_sum(shared, wp.vec4(linear[0], linear[1], linear[2], drift), lane)
        target_linear_momentum = wp.vec3(totals[0], totals[1], totals[2])
        tree_energy = wp.float32(0.0)
        tree_dissipation = wp.float32(0.0)
        if wp.static(warps == 1):
            tree_energy = _sum_reduced_group_float(energy, wp.int32(width), subgroup_mask(wp.int32(width)))
            tree_dissipation = _sum_reduced_group_float(dissipation, wp.int32(width), subgroup_mask(wp.int32(width)))
        else:
            energies = tree_sum(shared, wp.vec4(energy, dissipation, 0.0, 0.0), lane)
            tree_energy = energies[0]
            tree_dissipation = energies[1]
        integrated = _explicit_step_drifts(totals[3], tree_energy, tree_dissipation, dt)
        if integrated:
            # Fast trees take the momentum-conserving midpoint step on the global workspace,
            # which also advances their coordinates, on the first warp.
            midpoint_lanes = wp.bool(True)
            if wp.static(warps > 1):
                midpoint_lanes = lane < wp.int32(_LANES)
            midpoint_tree = _MidpointTree()
            midpoint_tree.articulation = articulation
            midpoint_tree.lane = lane
            midpoint_tree.width = wp.int32(width)
            midpoint_tree.mask = subgroup_mask(wp.int32(width))
            midpoint_tree.max_depth = max_depth_all
            midpoint_tree.depth_start = depth_start
            midpoint_tree.order = depth_joint
            if midpoint_lanes:
                _restore_incoming_rates(midpoint_tree, joint_qd_start, midpoint, joint_qd)
                _midpoint_momentum_step(
                    midpoint_tree,
                    joint_type,
                    joint_parent,
                    joint_child,
                    joint_qd_start,
                    joint_s,
                    body_i_s,
                    midpoint,
                    dt,
                    wp.int32(_MIDPOINT_MAX_ITERATIONS),
                    joint_qd,
                    body_velocity,
                )
            if wp.static(warps > 1):
                sync_block()
            k = lane
            while k < n:
                _store(shared, wp.int32(qd_base) + k, joint_qd[dof_start + k])
                k += wp.int32(tree_threads)
        elif lane == wp.int32(0):
            midpoint.flag[articulation] = wp.int32(0)

        # Integrate the coordinates. Joints integrate on their own; a floating joint integrates
        # its child's pose, and a floating root's coordinates follow from it at once.
        chained = tree.joint >= wp.int32(0) and (integrated or not _is_floating(tree.kind))
        floating_child = tree.joint >= wp.int32(0) and not chained and tree.parent >= wp.int32(0)
        joint_transform = wp.transform_identity()
        world = wp.transform_identity()
        if chained:
            if not integrated:
                jcalc_integrate(
                    tree.parent,
                    tree.x_c,
                    tree.com,
                    tree.kind,
                    joint_q,
                    joint_qd,
                    zero_generalized_force,
                    tree.q_start,
                    tree.qd_start,
                    tree.lin,
                    tree.ang,
                    dt,
                    joint_q,
                    joint_qd,
                )
            joint_transform = jcalc_transform(
                tree.kind, joint_axis, tree.qd_start, tree.lin, tree.ang, joint_q, tree.q_start
            )
        elif tree.joint >= wp.int32(0):
            com_twist = wp.spatial_vector(velocity_com, omega)
            if tree.parent < wp.int32(0):
                # Move the root COM with its re-referenced velocity, see _carry_floating_root_twist.
                com_twist = _transport_root_twist(com_twist, dt)
            old = wp.transform(origin + wp.transform_get_translation(local), wp.transform_get_rotation(local))
            world = integrate_body_pose_from_com_twist(old, tree.com, com_twist, dt)
            if tree.parent < wp.int32(0):
                joint_transform = wp.transform_inverse(tree.x_p) * world * tree.x_c
                position = wp.transform_get_translation(joint_transform)
                rotation = wp.transform_get_rotation(joint_transform)
                for component in range(3):
                    joint_q[tree.q_start + component] = position[component]
                for component in range(4):
                    joint_q[tree.q_start + 3 + component] = rotation[component]

        # Frames about the new root COM in one pass root to leaf, which also poses the links,
        # then the motion subspaces and the rates. A floating root's rates still read the
        # motion subspaces of the start pose.
        root_twist = joint_twist(shared, tree, dof_start)
        local, origin, anchor = local_kinematics(
            shared,
            tree,
            lane,
            articulation,
            max_depth,
            joint_transform,
            world,
            floating_child,
            joint_q,
            body_x_com,
            articulation_origin,
            body_q_local,
            body_q_com,
            joint_anchor_local,
        )
        if wp.static(coupled):
            if tree.joint >= wp.int32(0) and wp.length_sq(held) > wp.float32(0.0):
                # The same impulses, about the origin this step moved.
                force = wp.spatial_top(held)
                held = wp.spatial_vector(force, wp.spatial_bottom(held) - wp.cross(origin - held_origin, force))
                bodies.reduced.carried_wrench[tree.child] = held
                bodies.reduced.deferred_wrench[tree.child] = -held
                bodies.reduced.biased_wrench[tree.child] = -held
        if tree.joint >= wp.int32(0):
            if chained:
                world = wp.transform(origin + wp.transform_get_translation(local), wp.transform_get_rotation(local))
            body_q[tree.child] = world
            slot = tree.child + wp.int32(1)
            rotation = wp.transform_get_rotation(world)
            bodies.position[slot] = wp.transform_get_translation(world) + wp.quat_rotate(rotation, tree.com)
            bodies.orientation[slot] = rotation
        if tree.joint >= wp.int32(0):
            jcalc_motion(
                tree.kind,
                joint_axis,
                joint_q,
                tree.lin,
                tree.ang,
                anchor,
                joint_qd,
                tree.q_start,
                tree.qd_start,
                joint_s_publish,
            )
            for offset in range(tree.dof_count):
                local_dof = tree.qd_start + offset - dof_start
                subspace = joint_s_publish[tree.qd_start + offset]
                joint_s[tree.qd_start + offset] = subspace
                _store_spatial(shared, wp.int32(motion_base) + wp.int32(_MOTION_STRIDE) * local_dof, subspace)
            body_i_s[tree.child] = _pack_transformed_body_inertia(
                local * body_x_com[tree.child], tree.mass, body_inertia[tree.child]
            )
        x_com = wp.transform_get_translation(local * body_x_com[tree.child])
        sync_tree()
        publish_rates(
            shared,
            tree,
            lane,
            dof_start,
            max_depth,
            x_com,
            dt,
            wp.bool(True),
            integrated,
            root_twist,
            target_linear_momentum,
            joint_axis,
            joint_q,
            joint_qd,
            joint_qd_public,
            joint_x_p,
            joint_qd_start,
            joint_s_publish,
            bodies,
            joint_parent_local,
            joint_base,
        )

    dense_substep_kernel.row_cache_shape = (row_cache_slots, row_cache_words)
    dense_substep_kernel.block_threads = threads
    dense_substep_kernel.block_trees = trees
    return dense_substep_kernel


def dense_substep_blockers(articulation) -> list[str]:
    """Return why :class:`DenseSubstep` cannot run a reduced articulation system; empty when it can."""
    reasons = []
    dense = articulation.system.dense
    if dense is None:
        reasons.append("the articulated-body backend is selected")
    elif dense.has_fallback:
        reasons.extend(dense.fallback_reasons)
    # Contacts that couple two trees are solved between the fused kernels, see
    # ReducedPhoenXArticulation._solve_cross_contacts. Contacts within one tree that its
    # block cannot own still need the articulated-body pair response.
    contact = articulation.contact_block_system
    if contact.requires_impulse_response and not contact.packed_internal_contacts:
        reasons.append("contacts within a tree that its block does not own")
    if articulation.loop_system.count:
        reasons.append("loop joints")
    if articulation.coupling_system is not None:
        reasons.append("mimic joints or joint equalities")
    if articulation.system.runtime_slots:
        reasons.append("runtime articulation slots")
    model = articulation.model
    if int(getattr(model, "particle_count", 0) or 0):
        reasons.append("deformable particles")
    count = int(model.articulation_count)
    start = model.articulation_start.numpy()[:count]
    end = model.articulation_end.numpy()[:count]
    if int((end - start).max(initial=0)) > 2 * _LANES:
        reasons.append(f"articulations with more than {2 * _LANES} joints")
    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    joint_type = model.joint_type.numpy()
    for first, last in zip(start, end, strict=True):
        children = set(joint_child[int(first) : int(last)].tolist())
        roots = [joint for joint in range(int(first), int(last)) if int(joint_parent[joint]) not in children]
        if any(int(joint_parent[joint]) >= 0 for joint in roots):
            reasons.append("roots attached to a body")
            break
        # Frames follow the first root; further roots must be fixed to the world.
        if any(int(joint_type[joint]) in (int(JointType.FREE), int(JointType.DISTANCE)) for joint in roots[1:]):
            reasons.append("a floating root that is not its block's first joint")
            break
    return reasons


class DenseSubstep:
    """Fused substep kernels for dense reduced trees whose contacts are all private.

    Args:
        articulation: The :class:`ReducedPhoenXArticulation` whose dense
            operator holds every tree.
    """

    def __init__(self, articulation):
        self.articulation = articulation
        self.system = articulation.system
        contact = articulation.contact_block_system
        if contact.requires_impulse_response:
            # Contacts between trees are solved between the kernels with the links' responses
            # from the dense factor, and the relax kernel applies the collected link impulses.
            contact.flush_fallback = False
            reduced = articulation.bodies.reduced
            model = articulation.model
            path = max(bucket.path_capacity for bucket in self.system.dense.buckets)
            reduced.link_response = 1
            reduced.link_path = wp.zeros((int(model.body_count), path), dtype=wp.spatial_vector, device=model.device)
            reduced.link_path_dof = wp.full((int(model.body_count), path), -1, dtype=wp.int32, device=model.device)
        self.dense = self.system.dense
        self.contact = articulation.contact_block_system
        # The relax step gathers the contact rows at the pose the next biased step starts
        # from: (substep dt, contact ingest count) of that gather, or None.
        self._gathered_rows = None
        # Packed per-DOF joint parameters; SolverPhoenX.notify_model_changed refreshes them.
        self._dof_parameters = wp.zeros(
            (max(1, int(articulation.model.joint_dof_count)), _DOF_PARAMETERS),
            dtype=wp.float32,
            device=articulation.model.device,
        )
        self.refresh_joint_parameters()
        # Blocks that hold several trees, see _get_reduced_model.
        model = articulation.model
        count = int(model.articulation_count)
        starts = model.articulation_start.numpy()[:count]
        ends = model.articulation_end.numpy()[:count]
        parents = model.joint_parent.numpy()
        self.forest = any(
            int(np.count_nonzero(parents[start:end] < 0)) > 1 for start, end in zip(starts, ends, strict=True)
        )

    def refresh_joint_parameters(self) -> None:
        """Repack the joint parameters after the model's joint properties changed."""
        model = self.articulation.model
        wp.launch(
            _pack_dof_parameters_kernel,
            dim=self._dof_parameters.shape[0],
            inputs=[
                model.joint_target_ke,
                model.joint_target_kd,
                model.joint_target_mode,
                model.joint_limit_lower,
                model.joint_limit_upper,
                model.joint_limit_ke,
                model.joint_limit_kd,
                model.joint_damping,
                model.joint_armature,
                model.joint_effort_limit,
            ],
            outputs=[self._dof_parameters],
            device=model.device,
        )

    def _row_cache(self, bucket, shape) -> wp.array:
        """Return the bucket's cache of formed contact rows, shared by its kernels."""
        caches = self.__dict__.setdefault("_row_caches", {})
        rows = int(bucket.articulations.shape[0]) * int(shape[0])
        key = id(bucket)
        cache = caches.get(key)
        if cache is None or cache.shape[0] < rows or cache.shape[1] < int(shape[1]):
            words = max(int(shape[1]), 0 if cache is None else cache.shape[1])
            cache = wp.empty((rows, words), dtype=wp.float32, device=self.articulation.model.device)
            caches[key] = cache
        return cache

    def _launch(self, world, dt: float, *, relax: bool, reuse_factor: bool = False, reuse_rows: bool = False) -> None:
        articulation = self.articulation
        model = articulation.model
        system = self.system
        dense = self.dense
        contact = self.contact
        state = articulation.state
        control = articulation.control
        contacts_active = bool(world._reduced_contacts_active_this_step and world.max_contact_columns > 0)
        iterations = world._active_velocity_iterations if relax else world.solver_iterations
        for bucket in dense.buckets:
            kernel = make_dense_substep_kernel(
                bucket.max_dofs,
                bucket.joint_capacity,
                bucket.entry_capacity,
                bucket.path_capacity,
                bucket.subtree_capacity,
                contact.patch_rows,
                relax,
                articulation.external_rigid_rows,
                contact.internal_rows,
                self.forest,
                contact.requires_impulse_response,
            )
            blocks = (bucket.articulations.shape[0] + kernel.block_trees - 1) // kernel.block_trees
            wp.launch(
                kernel,
                dim=blocks * kernel.block_threads,
                block_dim=kernel.block_threads,
                inputs=[
                    bucket.articulations,
                    wp.float32(dt),
                    wp.float32(world.sor_boost),
                    wp.int32(iterations),
                    wp.bool(contacts_active),
                    wp.bool(reuse_factor),
                    wp.bool(reuse_rows),
                    model.joint_type,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_q_start,
                    model.joint_qd_start,
                    model.joint_target_q_start,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_axis,
                    model.joint_dof_dim,
                    model.body_com,
                    model.body_mass,
                    model.body_inertia,
                    model.body_world,
                    model.gravity,
                    control.joint_f,
                    control.joint_target_q,
                    control.joint_target_qd,
                    state.joint_q,
                    state.joint_qd,
                    state.body_q,
                    state.body_f,
                    system.joint_qd_internal,
                    system.joint_factor_diagonal,
                    system.joint_implicit_force,
                    system.joint_drive_error,
                    system.joint_drive_bound,
                    system.joint_s,
                    system.body_i_s,
                    dense.motion,
                    dense.body_inertia,
                    system.body_x_com,
                    system.articulation_origin,
                    system.body_q_local,
                    system.body_q_com,
                    system.joint_anchor_local,
                    system.joint_s_publish,
                    system.zero_generalized_force,
                    system.body_velocity,
                    system.bind_midpoint_state(state),
                    wp.int32(system.advance_max_depth),
                    system.advance_articulation_depth_start,
                    system.advance_articulation_depth_joint,
                    dense.template_joint_start,
                    dense.template_max_depth,
                    dense.joint_parent_local,
                    dense.joint_depth,
                    dense.template_image,
                    dense.template_image_start,
                    dense.data,
                    contact.schedule_section_end,
                    contact.schedule_columns,
                    world._contact_cols,
                    world._contact_container,
                    world._active_contact_views(),
                    contact.point_count,
                    contact.row_count,
                    contact.point_contact,
                    contact.point_column,
                    contact.point0,
                    contact.point1,
                    contact.normal,
                    contact.tangent0,
                    contact.row_body,
                    contact.row_wrench,
                    contact.row_body_pair,
                    contact.row_wrench_pair,
                    contact.row_velocity,
                    contact.patch_lambda,
                    contact.normal_load,
                    contact.point_twist,
                    contact.point_coupling,
                    self._row_cache(bucket, kernel.row_cache_shape),
                    self._dof_parameters,
                    articulation.bodies,
                ],
                device=model.device,
            )
        if contact.dynamic_external_owner:
            wp.launch(
                _combine_shared_external_kernel,
                dim=int(model.body_count) + 1,
                inputs=[articulation.bodies],
                device=model.device,
            )

    def biased(self, world, dt: float, *, reuse_factor: bool) -> None:
        """Advance every tree through the biased solve, the velocity-product step, and publication.

        ``reuse_factor`` starts from the frames and factor of a relax step at the same pose;
        trees whose implicit joint diagonal changed refactor. The contact rows that relax
        step gathered are reused too when the contacts and the substep ``dt``, which
        scales their biases, are unchanged since.
        """
        reuse_rows = reuse_factor and self._gathered_rows == (float(dt), world._contact_ingest_count)
        self._gathered_rows = None
        self._launch(world, dt, relax=False, reuse_factor=reuse_factor, reuse_rows=reuse_rows)

    def relax(self, world, dt: float) -> None:
        """Refactor at the integrated pose, apply the bias-free contact correction, and store the factor."""
        self._launch(world, dt, relax=True)
        if world._reduced_contacts_active_this_step and world.max_contact_columns > 0:
            self._gathered_rows = (float(dt), world._contact_ingest_count)


__all__ = [
    "CHUNK_POINTS",
    "PACKED_CHUNK_POINTS",
    "PATCH_CHUNK_POINTS",
    "DenseSubstep",
    "dense_substep_blockers",
    "make_dense_substep_kernel",
]
