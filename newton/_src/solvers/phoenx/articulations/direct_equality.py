# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mechanism-wide maximal-coordinate equality solves for PhoenX."""

from __future__ import annotations

import functools
from collections import deque
from dataclasses import dataclass

import numpy as np
import warp as wp

from newton._src.sim import JointTargetMode, JointType, Model
from newton._src.sim.articulation import (
    invert_2d_rotational_dofs,
    invert_3d_rotational_dofs,
    reciprocal_3d_rotational_axes,
    transform_2d_rotational_axes,
    transform_3d_rotational_axes,
)
from newton._src.solvers.phoenx.access_mode import ACCESS_MODE_STATIC
from newton._src.solvers.phoenx.articulations.fixed_pattern_llt import (
    FixedPatternPanelLLT,
    any_panel_subgroup,
    make_subgroup_panel_solve_func,
    packed_lower_size,
    sync_panel_subgroup,
)
from newton._src.solvers.phoenx.articulations.reduced_loop import (
    _body_origin_transform,
    _quat_log,
    _set_angular_row,
)
from newton._src.solvers.phoenx.body import BodyContainer, mat33_from_sym6
from newton._src.solvers.phoenx.constraints.constraint_container import (
    DEFAULT_DAMPING_RATIO,
    DEFAULT_HERTZ_LINEAR,
    soft_constraint_coefficients,
)
from newton._src.solvers.phoenx.helpers.math_helpers import (
    create_orthonormal,
    extract_rotation_angle,
    revolution_tracker_angle,
    revolution_tracker_update,
)
from newton._src.solvers.phoenx.mass_splitting.copy_state import CopyStateContainer, copy_state_container_zeros
from newton._src.solvers.phoenx.solver_config import PHOENX_FRICTION_SLIP_VELOCITY

_MAX_ROWS = 6

# Dynamic rows retain a conservative pivot floor. Full-rank structural rows
# use a near-epsilon floor for accuracy, while symbolically redundant systems
# use a smaller floor that preserves the pseudoinverse-limit contact response.
# Repeated body-pair constraints can be inconsistent, so they retain the
# stronger sqrt(epsilon) floor needed for reliable FP32 Cholesky.
_FP32_BASE_REGULARIZATION = 3.0e-6
_FP32_STRUCTURAL_REGULARIZATION = 3.0e-7
_FP32_RANK_REGULARIZATION = 1.0e-5
_FP32_REPEATED_PAIR_REGULARIZATION = float(np.sqrt(np.finfo(np.float32).eps))
_DIRECT_BAUMGARTE = wp.constant(0.2)
# Joint limits beyond this magnitude are unbounded, as in the D6 inequality rows.
_LIMIT_FINITE = 1.0e5
# Generalized mass of an active limit row: its compliance is negligible beside
# any physical mobility, so the row holds the bound exactly.
_LIMIT_ROW_MASS = wp.constant(wp.float32(1.0e10))
_DIRECT_RELAX_RESIDUAL_TOLERANCE = 1.0e-4
_PANEL_BLOCK_SIZE = 16
_WIDE_PANEL_BLOCK_SIZE = 32
_WIDE_PANEL_MIN_ROWS = 1024
_WIDE_PANEL_CYCLE_SCALE = 4


@dataclass(frozen=True)
class DirectEqualityTopology:
    """Immutable host topology for the mechanism equality systems."""

    joints: np.ndarray
    row_joint: np.ndarray
    row_local: np.ndarray
    row_dynamic: np.ndarray
    row_dof: np.ndarray
    dimensions: tuple[int, ...]
    permutation: np.ndarray
    mechanism_row_start: np.ndarray
    mechanism_requires_rank_floor: tuple[bool, ...]
    mechanism_has_repeated_pair: tuple[bool, ...]
    mechanism_cycle_count: tuple[int, ...]
    mechanism_has_cycle: tuple[bool, ...]
    body_row_start: np.ndarray
    body_rows: np.ndarray


def _build_body_row_wrench_descriptors(
    topology: DirectEqualityTopology,
    joint_to_structural: np.ndarray,
    joint_parent: np.ndarray,
    joint_child: np.ndarray,
    structural_count: int,
) -> np.ndarray:
    """Cache endpoint addresses without changing body incidence order.

    Row wrenches are stored local-major, so a row's flat address is
    ``local * structural_count + structural``.
    """
    rows = topology.body_rows
    joints = topology.row_joint[rows]
    bodies = np.repeat(
        np.arange(len(topology.body_row_start) - 1, dtype=np.int32),
        np.diff(topology.body_row_start),
    )
    parent = joint_parent[joints] + 1
    child = joint_child[joints] + 1
    if not np.all((bodies == parent) | (bodies == child)):
        raise ValueError("Equality body incidence must reference a joint endpoint")
    source = topology.row_local[rows] * structural_count + joint_to_structural[joints]
    side = (bodies != parent).astype(np.int32)
    return np.column_stack((rows, source * 2 + side)).astype(np.int32)


def _select_panel_block_size(
    topology: DirectEqualityTopology,
    joint_parent: np.ndarray,
    joint_child: np.ndarray,
    inverse_mass: np.ndarray,
) -> int:
    """Select wider panels only for one large, loop-dense mechanism."""
    if len(topology.dimensions) != 1 or topology.dimensions[0] < _WIDE_PANEL_MIN_ROWS:
        return _PANEL_BLOCK_SIZE

    joints = topology.joints
    dynamic_bodies: set[int] = set()
    anchored = False
    for joint_np in joints:
        joint = int(joint_np)
        for body in (int(joint_parent[joint]), int(joint_child[joint])):
            if body >= 0 and inverse_mass[body] > 0.0:
                dynamic_bodies.add(body)
            else:
                anchored = True

    free_modes = 0 if anchored else 1
    cycle_rank = max(0, len(joints) - len(dynamic_bodies) + free_modes)
    if dynamic_bodies and _WIDE_PANEL_CYCLE_SCALE * cycle_rank >= len(dynamic_bodies):
        return _WIDE_PANEL_BLOCK_SIZE
    return _PANEL_BLOCK_SIZE


def _generic_d6_constraint_bases(
    model: Model,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute orthonormal complements of generic D6 free-axis spans."""
    joint_count = int(model.joint_count)
    linear_axes = np.zeros((joint_count, 3, 3), dtype=np.float32)
    angular_axes = np.zeros((joint_count, 3, 3), dtype=np.float32)
    linear_count = np.zeros(joint_count, dtype=np.int32)
    angular_count = np.zeros(joint_count, dtype=np.int32)
    structural_count = np.zeros(joint_count, dtype=np.int32)

    joint_type = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    model_axes = np.asarray(model.joint_axis.numpy(), dtype=np.float32)
    qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
    dof_dim = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int32)
    lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float32)
    upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float32)

    def complement(free_axes: list[np.ndarray], joint: int, label: str) -> np.ndarray:
        normalized = []
        for axis in free_axes:
            length = float(np.linalg.norm(axis))
            if length <= 1.0e-12:
                raise NotImplementedError(f"Generic D6 joint {joint} has a zero-length free {label} axis.")
            normalized.append(axis / length)
        if not normalized:
            return np.eye(3, dtype=np.float32)
        matrix = np.asarray(normalized, dtype=np.float64)
        rank = int(np.linalg.matrix_rank(matrix, tol=1.0e-6))
        if rank != len(normalized):
            raise NotImplementedError(f"Generic D6 joint {joint} has linearly dependent free {label} axes.")
        _u, _singular, vh = np.linalg.svd(matrix, full_matrices=True)
        basis = vh[rank:].astype(np.float32)
        for basis_index, row in enumerate(basis):
            pivot = int(np.argmax(np.abs(row)))
            if row[pivot] < 0.0:
                basis[basis_index] = -row
        return basis

    common_rows = np.isin(
        joint_type,
        (
            int(JointType.BALL),
            int(JointType.D6),
            int(JointType.FIXED),
            int(JointType.PRISMATIC),
            int(JointType.REVOLUTE),
            int(JointType.ROD),
        ),
    )
    rods = np.flatnonzero(common_rows & (joint_type == int(JointType.ROD)))
    # Rod DoFs are material-property slots rather than free motion axes. Emit
    # its complete material frame as common D6 rows, with the anchor +Z
    # material tangent first: stretch, two shears, then twist, two bends.
    linear_axes[rods] = np.eye(3, dtype=np.float32)[[2, 0, 1]]
    angular_axes[rods] = np.eye(3, dtype=np.float32)[[2, 0, 1]]
    linear_count[rods] = 3
    angular_count[rods] = 3
    structural_count[rods] = 6

    # The bases depend only on a joint's free axes. Replicated robots repeat a
    # few configurations thousands of times: group the joints by their free
    # axes and solve each group once, in the order of its first joint, so an
    # invalid joint still reports the lowest such joint index.
    others = np.flatnonzero(common_rows & (joint_type != int(JointType.ROD)))
    if len(others) == 0:
        return linear_axes, angular_axes, linear_count, angular_count, structural_count
    slot = np.arange(3, dtype=np.int64)
    # One padding entry keeps the gathers valid for joints without DoFs, also in a model without any.
    padded_lower = np.append(lower, np.float32(1.0))
    padded_upper = np.append(upper, np.float32(0.0))
    padded_axes = np.concatenate([model_axes.reshape(-1, 3), np.zeros((1, 3), dtype=np.float32)])
    signature = []
    for offset, count in (
        (qd_start[others], dof_dim[others, 0]),
        (qd_start[others] + dof_dim[others, 0], dof_dim[others, 1]),
    ):
        dofs = offset[:, None].astype(np.int64) + slot[None, :]
        present = slot[None, :] < count[:, None]
        safe = np.where(present, dofs, len(lower))
        free = present & (padded_lower[safe] <= padded_upper[safe])
        signature.append(free.astype(np.float32))
        signature.append(np.where(free[:, :, None], padded_axes[safe], np.float32(0.0)).reshape(len(others), 9))
    keys = np.ascontiguousarray(np.concatenate(signature, axis=1))
    _unique, first, inverse = np.unique(
        keys.view(np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))).ravel(),
        return_index=True,
        return_inverse=True,
    )
    inverse = inverse.ravel()
    by_group = others[np.argsort(inverse, kind="stable")]
    group_end = np.cumsum(np.bincount(inverse, minlength=len(first)))
    for group in np.argsort(first, kind="stable"):
        joint = int(others[first[group]])
        members = by_group[(group_end[group - 1] if group > 0 else 0) : group_end[group]]
        start = int(qd_start[joint])
        n_linear = int(dof_dim[joint, 0])
        n_angular = int(dof_dim[joint, 1])
        free_linear = [
            model_axes[start + axis]
            for axis in range(n_linear)
            if float(lower[start + axis]) <= float(upper[start + axis])
        ]
        angular_start = start + n_linear
        free_angular = [
            model_axes[angular_start + axis]
            for axis in range(n_angular)
            if float(lower[angular_start + axis]) <= float(upper[angular_start + axis])
        ]
        locked_linear = complement(free_linear, joint, "linear")
        locked_angular = complement(free_angular, joint, "angular")
        linear_count[members] = len(locked_linear)
        angular_count[members] = len(locked_angular)
        linear_axes[members, : len(locked_linear)] = locked_linear
        angular_axes[members, : len(locked_angular)] = locked_angular
        if len(locked_angular) == 1:
            # The Cardan axes belong to the parent and child frames, respectively.
            free = np.asarray(free_angular)
            angular_axes[members, 1:] = free / np.linalg.norm(free, axis=1, keepdims=True)
        elif len(locked_angular) == 2:
            angular_axes[members, 2] = np.cross(locked_angular[0], locked_angular[1])
        structural_count[members] = len(locked_linear) + len(locked_angular)

    return linear_axes, angular_axes, linear_count, angular_count, structural_count


def _drive_dof_masks(model: Model) -> tuple[np.ndarray, np.ndarray]:
    """Return active and finite-effort implicit-drive masks per DoF."""
    target_mode = np.asarray(model.joint_target_mode.numpy(), dtype=np.int32)
    target_ke = np.asarray(model.joint_target_ke.numpy(), dtype=np.float32)
    target_kd = np.asarray(model.joint_target_kd.numpy(), dtype=np.float32)
    effort = np.asarray(model.joint_effort_limit.numpy(), dtype=np.float32)
    gear = np.asarray(model.joint_gear.numpy(), dtype=np.float32)
    position = (target_mode == int(JointTargetMode.POSITION)) | (target_mode == int(JointTargetMode.POSITION_VELOCITY))
    velocity = target_mode == int(JointTargetMode.VELOCITY)
    active = (position & (target_ke > 0.0)) | (velocity & (target_kd > 0.0))
    reflected_limit = gear.astype(np.float64) * effort
    unlimited = (reflected_limit == 0.0) | ~np.isfinite(reflected_limit) | (np.abs(reflected_limit) > 1.0e18)
    bounded = active & ~unlimited
    return active, bounded


def _axial_joint_dofs(
    joint_type: np.ndarray,
    joint_dof_start: np.ndarray,
    dof_count: int,
    excluded: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the axial-joint mask plus valid joint and DoF indices."""
    axial = (joint_type == int(JointType.REVOLUTE)) | (joint_type == int(JointType.PRISMATIC))
    if excluded is not None:
        axial &= ~excluded
    joints = np.flatnonzero(axial)
    dofs = joint_dof_start[joints]
    valid = (dofs >= 0) & (dofs < dof_count)
    return axial, joints[valid], dofs[valid]


def _dynamic_joint_masks(
    model: Model,
    joint_dof_start: np.ndarray,
    excluded: np.ndarray,
    drive_dof: np.ndarray,
    bounded_dof: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return scalar dynamics, direct-drive, and bounded-drive joint masks."""
    joint_count = int(model.joint_count)
    joint_type = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
    dof_dim = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int32)
    lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float32)
    upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float32)
    armature = np.asarray(model.joint_armature.numpy(), dtype=np.float32)
    damping = np.asarray(model.joint_damping.numpy(), dtype=np.float32)
    dynamic = np.zeros(joint_count, dtype=bool)
    direct_drive = np.zeros(joint_count, dtype=bool)
    bounded_drive = np.zeros(joint_count, dtype=bool)
    axial, axial_joints, axial_dofs = _axial_joint_dofs(joint_type, joint_dof_start, len(armature), excluded)
    direct_drive[axial_joints] = drive_dof[axial_dofs]
    bounded_drive[axial_joints] = bounded_dof[axial_dofs]
    dynamic[axial_joints] = (armature[axial_dofs] > 0.0) | (damping[axial_dofs] > 0.0) | drive_dof[axial_dofs]

    for joint in np.flatnonzero(~excluded & ~axial & (joint_type == int(JointType.D6))):
        start = int(qd_start[joint])
        count = int(dof_dim[joint, 0] + dof_dim[joint, 1])
        candidates = tuple(
            dof
            for dof in range(start, start + count)
            if float(lower[dof]) <= float(upper[dof]) and 0 <= dof < len(armature)
        )
        direct_drive[joint] = any(drive_dof[dof] for dof in candidates)
        bounded_drive[joint] = any(bounded_dof[dof] for dof in candidates)
        dynamic[joint] = any(
            float(armature[dof]) > 0.0 or float(damping[dof]) > 0.0 or drive_dof[dof] for dof in candidates
        )
    return dynamic, direct_drive, bounded_drive


def _direct_limit_dof_mask(model: Model, excluded: np.ndarray) -> np.ndarray:
    """Return the finitely limited D6 DoFs that exact mechanisms solve as rows.

    An active bound is enforced against the mechanism's constrained mobility.
    A separate inequality sweep with free-body masses fights the mechanism
    projection and diverges on light links, such as chain pins with lateral play.
    """
    mask = np.zeros(int(model.joint_dof_count), dtype=bool)
    joint_type = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
    dof_dim = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int32)
    lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float32)
    upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float32)
    for joint in np.flatnonzero(~excluded & (joint_type == int(JointType.D6))):
        start = int(qd_start[joint])
        for dof in range(start, start + int(dof_dim[joint, 0] + dof_dim[joint, 1])):
            finite = lower[dof] > -_LIMIT_FINITE or upper[dof] < _LIMIT_FINITE
            mask[dof] = bool(finite and lower[dof] <= upper[dof])
    return mask


def _active_dynamic_dofs(
    model: Model,
    joint_dof_start: np.ndarray,
    excluded: np.ndarray,
    drive_dof: np.ndarray,
) -> tuple[tuple[int, ...], ...]:
    """Return free DoFs whose armature or passive damping needs a direct row."""
    joint_count = int(model.joint_count)
    armature = np.asarray(model.joint_armature.numpy(), dtype=np.float32)
    damping = np.asarray(model.joint_damping.numpy(), dtype=np.float32)
    joint_type = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
    dof_dim = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int32)
    lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float32)
    upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float32)
    result: list[tuple[int, ...]] = [()] * joint_count
    axial, axial_joints, axial_dofs = _axial_joint_dofs(joint_type, joint_dof_start, len(armature), excluded)
    active = (armature[axial_dofs] > 0.0) | (damping[axial_dofs] > 0.0) | drive_dof[axial_dofs]
    for joint, dof in zip(axial_joints[active], axial_dofs[active], strict=True):
        result[int(joint)] = (int(dof),)

    multi_axis = np.isin(joint_type, (int(JointType.BALL), int(JointType.D6)))
    for joint in np.flatnonzero(~excluded & ~axial & multi_axis):
        start = int(qd_start[joint])
        count = int(dof_dim[joint, 0] + dof_dim[joint, 1])
        result[joint] = tuple(
            dof
            for dof in range(start, start + count)
            if float(lower[dof]) <= float(upper[dof])
            and 0 <= dof < len(armature)
            and (
                float(armature[dof]) > 0.0
                or float(damping[dof]) > 0.0
                or (joint_type[joint] == int(JointType.D6) and drive_dof[dof])
            )
        )
    return tuple(result)


def build_fixed_row_topology(
    model: Model,
    structural_row_counts: np.ndarray,
    dynamic_joint_dofs: tuple[tuple[int, ...], ...],
) -> DirectEqualityTopology:
    """Give every joint its own block of ``_MAX_ROWS`` rows, row ``joint * _MAX_ROWS + local``.

    Local block solves never factor mechanisms, so rows need no mechanism order. Fixed blocks
    let joints created at runtime fill their rows in place; unused rows stay zero.
    """
    joint_count = int(model.joint_count)
    row_joint = np.repeat(np.arange(joint_count, dtype=np.int32), _MAX_ROWS)
    row_local = np.tile(np.arange(_MAX_ROWS, dtype=np.int32), joint_count)
    row_dynamic = np.zeros(len(row_joint), dtype=bool)
    row_dof = np.full(len(row_joint), -1, dtype=np.int32)
    for joint, dofs in enumerate(dynamic_joint_dofs):
        for index, dof in enumerate(dofs):
            local = int(structural_row_counts[joint]) + index
            if local >= _MAX_ROWS:
                raise ValueError(f"joint {joint} requires more than {_MAX_ROWS} direct rows")
            row_dynamic[joint * _MAX_ROWS + local] = True
            row_dof[joint * _MAX_ROWS + local] = dof
    parent = np.asarray(model.joint_parent.numpy(), dtype=np.int32)[row_joint] + 1
    child = np.asarray(model.joint_child.numpy(), dtype=np.int32)[row_joint] + 1
    rows = np.arange(len(row_joint), dtype=np.int32)
    endpoint_body = np.concatenate((parent, np.where(child != parent, child, 0)))
    endpoint_row = np.concatenate((rows, rows))
    keep = endpoint_body > 0
    order = np.lexsort((endpoint_row[keep], endpoint_body[keep]))
    body_rows = endpoint_row[keep][order]
    counts = np.bincount(endpoint_body[keep], minlength=int(model.body_count) + 1)
    body_row_start = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    return DirectEqualityTopology(
        joints=np.arange(joint_count, dtype=np.int32),
        row_joint=row_joint,
        row_local=row_local,
        row_dynamic=row_dynamic,
        row_dof=row_dof,
        dimensions=(len(row_joint),),
        permutation=rows,
        mechanism_row_start=np.asarray([0, len(row_joint)], dtype=np.int32),
        mechanism_requires_rank_floor=(False,),
        mechanism_has_repeated_pair=(False,),
        mechanism_cycle_count=(0,),
        mechanism_has_cycle=(False,),
        body_row_start=body_row_start,
        body_rows=body_rows.astype(np.int32),
    )


def build_direct_equality_topology(
    model: Model,
    *,
    excluded_joint_mask: np.ndarray | None = None,
    dynamic_joint_mask: np.ndarray | None = None,
    dynamic_joint_dofs: tuple[tuple[int, ...], ...] | None = None,
    structural_row_counts: np.ndarray | None = None,
) -> DirectEqualityTopology:
    """Find disconnected maximal-coordinate mechanisms and their equality rows."""
    body_count = int(model.body_count)
    joint_count = int(model.joint_count)
    if structural_row_counts is None:
        _lin_axes, _ang_axes, _lin_count, _ang_count, structural_counts = _generic_d6_constraint_bases(model)
    else:
        structural_counts = np.asarray(structural_row_counts, dtype=np.int32)
    if structural_counts.shape != (joint_count,):
        raise ValueError(f"structural_row_counts must have shape ({joint_count},), got {structural_counts.shape}")
    joint_parent = np.asarray(model.joint_parent.numpy(), dtype=np.int32)
    joint_child = np.asarray(model.joint_child.numpy(), dtype=np.int32)
    enabled = (
        np.asarray(model.joint_enabled.numpy(), dtype=bool)
        if model.joint_enabled is not None
        else np.ones(joint_count, dtype=bool)
    )
    excluded = (
        np.asarray(excluded_joint_mask, dtype=bool)
        if excluded_joint_mask is not None
        else np.zeros(joint_count, dtype=bool)
    )
    if excluded.shape != (joint_count,):
        raise ValueError(f"excluded_joint_mask must have shape ({joint_count},), got {excluded.shape}")
    dynamic_rows = (
        np.asarray(dynamic_joint_mask, dtype=bool)
        if dynamic_joint_mask is not None
        else np.zeros(joint_count, dtype=bool)
    )
    if dynamic_rows.shape != (joint_count,):
        raise ValueError(f"dynamic_joint_mask must have shape ({joint_count},), got {dynamic_rows.shape}")
    dynamic_dofs = dynamic_joint_dofs if dynamic_joint_dofs is not None else tuple(() for _ in range(joint_count))
    if len(dynamic_dofs) != joint_count:
        raise ValueError(f"dynamic_joint_dofs must contain {joint_count} entries, got {len(dynamic_dofs)}")

    inverse_mass = np.asarray(model.body_inv_mass.numpy(), dtype=np.float32)
    dynamic = inverse_mass > 0.0
    parent = np.arange(body_count, dtype=np.int32)

    def find(body: int) -> int:
        root = body
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[body]) != body:
            next_body = int(parent[body])
            parent[body] = root
            body = next_body
        return root

    def union(body0: int, body1: int) -> None:
        root0 = find(body0)
        root1 = find(body1)
        if root0 == root1:
            return
        if root0 < root1:
            parent[root1] = root0
        else:
            parent[root0] = root1

    structural: list[int] = []
    for joint in range(joint_count):
        if excluded[joint] or not enabled[joint] or int(structural_counts[joint]) == 0:
            continue
        body0 = int(joint_parent[joint])
        body1 = int(joint_child[joint])
        if body0 >= 0 and body1 >= 0 and dynamic[body0] and dynamic[body1]:
            union(body0, body1)
        structural.append(joint)

    mechanisms: dict[int, list[int]] = {}
    for joint in structural:
        endpoints = (int(joint_parent[joint]), int(joint_child[joint]))
        dynamic_endpoints = [body for body in endpoints if body >= 0 and dynamic[body]]
        if not dynamic_endpoints:
            continue
        root = find(dynamic_endpoints[0])
        mechanisms.setdefault(root, []).append(joint)

    ordered_mechanisms = sorted(mechanisms.values(), key=min)
    mechanism_requires_rank_floor: list[bool] = []
    mechanism_has_repeated_pair: list[bool] = []
    mechanism_cycle_count: list[int] = []
    mechanism_has_cycle: list[bool] = []
    for joints in ordered_mechanisms:
        dynamic_bodies: set[int] = set()
        endpoint_pairs: set[tuple[int, int]] = set()
        repeated_pair = False
        anchored = False
        structural_rows = 0
        for joint in joints:
            body0 = int(joint_parent[joint])
            body1 = int(joint_child[joint])
            dynamic_bodies.update(body for body in (body0, body1) if body >= 0 and dynamic[body])
            anchored = anchored or body0 < 0 or body1 < 0
            pair = (min(body0, body1), max(body0, body1))
            repeated_pair = repeated_pair or pair in endpoint_pairs
            endpoint_pairs.add(pair)
            structural_rows += int(structural_counts[joint])
        # An anchored component has 6n generalized rigid-body directions; a
        # floating one has six free rigid modes. Repeated body pairs also imply
        # dependent rows for every supported structural joint combination.
        # Cyclic body graphs can become geometrically near-dependent even when
        # their nominal row count remains below the rigid-body rank.
        maximum_rank = max(0, 6 * len(dynamic_bodies) - (0 if anchored else 6))
        tree_edges = max(0, len(dynamic_bodies) - (0 if anchored else 1))
        cycle_count = max(0, len(joints) - tree_edges)
        mechanism_requires_rank_floor.append(repeated_pair or structural_rows > maximum_rank)
        mechanism_has_repeated_pair.append(repeated_pair)
        mechanism_cycle_count.append(cycle_count)
        mechanism_has_cycle.append(cycle_count > 0)

    row_joint: list[int] = []
    row_local: list[int] = []
    row_dynamic: list[bool] = []
    row_dof: list[int] = []
    mechanism_row_start = [0]
    ordered_joints: list[int] = []
    for joints in ordered_mechanisms:
        for joint in sorted(joints):
            ordered_joints.append(joint)
            for local_row in range(int(structural_counts[joint])):
                row_joint.append(joint)
                row_local.append(local_row)
                row_dynamic.append(False)
                row_dof.append(-1)
            for dynamic_index, dof in enumerate(dynamic_dofs[joint]):
                local_row = int(structural_counts[joint]) + dynamic_index
                if local_row >= _MAX_ROWS:
                    raise ValueError(f"joint {joint} requires more than {_MAX_ROWS} direct rows")
                row_joint.append(joint)
                row_local.append(local_row)
                row_dynamic.append(True)
                row_dof.append(dof)
        mechanism_row_start.append(len(row_joint))

    body_rows_lists: list[list[int]] = [[] for _ in range(body_count + 1)]
    for row, joint in enumerate(row_joint):
        body0 = int(joint_parent[joint]) + 1
        body1 = int(joint_child[joint]) + 1
        if body0 > 0:
            body_rows_lists[body0].append(row)
        if body1 > 0 and body1 != body0:
            body_rows_lists[body1].append(row)
    body_row_start = [0]
    body_rows: list[int] = []
    for rows in body_rows_lists:
        body_rows.extend(rows)
        body_row_start.append(len(body_rows))

    permutation: list[int] = []
    permutation_cache: dict[tuple[tuple[int, ...], ...], tuple[int, ...]] = {}
    for mechanism in range(len(ordered_mechanisms)):
        start = mechanism_row_start[mechanism]
        end = mechanism_row_start[mechanism + 1]
        dimension = end - start
        body_labels: dict[int, int] = {}
        row_signature: list[tuple[int, ...]] = []
        for row in range(start, end):
            joint = row_joint[row]
            labels: list[int] = []
            for body in (int(joint_parent[joint]), int(joint_child[joint])):
                if body < 0 or not dynamic[body]:
                    continue
                if body not in body_labels:
                    body_labels[body] = len(body_labels)
                labels.append(body_labels[body])
            row_signature.append(tuple(sorted(labels)))
        signature = tuple(row_signature)
        mechanism_order = permutation_cache.get(signature)
        if mechanism_order is None:
            adjacency = [set() for _ in range(dimension)]
            row_bodies = [set(labels) for labels in signature]
            for row in range(dimension):
                for column in range(row):
                    if row_bodies[row].intersection(row_bodies[column]):
                        adjacency[row].add(column)
                        adjacency[column].add(row)

            unvisited = set(range(dimension))
            order: list[int] = []
            while unvisited:
                seed = min(unvisited, key=lambda row: (len(adjacency[row]), row))
                queue = deque([seed])
                unvisited.remove(seed)
                component: list[int] = []
                while queue:
                    row = queue.popleft()
                    component.append(row)
                    neighbors = sorted(
                        adjacency[row].intersection(unvisited),
                        key=lambda neighbor: (len(adjacency[neighbor]), neighbor),
                    )
                    for neighbor in neighbors:
                        unvisited.remove(neighbor)
                        queue.append(neighbor)
                order.extend(reversed(component))
            mechanism_order = tuple(order)
            permutation_cache[signature] = mechanism_order
        permutation.extend(mechanism_order)

    dimensions = tuple(mechanism_row_start[i + 1] - mechanism_row_start[i] for i in range(len(ordered_mechanisms)))
    return DirectEqualityTopology(
        joints=np.asarray(ordered_joints, dtype=np.int32),
        row_joint=np.asarray(row_joint, dtype=np.int32),
        row_local=np.asarray(row_local, dtype=np.int32),
        row_dynamic=np.asarray(row_dynamic, dtype=bool),
        row_dof=np.asarray(row_dof, dtype=np.int32),
        dimensions=dimensions,
        permutation=np.asarray(permutation, dtype=np.int32),
        mechanism_row_start=np.asarray(mechanism_row_start, dtype=np.int32),
        mechanism_requires_rank_floor=tuple(mechanism_requires_rank_floor),
        mechanism_has_repeated_pair=tuple(mechanism_has_repeated_pair),
        mechanism_cycle_count=tuple(mechanism_cycle_count),
        mechanism_has_cycle=tuple(mechanism_has_cycle),
        body_row_start=np.asarray(body_row_start, dtype=np.int32),
        body_rows=np.asarray(body_rows, dtype=np.int32),
    )


@wp.func
def _set_direct_point_row(
    structural_index: wp.int32,
    row: wp.int32,
    point0_com: wp.vec3,
    point1_com: wp.vec3,
    direction: wp.vec3,
    error: wp.float32,
    bias_rate: wp.float32,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
):
    force0 = -direction
    force1 = direction
    row_wrench0[structural_index, row] = wp.spatial_vector(force0, wp.cross(point0_com, force0))
    row_wrench1[structural_index, row] = wp.spatial_vector(force1, wp.cross(point1_com, force1))
    row_bias[structural_index, row] = bias_rate * error


@wp.func
def _zero_direct_row(
    structural_index: wp.int32,
    row: wp.int32,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
    row_error: wp.array2d[wp.float32],
    row_stiffness: wp.array2d[wp.float32],
    row_damping: wp.array2d[wp.float32],
):
    row_wrench0[structural_index, row] = wp.spatial_vector()
    row_wrench1[structural_index, row] = wp.spatial_vector()
    row_bias[structural_index, row] = wp.float32(0.0)
    row_error[structural_index, row] = wp.float32(0.0)
    row_stiffness[structural_index, row] = wp.float32(0.0)
    row_damping[structural_index, row] = wp.float32(0.0)


@wp.func
def _anchor_arc_velocity(w: wp.vec3, r: wp.vec3, dt: wp.float32) -> wp.vec3:
    """Difference between mean anchor velocity along its circular arc and its initial tangent."""
    tangent = wp.cross(w, r)
    angle_sq = wp.length_sq(w) * dt * dt
    normal = wp.cross(w, tangent)
    normal_factor = 0.5 * dt
    tangent_factor = -angle_sq / 6.0
    if angle_sq > 0.01:
        angle = wp.sqrt(angle_sq)
        normal_factor = dt * (1.0 - wp.cos(angle)) / angle_sq
        tangent_factor = wp.sin(angle) / angle - 1.0
    else:
        normal_factor *= 1.0 - angle_sq / 12.0
        tangent_factor *= 1.0 - angle_sq / 20.0
    return tangent_factor * tangent + normal_factor * normal


@wp.func
def _prepare_direct_rows(
    structural_index: wp.int32,
    joint: wp.int32,
    effective_joint_axis: wp.array[wp.vec3],
    generic_linear_axes: wp.array[wp.vec3],
    generic_angular_axes: wp.array[wp.vec3],
    generic_linear_count: wp.array[wp.int32],
    generic_angular_count: wp.array[wp.int32],
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    material_rest_relative_orientation: wp.array[wp.quat],
    joint_target_ke: wp.array[wp.float32],
    joint_target_kd: wp.array[wp.float32],
    bodies: BodyContainer,
    bias_rate: wp.float32,
    step_dt: wp.float32,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
    row_error: wp.array2d[wp.float32],
    row_stiffness: wp.array2d[wp.float32],
    row_damping: wp.array2d[wp.float32],
) -> wp.int32:
    parent = joint_parent[joint] + wp.int32(1)
    child = joint_child[joint] + wp.int32(1)
    x_wpj = _body_origin_transform(bodies, parent) * joint_x_p[joint]
    x_wcj = _body_origin_transform(bodies, child) * joint_x_c[joint]
    point0 = wp.transform_get_translation(x_wpj)
    point1 = wp.transform_get_translation(x_wcj)
    q0 = wp.transform_get_rotation(x_wpj)
    q1 = wp.transform_get_rotation(x_wcj)
    point0_com = point0
    point1_com = point1
    if parent > wp.int32(0):
        point0_com = wp.quat_rotate(
            bodies.orientation[parent],
            wp.transform_get_translation(joint_x_p[joint]) - bodies.body_com[parent],
        )
    if child > wp.int32(0):
        point1_com = wp.quat_rotate(
            bodies.orientation[child],
            wp.transform_get_translation(joint_x_c[joint]) - bodies.body_com[child],
        )

    point_error = point1 - point0
    if parent > wp.int32(0) and child > wp.int32(0):
        point_error = bodies.position[child] - bodies.position[parent] + point1_com - point0_com
    elif child > wp.int32(0):
        point_error = bodies.position[child] - point0 + point1_com
    elif parent > wp.int32(0):
        point_error = point1 - bodies.position[parent] - point0_com

    # Evaluate paired linear impulses at one shared world point to avoid
    # artificial force couples when the anchors differ.
    material_rows = joint_type[joint] == wp.int32(JointType.ROD)
    if not material_rows:
        # Linear axes rotate with the parent frame. Their derivative includes
        # the full anchor separation, including permitted sliding motion, in
        # the parent lever arm. Apply both impulses at the child anchor.
        point0_com += point_error
    else:
        point0_com += wp.float32(0.5) * point_error
        point1_com -= wp.float32(0.5) * point_error

    # Each row is written exactly once: strided per-joint rows make a
    # zero-then-overwrite pass the dominant cost of this one-wave kernel.
    row = wp.int32(0)
    linear_count = generic_linear_count[joint]
    arc_velocity = wp.vec3(0.0)
    if step_dt > 0.0 and not material_rows and linear_count == 3:
        arc_velocity = _anchor_arc_velocity(bodies.angular_velocity[child], point1_com, step_dt) - _anchor_arc_velocity(
            bodies.angular_velocity[parent], point0_com, step_dt
        )
    for axis_index in range(3):
        if wp.int32(axis_index) < linear_count:
            direction = wp.quat_rotate(q0, generic_linear_axes[joint * wp.int32(3) + wp.int32(axis_index)])
            error = wp.dot(point_error, direction)
            stiffness = wp.float32(0.0)
            damping = wp.float32(0.0)
            if material_rows:
                # Model slots follow the anchor axes [shear_x, shear_y, stretch_z];
                # the rows above start at the +Z tangent.
                dof = joint_qd_start[joint] + (wp.int32(axis_index) + wp.int32(2)) % wp.int32(3)
                stiffness = joint_target_ke[dof]
                damping = joint_target_kd[dof]
            if not material_rows or stiffness > wp.float32(0.0) or damping > wp.float32(0.0):
                _set_direct_point_row(
                    structural_index,
                    row,
                    point0_com,
                    point1_com,
                    direction,
                    error,
                    bias_rate,
                    row_wrench0,
                    row_wrench1,
                    row_bias,
                )
                row_bias[structural_index, row] += wp.dot(direction, arc_velocity)
                row_error[structural_index, row] = error
                row_stiffness[structural_index, row] = stiffness
                row_damping[structural_index, row] = damping
            else:
                _zero_direct_row(
                    structural_index, row, row_wrench0, row_wrench1, row_bias, row_error, row_stiffness, row_damping
                )
            row += wp.int32(1)
    angular_count = generic_angular_count[joint]
    rotation_error = wp.vec3f(0.0)
    if angular_count == wp.int32(3):
        rotation_error = _quat_log(q1 * wp.quat_inverse(q0))
        if material_rows:
            rotation_error = _quat_log(
                q1 * wp.quat_inverse(material_rest_relative_orientation[joint]) * wp.quat_inverse(q0)
            )
    alignment_error = wp.vec3f(0.0)
    tangent0 = wp.vec3f(0.0)
    tangent1 = wp.vec3f(0.0)
    cardan_error = wp.float32(0.0)
    if angular_count == wp.int32(1):
        # The angle between the first (parent) and second (child) free axis
        # is invariant, including at finite rotations about both axes.
        local0 = generic_angular_axes[joint * wp.int32(3) + wp.int32(1)]
        local1 = generic_angular_axes[joint * wp.int32(3) + wp.int32(2)]
        axis0 = wp.quat_rotate(q0, local0)
        axis1 = wp.quat_rotate(q1, local1)
        normal = wp.cross(axis0, axis1)
        sine = wp.length(normal)
        rest_normal = wp.cross(local0, local1)
        if sine > wp.float32(1.0e-7):
            tangent0 = normal / sine
        else:
            tangent0 = wp.quat_rotate(q0, wp.normalize(rest_normal))
        cardan_error = wp.atan2(sine, wp.dot(axis0, axis1)) - wp.atan2(wp.length(rest_normal), wp.dot(local0, local1))
    elif angular_count == wp.int32(2):
        free_axis_local = generic_angular_axes[joint * wp.int32(3) + wp.int32(2)]
        free_axis0 = wp.quat_rotate(q0, free_axis_local)
        free_axis1 = wp.quat_rotate(q1, free_axis_local)
        tangent0 = create_orthonormal(free_axis0)
        tangent1 = wp.cross(free_axis0, tangent0)
        alignment_error = wp.cross(free_axis0, free_axis1)
    for axis_index in range(3):
        if wp.int32(axis_index) < angular_count:
            direction = wp.quat_rotate(q0, generic_angular_axes[joint * wp.int32(3) + wp.int32(axis_index)])
            error = wp.dot(rotation_error, direction)
            if angular_count == wp.int32(1):
                direction = tangent0
                error = cardan_error
            elif angular_count == wp.int32(2):
                direction = tangent0
                if axis_index == 1:
                    direction = tangent1
                error = wp.dot(alignment_error, direction)
            stiffness = wp.float32(0.0)
            damping = wp.float32(0.0)
            if material_rows:
                # Model slots follow the anchor axes [bend_x, bend_y, twist_z].
                linear_dofs = joint_dof_dim[joint, 0]
                dof = joint_qd_start[joint] + linear_dofs + (wp.int32(axis_index) + wp.int32(2)) % wp.int32(3)
                stiffness = joint_target_ke[dof]
                damping = joint_target_kd[dof]
            if not material_rows or stiffness > wp.float32(0.0) or damping > wp.float32(0.0):
                _set_angular_row(
                    structural_index,
                    row,
                    direction,
                    error,
                    bias_rate,
                    row_wrench0,
                    row_wrench1,
                    row_bias,
                )
                row_error[structural_index, row] = error
                row_stiffness[structural_index, row] = stiffness
                row_damping[structural_index, row] = damping
            else:
                _zero_direct_row(
                    structural_index, row, row_wrench0, row_wrench1, row_bias, row_error, row_stiffness, row_damping
                )
            row += wp.int32(1)

    # Native one-axis joints keep their dynamic row adjacent to the compact
    # structural block. Preparing that row here avoids a separate kernel in
    # scenes dominated by hinges while using the same paired row primitives.
    axis = wp.vec3f(0.0)
    unused_start = row
    if joint_type[joint] == JointType.REVOLUTE or joint_type[joint] == JointType.PRISMATIC:
        axis = wp.normalize(wp.quat_rotate(q0, effective_joint_axis[joint]))
        row_error[structural_index, row] = wp.float32(0.0)
        row_stiffness[structural_index, row] = wp.float32(0.0)
        row_damping[structural_index, row] = wp.float32(0.0)
        unused_start = row + wp.int32(1)
    for unused in range(row_bias.shape[1]):
        if wp.int32(unused) >= unused_start:
            _zero_direct_row(
                structural_index, unused, row_wrench0, row_wrench1, row_bias, row_error, row_stiffness, row_damping
            )
    if joint_type[joint] == JointType.REVOLUTE:
        _set_angular_row(
            structural_index,
            row,
            axis,
            wp.float32(0.0),
            wp.float32(0.0),
            row_wrench0,
            row_wrench1,
            row_bias,
        )
    elif joint_type[joint] == JointType.PRISMATIC:
        _set_direct_point_row(
            structural_index,
            row,
            point0_com,
            point1_com,
            axis,
            wp.float32(0.0),
            wp.float32(0.0),
            row_wrench0,
            row_wrench1,
            row_bias,
        )
    return row


@functools.cache
def get_prepare_direct_equality_rows_kernel(temporal_substeps: int | None = None, *, predict_anchor_arc: bool = True):
    """Specialize joint correction for soft rows or PhysX-style temporal steps.

    Temporal hard rows use half the joint bias coefficient, with the source
    coefficient capped at 0.9 and scaled by the number of temporal substeps.
    Wrenches and dynamic spring rows retain their existing preparation.
    """
    if temporal_substeps is not None and temporal_substeps < 1:
        raise ValueError("Temporal substeps must be positive")
    temporal_erp = 0.0 if temporal_substeps is None else 0.5 * min(0.9, 2.0 / temporal_substeps**0.5)

    @wp.kernel(enable_backward=False)
    def prepare_rows(
        structural_joints: wp.array[wp.int32],
        effective_joint_axis: wp.array[wp.vec3],
        generic_linear_axes: wp.array[wp.vec3],
        generic_angular_axes: wp.array[wp.vec3],
        generic_linear_count: wp.array[wp.int32],
        generic_angular_count: wp.array[wp.int32],
        joint_type: wp.array[wp.int32],
        joint_parent: wp.array[wp.int32],
        joint_child: wp.array[wp.int32],
        joint_qd_start: wp.array[wp.int32],
        joint_dof_dim: wp.array2d[wp.int32],
        joint_x_p: wp.array[wp.transform],
        joint_x_c: wp.array[wp.transform],
        material_rest_relative_orientation: wp.array[wp.quat],
        joint_target_ke: wp.array[wp.float32],
        joint_target_kd: wp.array[wp.float32],
        bodies: BodyContainer,
        idt: wp.float32,
        row_count: wp.array[wp.int32],
        row_wrench0: wp.array2d[wp.spatial_vector],
        row_wrench1: wp.array2d[wp.spatial_vector],
        row_bias: wp.array2d[wp.float32],
        row_error: wp.array2d[wp.float32],
        row_stiffness: wp.array2d[wp.float32],
        row_damping: wp.array2d[wp.float32],
    ):
        structural_index = wp.tid()
        if wp.static(temporal_substeps is None):
            bias_rate, _mass_coeff, _impulse_coeff = soft_constraint_coefficients(
                DEFAULT_HERTZ_LINEAR,
                DEFAULT_DAMPING_RATIO,
                wp.float32(1.0) / (wp.float32(_DIRECT_BAUMGARTE) * idt),
            )
        else:
            bias_rate = wp.float32(temporal_erp) * idt
        joint = structural_joints[structural_index]
        count = _prepare_direct_rows(
            structural_index,
            joint,
            effective_joint_axis,
            generic_linear_axes,
            generic_angular_axes,
            generic_linear_count,
            generic_angular_count,
            joint_type,
            joint_parent,
            joint_child,
            joint_qd_start,
            joint_dof_dim,
            joint_x_p,
            joint_x_c,
            material_rest_relative_orientation,
            joint_target_ke,
            joint_target_kd,
            bodies,
            bias_rate,
            wp.float32(1.0) / idt if wp.static(predict_anchor_arc) else wp.float32(0.0),
            row_wrench0,
            row_wrench1,
            row_bias,
            row_error,
            row_stiffness,
            row_damping,
        )
        row_count[structural_index] = count

    return prepare_rows


@wp.kernel(enable_backward=False)
def _prepare_direct_dynamic_rows_kernel(
    row_joint: wp.array[wp.int32],
    row_local: wp.array[wp.int32],
    row_dynamic: wp.array[wp.bool],
    row_dof: wp.array[wp.int32],
    joint_to_structural: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_type: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    joint_axis: wp.array[wp.vec3],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    bodies: BodyContainer,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
    dynamic_coordinate: wp.array[wp.float32],
):
    row = wp.tid()
    if not row_dynamic[row]:
        return
    joint = row_joint[row]
    local_row = row_local[row]
    dof = row_dof[row]
    structural_index = joint_to_structural[joint]
    parent = joint_parent[joint] + wp.int32(1)
    child = joint_child[joint] + wp.int32(1)
    x_wpj = _body_origin_transform(bodies, parent) * joint_x_p[joint]
    x_wcj = _body_origin_transform(bodies, child) * joint_x_c[joint]
    q0 = wp.transform_get_rotation(x_wpj)
    q1 = wp.transform_get_rotation(x_wcj)
    qd_start = joint_qd_start[joint]
    linear_count = joint_dof_dim[joint, 0]
    angular_count = joint_dof_dim[joint, 1]
    angular_start = qd_start + linear_count
    is_two_axis_rotation = joint_type[joint] == JointType.D6 and angular_count == wp.int32(2) and dof >= angular_start
    is_gimbal = joint_type[joint] == JointType.D6 and angular_count == wp.int32(3) and dof >= angular_start
    if is_two_axis_rotation:
        coordinates_two, _rates_two = invert_2d_rotational_dofs(
            joint_axis[angular_start],
            joint_axis[angular_start + wp.int32(1)],
            q0,
            q1,
            wp.vec3(),
        )
        axis0_two, axis1_two = transform_2d_rotational_axes(
            joint_axis[angular_start],
            joint_axis[angular_start + wp.int32(1)],
            coordinates_two[0],
        )
        angular_offset_two = dof - angular_start
        direction_local_two = wp.vec3f(axis0_two[0], axis0_two[1], axis0_two[2])
        if angular_offset_two == wp.int32(1):
            direction_local_two = wp.vec3f(axis1_two[0], axis1_two[1], axis1_two[2])
        direction_two = wp.normalize(wp.quat_rotate(q0, direction_local_two))
        _set_angular_row(
            structural_index,
            local_row,
            direction_two,
            wp.float32(0.0),
            wp.float32(0.0),
            row_wrench0,
            row_wrench1,
            row_bias,
        )
        dynamic_coordinate[row] = coordinates_two[angular_offset_two]
    elif is_gimbal:
        coordinates_raw, _rates = invert_3d_rotational_dofs(
            joint_axis[angular_start],
            joint_axis[angular_start + wp.int32(1)],
            joint_axis[angular_start + wp.int32(2)],
            q0,
            q1,
            wp.vec3(),
        )
        coordinates = wp.vec3f(coordinates_raw[0], coordinates_raw[1], coordinates_raw[2])
        axis0_raw, axis1_raw, axis2_raw = transform_3d_rotational_axes(
            joint_axis[angular_start],
            joint_axis[angular_start + wp.int32(1)],
            joint_axis[angular_start + wp.int32(2)],
            coordinates[0],
            coordinates[1],
        )
        axis0 = wp.vec3f(axis0_raw[0], axis0_raw[1], axis0_raw[2])
        axis1 = wp.vec3f(axis1_raw[0], axis1_raw[1], axis1_raw[2])
        axis2 = wp.vec3f(axis2_raw[0], axis2_raw[1], axis2_raw[2])
        reciprocal0, reciprocal1, reciprocal2 = reciprocal_3d_rotational_axes(axis0, axis1, axis2)
        angular_offset = dof - angular_start
        direction_local = reciprocal0
        if angular_offset == wp.int32(1):
            direction_local = reciprocal1
        elif angular_offset == wp.int32(2):
            direction_local = reciprocal2
        direction_gimbal = wp.quat_rotate(q0, direction_local)
        _set_angular_row(
            structural_index,
            local_row,
            direction_gimbal,
            wp.float32(0.0),
            wp.float32(0.0),
            row_wrench0,
            row_wrench1,
            row_bias,
        )
        dynamic_coordinate[row] = coordinates[angular_offset]
    else:
        direction_single = wp.normalize(wp.quat_rotate(q0, joint_axis[dof]))
        if dof < qd_start + linear_count:
            point0_world = wp.transform_get_translation(x_wpj)
            point1_world = wp.transform_get_translation(x_wcj)
            point0_com = point0_world
            point1_com = point1_world
            if parent > wp.int32(0):
                point0_com = wp.quat_rotate(
                    bodies.orientation[parent],
                    wp.transform_get_translation(joint_x_p[joint]) - bodies.body_com[parent],
                )
            if child > wp.int32(0):
                point1_com = wp.quat_rotate(
                    bodies.orientation[child],
                    wp.transform_get_translation(joint_x_c[joint]) - bodies.body_com[child],
                )
            if joint_type[joint] == JointType.D6:
                # Match the derivative of the parent-frame linear coordinate
                # and apply the paired drive impulses at one world point.
                separation = point1_world - point0_world
                if parent > wp.int32(0) and child > wp.int32(0):
                    separation = bodies.position[child] - bodies.position[parent] + point1_com - point0_com
                point0_com += separation
            _set_direct_point_row(
                structural_index,
                local_row,
                point0_com,
                point1_com,
                direction_single,
                wp.float32(0.0),
                wp.float32(0.0),
                row_wrench0,
                row_wrench1,
                row_bias,
            )
            if joint_type[joint] == JointType.D6:
                dynamic_coordinate[row] = wp.dot(
                    joint_axis[dof],
                    wp.quat_rotate_inv(q0, point1_world - point0_world),
                )
        else:
            _set_angular_row(
                structural_index,
                local_row,
                direction_single,
                wp.float32(0.0),
                wp.float32(0.0),
                row_wrench0,
                row_wrench1,
                row_bias,
            )


@wp.func
def _row_wrench_for_body(
    body: wp.int32,
    joint: wp.int32,
    structural_index: wp.int32,
    local_row: wp.int32,
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
) -> wp.spatial_vector:
    if joint_parent[joint] + wp.int32(1) == body:
        return row_wrench0[structural_index, local_row]
    if joint_child[joint] + wp.int32(1) == body:
        return row_wrench1[structural_index, local_row]
    return wp.spatial_vector()


@wp.func
def _direct_wrench_response(
    wrench: wp.spatial_vector,
    inverse_mass: wp.float32,
    inverse_inertia: wp.mat33,
) -> wp.spatial_vector:
    return wp.spatial_vector(
        inverse_mass * wp.spatial_top(wrench),
        inverse_inertia * wp.spatial_bottom(wrench),
    )


@wp.func
def _body_com_twist(bodies: BodyContainer, body: wp.int32) -> wp.spatial_vector:
    return wp.spatial_vector(bodies.velocity[body], bodies.angular_velocity[body])


@wp.kernel(enable_backward=False)
def _assemble_direct_equality_matrix_kernel(
    entry_meta: wp.array[wp.vec4i],
    row_meta: wp.array[wp.vec4i],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    bodies: BodyContainer,
    row_response0: wp.array[wp.spatial_vector],
    row_response1: wp.array[wp.spatial_vector],
    row_scale: wp.array[wp.float32],
    matrix: wp.array[wp.float32],
):
    """Assemble one scaled off-diagonal entry from the stored column responses.

    ``entry_meta`` holds ``(row, column, storage, sides)``; bits ``2e..2e+1`` of
    ``sides`` name the column response at the row's endpoint ``e`` (one for
    the column's parent side, two for its child side, zero when the column
    does not touch that body), and bit four marks a diagonal entry.
    ``row_meta`` holds each row's ``(body0, body1, structural, local)``.
    """
    meta = entry_meta[wp.tid()]
    sides = meta[3]
    if (sides & wp.int32(16)) != wp.int32(0):
        return
    row = meta[0]
    column = meta[1]
    endpoints = row_meta[row]
    value = wp.float32(0.0)
    for endpoint in range(2):
        side = (sides >> wp.int32(2 * endpoint)) & wp.int32(3)
        if side == wp.int32(0):
            continue
        if bodies.inverse_mass[endpoints[endpoint]] <= wp.float32(0.0):
            continue
        response = row_response0[column]
        if side == wp.int32(2):
            response = row_response1[column]
        row_wrench = row_wrench0[endpoints[2], endpoints[3]]
        if endpoint == 1:
            row_wrench = row_wrench1[endpoints[2], endpoints[3]]
        value += wp.dot(row_wrench, response)

    matrix[meta[2]] = value * row_scale[row] * row_scale[column]


@wp.kernel(enable_backward=False)
def _prepare_direct_equality_diagonal_kernel(
    diagonal_index: wp.array[wp.int32],
    row_joint: wp.array[wp.int32],
    row_local: wp.array[wp.int32],
    row_dynamic: wp.array[wp.bool],
    joint_to_structural: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    bodies: BodyContainer,
    row_regularization: wp.array[wp.float32],
    idt: wp.float32,
    row_error: wp.array2d[wp.float32],
    row_stiffness: wp.array2d[wp.float32],
    row_damping: wp.array2d[wp.float32],
    dynamic_mass: wp.array[wp.float32],
    row_bias: wp.array2d[wp.float32],
    matrix: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
    row_limited: wp.array[wp.bool],
    row_response0: wp.array[wp.spatial_vector],
    row_response1: wp.array[wp.spatial_vector],
):
    row = wp.tid()
    joint = row_joint[row]
    structural = joint_to_structural[joint]
    local_row = row_local[row]
    value = wp.float32(0.0)
    body0 = joint_parent[joint] + wp.int32(1)
    body1 = joint_child[joint] + wp.int32(1)
    for endpoint in range(2):
        body = body0 if endpoint == 0 else body1
        if body <= wp.int32(0) or bodies.inverse_mass[body] <= wp.float32(0.0):
            continue
        wrench = _row_wrench_for_body(
            body,
            joint,
            structural,
            local_row,
            joint_parent,
            joint_child,
            row_wrench0,
            row_wrench1,
        )
        response = _direct_wrench_response(
            wrench,
            bodies.inverse_mass[body],
            mat33_from_sym6(bodies.inverse_inertia_world[body]),
        )
        if endpoint == 0:
            row_response0[row] = response
        else:
            row_response1[row] = response
        value += wp.dot(wrench, response)

    inverse_effective_mass = value
    if row_dynamic[row]:
        value += wp.float32(1.0) / wp.max(dynamic_mass[row], wp.float32(1.0e-10))
    else:
        stiffness = row_stiffness[structural, local_row]
        damping = row_damping[structural, local_row]
        if (stiffness > wp.float32(0.0) or damping > wp.float32(0.0)) and not wp.isinf(stiffness):
            dt = wp.float32(1.0) / idt
            denominator = damping + dt * stiffness
            if denominator > wp.float32(0.0) and not wp.isinf(damping):
                softness = wp.float32(1.0) / denominator
                value += softness * idt
                bias_factor = dt * stiffness * softness
                row_bias[structural, local_row] = row_error[structural, local_row] * bias_factor * idt
    regularization_scale = wp.max(inverse_effective_mass, wp.float32(1.0))
    if row_dynamic[row]:
        compliance = wp.float32(1.0) / wp.max(dynamic_mass[row], wp.float32(1.0e-10))
        regularization_scale = wp.max(compliance, wp.float32(1.0))
        if row_limited[row]:
            # A rigid active bound keeps the structural rows' relative floor.
            regularization_scale = wp.max(regularization_scale, inverse_effective_mass)
    value += wp.max(
        row_regularization[row] * regularization_scale,
        wp.float32(1.0e-10),
    )
    scale = wp.float32(1.0) / wp.sqrt(wp.max(value, wp.float32(1.0e-20)))
    row_scale[row] = scale
    matrix[diagonal_index[row]] = value * scale * scale


@wp.func
def _direct_equality_row_rhs(
    row: wp.int32,
    row_joint: wp.array[wp.int32],
    row_local: wp.array[wp.int32],
    row_dynamic: wp.array[wp.bool],
    joint_to_structural: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
    velocity_reference: wp.array[wp.float32],
    accumulated_impulse: wp.array[wp.float32],
    dynamic_mass: wp.array[wp.float32],
    bodies: BodyContainer,
    use_bias: wp.bool,
    row_scale: wp.array[wp.float32],
    row_limit_state: wp.array[wp.int32],
) -> wp.float32:
    joint = row_joint[row]
    structural_index = joint_to_structural[joint]
    local_row = row_local[row]
    body0 = joint_parent[joint] + wp.int32(1)
    body1 = joint_child[joint] + wp.int32(1)
    relative_velocity = wp.float32(0.0)
    if body0 > wp.int32(0):
        relative_velocity += wp.dot(row_wrench0[structural_index, local_row], _body_com_twist(bodies, body0))
    if body1 > wp.int32(0):
        relative_velocity += wp.dot(row_wrench1[structural_index, local_row], _body_com_twist(bodies, body1))
    value = wp.float32(0.0)
    if row_dynamic[row]:
        reference = velocity_reference[row]
        if not use_bias:
            # An active joint bound keeps its stop but drops the corrective
            # motion of a violation, like the structural rows' bias.
            state = row_limit_state[row]
            if state > wp.int32(0):
                reference = wp.max(reference, wp.float32(0.0))
            elif state < wp.int32(0):
                reference = wp.min(reference, wp.float32(0.0))
        value = row_scale[row] * (
            reference - relative_velocity - accumulated_impulse[row] / wp.max(dynamic_mass[row], wp.float32(1.0e-10))
        )
    else:
        bias = row_bias[structural_index, local_row] if use_bias else wp.float32(0.0)
        value = -row_scale[row] * (relative_velocity + bias)
    return value


@wp.kernel(enable_backward=False)
def _build_direct_equality_rhs_kernel(
    row_joint: wp.array[wp.int32],
    row_local: wp.array[wp.int32],
    row_dynamic: wp.array[wp.bool],
    joint_to_structural: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
    velocity_reference: wp.array[wp.float32],
    accumulated_impulse: wp.array[wp.float32],
    dynamic_mass: wp.array[wp.float32],
    bodies: BodyContainer,
    use_bias: wp.bool,
    row_scale: wp.array[wp.float32],
    rhs: wp.array[wp.float32],
    solve_active: wp.array[wp.int32],
    row_limit_state: wp.array[wp.int32],
    sweep_dirty: wp.array[wp.int32],
    gate: wp.array[wp.int32],
):
    row = wp.tid()
    if use_bias and row == wp.int32(0):
        # A biased solve always changes velocities.
        sweep_dirty[0] = wp.int32(1)
    if gate[0] == wp.int32(0):
        # Nothing changed since the previous right-hand side, which was negligible.
        return
    value = _direct_equality_row_rhs(
        row,
        row_joint,
        row_local,
        row_dynamic,
        joint_to_structural,
        joint_parent,
        joint_child,
        row_wrench0,
        row_wrench1,
        row_bias,
        velocity_reference,
        accumulated_impulse,
        dynamic_mass,
        bodies,
        use_bias,
        row_scale,
        row_limit_state,
    )
    rhs[row] = value
    # Primary dynamics and bias impulses must never be thresholded: a
    # small velocity change can carry a large impulse through armature or a
    # large mass. Only skip negligible repeat relaxation corrections.
    if not use_bias and wp.abs(value) > wp.float32(_DIRECT_RELAX_RESIDUAL_TOLERANCE):
        wp.atomic_max(solve_active, wp.int32(0), wp.int32(1))
        wp.atomic_max(sweep_dirty, wp.int32(0), wp.int32(1))


@wp.func
def _direct_joint_inverse_effective_mass(
    bodies: BodyContainer,
    body: wp.int32,
    joint_type: wp.int32,
    joint_point: wp.vec3,
    axis: wp.vec3,
) -> wp.float32:
    if body <= wp.int32(0) or bodies.inverse_mass[body] <= wp.float32(0.0):
        return wp.float32(0.0)
    inverse_mass = bodies.inverse_mass[body]
    if joint_type == JointType.PRISMATIC:
        return inverse_mass
    inverse_inertia = mat33_from_sym6(bodies.inverse_inertia_world[body])
    inertia = wp.inverse(inverse_inertia)
    lever = joint_point - bodies.position[body]
    axis_inertia = wp.dot(axis, inertia * axis)
    axis_inertia += wp.dot(wp.cross(lever, axis), wp.cross(lever, axis)) / inverse_mass
    return wp.float32(1.0) / wp.max(axis_inertia, wp.float32(1.0e-10))


@wp.kernel(enable_backward=False)
def _apply_direct_joint_friction_kernel(
    friction_joints: wp.array[wp.int32],
    friction_dofs: wp.array[wp.int32],
    effective_joint_axis: wp.array[wp.vec3],
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_friction: wp.array[wp.float32],
    dt: wp.float32,
    bodies: BodyContainer,
    friction_impulse: wp.array[wp.spatial_vector],
):
    row = wp.tid()
    joint = friction_joints[row]
    dof = friction_dofs[row]
    parent = joint_parent[joint] + wp.int32(1)
    child = joint_child[joint] + wp.int32(1)
    x_wpj = _body_origin_transform(bodies, parent) * joint_x_p[joint]
    x_wcj = _body_origin_transform(bodies, child) * joint_x_c[joint]
    q0 = wp.transform_get_rotation(x_wpj)
    axis = wp.normalize(wp.quat_rotate(q0, effective_joint_axis[joint]))

    wrench0 = wp.spatial_vector(wp.vec3f(0.0), -axis)
    wrench1 = wp.spatial_vector(wp.vec3f(0.0), axis)
    if joint_type[joint] == JointType.PRISMATIC:
        point0 = wp.transform_get_translation(x_wpj)
        point1 = wp.transform_get_translation(x_wcj)
        point0_com = point0
        point1_com = point1
        if parent > wp.int32(0):
            point0_com = wp.quat_rotate(
                bodies.orientation[parent],
                wp.transform_get_translation(joint_x_p[joint]) - bodies.body_com[parent],
            )
        if child > wp.int32(0):
            point1_com = wp.quat_rotate(
                bodies.orientation[child],
                wp.transform_get_translation(joint_x_c[joint]) - bodies.body_com[child],
            )
        point_error = point1 - point0
        if parent > wp.int32(0) and child > wp.int32(0):
            point_error = bodies.position[child] - bodies.position[parent] + point1_com - point0_com
        elif child > wp.int32(0):
            point_error = bodies.position[child] - point0 + point1_com
        elif parent > wp.int32(0):
            point_error = point1 - bodies.position[parent] - point0_com
        point0_com += point_error
        wrench0 = wp.spatial_vector(-axis, wp.cross(point0_com, -axis))
        wrench1 = wp.spatial_vector(axis, wp.cross(point1_com, axis))

    relative_velocity = wp.float32(0.0)
    if parent > wp.int32(0):
        relative_velocity += wp.dot(wrench0, _body_com_twist(bodies, parent))
    if child > wp.int32(0):
        relative_velocity += wp.dot(wrench1, _body_com_twist(bodies, child))
    # Bound Coulomb friction by the impulse that reaches rest. The permitted
    # joint coordinate sees inertia about the hinge, including COM offset; using
    # unconstrained COM mobility here would under-damp offset bodies.
    inverse_effective_mass = wp.float32(0.0)
    response0 = wp.spatial_vector()
    response1 = wp.spatial_vector()
    if parent > wp.int32(0):
        response0 = _direct_wrench_response(
            wrench0,
            bodies.inverse_mass[parent],
            mat33_from_sym6(bodies.inverse_inertia_world[parent]),
        )
    if child > wp.int32(0):
        response1 = _direct_wrench_response(
            wrench1,
            bodies.inverse_mass[child],
            mat33_from_sym6(bodies.inverse_inertia_world[child]),
        )
    inverse_effective_mass += _direct_joint_inverse_effective_mass(
        bodies, parent, joint_type[joint], wp.transform_get_translation(x_wpj), axis
    )
    inverse_effective_mass += _direct_joint_inverse_effective_mass(
        bodies, child, joint_type[joint], wp.transform_get_translation(x_wcj), axis
    )

    friction = joint_friction[dof]
    effort = -friction * wp.clamp(
        relative_velocity / PHOENX_FRICTION_SLIP_VELOCITY,
        wp.float32(-1.0),
        wp.float32(1.0),
    )
    impulse = dt * effort
    if inverse_effective_mass > wp.float32(1.0e-10):
        stop_impulse = wp.abs(relative_velocity) / inverse_effective_mass
        impulse = wp.clamp(impulse, -stop_impulse, stop_impulse)
    friction_impulse[row] = impulse * wrench1
    if parent > wp.int32(0):
        wp.atomic_add(bodies.velocity, parent, impulse * wp.spatial_top(response0))
        wp.atomic_add(bodies.angular_velocity, parent, impulse * wp.spatial_bottom(response0))
    if child > wp.int32(0):
        wp.atomic_add(bodies.velocity, child, impulse * wp.spatial_top(response1))
        wp.atomic_add(bodies.angular_velocity, child, impulse * wp.spatial_bottom(response1))


@wp.func
def _direct_drive_response(
    dt: wp.float32,
    mode: wp.int32,
    stiffness: wp.float32,
    damping: wp.float32,
    error: wp.float32,
    target_velocity: wp.float32,
) -> wp.vec2:
    if mode == JointTargetMode.POSITION:
        target_velocity = wp.float32(0.0)
    elif mode == JointTargetMode.VELOCITY:
        stiffness = wp.float32(0.0)
    elif mode == JointTargetMode.NONE or mode == JointTargetMode.EFFORT:
        stiffness = wp.float32(0.0)
        damping = wp.float32(0.0)
        target_velocity = wp.float32(0.0)
    return wp.vec2(dt * damping + dt * dt * stiffness, dt * (stiffness * error + damping * target_velocity))


@wp.func
def drive_target_position(
    mode: wp.int32, target_q: wp.float32, target_qd: wp.float32, target_start: wp.float32, elapsed: wp.float32
) -> wp.float32:
    """Position target at the end of a step that ends ``target_start + elapsed`` after the control write.

    A drive with both targets follows a moving setpoint, as a servo does: the
    commanded position advances with the commanded velocity until the next write.
    """
    if mode == JointTargetMode.POSITION_VELOCITY:
        return target_q + target_qd * (target_start + elapsed)
    return target_q


@wp.func
def _limit_stop_reference(
    state: wp.int32, coordinate: wp.float32, lower: wp.float32, upper: wp.float32, dt: wp.float32
):
    """Return the velocity an active bound holds its row at.

    An equality row must not pull its joint onto the stop: a joint short of
    the bound holds, and it releases once its impulse pulls. A violated bound
    recovers like the structural rows' drift; correcting every bound of a
    closed loop in one step would demand inconsistent motion.
    """
    gap = upper - coordinate
    sign = wp.float32(1.0)
    if state < wp.int32(0):
        gap = coordinate - lower
        sign = wp.float32(-1.0)
    return sign * wp.min(gap, wp.float32(0.0)) * wp.float32(_DIRECT_BAUMGARTE) / dt


@wp.kernel(enable_backward=False)
def _snapshot_direct_dynamic_velocity_kernel(
    row_joint: wp.array[wp.int32],
    row_local: wp.array[wp.int32],
    row_dynamic: wp.array[wp.bool],
    row_dof: wp.array[wp.int32],
    row_direct_drive: wp.array[wp.bool],
    joint_to_structural: wp.array[wp.int32],
    effective_joint_axis: wp.array[wp.vec3],
    joint_type: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_dof_dim: wp.array2d[wp.int32],
    row_target_q: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    joint_armature: wp.array[wp.float32],
    joint_damping: wp.array[wp.float32],
    joint_gear: wp.array[wp.float32],
    joint_target_mode: wp.array[wp.int32],
    joint_target_ke: wp.array[wp.float32],
    joint_target_kd: wp.array[wp.float32],
    control_target_q: wp.array[wp.float32],
    control_target_qd: wp.array[wp.float32],
    dt: wp.float32,
    bodies: BodyContainer,
    previous_coordinate: wp.array[wp.float32],
    coordinate_revolutions: wp.array[wp.int32],
    dynamic_mass: wp.array[wp.float32],
    dynamic_old_velocity: wp.array[wp.float32],
    dynamic_coordinate: wp.array[wp.float32],
    velocity_reference: wp.array[wp.float32],
    accumulated_impulse: wp.array[wp.float32],
    drive_saturated: wp.array[wp.bool],
    microstep_joint: wp.array[wp.bool],
    microstep_count: int,
    advance: wp.bool,
    total: wp.array[wp.float32],
    seed: wp.array[wp.float32],
    microstep_previous: wp.array[wp.bool],
    effort_limit: wp.array[wp.float32],
    row_limited: wp.array[wp.bool],
    row_limit_state: wp.array[wp.int32],
    row_limit_lower: wp.array[wp.float32],
    row_limit_upper: wp.array[wp.float32],
    target_start: wp.float32,
    microstep: wp.int32,
):
    row = wp.tid()
    selected = microstep_joint.shape[0] > row_joint[row] and microstep_joint[row_joint[row]]
    previous_impulse = accumulated_impulse[row]
    if advance:
        if not selected:
            return
        total[row] += accumulated_impulse[row]
        seed[row] = accumulated_impulse[row]
    else:
        accumulated_impulse[row] = wp.float32(0.0)
        if seed.shape[0] > row:
            if not selected or not microstep_previous[row]:
                seed[row] = wp.float32(0.0)
            if selected:
                accumulated_impulse[row] = seed[row]
            microstep_previous[row] = selected
    if not (row_dynamic[row] and row_direct_drive[row]) or row_limit_state[row] != wp.int32(0):
        # An active joint limit holds the row rigid and takes the drive's place.
        drive_saturated[row] = False
    if not row_dynamic[row]:
        dynamic_mass[row] = wp.float32(0.0)
        dynamic_old_velocity[row] = wp.float32(0.0)
        dynamic_coordinate[row] = wp.float32(0.0)
        velocity_reference[row] = wp.float32(0.0)
        return
    joint = row_joint[row]
    if microstep_joint.shape[0] > joint and microstep_joint[joint]:
        dt /= wp.float32(microstep_count)
    structural_index = joint_to_structural[joint]
    local_row = row_local[row]
    body0 = joint_parent[joint] + wp.int32(1)
    body1 = joint_child[joint] + wp.int32(1)
    relative_velocity = wp.float32(0.0)
    if body0 > wp.int32(0):
        relative_velocity += wp.dot(row_wrench0[structural_index, local_row], _body_com_twist(bodies, body0))
    if body1 > wp.int32(0):
        relative_velocity += wp.dot(row_wrench1[structural_index, local_row], _body_com_twist(bodies, body1))
    dof = row_dof[row]
    gear = joint_gear[dof]
    armature = joint_armature[dof] * gear * gear
    bound = dynamic_mass[row] * velocity_reference[row] - armature * dynamic_old_velocity[row]
    dynamic_old_velocity[row] = relative_velocity
    passive_damping = joint_damping[dof]
    mass = armature + dt * passive_damping
    momentum = armature * relative_velocity

    if row_direct_drive[row] or row_limited[row]:
        coordinate = dynamic_coordinate[row]
        if advance:
            coordinate += dt * relative_velocity
        else:
            x_wpj = _body_origin_transform(bodies, body0) * joint_x_p[joint]
            x_wcj = _body_origin_transform(bodies, body1) * joint_x_c[joint]
            point0 = wp.transform_get_translation(x_wpj)
            point1 = wp.transform_get_translation(x_wcj)
            q0 = wp.transform_get_rotation(x_wpj)
            q1 = wp.transform_get_rotation(x_wcj)
            axis = wp.normalize(wp.quat_rotate(q0, effective_joint_axis[joint]))
            qd_start = joint_qd_start[joint]
            linear_count = joint_dof_dim[joint, 0]
            angular_count = joint_dof_dim[joint, 1]
            is_single_d6_angular = (
                joint_type[joint] == JointType.D6 and angular_count == wp.int32(1) and dof >= qd_start + linear_count
            )
            if joint_type[joint] == JointType.REVOLUTE or is_single_d6_angular:
                coordinate_axis = axis
                if is_single_d6_angular:
                    coordinate_axis = wp.normalize(wp.spatial_bottom(row_wrench1[structural_index, local_row]))
                wrapped = extract_rotation_angle(q1 * wp.quat_inverse(q0), coordinate_axis)
                counter, previous = revolution_tracker_update(
                    wrapped,
                    coordinate_revolutions[row],
                    previous_coordinate[row],
                )
                coordinate_revolutions[row] = counter
                previous_coordinate[row] = previous
                coordinate = revolution_tracker_angle(counter, previous)
            elif joint_type[joint] == JointType.PRISMATIC:
                coordinate = wp.dot(axis, point1 - point0)
        dynamic_coordinate[row] = coordinate

    if row_direct_drive[row]:
        if drive_saturated[row]:
            # Warm-start the previous step's active set. The bound scan still
            # releases a cap whose direction no longer matches the motor law.
            cap = wp.abs(gear * effort_limit[dof])
            momentum += dt * wp.where(bound >= wp.float32(0.0), cap, -cap)
        else:
            elapsed = dt
            if selected:
                elapsed = dt * wp.float32(microstep)
            target = drive_target_position(
                joint_target_mode[dof],
                control_target_q[row_target_q[row]],
                control_target_qd[dof],
                target_start,
                elapsed,
            )
            response = _direct_drive_response(
                dt,
                joint_target_mode[dof],
                joint_target_ke[dof],
                joint_target_kd[dof],
                target - dynamic_coordinate[row],
                control_target_qd[dof],
            )
            mass += response[0]
            momentum += response[1]

    dynamic_mass[row] = wp.max(mass, wp.float32(1.0e-10))
    velocity_reference[row] = momentum / dynamic_mass[row]
    if row_limited[row]:
        # The active set is fixed for the substep so the factor stays valid. A
        # bound that pulled its joint into the stop releases; a free joint
        # that is predicted to cross a bound activates it.
        state = row_limit_state[row]
        if not advance:
            if (state > wp.int32(0) and previous_impulse > wp.float32(0.0)) or (
                state < wp.int32(0) and previous_impulse < wp.float32(0.0)
            ):
                state = wp.int32(0)
            if state == wp.int32(0):
                predicted = dynamic_coordinate[row] + dt * relative_velocity
                if predicted > row_limit_upper[row]:
                    state = wp.int32(1)
                elif predicted < row_limit_lower[row]:
                    state = wp.int32(-1)
            row_limit_state[row] = state
        if state != wp.int32(0):
            dynamic_mass[row] = _LIMIT_ROW_MASS
            velocity_reference[row] = _limit_stop_reference(
                state, dynamic_coordinate[row], row_limit_lower[row], row_limit_upper[row], dt
            )


@wp.kernel(enable_backward=False)
def _activate_bounded_direct_drives_kernel(
    row_joint: wp.array[wp.int32],
    row_local: wp.array[wp.int32],
    row_dof: wp.array[wp.int32],
    row_target_q: wp.array[wp.int32],
    row_bounded_drive: wp.array[wp.bool],
    drive_saturated: wp.array[wp.bool],
    joint_to_structural: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    joint_armature: wp.array[wp.float32],
    joint_damping: wp.array[wp.float32],
    joint_gear: wp.array[wp.float32],
    joint_target_mode: wp.array[wp.int32],
    joint_target_ke: wp.array[wp.float32],
    joint_target_kd: wp.array[wp.float32],
    joint_effort_limit: wp.array[wp.float32],
    control_target_q: wp.array[wp.float32],
    control_target_qd: wp.array[wp.float32],
    dt: wp.float32,
    bodies: BodyContainer,
    dynamic_old_velocity: wp.array[wp.float32],
    dynamic_coordinate: wp.array[wp.float32],
    dynamic_mass: wp.array[wp.float32],
    velocity_reference: wp.array[wp.float32],
    active_set_flag: wp.array[wp.int32],
    microstep_joint: wp.array[wp.bool],
    microstep_count: int,
    row_mechanism: wp.array[wp.int32],
    changed_mechanism: wp.array[wp.int32],
    any_active_flag: wp.array[wp.int32],
    row_limit_state: wp.array[wp.int32],
    target_start: wp.float32,
    microstep: wp.int32,
    gate: wp.array[wp.int32],
):
    row = wp.tid()
    if gate[0] == wp.int32(0) or not row_bounded_drive[row]:
        return

    joint = row_joint[row]
    elapsed = dt
    if microstep_joint.shape[0] > joint and microstep_joint[joint]:
        dt /= wp.float32(microstep_count)
        elapsed = dt * wp.float32(microstep)
    structural_index = joint_to_structural[joint]
    local_row = row_local[row]
    body0 = joint_parent[joint] + wp.int32(1)
    body1 = joint_child[joint] + wp.int32(1)
    velocity = wp.float32(0.0)
    if body0 > wp.int32(0):
        velocity += wp.dot(row_wrench0[structural_index, local_row], _body_com_twist(bodies, body0))
    if body1 > wp.int32(0):
        velocity += wp.dot(row_wrench1[structural_index, local_row], _body_com_twist(bodies, body1))

    if row_limit_state[row] != wp.int32(0):
        # An active bound holds the row rigid, so the motor law is moot.
        return

    dof = row_dof[row]
    target_mode = joint_target_mode[dof]
    stiffness = joint_target_ke[dof]
    drive_damping = joint_target_kd[dof]
    target_velocity = control_target_qd[dof]
    target_position = drive_target_position(
        target_mode, control_target_q[row_target_q[row]], target_velocity, target_start, elapsed
    )
    if target_mode == JointTargetMode.POSITION:
        target_velocity = wp.float32(0.0)
    elif target_mode == JointTargetMode.VELOCITY:
        stiffness = wp.float32(0.0)

    effort = stiffness * (target_position - (dynamic_coordinate[row] + dt * velocity)) + drive_damping * (
        target_velocity - velocity
    )
    gear = joint_gear[dof]
    effort_limit = wp.abs(gear * joint_effort_limit[dof])
    if drive_saturated[row]:
        armature = joint_armature[dof] * gear * gear
        bound_impulse = dynamic_mass[row] * velocity_reference[row] - armature * dynamic_old_velocity[row]
        if effort * bound_impulse > wp.float32(0.0) and wp.abs(effort) >= effort_limit:
            return
        # A limit or contact correction can make a previously saturated bound
        # inconsistent with the motor law. Restore the implicit spring before
        # testing another bound; flipping directly between force caps chatters.
        mass = wp.max(
            armature + dt * (joint_damping[dof] + drive_damping) + dt * dt * stiffness,
            wp.float32(1.0e-10),
        )
        momentum = armature * dynamic_old_velocity[row] + dt * (
            stiffness * (target_position - dynamic_coordinate[row]) + drive_damping * target_velocity
        )
        dynamic_mass[row] = mass
        velocity_reference[row] = momentum / mass
        drive_saturated[row] = False
        wp.atomic_max(active_set_flag, wp.int32(0), wp.int32(1))
        wp.atomic_max(any_active_flag, wp.int32(0), wp.int32(1))
        if row_mechanism.shape[0] > row:
            changed_mechanism[row_mechanism[row]] = wp.int32(1)
        return
    if wp.abs(effort) <= effort_limit:
        return

    saturated_effort = wp.clamp(effort, -effort_limit, effort_limit)
    armature = joint_armature[dof] * gear * gear
    mass = wp.max(
        armature + dt * joint_damping[dof],
        wp.float32(1.0e-10),
    )
    momentum = armature * dynamic_old_velocity[row] + dt * saturated_effort
    dynamic_mass[row] = mass
    velocity_reference[row] = momentum / mass
    drive_saturated[row] = True
    wp.atomic_max(active_set_flag, wp.int32(0), wp.int32(1))
    wp.atomic_max(any_active_flag, wp.int32(0), wp.int32(1))
    if row_mechanism.shape[0] > row:
        changed_mechanism[row_mechanism[row]] = wp.int32(1)


@wp.kernel(enable_backward=False)
def _gather_direct_reaction_wrenches_kernel(
    structural_joints: wp.array[wp.int32],
    joint_row_start: wp.array[wp.int32],
    joint_row_count: wp.array[wp.int32],
    joint_idx_to_cid: wp.array[wp.int32],
    row_wrench1: wp.array2d[wp.spatial_vector],
    accumulated_impulse: wp.array[wp.float32],
    idt: wp.float32,
    out: wp.array[wp.spatial_vector],
):
    structural = wp.tid()
    joint = structural_joints[structural]
    cid = joint_idx_to_cid[joint]
    if cid < wp.int32(0):
        return
    reaction = wp.spatial_vectorf(0.0)
    start = joint_row_start[structural]
    count = joint_row_count[structural]
    for local in range(_MAX_ROWS):
        if wp.int32(local) < count:
            reaction += accumulated_impulse[start + wp.int32(local)] * row_wrench1[structural, local]
    out[cid] += idt * reaction


@wp.kernel(enable_backward=False)
def _gather_direct_friction_wrenches_kernel(
    friction_joints: wp.array[wp.int32],
    joint_idx_to_cid: wp.array[wp.int32],
    friction_impulse: wp.array[wp.spatial_vector],
    idt: wp.float32,
    out: wp.array[wp.spatial_vector],
):
    row = wp.tid()
    cid = joint_idx_to_cid[friction_joints[row]]
    if cid >= wp.int32(0):
        out[cid] += idt * friction_impulse[row]


@wp.func
def _apply_direct_equality_body(
    body: wp.int32,
    body_row_start: wp.array[wp.int32],
    descriptor: wp.array[wp.vec2i],
    row_wrench0: wp.array[wp.spatial_vector],
    row_wrench1: wp.array[wp.spatial_vector],
    delta: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
    bodies: BodyContainer,
):
    if body <= wp.int32(0) or bodies.inverse_mass[body] <= wp.float32(0.0):
        return
    wrench = wp.spatial_vector()
    for incidence in range(body_row_start[body], body_row_start[body + wp.int32(1)]):
        metadata = descriptor[incidence]
        row = metadata[0]
        source = metadata[1] >> wp.int32(1)
        row_wrench = row_wrench0[source] if (metadata[1] & wp.int32(1)) == wp.int32(0) else row_wrench1[source]
        wrench += row_scale[row] * delta[row] * row_wrench
    force = wp.spatial_top(wrench)
    bodies.velocity[body] += bodies.inverse_mass[body] * force
    bodies.angular_velocity[body] += mat33_from_sym6(bodies.inverse_inertia_world[body]) * wp.spatial_bottom(wrench)


@wp.kernel(enable_backward=False)
def _apply_direct_equality_descriptor_kernel(
    body_row_start: wp.array[wp.int32],
    descriptor: wp.array[wp.vec2i],
    row_wrench0: wp.array[wp.spatial_vector],
    row_wrench1: wp.array[wp.spatial_vector],
    delta: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
    bodies: BodyContainer,
):
    _apply_direct_equality_body(
        wp.tid(), body_row_start, descriptor, row_wrench0, row_wrench1, delta, row_scale, bodies
    )


_APPLY_LANES = 32


@wp.func
def _gather_body_wrench_tiled(
    body: wp.int32,
    lane: wp.int32,
    body_row_start: wp.array[wp.int32],
    descriptor: wp.array[wp.vec2i],
    row_wrench0: wp.array[wp.spatial_vector],
    row_wrench1: wp.array[wp.spatial_vector],
    delta: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
) -> wp.spatial_vector:
    """Sum a body's scaled row wrenches; lanes stride over its rows and a fixed-order tile reduction combines them."""
    partial = wp.spatial_vector()
    for incidence in range(body_row_start[body] + lane, body_row_start[body + wp.int32(1)], wp.block_dim()):
        metadata = descriptor[incidence]
        row = metadata[0]
        source = metadata[1] >> wp.int32(1)
        row_wrench = row_wrench0[source] if (metadata[1] & wp.int32(1)) == wp.int32(0) else row_wrench1[source]
        partial += row_scale[row] * delta[row] * row_wrench
    return wp.tile_sum(wp.tile(partial, preserve_type=True))[0]


@wp.kernel(enable_backward=False)
def _apply_direct_equality_descriptor_tiled_kernel(
    row_bodies: wp.array[wp.int32],
    body_row_start: wp.array[wp.int32],
    descriptor: wp.array[wp.vec2i],
    row_wrench0: wp.array[wp.spatial_vector],
    row_wrench1: wp.array[wp.spatial_vector],
    delta: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
    bodies: BodyContainer,
    active: wp.array[wp.int32],
    accumulated_impulse: wp.array[wp.float32],
):
    """Apply :func:`_apply_direct_equality_body` with one warp per body.

    Mechanism mounts carry dozens of rows; a serial gather on one thread
    bounded the whole launch. Lanes stride over the incidence list and a
    fixed-order tile reduction keeps the result deterministic. The threads
    also add the scaled impulses to ``accumulated_impulse``, one row each.
    """
    slot, lane = wp.tid()
    # Uniform per block: skip before the tile reduction.
    if active[0] == wp.int32(0):
        return
    # CPU tile launches run one lane per block.
    lanes = wp.block_dim()
    for row in range(slot * lanes + lane, accumulated_impulse.shape[0], row_bodies.shape[0] * lanes):
        accumulated_impulse[row] += row_scale[row] * delta[row]
    body = row_bodies[slot]
    wrench = _gather_body_wrench_tiled(
        body, lane, body_row_start, descriptor, row_wrench0, row_wrench1, delta, row_scale
    )
    if lane == 0 and body > wp.int32(0) and bodies.inverse_mass[body] > wp.float32(0.0):
        bodies.velocity[body] += bodies.inverse_mass[body] * wp.spatial_top(wrench)
        bodies.angular_velocity[body] += mat33_from_sym6(bodies.inverse_inertia_world[body]) * wp.spatial_bottom(wrench)


@wp.kernel(enable_backward=False)
def _compute_direct_bias_velocity_tiled_kernel(
    row_bodies: wp.array[wp.int32],
    body_row_start: wp.array[wp.int32],
    descriptor: wp.array[wp.vec2i],
    row_wrench0: wp.array[wp.spatial_vector],
    row_wrench1: wp.array[wp.spatial_vector],
    delta: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
    bodies: BodyContainer,
    bias_velocity: wp.array[wp.spatial_vector],
):
    """Store the velocity of each endpoint body's scaled row impulses, one warp per body.

    Bodies without rows keep their zero bias velocity.
    """
    slot, lane = wp.tid()
    body = row_bodies[slot]
    wrench = _gather_body_wrench_tiled(
        body, lane, body_row_start, descriptor, row_wrench0, row_wrench1, delta, row_scale
    )
    if lane == 0:
        value = wp.spatial_vectorf(0.0)
        if body > wp.int32(0) and bodies.inverse_mass[body] > wp.float32(0.0):
            linear = bodies.inverse_mass[body] * wp.spatial_top(wrench)
            angular = mat33_from_sym6(bodies.inverse_inertia_world[body]) * wp.spatial_bottom(wrench)
            value = wp.spatial_vectorf(linear[0], linear[1], linear[2], angular[0], angular[1], angular[2])
        bias_velocity[body] = value


#: Lanes that gather one body's row wrenches in the CUDA apply kernels.
_GATHER_LANES = 8
#: Threads per block of those kernels: sixteen bodies.
_GATHER_BLOCK = 128


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    wp::spatial_vector result = value;
    for (int offset = 4; offset > 0; offset >>= 1) {
        for (int component = 0; component < 6; ++component) {
            result[component] += __shfl_xor_sync(0xffffffffu, result[component], offset);
        }
    }
    return result;
#else
    return value;
#endif
"""
)
def _sum_gather_lanes(value: wp.spatial_vector) -> wp.spatial_vector:
    """Sum ``value`` over each aligned group of ``_GATHER_LANES`` lanes in a fixed butterfly order."""
    ...


@wp.func
def _gather_body_wrench_lanes(
    body: wp.int32,
    lane: wp.int32,
    body_row_start: wp.array[wp.int32],
    descriptor: wp.array[wp.vec2i],
    row_wrench0: wp.array[wp.spatial_vector],
    row_wrench1: wp.array[wp.spatial_vector],
    delta: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
) -> wp.spatial_vector:
    """Sum a body's scaled row wrenches over ``_GATHER_LANES`` lanes; ``body < 0`` contributes zero."""
    partial = wp.spatial_vector()
    if body >= wp.int32(0):
        for incidence in range(
            body_row_start[body] + lane, body_row_start[body + wp.int32(1)], wp.int32(_GATHER_LANES)
        ):
            metadata = descriptor[incidence]
            row = metadata[0]
            source = metadata[1] >> wp.int32(1)
            row_wrench = row_wrench0[source] if (metadata[1] & wp.int32(1)) == wp.int32(0) else row_wrench1[source]
            partial += row_scale[row] * delta[row] * row_wrench
    return _sum_gather_lanes(partial)


@wp.kernel(enable_backward=False)
def _apply_direct_equality_descriptor_lanes_kernel(
    row_bodies: wp.array[wp.int32],
    body_row_start: wp.array[wp.int32],
    descriptor: wp.array[wp.vec2i],
    row_wrench0: wp.array[wp.spatial_vector],
    row_wrench1: wp.array[wp.spatial_vector],
    delta: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
    bodies: BodyContainer,
    active: wp.array[wp.int32],
    accumulated_impulse: wp.array[wp.float32],
):
    """CUDA variant of :func:`_apply_direct_equality_descriptor_tiled_kernel`.

    A body's incidence list holds about a dozen rows, so a warp per body left
    most lanes idle and one-warp blocks capped residency. Here eight lanes
    gather each body and a block holds sixteen bodies; the launch is padded to
    whole blocks so every lane reaches the shuffle reduction.
    """
    tid = wp.tid()
    if active[0] == wp.int32(0):
        return
    threads = wp.int32(wp.static(_GATHER_BLOCK)) * (
        (row_bodies.shape[0] * wp.int32(_GATHER_LANES) + wp.int32(_GATHER_BLOCK - 1)) // wp.int32(_GATHER_BLOCK)
    )
    for row in range(tid, accumulated_impulse.shape[0], threads):
        accumulated_impulse[row] += row_scale[row] * delta[row]
    slot = tid // wp.int32(_GATHER_LANES)
    lane = tid - slot * wp.int32(_GATHER_LANES)
    body = wp.int32(-1)
    if slot < row_bodies.shape[0]:
        body = row_bodies[slot]
    wrench = _gather_body_wrench_lanes(
        body, lane, body_row_start, descriptor, row_wrench0, row_wrench1, delta, row_scale
    )
    if lane == 0 and body > wp.int32(0) and bodies.inverse_mass[body] > wp.float32(0.0):
        bodies.velocity[body] += bodies.inverse_mass[body] * wp.spatial_top(wrench)
        bodies.angular_velocity[body] += mat33_from_sym6(bodies.inverse_inertia_world[body]) * wp.spatial_bottom(wrench)


@wp.kernel(enable_backward=False)
def _compute_direct_bias_velocity_lanes_kernel(
    row_bodies: wp.array[wp.int32],
    body_row_start: wp.array[wp.int32],
    descriptor: wp.array[wp.vec2i],
    row_wrench0: wp.array[wp.spatial_vector],
    row_wrench1: wp.array[wp.spatial_vector],
    delta: wp.array[wp.float32],
    row_scale: wp.array[wp.float32],
    bodies: BodyContainer,
    bias_velocity: wp.array[wp.spatial_vector],
):
    """CUDA variant of :func:`_compute_direct_bias_velocity_tiled_kernel` with eight lanes per body."""
    tid = wp.tid()
    slot = tid // wp.int32(_GATHER_LANES)
    lane = tid - slot * wp.int32(_GATHER_LANES)
    body = wp.int32(-1)
    if slot < row_bodies.shape[0]:
        body = row_bodies[slot]
    wrench = _gather_body_wrench_lanes(
        body, lane, body_row_start, descriptor, row_wrench0, row_wrench1, delta, row_scale
    )
    if lane == 0 and body >= wp.int32(0):
        value = wp.spatial_vectorf(0.0)
        if body > wp.int32(0) and bodies.inverse_mass[body] > wp.float32(0.0):
            linear = bodies.inverse_mass[body] * wp.spatial_top(wrench)
            angular = mat33_from_sym6(bodies.inverse_inertia_world[body]) * wp.spatial_bottom(wrench)
            value = wp.spatial_vectorf(linear[0], linear[1], linear[2], angular[0], angular[1], angular[2])
        bias_velocity[body] = value


@functools.cache
def _make_fused_subgroup_projection_kernel(width: int, packed: bool):
    """Build, solve, accumulate, and apply one-panel mechanisms in one launch.

    Each dynamic body belongs to exactly one mechanism, so a subgroup can apply
    its own solution after a subgroup barrier. Row and body arithmetic match the
    separate RHS, solve, accumulation, and application kernels exactly.
    """
    solve_panel = make_subgroup_panel_solve_func(width, packed)

    @wp.kernel(enable_backward=False, module="unique", grid_stride=False)
    def project(
        mechanisms: wp.array[wp.int32],
        dimensions: wp.array[wp.int32],
        offsets: wp.array[wp.int32],
        tables: wp.array[wp.int32],
        panels: wp.array[wp.int32],
        permutation: wp.array[wp.int32],
        factor: wp.array[wp.float32],
        row_joint: wp.array[wp.int32],
        row_local: wp.array[wp.int32],
        row_dynamic: wp.array[wp.bool],
        joint_to_structural: wp.array[wp.int32],
        joint_parent: wp.array[wp.int32],
        joint_child: wp.array[wp.int32],
        row_wrench0: wp.array2d[wp.spatial_vector],
        row_wrench1: wp.array2d[wp.spatial_vector],
        row_bias: wp.array2d[wp.float32],
        velocity_reference: wp.array[wp.float32],
        accumulated_impulse: wp.array[wp.float32],
        dynamic_mass: wp.array[wp.float32],
        use_bias: wp.bool,
        relax_tolerance: wp.float32,
        row_scale: wp.array[wp.float32],
        mechanism_body_start: wp.array[wp.int32],
        mechanism_bodies: wp.array[wp.int32],
        body_row_start: wp.array[wp.int32],
        descriptor: wp.array[wp.vec2i],
        apply_wrench0: wp.array[wp.spatial_vector],
        apply_wrench1: wp.array[wp.spatial_vector],
        bodies: BodyContainer,
        copy_state: CopyStateContainer,
        average_copies: wp.bool,
        rhs: wp.array[wp.float32],
        delta: wp.array[wp.float32],
        row_limit_state: wp.array[wp.int32],
    ):
        task, lane = wp.tid()
        mechanism = mechanisms[task]
        dimension = dimensions[mechanism]
        start = offsets[mechanism]
        base = panels[tables[mechanism]] * wp.static(width * width)
        if wp.static(packed):
            base = task * wp.static(packed_lower_size(width))
        if average_copies:
            # Reduce this mechanism's overflow copies into its bodies before
            # any lane reads a body velocity. The slot order and the padded
            # eight-slot chunks match the standalone average kernel exactly.
            for body_slot in range(mechanism_body_start[mechanism] + lane, mechanism_body_start[mechanism + 1], width):
                body = mechanism_bodies[body_slot]
                count = copy_state.count_per_node[body]
                if count > wp.int32(0):
                    slot_start = wp.int32(0)
                    if body > wp.int32(0):
                        slot_start = copy_state.section_end[body - wp.int32(1)]
                    if copy_state.access_mode[slot_start] != wp.int32(ACCESS_MODE_STATIC):
                        slot_end = slot_start + count
                        sum_v = wp.vec3f(0.0)
                        sum_w = wp.vec3f(0.0)
                        for chunk in range(slot_start, slot_end, 8):
                            for lane_slot in range(8):
                                slot = chunk + lane_slot
                                value_v = wp.vec3f(0.0)
                                value_w = wp.vec3f(0.0)
                                if slot < slot_end:
                                    value_v = copy_state.velocity[slot]
                                    value_w = copy_state.angular_velocity[slot]
                                sum_v += value_v
                                sum_w += value_w
                        inv_count = wp.float32(1.0) / wp.float32(count)
                        bodies.velocity[body] = sum_v * inv_count
                        bodies.angular_velocity[body] = sum_w * inv_count
            sync_panel_subgroup(wp.static(width))
        row = wp.int32(-1)
        value = wp.float32(0.0)
        if lane < dimension:
            row = start + permutation[start + lane]
            value = _direct_equality_row_rhs(
                row,
                row_joint,
                row_local,
                row_dynamic,
                joint_to_structural,
                joint_parent,
                joint_child,
                row_wrench0,
                row_wrench1,
                row_bias,
                velocity_reference,
                accumulated_impulse,
                dynamic_mass,
                bodies,
                use_bias,
                row_scale,
                row_limit_state,
            )
            rhs[row] = value
        if not use_bias:
            # Repeat relaxation skips negligible corrections per mechanism
            # instead of requiring every mechanism in the scene to be quiet.
            active = lane < dimension and wp.abs(value) > relax_tolerance
            if not any_panel_subgroup(active, wp.static(width)):
                return
        value = solve_panel(factor, base, dimension, lane, value)
        if lane < dimension:
            delta[row] = value
            accumulated_impulse[row] += row_scale[row] * value
        # Body updates read the whole mechanism solution and must follow every
        # velocity read of the right-hand side.
        sync_panel_subgroup(wp.static(width))
        for entry in range(mechanism_body_start[mechanism] + lane, mechanism_body_start[mechanism + 1], width):
            _apply_direct_equality_body(
                mechanism_bodies[entry],
                body_row_start,
                descriptor,
                apply_wrench0,
                apply_wrench1,
                delta,
                row_scale,
                bodies,
            )

    return project


@wp.kernel(enable_backward=False)
def _build_direct_bias_rhs_kernel(
    row_joint: wp.array[wp.int32],
    row_local: wp.array[wp.int32],
    row_dynamic: wp.array[wp.bool],
    joint_to_structural: wp.array[wp.int32],
    row_bias: wp.array2d[wp.float32],
    row_scale: wp.array[wp.float32],
    rhs: wp.array[wp.float32],
):
    row = wp.tid()
    rhs[row] = wp.float32(0.0)
    if not row_dynamic[row]:
        rhs[row] = -row_scale[row] * row_bias[joint_to_structural[row_joint[row]], row_local[row]]


@wp.kernel(enable_backward=False)
def _apply_direct_bias_velocity_kernel(
    bias_velocity: wp.array[wp.spatial_vector],
    bodies: BodyContainer,
    scale: wp.float32,
):
    body = wp.tid()
    bodies.velocity[body] += scale * wp.spatial_top(bias_velocity[body])
    bodies.angular_velocity[body] += scale * wp.spatial_bottom(bias_velocity[body])


def _effective_joint_axes(
    model: Model,
    joint_dof_start: np.ndarray,
) -> np.ndarray:
    axes = np.zeros((int(model.joint_count), 3), dtype=np.float32)
    axes[:, 0] = 1.0
    model_axes = (
        np.asarray(model.joint_axis.numpy(), dtype=np.float32)
        if model.joint_axis is not None
        else np.empty((0, 3), dtype=np.float32)
    )
    joint_type = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    _axial, axial_joints, axial_dofs = _axial_joint_dofs(joint_type, joint_dof_start, len(model_axes))
    axes[axial_joints] = model_axes[axial_dofs]

    lengths = np.linalg.norm(axes, axis=1)
    nonzero = lengths > 1.0e-12
    axes[nonzero] /= lengths[nonzero, None]
    axes[~nonzero] = (1.0, 0.0, 0.0)
    return axes


def _material_rest_relative_orientations(model: Model) -> np.ndarray:
    """Read each rod's parent-to-child anchor rotation at zero strain.

    Rods store their structural rest in :attr:`newton.Model.joint_rest_q`, in
    the ``joint_q`` layout: zero translation followed by the relative anchor
    rotation as an xyzw quaternion.
    """
    rest = np.zeros((int(model.joint_count), 4), dtype=np.float32)
    rest[:, 3] = 1.0
    joint_type = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    rods = np.flatnonzero(joint_type == int(JointType.ROD))
    if rods.size == 0:
        return rest
    rotation_start = np.asarray(model.joint_q_start.numpy(), dtype=np.int64)[rods] + 3
    relative = np.asarray(model.joint_rest_q.numpy(), dtype=np.float32)[rotation_start[:, None] + np.arange(4)]
    norm = np.linalg.norm(relative, axis=1)
    valid = norm > 1.0e-12
    relative[valid] /= norm[valid, None]
    relative[~valid] = (0.0, 0.0, 0.0, 1.0)
    relative[relative[:, 3] < 0.0] *= -1.0
    rest[rods] = relative
    return rest


class DirectEqualitySystem:
    """Batched fixed-pattern direct equality systems, one per mechanism."""

    def __init__(
        self,
        model: Model,
        bodies: BodyContainer,
        *,
        excluded_joint_mask: np.ndarray | None = None,
        effective_joint_dof_start: np.ndarray | None = None,
        effective_joint_target_start: np.ndarray | None = None,
        regularization: float = _FP32_BASE_REGULARIZATION,
        temporal_substeps: int | None = None,
        direct_joint_friction: bool = False,
        fixed_joint_rows: bool = False,
        predict_anchor_arc: bool = True,
    ):
        self.model = model
        self._microstep_joint = wp.empty(0, dtype=wp.bool, device=model.device)
        self._microstep_count = 1
        #: Microsteps of the current substep a local drive has entered, 1-based.
        self._microstep_index = 1
        #: Time [s] from the control write (the step start) to the current substep's start.
        self.drive_target_start = 0.0
        self._microstep_sum = wp.empty(0, dtype=wp.float32, device=model.device)
        self._microstep_seed = wp.empty(0, dtype=wp.float32, device=model.device)
        self._microstep_previous = wp.empty(0, dtype=wp.bool, device=model.device)
        self.fixed_joint_rows = bool(fixed_joint_rows)
        self._direct_joint_friction = bool(direct_joint_friction)
        self._predict_anchor_arc = predict_anchor_arc
        self.bodies = bodies
        self.set_temporal_substeps(temporal_substeps)
        joint_types = np.asarray(model.joint_type.numpy(), dtype=np.int32)
        joint_dof_start = (
            np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
            if effective_joint_dof_start is None
            else np.asarray(effective_joint_dof_start, dtype=np.int32)
        )
        joint_count = int(model.joint_count)
        if joint_dof_start.shape != (joint_count,):
            raise ValueError("effective joint DoF array must contain one entry per Newton joint")
        joint_target_start = (
            joint_dof_start
            if effective_joint_target_start is None
            else np.asarray(effective_joint_target_start, dtype=np.int32)
        )
        if joint_target_start.shape != (joint_count,):
            raise ValueError("effective joint target indices must contain one entry per Newton joint")
        excluded = (
            np.asarray(excluded_joint_mask, dtype=bool)
            if excluded_joint_mask is not None
            else np.zeros(joint_count, dtype=bool)
        )
        (
            generic_linear_axes_np,
            generic_angular_axes_np,
            generic_linear_count_np,
            generic_angular_count_np,
            structural_row_counts,
        ) = _generic_d6_constraint_bases(model)
        drive_dof_mask, bounded_dof_mask = _drive_dof_masks(model)
        model_dof_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
        friction_dof_mask = np.zeros(int(model.joint_dof_count), dtype=bool)
        friction_joints = np.empty(0, dtype=np.int32)
        friction_dofs = np.empty(0, dtype=np.int32)
        if self._direct_joint_friction:
            model_friction = np.asarray(model.joint_friction.numpy(), dtype=np.float32)
            enabled = (
                np.asarray(model.joint_enabled.numpy(), dtype=bool)
                if model.joint_enabled is not None
                else np.ones(joint_count, dtype=bool)
            )
            axial = np.isin(joint_types, (int(JointType.REVOLUTE), int(JointType.PRISMATIC)))
            friction_joints = np.flatnonzero(axial & enabled & ~excluded)
            friction_dofs = model_dof_start[friction_joints]
            active = (friction_dofs >= 0) & (friction_dofs < len(model_friction))
            friction_joints = friction_joints[active]
            friction_dofs = friction_dofs[active]
            active = model_friction[friction_dofs] > 0.0
            friction_joints = friction_joints[active]
            friction_dofs = friction_dofs[active]
            friction_dof_mask[friction_dofs] = True
        dynamic_joint_mask, direct_drive_joint_mask, bounded_drive_joint_mask, dynamic_joint_dofs, limit_dof_mask = (
            self._dynamic_rows(model, joint_dof_start, excluded, drive_dof_mask, bounded_dof_mask)
        )
        self._limit_dof_candidates = limit_dof_mask
        self._excluded_joint_mask = excluded
        self._joint_dof_start_np = joint_dof_start.copy()
        self._joint_target_start_np = joint_target_start.copy()
        self.dynamic_joint_mask = dynamic_joint_mask
        self.dynamic_joint_dofs = dynamic_joint_dofs
        self.direct_drive_joint_mask = direct_drive_joint_mask
        self.bounded_drive_joint_mask = bounded_drive_joint_mask
        self.direct_friction_dof_mask = friction_dof_mask
        self.has_direct_friction = bool(len(friction_joints))
        self.has_dynamic_rows = bool(np.any(dynamic_joint_mask))
        self.has_multi_axis_dynamic_rows = any(
            dofs and joint_types[joint] not in (int(JointType.REVOLUTE), int(JointType.PRISMATIC))
            for joint, dofs in enumerate(dynamic_joint_dofs)
        )
        if self.fixed_joint_rows:
            # Joints created at runtime may add multi-axis dynamic rows later.
            self.has_dynamic_rows = True
            self.has_multi_axis_dynamic_rows = True
            # Exact-owned joints keep their structural rows here too: the
            # exact solve runs between contact sweeps, so these rows hold
            # mechanisms rigid under contact load during each sweep.
            self.fixed_row_count = structural_row_counts + np.asarray([len(dofs) for dofs in dynamic_joint_dofs])
            self.topology = build_fixed_row_topology(model, structural_row_counts, dynamic_joint_dofs)
        else:
            self.topology = build_direct_equality_topology(
                model,
                excluded_joint_mask=excluded,
                dynamic_joint_mask=dynamic_joint_mask,
                dynamic_joint_dofs=dynamic_joint_dofs,
                structural_row_counts=structural_row_counts,
            )
        # Own only the bounds that received a mechanism row; joints without
        # structural rows stay outside the mechanisms and keep inequality rows.
        row_dofs = np.asarray(self.topology.row_dof, dtype=np.int64)
        present = row_dofs[np.asarray(self.topology.row_dynamic, dtype=bool) & (row_dofs >= 0)]
        self.direct_limit_dof_mask = np.zeros_like(limit_dof_mask)
        self.direct_limit_dof_mask[present] = limit_dof_mask[present]
        self.has_bounded_drives = bool(np.any(bounded_drive_joint_mask))
        self.regularization = float(regularization)
        row_regularization = np.full(len(self.topology.row_joint), self.regularization, dtype=np.float32)
        limited_rows = np.asarray(self.topology.row_dynamic, dtype=bool) & (row_dofs >= 0)
        limited_rows[limited_rows] = self.direct_limit_dof_mask[row_dofs[limited_rows]]
        for mechanism, (needs_rank_floor, repeated_pair, has_cycle) in enumerate(
            zip(
                self.topology.mechanism_requires_rank_floor,
                self.topology.mechanism_has_repeated_pair,
                self.topology.mechanism_has_cycle,
                strict=True,
            )
        ):
            start = int(self.topology.mechanism_row_start[mechanism])
            end = int(self.topology.mechanism_row_start[mechanism + 1])
            mechanism_regularization = row_regularization[start:end]
            structural_rows = ~self.topology.row_dynamic[start:end]
            mechanism_regularization[structural_rows] = (
                max(
                    self.regularization,
                    _FP32_REPEATED_PAIR_REGULARIZATION if repeated_pair else _FP32_RANK_REGULARIZATION,
                )
                if needs_rank_floor
                else (self.regularization if has_cycle else min(self.regularization, _FP32_STRUCTURAL_REGULARIZATION))
            )
        # Bounds active together around a closed loop are redundant and their
        # reactions statically indeterminate. The redundant-pair floor keeps
        # each one nearly rigid but lets an inconsistency settle in the
        # stops rather than open the structural joints.
        row_regularization[limited_rows] = max(self.regularization, _FP32_RANK_REGULARIZATION)
        self.row_regularization = wp.array(row_regularization, dtype=wp.float32, device=model.device)
        self.enabled = bool(self.topology.dimensions)
        self.factor_stream = None
        self.factor_ready_event = None
        self.factor_done_event = None
        # Factor issued by prefactor_async (pending) and consumed by this substep (issued).
        self._prefactored = False
        self._factor_issued = False
        self._factor_joined = False
        # Set by :meth:`prepare_and_defer_factor` until the next substep; the
        # device flag tells whether the deferred factor is still due.
        self._factor_deferred = False
        self._factor_pending = wp.zeros(1, dtype=wp.int32, device=model.device)
        if not self.enabled:
            return

        device = model.device
        if device.is_cuda:
            self.factor_stream = wp.Stream(device)
            self.factor_ready_event = wp.Event(device)
            self.factor_done_event = wp.Event(device)
        structural_count = len(self.topology.joints)
        row_count = len(self.topology.row_joint)
        joint_to_structural = np.full(joint_count, -1, dtype=np.int32)
        joint_to_structural[self.topology.joints] = np.arange(structural_count, dtype=np.int32)

        self.structural_joints = wp.array(self.topology.joints, dtype=wp.int32, device=device)
        if self.fixed_joint_rows:
            joint_row_start = np.arange(structural_count, dtype=np.int32) * _MAX_ROWS
            joint_row_count = np.full(structural_count, _MAX_ROWS, dtype=np.int32)
        else:
            joint_row_start = np.empty(structural_count, dtype=np.int32)
            joint_row_count = np.empty(structural_count, dtype=np.int32)
            for structural, joint in enumerate(self.topology.joints):
                rows = np.flatnonzero(self.topology.row_joint == joint)
                joint_row_start[structural] = rows[0]
                joint_row_count[structural] = len(rows)
        self.joint_row_start = wp.array(joint_row_start, dtype=wp.int32, device=device)
        self.joint_row_count = wp.array(joint_row_count, dtype=wp.int32, device=device)
        self.constraint_cids = None
        self.effective_joint_axis = wp.array(
            _effective_joint_axes(model, joint_dof_start),
            dtype=wp.vec3,
            device=device,
        )
        self.generic_linear_axes = wp.array(
            generic_linear_axes_np.reshape(-1, 3),
            dtype=wp.vec3,
            device=device,
        )
        self.generic_angular_axes = wp.array(
            generic_angular_axes_np.reshape(-1, 3),
            dtype=wp.vec3,
            device=device,
        )
        self.generic_linear_count = wp.array(generic_linear_count_np, dtype=wp.int32, device=device)
        self.generic_angular_count = wp.array(generic_angular_count_np, dtype=wp.int32, device=device)
        self.material_rest_relative_orientation = wp.array(
            _material_rest_relative_orientations(model),
            dtype=wp.quat,
            device=device,
        )
        self.effective_joint_dof_start = wp.array(joint_dof_start, dtype=wp.int32, device=device)
        self.effective_joint_target_start = wp.array(joint_target_start, dtype=wp.int32, device=device)
        self.row_joint = wp.array(self.topology.row_joint, dtype=wp.int32, device=device)
        self.row_local = wp.array(self.topology.row_local, dtype=wp.int32, device=device)
        self.row_dynamic = wp.array(self.topology.row_dynamic, dtype=wp.bool, device=device)
        self.row_dof = wp.array(self.topology.row_dof, dtype=wp.int32, device=device)
        self.joint_to_structural = wp.array(joint_to_structural, dtype=wp.int32, device=device)
        self.body_row_start = wp.array(self.topology.body_row_start, dtype=wp.int32, device=device)
        self.body_rows = wp.array(self.topology.body_rows, dtype=wp.int32, device=device)
        self.row_count = wp.zeros(structural_count, dtype=wp.int32, device=device)
        # Store only the largest row block this topology can prepare. Native
        # axial joints also prepare their free-axis row for drive/friction use.
        prepared_counts = structural_row_counts[self.topology.joints] + np.isin(
            joint_types[self.topology.joints], (int(JointType.REVOLUTE), int(JointType.PRISMATIC))
        )
        row_width = max(int(self.topology.row_local.max()) + 1, int(prepared_counts.max()))
        # Rows are indexed ``[structural, local]`` but stored local-major, so
        # the one-thread-per-joint preparation stores neighbouring joints'
        # rows at neighbouring addresses instead of ``row_width`` apart.
        storage_shape = (row_width, structural_count)
        wrench0_storage = wp.zeros(storage_shape, dtype=wp.spatial_vector, device=device)
        wrench1_storage = wp.zeros(storage_shape, dtype=wp.spatial_vector, device=device)
        self.row_wrench0 = wrench0_storage.transpose()
        self.row_wrench1 = wrench1_storage.transpose()
        self.row_bias = wp.zeros(storage_shape, dtype=wp.float32, device=device).transpose()
        descriptor = _build_body_row_wrench_descriptors(
            self.topology,
            joint_to_structural,
            np.asarray(model.joint_parent.numpy(), dtype=np.int32),
            np.asarray(model.joint_child.numpy(), dtype=np.int32),
            structural_count,
        )
        self._body_row_wrench_descriptors = wp.array(descriptor, dtype=wp.vec2i, device=device)
        self._apply_wrench0 = wrench0_storage.flatten()
        self._apply_wrench1 = wrench1_storage.flatten()
        self.row_error = wp.zeros(storage_shape, dtype=wp.float32, device=device).transpose()
        self.row_stiffness = wp.zeros(storage_shape, dtype=wp.float32, device=device).transpose()
        self.row_damping = wp.zeros(storage_shape, dtype=wp.float32, device=device).transpose()
        row_direct_drive = np.zeros(row_count, dtype=bool)
        row_bounded_drive = np.zeros(row_count, dtype=bool)
        row_target_q = np.zeros(row_count, dtype=np.int32)
        joint_target_q_start = np.asarray(model.joint_target_q_start.numpy(), dtype=np.int32)
        model_qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
        joint_types = np.asarray(model.joint_type.numpy(), dtype=np.int32)
        for row, (joint, dof) in enumerate(zip(self.topology.row_joint, self.topology.row_dof, strict=True)):
            if self.topology.row_dynamic[row] and dof >= 0:
                drive_supported = joint_types[joint] in (
                    int(JointType.REVOLUTE),
                    int(JointType.PRISMATIC),
                ) or joint_types[joint] == int(JointType.D6)
                row_direct_drive[row] = drive_supported and drive_dof_mask[dof]
                row_bounded_drive[row] = drive_supported and bounded_dof_mask[dof]
                row_target_q[row] = int(joint_target_q_start[joint]) + dof - int(model_qd_start[joint])
        self.row_direct_drive = wp.array(row_direct_drive, dtype=wp.bool, device=device)
        self.row_bounded_drive = wp.array(row_bounded_drive, dtype=wp.bool, device=device)
        row_dofs = np.asarray(self.topology.row_dof, dtype=np.int64)
        row_limited = np.asarray(self.topology.row_dynamic, dtype=bool) & (row_dofs >= 0)
        row_limited[row_limited] = self.direct_limit_dof_mask[row_dofs[row_limited]]
        limit_lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float32)
        limit_upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float32)
        row_lower = np.zeros(row_count, dtype=np.float32)
        row_upper = np.zeros(row_count, dtype=np.float32)
        row_lower[row_limited] = limit_lower[row_dofs[row_limited]]
        row_upper[row_limited] = limit_upper[row_dofs[row_limited]]
        self.row_limited = wp.array(row_limited, dtype=wp.bool, device=device)
        self.row_limit_lower = wp.array(row_lower, dtype=wp.float32, device=device)
        self.row_limit_upper = wp.array(row_upper, dtype=wp.float32, device=device)
        # Active bound of each limited row: -1 lower, +1 upper, 0 free. Each
        # substep's snapshot updates it before the factor.
        self.row_limit_state = wp.zeros(row_count, dtype=wp.int32, device=device)
        self.row_target_q = wp.array(row_target_q, dtype=wp.int32, device=device)
        self.friction_joints = wp.array(friction_joints, dtype=wp.int32, device=device)
        self.friction_dofs = wp.array(friction_dofs, dtype=wp.int32, device=device)
        self.friction_impulse = wp.zeros(len(friction_joints), dtype=wp.spatial_vector, device=device)
        self.dynamic_mass = wp.zeros(row_count, dtype=wp.float32, device=device)
        self.dynamic_old_velocity = wp.zeros(row_count, dtype=wp.float32, device=device)
        self.dynamic_coordinate = wp.zeros(row_count, dtype=wp.float32, device=device)
        self.velocity_reference = wp.zeros(row_count, dtype=wp.float32, device=device)
        self.drive_active_set_flag = wp.zeros(1, dtype=wp.int32, device=device)
        self._bound_scan_flags = self.drive_active_set_flag
        #: Called as ``after_factor_change(use_bias)`` inside the graph branch that
        #: refactors after a bound change, to refresh responses derived from the
        #: factor (contact mobility, bias velocity).
        self.after_factor_change = None
        self.drive_saturated = wp.zeros(row_count, dtype=wp.bool, device=device)
        self.accumulated_impulse = wp.zeros(row_count, dtype=wp.float32, device=device)
        joint_q = np.asarray(model.joint_q.numpy(), dtype=np.float32)
        joint_q_start = np.asarray(model.joint_q_start.numpy(), dtype=np.int32)
        joint_qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
        joint_dof_dim = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int32)
        joint_type = np.asarray(model.joint_type.numpy(), dtype=np.int32)
        previous_coordinate = np.zeros(row_count, dtype=np.float32)
        coordinate_revolutions = np.zeros(row_count, dtype=np.int32)
        for row, (joint, dof) in enumerate(zip(self.topology.row_joint, self.topology.row_dof, strict=True)):
            if not self.topology.row_dynamic[row]:
                continue
            dof_offset = int(dof) - int(joint_qd_start[joint])
            is_single_d6_angular = (
                joint_type[joint] == int(JointType.D6)
                and int(joint_dof_dim[joint, 1]) == 1
                and dof_offset >= int(joint_dof_dim[joint, 0])
            )
            if joint_type[joint] != int(JointType.REVOLUTE) and not is_single_d6_angular:
                continue
            q = float(joint_q[int(joint_q_start[joint]) + dof_offset])
            turns = int(np.floor((q + np.pi) / (2.0 * np.pi)))
            previous_coordinate[row] = q - turns * (2.0 * np.pi)
            coordinate_revolutions[row] = turns
        self.previous_coordinate = wp.array(previous_coordinate, dtype=wp.float32, device=device)
        self.coordinate_revolutions = wp.array(coordinate_revolutions, dtype=wp.int32, device=device)
        dof_count = max(1, int(model.joint_dof_count))
        self.joint_target_ke = (
            model.joint_target_ke
            if model.joint_target_ke is not None
            else wp.zeros(dof_count, dtype=wp.float32, device=device)
        )
        self.joint_target_kd = (
            model.joint_target_kd
            if model.joint_target_kd is not None
            else wp.zeros(dof_count, dtype=wp.float32, device=device)
        )
        self.joint_damping = (
            model.joint_damping
            if model.joint_damping is not None
            else wp.zeros(dof_count, dtype=wp.float32, device=device)
        )
        self.joint_friction = (
            model.joint_friction
            if model.joint_friction is not None
            else wp.zeros(dof_count, dtype=wp.float32, device=device)
        )
        self.control_target_q = model.joint_target_q
        self.control_target_qd = model.joint_target_qd

        self.rhs = wp.zeros(row_count, dtype=wp.float32, device=device)
        self.delta = wp.zeros(row_count, dtype=wp.float32, device=device)
        self.bias_rhs = wp.zeros(row_count, dtype=wp.float32, device=device)
        self.bias_delta = wp.zeros(row_count, dtype=wp.float32, device=device)
        self.bias_velocity = wp.zeros(int(model.body_count) + 1, dtype=wp.spatial_vector, device=device)
        self.solve_active = wp.zeros(1, dtype=wp.int32, device=device)
        # Biased solves also solve the bias right-hand side when the factor
        # shares one pass between both; the flag tells compute_bias_velocity
        # whether that solution still matches the factor and the rows.
        self._pairs_bias_solve = False
        self._bias_delta_current = wp.zeros(1, dtype=wp.int32, device=device)
        #: Set whenever a solve changes body velocities; inequality sweeps clear
        #: and read it to skip worlds at a fixed point (see PhoenXWorld._sweep_idle_inputs).
        self.sweep_dirty = wp.ones(1, dtype=wp.int32, device=device)
        self._always_active = wp.ones(1, dtype=wp.int32, device=device)
        self.row_scale = wp.ones(row_count, dtype=wp.float32, device=device)
        # Body responses of each row's endpoint wrenches, from the diagonal pass for the assembly.
        self._row_response0 = wp.zeros(row_count, dtype=wp.spatial_vector, device=device)
        self._row_response1 = wp.zeros(row_count, dtype=wp.spatial_vector, device=device)
        self._fused_projection = None
        self._fused_covers_dynamic_bodies = False
        # Bound activations refactor only the changed mechanisms when the
        # mechanism factor supports a refactor mask; empty means refactor all.
        self._bound_row_mechanism = wp.empty(0, dtype=wp.int32, device=device)
        self._bound_changed_mechanism = wp.empty(0, dtype=wp.int32, device=device)
        if self.fixed_joint_rows:
            # Fixed rows are solved as local blocks; there is no mechanism factor.
            self.solver = None
            return
        inverse_mass = np.asarray(model.body_inv_mass.numpy(), dtype=np.float32)
        joint_parent = np.asarray(model.joint_parent.numpy(), dtype=np.int32)
        joint_child = np.asarray(model.joint_child.numpy(), dtype=np.int32)
        row_bodies = tuple(
            frozenset(
                body
                for body in (int(joint_parent[joint]), int(joint_child[joint]))
                if body >= 0 and inverse_mass[body] > 0.0
            )
            for joint in self.topology.row_joint
        )
        panel_block_size = _select_panel_block_size(
            self.topology,
            joint_parent,
            joint_child,
            inverse_mass,
        )
        self.solver = FixedPatternPanelLLT(
            self.topology.dimensions,
            self.topology.mechanism_row_start,
            self.topology.permutation,
            row_bodies,
            block_size=panel_block_size,
            device=device,
        )
        symbolic = self.solver.symbolic
        if self.has_bounded_drives and self.solver.supports_partial_factor:
            row_mechanism = (
                np.searchsorted(np.asarray(self.topology.mechanism_row_start), np.arange(row_count), side="right") - 1
            )
            self._bound_row_mechanism = wp.array(row_mechanism.astype(np.int32), dtype=wp.int32, device=device)
            # A scan clears its global change flag and per-mechanism flags together.
            self._bound_scan_flags = wp.zeros(1 + len(self.topology.dimensions), dtype=wp.int32, device=device)
            self.drive_active_set_flag = self._bound_scan_flags[:1]
            self._bound_changed_mechanism = self._bound_scan_flags[1:]
        self.matrix_row = wp.array(symbolic.matrix_row, dtype=wp.int32, device=device)
        self.matrix_column = wp.array(symbolic.matrix_column, dtype=wp.int32, device=device)
        self.matrix_storage = wp.array(symbolic.matrix_storage, dtype=wp.int32, device=device)
        # Resolve the static endpoint incidence of every matrix entry once, so
        # the assembly loads two packed records instead of chasing joints.
        joint_parent_np = np.asarray(model.joint_parent.numpy(), dtype=np.int32)
        joint_child_np = np.asarray(model.joint_child.numpy(), dtype=np.int32)
        row_joint_np = np.asarray(self.topology.row_joint, dtype=np.int32)
        row_body0 = joint_parent_np[row_joint_np] + 1
        row_body1 = joint_child_np[row_joint_np] + 1
        self._row_meta = wp.array(
            np.column_stack((row_body0, row_body1, joint_to_structural[row_joint_np], self.topology.row_local)).astype(
                np.int32
            ),
            dtype=wp.vec4i,
            device=device,
        )
        entry_row = np.asarray(symbolic.matrix_row, dtype=np.int32)
        entry_column = np.asarray(symbolic.matrix_column, dtype=np.int32)
        entry_sides = np.where(entry_row == entry_column, 16, 0).astype(np.int32)
        for endpoint, body in enumerate((row_body0[entry_row], row_body1[entry_row])):
            side = np.where(body == row_body0[entry_column], 1, np.where(body == row_body1[entry_column], 2, 0))
            side = np.where(body > 0, side, 0)
            entry_sides |= (side << (2 * endpoint)).astype(np.int32)
        self._entry_meta = wp.array(
            np.column_stack(
                (entry_row, entry_column, np.asarray(symbolic.matrix_storage, dtype=np.int32), entry_sides)
            ).astype(np.int32),
            dtype=wp.vec4i,
            device=device,
        )
        self.diagonal_index = wp.array(symbolic.diagonal_storage, dtype=wp.int32, device=device)
        self.matrix = self.solver.matrix
        self.max_dimension = max(self.topology.dimensions)
        self._fused_relax_tolerance = _DIRECT_RELAX_RESIDUAL_TOLERANCE
        self._copy_state_sentinel = copy_state_container_zeros(capacity=1, num_nodes=1, device=device)
        solver = self.solver
        if (
            solver.subgroup_mechanism.size == len(self.topology.dimensions)
            and solver.cooperative_mechanism.size == 0
            and solver._pcr is None
            and not solver._use_push_solve
        ):
            # Dynamic endpoints are united into one mechanism, so each body
            # receives impulses from the rows of exactly one subgroup.
            row_start = self.topology.mechanism_row_start
            mechanism_bodies = [
                sorted(frozenset().union(*row_bodies[row_start[mechanism] : row_start[mechanism + 1]]))
                for mechanism in range(len(self.topology.dimensions))
            ]
            flat_bodies = np.asarray([body + 1 for bodies in mechanism_bodies for body in bodies], dtype=np.int32)
            if np.unique(flat_bodies).size != flat_bodies.size:
                raise ValueError("Direct equality mechanisms must not share dynamic bodies")
            body_start = np.concatenate(([0], np.cumsum([len(bodies) for bodies in mechanism_bodies]))).astype(np.int32)
            self._fused_projection = _make_fused_subgroup_projection_kernel(solver.block_size, solver.subgroup_packed)
            # Every dynamic body in a mechanism means the projection can also
            # reduce all mass-splitting copies, replacing the separate average.
            self._fused_covers_dynamic_bodies = int(np.count_nonzero(inverse_mass > 0.0)) == int(flat_bodies.size)
            self._mechanism_body_start = wp.array(body_start, dtype=wp.int32, device=device)
            self._apply_bodies = wp.array(flat_bodies, dtype=wp.int32, device=device)
        else:
            # Free bodies have no equality impulse, even when awake.
            endpoints = np.flatnonzero(np.diff(self.topology.body_row_start))
            self._apply_bodies = wp.array(endpoints, dtype=wp.int32, device=device)
            self._pairs_bias_solve = solver.supports_paired_solve

    @property
    def fuses_copy_average(self) -> bool:
        """Whether :meth:`solve` can average overflow copies for every dynamic body."""
        return self._fused_projection is not None and self._fused_covers_dynamic_bodies

    @property
    def joint_mask(self) -> np.ndarray:
        mask = np.zeros(int(self.model.joint_count), dtype=bool)
        if self.enabled:
            mask[self.topology.joints] = True
        return mask

    def _dynamic_rows(self, model, joint_dof_start, excluded, drive_dof_mask, bounded_dof_mask):
        """Return dynamic-row joint masks, per-joint row DoFs, and the exact-owned limit DoFs."""
        dynamic_joint_mask, direct_drive_joint_mask, bounded_drive_joint_mask = _dynamic_joint_masks(
            model, joint_dof_start, excluded, drive_dof_mask, bounded_dof_mask
        )
        dynamic_joint_dofs = list(_active_dynamic_dofs(model, joint_dof_start, excluded, drive_dof_mask))
        for joint in np.flatnonzero(dynamic_joint_mask):
            if not dynamic_joint_dofs[joint]:
                dynamic_joint_dofs[joint] = (int(joint_dof_start[joint]),)
        # Local block systems keep their inequality rows; only a mechanism factor owns limits.
        limit_dof_mask = (
            np.zeros(int(model.joint_dof_count), dtype=bool)
            if self.fixed_joint_rows
            else _direct_limit_dof_mask(model, excluded)
        )
        qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int32)
        dof_dim = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int32)
        for joint in range(len(dynamic_joint_dofs)):
            start = int(qd_start[joint])
            limited = np.flatnonzero(limit_dof_mask[start : start + int(dof_dim[joint].sum())]) + start
            if limited.size:
                dynamic_joint_dofs[joint] = tuple(sorted(set(dynamic_joint_dofs[joint]) | {int(d) for d in limited}))
        dynamic_joint_dofs = tuple(dynamic_joint_dofs)
        dynamic_joint_mask |= np.asarray([bool(dofs) for dofs in dynamic_joint_dofs], dtype=bool)
        return dynamic_joint_mask, direct_drive_joint_mask, bounded_drive_joint_mask, dynamic_joint_dofs, limit_dof_mask

    def refresh_joint_properties(self) -> None:
        """Rebuild topology only when scalar dynamics rows change ownership."""
        drive_dof_mask, bounded_dof_mask = _drive_dof_masks(self.model)
        friction_dof_mask = np.zeros(int(self.model.joint_dof_count), dtype=bool)
        if self._direct_joint_friction:
            joint_type = np.asarray(self.model.joint_type.numpy(), dtype=np.int32)
            model_dof_start = np.asarray(self.model.joint_qd_start.numpy(), dtype=np.int32)
            model_friction = np.asarray(self.model.joint_friction.numpy(), dtype=np.float32)
            enabled = (
                np.asarray(self.model.joint_enabled.numpy(), dtype=bool)
                if self.model.joint_enabled is not None
                else np.ones(int(self.model.joint_count), dtype=bool)
            )
            axial = np.isin(joint_type, (int(JointType.REVOLUTE), int(JointType.PRISMATIC)))
            joints = np.flatnonzero(axial & enabled & ~self._excluded_joint_mask)
            dofs = model_dof_start[joints]
            valid = (dofs >= 0) & (dofs < len(model_friction))
            dofs = dofs[valid]
            friction_dof_mask[dofs[model_friction[dofs] > 0.0]] = True
        dynamic_joint_mask, direct_drive_joint_mask, bounded_drive_joint_mask, dynamic_joint_dofs, limit_dof_mask = (
            self._dynamic_rows(
                self.model, self._joint_dof_start_np, self._excluded_joint_mask, drive_dof_mask, bounded_dof_mask
            )
        )
        if (
            np.array_equal(limit_dof_mask, self._limit_dof_candidates)
            and np.array_equal(dynamic_joint_mask, self.dynamic_joint_mask)
            and dynamic_joint_dofs == self.dynamic_joint_dofs
            and np.array_equal(
                direct_drive_joint_mask,
                self.direct_drive_joint_mask,
            )
            and np.array_equal(bounded_drive_joint_mask, self.bounded_drive_joint_mask)
            and np.array_equal(friction_dof_mask, self.direct_friction_dof_mask)
        ):
            return
        self.__init__(
            self.model,
            self.bodies,
            excluded_joint_mask=self._excluded_joint_mask,
            effective_joint_dof_start=self._joint_dof_start_np,
            effective_joint_target_start=self._joint_target_start_np,
            regularization=self.regularization,
            direct_joint_friction=self._direct_joint_friction,
        )

    def refresh_cable_rest_state(self) -> None:
        """Refresh rod zero-strain rotations after ``model.joint_rest_q`` edits."""
        if not self.enabled:
            return
        self.material_rest_relative_orientation.assign(_material_rest_relative_orientations(self.model))

    def bind_constraint_indices(self, joint_idx_to_cid: wp.array[wp.int32]) -> None:
        """Bind Newton joint indices to the world's diagnostic columns."""
        self.constraint_cids = joint_idx_to_cid

    def gather_constraint_wrenches(self, out: wp.array[wp.spatial_vector], idt: wp.float32) -> None:
        """Add direct equality reactions to the common per-column diagnostics."""
        if not self.enabled or self.constraint_cids is None:
            return
        wp.launch(
            _gather_direct_reaction_wrenches_kernel,
            dim=len(self.topology.joints),
            inputs=[
                self.structural_joints,
                self.joint_row_start,
                self.joint_row_count,
                self.constraint_cids,
                self.row_wrench1,
                self.accumulated_impulse,
                idt,
            ],
            outputs=[out],
            device=self.model.device,
        )
        if self.has_direct_friction:
            wp.launch(
                _gather_direct_friction_wrenches_kernel,
                dim=len(self.friction_joints),
                inputs=[
                    self.friction_joints,
                    self.constraint_cids,
                    self.friction_impulse,
                    idt,
                ],
                outputs=[out],
                device=self.model.device,
            )

    def set_drive_target_start(self, start: float) -> None:
        """Set the time [s] from the control write to the next substep, for moving drive setpoints."""
        self.drive_target_start = float(start)

    def set_control_targets(
        self,
        target_q: wp.array[wp.float32],
        target_qd: wp.array[wp.float32],
    ) -> None:
        """Select the control arrays read by subsequent direct-drive solves."""
        self.control_target_q = target_q
        self.control_target_qd = target_qd

    def set_temporal_substeps(self, substeps: int | None) -> None:
        """Select joint correction before graph capture; None restores soft rows."""
        self._prepare_rows_kernel = get_prepare_direct_equality_rows_kernel(
            substeps, predict_anchor_arc=self._predict_anchor_arc and substeps is None
        )

    def refresh_geometry(self, idt: wp.float32) -> None:
        """Refresh body-space rows without changing impulses or drive references."""
        if not self.enabled:
            return
        if self._pairs_bias_solve:
            self._bias_delta_current.zero_()
        wp.launch(
            self._prepare_rows_kernel,
            dim=len(self.topology.joints),
            inputs=[
                self.structural_joints,
                self.effective_joint_axis,
                self.generic_linear_axes,
                self.generic_angular_axes,
                self.generic_linear_count,
                self.generic_angular_count,
                self.model.joint_type,
                self.model.joint_parent,
                self.model.joint_child,
                self.effective_joint_dof_start,
                self.model.joint_dof_dim,
                self.model.joint_X_p,
                self.model.joint_X_c,
                self.material_rest_relative_orientation,
                self.joint_target_ke,
                self.joint_target_kd,
                self.bodies,
                idt,
                self.row_count,
                self.row_wrench0,
                self.row_wrench1,
                self.row_bias,
                self.row_error,
                self.row_stiffness,
                self.row_damping,
            ],
            device=self.model.device,
        )
        if self.has_multi_axis_dynamic_rows:
            wp.launch(
                _prepare_direct_dynamic_rows_kernel,
                dim=len(self.topology.row_joint),
                inputs=[
                    self.row_joint,
                    self.row_local,
                    self.row_dynamic,
                    self.row_dof,
                    self.joint_to_structural,
                    self.model.joint_parent,
                    self.model.joint_child,
                    self.model.joint_type,
                    self.model.joint_qd_start,
                    self.model.joint_dof_dim,
                    self.model.joint_axis,
                    self.model.joint_X_p,
                    self.model.joint_X_c,
                    self.bodies,
                    self.row_wrench0,
                    self.row_wrench1,
                    self.row_bias,
                    self.dynamic_coordinate,
                ],
                device=self.model.device,
            )

    def begin_substep(self, idt: wp.float32, *, reuse_geometry: bool = False) -> None:
        """Prepare rows and snapshot pre-force joint velocities."""
        if not self.enabled:
            return
        # Only the substep right after prefactor_async reuses its work.
        self._factor_issued, self._prefactored = self._prefactored, False
        self._factor_deferred = False
        if not self._factor_issued:
            if not reuse_geometry:
                self.refresh_geometry(idt)
            self._snapshot_dynamic_rows(idt)

        if self.has_direct_friction:
            wp.launch(
                _apply_direct_joint_friction_kernel,
                dim=len(self.friction_joints),
                inputs=[
                    self.friction_joints,
                    self.friction_dofs,
                    self.effective_joint_axis,
                    self.model.joint_type,
                    self.model.joint_parent,
                    self.model.joint_child,
                    self.model.joint_X_p,
                    self.model.joint_X_c,
                    self.joint_friction,
                    wp.float32(1.0) / idt,
                    self.bodies,
                ],
                outputs=[self.friction_impulse],
                device=self.model.device,
            )

    def _snapshot_dynamic_rows(self, idt, *, advance=False):
        """Snapshot an outer step or advance selected local drive coordinates by one microstep."""
        self._microstep_index = self._microstep_index + 1 if advance else 1
        wp.launch(
            _snapshot_direct_dynamic_velocity_kernel,
            dim=len(self.topology.row_joint),
            inputs=[
                self.row_joint,
                self.row_local,
                self.row_dynamic,
                self.row_dof,
                self.row_direct_drive,
                self.joint_to_structural,
                self.effective_joint_axis,
                self.model.joint_type,
                self.model.joint_qd_start,
                self.model.joint_dof_dim,
                self.row_target_q,
                self.model.joint_parent,
                self.model.joint_child,
                self.model.joint_X_p,
                self.model.joint_X_c,
                self.row_wrench0,
                self.row_wrench1,
                self.model.joint_armature,
                self.joint_damping,
                self.model.joint_gear,
                self.model.joint_target_mode,
                self.joint_target_ke,
                self.joint_target_kd,
                self.control_target_q,
                self.control_target_qd,
                wp.float32(1.0) / idt,
                self.bodies,
                self.previous_coordinate,
                self.coordinate_revolutions,
                self.dynamic_mass,
                self.dynamic_old_velocity,
                self.dynamic_coordinate,
                self.velocity_reference,
                self.accumulated_impulse,
                self.drive_saturated,
                self._microstep_joint,
                self._microstep_count,
                wp.bool(advance),
                self._microstep_sum,
                self._microstep_seed,
                self._microstep_previous,
                self.model.joint_effort_limit,
                self.row_limited,
                self.row_limit_state,
                self.row_limit_lower,
                self.row_limit_upper,
                wp.float32(self.drive_target_start),
                wp.int32(self._microstep_index),
            ],
            device=self.model.device,
        )

    def resolve_bounded_drives(
        self, idt: wp.float32, *, use_bias: bool, after_change=None, skip_unless: wp.array | None = None
    ) -> None:
        """Activate finite effort bounds and correct the direct solution.

        ``after_change`` runs after a correction, only when a bound changed.
        ``skip_unless`` is as in :meth:`solve`: when it holds zero the scan's
        inputs equal the previous scan's, so the scan returns at once.
        """
        if not self.enabled or not self.has_bounded_drives:
            return
        # A newly clamped drive can expose another bound in a coupled
        # mechanism. Nested conditionals keep the common unsaturated path to
        # one row scan and only perform extra scans after an actual refactor.
        self._find_new_bounds(idt, self.drive_active_set_flag, skip_unless)
        self._correct_new_bounds(idt, use_bias=use_bias, after_change=after_change)

    def _find_new_bounds(self, idt: wp.float32, any_flag: wp.array, skip_unless: wp.array | None = None) -> None:
        """Scan bounded drive rows; ``drive_active_set_flag`` and ``any_flag`` mark a change.

        The scan flags are zero between scans: only a correction, which consumes them,
        clears them. A memset node per scan would cost more than the scan itself.
        """
        dt = wp.float32(1.0) / idt
        wp.launch(
            _activate_bounded_direct_drives_kernel,
            dim=len(self.topology.row_joint),
            inputs=[
                self.row_joint,
                self.row_local,
                self.row_dof,
                self.row_target_q,
                self.row_bounded_drive,
                self.drive_saturated,
                self.joint_to_structural,
                self.model.joint_parent,
                self.model.joint_child,
                self.row_wrench0,
                self.row_wrench1,
                self.model.joint_armature,
                self.joint_damping,
                self.model.joint_gear,
                self.model.joint_target_mode,
                self.joint_target_ke,
                self.joint_target_kd,
                self.model.joint_effort_limit,
                self.control_target_q,
                self.control_target_qd,
                dt,
                self.bodies,
                self.dynamic_old_velocity,
                self.dynamic_coordinate,
                self.dynamic_mass,
                self.velocity_reference,
                self.drive_active_set_flag,
                self._microstep_joint,
                self._microstep_count,
                self._bound_row_mechanism,
                self._bound_changed_mechanism,
                any_flag,
                self.row_limit_state,
                wp.float32(self.drive_target_start),
                wp.int32(self._microstep_index),
                self._always_active if skip_unless is None else skip_unless,
            ],
            device=self.model.device,
        )

    def _correct_new_bounds(self, idt: wp.float32, *, use_bias: bool, after_change=None) -> None:
        """Refactor and correct after :meth:`_find_new_bounds` flagged a change."""

        def activate_and_correct(remaining_passes: int) -> None:
            self._refactor_changed_bounds(idt)
            self._bound_scan_flags.zero_()
            self.solve(use_bias=use_bias)
            if remaining_passes > 0:
                self._find_new_bounds(idt, self.drive_active_set_flag)
                wp.capture_if(
                    self.drive_active_set_flag,
                    on_true=lambda: activate_and_correct(remaining_passes - 1),
                    on_false=None,
                )

        def correct() -> None:
            # A correction changes drive state; later gated passes must not skip.
            self.sweep_dirty.fill_(1)
            activate_and_correct(3)
            if self.after_factor_change is not None:
                self.after_factor_change(use_bias)
            if after_change is not None:
                after_change()

        wp.capture_if(self.drive_active_set_flag, on_true=correct, on_false=None)

    def _refactor_changed_bounds(self, idt: wp.float32) -> None:
        """Refactor after a bound activation, limited to the changed mechanisms.

        A drive bound changes only its own row's diagonal. Every other
        mechanism reassembles a bitwise-identical matrix within the substep,
        so its stored factor is kept. The refactor mask is restored to all
        mechanisms afterwards, so every other factorization stays complete.
        """
        if self._bound_row_mechanism.shape[0] == 0:
            self.prepare_and_factor(idt)
            return
        self.prepare_matrix(idt)
        wp.copy(self.solver.mechanism_dirty, self._bound_changed_mechanism)
        self.factor()
        self.solver.mechanism_dirty.fill_(1)

    def prepare_matrix(self, idt: wp.float32) -> None:
        self._factor_issued = False
        if not self.enabled:
            return
        self._prepare_diagonal(idt)
        self._assemble_matrix()

    def _prepare_diagonal(self, idt: wp.float32) -> None:
        """Write the equilibrated diagonal and the row scales that right-hand sides use."""
        if self._pairs_bias_solve:
            self._bias_delta_current.zero_()
        # Write already-equilibrated diagonals first so off-diagonal assembly
        # can apply both row scales without a full matrix read/modify/write pass.
        wp.launch(
            _prepare_direct_equality_diagonal_kernel,
            dim=len(self.topology.row_joint),
            inputs=[
                self.diagonal_index,
                self.row_joint,
                self.row_local,
                self.row_dynamic,
                self.joint_to_structural,
                self.model.joint_parent,
                self.model.joint_child,
                self.row_wrench0,
                self.row_wrench1,
                self.bodies,
                self.row_regularization,
                idt,
                self.row_error,
                self.row_stiffness,
                self.row_damping,
                self.dynamic_mass,
                self.row_bias,
                self.matrix,
                self.row_scale,
                self.row_limited,
                self._row_response0,
                self._row_response1,
            ],
            device=self.model.device,
        )

    def _assemble_matrix(self) -> None:
        wp.launch(
            _assemble_direct_equality_matrix_kernel,
            dim=self.matrix_storage.size,
            inputs=[
                self._entry_meta,
                self._row_meta,
                self.row_wrench0,
                self.row_wrench1,
                self.bodies,
                self._row_response0,
                self._row_response1,
                self.row_scale,
                self.matrix,
            ],
            device=self.model.device,
        )

    def factor(self) -> None:
        """Factor the prepared equality matrix on the current stream."""
        if not self.enabled:
            return
        if self._factor_deferred:
            self._factor_pending.zero_()
        if self._pairs_bias_solve:
            self._bias_delta_current.zero_()
        if self.solver.supports_partial_factor:
            # Mechanisms whose matrix is unchanged since their last factor
            # (for example at rest, or between a relax and the next substep)
            # keep their factor.
            self.solver.compute_changed()
        else:
            self.solver.compute()

    def prepare_and_factor(self, idt: wp.float32) -> None:
        """Prepare and factor the equality matrix on the current stream."""
        if self._factor_issued:
            # :meth:`prefactor_async` already issued this substep's factor.
            self._factor_issued = False
            return
        self.prepare_matrix(idt)
        self.factor()

    def prepare_and_defer_factor(self, idt: wp.float32) -> None:
        """Prepare the rows of velocity relaxation; factor only for a solve that needs it.

        Relaxation solves skip negligible residuals, which at rest are all of
        them, so their factorization is usually wasted. Until the next
        :meth:`begin_substep`, the first solve with work assembles and factors
        the matrix. The caller must not read the factor otherwise.
        """
        if self._factor_issued or self._fused_projection is not None:
            self.prepare_and_factor(idt)
            return
        if not self.enabled:
            return
        self._prepare_diagonal(idt)
        self._factor_deferred = True
        self._factor_pending.fill_(1)

    def _factor_if_deferred(self) -> None:
        if not self._factor_deferred:
            return

        def factor() -> None:
            self._assemble_matrix()
            self.factor()

        wp.capture_if(self._factor_pending, on_true=factor)

    @property
    def supports_async_factor(self) -> bool:
        """Return whether matrix preparation and factorization are separable."""
        return self.factor_stream is not None

    def factor_async(self) -> None:
        """Factor on the private stream after current-stream preparation."""
        if not self.enabled or self.factor_stream is None:
            self.factor()
            return
        self._fork(self.factor)

    def prepare_and_factor_async(self, idt: wp.float32) -> None:
        """Prepare on the current stream and factor on the private stream.

        Like :meth:`prepare_and_factor`, skips the work that
        :meth:`prefactor_async` already issued for this substep; the caller
        joined that work already, so the next :meth:`wait_factor` returns at
        once. Otherwise join with :meth:`wait_factor` before solving.
        """
        if self._factor_issued:
            self._factor_issued = False
            self._factor_joined = True
            return
        self.prepare_matrix(idt)
        self.factor_async()

    def prefactor_async(self, idt: wp.float32) -> bool:
        """Issue the next substep's rows, drive snapshot and factor on the private stream.

        The work reads poses, inertia, velocities, joint data and drive targets.
        The caller must leave them unchanged until it joins with
        :meth:`wait_factor`. The next :meth:`begin_substep` and
        :meth:`prepare_and_factor` then skip the issued work.

        Returns:
            Whether the work was issued; the caller must join only then.
        """
        if not self.enabled or not self.supports_async_factor:
            return False

        def prepare() -> None:
            self.refresh_geometry(idt)
            self._snapshot_dynamic_rows(idt)
            self.prepare_matrix(idt)
            self.factor()

        self._fork(prepare)
        self._prefactored = True
        return True

    def _fork(self, work) -> None:
        main_stream = wp.get_stream(self.model.device)
        main_stream.record_event(self.factor_ready_event)
        self.factor_stream.wait_event(self.factor_ready_event)
        with wp.ScopedStream(self.factor_stream, sync_enter=False, sync_exit=False):
            work()
        self.factor_stream.record_event(self.factor_done_event)

    def wait_factor(self) -> None:
        """Wait for private-stream factorization on the current stream."""
        if self._factor_joined:
            self._factor_joined = False
            return
        if self.factor_stream is not None:
            wp.get_stream(self.model.device).wait_event(self.factor_done_event)

    def compute_bias_velocity(self) -> None:
        """Extract positional recovery without changing physical velocity or impulses."""
        if not self.enabled:
            return

        def solve_bias() -> None:
            self._build_bias_rhs()
            self.solver.solve(self.bias_rhs, self.bias_delta)

        if self._pairs_bias_solve:
            # The last biased solve already solved it unless rows or the factor changed since.
            wp.capture_if(self._bias_delta_current, on_false=solve_bias)
        else:
            solve_bias()
        self._launch_body_gather(
            _compute_direct_bias_velocity_lanes_kernel,
            _compute_direct_bias_velocity_tiled_kernel,
            [
                self._apply_bodies,
                self.body_row_start,
                self._body_row_wrench_descriptors,
                self._apply_wrench0,
                self._apply_wrench1,
                self.bias_delta,
                self.row_scale,
                self.bodies,
                self.bias_velocity,
            ],
        )

    def _build_bias_rhs(self) -> None:
        wp.launch(
            _build_direct_bias_rhs_kernel,
            dim=len(self.topology.row_joint),
            inputs=[
                self.row_joint,
                self.row_local,
                self.row_dynamic,
                self.joint_to_structural,
                self.row_bias,
                self.row_scale,
                self.bias_rhs,
            ],
            device=self.model.device,
        )

    def _launch_body_gather(self, lanes_kernel, tiled_kernel, inputs: list) -> None:
        """Launch a per-body wrench gather: eight lanes per body on CUDA, a tile per body elsewhere."""
        if self.model.device.is_cuda:
            bodies = int(self._apply_bodies.size) * _GATHER_LANES
            wp.launch(
                lanes_kernel,
                dim=-(-bodies // _GATHER_BLOCK) * _GATHER_BLOCK,
                inputs=inputs,
                block_dim=_GATHER_BLOCK,
                device=self.model.device,
            )
        else:
            wp.launch_tiled(
                tiled_kernel,
                dim=[self._apply_bodies.size],
                inputs=inputs,
                block_dim=_APPLY_LANES,
                device=self.model.device,
            )

    def apply_bias_velocity(self, scale: float) -> None:
        """Temporarily remove or restore joint positional recovery for contact solves."""
        if not self.enabled:
            return
        wp.launch(
            _apply_direct_bias_velocity_kernel,
            dim=int(self.model.body_count) + 1,
            inputs=[self.bias_velocity, self.bodies, wp.float32(scale)],
            device=self.model.device,
        )

    def _apply_delta(self, active: wp.array[wp.int32]) -> None:
        """Apply the scaled solution impulses in :attr:`delta` to their bodies and :attr:`accumulated_impulse`."""
        self._launch_body_gather(
            _apply_direct_equality_descriptor_lanes_kernel,
            _apply_direct_equality_descriptor_tiled_kernel,
            [
                self._apply_bodies,
                self.body_row_start,
                self._body_row_wrench_descriptors,
                self._apply_wrench0,
                self._apply_wrench1,
                self.delta,
                self.row_scale,
                self.bodies,
                active,
                self.accumulated_impulse,
            ],
        )

    def solve(
        self,
        *,
        use_bias: bool,
        refine: bool = True,
        copy_state: CopyStateContainer | None = None,
        average_copies: bool = False,
        skip_unless: wp.array | None = None,
    ) -> None:
        """Project joint velocities.

        ``skip_unless`` is a one-element device flag of the caller: when an
        unbiased solve finds it zero, nothing changed since the previous
        unbiased right-hand side, which was negligible, so the solve skips.

        With ``average_copies`` the fused projection first reduces the
        mass-splitting overflow copies in ``copy_state`` into their bodies;
        the caller must then skip the standalone average. This requires
        :attr:`fuses_copy_average`.
        """
        if not self.enabled:
            return
        if average_copies and (copy_state is None or not self.fuses_copy_average):
            raise ValueError("average_copies requires copy_state and a fused projection over all dynamic bodies")
        if self._fused_projection is not None:
            self.sweep_dirty.fill_(1)
            # Each subgroup decides whether its own unbiased correction is
            # negligible, so no global activity flag or conditional node is needed.
            solver = self.solver
            wp.launch(
                self._fused_projection,
                dim=(solver.subgroup_mechanism.size, solver.block_size),
                inputs=[
                    solver.subgroup_mechanism,
                    solver.dimension,
                    solver.vector_offset,
                    solver.panel_table_offset,
                    solver.panel_index,
                    solver.permutation,
                    solver.subgroup_factor,
                    self.row_joint,
                    self.row_local,
                    self.row_dynamic,
                    self.joint_to_structural,
                    self.model.joint_parent,
                    self.model.joint_child,
                    self.row_wrench0,
                    self.row_wrench1,
                    self.row_bias,
                    self.velocity_reference,
                    self.accumulated_impulse,
                    self.dynamic_mass,
                    wp.bool(use_bias),
                    wp.float32(self._fused_relax_tolerance),
                    self.row_scale,
                    self._mechanism_body_start,
                    self._apply_bodies,
                    self.body_row_start,
                    self._body_row_wrench_descriptors,
                    self._apply_wrench0,
                    self._apply_wrench1,
                    self.bodies,
                    copy_state if copy_state is not None else self._copy_state_sentinel,
                    wp.bool(average_copies),
                    self.rhs,
                    self.delta,
                    self.row_limit_state,
                ],
                block_dim=128,
                device=self.model.device,
            )
            return
        # Biased right-hand sides are always solved; only relaxation passes test their size.
        flag = self._always_active if use_bias else self.solve_active
        if not use_bias:
            self.solve_active.fill_(0)
        wp.launch(
            _build_direct_equality_rhs_kernel,
            dim=len(self.topology.row_joint),
            inputs=[
                self.row_joint,
                self.row_local,
                self.row_dynamic,
                self.joint_to_structural,
                self.model.joint_parent,
                self.model.joint_child,
                self.row_wrench0,
                self.row_wrench1,
                self.row_bias,
                self.velocity_reference,
                self.accumulated_impulse,
                self.dynamic_mass,
                self.bodies,
                wp.bool(use_bias),
                self.row_scale,
                self.rhs,
                flag,
                self.row_limit_state,
                self.sweep_dirty,
                skip_unless if skip_unless is not None and not use_bias else self._always_active,
            ],
            device=self.model.device,
        )

        # Kernels that read ``solve_active`` return at once when the right-hand
        # side vanished; that replaces a graph conditional where the factor's
        # solve kernels support the flag.
        gate = self.solver.supports_active_flag
        active = flag if gate else self._always_active

        def solve_active_system() -> None:
            self._factor_if_deferred()
            if use_bias and self._pairs_bias_solve:
                # Share the factor pass with the bias right-hand side of compute_bias_velocity.
                self._build_bias_rhs()
                self.solver.solve_pair(self.rhs, self.delta, self.bias_rhs, self.bias_delta)
                self._bias_delta_current.fill_(1)
            else:
                self.solver.solve(self.rhs, self.delta, refine=refine, active=active if gate else None)
            self._apply_delta(active)

        if use_bias or (gate and not self._factor_deferred):
            solve_active_system()
        else:
            wp.capture_if(self.solve_active, on_true=solve_active_system)


__all__ = ["DirectEqualitySystem", "DirectEqualityTopology", "build_direct_equality_topology"]
