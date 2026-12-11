# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""PhoenX solver wrapped in Newton's :class:`SolverBase` interface.

Drives :class:`PhoenXWorld` from Newton's Model/State/Control/Contacts. Per step:
import (Newton -> PhoenX body fields + joint_f), direct-drive target binding,
and export (PhoenX -> body_q / body_qd). Experimental maximal projectors also
mirror drive controls into their private compatibility columns.
PhoenX slot 0 is the static world anchor.
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Sequence

import numpy as np
import warp as wp

import newton
from newton._src.geometry.broad_phase_implicit_tree import BroadPhaseImplicitTree
from newton._src.geometry.types import GeoType
from newton._src.sim import BodyFlags, CollisionPipeline, Contacts, Control, JointType, Model, ModelFlags, State
from newton._src.sim.collide import (
    _HYDRO_PAIR_MAX_CONTACTS,
    _RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE,
    _estimate_rigid_contact_max,
)
from newton._src.sim.shape_contact_pairs import _shape_contact_pair_count_for_mask
from newton._src.solvers.phoenx.adapter_kernels import (
    _apply_joint_drive_control_kernel,
    _apply_joint_forces_kernel,
    _body_unbalanced_wrench_kernel,
    _clear_selected_flags_kernel,
    _contact_impulse_to_force_wrapper_kernel,
    _export_body_qdd_kernel,
    _export_body_state_fd_kernel,
    _export_body_state_kernel,
    _gather_body_parent_wrenches_kernel,
    _import_body_forces_kernel,
    _import_body_state_kernel,
    _init_phoenx_body_container_kernel,
    _merge_fk_body_twist_kernel,
    _seed_kinematic_initial_pose_kernel,
    _snapshot_body_momentum_kernel,
    _snapshot_pre_step_pose_kernel,
    _snapshot_pre_step_velocity_kernel,
    _subtract_body_contact_wrenches_kernel,
)
from newton._src.solvers.phoenx.articulations.block_joint_system import BlockJointSystem, MixedJointSystem
from newton._src.solvers.phoenx.articulations.dense_substep import DenseSubstep, dense_substep_blockers
from newton._src.solvers.phoenx.articulations.direct_contact_gs import DirectContactRunSchedule
from newton._src.solvers.phoenx.articulations.direct_contact_response import DirectContactResponse
from newton._src.solvers.phoenx.articulations.direct_equality import DirectEqualitySystem, _drive_dof_masks
from newton._src.solvers.phoenx.articulations.joint_coupling import MaximalJointCouplingSystem
from newton._src.solvers.phoenx.articulations.maximal_contact_gs import MaximalContactRunSchedule
from newton._src.solvers.phoenx.articulations.maximal_contact_response import MaximalContactResponse
from newton._src.solvers.phoenx.articulations.maximal_projector import (
    MaximalTreeProjector,
    find_full_coordinate_revolute_trees,
)
from newton._src.solvers.phoenx.articulations.maximal_projector_general import GeneralMaximalTreeProjector
from newton._src.solvers.phoenx.articulations.reduced import ReducedPhoenXArticulation, _get_reduced_model
from newton._src.solvers.phoenx.articulations.reduced_contact_block import shape_pairs_are_dense
from newton._src.solvers.phoenx.body import MOTION_KINEMATIC, BodyContainer, body_container_zeros
from newton._src.solvers.phoenx.constraints.constraint_joint import (
    _OFF_DAMPING_DRIVE,
    _OFF_DRIVE_MODE,
    _OFF_MAX_FORCE_DRIVE,
    _OFF_STIFFNESS_DRIVE,
    _OFF_TARGET,
    _OFF_TARGET_VELOCITY,
)
from newton._src.solvers.phoenx.constraints.contact_tgs import allocate_contact_tgs, export_contact_wrenches
from newton._src.solvers.phoenx.constraints.d6_joint_data import build_d6_inequality_data
from newton._src.solvers.phoenx.dynamic import Dynamics
from newton._src.solvers.phoenx.materials import CombineMode, Material, material_table_from_list
from newton._src.solvers.phoenx.model_adapter import (
    JointInitArrays,
    build_joint_coupling_rows,
    build_joint_init_arrays,
)
from newton._src.solvers.phoenx.simulation import PhoenXWorld
from newton._src.solvers.phoenx.sleeping_filter import (
    PhoenXSleepingFilterData,
    build_phoenx_sleeping_filter_data,
    phoenx_passive_shape,
    phoenx_sleeping_filter,
)
from newton._src.solvers.phoenx.sleeping_kernels import _phoenx_joint_activity_kernel
from newton._src.solvers.phoenx.solver_config import PHOENX_CONTACT_MATCHING
from newton._src.solvers.solver import SolverBase

__all__ = ["SolverPhoenX"]


#: One contact-only world from this many bodies runs faster on the single-world
#: scheduler (box piles, RTX PRO 6000: 32 bodies 0.67 vs 0.91 ms, 128 bodies 1.66 vs
#: 1.41 ms, 1024 bodies 6.7 vs 2.6 ms per frame).
_AUTO_SINGLE_WORLD_MIN_BODIES = 64
#: Broad-phase candidate pairs budgeted per shape of one large world.
_DENSE_WORLD_PAIRS_PER_SHAPE = 32
#: Shapes of one large world from which the solver's own pipeline uses the implicit tree broad phase.
_IMPLICIT_TREE_MIN_SHAPES = 32768


def _can_reuse_relax_direct_factor(
    direct: DirectEqualitySystem | BlockJointSystem | MixedJointSystem,
    world: PhoenXWorld,
    model: Model,
    bodies: BodyContainer,
    solver_scheme: str,
) -> bool:
    """Whether a relax factor remains valid at the next substep's solve.

    Exact static rows depend on pose and inertia, which the preceding relax
    pass just refreshed. Moving kinematic endpoints and dynamic rows can
    change that matrix without an intervening position integration.
    """
    exact = direct.exact if isinstance(direct, MixedJointSystem) else direct
    if not (
        (not isinstance(direct, MixedJointSystem) or not direct.blocks.enabled)
        and type(exact) is DirectEqualitySystem
        and exact.enabled
        and not exact.has_dynamic_rows
        and not exact.has_bounded_drives
        and not exact.has_direct_friction
        and world.step_layout == "single_world"
        and world.mass_splitting_unrolled
        and world.velocity_relaxation == "each_substep"
        and world.velocity_iterations > 0
        and not world._sleeping_enabled
        and solver_scheme == "soft"
    ):
        return False

    joints = np.asarray(exact.topology.joints, dtype=np.int32)
    motion = bodies.motion_type.numpy()
    parent = model.joint_parent.numpy()[joints] + 1
    child = model.joint_child.numpy()[joints] + 1
    return not (
        np.any(motion[parent[parent > 0]] == MOTION_KINEMATIC) or np.any(motion[child[child > 0]] == MOTION_KINEMATIC)
    )


def _resolve_auto_step_layout(
    *,
    step_layout: str,
    num_worlds: int,
    body_count: int,
    has_joints: bool,
    has_deformables: bool,
    has_shapes: bool,
    contact_friction_model: str,
    joint_mode: str,
    temporal_iterations: bool = False,
    single_world_features: bool = False,
) -> str:
    """Resolve the model-facing PhoenX scheduler policy.

    ``single_world_features`` marks requested options that run only on the
    single-world scheduler, so ``"auto"`` selects it instead of raising.
    """
    if step_layout not in ("auto", "multi_world", "single_world"):
        raise ValueError("step_layout must be auto, multi_world, or single_world")

    large_rigid_contact_world = (
        num_worlds == 1
        and body_count >= _AUTO_SINGLE_WORLD_MIN_BODIES
        and not has_joints
        and not has_deformables
        and has_shapes
        and contact_friction_model == "point"
        and joint_mode == "maximal_direct"
    )
    if step_layout == "auto":
        # Maximal PGS joints run only on the single-world scheduler. Temporal sweeps
        # run on both; a single scene's sweeps are faster on the single-world one.
        single_world = (
            joint_mode == "maximal_pgs" or temporal_iterations or single_world_features or large_rigid_contact_world
        )
        return "single_world" if single_world else "multi_world"
    return step_layout


def _trees_own_all_contacts(model: Model, bodies: BodyContainer, response: MaximalContactResponse) -> bool:
    """Whether the exact trees own every possible rigid contact.

    A tree owns its contacts with itself and with static bodies
    (``_build_maximal_contact_schedule_kernel``), so this holds when every
    dynamic body belongs to a tree, no world holds two trees, and the model
    has no particles or runtime body capacity.
    """
    if int(model.particle_count) > 0 or getattr(model, "_dynamic_capacity", None) is not None:
        return False
    articulation = response.data.body_articulation.numpy()
    dynamic = bodies.inverse_mass.numpy()[: articulation.shape[0]] > 0.0
    if np.any(dynamic & (articulation < 0)):
        return False
    tree_bodies = np.flatnonzero(articulation >= 0)
    # PhoenX body slot b is model body b - 1.
    world = model.body_world.numpy()[tree_bodies - 1]
    pairs = np.unique(np.stack((world, articulation[tree_bodies]), axis=1), axis=0)
    # A global tree (world -1) meets every other tree.
    if np.any(pairs[:, 0] < 0) and pairs.shape[0] > 1:
        return False
    return bool(np.unique(pairs[:, 0]).size == pairs.shape[0])


def _can_combine_direct_prepare_projection(
    has_velocity_limits: bool, contact_friction_model: str, articulation_mode: str
) -> bool:
    """Return whether row preparation is independent of projected velocity."""
    return articulation_mode == "maximal" and contact_friction_model == "point" and not has_velocity_limits


_COMBINE_MODES = {
    "average": CombineMode.AVERAGE,
    "min": CombineMode.MIN,
    "multiply": CombineMode.MULTIPLY,
    "max": CombineMode.MAX,
}

# Contact pairs budgeted per reserved runtime shape: Newton's neighbor budget per shape,
# halved because a pair has two shapes (a 24k-monkey pile peaks at 73 contacts per monkey).
_DYNAMIC_SHAPE_PAIR_BUDGET = _RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE // 2


def _shape_pair_estimate(model: Model) -> int:
    """Finalized shape contact pairs plus a neighbor budget for reserved runtime shapes."""
    pair_count = int(getattr(model, "shape_contact_pair_count", 0) or 0)
    capacity = getattr(model, "_dynamic_capacity", None)
    if capacity is not None:
        pair_count += _DYNAMIC_SHAPE_PAIR_BUDGET * capacity.shape_count
    return pair_count


def _estimate_rigid_contact_max_phoenx(model: Model) -> int | None:
    """Tight rigid_contact_max: pairs * 5 (CPP) * 2 (safety), bounded by Newton's neighbor budget.
    Hydroelastic pairs keep their own per-pair cap.
    None when pair count is unavailable (caller falls back to Newton's default)."""
    if _shape_pair_estimate(model) <= 0:
        return None

    # GJK/MPR primitive contacts cap at ~5/pair; Newton's default 40 is for
    # opt-in hydroelastic and overshoots us.
    PRIMITIVE_CPP = 5
    SAFETY = 2
    contacts_per_pair = PRIMITIVE_CPP * SAFETY
    finalized_pairs = int(getattr(model, "shape_contact_pair_count", 0) or 0)
    pair_contacts = finalized_pairs * contacts_per_pair
    if finalized_pairs > 0:
        # A hydroelastic pair reduces its contact patch to up to _HYDRO_PAIR_MAX_CONTACTS points.
        hydroelastic = (model.shape_flags.numpy() & int(newton.ShapeFlags.HYDROELASTIC)) != 0
        if np.count_nonzero(hydroelastic) > 1:
            hydroelastic_pairs = _shape_contact_pair_count_for_mask(model, hydroelastic)
            pair_contacts += hydroelastic_pairs * (_HYDRO_PAIR_MAX_CONTACTS - contacts_per_pair)
    # Every pair touching at once is impossible for more than a few bodies:
    # the pair count grows with the square of the shapes of a world, the
    # contacts only with the shapes. Newton's neighbor budget bounds that
    # for the finalized shapes; it does not know the reserved runtime shapes,
    # which keep their own pair budget.
    capacity = min(pair_contacts, _estimate_rigid_contact_max(model))
    capacity += (_shape_pair_estimate(model) - finalized_pairs) * contacts_per_pair
    return max(1000, capacity)


def _estimate_contact_column_max_phoenx(model: Model, rigid_contact_max: int) -> int:
    """Bound shape-pair contact columns independently from contact points.

    A column needs a candidate pair of the broad phase, and the narrow phase reads no more
    candidates than the broad phase's buffer holds, so columns sized by that buffer cannot
    overflow. One large world sizes the buffer by neighbors instead of by all pairs.
    """
    pipeline = getattr(model, "_collision_pipeline", None)
    pair_count = int(getattr(pipeline, "shape_pairs_max", 0) or 0) or _shape_pair_estimate(model)
    if pair_count <= 0:
        return int(rigid_contact_max)
    return min(int(rigid_contact_max), max(1000, pair_count))


def _build_maximal_motor_body_inv_inertia(model: Model) -> wp.array[wp.mat33f]:
    """Build the legacy PGS/projector stator-rotor approximation.

    Each revolute DoF adds motor-side armature to its parent body and
    gear-reflected armature to its child body, both along the joint axis in
    the respective body frame. Internal motor forces therefore use the
    ordinary momentum-conserving rigid-body mass operator.
    """
    body_inv = np.asarray(model.body_inv_inertia.numpy(), dtype=np.float64)
    body_inertia = np.zeros_like(body_inv)
    dynamic = np.asarray(model.body_inv_mass.numpy()) > 0.0
    for body in np.flatnonzero(dynamic):
        body_inertia[body] = np.linalg.inv(body_inv[body])

    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    joint_type = model.joint_type.numpy()
    joint_xform_parent = model.joint_X_p.numpy()
    joint_xform_child = model.joint_X_c.numpy()
    joint_qd_start = model.joint_qd_start.numpy()
    joint_dof_dim = model.joint_dof_dim.numpy()
    joint_axis = model.joint_axis.numpy()
    armature = model.joint_armature.numpy()
    gear = model.joint_gear.numpy() if model.joint_gear is not None else np.ones_like(armature)

    for joint in range(int(model.joint_count)):
        qd_start = int(joint_qd_start[joint])
        linear_count = int(joint_dof_dim[joint, 0])
        angular_count = int(joint_dof_dim[joint, 1])
        child = int(joint_child[joint])
        if np.any(armature[qd_start : qd_start + linear_count + angular_count] < 0.0):
            raise ValueError("joint_armature must be nonnegative")
        for offset in range(linear_count):
            dof = qd_start + offset
            if float(armature[dof]) > 0.0:
                raise NotImplementedError(
                    "Maximal PhoenX body-space armature currently supports rotational motor rotors only"
                )
        for offset in range(angular_count):
            dof = qd_start + linear_count + offset
            rotor_inertia = float(armature[dof])
            if rotor_inertia == 0.0:
                continue
            if int(joint_type[joint]) != int(JointType.REVOLUTE):
                raise NotImplementedError("Maximal PhoenX rotor-side armature currently supports revolute joints only")
            ratio = float(gear[dof])
            if not np.isfinite(ratio) or ratio <= 0.0:
                raise ValueError(f"joint_gear[{dof}] must be finite and positive")
            axis_joint = np.asarray(joint_axis[dof], dtype=np.float64)
            axis_norm = float(np.linalg.norm(axis_joint))
            if axis_norm <= 1.0e-12:
                raise ValueError(f"joint_axis[{dof}] must be non-zero for motor armature")
            axis_joint /= axis_norm
            parent = int(joint_parent[joint])
            if parent >= 0 and dynamic[parent]:
                q_parent_joint = np.asarray(joint_xform_parent[joint, 3:7], dtype=np.float64)
                q_xyz = q_parent_joint[:3]
                axis_parent = axis_joint + 2.0 * np.cross(
                    q_xyz, np.cross(q_xyz, axis_joint) + q_parent_joint[3] * axis_joint
                )
                body_inertia[parent] += rotor_inertia * np.outer(axis_parent, axis_parent)
            if child >= 0 and dynamic[child]:
                q_child_joint = np.asarray(joint_xform_child[joint, 3:7], dtype=np.float64)
                q_xyz = q_child_joint[:3]
                axis_child = axis_joint + 2.0 * np.cross(
                    q_xyz, np.cross(q_xyz, axis_joint) + q_child_joint[3] * axis_joint
                )
                body_inertia[child] += (ratio * ratio * rotor_inertia) * np.outer(axis_child, axis_child)

    for body in np.flatnonzero(dynamic):
        body_inv[body] = np.linalg.inv(body_inertia[body])
    return wp.array(body_inv.astype(np.float32), dtype=wp.mat33f, device=model.device)


def _select_articulations(model: Model, selection: Sequence[int] | Sequence[str] | None) -> np.ndarray | None:
    """Return which articulations ``selection`` names, as a mask, or ``None`` for all of them.

    Integers are articulation indices; strings are shell-style patterns matched
    against :attr:`~newton.Model.articulation_label`.
    """
    if selection is None:
        return None
    count = int(model.articulation_count)
    mask = np.zeros(count, dtype=bool)
    labels = list(model.articulation_label)
    for item in selection:
        if isinstance(item, str):
            matches = [index for index, label in enumerate(labels) if fnmatch.fnmatchcase(label, item)]
            if not matches:
                raise ValueError(f"reduced_articulations pattern {item!r} matches no articulation label")
            mask[matches] = True
        else:
            index = int(item)
            if not 0 <= index < count:
                raise ValueError(f"reduced_articulations index {index} is outside the model's {count} articulations")
            mask[index] = True
    # Reduced instances reserved for runtime creation are the model's last articulations.
    capacity = model._dynamic_capacity
    if capacity is not None and (capacity.slot_size or capacity.instance_counts):
        mask[count - capacity.articulation_count :] = True
    return mask


def _actuated_reduced_link_slots(model: Model, owned_joint_mask: np.ndarray) -> np.ndarray:
    """Return a per body slot mask of the links of reduced articulations with an actuated DOF.

    A DOF is actuated when it has drive gains or a target mode, effort included.
    """
    joint_count = int(model.joint_count)
    slots = np.zeros(int(model.body_count) + 1, dtype=np.int32)
    if joint_count == 0 or model.joint_articulation is None:
        return slots
    owned = np.zeros(joint_count, dtype=bool)
    owned[: len(owned_joint_mask)] = np.asarray(owned_joint_mask, dtype=bool)[:joint_count]
    dof_start = model.joint_qd_start.numpy()
    ke = model.joint_target_ke.numpy()
    kd = model.joint_target_kd.numpy()
    mode = model.joint_target_mode.numpy() if model.joint_target_mode is not None else np.zeros_like(ke, dtype=np.int32)
    actuated_dof = (ke > 0.0) | (kd > 0.0) | (mode != int(newton.JointTargetMode.NONE))
    articulation = model.joint_articulation.numpy()
    child = model.joint_child.numpy()
    actuated_articulations = set()
    for joint in np.flatnonzero(owned):
        if np.any(actuated_dof[dof_start[joint] : dof_start[joint + 1]]):
            actuated_articulations.add(int(articulation[joint]))
    for joint in np.flatnonzero(owned):
        if int(articulation[joint]) in actuated_articulations and child[joint] >= 0:
            slots[child[joint] + 1] = 1
    return slots


class SolverPhoenX(SolverBase):
    """Newton :class:`SolverBase` wrapper around :class:`PhoenXWorld`.

    Supports REVOLUTE / PRISMATIC (PD drive, position/velocity limit), BALL,
    FIXED, CABLE (soft fixed with PD bend/twist; stretch DoF is rigid), FREE
    (no column), DISTANCE bounds, and D6 bilateral lock patterns and drives.
    Common D6 inequality rows handle per-axis limits, velocity caps, and
    friction for maximal-coordinate joints. Reduced-coordinate ownership is
    available independently.

    Moving drive setpoints:
        A ``POSITION_VELOCITY`` drive of a maximal-coordinate joint follows a
        moving setpoint, as a servo does: each substep evaluates the position
        target as ``joint_target_q + joint_target_qd * t``, where ``t`` is the
        time from the start of :meth:`step` to the end of that substep. A
        controller that writes a trajectory sample and its velocity before
        each step therefore drives without a lag of one step of motion. Drives
        with a zero target velocity hold their position target as before.

    Newton :class:`Picking` works out of the box: pick force/torque is
    added to ``state.body_f``, which :meth:`step` imports into PhoenX's
    force accumulators before integrating.

    Moving mesh surfaces:
        Per-vertex mesh velocities are supported by the soft single-world
        maximal solve with point or patch friction and optional body-pair
        grouping. Mesh contacts retain per-contact point friction in patch
        mode. Colored contact rows/headers and other solve layouts are not
        supported for moving surfaces.

    Capacity:
        PhoenX keeps no per-world row capacities; its only capacity is the
        :class:`~newton.Contacts` buffer that every world shares. When a
        collision pass loses contacts, because the buffer overflows
        (``rigid_contact_max``) or contact reduction runs out of room, the step
        ingesting those contacts sets every entry of
        :attr:`constraint_overflow`, since the lost contacts' worlds are not
        recorded. The flags persist until :meth:`reset` clears them. Read them
        in a device kernel, also inside a captured graph, or call
        :meth:`check_constraint_capacity` outside graph capture. To recover,
        discard the flagged steps' output and rebuild the collision pipeline
        and the solver with a larger ``rigid_contact_max``.

    Observables:
        Request :attr:`~newton.solvers.SolverBase.ObservableKind.CONTACT_F`,
        :attr:`~newton.solvers.SolverBase.ObservableKind.BODY_QDD` or
        :attr:`~newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F` with
        :meth:`observables` and pass the container to :meth:`step`. Each is
        computed only on the steps that request it.

        ``contact_f`` holds rigid contact wrenches on body0 in the collision
        pipeline's contact order. Temporal forces (``solver_scheme="tgs"``) are
        outer-step average world-frame wrenches about body0's current COM. Each
        patch's anchor friction is assigned to its first contact row; its moment
        includes the true anchor application points throughout the step. Thus
        body-pair wrench sums are preserved, while the per-point friction
        distribution is a reporting convention. The soft scheme reports each
        point force with its torque about the body's COM at the last substep;
        each row also carries an equal share of its column's torsional and
        rolling friction moment.

        .. note::
            Contact forces involving sleeping bodies are currently unreliable.
            Contacts between two sleeping bodies, or between a sleeping body
            and a static shape, are not collided and report no force. With
            ``sleeping_granularity="body"`` a sleeper also wakes only when its
            contacts move, not when its load changes, so load added on top of
            sleeping bodies is not passed down through them.

        ``body_qdd`` is the finite difference of each body's world-frame
        center-of-mass velocity over the outer step, ``(qd_out - qd_in) / dt``,
        so it includes impulses divided by ``dt``.

        ``body_parent_f`` is the wrench the parent applies to each body through
        its articulation joint, averaged over the outer step: linear force [N]
        first, torque [N·m] about the body's end-of-step center of mass second,
        world frame. It follows from each body's momentum change over the step,
        less gravity, :attr:`~newton.State.body_f` and the step-average contact
        wrenches that ``contact_f`` reports, plus the wrenches its child joints
        carry. Joint drives, limits, joint friction, ``joint_f``, mimic rows and
        joint equalities act across their joint and are part of its wrench; body
        damping is too. Like :class:`~newton.solvers.SolverMuJoCo`, the
        reconstruction uses the bodies' rigid mass and inertia without joint
        armature. Bodies outside every articulation report zero. Loop-closing
        joints are not separated: their reaction on a body is reported as part
        of that body's parent-joint wrench. Contact wrenches are summed with
        atomics, so the values are not bitwise deterministic. Not available with
        ``solver_scheme="tgs"``.
    """

    SUPPORTED_OBSERVABLES = frozenset(
        {
            SolverBase.ObservableKind.CONTACT_F,
            SolverBase.ObservableKind.BODY_QDD,
            SolverBase.ObservableKind.BODY_PARENT_F,
        }
    )

    supports_penetration_free = True

    @classmethod
    def register_custom_attributes(cls, builder: newton.ModelBuilder) -> None:
        """Register PhoenX's optional per-shape and per-body attributes.

        ``phoenx:restitution_combine_mode`` (shape) selects how restitution
        combines (average, min, multiply, max). ``phoenx:solver_iterations``
        (body) is the minimum number of biased PGS sweeps per substep of
        the island that contains the body; ``0`` (the default) uses the
        solver's ``solver_iterations``. Islands are independent sets, so a
        tall stack can sweep more often than the rest of the scene without
        slowing it. A body requesting more sweeps than ``solver_iterations``
        requires the island schedule (``island_parallel_iterations``) and no
        ``temporal_iterations``. The contact spring stays the one that
        ``solver_iterations`` sweeps keep stable, so it is stable for every
        island; contacts solved by exact (direct) mechanisms also keep
        ``solver_iterations`` sweeps.
        """
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="solver_iterations",
                namespace="phoenx",
                frequency=Model.AttributeFrequency.BODY,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=0,
            )
        )
        builder.add_custom_attribute(
            newton.ModelBuilder.CustomAttribute(
                name="restitution_combine_mode",
                namespace="phoenx",
                frequency=Model.AttributeFrequency.SHAPE,
                assignment=Model.AttributeAssignment.MODEL,
                dtype=wp.int32,
                default=int(CombineMode.AVERAGE),
            )
        )

    def __init__(
        self,
        model: Model,
        *,
        collision_pipeline: CollisionPipeline | None = None,
        substeps: int = 4,
        solver_iterations: int = 8,
        solver_scheme: str = "soft",
        velocity_iterations: int = 1,
        velocity_relaxation: str = "each_substep",
        temporal_iterations: bool = False,
        contact_hertz: float | None = None,
        joint_friction_model: str = "hard",
        contact_friction_model: str = "point",
        default_friction: float = 0.5,
        friction_combine_mode: str = "average",
        step_layout: str = "auto",
        threads_per_world: int | str = "auto",
        multi_world_scheduler: str = "auto",
        velocity_readout: str = "substep_end",
        mass_splitting: bool = False,
        max_colored_partitions: int = 12,
        mass_splitting_batch_size: int | None = None,
        mass_splitting_color_group_size: int = 0,
        joint_refinement_iterations: int = 0,
        direct_joint_projection_passes: int | None = None,
        mass_splitting_unrolled: bool | None = None,
        mass_splitting_overflow_only: bool = False,
        partitioner_algorithm: str | None = None,
        colored_contact_headers: bool | None = None,
        colored_contact_rows: bool | None = None,
        enable_column_timers: bool = False,
        length_scale: float | None = None,
        sor_boost: float = 1.0,
        sleeping_velocity_threshold: float = 0.0,
        sleeping_time_required: float = 0.5,
        sleeping_motion_threshold: float = 0.0,
        sleeping_granularity: str = "island",
        prepare_refresh_stride: int | str = "auto",
        parallel_contact_prepare: bool | None = None,
        island_parallel_iterations: bool | None = None,
        contact_chunk_size: int = 0,
        enable_body_pair_grouping: bool | None = None,
        joint_mode: str = "maximal_direct",
        reduced_backend: str = "auto",
        reduced_articulations: Sequence[int] | Sequence[str] | None = None,
        direct_joint_mask: np.ndarray | None = None,
        direct_contact_mask: np.ndarray | None = None,
        tracking_volumes: Sequence[int] | None = None,
        rigid_contact_max: int | None = None,
    ) -> None:
        """Build the PhoenX solver from ``model``.

        Args:
            rigid_contact_max: Rigid contact capacity of the collision pipeline the
                solver creates; contacts beyond it are dropped with a warning.
                ``None`` (the default) estimates it from the model, which budgets
                every shape for a dense pile. Large scenes of mostly resting
                bodies need far less, and every kernel that walks the contact
                buffer gets that much shorter: a warehouse of 4096 robots steps
                1.25x faster with twice its peak contact count than with the
                estimate. Not allowed together with ``collision_pipeline``, which
                carries its own capacity.
            collision_pipeline: Optional preconfigured collision pipeline.
                PhoenX reuses this pipeline and its contact-buffer sizing
                instead of creating a default sticky pipeline.
            substeps: PhoenX internal substeps per :meth:`step` call. Defaults
                to 4, which integrates a 60 Hz step at 240 Hz; contacts and joints
                stiffen with the substep rate. Pass 1 when the caller already substeps.
            solver_iterations: PGS iterations per substep. Islands with a body
                whose ``phoenx:solver_iterations`` attribute is larger run that
                many instead (see :meth:`register_custom_attributes`).
            solver_scheme: ``"soft"`` preserves the existing solver. Experimental
                ``"tgs"`` uses persistent two-anchor friction patches, temporal
                joint springs and one external-force update per outer step.
                Requires CUDA, maximal rigid worlds, ``step_layout="single_world"``,
                ``joint_mode="maximal_pgs"``,
                mass splitting with color groups, one solver iteration, prepare
                stride 1 (which ``"auto"`` selects), SOR 1, physical ``substep_end`` velocity readout,
                no contact chunks, sleeping, partition reuse or unrolled dispatch.
                Restitution, soft contacts, armature and bounded drives are unsupported.
                Requested contact forces include persistent-anchor friction and torque,
                averaged over the outer step.
                This is a runtime solver policy, not a Model or USD attribute.
                Anchor correlation and friction admission tolerances are currently
                fixed at 0.00025 m and 0.0004 m, respectively.
            velocity_iterations: TGS-soft relax sweeps at each selected relaxation phase.
            velocity_relaxation: ``"each_substep"`` relaxes after every temporal
                substep (the default). ``"final_substep"`` relaxes only after
                the final substep of each solver step.
            temporal_iterations: Experimental. Treat each of the ``solver_iterations`` biased sweeps
                of a substep as a contact substep of ``dt / solver_iterations``:
                forces and gravity enter in equal shares, contact rows use that
                step's soft spring and warm start, gaps follow the motion between
                sweeps, and positions integrate the sweeps' average velocity.
                Joint factorization, row preparation, and direct contact
                responses still run once per substep. Smaller contact steps can
                reduce oscillation of heavy bodies on light movable supports;
                the required schedule depends on the scene. Requires rigid
                bodies and uncolored contact headers; ``step_layout="auto"``
                selects the single-world layout. An explicit multi-world layout
                and mass splitting other than unrolled overflow-only splitting
                also require CUDA and point contacts.
            contact_hertz: Natural frequency [Hz] of the rigid contact springs
                (soft rows with damping ratio 1). ``None`` (the default) uses
                the stiffest spring the sweep schedule keeps stable, which
                scales with the substep rate. A frequency gives each contact
                a stiffness of its effective mass times ``(2 pi hertz)**2``
                that does not change with the substep count, so extra
                substeps buy convergence instead of stiffness. Deep stacks of
                light bodies, such as tall card houses, stand with a few
                hundred hertz; a resting contact then compresses about
                ``g / (2 pi hertz)**2`` per supported body weight. Values above
                the schedule's stable limit have no effect.
            joint_friction_model: "hard" uses PhoenX Coulomb friction;
                "mujoco" maps MuJoCo solref/solimp friction metadata
                when available.
            contact_friction_model: "point" solves two tangent rows at
                every contact point. Experimental "patch" keeps every
                point normal but couples friction into one central 2D row for
                each convex shape pair. Raw meshes, heightfields, and compound
                body-pair columns retain point friction. Patch friction supports
                maximal and reduced articulations.
            prepare_refresh_stride: Refresh cached rigid contact/joint
                prepare data every N substeps. ``"auto"`` chooses a
                conservative stride from the substep count and falls back
                to ``1`` when cached prepare is unsupported. Pass ``1``
                to force exact per-substep rebuilds.
            mass_splitting_color_group_size: Experimental number of sequential
                colors sharing each mass copy. Zero preserves existing scheduling.
                Positive values use deterministic color groups for small CUDA
                rigid mechanisms in the single-world layout with block PGS or direct joints
                and point friction. Direct joints are projected exactly between grouped contact
                sweeps instead of coupling contacts through the complete mechanism response.
                Requires mass splitting and sor_boost=1.0; incompatible with sleeping,
                packed contacts, deformables, and unrolled mass splitting.
            joint_refinement_iterations: Additional joint-only biased sweeps after
                the mixed constraint iterations, reconciling mass copies after
                each sweep. Defaults to zero. Requires the soft scheme, grouped
                single-world mass splitting, and block PGS joints.
            direct_joint_projection_passes: Number of exact direct-joint projections
                distributed across the PGS contact iterations of a substep; only the
                final one refines its residual. Two passes feed contact impulses
                through the joint graph at mid-solve and again after the final
                iteration. ``None`` keeps the dispatcher default: one final
                projection with grouped mass splitting and one per iteration with
                the unrolled dispatcher. Values above one require soft single-world
                mass splitting with direct joints or a ``direct_joint_mask``.
            parallel_contact_prepare: Parallel geometry preparation for CUDA
                maximal rigid point contacts in the single-world layout or a
                one-world scene. Preserves ordered contact warm starts,
                including mass-split copy states. ``None`` (default) enables
                it wherever it applies; ``True`` requires it and raises when
                the scene has deformables, patch friction or unrolled mass
                splitting, or, in a multi-world layout, mass splitting or
                sleeping. Independent kernels may change
                floating-point rounding relative to serial preparation.
            island_parallel_iterations: Schedule independent rigid islands on separate
                CUDA blocks during contact iterations and velocity relaxation, and
                sweep islands with wide colors on the whole grid. Preserves the color
                order within each island. ``None`` (default) enables it wherever it
                applies; ``True`` requires it and raises unless the scene has
                maximal rigid point contacts and forward sweeps without mass
                splitting.
            contact_chunk_size: Experimental maximum contacts per solver column.
                Zero preserves existing grouping. Positive values preserve every
                contact row while splitting long columns for scheduling. Requires
                maximal rigid point contacts without deformables.
            enable_body_pair_grouping: Experimental contact-column policy. None
                automatically groups compound-body contacts in eligible single-scene
                layouts. True requests the grouped path, while False preserves
                separate shape-pair columns. Grouping preserves every input contact;
                contact reduction is controlled by the collision pipeline.
            default_friction: Fallback when Contacts/shapes carry no material.
            friction_combine_mode: Rule used to combine per-shape friction.
                Supported values are ``"average"``, ``"min"``, ``"multiply"``,
                and ``"max"``. Defaults to ``"average"``.
            step_layout: ``"auto"`` keeps the multi-world scheduler except
                for maximal PGS joints, temporal iterations, options that run only
                on the single-world scheduler (overflow-only mass splitting, mass-splitting
                color groups, several direct joint projection passes), or one rigid
                contact-only world with at least 64 bodies, where it selects ``"single_world"``. Explicit
                ``"multi_world"`` and ``"single_world"`` override the policy.
                The single-world layout colors all constraints together and can
                also process multiple independent model worlds, including with
                temporal color groups. Temporal sweeps use separate blocks per
                world when there are no shared global bodies. World collision
                isolation is unchanged.
            threads_per_world: ``"auto"`` / 32 / 16 / 8 (multi-world).
            multi_world_scheduler: Static multi-world scheduler policy.
                ``"auto"`` is the default performance policy and resolves
                before graph capture; ``"fast_tail"`` and
                ``"block_world[_32|_64|_128]"`` force a path for
                benchmarking.
            velocity_readout: ``"substep_end"`` (default, bit-faithful) or
                ``"finite_difference"``.
                Sleeping bodies report a zero twist in the substep readouts.
            mass_splitting: Enable the graph-colored mass-splitting tail.
            max_colored_partitions: True GS colors retained before the
                mass-splitting tail. Defaults to 12.
            mass_splitting_batch_size: Overflow constraints one mass-splitting
                worker solves in sequence. ``None`` (the default) selects one
                with overflow-only mass splitting and eight otherwise.
            mass_splitting_unrolled: Use the fixed-launch mass-splitting
                dispatcher. This can reduce graph-control overhead on
                workloads whose overflow structure is stable. ``None`` (the
                default) selects it with overflow-only mass splitting.
            mass_splitting_overflow_only: Update rigid regular colors directly
                and split only overflow constraints. Requires a single CUDA
                world, unrolled dispatch, batch size one, and maximal PGS
                joints when joints are present; the ``None`` defaults of
                those arguments satisfy it.
            partitioner_algorithm: ``"greedy"`` or ``"endpoint_owner"``
                (single-world mass splitting only). ``None`` (the default)
                selects ``"endpoint_owner"`` with overflow-only mass splitting
                and at least one colored partition, and ``"greedy"`` otherwise.
            colored_contact_headers: Store rigid-contact column metadata in
                solver color order. Requires mass splitting and point-friction
                rigid contacts. Supports single- and multi-world layouts.
                ``None`` (the default) enables it with overflow-only mass
                splitting unless temporal iterations, column timers or
                surface-velocity contacts exclude it.
            colored_contact_rows: Also store per-contact solve state in solver
                color order. Requires ``colored_contact_headers``. ``None`` (the
                default) follows ``colored_contact_headers``.
            enable_column_timers: Collect per-constraint-column timing
                counters for diagnostics. Defaults to ``False``.
            length_scale: Scene length units per metre [1/m], which scale the contact
                rows' few metric constants (push-out speed cap, friction slop and
                engagement gaps). ``None`` infers it from the magnitude of
                ``model.gravity`` over standard gravity, so scenes authored in
                centimetres or millimetres need nothing; zero gravity infers 1.
            sor_boost: Per-impulse SOR factor. 1.0 = vanilla PGS;
                1.1-1.5 typical; ``>= 2.0`` diverges.
            sleeping_velocity_threshold: Per-island sleep cutoff
                ``[m/s + rad/s * 0.5 * aabb_diag]``. ``0.0`` disables
                sleeping (no island build, no extra allocations).
                Sleeping bodies are dropped from coloring + the
                overflow partition and skip gravity / forces; a
                sleeping-aware broad-phase filter is auto-installed.
            sleeping_time_required: Time [s] an island must stay below the
                threshold before it sleeps, independent of how often :meth:`step`
                is called. Defaults to 0.5 s. Wake-up takes a single step.
                Islands with configured servo gains or contacts on surface-velocity
                meshes stay awake so subsequent drive commands remain responsive.
                ``0.0`` sleeps an island after its first quiet step.
            sleeping_motion_threshold: Equivalent material displacement [m]
                allowed during the approximately 0.2 s settling window.
                A positive value uses the accumulated translation and
                inertia-weighted rotation of committed poses to decide when
                dynamic bodies settle. Requires sleeping to be enabled.
                ``0.0`` keeps the velocity-based sleep test. The velocity
                threshold also applies to wake-up and moving kinematics.
            sleeping_granularity: What sleeps together. ``"island"``
                (default) sleeps a contact island once all of its bodies are
                quiet and wakes it as a whole. ``"body"`` sleeps each body
                once it has been quiet for ``sleeping_time_required``,
                so the settled part of one large pile sleeps while
                its surface still moves; bodies joined by joints still sleep
                and wake together. Awake bodies see a sleeper as an
                immovable support at rest. A sleeper wakes at the end of a
                step in which the contact point of an awake body touching
                it moves faster than the threshold, before the next
                collision pass looks for its contacts.
            joint_mode: Joint representation and solve strategy. ``"maximal_direct"``
                (default) keeps independent-body dynamics, solves structural
                joint rows as one sparse mechanism system, and leaves inequality
                rows in PhoenX PGS. ``"maximal_pgs"`` solves physical D6 joint
                blocks in the contact color sweeps; it requires maximal
                coordinates, rigid point contacts, and the single-world layout.
                Initially enabled local joints support live ``model.joint_enabled``
                toggles, including graph replay. Exact joints and initially disabled
                authored joints require solver reconstruction to change ownership.
                Re-enable local joints and step before notifying other joint-property
                edits; changing properties while disabled requires reconstruction.
                ``"reduced"`` lets generalized coordinates own declared tree
                joints. The solver never changes this choice from model topology.
                With ``"maximal_direct"``, revolute and
                prismatic ``joint_armature`` use exact generalized dynamic
                rows, reflected through ``joint_gear`` squared, in each
                mechanism system. Experimental maximal-projector paths retain
                a revolute stator/rotor body-inertia approximation.
                ``"maximal_projected"`` additionally applies an exact
                mass-metric tree projection on supported CUDA robot forests.
                Experimental ``"maximal_articulated"`` also applies exact
                tree-constrained hard-contact responses for free-root
                revolute forests; sleeping, soft-PD contacts, deformables,
                and patch friction are not supported by this mode.
                Common anchored/floating mixed rigid joints use a general
                projector; other topologies use pure reduced ownership without
                redundant maximal joint rows. ``"hybrid"`` retains the
                articulated-body preconditioner.
            direct_joint_mask: Optional per-joint boolean mask for
                ``joint_mode="maximal_pgs"``. Masked joints are solved as exact
                mechanisms, as in ``"maximal_direct"``, between the color sweeps;
                the remaining joints stay local blocks inside the sweeps. Use it
                for long chains, closed linkages and trees with large link mass
                ratios, which converge poorly as independent blocks. Runtime
                joints may connect these mechanisms to block-owned products;
                reserved runtime joint entries must be unmasked.
            tracking_volumes: Shapes that detect overlaps without a contact response, such as
                trigger or scanner volumes. The collision pipeline generates their contacts as
                usual, which is exact for every shape type, but PhoenX builds no constraints from
                them. Read the overlaps from the :class:`~newton.Contacts` buffer: a contact on a
                volume overlaps when its separation, the distance between its world points along
                the normal minus both margins, is at most zero. Runtime shapes become volumes
                through ``ShapeDesc.tracking_volume``. Volume contacts count against
                ``rigid_contact_max``.
            direct_contact_mask: Optional per-joint boolean mask selecting complete exact
                mechanisms for constrained contact response. Use with ``maximal_direct``
                or ``maximal_pgs`` and ``direct_joint_mask``. Unselected mechanisms keep
                regular contact iteration. ``None`` preserves the mode's default policy.
                This is a runtime solver policy, not an authored physical property.
            reduced_articulations: Articulations that ``joint_mode="reduced"`` solves in
                reduced coordinates, as articulation indices or shell-style patterns
                on :attr:`~newton.Model.articulation_label`. The others become rigid
                bodies whose joints the regular solver holds, like joints outside
                every articulation. ``None`` reduces every articulation.
            reduced_backend: Generalized-mass operator of ``joint_mode="reduced"``
                and ``"hybrid"`` trees. ``"aba"`` uses linear-time articulated-body
                recurrences and handles any tree. ``"dense"`` assembles each
                articulation's generalized mass with the composite-rigid-body
                algorithm and factors it on one warp without fill-in; trees with
                more than 64 DOFs or joints keep the articulated-body path. It
                requires CUDA and at most 32 joints per
                tree depth. Trees of at most 64 joints whose contacts all touch
                static or kinematic geometry then run each substep fused in two
                kernels per tree, about twice the throughput of ``"aba"`` on
                humanoid fleets.
                ``"auto"`` (the default) selects ``"dense"`` when that fused
                substep can run every tree of the model and ``"aba"`` otherwise.
        """
        super().__init__(model)
        if solver_scheme not in ("soft", "tgs"):
            raise ValueError("solver_scheme must be 'soft' or 'tgs'")
        self.solver_scheme = solver_scheme
        joint_modes = {
            "maximal_direct": ("maximal", "direct"),
            "maximal_pgs": ("maximal", "block_pgs"),
            "reduced": ("reduced", "direct"),
            "maximal_projected": ("maximal_projected", "direct"),
            "maximal_articulated": ("maximal_articulated", "direct"),
            "hybrid": ("hybrid", "direct"),
        }
        if joint_mode not in joint_modes:
            raise ValueError(f"joint_mode must be one of {tuple(joint_modes)}, got {joint_mode!r}")
        articulation_mode, joint_solver = joint_modes[joint_mode]
        # Overflow-only mass splitting runs on the unrolled dispatcher with one
        # overflow row per worker and adjacency-free endpoint coloring.
        if mass_splitting_batch_size is None:
            mass_splitting_batch_size = 1 if mass_splitting_overflow_only else 8
        if mass_splitting_unrolled is None:
            mass_splitting_unrolled = bool(mass_splitting_overflow_only)
        if partitioner_algorithm is None:
            # Endpoint-owner coloring needs at least one colour; with none, every
            # constraint is overflow and the greedy partitioner handles it.
            endpoint_owner = mass_splitting_overflow_only and max_colored_partitions >= 1
            partitioner_algorithm = "endpoint_owner" if endpoint_owner else "greedy"
        self.joint_mode = joint_mode
        self._joint_solver = joint_solver
        self._articulation_mode = articulation_mode
        if isinstance(contact_chunk_size, bool) or not isinstance(contact_chunk_size, int) or contact_chunk_size < 0:
            raise ValueError("contact_chunk_size must be a nonnegative integer")
        if enable_body_pair_grouping is not None and not isinstance(enable_body_pair_grouping, bool):
            raise TypeError("enable_body_pair_grouping must be a bool or None")
        if (
            isinstance(joint_refinement_iterations, bool)
            or not isinstance(joint_refinement_iterations, int)
            or joint_refinement_iterations < 0
        ):
            raise ValueError("joint_refinement_iterations must be a nonnegative integer")
        if direct_joint_projection_passes is not None and (
            isinstance(direct_joint_projection_passes, bool)
            or not isinstance(direct_joint_projection_passes, int)
            or not 1 <= direct_joint_projection_passes <= solver_iterations
        ):
            raise ValueError(
                "direct_joint_projection_passes must be None or an integer between 1 and solver_iterations"
            )
        gravity_np = self._read_model_gravity_np(model)

        num_worlds = max(1, int(gravity_np.shape[0]))
        # Per-world arrays include an extra slot for global entities.
        scene_world_count = max(1, int(model.world_count))
        has_deformables = any(
            int(getattr(model, field, 0) or 0) > 0
            for field in ("particle_count", "tri_count", "edge_count", "tet_count")
        )
        joint_types = model.joint_type.numpy() if int(model.joint_count) > 0 else np.empty(0, dtype=np.int32)
        has_constraint_joints = bool(np.any(joint_types != int(JointType.FREE)))
        if contact_chunk_size > 0 and (
            has_deformables or articulation_mode != "maximal" or contact_friction_model != "point"
        ):
            raise ValueError("contact_chunk_size requires maximal rigid point contacts without deformables")

        # ``None`` leaves both schedules to the world wherever they apply.
        rigid_point_contacts = (
            not has_deformables and articulation_mode == "maximal" and contact_friction_model == "point"
        )
        if parallel_contact_prepare is None and not rigid_point_contacts:
            parallel_contact_prepare = False
        if parallel_contact_prepare and not rigid_point_contacts:
            raise ValueError("parallel_contact_prepare requires maximal rigid point contacts without deformables")
        if island_parallel_iterations is None and not rigid_point_contacts:
            island_parallel_iterations = False
        if island_parallel_iterations and not rigid_point_contacts:
            raise ValueError("island_parallel_iterations requires maximal rigid point contacts without deformables")

        step_layout = _resolve_auto_step_layout(
            step_layout=step_layout,
            num_worlds=scene_world_count,
            body_count=int(model.body_count),
            has_joints=has_constraint_joints,
            has_deformables=has_deformables,
            has_shapes=int(model.shape_count) > 0,
            contact_friction_model=contact_friction_model,
            joint_mode=joint_mode,
            temporal_iterations=bool(temporal_iterations),
            single_world_features=bool(
                mass_splitting_overflow_only
                or mass_splitting_color_group_size
                or (direct_joint_projection_passes or 1) > 1
            ),
        )
        if parallel_contact_prepare is None and step_layout != "single_world" and scene_world_count > 1:
            # The multi-world schedulers spread many worlds over the device
            # already; only one world leaves its contact columns on one thread group.
            parallel_contact_prepare = False
        if joint_solver == "block_pgs" and (
            articulation_mode != "maximal"
            or has_deformables
            or contact_friction_model != "point"
            or step_layout != "single_world"
            or np.any(joint_types == int(JointType.ROD))
        ):
            raise ValueError(
                "joint_mode='maximal_pgs' requires single-world maximal rigid point contacts without rod joints"
            )
        if direct_joint_mask is not None:
            direct_joint_mask = np.asarray(direct_joint_mask, dtype=bool)
            if joint_solver != "block_pgs":
                raise ValueError("direct_joint_mask requires joint_mode='maximal_pgs'")
            if direct_joint_mask.shape != (int(model.joint_count),):
                raise ValueError("direct_joint_mask must contain one entry per model joint")
            if not np.any(direct_joint_mask):
                direct_joint_mask = None
        if direct_contact_mask is not None:
            direct_contact_mask = np.asarray(direct_contact_mask, dtype=bool)
            if direct_contact_mask.shape != (int(model.joint_count),):
                raise ValueError("direct_contact_mask must contain one entry per model joint")
            if joint_solver != "direct" and direct_joint_mask is None:
                raise ValueError("direct_contact_mask requires exact joint mechanisms")
            if articulation_mode != "maximal":
                raise ValueError("direct_contact_mask requires maximal coordinates")
            if direct_joint_mask is not None and np.any(direct_contact_mask & ~direct_joint_mask):
                raise ValueError("direct_contact_mask must select only exact joints")
            if mass_splitting_color_group_size or has_deformables or contact_friction_model != "point":
                raise ValueError("direct_contact_mask requires rigid point contacts without mass splitting")
        if mass_splitting_overflow_only and has_constraint_joints and joint_solver != "block_pgs":
            raise ValueError("mass_splitting_overflow_only requires joint_mode='maximal_pgs' when joints are present")
        if solver_scheme == "tgs":
            if prepare_refresh_stride == "auto":
                # Temporal substeps prepare their rows every substep.
                prepare_refresh_stride = 1
            if (
                not model.device.is_cuda
                or step_layout != "single_world"
                or articulation_mode != "maximal"
                or joint_solver != "block_pgs"
                or has_deformables
                or contact_friction_model != "point"
                or not mass_splitting
                or mass_splitting_color_group_size <= 0
                or mass_splitting_unrolled
                or solver_iterations != 1
                or velocity_readout != "substep_end"
                or prepare_refresh_stride != 1
                or sor_boost != 1.0
                or sleeping_velocity_threshold != 0.0
                or contact_chunk_size != 0
            ):
                raise ValueError("solver_scheme='tgs' requires the documented temporal rigid color-group configuration")
            self._validate_temporal_model_properties()
        if mass_splitting_color_group_size and (
            not mass_splitting
            or articulation_mode != "maximal"
            or joint_solver not in ("block_pgs", "direct")
            or step_layout != "single_world"
            or has_deformables
            or contact_friction_model != "point"
        ):
            raise ValueError(
                "mass_splitting_color_group_size requires maximal rigid worlds in the single_world layout "
                "with mass splitting, point contacts, and a rigid joint solver"
            )
        if joint_refinement_iterations and (
            solver_scheme != "soft"
            or joint_solver != "block_pgs"
            or step_layout != "single_world"
            or not mass_splitting
            or mass_splitting_color_group_size <= 0
            or solver_iterations <= 0
        ):
            raise ValueError(
                "joint_refinement_iterations requires soft grouped single-world mass splitting "
                "with block PGS joints and positive solver_iterations"
            )
        if (direct_joint_projection_passes or 1) > 1 and (
            solver_scheme != "soft"
            or (joint_solver != "direct" and direct_joint_mask is None)
            or step_layout != "single_world"
            or not mass_splitting
            or (mass_splitting_color_group_size <= 0 and not mass_splitting_unrolled)
        ):
            raise ValueError(
                "multiple direct_joint_projection_passes require soft grouped or unrolled "
                "single-world mass splitting with direct joints or a direct_joint_mask"
            )
        if (
            contact_chunk_size
            and has_constraint_joints
            and joint_solver != "block_pgs"
            and not (joint_solver == "direct" and mass_splitting_color_group_size)
        ):
            raise ValueError(
                "contact_chunk_size with joints requires joint_mode='maximal_pgs' or grouped maximal-direct contacts"
            )
        valid_combine_modes = ("average", "min", "multiply", "max")
        if friction_combine_mode not in valid_combine_modes:
            raise ValueError(
                f"friction_combine_mode must be one of {valid_combine_modes}, got {friction_combine_mode!r}"
            )
        self.friction_combine_mode = friction_combine_mode
        if contact_friction_model not in ("point", "patch"):
            raise ValueError(f"contact_friction_model must be 'point' or 'patch', got {contact_friction_model!r}")
        if contact_friction_model == "patch" and articulation_mode not in ("maximal", "reduced"):
            raise ValueError("contact_friction_model='patch' requires a maximal or reduced joint_mode")
        if contact_friction_model == "patch" and mass_splitting:
            raise ValueError("contact_friction_model='patch' currently requires mass_splitting=False")
        if articulation_mode in ("maximal_projected", "maximal_articulated", "hybrid") and mass_splitting:
            raise ValueError("projected and hybrid articulation modes require mass_splitting=False")
        if articulation_mode in (
            "maximal_projected",
            "maximal_articulated",
            "hybrid",
            "reduced",
        ) and multi_world_scheduler.startswith("block_world"):
            raise ValueError("projected/hybrid/reduced articulation modes require the fast-tail multi-world scheduler")
        if (
            articulation_mode in ("maximal_projected", "maximal_articulated", "hybrid", "reduced")
            and multi_world_scheduler == "auto"
        ):
            # Pack independent scenes together; give one scene's free-body rows
            # a full block, or one block per island when sleeping is enabled.
            multi_world_scheduler = (
                "one_world" if articulation_mode == "reduced" and scene_world_count == 1 else "fast_tail"
            )
        if reduced_backend not in ("aba", "dense", "auto"):
            raise ValueError(f"reduced_backend must be 'aba', 'dense', or 'auto', got {reduced_backend!r}")
        self.reduced_backend = reduced_backend
        self._reduced_articulation_selection = _select_articulations(model, reduced_articulations)
        self._reduced_articulation: ReducedPhoenXArticulation | None = None
        self._maximal_tree_projector: MaximalTreeProjector | GeneralMaximalTreeProjector | None = None
        self._maximal_contact_response: MaximalContactResponse | None = None
        self._maximal_contact_schedule: MaximalContactRunSchedule | None = None
        self._direct_contact_response: DirectContactResponse | None = None
        self._direct_contact_schedule: DirectContactRunSchedule | None = None
        self._direct_contact_active_mechanisms: tuple[bool, ...] | None = None
        self._maximal_tree_projector_cls: type[MaximalTreeProjector] | type[GeneralMaximalTreeProjector] | None = None
        shape_flags = model.shape_flags.numpy() if model.shape_flags is not None else np.empty(0, dtype=np.int32)
        has_rigid_collision_shapes = bool(
            np.any(np.asarray(shape_flags, dtype=np.int32) & int(newton.ShapeFlags.COLLIDE_SHAPES))
        )
        # Direct LLT remains the equality owner; an exact tree factor may
        # additionally supply constrained mobility to point-contact rows.
        # Eligibility is resolved from the enabled joint graph after joint constraint has
        # classified D6 joints; reduced-coordinate metadata is never an input.
        direct_tree_contact_candidate = bool(
            (joint_solver == "direct" or direct_contact_mask is not None)
            and articulation_mode == "maximal"
            and contact_friction_model == "point"
            and mass_splitting_color_group_size == 0
            and not has_deformables
            and has_rigid_collision_shapes
        )
        self._direct_tree_contacts = False
        if articulation_mode in ("maximal_projected", "maximal_articulated"):
            if MaximalTreeProjector.supports_model(model):
                self._maximal_tree_projector_cls = MaximalTreeProjector
            elif GeneralMaximalTreeProjector.supports_model(model):
                self._maximal_tree_projector_cls = GeneralMaximalTreeProjector
        self._uses_maximal_tree_projector = bool(
            articulation_mode in ("maximal_projected", "maximal_articulated")
            and self._maximal_tree_projector_cls is not None
        )
        if articulation_mode == "maximal_articulated" and self._maximal_tree_projector_cls is not MaximalTreeProjector:
            raise NotImplementedError("maximal_articulated currently requires free-root revolute articulation trees")
        self._uses_reduced_joint_ownership = articulation_mode == "reduced" or (
            articulation_mode == "maximal_projected" and not self._uses_maximal_tree_projector
        )
        self._phoenx_body_inv_inertia = (
            _build_maximal_motor_body_inv_inertia(model)
            if self._uses_maximal_tree_projector
            else model.body_inv_inertia
        )
        valid_readouts = ("substep_end", "finite_difference")
        if velocity_readout not in valid_readouts:
            raise ValueError(f"velocity_readout must be one of {valid_readouts}, got {velocity_readout!r}")
        self._velocity_readout = velocity_readout
        valid_friction_models = ("hard", "mujoco")
        if joint_friction_model not in valid_friction_models:
            raise ValueError(
                f"joint_friction_model must be one of {valid_friction_models}, got {joint_friction_model!r}"
            )
        self._joint_friction_model = joint_friction_model

        num_bodies_phoenx = int(model.body_count) + 1
        self.bodies: BodyContainer = body_container_zeros(num_bodies_phoenx, device=self.device)
        # Rows reserved by ModelBuilder.reserve_dynamic_capacity() enable runtime creation.
        dynamic_capacity = model._dynamic_capacity
        if dynamic_capacity is not None:
            if has_deformables:
                raise ValueError("Runtime body creation does not support deformables")
            if dynamic_capacity.joint_count and joint_solver != "block_pgs":
                raise ValueError("Runtime joint creation requires joint_mode='maximal_pgs'")
            if dynamic_capacity.joint_count and direct_joint_mask is not None:
                start = dynamic_capacity.joint_start
                if np.any(direct_joint_mask[start : start + dynamic_capacity.joint_count]):
                    raise ValueError("Reserved runtime joints must remain block-owned")
            if (dynamic_capacity.slot_size or dynamic_capacity.instance_counts) and articulation_mode != "reduced":
                raise ValueError("Reduced articulation slots require joint_mode='reduced'")
        self._body_fresh = wp.zeros(
            num_bodies_phoenx if dynamic_capacity is not None else 0, dtype=wp.int32, device=self.device
        )
        self.dynamics: Dynamics | None = None
        """Runtime creation state when the model reserves rows with
        :meth:`~newton.ModelBuilder.reserve_dynamic_capacity`; see :mod:`newton.solvers.phoenx`."""

        # FD readout buffers — always allocated so graph capture has stable
        # refs; only written when the finite-difference readout fires.
        n_newton_bodies = int(model.body_count)
        self._fd_pos_prev = wp.zeros(max(1, n_newton_bodies), dtype=wp.vec3f, device=self.device)
        self._fd_orient_prev = wp.zeros(max(1, n_newton_bodies), dtype=wp.quatf, device=self.device)
        # body_qdd snapshot buffers (linear + angular velocity, pre-step).
        # Always allocated; the FD launch runs only when BODY_QDD is requested.
        self._qdd_vel_prev = wp.zeros(max(1, n_newton_bodies), dtype=wp.vec3f, device=self.device)
        self._qdd_omega_prev = wp.zeros(max(1, n_newton_bodies), dtype=wp.vec3f, device=self.device)
        # body_parent_f buffers: start-of-step momenta and per-body unbalanced wrenches.
        self._parent_f_momentum = wp.zeros(max(1, n_newton_bodies), dtype=wp.spatial_vector, device=self.device)
        self._parent_f_wrench = wp.zeros(max(1, n_newton_bodies), dtype=wp.spatial_vector, device=self.device)

        # Identity orientation everywhere so the first _update_inertia is well-defined.
        self.bodies.orientation.assign(np.tile([0.0, 0.0, 0.0, 1.0], (num_bodies_phoenx, 1)).astype(np.float32))

        if model.body_count:
            self._launch_init_phoenx_bodies(model)

        # Initialize authored generalized coordinates when the model declares
        # an articulation. Metadata-free full-coordinate models keep authored
        # body poses authoritative.
        has_articulation_metadata = (
            int(model.articulation_count) > 0
            and model.articulation_start is not None
            and model.joint_articulation is not None
        )
        if (
            int(model.body_count) > 0
            and int(model.joint_count) > 0
            and (articulation_mode != "maximal" or has_articulation_metadata)
        ):
            # Poses follow the joint coordinates. Twists authored on bodies
            # (e.g. ``ModelBuilder.body_qd``) have no joint velocity behind them.
            fk_state = model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, fk_state)
            wp.copy(model.body_q, fk_state.body_q)
            wp.launch(
                _merge_fk_body_twist_kernel,
                dim=int(model.body_count),
                inputs=[fk_state.body_qd],
                outputs=[model.body_qd],
                device=self.device,
            )

        reserved_joints = range(0)
        if dynamic_capacity is not None:
            reserved_joints = range(
                dynamic_capacity.joint_start, dynamic_capacity.joint_start + dynamic_capacity.joint_count
            )
        self._joint_constraints: JointInitArrays = build_joint_init_arrays(
            model,
            device=self.device,
            reduced_articulations=self._uses_reduced_joint_ownership,
            reduced_selection=self._reduced_articulation_selection,
            reserved_joints=reserved_joints,
        )
        num_joints = self._joint_constraints.num_joint_columns
        joint_couplings = build_joint_coupling_rows(model)
        if joint_couplings is not None:
            if articulation_mode not in ("maximal", "reduced"):
                raise NotImplementedError(
                    "Mimic joints and joint equalities require joint_mode 'maximal_direct', 'maximal_pgs' or 'reduced'"
                )
            if solver_scheme != "soft" or temporal_iterations or float(sleeping_velocity_threshold) > 0.0:
                raise NotImplementedError(
                    "Mimic joints and joint equalities require solver_scheme='soft' without temporal_iterations "
                    "or sleeping"
                )
        num_particles = int(getattr(model, "particle_count", 0) or 0)
        num_cloth_triangles = int(getattr(model, "tri_count", 0) or 0)
        num_cloth_bending = int(getattr(model, "edge_count", 0) or 0)
        num_soft_tetrahedra = int(getattr(model, "tet_count", 0) or 0)
        self._has_particles = num_particles > 0
        self._has_deformable_collision = num_cloth_triangles > 0 or num_soft_tetrahedra > 0
        self._particle_state_imported: State | None = None
        self._default_joint_gear = wp.ones(max(1, int(model.joint_dof_count)), dtype=wp.float32, device=self.device)

        if rigid_contact_max is not None and collision_pipeline is not None:
            raise ValueError("rigid_contact_max sizes the solver's own pipeline; pass it to collision_pipeline instead")
        if rigid_contact_max is not None and int(rigid_contact_max) <= 0:
            raise ValueError(f"rigid_contact_max must be positive, got {rigid_contact_max}")
        if collision_pipeline is not None:
            if collision_pipeline.model is not model:
                raise ValueError("collision_pipeline must have been created for model")
            model._collision_pipeline = collision_pipeline

        # PhoenX's warm-start path needs contact_matching != "disabled".
        # Auto-attach a sticky pipeline so users don't have to size Contacts.
        self._sleeping_enabled: bool = float(sleeping_velocity_threshold) > 0.0
        # Drive commands of the previous step; NaN makes the first step a new command.
        self._sleep_previous_target_q = None
        self._sleep_previous_target_qd = None
        if self._sleeping_enabled and model.joint_count:
            nan = {"dtype": wp.float32, "device": model.device}
            self._sleep_previous_target_q = wp.full(model.joint_coord_count, wp.nan, **nan)
            self._sleep_previous_target_qd = wp.full(model.joint_dof_count, wp.nan, **nan)
        # Runtime joints filter collisions between their bodies in the same broad-phase filter.
        uses_broad_phase_filter = self._sleeping_enabled or (
            dynamic_capacity is not None and dynamic_capacity.joint_count > 0
        )
        if articulation_mode == "maximal_articulated" and self._sleeping_enabled:
            raise NotImplementedError(
                "maximal_articulated does not yet support sleeping; use maximal_projected or reduced"
            )
        if articulation_mode == "maximal_articulated" and (self._has_particles or self._has_deformable_collision):
            raise NotImplementedError(
                "maximal_articulated currently supports rigid contacts only; use maximal_projected or reduced"
            )
        if int(model.shape_count) > 0 and not self._has_deformable_collision:
            existing_cp = getattr(model, "_collision_pipeline", None)
            needs_new_cp = existing_cp is None or not getattr(existing_cp, "contact_matching", False)
            if uses_broad_phase_filter and not needs_new_cp and existing_cp._broad_phase_filter_func is None:
                if collision_pipeline is not None and collision_pipeline._matching_enabled:
                    # Callers may already hold Contacts from this pipeline. Retain its buffers,
                    # broad-phase configuration and narrow-phase settings when installing the filter.
                    collision_pipeline._install_broad_phase_filter(phoenx_sleeping_filter, PhoenXSleepingFilterData)
                else:
                    needs_new_cp = True
            if needs_new_cp:
                # PhoenX-tight rigid_contact_max from shape_contact_pair_count;
                # Newton's default ignores COLLIDE_SHAPES filter and overshoots
                # ~15x with visual-only meshes.
                tight_rcm = (
                    int(rigid_contact_max)
                    if rigid_contact_max is not None
                    else _estimate_rigid_contact_max_phoenx(model)
                )
                if tight_rcm is not None:
                    model.rigid_contact_max = 0  # bypass "already sized" short-circuit

                cp_kwargs = {
                    "contact_matching": PHOENX_CONTACT_MATCHING,
                    "rigid_contact_max": tight_rcm,
                }
                if uses_broad_phase_filter:
                    cp_kwargs["broad_phase_filter"] = (
                        phoenx_sleeping_filter,
                        PhoenXSleepingFilterData,
                    )
                runtime_shapes = getattr(model, "_dynamic_capacity", None)
                if shape_pairs_are_dense(model) or (runtime_shapes is not None and runtime_shapes.shape_count):
                    # One large world, or shapes added at runtime that no pair list knows:
                    # sweep and prune, with a candidate buffer sized by neighbors per shape.
                    # The implicit tree finds the pairs of a very large world faster (70k
                    # shapes: 3.69 against 3.87 ms per step; at 17k shapes sweep and prune
                    # still wins, 1.96 against 2.12 ms). With rows for runtime shapes the gap
                    # is wider: 3.75 against 4.28 ms at 66k shapes.
                    large = int(model.shape_count) >= _IMPLICIT_TREE_MIN_SHAPES
                    cp_kwargs["broad_phase"] = "tree" if large else "sap"
                    cp_kwargs["shape_pairs_max"] = max(4096, _DENSE_WORLD_PAIRS_PER_SHAPE * int(model.shape_count))
                model._collision_pipeline = newton.CollisionPipeline(model, **cp_kwargs)
                if rigid_contact_max is None and tight_rcm is not None:
                    # The overflow warning explains the estimate's neighbor budget.
                    model._collision_pipeline.narrow_phase.contact_max_estimated_neighbors = (
                        _RIGID_CONTACT_MAX_NEIGHBORS_PER_SHAPE
                    )
                model._collision_pipeline.contacts()  # forces buffer sizing
            broad_phase = model._collision_pipeline.broad_phase
            if (
                isinstance(broad_phase, BroadPhaseImplicitTree)
                and model._collision_pipeline._broad_phase_filter_func is phoenx_sleeping_filter
            ):
                # Pairs of two sleeping or static shapes are dropped anyway, so the tree
                # queries only from awake shapes.
                broad_phase._set_filter_kernels(
                    phoenx_sleeping_filter, PhoenXSleepingFilterData, passive_shape=phoenx_passive_shape
                )
        self._deformable_self_contact_enabled = False
        deformable_contact_capacity = 0
        if self._has_deformable_collision:
            existing_cp = getattr(model, "_collision_pipeline", None)
            created_pipeline = existing_cp is None or not getattr(existing_cp, "contact_matching", False)
            if created_pipeline:
                # Detect deformables within the rigid shapes' authored band: contact rows act
                # only when closing, and a cloth falling 1 m/s crosses the default 1 cm per frame.
                soft_contact_gap = 0.01
                if int(model.shape_count) > 0:
                    soft_contact_gap = max(soft_contact_gap, float(model.shape_gap.numpy().max()))
                existing_cp = newton.CollisionPipeline(
                    model,
                    contact_matching=PHOENX_CONTACT_MATCHING,
                    soft_contact_gap=soft_contact_gap,
                    enable_rigid_soft_full_surface_contact=True,
                )
                if int(model.tri_count) > 0:
                    existing_cp.init_soft_self_contact(
                        margin=max(0.005, float(model.particle_max_radius)),
                        gap=0.01,
                    )
                model._collision_pipeline = existing_cp
            rigid_contact_capacity = int(existing_cp.rigid_contact_max)
            soft_contact_capacity = int(existing_cp.soft_contact_max)
            detector = getattr(existing_cp, "_soft_self_contact_detector", None)
            self_contact_capacity = 0
            if detector is not None:
                self_contact_capacity = int(model.particle_count) * int(
                    detector.vertex_collision_buffer_pre_alloc
                ) + int(model.edge_count) * int(detector.edge_collision_buffer_pre_alloc)
                self._deformable_self_contact_enabled = True
            # PhoenX normalizes the public rigid, rigid-soft, and soft-soft
            # buffers into one internal PGS row space.
            rigid_contact_max = rigid_contact_capacity + soft_contact_capacity + self_contact_capacity
            # Every deformable contact is its own shape pair and needs its own column.
            deformable_contact_capacity = soft_contact_capacity + self_contact_capacity
        else:
            pipeline = getattr(model, "_collision_pipeline", None)
            rigid_contact_max = int(
                pipeline.rigid_contact_max if pipeline is not None else model.rigid_contact_max or 0
            )

        gravity_tuples = [tuple(float(x) for x in row) for row in gravity_np]
        if len(gravity_tuples) == 1:
            gravity_arg = gravity_tuples[0]
        else:
            gravity_arg = gravity_tuples

        self._constraints: ConstraintContainer = PhoenXWorld.make_constraint_container(
            num_joints=num_joints,
            num_cloth_triangles=num_cloth_triangles,
            num_cloth_bending=num_cloth_bending,
            num_soft_tetrahedra=num_soft_tetrahedra,
            device=self.device,
        )

        if colored_contact_headers is None:
            # Color-ordered contact storage nearly doubles overflow-only mass
            # splitting throughput (ragdoll pile 30.9 -> 54.5 FPS).
            colored_contact_headers = bool(
                mass_splitting_overflow_only
                and not temporal_iterations
                and not enable_column_timers
                and contact_friction_model == "point"
                and int(rigid_contact_max) > 0
                and not getattr(getattr(model, "_collision_pipeline", None), "_rigid_contact_surface_velocity", False)
            )
        if colored_contact_rows is None:
            colored_contact_rows = colored_contact_headers
        if temporal_iterations and (
            solver_scheme != "soft"
            or colored_contact_headers
            or num_cloth_triangles
            or num_cloth_bending
            or num_soft_tetrahedra
        ):
            raise ValueError(
                "temporal_iterations requires solver_scheme='soft', rigid bodies, and uncolored contact headers"
            )

        # Body-pair grouping pays a sort/gather cost and reduces all shape-pair
        # patches between two bodies into one manifold. Keep an explicit opt-out
        # for disconnected or strongly nonconvex compound geometry.
        body_pair_grouping_eligible = step_layout == "single_world" or scene_world_count == 1
        if enable_body_pair_grouping and not body_pair_grouping_eligible:
            raise ValueError("enable_body_pair_grouping requires a single-scene layout")
        if solver_scheme == "tgs" and enable_body_pair_grouping is False:
            raise ValueError("solver_scheme='tgs' requires body-pair contact grouping")

        has_compound_bodies = False
        if enable_body_pair_grouping is None and model.shape_body is not None and model.shape_count > 0:
            sb = model.shape_body.numpy()
            sb = sb[sb >= 0]
            if sb.size > 0:
                counts = np.bincount(sb, minlength=int(model.body_count))
                has_compound_bodies = bool((counts > 1).any())
        use_body_pair_grouping = body_pair_grouping_eligible and (
            solver_scheme == "tgs"
            or enable_body_pair_grouping is True
            # Preserve automatic manifold selection while allowing explicit
            # grouping in a single scene with global-entity storage.
            or (
                enable_body_pair_grouping is None
                and has_compound_bodies
                and (step_layout == "single_world" or num_worlds == 1)
            )
        )

        self.world = PhoenXWorld(
            bodies=self.bodies,
            constraints=self._constraints,
            substeps=int(substeps),
            solver_iterations=int(solver_iterations),
            velocity_iterations=int(velocity_iterations),
            velocity_relaxation=velocity_relaxation,
            temporal_iterations=temporal_iterations,
            contact_hertz=contact_hertz,
            gravity=gravity_arg,
            rigid_contact_max=rigid_contact_max,
            max_contact_columns=(
                rigid_contact_max
                if contact_chunk_size > 0
                else _estimate_contact_column_max_phoenx(model, rigid_contact_max - deformable_contact_capacity)
                + deformable_contact_capacity
            ),
            num_joints=num_joints,
            num_particles=num_particles,
            num_cloth_triangles=num_cloth_triangles,
            num_cloth_bending=num_cloth_bending,
            num_soft_tetrahedra=num_soft_tetrahedra,
            default_friction=float(default_friction),
            num_worlds=num_worlds,
            step_layout=step_layout,
            threads_per_world=threads_per_world,
            multi_world_scheduler=multi_world_scheduler,
            enable_body_pair_grouping=use_body_pair_grouping,
            mass_splitting=mass_splitting,
            max_colored_partitions=max_colored_partitions,
            contact_friction_model=contact_friction_model if articulation_mode == "maximal" else "point",
            combine_direct_prepare_projection=_can_combine_direct_prepare_projection(
                self._joint_constraints.has_velocity_limits, contact_friction_model, articulation_mode
            ),
            mass_splitting_batch_size=mass_splitting_batch_size,
            mass_splitting_color_group_size=mass_splitting_color_group_size,
            joint_refinement_iterations=joint_refinement_iterations,
            direct_joint_projection_passes=direct_joint_projection_passes,
            mass_splitting_unrolled=mass_splitting_unrolled,
            mass_splitting_overflow_only=mass_splitting_overflow_only,
            partitioner_algorithm=partitioner_algorithm,
            colored_contact_headers=colored_contact_headers,
            colored_contact_rows=colored_contact_rows,
            enable_column_timers=enable_column_timers,
            sor_boost=sor_boost,
            sleeping_velocity_threshold=float(sleeping_velocity_threshold),
            sleeping_time_required=float(sleeping_time_required),
            sleeping_motion_threshold=float(sleeping_motion_threshold),
            sleeping_granularity=sleeping_granularity,
            prepare_refresh_stride=prepare_refresh_stride,
            parallel_contact_prepare=parallel_contact_prepare,
            island_parallel_iterations=island_parallel_iterations,
            body_solver_iterations=self._body_solver_iterations(model),
            contact_chunk_size=contact_chunk_size,
            device=self.device,
        )
        self._bind_model_gravity()
        self.world._set_contact_length_scale(
            self._infer_length_scale(self._read_model_gravity_np(model)) if length_scale is None else length_scale
        )
        if getattr(getattr(model, "_collision_pipeline", None), "_rigid_contact_surface_velocity", False):
            self.world._enable_contact_surface_velocity()
        if dynamic_capacity is not None:
            if self.world._fused_multiworld_mass_splitting:
                raise ValueError("Runtime body creation does not support fused multi-world mass splitting")
            # Reserved slots start static; keep the kinematic kernels for bodies created later.
            self.world._num_kinematic_bodies = max(1, self.world._num_kinematic_bodies)

        # Bind the rigid broad phase to the live sleeping state and runtime joint pairs.
        self._body_filter_parent = wp.full(max(1, int(model.body_count)), -2, dtype=wp.int32, device=self.device)
        if getattr(model._collision_pipeline, "_penetration_free", None) is not None:
            # Host reads and allocations must happen before the first step is graph-captured.
            self.world.prepare_penetration_free(self._penetration_free_groups())
        self._sleeping_filter_data = None
        if uses_broad_phase_filter and int(model.shape_count) > 0 and not self._has_deformable_collision:
            filter_data = build_phoenx_sleeping_filter_data(
                sleeping_enabled=self._sleeping_enabled,
                phoenx_body_offset=1,
                shape_body=model.shape_body,
                body_island_root=self.bodies.island_root,
                body_motion_type=self.bodies.motion_type,
                device=self.device,
                body_filter_parent=self._body_filter_parent if dynamic_capacity is not None else None,
                shape_mesh_properties=model._shape_mesh_properties
                if model._collision_pipeline._rigid_contact_surface_velocity
                else None,
                belt_island=self.world._belt_island,
            )
            model._collision_pipeline.set_broad_phase_filter_data(filter_data)
            self._sleeping_filter_data = filter_data
            if self._sleeping_enabled:
                self.world._sleeping_filter_data = filter_data

        # Seed body pose BEFORE joint init — joint constraint init reads body positions to
        # snapshot body-local anchors. Without this, welds pull child to origin.
        if int(model.body_count) > 0:
            zero_wrench = wp.zeros(int(model.body_count), dtype=wp.spatial_vector, device=self.device)
            wp.launch(
                _import_body_state_kernel,
                dim=int(model.body_count),
                inputs=[
                    model.body_q,
                    model.body_qd,
                    zero_wrench,
                    model.body_com,
                    self.bodies,
                    self._body_fresh,
                    wp.int32(0),
                ],
                device=self.device,
            )
            wp.launch(
                _seed_kinematic_initial_pose_kernel,
                dim=int(model.body_count) + 1,  # +1 for slot 0 (world anchor)
                inputs=[self.bodies],
                device=self.device,
            )

        self.world._contact_overflow = wp.zeros(int(model.world_count) + 1, dtype=wp.bool, device=self.device)

        if num_joints > 0:
            joint_kwargs = self._joint_constraints.to_initialize_kwargs()
            self.world.initialize_joint_constraints(**joint_kwargs)

        joint_idx_to_cid = self._joint_constraints.joint_idx_to_cid.numpy()
        d6_data, d6_inequality_count = build_d6_inequality_data(model, joint_idx_to_cid, self._joint_friction_model)
        self.world.constraints.d6 = d6_data
        active_joint = joint_idx_to_cid >= 0
        full_coordinate_tree_joints: tuple[tuple[int, ...], ...] = ()
        if direct_tree_contact_candidate and joint_solver == "direct" and direct_contact_mask is None:
            full_coordinate_tree_joints = find_full_coordinate_revolute_trees(model)
            self._direct_tree_contacts = bool(full_coordinate_tree_joints)
            if self._direct_tree_contacts:
                self._maximal_tree_projector_cls = MaximalTreeProjector

        if self._uses_maximal_tree_projector or self._direct_tree_contacts:
            if self._direct_tree_contacts:
                self._maximal_tree_projector = MaximalTreeProjector(
                    model,
                    self._constraints,
                    self.bodies,
                    self._joint_constraints.joint_idx_to_cid,
                    joint_trees=full_coordinate_tree_joints,
                )
            else:
                assert self._maximal_tree_projector_cls is not None
                self._maximal_tree_projector = self._maximal_tree_projector_cls(
                    model,
                    self._constraints,
                    self.bodies,
                    self._joint_constraints.joint_idx_to_cid,
                )
            self.world._maximal_tree_projector = self._maximal_tree_projector
            if articulation_mode == "maximal_articulated" or self._direct_tree_contacts:
                self._maximal_contact_response = MaximalContactResponse(self._maximal_tree_projector)
                self._maximal_contact_schedule = MaximalContactRunSchedule(
                    self._maximal_contact_response,
                    self.world.max_contact_columns,
                    self.world.rigid_contact_max,
                )
                self.world._maximal_contact_response = self._maximal_contact_response
                self.world._maximal_contact_schedule = self._maximal_contact_schedule
                self.world._direct_tree_contacts = self._direct_tree_contacts
                self.world._trees_own_all_contacts = self._direct_tree_contacts and _trees_own_all_contacts(
                    model, self.bodies, self._maximal_contact_response
                )
                if articulation_mode == "maximal_articulated":
                    joint_pgs_enabled = np.ones(num_joints, dtype=np.int32)
                    joint_idx_to_cid = self._joint_constraints.joint_idx_to_cid.numpy()
                    for joint in self._maximal_tree_projector.data.joint_index.numpy().ravel():
                        if joint >= 0:
                            cid = int(joint_idx_to_cid[int(joint)])
                            if cid >= 0:
                                # Prepare the structural row for projector geometry,
                                # but let the exact tree projection own its solve.
                                joint_pgs_enabled[cid] = 2
                    self.world.set_joint_pgs_ownership(joint_pgs_enabled)
        elif (
            self._articulation_mode in ("maximal_projected", "maximal_articulated", "hybrid", "reduced")
            and int(model.articulation_count) > 0
        ):
            reduced_model = _get_reduced_model(model, selected=self._reduced_articulation_selection)
            if reduced_model.articulation_count > 0:

                def build_reduced(backend: str, external_rigid_rows: bool = False) -> ReducedPhoenXArticulation:
                    return ReducedPhoenXArticulation(
                        # The fused substep solves trees that may touch in one block.
                        _get_reduced_model(model, merge_trees=True, selected=self._reduced_articulation_selection)
                        if external_rigid_rows
                        else reduced_model,
                        self.bodies,
                        contact_friction_model=contact_friction_model,
                        backend=backend,
                        external_rigid_rows=external_rigid_rows,
                        joint_couplings=joint_couplings,
                    )

                def build_fused() -> ReducedPhoenXArticulation | None:
                    """Build the dense trees with a fused substep, which also solves free-body contacts."""
                    if not self.device.is_cuda:
                        return None
                    try:
                        candidate = build_reduced("dense", external_rigid_rows=True)
                    except ValueError:
                        return None
                    return None if dense_substep_blockers(candidate) else candidate

                pipeline = getattr(model, "_collision_pipeline", None)
                if self.reduced_backend == "auto" and getattr(pipeline, "_penetration_free", None) is not None:
                    # The fused dense substep integrates and publishes poses in one kernel, which leaves
                    # no place to certify the motion of penetration-free collisions.
                    self.reduced_backend = "aba"
                if self.reduced_backend != "aba":
                    # The dense backend pays off through its fused substep; "auto" keeps the
                    # articulated-body recurrences wherever that cannot run every tree.
                    self._reduced_articulation = build_fused()
                    if self._reduced_articulation is not None:
                        self.reduced_backend = "dense"
                        self._reduced_articulation.fused_substep = DenseSubstep(self._reduced_articulation)
                    elif self.reduced_backend == "auto":
                        self.reduced_backend = "aba"
                if self._reduced_articulation is None:
                    self._reduced_articulation = build_reduced(self.reduced_backend)
                joint_idx_to_cid = self._joint_constraints.joint_idx_to_cid.numpy()
                joint_pgs_enabled = np.ones(num_joints, dtype=np.int32)
                if self._uses_reduced_joint_ownership:
                    for joint, owned in enumerate(self._reduced_articulation.owned_joint_mask_np):
                        cid = int(joint_idx_to_cid[joint])
                        if owned and cid >= 0:
                            joint_pgs_enabled[cid] = 0
                if (
                    dynamic_capacity is not None
                    and dynamic_capacity.instance_counts
                    and self._reduced_articulation.fused_substep is None
                ):
                    raise ValueError(
                        "Articulation instances reserved per template require the fused dense substep: "
                        "a CUDA device, reduced_backend 'auto' or 'dense', and a scene it can run"
                    )
                self.world.set_reduced_articulation(self._reduced_articulation, joint_pgs_enabled)
                if self._sleeping_enabled:
                    self.world.set_sleeping_load_bearing(
                        _actuated_reduced_link_slots(model, self._reduced_articulation.owned_joint_mask_np)
                    )
                if dynamic_capacity is not None and dynamic_capacity.body_count:
                    # Reserved rows are static until filled; runtime bodies need gravity and integration.
                    self.world._has_maximal_dynamic_bodies = True

        maximal_couplings = (
            joint_couplings if self._reduced_articulation is None else self._reduced_articulation.maximal_coupling_rows
        )
        if maximal_couplings is not None:
            self.world._joint_couplings = MaximalJointCouplingSystem(model, maximal_couplings)

        self._direct_equality_system: DirectEqualitySystem | None = None
        # The experimental maximal tree projector already owns structural tree
        # equalities. Installing a second direct owner would apply incompatible
        # projections and overwrite its prepare-only PGS ownership state.
        if not self._uses_maximal_tree_projector:
            excluded_joint_mask = None
            if self._reduced_articulation is not None and self._uses_reduced_joint_ownership:
                excluded_joint_mask = self._reduced_articulation.owned_joint_mask_np
            effective_joint_dof_start = self._joint_constraints.joint_idx_to_dof_start.numpy().copy()
            effective_joint_target_start = self._joint_constraints.drive_target_q_index.numpy()
            joint_target_start = np.full(int(model.joint_count), -1, dtype=np.int32)
            drive_joint_mask = active_joint & (effective_joint_dof_start >= 0)
            joint_target_start[drive_joint_mask] = effective_joint_target_start
            material_joint = model.joint_type.numpy()[: int(model.joint_count)] == int(newton.JointType.ROD)
            if np.any(material_joint):
                effective_joint_dof_start[material_joint] = model.joint_qd_start.numpy()[: int(model.joint_count)][
                    material_joint
                ]
            equality_system_type = DirectEqualitySystem
            system_options = {}
            if joint_solver == "block_pgs":
                equality_system_type = BlockJointSystem
                if reserved_joints:
                    system_options["fixed_joint_rows"] = True
                if direct_joint_mask is not None:
                    equality_system_type = MixedJointSystem
                    system_options["exact_joint_mask"] = direct_joint_mask
            self._direct_equality_system = equality_system_type(
                model,
                self.bodies,
                **system_options,
                excluded_joint_mask=excluded_joint_mask,
                effective_joint_dof_start=effective_joint_dof_start,
                effective_joint_target_start=joint_target_start,
                direct_joint_friction=joint_solver == "direct" and self._joint_friction_model == "hard",
                # Arc prediction assumes one full-step pose update after the direct solve.
                predict_anchor_arc=joint_mode == "maximal_direct" and not self.world.temporal_iterations,
            )
            self.world._direct_equality_system = self._direct_equality_system
            self._direct_equality_system.bind_constraint_indices(self._joint_constraints.joint_idx_to_cid)
            self._refresh_direct_factor_reuse_eligibility()
            direct = self._direct_equality_system
            if np.any(direct.direct_friction_dof_mask) or np.any(direct.direct_limit_dof_mask):
                d6_data, d6_inequality_count = build_d6_inequality_data(
                    model,
                    joint_idx_to_cid,
                    self._joint_friction_model,
                    friction_dof_owned=direct.direct_friction_dof_mask,
                    limit_dof_owned=direct.direct_limit_dof_mask,
                )
                self.world.constraints.d6 = d6_data
            self._direct_equality_system.d6_inequality_count = d6_inequality_count
            if self._direct_equality_system.enabled:
                if self._direct_tree_contacts:
                    assert self._maximal_tree_projector is not None
                    topology = self._direct_equality_system.topology
                    self._maximal_tree_projector.bind_direct_dynamic_state(
                        topology.row_joint,
                        topology.row_dynamic,
                        self._direct_equality_system.dynamic_mass,
                        self._direct_equality_system.accumulated_impulse,
                    )
                # Equality- and direct-drive-only columns leave coloring.
                # Axial friction and limits retain the lean PGS iteration.
                self._direct_base_joint_pgs_enabled = self.world._joint_pgs_enabled.numpy()[:num_joints].copy()
                self._refresh_direct_joint_ownership()
                if joint_solver == "block_pgs":
                    self._direct_equality_system.bind_world(self.world, joint_idx_to_cid)
                if reserved_joints:
                    # Placeholder columns stay out of the solve until a joint takes them over.
                    ownership = self.world._joint_pgs_enabled.numpy()
                    ownership[joint_idx_to_cid[reserved_joints.start : reserved_joints.stop]] = 0
                    self.world.set_joint_pgs_ownership(ownership)
                    self.world._joint_pgs_all_disabled = False
                    d6_data = self.world.constraints.d6
                    d6_data.enabled = 1
                    self.world.constraints.d6 = d6_data

                if direct_tree_contact_candidate and self.world.max_contact_columns > 0:
                    direct = self._direct_equality_system
                    exact = direct.exact if isinstance(direct, MixedJointSystem) else direct
                    direct_joint_mask = exact.joint_mask
                    tree_joint_sets = {
                        frozenset(joint for joint in joints if direct_joint_mask[joint])
                        for joints in full_coordinate_tree_joints
                    }
                    topology = exact.topology
                    active_mechanisms = tuple(
                        frozenset(
                            topology.row_joint[
                                topology.mechanism_row_start[mechanism] : topology.mechanism_row_start[mechanism + 1]
                            ]
                        )
                        not in tree_joint_sets
                        for mechanism in range(len(topology.dimensions))
                    )
                    if direct_contact_mask is not None:
                        selected = []
                        for mechanism in range(len(topology.dimensions)):
                            joints = topology.row_joint[
                                topology.mechanism_row_start[mechanism] : topology.mechanism_row_start[mechanism + 1]
                            ]
                            mask = direct_contact_mask[joints]
                            if np.any(mask) and not np.all(mask):
                                raise ValueError("direct_contact_mask must select complete exact mechanisms")
                            selected.append(bool(np.any(mask)))
                        active_mechanisms = tuple(selected)
                    if any(active_mechanisms):
                        self._direct_contact_active_mechanisms = active_mechanisms
                        self._direct_contact_response = DirectContactResponse(
                            exact,
                            self.world.rigid_contact_max,
                            self.world.max_contact_columns,
                            active_mechanisms=active_mechanisms,
                        )
                        self._direct_contact_schedule = DirectContactRunSchedule(
                            self._direct_contact_response,
                            self.world.max_contact_columns,
                            columns_grouped_by_body_pair=self.world._enable_body_pair_grouping,
                        )
                        self.world._direct_contact_response = self._direct_contact_response
                        self.world._direct_contact_schedule = self._direct_contact_schedule
                        exact.after_factor_change = self.world._refresh_direct_contact_response

        if num_cloth_triangles > 0:
            self.world.populate_cloth_triangles_from_model(model)
        if num_cloth_bending > 0:
            self.world.populate_cloth_bending_from_model(model)
        if num_soft_tetrahedra > 0:
            self.world.populate_soft_tetrahedra_from_model(model)
        if self._has_deformable_collision:
            pipeline = getattr(model, "_collision_pipeline", None)
            if pipeline is None:
                raise RuntimeError("PhoenX deformable contacts require a CollisionPipeline")
            self.world.setup_official_deformable_contacts(model, pipeline)
            self.world.enable_cloth_contact_response(model)
        self._collision_pipeline = getattr(model, "_collision_pipeline", None)
        if model.shape_count > 0:
            # Rolling cylinders keep their side contacts' witnesses on their axes; runtime
            # shape rows may become cylinders on bodies later.
            runtime_shapes = dynamic_capacity is not None and dynamic_capacity.shape_count > 0
            shape_type_np = model.shape_type.numpy()
            shape_body_np = model.shape_body.numpy()
            if runtime_shapes or np.any((shape_type_np == int(GeoType.CYLINDER)) & (shape_body_np >= 0)):
                self.world._enable_side_witnesses(model.shape_transform, model.shape_scale)
        if tracking_volumes is not None or (dynamic_capacity is not None and dynamic_capacity.shape_count):
            volume_mask = np.zeros(max(1, int(model.shape_count)), dtype=np.int32)
            volume_mask[np.asarray(tracking_volumes if tracking_volumes is not None else [], dtype=np.int64)] = 1
            self.world.shape_no_response = wp.array(volume_mask, dtype=wp.int32, device=self.device)
        if self._collision_pipeline is not None and self._collision_pipeline._rigid_contact_surface_velocity:
            # Mesh contacts use point rows, including patch mode's nonconvex
            # fallback. Grouped contacts preserve the sampled velocity field.
            # Reduced trees average friction over a patch, which loses the field.
            if (
                solver_scheme != "soft"
                or articulation_mode not in ("maximal", "maximal_projected", "hybrid", "reduced")
                or (articulation_mode == "reduced" and contact_friction_model != "point")
                or colored_contact_rows
                or colored_contact_headers
            ):
                raise ValueError(
                    "Surface-velocity contacts require the soft solve with maximal, projected, hybrid or "
                    "reduced joints, point friction for reduced trees, and "
                    "no colored contact rows or headers"
                )

        if model.shape_material_mu is not None and model.shape_count > 0:
            self._install_shape_materials()

        # Newton shape_body uses -1 for world; PhoenX slot 0 is the world anchor.
        if self._has_deformable_collision and self.world._shape_body_internal is not None:
            self._shape_body = self.world._shape_body_internal
        elif model.shape_body is not None and model.shape_count > 0:
            shape_body_np = model.shape_body.numpy()
            shape_body_phoenx = np.where(shape_body_np < 0, 0, shape_body_np + 1)
            self._shape_body = wp.array(shape_body_phoenx, dtype=wp.int32, device=self.device)
        else:
            self._shape_body = None

        self._has_joint_forces = model.joint_dof_count > 0
        self._last_dt: float = 0.0
        self._runtime_tree_projector: GeneralMaximalTreeProjector | None = None
        if dynamic_capacity is not None:
            # Spawned articulation trees get the exact mass-metric joint projection after the
            # block sweeps, which local joint blocks alone converge to only slowly.
            if (
                dynamic_capacity.joint_count
                and not dynamic_capacity.slot_size
                and self.world._maximal_tree_projector is None
                and any(t.get("tree") and t["joints"] for t in dynamic_capacity.articulation_templates)
            ):
                self._runtime_tree_projector = GeneralMaximalTreeProjector.for_runtime_articulations(
                    model,
                    self._constraints,
                    self.bodies,
                    self._joint_constraints.joint_idx_to_cid,
                    dynamic_capacity.articulation_count,
                )
                self.world._maximal_tree_projector = self._runtime_tree_projector
            combine_mode = _COMBINE_MODES[self.friction_combine_mode]
            self.dynamics = Dynamics(self, self._collision_pipeline, int(combine_mode))

        if solver_scheme == "tgs":
            direct = self._direct_equality_system
            if direct is not None:
                if direct.has_bounded_drives:
                    raise ValueError("solver_scheme='tgs' requires unbounded joint drives")
                direct.set_temporal_substeps(self.world.substeps)
            world = self.world
            # Global bodies may couple otherwise separate worlds. Keep the
            # original ordered schedule for those models; global ground shapes
            # without a body do not couple the worlds.
            if np.all(model.body_world.numpy() >= 0):
                world._temporal_sweep_worlds = num_worlds
            world._temporal_contact_state = allocate_contact_tgs(
                world.rigid_contact_max, world.bodies.position.shape[0], world.substeps, world.device
            )
            world._set_separate_static_contacts(True)
            world._temporal_contact_state.prepared_friction = 1
            world._temporal_joint_springs = True
            world._temporal_force_step = True

        if self.world.temporal_iterations and solver_scheme != "tgs":
            blocks = getattr(self._direct_equality_system, "blocks", self._direct_equality_system)
            if isinstance(blocks, BlockJointSystem) and blocks.enabled:
                blocks.configure_temporal_iterations()

        # Placeholder for _contact_impulse_to_force_wrapper_kernel when grouping
        # is off (has_perm=0 makes the kernel ignore it).
        self._sort_perm_placeholder = wp.zeros(1, dtype=wp.int32, device=self.device)
        # Stands in for the per-step impulse totals of a step that recorded none.
        self._empty_impulse_sum = wp.empty(0, dtype=wp.vec3f, device=self.device)

    def _validate_temporal_model_properties(self) -> None:
        """Reject unsupported temporal properties before refreshing cached rows."""
        for field in ("joint_armature", "shape_material_restitution"):
            values = getattr(self.model, field, None)
            if values is not None and np.any(values.numpy()):
                raise ValueError(f"solver_scheme='tgs' requires zero {field}")
        if self.model.joint_dof_count and np.any(_drive_dof_masks(self.model)[1]):
            raise ValueError("solver_scheme='tgs' requires unbounded joint drives")

    def _install_shape_materials(self) -> None:
        """Stream Model's per-shape (mu_static, mu_dynamic, restitution) into
        PhoenX's material table; each shape gets its own material index."""

        defaults = newton.ModelBuilder.ShapeConfig()
        default_coefficients = np.array([defaults.ke, defaults.kd], dtype=np.float32)
        coefficients = np.column_stack((self.model.shape_material_ke.numpy(), self.model.shape_material_kd.numpy()))
        self.world._shape_contact_compliance = None
        if np.any(coefficients != default_coefficients):
            self.world._shape_contact_compliance = (
                wp.array(coefficients, dtype=wp.vec2f, device=self.device),
                wp.vec2f(*default_coefficients),
            )
        self.world._set_contact_friction(
            self.model.shape_material_friction_mode.numpy(),
            np.column_stack(
                (self.model.shape_material_mu_torsional.numpy(), self.model.shape_material_mu_rolling.numpy())
            ).astype(np.float32),
        )
        mu_np = self.model.shape_material_mu.numpy()
        mu_static_np = self.model.shape_material_mu_static.numpy()
        restitution = (
            self.model.shape_material_restitution.numpy()
            if self.model.shape_material_restitution is not None
            else np.zeros_like(mu_np)
        )
        combine_mode = _COMBINE_MODES[self.friction_combine_mode]
        modes = getattr(getattr(self.model, "phoenx", None), "restitution_combine_mode", None)
        restitution_modes = modes.numpy() if modes is not None else None
        materials = [
            Material(
                static_friction=float(mu_static_np[i]),
                dynamic_friction=float(mu_np[i]),
                restitution=float(restitution[i]),
                friction_combine_mode=combine_mode,
                restitution_combine_mode=CombineMode.AVERAGE
                if restitution_modes is None
                else int(restitution_modes[i]),
            )
            for i in range(self.model.shape_count)
        ]
        material_data = material_table_from_list(materials, device=self.device)
        shape_material_idx = wp.array(
            np.arange(self.model.shape_count, dtype=np.int32),
            dtype=wp.int32,
            device=self.device,
        )
        self.world.set_materials(material_data, shape_material_idx, has_restitution=bool(np.any(restitution)))

    @staticmethod
    def _body_solver_iterations(model: Model) -> np.ndarray | None:
        """``phoenx:solver_iterations`` in PhoenX body order (slot 0 is the world), or ``None``."""
        requested = getattr(getattr(model, "phoenx", None), "solver_iterations", None)
        if requested is None or int(model.body_count) == 0:
            return None
        return np.concatenate(([0], requested.numpy())).astype(np.int32)

    def _rebuild_direct_contact_response(self) -> None:
        """Rebind general contact mobility after a direct factor rebuild."""
        active_mechanisms = self._direct_contact_active_mechanisms
        direct = self._direct_equality_system
        direct = direct.exact if isinstance(direct, MixedJointSystem) else direct
        if active_mechanisms is None or direct is None or not direct.enabled:
            return
        self._direct_contact_response = DirectContactResponse(
            direct,
            self.world.rigid_contact_max,
            self.world.max_contact_columns,
            active_mechanisms=active_mechanisms,
        )
        self._direct_contact_schedule = DirectContactRunSchedule(
            self._direct_contact_response,
            self.world.max_contact_columns,
            columns_grouped_by_body_pair=self.world._enable_body_pair_grouping,
        )
        self.world._direct_contact_response = self._direct_contact_response
        self.world._direct_contact_schedule = self._direct_contact_schedule
        direct.after_factor_change = self.world._refresh_direct_contact_response

    def _refresh_direct_joint_ownership(self) -> None:
        """Reapply direct-drive and residual-PGS ownership after property edits."""
        direct = self._direct_equality_system
        if direct is None or not direct.enabled:
            return
        joint_idx_to_cid = self._joint_constraints.joint_idx_to_cid.numpy()
        joint_pgs_enabled = self._direct_base_joint_pgs_enabled.copy()
        direct_joints = direct.joint_mask
        if self._joint_solver == "block_pgs":
            # Exact mechanisms of a mixed system leave the sweeps like
            # maximal_direct joints; local blocks always stay.
            direct_joints = direct.exact.joint_mask if isinstance(direct, MixedJointSystem) else None
            if direct_joints is None:
                self.world.set_joint_pgs_ownership(joint_pgs_enabled)
                return
        for joint in np.flatnonzero(direct_joints):
            cid = int(joint_idx_to_cid[joint])
            if cid >= 0 and int(direct.d6_inequality_count[cid]) == 0:
                joint_pgs_enabled[cid] = 0
        self.world.set_joint_pgs_ownership(joint_pgs_enabled)

    def _apply_joint_control(self, control: Control) -> None:
        """Bind direct targets and update experimental projector drives."""
        model = self.model
        target_pos = (
            control.joint_target_q
            if control is not None and control.joint_target_q is not None
            else model.joint_target_q
        )
        target_vel = (
            control.joint_target_qd
            if control is not None and control.joint_target_qd is not None
            else model.joint_target_qd
        )
        if target_pos is None or target_vel is None or model.joint_target_mode is None:
            return  # no per-DOF drive configured
        if self._direct_equality_system is not None:
            self._direct_equality_system.set_control_targets(target_pos, target_vel)
        if not self._uses_maximal_tree_projector or self._joint_constraints.num_drive_columns == 0:
            return
        wp.launch(
            _apply_joint_drive_control_kernel,
            dim=int(self._joint_constraints.num_drive_columns),
            inputs=[
                self._joint_constraints.drive_cid,
                self._joint_constraints.drive_dof_start,
                self._joint_constraints.drive_target_q_index,
                self._joint_constraints.drive_q_at_init,
                model.joint_target_mode,
                model.joint_target_ke,
                model.joint_target_kd,
                model.joint_effort_limit,
                self._joint_gear_array(),
                target_pos,
                target_vel,
                wp.int32(0),  # DRIVE_MODE_OFF
                wp.int32(1),  # DRIVE_MODE_POSITION
                wp.int32(2),  # DRIVE_MODE_VELOCITY
                wp.int32(int(newton.JointTargetMode.POSITION)),
                wp.int32(int(newton.JointTargetMode.VELOCITY)),
                wp.int32(int(newton.JointTargetMode.POSITION_VELOCITY)),
                wp.int32(int(_OFF_DRIVE_MODE)),
                wp.int32(int(_OFF_TARGET)),
                wp.int32(int(_OFF_TARGET_VELOCITY)),
                wp.int32(int(_OFF_STIFFNESS_DRIVE)),
                wp.int32(int(_OFF_DAMPING_DRIVE)),
                wp.int32(int(_OFF_MAX_FORCE_DRIVE)),
                self._constraints,
            ],
            device=self.device,
        )

    def _joint_gear_array(self) -> wp.array[wp.float32]:
        if self.model.joint_gear is not None:
            return self.model.joint_gear
        n = max(1, int(self.model.joint_dof_count))
        if self._default_joint_gear.shape[0] != n:
            self._default_joint_gear = wp.ones(n, dtype=wp.float32, device=self.device)
        return self._default_joint_gear

    def _accumulate_joint_forces(self, state_in: State, control: Control, dt: float) -> None:
        """Fold ``control.joint_f`` into ``state_in.body_f`` (Newton's EFFORT path)."""
        if control is None or control.joint_f is None:
            return
        if not self._has_joint_forces:
            return
        model = self.model
        if model.joint_count == 0:
            return
        wp.launch(
            _apply_joint_forces_kernel,
            dim=int(model.joint_count),
            inputs=[
                state_in.body_q,
                model.body_com,
                model.joint_type,
                model.joint_enabled,
                model.joint_parent,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                model.joint_qd_start,
                model.joint_dof_dim,
                model.joint_axis,
                control.joint_f,
                state_in.body_f,
            ],
            device=self.device,
        )

    def _import_body_state(self, state_in: State, *, consume_fresh: bool = True) -> None:
        """Pull state_in into the PhoenX body container (slot i+1).
        Kinematic bodies go to kinematic_target_*; dynamic/static go direct."""
        n = int(self.model.body_count)
        if n == 0:
            return
        wp.launch(
            _import_body_state_kernel,
            dim=n,
            inputs=[
                state_in.body_q,
                state_in.body_qd,
                state_in.body_f,
                self.model.body_com,
                self.bodies,
                self._body_fresh,
                wp.int32(int(consume_fresh)),
            ],
            device=self.device,
        )

    def _import_particle_state(self, state_in: State, *, force: bool = False) -> None:
        """Pull Newton particle state into PhoenX."""
        if not self._has_particles:
            return
        particles = self.world.particles
        if particles is None:
            return
        if not force and state_in is self._particle_state_imported:
            return
        if state_in.particle_q is None or state_in.particle_qd is None:
            raise ValueError("SolverPhoenX requires particle_q and particle_qd for particle models.")
        wp.copy(particles.position, state_in.particle_q)
        wp.copy(particles.velocity, state_in.particle_qd)
        self._particle_state_imported = state_in

    def _export_particle_state(self, state_out: State) -> None:
        """Push PhoenX particle state to Newton."""
        if not self._has_particles:
            return
        particles = self.world.particles
        if particles is None:
            return
        if state_out.particle_q is None or state_out.particle_qd is None:
            raise ValueError("SolverPhoenX requires particle_q and particle_qd for particle models.")
        wp.copy(state_out.particle_q, particles.position)
        wp.copy(state_out.particle_qd, particles.velocity)

    def _update_local_joint_enabled(self) -> None:
        direct = self._direct_equality_system
        if isinstance(direct, MixedJointSystem):
            direct.blocks.update_enabled()
        elif isinstance(direct, BlockJointSystem):
            direct.update_enabled()

    def collide(self, state: State, contacts: Contacts, dt: float | None = None) -> None:
        """Run the configured Newton collision pipeline.

        Args:
            state: State to detect collisions at.
            contacts: Contact buffer to fill.
            dt: Collision-update horizon [s] forwarded to
                :meth:`~newton.CollisionPipeline.collide`, or ``None``.
        """
        if self._collision_pipeline is None:
            raise RuntimeError("SolverPhoenX.collide() requires a collision pipeline.")
        self.world._wake_pending_joint_edits()
        self._update_local_joint_enabled()
        if self._has_deformable_collision:
            self._import_particle_state(state, force=True)
        self._collision_pipeline.collide(
            state,
            contacts,
            soft_self_contact=self._deformable_self_contact_enabled,
            dt=dt,
        )

    def _snapshot_pre_step_pose(self) -> None:
        """Snapshot pre-step COM-in-world pose for the FD readout."""
        n = int(self.model.body_count)
        if n == 0:
            return
        wp.launch(
            _snapshot_pre_step_pose_kernel,
            dim=n,
            inputs=[self.bodies.position, self.bodies.orientation],
            outputs=[self._fd_pos_prev, self._fd_orient_prev],
            device=self.device,
        )

    def _snapshot_pre_step_velocity(self) -> None:
        """Snapshot pre-step linear + angular velocity for the body_qdd readout.
        Captured after :meth:`_import_body_state` so the FD covers the outer dt."""
        n = int(self.model.body_count)
        if n == 0:
            return
        wp.launch(
            _snapshot_pre_step_velocity_kernel,
            dim=n,
            inputs=[self.bodies.velocity, self.bodies.angular_velocity],
            outputs=[self._qdd_vel_prev, self._qdd_omega_prev],
            device=self.device,
        )

    def _export_body_qdd(self, body_qdd: wp.array, dt: float) -> None:
        """Pack post-step ``body_qdd`` as a finite-difference
        of (post-step - pre-step) velocity over the outer dt. Newton convention:
        ``spatial_top`` is linear acceleration (world frame, includes
        gravity-induced terms), ``spatial_bottom`` is angular acceleration
        (world frame). Matches what :class:`~newton.sensors.SensorIMU` consumes."""
        n = int(self.model.body_count)
        if n == 0:
            return
        inv_dt = 1.0 / float(dt) if dt > 0.0 else 0.0
        wp.launch(
            _export_body_qdd_kernel,
            dim=n,
            inputs=[
                self.bodies.velocity,
                self.bodies.angular_velocity,
                self._qdd_vel_prev,
                self._qdd_omega_prev,
                wp.float32(inv_dt),
            ],
            outputs=[body_qdd],
            device=self.device,
        )

    def _export_body_state(self, state_out: State, dt: float) -> None:
        """Pack PhoenX body state back into state_out.body_q / body_qd, switching
        on ``self._velocity_readout``."""
        n = int(self.model.body_count)
        if n == 0:
            return
        if self._velocity_readout == "finite_difference":
            inv_dt = 1.0 / float(dt) if dt > 0.0 else 0.0
            wp.launch(
                _export_body_state_fd_kernel,
                dim=n,
                inputs=[
                    self.bodies.position,
                    self.bodies.orientation,
                    self.model.body_com,
                    self._fd_pos_prev,
                    self._fd_orient_prev,
                    wp.float32(inv_dt),
                ],
                outputs=[state_out.body_q, state_out.body_qd],
                device=self.device,
            )
        else:
            wp.launch(
                _export_body_state_kernel,
                dim=n,
                inputs=[
                    self.bodies.position,
                    self.bodies.orientation,
                    self.bodies.velocity,
                    self.bodies.angular_velocity,
                    self.model.body_com,
                    self.bodies.island_root,
                    self._sleeping_enabled,
                ],
                outputs=[
                    state_out.body_q,
                    state_out.body_qd,
                ],
                device=self.device,
            )

    def wake_on_external_input(self, state_in: State) -> None:
        """Wake sleeping islands affected by velocity edits, external wrenches,
        changed kinematic contact targets, or staged runtime joints, *before* the host
        calls ``CollisionPipeline.collide(...)``.

        The per-step sleeping pass inside :meth:`step` cannot drive
        broad-phase decisions on the wake frame: by the time it clears
        ``island_root`` for a body that picking just pushed, the
        sleep-aware broad-phase filter has already dropped that body's
        contact pairs and the substep solve sees an empty stack. Call
        sequence on the host side::

            state.body_f.assign(...)  # picking / wrenches
            solver.wake_on_external_input(state)  # propagate wake
            collision_pipeline.collide(state, contacts)  # broad-phase keeps pairs
            solver.step(state, state_out, ...)

        Previous contact edges wake islands when their kinematic support moves,
        even if the next collision pass no longer finds that support.

        Imports ``state_in.body_f`` into PhoenX's force accumulators
        first so the wake pass reads the user-applied wrench rather
        than the post-clear zeroes that :meth:`step` would otherwise
        re-load it from. A no-op when the sleeping pipeline is
        disabled.
        """
        if not self._sleeping_enabled:
            return
        self._update_local_joint_enabled()
        self._import_body_state(state_in, consume_fresh=False)
        self.world.wake_on_external_input()

    def _penetration_free_groups(self) -> np.ndarray:
        """Return the group id per body slot: bodies joined by a joint share one, see ``PhoenXPenetrationFree.set_groups``."""
        groups = getattr(self, "_pf_groups_cache", None)
        if groups is not None:
            return groups
        slots = int(self.world.num_bodies)
        parent = np.arange(max(slots, 1), dtype=np.int32)

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = int(parent[i])
            return i

        joint_parent = self.model.joint_parent.numpy()
        joint_child = self.model.joint_child.numpy()
        for p, c in zip(joint_parent, joint_child, strict=True):
            if p >= 0 and c >= 0:
                a, b = find(int(p) + 1), find(int(c) + 1)
                if a != b:
                    parent[max(a, b)] = min(a, b)
        groups = np.array([find(i) for i in range(max(slots, 1))], dtype=np.int32)
        self._pf_groups_cache = groups
        return groups

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
        state_is_continuation: bool = False,
        state_kinematics_valid: bool = False,
    ) -> None:
        """Advance the simulation state by one time step.

        Args:
            state_in: Input simulation state.
            state_out: Output simulation state.
            control: Joint controls, or ``None`` to use model controls.
            contacts: Active contacts, or ``None``.
            dt: Step duration [s].
            observables: Optional solver observables allocated by :meth:`observables`.
            state_is_continuation: Whether the pose, velocity, and generalized
                arrays in ``state_in`` are the unmodified ``state_out`` from
                the immediately preceding PhoenX step. Reduced-coordinate
                solvers then preserve their authoritative state while still
                importing forces and controls. Defaults to ``False``; use
                ``False`` after changing any kinematic state array.
            state_kinematics_valid: Whether ``state_in.body_q`` and
                ``state_in.body_qd`` already match its generalized state.
                Defaults to ``False``.
        """
        self.validate_observables(observables, contacts)
        if self.solver_scheme == "tgs" and bool(getattr(self, "reuse_partition", False)):
            raise ValueError("solver_scheme='tgs' requires contact ingestion on every outer step")
        contact_f = (
            observables.contact_f
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F)
            else None
        )
        body_qdd = (
            observables.body_qdd
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_QDD)
            else None
        )
        body_parent_f = (
            observables.body_parent_f
            if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_PARENT_F)
            else None
        )
        if control is None:
            # Alias Model per-DOF arrays (no clone). Matches XPBD/Featherstone.
            control = self.model.control(clone_variables=False)

        if self.dynamics is not None:
            self.dynamics._commit()
        self._update_local_joint_enabled()
        self._apply_joint_control(control)
        if self._reduced_articulation is None:
            self._accumulate_joint_forces(state_in, control, dt)
        continue_reduced_state = state_is_continuation and self._reduced_articulation is not None
        if continue_reduced_state:
            wp.launch(
                _import_body_forces_kernel,
                dim=int(self.model.body_count),
                inputs=[state_in.body_f],
                outputs=[self.bodies],
                device=self.device,
            )
        else:
            self._import_body_state(state_in)
        self._import_particle_state(state_in)
        if self._reduced_articulation is not None:
            self._reduced_articulation.import_step(
                state_in,
                control,
                state_is_continuation=continue_reduced_state,
                state_kinematics_valid=state_kinematics_valid,
            )

        if self.world.temporal_iterations:
            # Live joint rows after runtime commits: grasps and seals change which bodies
            # receive forces over the outer step instead of per temporal sweep.
            self.world.update_temporal_jointed_bodies(self.model)
        if self._sleeping_enabled:
            # Read live joint rows after runtime commits, including reused slots.
            self.world._sleeping_forced_awake.zero_()
            if self.model.joint_count:
                commanded = (
                    control is not None and control.joint_target_q is not None and control.joint_target_qd is not None
                )
                empty = wp.empty(0, dtype=wp.float32, device=self.device)
                wp.launch(
                    _phoenx_joint_activity_kernel,
                    dim=self.model.joint_count,
                    inputs=[
                        self.bodies,
                        self.model.joint_enabled,
                        self.model.joint_qd_start,
                        self.model.joint_target_ke,
                        self.model.joint_target_kd,
                        self.model.joint_parent,
                        self.model.joint_child,
                        self.model.joint_q_start,
                        control.joint_target_q if commanded else empty,
                        control.joint_target_qd if commanded else empty,
                        self._sleep_previous_target_q if commanded else empty,
                        self._sleep_previous_target_qd if commanded else empty,
                    ],
                    outputs=[self.world._sleeping_forced_awake],
                    device=self.device,
                )

        # FD readout snapshots the imported (state_in-aligned) pose so the
        # post-step delta covers the full outer dt.
        if self._velocity_readout == "finite_difference":
            self._snapshot_pre_step_pose()

        # body_qdd readout: snapshot pre-step velocity so FD covers the outer dt.
        if body_qdd is not None:
            self._snapshot_pre_step_velocity()
        if body_parent_f is not None and self.model.body_count:
            wp.launch(
                _snapshot_body_momentum_kernel,
                dim=int(self.model.body_count),
                inputs=[self.bodies, self.model.body_mass, self.model.body_inertia],
                outputs=[self._parent_f_momentum],
                device=self.device,
            )

        # When sleeping is enabled, hand the broad-phase per-shape AABB
        # arrays to the world so it can compute body diagonals for the
        # spin-velocity term of the sleep score. ``narrow_phase`` is
        # populated by ``CollisionPipeline.collide(...)`` before stepping.
        # before ``solver.step(...)``.
        shape_aabb_lower = None
        shape_aabb_upper = None
        if self._sleeping_enabled:
            cp = getattr(self.model, "_collision_pipeline", None)
            np_ = getattr(cp, "narrow_phase", None) if cp is not None else None
            shape_aabb_lower = getattr(np_, "shape_aabb_lower", None)
            shape_aabb_upper = getattr(np_, "shape_aabb_upper", None)

        penetration_free = contacts._penetration_free if contacts is not None else None
        self.world.penetration_free_joint_sweeps = self._joint_solver == "block_pgs"
        self.world.set_penetration_free(
            penetration_free, self._penetration_free_groups() if penetration_free is not None else None
        )
        if penetration_free is not None:
            self.world._penetration_free.check_reference(penetration_free, state_in.body_q, self.world.bodies)

        record_forces = contacts is not None and (contact_f is not None or body_parent_f is not None)
        if self.solver_scheme == "tgs":
            self.world._temporal_contact_state.record_wrenches = int(record_forces)
        else:
            # Report each contact's impulse over the whole step, which balances the bodies'
            # momentum; the last substep's alone does not while the bodies accelerate.
            self.world._set_record_contact_impulses(record_forces)
        self.world.step(
            dt=float(dt),
            contacts=contacts if self._shape_body is not None else None,
            shape_body=self._shape_body,
            shape_type=self.model.shape_type,
            shape_aabb_lower=shape_aabb_lower,
            shape_aabb_upper=shape_aabb_upper,
            # Opt-in (set by callers that substep against a fixed contact set,
            # e.g. the Anymal env's collide-once path): reuse the prior step's
            # graph colouring instead of re-colouring an unchanged graph.
            reuse_partition=bool(getattr(self, "reuse_partition", False)),
        )
        self._last_dt = float(dt)

        self._export_body_state(state_out, dt=float(dt))
        if penetration_free is not None:
            self.world._penetration_free.track(penetration_free, state_out.body_q)
        self._export_particle_state(state_out)
        self._particle_state_imported = None
        if body_qdd is not None:
            self._export_body_qdd(body_qdd, dt=float(dt))
        if contact_f is not None:
            self._write_contact_forces(contacts, contact_f)
        if body_parent_f is not None:
            self._write_body_parent_wrenches(contacts, state_in.body_f, body_parent_f, float(dt))
        # Reduced coordinates are authoritative; maximal mode reconstructs them by IK.
        if self._reduced_articulation is not None:
            self._reduced_articulation.export_step(state_out)
        elif state_out.joint_q is not None and state_out.joint_qd is not None and int(self.model.joint_count) > 0:
            newton.eval_ik(self.model, state_out, state_out.joint_q, state_out.joint_qd)

    @staticmethod
    def _read_model_gravity_np(model: Model) -> np.ndarray:
        """Host-side ``model.gravity`` array, defaulting to single-world
        ``[0, 0, -9.81]``. Shared by ``__init__`` (consumed as tuples for
        the PhoenXWorld ctor) and :meth:`notify_model_changed` (consumed
        as a ``wp.array``)."""
        if model.gravity is not None:
            return model.gravity.numpy()
        return np.asarray([[0.0, 0.0, -9.81]], dtype=np.float32)

    @staticmethod
    def _infer_length_scale(gravity: np.ndarray) -> float:
        """Scene length units per metre: the power of ten that relates the gravity magnitude to
        standard gravity, as in scenes authored in metres, centimetres or millimetres.

        Returns 1 without gravity or when the magnitude is no decimal multiple of standard
        gravity, such as another planet's gravity in metres.
        """
        magnitude = float(np.linalg.norm(np.asarray(gravity, dtype=np.float64).reshape(-1, 3), axis=1).max(initial=0.0))
        if magnitude <= 0.0:
            return 1.0
        exponent = math.log10(magnitude / 9.80665)
        decade = round(exponent)
        return 10.0**decade if abs(exponent - decade) < math.log10(1.2) else 1.0

    def _bind_model_gravity(self) -> None:
        """Read gravity from ``model.gravity`` itself, as the reduced paths do.

        :meth:`Model.set_gravity` writes that array in place, so the solve
        and any captured graph see the new value without a reallocation.
        """
        gravity = self.model.gravity
        if gravity is not None:
            self.world.gravity = gravity
        else:
            self.world.gravity = wp.array(self._read_model_gravity_np(self.model), dtype=wp.vec3f, device=self.device)

    def _launch_init_phoenx_bodies(self, model: Model) -> None:
        """Refresh the PhoenX :class:`BodyContainer` from a Newton
        :class:`Model`. Same kernel + inputs/outputs at ``__init__`` and
        :meth:`notify_model_changed`'s body-property refresh path."""
        wp.launch(
            _init_phoenx_body_container_kernel,
            dim=int(model.body_count) + 1,
            inputs=[
                model.body_inv_mass,
                self._phoenx_body_inv_inertia,
                model.body_com,
                model.body_flags,
                model.body_world,
                wp.int32(int(BodyFlags.KINEMATIC)),
            ],
            outputs=[self.bodies],
            device=self.device,
        )

    def _refresh_direct_factor_reuse_eligibility(self) -> None:
        """Recheck factor reuse after direct rows or body motion types change."""
        direct = self._direct_equality_system
        self.world._reuse_exact_relax_factor = direct is not None and _can_reuse_relax_direct_factor(
            direct, self.world, self.model, self.bodies, self.solver_scheme
        )

    def notify_model_changed(self, flags: int) -> None:
        """Refresh state on Model edits. Joint-property changes rebuild the joint constraint
        init arrays from scratch; gravity is reread from ``model.gravity``."""
        if self.solver_scheme == "tgs":
            self._validate_temporal_model_properties()
        joint_props_changed = bool(flags & (int(ModelFlags.JOINT_PROPERTIES) | int(ModelFlags.JOINT_DOF_PROPERTIES)))
        if joint_props_changed:
            self._joint_constraints = build_joint_init_arrays(
                self.model,
                reduced_articulations=self._uses_reduced_joint_ownership,
                reduced_selection=self._reduced_articulation_selection,
                device=self.device,
            )
            self.world._combine_direct_prepare_projection = _can_combine_direct_prepare_projection(
                self._joint_constraints.has_velocity_limits,
                self.world.contact_friction_model,
                self._articulation_mode,
            )
            if self._joint_constraints.num_joint_columns > 0:
                self.world.initialize_joint_constraints(**self._joint_constraints.to_initialize_kwargs())
            if self._direct_equality_system is not None:
                direct = self._direct_equality_system
                contact_direct = direct.exact if isinstance(direct, MixedJointSystem) else direct
                previous_direct_solver = getattr(contact_direct, "solver", None)
                self._direct_equality_system.refresh_joint_properties()
                self._direct_equality_system.bind_constraint_indices(self._joint_constraints.joint_idx_to_cid)
                friction_dof_owned = self._direct_equality_system.direct_friction_dof_mask
                limit_dof_owned = self._direct_equality_system.direct_limit_dof_mask
            else:
                friction_dof_owned = limit_dof_owned = None
            d6_data, d6_inequality_count = build_d6_inequality_data(
                self.model,
                self._joint_constraints.joint_idx_to_cid.numpy(),
                self._joint_friction_model,
                friction_dof_owned=friction_dof_owned,
                limit_dof_owned=limit_dof_owned,
            )
            self.world.constraints.d6 = d6_data
            if self._direct_equality_system is not None:
                self._direct_equality_system.d6_inequality_count = d6_inequality_count
                if previous_direct_solver is not getattr(contact_direct, "solver", None):
                    self._rebuild_direct_contact_response()
                self._refresh_direct_joint_ownership()
        cable_rest_changed = bool(flags & int(ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES))
        if cable_rest_changed and self._direct_equality_system is not None:
            self._direct_equality_system.refresh_cable_rest_state()
        if flags & int(ModelFlags.MODEL_PROPERTIES):
            self._bind_model_gravity()
        # Single body refresh kernel covers both BODY_PROPERTIES and
        # BODY_INERTIAL_PROPERTIES. Maximal-coordinate armature lives in the
        # rebuilt joint rows above and does not mutate body inertia.
        body_refresh_mask = int(ModelFlags.BODY_INERTIAL_PROPERTIES | ModelFlags.BODY_PROPERTIES)
        body_properties_changed = bool(flags & body_refresh_mask)
        uses_maximal_mass = self._articulation_mode == "maximal" or self._uses_maximal_tree_projector
        maximal_joint_properties_changed = joint_props_changed and uses_maximal_mass
        reduced_joint_properties_changed = joint_props_changed and self._reduced_articulation is not None
        uses_legacy_body_armature = self._uses_maximal_tree_projector
        if uses_maximal_mass and (body_properties_changed or joint_props_changed):
            self._phoenx_body_inv_inertia = (
                _build_maximal_motor_body_inv_inertia(self.model)
                if uses_legacy_body_armature
                else self.model.body_inv_inertia
            )
        if body_properties_changed or maximal_joint_properties_changed or reduced_joint_properties_changed:
            if self.model.body_count > 0:
                self._launch_init_phoenx_bodies(self.model)
                if self._reduced_articulation is not None:
                    self._reduced_articulation.system.refresh_inertial_properties()
                    self._reduced_articulation.invalidate_kinematics()
        if reduced_joint_properties_changed and self._reduced_articulation.fused_substep is not None:
            self._reduced_articulation.fused_substep.refresh_joint_parameters()
        if joint_props_changed or body_properties_changed:
            self._refresh_direct_factor_reuse_eligibility()
        if joint_props_changed and self._uses_maximal_tree_projector:
            assert self._maximal_tree_projector_cls is not None
            if not self._maximal_tree_projector_cls.supports_model(self.model):
                raise RuntimeError(
                    "joint topology no longer supports the active maximal tree projector; rebuild SolverPhoenX"
                )
            self._maximal_tree_projector = self._maximal_tree_projector_cls(
                self.model,
                self._constraints,
                self.bodies,
                self._joint_constraints.joint_idx_to_cid,
            )
            self.world._maximal_tree_projector = self._maximal_tree_projector
        if flags & int(ModelFlags.SHAPE_PROPERTIES):
            if self.model.shape_material_mu is not None and self.model.shape_count > 0:
                self._install_shape_materials()

    @property
    def constraint_overflow(self) -> wp.array[wp.bool]:
        """Per-world capacity status, shape ``(world_count + 1,)``, device array of bool.

        Entries ``[0, world_count)`` are the local worlds and the final entry is the
        global world ``-1``, as in :meth:`reset` world masks. An entry is set when a
        step ingested contacts from a collision pass that lost contacts; see the
        class docstring. It stays set until :meth:`reset` clears it, and it can be
        read in device code, including captured graphs, without host
        synchronization.
        """
        return self.world._contact_overflow

    def check_constraint_capacity(self) -> None:
        """Raise if any world lost contacts to a capacity since its last :meth:`reset`.

        Reads :attr:`constraint_overflow` on the host, so call it outside CUDA graph
        capture, for example at an observation boundary.

        Raises:
            RuntimeError: If called during graph capture, or if any entry of
                :attr:`constraint_overflow` is set.
        """
        if self.device.is_capturing:
            raise RuntimeError("check_constraint_capacity() must run outside CUDA graph capture")
        flagged = np.flatnonzero(self.constraint_overflow.numpy())
        if flagged.size:
            world_count = int(self.model.world_count)
            names = ", ".join("global" if int(entry) == world_count else str(int(entry)) for entry in flagged[:16])
            raise RuntimeError(
                f"SolverPhoenX lost contacts to a collision buffer capacity in worlds [{names}]. Discard the "
                "output of the flagged steps and rebuild the collision pipeline and the solver with the larger "
                "capacity that the collision pass's warning names (rigid_contact_max, shape_pairs_max, ...)."
            )

    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: int | None = None,
    ) -> None:
        """Clear the capacity status of the selected worlds in :attr:`constraint_overflow`.

        The simulation state and the solver's warm-start history are not modified.
        The launch needs no host synchronization and can be captured in a CUDA graph.

        Args:
            state: Simulation state; left unchanged.
            world_mask: Optional boolean mask of shape ``(world_count + 1,)``. The
                final entry selects the global world. ``None`` clears every entry.
            flags: Unused.
        """
        del state, flags
        world_mask = self._normalize_reset_world_mask(world_mask)
        if world_mask is None:
            self.constraint_overflow.zero_()
            return
        wp.launch(
            _clear_selected_flags_kernel,
            dim=self.constraint_overflow.shape[0],
            inputs=[world_mask],
            outputs=[self.constraint_overflow],
            device=self.device,
        )

    @property
    def supported_observables(self) -> frozenset[str]:
        """Observable kinds this configuration supports; see the class docstring."""
        if self.solver_scheme == "tgs":
            return self.SUPPORTED_OBSERVABLES - {SolverBase.ObservableKind.BODY_PARENT_F}
        return self.SUPPORTED_OBSERVABLES

    def _write_body_parent_wrenches(
        self, contacts: Contacts | None, body_f: wp.array, out: wp.array[wp.spatial_vector], dt: float
    ) -> None:
        """Write the step-average incoming joint wrenches into ``out`` (see the class docstring)."""
        out.zero_()
        model = self.model
        if not model.body_count or not model.articulation_count or dt <= 0.0:
            return
        wrench = self._parent_f_wrench
        wp.launch(
            _body_unbalanced_wrench_kernel,
            dim=int(model.body_count),
            inputs=[
                self.bodies,
                model.body_mass,
                model.body_inertia,
                self._parent_f_momentum,
                body_f,
                self.world.gravity,
                wp.float32(1.0 / dt),
            ],
            outputs=[wrench],
            device=self.device,
        )
        if (
            contacts is not None
            and self._shape_body is not None
            and contacts.rigid_contact_max > 0
            and self.world._record_contact_impulses
        ):
            scratch = self.world._ingest_scratch
            if scratch is not None and scratch.sort_perm is not None:
                sort_perm, sorted_shape0, has_perm = scratch.sort_perm, scratch.sorted_shape0, 1
            else:
                sort_perm, sorted_shape0, has_perm = self._sort_perm_placeholder, contacts.rigid_contact_shape0, 0
            wp.launch(
                _subtract_body_contact_wrenches_kernel,
                dim=int(contacts.rigid_contact_max),
                inputs=[
                    contacts.rigid_contact_count,
                    wp.int32(contacts.rigid_contact_max),
                    self.world._cid_of_contact_cur,
                    self.world._contact_container,
                    self.world._contact_impulse_sum,
                    self.world._contact_moment_sum,
                    wp.float32(1.0 / dt),
                    sort_perm,
                    wp.int32(has_perm),
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    sorted_shape0,
                    self._shape_body,
                    self.bodies,
                ],
                outputs=[wrench],
                device=self.device,
            )
        wp.launch(
            _gather_body_parent_wrenches_kernel,
            dim=int(model.articulation_count),
            inputs=[
                model.articulation_start,
                model.articulation_end,
                model.joint_parent,
                model.joint_child,
                self.bodies,
                wrench,
            ],
            outputs=[out],
            device=self.device,
        )

    def _write_contact_forces(self, contacts: Contacts | None, force: wp.array) -> None:
        """Write the last step's contact wrenches into ``force`` (see the class docstring)."""
        if contacts is None or self._last_dt <= 0.0 or self._shape_body is None or contacts.rigid_contact_max == 0:
            force.zero_()
            return

        if self.solver_scheme == "tgs":
            temporal = self.world._temporal_contact_state
            force.zero_()
            wp.launch(
                export_contact_wrenches,
                dim=int(contacts.rigid_contact_max),
                inputs=[
                    contacts.rigid_contact_count,
                    self.world._cid_of_contact_cur,
                    temporal,
                    self.bodies,
                    self._shape_body,
                    contacts.rigid_contact_shape0,
                    self.world._ingest_scratch.sorted_shape0,
                    self.world._ingest_scratch.sort_perm,
                    1.0 / self._last_dt,
                ],
                outputs=[force],
                device=self.device,
            )
            return

        cc = self.world._contact_container
        # Body-pair grouping keys cc by sorted_k; sort_perm maps to newton_k.
        scratch = self.world._ingest_scratch
        if scratch is not None and scratch.sort_perm is not None:
            sort_perm = scratch.sort_perm
            sorted_shape0 = scratch.sorted_shape0
            has_perm = wp.int32(1)
        else:
            sort_perm = self._sort_perm_placeholder
            sorted_shape0 = contacts.rigid_contact_shape0
            has_perm = wp.int32(0)
        impulse_sum = self.world._contact_impulse_sum
        moment_sum = self.world._contact_moment_sum
        if self.world._record_contact_impulses:
            idt = 1.0 / self._last_dt
        else:
            impulse_sum = moment_sum = self._empty_impulse_sum
            idt = float(self.world.substeps) / self._last_dt
        force.zero_()
        wp.launch(
            _contact_impulse_to_force_wrapper_kernel,
            dim=int(contacts.rigid_contact_max),
            inputs=[
                contacts.rigid_contact_count,
                self.world._cid_of_contact_cur,
                cc,
                impulse_sum,
                moment_sum,
                wp.int32(self.world._contact_offset),
                self.world._contact_cols,
                wp.float32(idt),
                sort_perm,
                has_perm,
                contacts.rigid_contact_shape0,
                sorted_shape0,
            ],
            outputs=[force],
            device=self.device,
        )

    def step_report(self) -> PhoenXWorld.StepReport:
        """Diagnostic snapshot. Forwards to :meth:`PhoenXWorld.step_report`.
        Triggers D2H copies — not graph-capture safe."""
        return self.world.step_report()
