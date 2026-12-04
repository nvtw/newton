# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""CUDA graph tests for PhoenX reduced-coordinate articulations."""

import inspect
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.featherstone.kernels import transform_spatial_inertia
from newton._src.solvers.phoenx.articulations import reduced as reduced_module
from newton._src.solvers.phoenx.articulations.maximal_contact_gs import (
    refresh_maximal_contact_mobility_kernel,
)
from newton._src.solvers.phoenx.articulations.maximal_contact_response import (
    MaximalContactResponse,
    MaximalContactResponseData,
    maximal_contact_pair_cross_inverse_mass,
    maximal_contact_pair_inverse_mass,
    maximal_contact_point_impulse_velocity,
    maximal_contact_wrench_cross_mobility,
)
from newton._src.solvers.phoenx.articulations.maximal_projector import (
    MaximalTreeProjector,
    MaximalTreeProjectorData,
)
from newton._src.solvers.phoenx.articulations.maximal_projector_general import GeneralMaximalTreeProjector
from newton._src.solvers.phoenx.articulations.reduced import (
    ReducedArticulationSystem,
    _factor_reduced_singledof_warp_kernel,
    _factor_reduced_warp_kernel,
    _pack_transformed_body_inertia,
    _unpack_symmetric_mat66,
)
from newton._src.solvers.phoenx.articulations.reduced_contact import (
    _apply_deferred_impulse,
    _deferred_link_delta_twist,
    flush_deferred_articulation,
)
from newton._src.solvers.phoenx.articulations.reduced_contact_block import (
    _CACHED_PAGE_COUNT,
    _PACKED_GATHER_TILE_WIDTH,
    _POINTS_PER_PAGE,
    _RESPONSE_TILE,
    _RESPONSE_TILES_PER_ARTICULATION,
    _aligned_contact_dof_width,
    _build_generalized_contact_rows_kernel,
    _build_packed_generalized_contact_rows_kernel,
    _gather_reduced_contact_blocks_packed_kernel,
    _get_build_packed_rows_kernel,
    _transpose_generalized_contact_response_kernel,
)
from newton._src.solvers.phoenx.body import BodyContainer, inertia_sym6_unpack_np
from newton._src.solvers.phoenx.constraints.contact_container import contact_tile_rows_numpy
from newton._src.solvers.phoenx.constraints.contact_endpoint import _articulation_pair_wrench_response


@wp.kernel(enable_backward=False)
def _evaluate_maximal_contact_pair_inverse_mass_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    body0: wp.int32,
    point0: wp.vec3f,
    direction0: wp.vec3f,
    body1: wp.int32,
    point1: wp.vec3f,
    direction1: wp.vec3f,
    result: wp.array[wp.float32],
):
    result[0] = maximal_contact_pair_inverse_mass(
        tree,
        response,
        bodies,
        body0,
        point0,
        direction0,
        body1,
        point1,
        direction1,
    )


@wp.kernel(enable_backward=False)
def _evaluate_maximal_contact_pair_cross_inverse_mass_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    body0: wp.int32,
    point0: wp.vec3f,
    direction00: wp.vec3f,
    direction01: wp.vec3f,
    body1: wp.int32,
    point1: wp.vec3f,
    direction10: wp.vec3f,
    direction11: wp.vec3f,
    result: wp.array[wp.float32],
):
    result[0] = maximal_contact_pair_cross_inverse_mass(
        tree,
        response,
        bodies,
        body0,
        point0,
        direction00,
        direction01,
        body1,
        point1,
        direction10,
        direction11,
    )


@wp.kernel(enable_backward=False)
def _compare_maximal_contact_point_impulse_velocity_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    body: wp.int32,
    point_offset: wp.vec3f,
    impulse_offset: wp.vec3f,
    impulse: wp.vec3f,
    result: wp.array[wp.vec3f],
):
    result[0] = maximal_contact_point_impulse_velocity(
        response,
        body,
        point_offset,
        impulse_offset,
        impulse,
    )
    point = bodies.position[body] + point_offset
    impulse_point = bodies.position[body] + impulse_offset
    result[1] = wp.vec3f(
        maximal_contact_wrench_cross_mobility(
            tree, response, bodies, body, point, wp.vec3f(1.0, 0.0, 0.0), body, impulse_point, impulse
        ),
        maximal_contact_wrench_cross_mobility(
            tree, response, bodies, body, point, wp.vec3f(0.0, 1.0, 0.0), body, impulse_point, impulse
        ),
        maximal_contact_wrench_cross_mobility(
            tree, response, bodies, body, point, wp.vec3f(0.0, 0.0, 1.0), body, impulse_point, impulse
        ),
    )


@wp.kernel(enable_backward=False)
def _compare_compact_transformed_inertia_kernel(
    transforms: wp.array[wp.transform],
    masses: wp.array[wp.float32],
    inertias: wp.array[wp.mat33],
    compact: wp.array[wp.spatial_matrix],
    dense: wp.array[wp.spatial_matrix],
):
    index = wp.tid()
    mass = masses[index]
    inertia = inertias[index]
    body_inertia = wp.spatial_matrix(
        mass,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        mass,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        mass,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        inertia[0, 0],
        inertia[0, 1],
        inertia[0, 2],
        0.0,
        0.0,
        0.0,
        inertia[1, 0],
        inertia[1, 1],
        inertia[1, 2],
        0.0,
        0.0,
        0.0,
        inertia[2, 0],
        inertia[2, 1],
        inertia[2, 2],
    )
    transform = transforms[index]
    compact[index] = _unpack_symmetric_mat66(_pack_transformed_body_inertia(transform, mass, inertia))
    dense[index] = transform_spatial_inertia(transform, body_inertia)


def _make_mixed_tree_builder():
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    root = builder.add_link(mass=2.0)
    slider = builder.add_link(mass=1.5)
    ball = builder.add_link(mass=1.0)
    builder.add_shape_box(root, hx=0.25, hy=0.15, hz=0.1)
    builder.add_shape_box(slider, hx=0.2, hy=0.12, hz=0.1)
    builder.add_shape_box(ball, hx=0.15, hy=0.1, hz=0.08)
    root_joint = builder.add_joint_revolute(
        parent=-1,
        child=root,
        axis=newton.Axis.Z,
        child_xform=wp.transform(wp.vec3(-0.3, 0.0, 0.0), wp.quat_identity()),
    )
    slider_joint = builder.add_joint_prismatic(
        parent=root,
        child=slider,
        axis=newton.Axis.X,
        parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
    )
    ball_joint = builder.add_joint_ball(
        parent=slider,
        child=ball,
        parent_xform=wp.transform(wp.vec3(0.4, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([root_joint, slider_joint, ball_joint])
    return builder


def _make_mixed_tree(device):
    return _make_mixed_tree_builder().finalize(device=device)


def _make_branched_tree(device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.2), up_axis=newton.Axis.Z)
    root = builder.add_link(mass=3.0)
    left = builder.add_link(mass=1.5)
    left_tip = builder.add_link(mass=0.8)
    right = builder.add_link(mass=1.2)
    right_tip = builder.add_link(mass=0.6)
    for body, half_extent in (
        (root, 0.24),
        (left, 0.18),
        (left_tip, 0.12),
        (right, 0.16),
        (right_tip, 0.1),
    ):
        builder.add_shape_box(body, hx=half_extent, hy=0.08, hz=0.06)

    root_joint = builder.add_joint_revolute(parent=-1, child=root, axis=newton.Axis.Z)
    left_joint = builder.add_joint_revolute(
        parent=root,
        child=left,
        axis=newton.Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.3, 0.15, 0.0), wp.quat_identity()),
    )
    left_tip_joint = builder.add_joint_ball(
        parent=left,
        child=left_tip,
        parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
    )
    right_joint = builder.add_joint_prismatic(
        parent=root,
        child=right,
        axis=newton.Axis.X,
        parent_xform=wp.transform(wp.vec3(-0.25, -0.15, 0.0), wp.quat_identity()),
    )
    right_tip_joint = builder.add_joint_revolute(
        parent=right,
        child=right_tip,
        axis=newton.Axis.X,
        parent_xform=wp.transform(wp.vec3(-0.25, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([root_joint, left_joint, left_tip_joint, right_joint, right_tip_joint])
    return builder.finalize(device=device)


def _make_wide_tree(device, child_count):
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, collision_group=0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.2), up_axis=newton.Axis.Z)
    root = builder.add_link()
    builder.add_shape_box(root, hx=0.12, hy=0.1, hz=0.08, cfg=cfg)
    joints = [builder.add_joint_revolute(parent=-1, child=root, axis=newton.Axis.Z)]
    for child_index in range(child_count):
        child = builder.add_link()
        builder.add_shape_box(child, hx=0.08, hy=0.04, hz=0.04, cfg=cfg)
        angle = 2.0 * np.pi * child_index / child_count
        joints.append(
            builder.add_joint_revolute(
                parent=root,
                child=child,
                axis=newton.Axis.Y,
                parent_xform=wp.transform(
                    wp.vec3(0.2 * np.cos(angle), 0.2 * np.sin(angle), 0.0),
                    wp.quat_identity(),
                ),
            )
        )
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _make_four_bar_builder():
    crank_length = 0.5
    coupler_length = 1.0
    angle = np.pi / 3.0
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    crank = builder.add_link()
    coupler = builder.add_link()
    rocker = builder.add_link()
    builder.add_shape_box(crank, hx=0.5 * crank_length, hy=0.03, hz=0.03, cfg=cfg)
    builder.add_shape_box(coupler, hx=0.5 * coupler_length, hy=0.03, hz=0.03, cfg=cfg)
    builder.add_shape_box(rocker, hx=0.5 * crank_length, hy=0.03, hz=0.03, cfg=cfg)
    joint0 = builder.add_joint_revolute(
        parent=-1,
        child=crank,
        axis=newton.Axis.Z,
        child_xform=wp.transform(wp.vec3(-0.5 * crank_length, 0.0, 0.0), wp.quat_identity()),
    )
    joint1 = builder.add_joint_revolute(
        parent=crank,
        child=coupler,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.5 * crank_length, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.5 * coupler_length, 0.0, 0.0), wp.quat_identity()),
    )
    joint2 = builder.add_joint_revolute(
        parent=coupler,
        child=rocker,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.5 * coupler_length, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.5 * crank_length, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([joint0, joint1, joint2])
    loop_joint = builder.add_joint_revolute(
        parent=-1,
        child=rocker,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(coupler_length, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.5 * crank_length, 0.0, 0.0), wp.quat_identity()),
    )
    builder.joint_articulation[loop_joint] = -1
    builder.joint_q[joint0] = angle
    builder.joint_q[joint1] = -angle
    builder.joint_q[joint2] = angle
    return builder, loop_joint


def _make_four_bar_loop(device):
    builder, loop_joint = _make_four_bar_builder()
    return builder.finalize(device=device), loop_joint


def _make_contact_four_bar_loop(device):
    builder, loop_joint = _make_four_bar_builder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(collision_group=-1, mu=0.6, restitution=0.0))
    return builder.finalize(device=device), loop_joint


def _make_four_bar_fleet(device, world_count):
    blueprint, _loop_joint = _make_four_bar_builder()
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    builder.replicate(blueprint, world_count=world_count)
    model = builder.finalize(device=device)
    loop_joints = np.flatnonzero(model.joint_articulation.numpy() < 0)
    return model, loop_joints


def _make_four_bar_clusters(device, *, worlds, articulations_per_world, loop_copies=1):
    blueprint, loop_joint = _make_four_bar_builder()
    for _copy in range(1, loop_copies):
        duplicate = blueprint.add_joint_revolute(
            parent=blueprint.joint_parent[loop_joint],
            child=blueprint.joint_child[loop_joint],
            axis=newton.Axis.Z,
            parent_xform=blueprint.joint_X_p[loop_joint],
            child_xform=blueprint.joint_X_c[loop_joint],
        )
        blueprint.joint_articulation[duplicate] = -1
    cluster = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    for articulation in range(articulations_per_world):
        cluster.add_builder(
            blueprint,
            xform=wp.transform(wp.vec3(0.0, 2.0 * articulation, 0.0), wp.quat_identity()),
        )
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    if worlds == 1:
        builder.add_builder(cluster)
    else:
        builder.replicate(cluster, world_count=worlds)
    model = builder.finalize(device=device)
    loop_joints = np.flatnonzero(model.joint_articulation.numpy() < 0)
    return model, loop_joints


def _make_d6_universal_tree(device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    body = builder.add_link(mass=1.0, inertia=((0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    locked = 1.0, -1.0
    linear_axes = [
        newton.ModelBuilder.JointDofConfig(axis=axis, limit_lower=locked[0], limit_upper=locked[1])
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    angular_axes = [
        newton.ModelBuilder.JointDofConfig(axis=(1.0, 0.0, 0.0), limit_lower=-1.0e6, limit_upper=1.0e6),
        newton.ModelBuilder.JointDofConfig(axis=(0.0, 1.0, 0.0), limit_lower=-1.0e6, limit_upper=1.0e6),
        newton.ModelBuilder.JointDofConfig(
            axis=(0.0, 0.0, 1.0),
            limit_lower=locked[0],
            limit_upper=locked[1],
        ),
    ]
    joint = builder.add_joint_d6(parent=-1, child=body, linear_axes=linear_axes, angular_axes=angular_axes)
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _make_cylindrical_d6_tree(device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    body = builder.add_link(mass=1.0)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_d6(
        parent=-1,
        child=body,
        linear_axes=[newton.ModelBuilder.JointDofConfig(axis=(1.0, 0.0, 0.0), limit_lower=-1.0e6, limit_upper=1.0e6)],
        angular_axes=[newton.ModelBuilder.JointDofConfig(axis=(1.0, 0.0, 0.0), limit_lower=-1.0e6, limit_upper=1.0e6)],
    )
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _make_floating_mixed_tree(device):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    root = builder.add_link(mass=2.0)
    slider = builder.add_link(mass=1.4)
    ball = builder.add_link(mass=0.9)
    fixed = builder.add_link(mass=0.7)
    for body, half_extent in ((root, 0.22), (slider, 0.17), (ball, 0.13), (fixed, 0.11)):
        builder.add_shape_box(body, hx=half_extent, hy=0.08, hz=0.06)

    free_joint = builder.add_joint_free(parent=-1, child=root)
    slider_joint = builder.add_joint_prismatic(
        parent=root,
        child=slider,
        axis=newton.Axis.X,
        parent_xform=wp.transform(wp.vec3(0.35, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.17, 0.0, 0.0), wp.quat_identity()),
    )
    ball_joint = builder.add_joint_ball(
        parent=slider,
        child=ball,
        parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.13, 0.0, 0.0), wp.quat_identity()),
    )
    fixed_joint = builder.add_joint_fixed(
        parent=root,
        child=fixed,
        parent_xform=wp.transform(wp.vec3(-0.3, 0.1, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.11, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([free_joint, slider_joint, ball_joint, fixed_joint])
    return builder.finalize(device=device)


def _make_floating_tree_builder():
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    root = builder.add_link(mass=2.0)
    child = builder.add_link(mass=1.0)
    builder.add_shape_box(root, hx=0.25, hy=0.15, hz=0.1)
    builder.add_shape_box(child, hx=0.2, hy=0.1, hz=0.08)
    free_joint = builder.add_joint_free(parent=-1, child=root)
    hinge_joint = builder.add_joint_revolute(
        parent=root,
        child=child,
        axis=newton.Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([free_joint, hinge_joint])
    return builder


def _make_floating_tree(device):
    return _make_floating_tree_builder().finalize(device=device)


def _make_undeclared_floating_tree(device, *, declare_root_only=False):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    root = builder.add_link(mass=2.0)
    child = builder.add_link(mass=1.0)
    builder.add_shape_box(root, hx=0.25, hy=0.15, hz=0.1)
    builder.add_shape_box(child, hx=0.2, hy=0.1, hz=0.08)
    free_joint = builder.add_joint_free(parent=-1, child=root)
    hinge_joint = builder.add_joint_revolute(
        parent=root,
        child=child,
        axis=newton.Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([free_joint, hinge_joint])
    model = builder.finalize(device=device)
    if declare_root_only:
        model.joint_articulation.assign(np.asarray([0, -1], dtype=np.int32))
    else:
        model.articulation_count = 0
        model.articulation_start = None
        model.articulation_end = None
        model.joint_articulation = None
    return model, (free_joint, hinge_joint)


def _make_driven_floating_tree(device):
    """Free-root two-hinge chain with position drives on both hinges."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    root = builder.add_link(mass=2.0)
    mid = builder.add_link(mass=1.0)
    tip = builder.add_link(mass=0.5)
    builder.add_shape_box(root, hx=0.25, hy=0.12, hz=0.1)
    builder.add_shape_box(mid, hx=0.2, hy=0.1, hz=0.08)
    builder.add_shape_box(tip, hx=0.15, hy=0.08, hz=0.06)
    free_joint = builder.add_joint_free(parent=-1, child=root)
    hinge_a = builder.add_joint_revolute(
        parent=root,
        child=mid,
        axis=newton.Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.35, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.25, 0.0, 0.0), wp.quat_identity()),
        target_ke=200.0,
        target_kd=6.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    hinge_b = builder.add_joint_revolute(
        parent=mid,
        child=tip,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.25, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.18, 0.0, 0.0), wp.quat_identity()),
        target_ke=140.0,
        target_kd=4.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    builder.add_articulation([free_joint, hinge_a, hinge_b])
    return builder.finalize(device=device), (hinge_a, hinge_b)


def _make_translated_floating_pair(device, translation=4096.0):
    blueprint = _make_floating_tree_builder()
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    builder.add_builder(blueprint)
    builder.add_builder(
        blueprint,
        xform=wp.transform(wp.vec3(translation, -0.5 * translation, 0.25 * translation), wp.quat_identity()),
    )
    return builder.finalize(device=device)


def _make_contact_floating_tree_cluster(device, *, worlds=1, articulations_per_world=2, articulation_spacing=1.5):
    blueprint = _make_floating_tree_builder()
    cluster = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    for articulation in range(articulations_per_world):
        cluster.add_builder(
            blueprint,
            xform=wp.transform(
                wp.vec3(articulation_spacing * articulation, 0.0, 0.08),
                wp.quat_identity(),
            ),
        )
    cluster.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(collision_group=-1, mu=0.7, restitution=0.0))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    if worlds == 1:
        builder.add_builder(cluster)
    else:
        builder.replicate(cluster, world_count=worlds)
    return builder.finalize(device=device)


def _make_descendant_free_distance(device, joint_type, *, parent_kinematic=True):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    base = builder.add_link(is_kinematic=parent_kinematic, mass=1.0)
    child = builder.add_link(mass=1.0)
    builder.add_shape_sphere(base, radius=0.1)
    builder.add_shape_sphere(child, radius=0.1)
    builder.body_com[child] = wp.vec3(0.25, 0.11, -0.17)
    root_rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, -0.2, 1.0)), 0.55)
    if parent_kinematic:
        root = builder.add_joint_fixed(
            parent=-1,
            child=base,
            parent_xform=wp.transform(wp.vec3(0.2, -0.1, 0.3), root_rotation),
        )
    else:
        root = builder.add_joint_revolute(
            parent=-1,
            child=base,
            axis=newton.Axis.Z,
            parent_xform=wp.transform(wp.vec3(0.2, -0.1, 0.3), root_rotation),
        )
    parent_xform = wp.transform(
        wp.vec3(0.7, -0.2, 0.4),
        wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.2, 1.0, -0.3)), 0.7),
    )
    child_xform = wp.transform(
        wp.vec3(0.15, -0.05, 0.2),
        wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, -0.2, 0.4)), -0.9),
    )
    if joint_type == newton.JointType.FREE:
        descendant = builder.add_joint_free(
            parent=base,
            child=child,
            parent_xform=parent_xform,
            child_xform=child_xform,
        )
    else:
        descendant = builder.add_joint_distance(
            parent=base,
            child=child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            min_distance=-1.0,
            max_distance=-1.0,
        )
    builder.add_articulation([root, descendant])
    return builder.finalize(device=device), base, child, root, descendant


def _make_floating_triangle_loop(device):
    length = 1.0
    angle = 2.0 * np.pi / 3.0
    cfg = newton.ModelBuilder.ShapeConfig(density=200.0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    body0 = builder.add_link()
    body1 = builder.add_link()
    body2 = builder.add_link()
    for body in (body0, body1, body2):
        builder.add_shape_box(body, hx=0.5 * length, hy=0.03, hz=0.03, cfg=cfg)
    joint0 = builder.add_joint_free(parent=-1, child=body0)
    joint1 = builder.add_joint_revolute(
        parent=body0,
        child=body1,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.5 * length, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.5 * length, 0.0, 0.0), wp.quat_identity()),
    )
    joint2 = builder.add_joint_revolute(
        parent=body1,
        child=body2,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.5 * length, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.5 * length, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([joint0, joint1, joint2])
    loop_joint = builder.add_joint_ball(
        parent=body0,
        child=body2,
        parent_xform=wp.transform(wp.vec3(-0.5 * length, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.5 * length, 0.0, 0.0), wp.quat_identity()),
    )
    builder.joint_articulation[loop_joint] = -1
    builder.joint_q[:3] = [0.5 * length, 0.0, 0.0]
    builder.joint_q[3:7] = [0.0, 0.0, 0.0, 1.0]
    builder.joint_q[7] = angle
    builder.joint_q[8] = angle
    return builder.finalize(device=device), loop_joint


def _make_free_body_loop_builder(joint_type):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    body = builder.add_link()
    builder.add_shape_box(body, hx=0.2, hy=0.15, hz=0.1)
    tree_joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([tree_joint])
    if joint_type == newton.JointType.BALL:
        loop_joint = builder.add_joint_ball(parent=-1, child=body)
    elif joint_type == newton.JointType.PRISMATIC:
        loop_joint = builder.add_joint_prismatic(parent=-1, child=body, axis=newton.Axis.X)
    else:
        loop_joint = builder.add_joint_fixed(parent=-1, child=body)
    builder.joint_articulation[loop_joint] = -1
    return builder


def _make_free_body_loop(device, joint_type):
    return _make_free_body_loop_builder(joint_type).finalize(device=device)


def _make_free_body_loop_cluster(device, joint_type, articulation_count):
    blueprint = _make_free_body_loop_builder(joint_type)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    for articulation in range(articulation_count):
        builder.add_builder(
            blueprint,
            xform=wp.transform(wp.vec3(0.0, float(articulation), 0.0), wp.quat_identity()),
        )
    return builder.finalize(device=device)


def _make_contact_momentum_model(device, *, with_cloth=False, cloth_contact=False):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    root = builder.add_link(mass=1.0)
    child = builder.add_link(mass=0.5)
    collider = builder.add_link(mass=1.0)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, restitution=0.0)
    builder.add_shape_sphere(root, radius=0.2, cfg=shape_cfg)
    builder.add_shape_sphere(collider, radius=0.2, cfg=shape_cfg)
    free_joint = builder.add_joint_free(parent=-1, child=root)
    hinge_joint = builder.add_joint_revolute(
        parent=root,
        child=child,
        axis=newton.Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
    )
    builder.add_articulation([free_joint, hinge_joint])
    if with_cloth:
        cloth_position = wp.vec3(-0.3, -0.1, 0.19) if cloth_contact else wp.vec3(10.0, 0.0, 0.0)
        builder.add_cloth_grid(
            pos=cloth_position,
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=1,
            dim_y=1,
            cell_x=0.2,
            cell_y=0.2,
            mass=0.05,
            fix_left=True,
            tri_ke=1.0e3,
            tri_ka=1.0e3,
            particle_radius=0.01,
        )
    return builder.finalize(device=device), collider


def _make_dense_articulation_contact_chain(device, articulation_count=48):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, restitution=0.0)
    for index in range(articulation_count):
        body = builder.add_link(mass=1.0)
        builder.add_shape_sphere(body, radius=0.21, cfg=shape_cfg)
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        builder.joint_q[-7:] = [0.40 * index, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    return builder.finalize(device=device)


def _make_high_degree_articulation_star(device, satellite_count=72):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    shape_cfg = newton.ModelBuilder.ShapeConfig(density=1.0, mu=0.0, restitution=0.0)
    center = builder.add_link(mass=2.0)
    builder.add_shape_sphere(center, radius=1.0, cfg=shape_cfg)
    center_joint = builder.add_joint_free(parent=-1, child=center)
    builder.add_articulation([center_joint])
    builder.joint_q[-7:] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    for index in range(satellite_count):
        angle = 2.0 * np.pi * float(index) / float(satellite_count)
        position = 1.039 * np.array([np.cos(angle), np.sin(angle), 0.0], dtype=np.float32)
        body = builder.add_link(mass=0.1)
        builder.add_shape_sphere(body, radius=0.04, cfg=shape_cfg)
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        builder.joint_q[-7:] = [*position, 0.0, 0.0, 0.0, 1.0]
    return builder.finalize(device=device)


def _make_large_contact_articulation(device, ball_joint_count=20):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, restitution=0.0)
    root = builder.add_link(mass=2.0)
    builder.add_shape_sphere(root, radius=0.2, cfg=shape_cfg)
    joints = [builder.add_joint_free(parent=-1, child=root)]
    parent = root
    for _ in range(ball_joint_count):
        child = builder.add_link(mass=0.2)
        builder.add_shape_sphere(child, radius=0.04, cfg=shape_cfg)
        joints.append(
            builder.add_joint_ball(
                parent=parent,
                child=child,
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
            )
        )
        parent = child
    builder.add_articulation(joints)
    builder.joint_q[:3] = [0.0, 0.0, 0.19]
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(collision_group=-1))
    return builder.finalize(device=device)


def _make_contact_overflow_model(device, contact_count=_POINTS_PER_PAGE + 8):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    body = builder.add_link(mass=2.0)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.6, restitution=0.0)
    width = 6
    for index in range(contact_count):
        x = 0.12 * float(index % width)
        y = 0.12 * float(index // width)
        builder.add_shape_sphere(
            body,
            radius=0.055,
            xform=wp.transform(wp.vec3(x, y, 0.0), wp.quat_identity()),
            cfg=shape_cfg,
        )
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    builder.joint_q[-7:] = [-0.3, -0.18, 0.05, 0.0, 0.0, 0.0, 1.0]
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(collision_group=-1))
    return builder.finalize(device=device)


def _make_grounded_articulation_cluster(device, *, worlds=3, articulations_per_world=2):
    cluster = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    for articulation in range(articulations_per_world):
        body = cluster.add_link(mass=1.0)
        shape_cfg = newton.ModelBuilder.ShapeConfig(
            mu=0.0,
            restitution=0.0,
            collision_group=articulation + 1,
        )
        cluster.add_shape_sphere(body, radius=0.2, cfg=shape_cfg)
        joint = cluster.add_joint_free(parent=-1, child=body)
        cluster.add_articulation([joint])
        cluster.joint_q[-7:] = [float(articulation), 0.0, 0.19, 0.0, 0.0, 0.0, 1.0]
    cluster.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(collision_group=-1))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    builder.replicate(cluster, world_count=worlds)
    return builder.finalize(device=device)


def _make_mixed_reduced_maximal_ground_model(device, *, worlds=1, interacting=False):
    blueprint = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, restitution=0.0)
    reduced_x = -0.19 if interacting else -1.0
    maximal_x = 0.19 if interacting else 1.0
    reduced_body = blueprint.add_link(mass=1.0)
    maximal_body = blueprint.add_link(
        xform=wp.transform(wp.vec3(maximal_x, 0.0, 0.19), wp.quat_identity()),
        mass=1.0,
    )
    blueprint.add_shape_sphere(reduced_body, radius=0.2, cfg=shape_cfg)
    blueprint.add_shape_sphere(maximal_body, radius=0.2, cfg=shape_cfg)
    free_joint = blueprint.add_joint_free(parent=-1, child=reduced_body)
    blueprint.add_articulation([free_joint])
    blueprint.joint_q[-7:] = [reduced_x, 0.0, 0.19, 0.0, 0.0, 0.0, 1.0]
    blueprint.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.0, restitution=0.0, collision_group=-1))
    if worlds == 1:
        return blueprint.finalize(device=device)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    builder.replicate(blueprint, world_count=worlds)
    return builder.finalize(device=device)


def _make_self_contact_model(device, worlds=1):
    blueprint = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    root = blueprint.add_link(mass=2.0)
    middle = blueprint.add_link(mass=1.0)
    tip = blueprint.add_link(mass=1.5)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, restitution=0.0)
    blueprint.add_shape_sphere(root, radius=0.2, cfg=shape_cfg)
    # Offset the tip sphere so the joints can move along the contact normal.
    # A collinear layout leaves the row singular and its impulse rounding noise.
    blueprint.add_shape_sphere(
        tip, xform=wp.transform(wp.vec3(0.0, 0.1, 0.0), wp.quat_identity()), radius=0.2, cfg=shape_cfg
    )
    free_joint = blueprint.add_joint_free(parent=-1, child=root)
    middle_joint = blueprint.add_joint_revolute(
        parent=root,
        child=middle,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
    )
    tip_joint = blueprint.add_joint_revolute(
        parent=middle,
        child=tip,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
    )
    blueprint.add_articulation([free_joint, middle_joint, tip_joint])
    if worlds == 1:
        return blueprint.finalize(device=device)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    builder.replicate(blueprint, world_count=worlds)
    return builder.finalize(device=device)


@wp.kernel
def _apply_internal_wrench_pair(
    bodies: BodyContainer,
    body_slot0: wp.int32,
    body_slot1: wp.int32,
    torque: wp.vec3,
):
    _articulation_pair_wrench_response(
        bodies,
        body_slot0,
        wp.spatial_vector(wp.vec3(0.0), torque),
        body_slot1,
        wp.spatial_vector(wp.vec3(0.0), -torque),
        wp.bool(True),
    )


@wp.kernel
def _compare_cached_impulse_response(
    bodies: BodyContainer,
    body_slot: wp.int32,
    wrench: wp.spatial_vector,
    result: wp.array[wp.float32],
    response_result: wp.array[wp.spatial_vector],
    result_index: wp.int32,
):
    exact = _articulation_pair_wrench_response(
        bodies,
        body_slot,
        wrench,
        wp.int32(-1),
        wp.spatial_vector(),
        wp.bool(False),
    )
    body = body_slot - wp.int32(1)
    response = wp.spatial_vector()
    for column in range(6):
        response += bodies.reduced.impulse_response[body, column] * wrench[column]
    result[result_index] = exact
    result[result_index + wp.int32(1)] = wp.dot(wrench, response)
    response_result[result_index] = bodies.reduced.body_acceleration[body]
    response_result[result_index + wp.int32(1)] = response


@wp.kernel
def _compare_deferred_contact_response(
    bodies: BodyContainer,
    body_slot: wp.int32,
    point: wp.vec3,
    impulse_on_static: wp.vec3,
    exact_twist: wp.array[wp.spatial_vector],
    deferred_twist: wp.array[wp.spatial_vector],
    exact_qd: wp.array[wp.float32],
):
    link = body_slot - wp.int32(1)
    _articulation_pair_wrench_response(
        bodies,
        body_slot,
        wp.spatial_vector(-impulse_on_static, wp.cross(point, -impulse_on_static)),
        wp.int32(-1),
        wp.spatial_vector(),
        wp.bool(False),
    )
    exact_twist[0] = bodies.reduced.body_acceleration[link]
    articulation = bodies.reduced.body_articulation[body_slot]
    start = bodies.reduced.articulation_start[articulation]
    end = bodies.reduced.articulation_end[articulation]
    dof_start = bodies.reduced.joint_qd_start[start]
    dof_end = bodies.reduced.joint_qd_start[end]
    for dof in range(dof_start, dof_end):
        exact_qd[dof] = bodies.reduced.generalized_response[dof]

    _apply_deferred_impulse(
        bodies,
        body_slot,
        point,
        wp.int32(0),
        point,
        impulse_on_static,
    )
    deferred_twist[0] = _deferred_link_delta_twist(bodies, body_slot)
    flush_deferred_articulation(bodies, articulation)


@wp.kernel
def _compare_generalized_contact_row(
    bodies: BodyContainer,
    body_slot: wp.int32,
    wrench: wp.spatial_vector,
    jacobian: wp.array3d[wp.float32],
    probe: wp.array[wp.float32],
    exact_response: wp.array[wp.float32],
    virtual_work: wp.array[wp.float32],
):
    _articulation_pair_wrench_response(
        bodies,
        body_slot,
        wrench,
        wp.int32(-1),
        wp.spatial_vector(),
        wp.bool(False),
    )
    articulation = bodies.reduced.body_articulation[body_slot]
    start = bodies.reduced.articulation_start[articulation]
    end = bodies.reduced.articulation_end[articulation]
    dof_start = bodies.reduced.joint_qd_start[start]
    dof_end = bodies.reduced.joint_qd_start[end]
    for dof in range(dof_start, dof_end):
        exact_response[dof - dof_start] = bodies.reduced.generalized_response[dof]

    body = body_slot - wp.int32(1)
    twist = wp.spatial_vector()
    path_start = bodies.reduced.body_path_start[body]
    path_end = bodies.reduced.body_path_start[body + wp.int32(1)]
    for path_index in range(path_start, path_end):
        joint = bodies.reduced.body_path_joint[path_index]
        for dof in range(
            bodies.reduced.joint_qd_start[joint],
            bodies.reduced.joint_qd_start[joint + wp.int32(1)],
        ):
            twist += bodies.reduced.joint_s[dof] * probe[dof - dof_start]
    jacobian_work = wp.float32(0.0)
    for local_dof in range(dof_end - dof_start):
        jacobian_work += jacobian[articulation, 0, local_dof] * probe[local_dof]
    virtual_work[0] = wp.dot(wrench, twist)
    virtual_work[1] = jacobian_work


@wp.kernel
def _compute_body_momentum(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[wp.float32],
    body_inertia: wp.array[wp.mat33],
    momentum: wp.array[wp.spatial_vector],
):
    body = wp.tid()
    transform = body_q[body]
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(transform))
    position_com = wp.transform_point(transform, body_com[body])
    twist = body_qd[body]
    linear = body_mass[body] * wp.spatial_top(twist)
    inertia_world = rotation * body_inertia[body] * wp.transpose(rotation)
    angular = inertia_world * wp.spatial_bottom(twist) + wp.cross(position_com, linear)
    momentum[body] = wp.spatial_vector(linear, angular)


@wp.kernel
def _compute_body_kinetic_energy(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_mass: wp.array[wp.float32],
    body_inertia: wp.array[wp.mat33],
    energy: wp.array[wp.float32],
):
    body = wp.tid()
    rotation = wp.transform_get_rotation(body_q[body])
    twist = body_qd[body]
    velocity = wp.spatial_top(twist)
    omega_body = wp.quat_rotate_inv(rotation, wp.spatial_bottom(twist))
    energy[body] = wp.float32(0.5) * (
        body_mass[body] * wp.dot(velocity, velocity) + wp.dot(omega_body, body_inertia[body] * omega_body)
    )


def _body_momenta(model, state):
    momentum = wp.empty(model.body_count, dtype=wp.spatial_vector, device=model.device)
    wp.launch(
        _compute_body_momentum,
        dim=model.body_count,
        inputs=[state.body_q, state.body_qd, model.body_com, model.body_mass, model.body_inertia],
        outputs=[momentum],
        device=model.device,
    )
    return momentum.numpy().astype(np.float64)


def _total_momentum(model, state):
    return np.sum(_body_momenta(model, state), axis=0, dtype=np.float64)


def _kinetic_energy(model, state):
    energy = wp.empty(model.body_count, dtype=wp.float32, device=model.device)
    wp.launch(
        _compute_body_kinetic_energy,
        dim=model.body_count,
        inputs=[state.body_q, state.body_qd, model.body_mass, model.body_inertia],
        outputs=[energy],
        device=model.device,
    )
    return float(np.sum(energy.numpy(), dtype=np.float64))


def _loop_closure_error(model, state, loop_joint):
    body = int(model.joint_child.numpy()[loop_joint])
    body_transform = wp.transform(*state.body_q.numpy()[body])
    child_anchor_local = model.joint_X_c.numpy()[loop_joint, :3]
    child_anchor = np.asarray(wp.transform_point(body_transform, wp.vec3(*child_anchor_local)))
    parent = int(model.joint_parent.numpy()[loop_joint])
    parent_anchor_local = model.joint_X_p.numpy()[loop_joint, :3]
    if parent < 0:
        parent_anchor = parent_anchor_local
    else:
        parent_transform = wp.transform(*state.body_q.numpy()[parent])
        parent_anchor = np.asarray(wp.transform_point(parent_transform, wp.vec3(*parent_anchor_local)))
    return float(np.linalg.norm(child_anchor - parent_anchor))


class TestReducedArticulation(unittest.TestCase):
    def test_production_path_omits_dead_factor_advance_fusion(self) -> None:
        """Keep abandoned reduced-coordinate fusion outside production PhoenX."""
        factory = reduced_module._make_advance_reduced_articulations_warp_kernel
        self.assertNotIn("fuse_factor", inspect.signature(factory).parameters)
        self.assertNotIn("factor_and_advance", inspect.getsource(reduced_module))

    def test_implicit_pd_drive_and_armature_match_analytical_step(self) -> None:
        """Match every reduced drive mode over five implicit substeps."""
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        inertia = 2.0
        armature = 0.7
        stiffness = 40.0
        drive_damping = 3.0
        passive_damping = 0.6
        q0 = 0.2
        qd0 = -0.4
        target_q = 0.7
        target_qd = 0.15
        dt = 0.01
        substeps = 5

        for target_mode in (
            newton.JointTargetMode.NONE,
            newton.JointTargetMode.POSITION,
            newton.JointTargetMode.VELOCITY,
            newton.JointTargetMode.POSITION_VELOCITY,
        ):
            with self.subTest(target_mode=target_mode):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
                body = builder.add_link(
                    mass=1.0,
                    inertia=((inertia, 0.0, 0.0), (0.0, inertia, 0.0), (0.0, 0.0, inertia)),
                )
                joint = builder.add_joint_revolute(
                    parent=-1,
                    child=body,
                    axis=newton.Axis.Z,
                    target_ke=stiffness,
                    target_kd=drive_damping,
                    damping=passive_damping,
                    armature=armature,
                    actuator_mode=target_mode,
                )
                builder.add_articulation([joint])
                model = builder.finalize(device=device)
                state = model.state()
                output = model.state()
                state.joint_q.assign(np.array([q0], dtype=np.float32))
                state.joint_qd.assign(np.array([qd0], dtype=np.float32))
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                control = model.control()
                control.joint_target_q.assign(np.array([target_q], dtype=np.float32))
                control.joint_target_qd.assign(np.array([target_qd], dtype=np.float32))
                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    substeps=substeps,
                    solver_iterations=1,
                    velocity_iterations=1,
                )

                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state, output, control, None, dt)
                wp.capture_launch(capture.graph)

                if target_mode == newton.JointTargetMode.NONE:
                    active_stiffness = 0.0
                    active_drive_damping = 0.0
                    active_target_velocity = 0.0
                elif target_mode == newton.JointTargetMode.POSITION:
                    active_stiffness = stiffness
                    active_drive_damping = drive_damping
                    active_target_velocity = 0.0
                elif target_mode == newton.JointTargetMode.VELOCITY:
                    active_stiffness = 0.0
                    active_drive_damping = drive_damping
                    active_target_velocity = target_qd
                else:
                    active_stiffness = stiffness
                    active_drive_damping = drive_damping
                    active_target_velocity = target_qd

                substep_dt = dt / substeps
                expected_q = q0
                expected_qd = qd0
                factor = (
                    inertia
                    + armature
                    + substep_dt * (active_drive_damping + passive_damping)
                    + substep_dt * substep_dt * active_stiffness
                )
                # A position-velocity drive's target moves to each substep's end.
                moving = target_qd if target_mode == newton.JointTargetMode.POSITION_VELOCITY else 0.0
                for substep in range(substeps):
                    implicit_force = (
                        active_stiffness * (target_q + moving * (substep + 1) * substep_dt - expected_q)
                        + active_drive_damping * (active_target_velocity - expected_qd)
                        - passive_damping * expected_qd
                        - substep_dt * active_stiffness * expected_qd
                    )
                    expected_qd += substep_dt * implicit_force / factor
                    expected_q += substep_dt * expected_qd

                self.assertAlmostEqual(float(output.joint_qd.numpy()[0]), expected_qd, places=5)
                self.assertAlmostEqual(float(output.joint_q.numpy()[0]), expected_q, places=5)

    def test_compact_transformed_inertia_matches_dense_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        rng = np.random.default_rng(1427)
        count = 64
        positions = rng.uniform(-3.0, 3.0, size=(count, 3)).astype(np.float32)
        axes = rng.normal(size=(count, 3)).astype(np.float32)
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        angles = rng.uniform(-np.pi, np.pi, size=count).astype(np.float32)
        rotations = np.asarray(
            [wp.quat_from_axis_angle(wp.vec3(*axis), float(angle)) for axis, angle in zip(axes, angles, strict=True)]
        )
        transforms = wp.array(np.concatenate((positions, rotations), axis=1), dtype=wp.transform, device=device)
        masses_np = rng.uniform(0.05, 20.0, size=count).astype(np.float32)
        factors = rng.normal(size=(count, 3, 3)).astype(np.float32)
        inertias_np = factors @ np.transpose(factors, (0, 2, 1)) + 0.01 * np.eye(3, dtype=np.float32)
        masses = wp.array(masses_np, dtype=wp.float32, device=device)
        inertias = wp.array(inertias_np, dtype=wp.mat33, device=device)
        compact = wp.empty(count, dtype=wp.spatial_matrix, device=device)
        dense = wp.empty_like(compact)

        with wp.ScopedCapture(device=device) as capture:
            wp.launch(
                _compare_compact_transformed_inertia_kernel,
                dim=count,
                inputs=[transforms, masses, inertias],
                outputs=[compact, dense],
                device=device,
            )
        wp.capture_launch(capture.graph)

        np.testing.assert_allclose(compact.numpy(), dense.numpy(), rtol=2.0e-5, atol=2.0e-5)

    def test_aba_matches_common_mass_matrix_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_mixed_tree(device)
        state = model.state()
        q = state.joint_q.numpy()
        q[0] = 0.35
        q[1] = 0.12
        q[2:6] = np.asarray(wp.quat_rpy(0.2, -0.15, 0.3), dtype=np.float32)
        state.joint_q.assign(q)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        system = ReducedArticulationSystem(model)
        self.assertEqual(system.joint_d_inv.shape, (model.joint_dof_count, 6))
        system.use_warp_factor = True
        tau_np = np.array([0.7, -0.4, 0.2, -0.3, 0.5], dtype=np.float32)
        tau = wp.array(tau_np, dtype=wp.float32, device=device)
        with wp.ScopedCapture(device=device) as capture:
            system.factor(state)
            result = system.solve_generalized(tau)
        wp.capture_launch(capture.graph)

        h = newton.eval_mass_matrix(model, state).numpy()[0, : model.joint_dof_count, : model.joint_dof_count]
        h += np.diag(model.joint_armature.numpy())
        expected = np.linalg.solve(h.astype(np.float64), tau_np.astype(np.float64))
        np.testing.assert_allclose(result.numpy(), expected, rtol=2.0e-4, atol=2.0e-5)

    def test_factor_dof_split_matches_unified_kernel_under_graph_capture(self):
        # The DOF-type factor split defers the 6x6 root invert to a companion
        # launch so the depth-walk kernel keeps only the lean single-DOF register
        # set (144->64 regs, 22%->50% occupancy). The split must stay bit-identical
        # to the unified kernel; a floating base activates it.
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        # The warp factor path (and thus the split) only engages past
        # _WARP_FACTOR_MIN_ARTICULATIONS; replicate a floating tree past it.
        articulation_count = 40
        blueprint = _make_floating_tree_builder()
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
        for articulation in range(articulation_count):
            builder.add_builder(
                blueprint,
                xform=wp.transform(wp.vec3(2.0 * articulation, 0.0, 0.0), wp.quat_identity()),
            )
        model = builder.finalize(device=device)

        state = model.state()
        q = state.joint_q.numpy().reshape(articulation_count, 8)
        for articulation in range(articulation_count):
            q[articulation, 0:3] = np.asarray([0.15 * articulation, -0.1, 0.35], dtype=np.float32)
            q[articulation, 3:7] = np.asarray(
                wp.quat_rpy(0.1 * articulation, -0.15, 0.2 * articulation), dtype=np.float32
            )
            q[articulation, 7] = 0.2 * articulation
        state.joint_q.assign(q.reshape(-1))
        state.joint_qd.assign(np.linspace(-0.3, 0.4, int(model.joint_dof_count), dtype=np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        system = ReducedArticulationSystem(model)
        # A free-joint root is a multi-DOF root, so the split path is selected.
        self.assertTrue(system.use_warp_factor)
        self.assertTrue(system._use_factor_dof_split)
        self.assertEqual(system._factor_multidof_count, articulation_count)

        def factor_captured():
            system.factor(state)  # warm-up compile + populate before capture
            with wp.ScopedCapture(device=device) as capture:
                system.factor(state)
            wp.capture_launch(capture.graph)
            return (
                system.joint_d_inv.numpy().copy(),
                system.reduced_inertia.numpy().copy(),
                system.joint_u_matrix.numpy().copy(),
            )

        split_d_inv, split_inertia, split_u = factor_captured()
        system._use_factor_dof_split = False
        unified_d_inv, unified_inertia, unified_u = factor_captured()

        np.testing.assert_array_equal(split_d_inv, unified_d_inv)
        np.testing.assert_array_equal(split_inertia, unified_inertia)
        np.testing.assert_array_equal(split_u, unified_u)

    def test_single_dof_factor_kernel_stays_register_lean(self):
        # The split exists purely to keep the single-DOF depth-walk kernel off the
        # 6x6 root invert, whose live registers halve occupancy. That is invisible
        # to correctness tests (the split is bit-identical), so guard it directly.
        # Assert the relative gap vs the unified kernel, not an absolute count, so
        # the test is robust to toolchain drift (both measured with one driver).
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("register introspection requires a CUDA device")
        try:
            from cuda.bindings import driver as _drv  # noqa: PLC0415 (optional, guarded)

            _num_regs_attr = _drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS
        except Exception:
            self.skipTest("cuda-python driver bindings unavailable")

        def kernel_num_regs(kernel, module_name):
            module = wp.get_module(module_name)
            module.load(device)
            hooks = getattr(module, "get_kernel_hooks", None)
            if hooks is None:
                self.skipTest("Warp get_kernel_hooks unavailable")
            forward = hooks(kernel, device).forward
            err, value = _drv.cuFuncGetAttribute(_num_regs_attr, _drv.CUfunction(int(forward)))
            self.assertEqual(int(err), 0)
            return int(value)

        single_regs = kernel_num_regs(_factor_reduced_singledof_warp_kernel, "reduced_factor_singledof")
        unified_regs = kernel_num_regs(_factor_reduced_warp_kernel, "reduced_factor")
        # The 6x6 SPD invert adds ~80 registers; keep the single-DOF kernel well
        # clear of it. A regression that lets the invert back into the depth walk
        # collapses this gap.
        self.assertLessEqual(
            single_regs,
            unified_regs - 40,
            f"single-DOF factor kernel register regression: {single_regs} vs unified {unified_regs}",
        )

    def test_continued_state_matches_full_import_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_branched_tree(device)
        full_state = model.state()
        full_output = model.state()
        continued_state = model.state()
        continued_output = model.state()
        qd = np.linspace(-0.3, 0.4, int(model.joint_dof_count), dtype=np.float32)
        body_f = np.linspace(-0.2, 0.3, int(model.body_count) * 6, dtype=np.float32).reshape(-1, 6)
        for state in (full_state, continued_state):
            state.joint_qd.assign(qd)
            state.body_f.assign(body_f)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        control = model.control()
        control.joint_f.assign(np.linspace(0.25, -0.15, int(model.joint_dof_count), dtype=np.float32))
        full_solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )
        continued_solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )
        dt = 1.0 / 1000.0
        with wp.ScopedCapture(device=device) as full_capture:
            full_solver.step(full_state, full_output, control, None, dt)
            full_solver.step(full_output, full_state, control, None, dt)
        with wp.ScopedCapture(device=device) as continued_capture:
            continued_solver.step(continued_state, continued_output, control, None, dt)
            continued_solver.step(
                continued_output,
                continued_state,
                control,
                None,
                dt,
                state_is_continuation=True,
            )
        for _ in range(16):
            wp.capture_launch(full_capture.graph)
            wp.capture_launch(continued_capture.graph)

        np.testing.assert_allclose(
            continued_state.joint_q.numpy(), full_state.joint_q.numpy(), rtol=2.0e-5, atol=2.0e-6
        )
        np.testing.assert_allclose(
            continued_state.joint_qd.numpy(),
            full_state.joint_qd.numpy(),
            rtol=2.0e-5,
            atol=2.0e-6,
        )
        np.testing.assert_allclose(continued_state.body_q.numpy(), full_state.body_q.numpy(), rtol=2.0e-5, atol=2.0e-6)
        np.testing.assert_allclose(
            continued_state.body_qd.numpy(),
            full_state.body_qd.numpy(),
            rtol=2.0e-5,
            atol=2.0e-6,
        )

    def test_far_translated_floating_trees_are_invariant_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_translated_floating_pair(device)
        state0 = model.state()
        state1 = model.state()
        q = state0.joint_q.numpy()
        qd = np.zeros(model.joint_dof_count, dtype=np.float32)
        articulation_start = model.articulation_start.numpy()
        articulation_end = model.articulation_end.numpy()
        joint_q_start = model.joint_q_start.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        reference_qd = np.array([0.35, -0.2, 0.15, 0.4, -0.3, 0.25, 0.8], dtype=np.float32)
        for articulation in range(2):
            start = int(articulation_start[articulation])
            end = int(articulation_end[articulation])
            q[int(joint_q_start[start]) + 3 : int(joint_q_start[start]) + 7] = np.asarray(
                wp.quat_rpy(0.2, -0.15, 0.3), dtype=np.float32
            )
            q[int(joint_q_start[start + 1])] = 0.35
            qd[int(joint_qd_start[start]) : int(joint_qd_start[end])] = reference_qd
        for state in (state0, state1):
            state.joint_q.assign(q)
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        dt = 1.0 / 1000.0
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, None, None, dt)
            solver.step(state1, state0, None, None, dt)
        for _ in range(64):
            wp.capture_launch(capture.graph)

        result_q = state0.joint_q.numpy()
        result_qd = state0.joint_qd.numpy()
        start0 = int(articulation_start[0])
        end0 = int(articulation_end[0])
        start1 = int(articulation_start[1])
        end1 = int(articulation_end[1])
        np.testing.assert_allclose(
            result_qd[int(joint_qd_start[start1]) : int(joint_qd_start[end1])],
            result_qd[int(joint_qd_start[start0]) : int(joint_qd_start[end0])],
            rtol=2.0e-5,
            atol=2.0e-6,
        )
        np.testing.assert_allclose(
            result_q[int(joint_q_start[start1]) + 3 : int(joint_q_start[start1]) + 7],
            result_q[int(joint_q_start[start0]) + 3 : int(joint_q_start[start0]) + 7],
            rtol=2.0e-5,
            atol=2.0e-6,
        )
        np.testing.assert_allclose(
            result_q[int(joint_q_start[start1 + 1])],
            result_q[int(joint_q_start[start0 + 1])],
            rtol=2.0e-5,
            atol=2.0e-6,
        )
        np.testing.assert_allclose(state0.body_qd.numpy()[2:], state0.body_qd.numpy()[:2], rtol=3.0e-5, atol=3.0e-6)

    def test_forward_dynamics_body_forces_are_translation_invariant_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_translated_floating_pair(device)
        state = model.state()
        q = state.joint_q.numpy()
        qd = state.joint_qd.numpy()
        articulation_start = model.articulation_start.numpy()
        articulation_end = model.articulation_end.numpy()
        q_start = model.joint_q_start.numpy()
        qd_start = model.joint_qd_start.numpy()
        reference_qd = np.array([0.25, -0.15, 0.1, 0.2, -0.3, 0.35, -0.45], dtype=np.float32)
        for articulation in range(2):
            start = int(articulation_start[articulation])
            end = int(articulation_end[articulation])
            q[int(q_start[start]) + 3 : int(q_start[start]) + 7] = np.asarray(
                wp.quat_rpy(0.2, -0.15, 0.3), dtype=np.float32
            )
            q[int(q_start[start + 1])] = 0.35
            qd[int(qd_start[start]) : int(qd_start[end])] = reference_qd
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        body_force_pair = np.array(
            [
                [0.4, -0.2, 0.3, -0.1, 0.25, 0.15],
                [-0.3, 0.35, -0.2, 0.2, -0.15, 0.1],
            ],
            dtype=np.float32,
        )
        state.body_f.assign(np.tile(body_force_pair, (2, 1)))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        control = model.control()
        reference_force = np.array([0.2, -0.1, 0.15, -0.2, 0.1, 0.25, -0.3], dtype=np.float32)
        control.joint_f.assign(np.tile(reference_force, 2))
        system = ReducedArticulationSystem(model)

        with wp.ScopedCapture(device=device) as capture:
            acceleration = system.forward_dynamics(state, control)
        wp.capture_launch(capture.graph)

        result = acceleration.numpy()
        start0 = int(articulation_start[0])
        end0 = int(articulation_end[0])
        start1 = int(articulation_start[1])
        end1 = int(articulation_end[1])
        np.testing.assert_allclose(
            result[int(qd_start[start1]) : int(qd_start[end1])],
            result[int(qd_start[start0]) : int(qd_start[end0])],
            rtol=2.0e-5,
            atol=2.0e-5,
        )

    def test_live_body_mass_update_refreshes_reduced_inertia_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
        body = builder.add_link(mass=1.0, inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        joint = builder.add_joint_free(parent=-1, child=body)
        builder.add_articulation([joint])
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        dt = 1.0e-3

        def run_captured_step():
            state = model.state()
            output = model.state()
            body_force = np.zeros((model.body_count, 6), dtype=np.float32)
            body_force[body, 0] = 1.0
            state.body_f.assign(body_force)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            with wp.ScopedCapture(device=device) as capture:
                solver.step(state, output, None, None, dt)
            wp.capture_launch(capture.graph)
            return output.joint_qd.numpy().copy()

        velocity_before = run_captured_step()
        mass = model.body_mass.numpy()
        inverse_mass = model.body_inv_mass.numpy()
        mass[body] *= 2.0
        inverse_mass[body] *= 0.5
        model.body_mass.assign(mass)
        model.body_inv_mass.assign(inverse_mass)
        self.assertTrue(solver._reduced_articulation._kinematics_current)
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        self.assertFalse(solver._reduced_articulation._kinematics_current)
        velocity_after = run_captured_step()

        self.assertGreater(abs(float(velocity_before[0])), 1.0e-6)
        np.testing.assert_allclose(velocity_after[0], 0.5 * velocity_before[0], rtol=2.0e-4, atol=1.0e-7)

    def test_descendant_free_distance_preserves_com_velocity_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        for joint_type in (newton.JointType.FREE, newton.JointType.DISTANCE):
            with self.subTest(joint_type=joint_type):
                model, _base, child, _root, joint = _make_descendant_free_distance(device, joint_type)
                state0 = model.state()
                state1 = model.state()
                q = state0.joint_q.numpy()
                qd = state0.joint_qd.numpy()
                q_start = int(model.joint_q_start.numpy()[joint])
                qd_start = int(model.joint_qd_start.numpy()[joint])
                q[q_start : q_start + 3] = np.array([0.4, -0.25, 0.3], dtype=np.float32)
                rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.5, -0.2)), 0.35)
                q[q_start + 3 : q_start + 7] = np.asarray(rotation, dtype=np.float32)
                expected_qd = np.array([0.0, 0.0, 0.0, 0.3, -0.4, 0.5], dtype=np.float32)
                qd[qd_start : qd_start + 6] = expected_qd
                for state in (state0, state1):
                    state.joint_q.assign(q)
                    state.joint_qd.assign(qd)
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

                initial_transform = wp.transform(*state0.body_q.numpy()[child])
                initial_com = np.asarray(
                    wp.transform_point(initial_transform, wp.vec3(*model.body_com.numpy()[child])),
                    dtype=np.float64,
                )
                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    substeps=1,
                    solver_iterations=1,
                    velocity_iterations=0,
                )
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state0, state1, None, None, 0.01)
                    solver.step(state1, state0, None, None, 0.01)
                for _ in range(5):
                    wp.capture_launch(capture.graph)

                final_transform = wp.transform(*state0.body_q.numpy()[child])
                final_com = np.asarray(
                    wp.transform_point(final_transform, wp.vec3(*model.body_com.numpy()[child])),
                    dtype=np.float64,
                )
                self.assertLess(float(np.linalg.norm(final_com - initial_com)), 2.0e-4)
                np.testing.assert_allclose(state0.body_qd.numpy()[child, :3], 0.0, atol=2.0e-4)
                np.testing.assert_allclose(
                    state0.joint_qd.numpy()[qd_start : qd_start + 6],
                    expected_qd,
                    rtol=1.0e-6,
                    atol=2.0e-4,
                )

    def test_descendant_free_distance_decouples_parent_torque_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        for joint_type in (newton.JointType.FREE, newton.JointType.DISTANCE):
            with self.subTest(joint_type=joint_type):
                model, base, child, root, joint = _make_descendant_free_distance(
                    device,
                    joint_type,
                    parent_kinematic=False,
                )
                state0 = model.state()
                state1 = model.state()
                control = model.control()
                q = state0.joint_q.numpy()
                q_start = int(model.joint_q_start.numpy()[joint])
                q[q_start : q_start + 3] = np.array([0.4, -0.25, 0.3], dtype=np.float32)
                rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.5, -0.2)), 0.35)
                q[q_start + 3 : q_start + 7] = np.asarray(rotation, dtype=np.float32)
                joint_f = control.joint_f.numpy()
                joint_f[int(model.joint_qd_start.numpy()[root])] = 7.5
                control.joint_f.assign(joint_f)
                for state in (state0, state1):
                    state.joint_q.assign(q)
                    state.joint_qd.zero_()
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                initial_child_pose = state0.body_q.numpy()[child].copy()

                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    substeps=1,
                    solver_iterations=1,
                    velocity_iterations=0,
                )
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state0, state1, control, None, 0.001)
                    solver.step(state1, state0, control, None, 0.001)
                for _ in range(10):
                    wp.capture_launch(capture.graph)

                self.assertGreater(float(np.linalg.norm(state0.body_qd.numpy()[base, 3:])), 1.0e-3)
                np.testing.assert_allclose(state0.body_qd.numpy()[child], 0.0, atol=5.0e-4)
                np.testing.assert_allclose(state0.body_q.numpy()[child, :3], initial_child_pose[:3], atol=2.0e-5)
                self.assertGreater(
                    float(
                        np.linalg.norm(
                            state0.joint_qd.numpy()[
                                int(model.joint_qd_start.numpy()[joint]) : int(model.joint_qd_start.numpy()[joint + 1])
                            ]
                        )
                    ),
                    1.0e-3,
                )

    def test_long_horizon_floating_tree_conserves_momentum_and_bounds_energy(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_floating_tree(device)
        state0 = model.state()
        state1 = model.state()
        q = state0.joint_q.numpy()
        q[:3] = np.array([0.2, -0.1, 0.4], dtype=np.float32)
        q[3:7] = np.asarray(wp.quat_rpy(0.2, -0.1, 0.3), dtype=np.float32)
        q[7] = 0.45
        qd = np.array([0.4, -0.2, 0.15, 0.3, -0.25, 0.2, 1.1], dtype=np.float32)
        for state in (state0, state1):
            state.joint_q.assign(q)
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        initial_momentum = _total_momentum(model, state0)
        initial_energy = _kinetic_energy(model, state0)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        dt = 1.0 / 1000.0
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, None, None, dt)
            solver.step(state1, state0, None, None, dt)
        for _ in range(256):
            wp.capture_launch(capture.graph)

        final_momentum = _total_momentum(model, state0)
        final_energy = _kinetic_energy(model, state0)
        momentum_error = final_momentum - initial_momentum
        linear_relative_error = np.linalg.norm(momentum_error[:3]) / np.linalg.norm(initial_momentum[:3])
        angular_relative_error = np.linalg.norm(momentum_error[3:]) / np.linalg.norm(initial_momentum[3:])
        self.assertLess(linear_relative_error, 5.0e-4)
        self.assertLess(angular_relative_error, 5.0e-4)
        self.assertLess(abs(final_energy - initial_energy) / initial_energy, 2.0e-3)
        self.assertTrue(np.isfinite(state0.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.joint_qd.numpy()).all())

        fk_state = model.state()
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, fk_state)
        np.testing.assert_allclose(state0.body_q.numpy(), fk_state.body_q.numpy(), atol=2.0e-5)
        np.testing.assert_allclose(state0.body_qd.numpy(), fk_state.body_qd.numpy(), atol=2.0e-5)

    def test_maximal_imported_orientation_conserves_momentum_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("maximal articulation tests require CUDA graph capture")

        model = _make_floating_tree(device)
        state0 = model.state()
        state1 = model.state()
        q = state0.joint_q.numpy()
        q[:3] = np.array([0.2, -0.1, 0.4], dtype=np.float32)
        q[3:7] = np.asarray(wp.quat_rpy(0.2, -0.1, 0.3), dtype=np.float32)
        q[7] = 0.45
        qd = np.array([0.4, -0.2, 0.15, 0.3, -0.25, 0.2, 1.1], dtype=np.float32)
        for state in (state0, state1):
            state.joint_q.assign(q)
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        momentum_before = _total_momentum(model, state0)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_direct",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, None, None, 1.0 / 1000.0)
            solver.step(state1, state0, None, None, 1.0 / 1000.0)
        for _ in range(128):
            wp.capture_launch(capture.graph)

        momentum_after = _total_momentum(model, state0)
        momentum_error = momentum_after - momentum_before
        linear_relative_error = np.linalg.norm(momentum_error[:3]) / np.linalg.norm(momentum_before[:3])
        angular_relative_error = np.linalg.norm(momentum_error[3:]) / np.linalg.norm(momentum_before[3:])
        self.assertLess(linear_relative_error, 2.0e-4)
        self.assertLess(angular_relative_error, 2.0e-4)
        self.assertTrue(np.isfinite(state0.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.joint_qd.numpy()).all())

    def test_maximal_projected_handles_multiple_articulations_in_one_world_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("hybrid articulation tests require CUDA graph capture")

        model = _make_translated_floating_pair(device, translation=3.0)
        state0 = model.state()
        state1 = model.state()
        qd = np.linspace(-0.35, 0.45, int(model.joint_dof_count), dtype=np.float32)
        for state in (state0, state1):
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        momentum_before = _total_momentum(model, state0)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )
        self.assertIsNotNone(solver._maximal_tree_projector)
        self.assertIsNone(solver._reduced_articulation)
        self.assertEqual(solver._maximal_tree_projector.articulation_count, 2)

        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, None, None, 1.0 / 1000.0)
        wp.capture_launch(capture.graph)

        momentum_after = _total_momentum(model, state1)
        np.testing.assert_allclose(momentum_after, momentum_before, rtol=2.0e-4, atol=2.0e-5)
        projector = solver._maximal_tree_projector
        reactions = projector.data.reaction.numpy()
        motion = projector.data.motion.numpy()
        self.assertLess(float(np.max(np.abs(reactions[:, 0]))), 2.0e-5)
        self.assertLess(float(np.max(np.abs(np.sum(reactions[:, 1:] * motion[:, 1:], axis=2)))), 2.0e-5)
        self.assertTrue(np.isfinite(state1.body_q.numpy()).all())
        self.assertTrue(np.isfinite(state1.body_qd.numpy()).all())

    def test_maximal_contact_response_matches_projection_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("maximal contact-response tests require CUDA graph capture")

        model = _make_translated_floating_pair(device, translation=3.0)
        state0 = model.state()
        state1 = model.state()
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )
        with wp.ScopedCapture(device=device) as initialize_capture:
            solver.step(state0, state1, None, None, 1.0 / 1000.0)
        wp.capture_launch(initialize_capture.graph)

        projector = solver._maximal_tree_projector
        self.assertIsInstance(projector, MaximalTreeProjector)
        response = MaximalContactResponse(projector)
        body_count = projector.data.body_count.numpy()
        body_slot = projector.data.body_slot.numpy()
        rng = np.random.default_rng(91)
        impulses = np.zeros((*response.data.impulse.shape, 6), dtype=np.float32)
        body_velocity = solver.world.bodies.velocity.numpy()
        body_angular_velocity = solver.world.bodies.angular_velocity.numpy()
        inverse_mass = solver.world.bodies.inverse_mass.numpy()
        inverse_inertia = inertia_sym6_unpack_np(solver.world.bodies.inverse_inertia_world.numpy())
        for articulation, count in enumerate(body_count):
            for lane in range(int(count)):
                slot = int(body_slot[articulation, lane])
                impulse = rng.normal(size=6).astype(np.float32)
                impulses[articulation, lane] = impulse
                body_velocity[slot] = inverse_mass[slot] * impulse[:3]
                body_angular_velocity[slot] = inverse_inertia[slot] @ impulse[3:]
        response.data.impulse.assign(impulses)
        solver.world.bodies.velocity.assign(body_velocity)
        solver.world.bodies.angular_velocity.assign(body_angular_velocity)

        with wp.ScopedCapture(device=device) as capture:
            response.compute_mobility()
            response.solve_impulses()
            projector.project(use_bias=False)
        wp.capture_launch(capture.graph)

        factored = response.data.velocity.numpy()
        projected = projector.data.velocity_out.numpy()
        for articulation, count in enumerate(body_count):
            np.testing.assert_allclose(
                factored[articulation, :count],
                projected[articulation, :count],
                rtol=3.0e-5,
                atol=3.0e-5,
            )

        pair_impulses = np.zeros_like(impulses)
        slot0 = int(body_slot[0, 0])
        slot1 = int(body_slot[0, 1])
        positions = solver.world.bodies.position.numpy()
        direction0 = np.array([0.3, -0.4, 0.5], dtype=np.float32)
        direction1 = np.array([-0.2, 0.6, 0.1], dtype=np.float32)
        point0 = positions[slot0] + np.array([0.1, -0.03, 0.07], dtype=np.float32)
        point1 = positions[slot1] + np.array([-0.05, 0.08, -0.04], dtype=np.float32)
        wrench0 = np.concatenate((direction0, np.cross(point0 - positions[slot0], direction0)))
        wrench1 = np.concatenate((direction1, np.cross(point1 - positions[slot1], direction1)))
        pair_impulses[0, 0] = wrench0
        pair_impulses[0, 1] = wrench1
        response.data.impulse.assign(pair_impulses)
        pair_inverse_mass = wp.zeros(1, dtype=wp.float32, device=device)
        with wp.ScopedCapture(device=device) as pair_capture:
            response.compute_mobility()
            wp.launch(
                _evaluate_maximal_contact_pair_inverse_mass_kernel,
                dim=1,
                inputs=[
                    projector.data,
                    response.data,
                    solver.world.bodies,
                    slot0,
                    wp.vec3f(*point0),
                    wp.vec3f(*direction0),
                    slot1,
                    wp.vec3f(*point1),
                    wp.vec3f(*direction1),
                    pair_inverse_mass,
                ],
                device=device,
            )
            response.solve_impulses()
        wp.capture_launch(pair_capture.graph)

        pair_velocity = response.data.velocity.numpy()
        expected_inverse_mass = np.dot(wrench0, pair_velocity[0, 0]) + np.dot(wrench1, pair_velocity[0, 1])
        self.assertAlmostEqual(
            float(pair_inverse_mass.numpy()[0]),
            float(expected_inverse_mass),
            delta=3.0e-5,
        )

        direction0_b = np.array([-0.45, 0.2, 0.35], dtype=np.float32)
        direction1_b = np.array([0.15, -0.25, 0.4], dtype=np.float32)
        wrench0_b = np.concatenate((direction0_b, np.cross(point0 - positions[slot0], direction0_b)))
        wrench1_b = np.concatenate((direction1_b, np.cross(point1 - positions[slot1], direction1_b)))
        cross_impulses = np.zeros_like(impulses)
        cross_impulses[0, 0] = wrench0_b
        cross_impulses[0, 1] = wrench1_b
        response.data.impulse.assign(cross_impulses)
        pair_cross_inverse_mass = wp.zeros(1, dtype=wp.float32, device=device)
        with wp.ScopedCapture(device=device) as cross_capture:
            response.compute_mobility()
            wp.launch(
                _evaluate_maximal_contact_pair_cross_inverse_mass_kernel,
                dim=1,
                inputs=[
                    projector.data,
                    response.data,
                    solver.world.bodies,
                    slot0,
                    wp.vec3f(*point0),
                    wp.vec3f(*direction0),
                    wp.vec3f(*direction0_b),
                    slot1,
                    wp.vec3f(*point1),
                    wp.vec3f(*direction1),
                    wp.vec3f(*direction1_b),
                    pair_cross_inverse_mass,
                ],
                device=device,
            )
            response.solve_impulses()
        wp.capture_launch(cross_capture.graph)

        cross_velocity = response.data.velocity.numpy()
        expected_cross = np.dot(wrench0, cross_velocity[0, 0]) + np.dot(wrench1, cross_velocity[0, 1])
        self.assertAlmostEqual(
            float(pair_cross_inverse_mass.numpy()[0]),
            float(expected_cross),
            delta=3.0e-5,
        )

        point_offset = np.array([0.12, -0.07, 0.03], dtype=np.float32)
        impulse_offset = np.array([-0.04, 0.09, 0.06], dtype=np.float32)
        impulse = np.array([0.35, -0.22, 0.41], dtype=np.float32)
        point_velocity = wp.zeros(2, dtype=wp.vec3f, device=device)
        with wp.ScopedCapture(device=device) as point_capture:
            response.compute_mobility()
            wp.launch(
                _compare_maximal_contact_point_impulse_velocity_kernel,
                dim=1,
                inputs=[
                    projector.data,
                    response.data,
                    solver.world.bodies,
                    slot0,
                    wp.vec3f(*point_offset),
                    wp.vec3f(*impulse_offset),
                    wp.vec3f(*impulse),
                    point_velocity,
                ],
                device=device,
            )
        wp.capture_launch(point_capture.graph)
        fast_velocity, generic_velocity = point_velocity.numpy()
        np.testing.assert_allclose(fast_velocity, generic_velocity, rtol=3.0e-5, atol=3.0e-5)

    def test_full_coordinate_tree_detection_ignores_articulation_metadata(self):
        """Derive full-coordinate contact trees solely from the joint graph."""
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("full-coordinate tree contact tests require CUDA")

        for declare_root_only in (False, True):
            with self.subTest(declare_root_only=declare_root_only):
                model, joints = _make_undeclared_floating_tree(device, declare_root_only=declare_root_only)
                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="maximal_direct",
                    substeps=5,
                    solver_iterations=2,
                    velocity_iterations=1,
                )
                self.assertTrue(solver._direct_tree_contacts)
                self.assertIsInstance(solver._maximal_tree_projector, MaximalTreeProjector)
                self.assertIsNone(solver._direct_contact_response)
                self.assertIsNone(solver._direct_contact_schedule)
                np.testing.assert_array_equal(
                    solver._maximal_tree_projector.data.joint_index.numpy()[0, :2],
                    np.asarray(joints, dtype=np.int32),
                )

    def test_full_coordinate_loop_bypasses_tree_contact_projection(self):
        """Keep cyclic full-coordinate mechanisms on the general direct path."""
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("full-coordinate loop tests require CUDA")

        model, loop_joint = _make_floating_triangle_loop(device)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_direct",
            substeps=5,
            solver_iterations=2,
            velocity_iterations=1,
        )
        self.assertFalse(solver._direct_tree_contacts)
        self.assertIsNone(solver._maximal_tree_projector)
        self.assertTrue(solver._direct_equality_system.joint_mask[loop_joint])

    def test_maximal_articulated_contact_storage_and_world_modes_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("articulated contact tests require CUDA graph capture")

        for worlds in (1, 3):
            with self.subTest(worlds=worlds):
                model = _make_contact_floating_tree_cluster(
                    device,
                    worlds=worlds,
                    articulations_per_world=2,
                )
                state0 = model.state()
                state1 = model.state()
                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="maximal_articulated",
                    substeps=4,
                    solver_iterations=2,
                    velocity_iterations=1,
                )
                contacts = model.contacts()
                control = model.control()
                dt = 1.0 / 120.0
                with wp.ScopedCapture(device=device) as capture:
                    model.collide(state0, contacts)
                    solver.step(state0, state1, control, contacts, dt)
                    model.collide(state1, contacts)
                    solver.step(state1, state0, control, contacts, dt, state_is_continuation=True)
                wp.capture_launch(capture.graph)
                self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)

                schedule = solver._maximal_contact_schedule
                response = solver._maximal_contact_response
                projector = solver._maximal_tree_projector
                self.assertIsNotNone(schedule)
                self.assertIsNotNone(response)
                self.assertIsInstance(projector, MaximalTreeProjector)
                column_count = int(solver.world._ingest_scratch.num_contact_columns.numpy()[0])
                owners = solver.world._contact_cols.articulation_owner.numpy()[:column_count]
                self.assertGreater(int(np.count_nonzero(owners >= 0)), 0)
                joint_ownership = solver.world._joint_pgs_enabled.numpy()
                self.assertGreater(int(np.count_nonzero(joint_ownership == 2)), 0)

                standard_derived_before = contact_tile_rows_numpy(solver.world._contact_container, "derived")
                with wp.ScopedCapture(device=device) as mobility_capture:
                    response.compute_mobility()
                    wp.launch(
                        refresh_maximal_contact_mobility_kernel,
                        dim=projector.contact_launch_dim,
                        block_dim=projector.block_dim,
                        inputs=[
                            projector.data,
                            response.data,
                            solver.world.bodies,
                            solver.world._contact_cols,
                            solver.world._contact_container,
                            schedule.columns,
                            schedule.section_end,
                            schedule.mobility,
                            wp.int32(projector.contact_tree_width),
                        ],
                        device=device,
                    )
                wp.capture_launch(mobility_capture.graph)
                np.testing.assert_array_equal(
                    contact_tile_rows_numpy(solver.world._contact_container, "derived"),
                    standard_derived_before,
                )
                exact_mobility = schedule.mobility.numpy()
                self.assertTrue(np.isfinite(exact_mobility).all())
                self.assertGreater(float(np.max(exact_mobility[0])), 0.0)

                for _ in range(11):
                    wp.capture_launch(capture.graph)
                self.assertTrue(np.isfinite(state0.body_q.numpy()).all())
                self.assertTrue(np.isfinite(state0.body_qd.numpy()).all())

    def test_maximal_articulated_contact_relax_removes_bias_velocity_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("articulated contact tests require CUDA graph capture")

        velocities = []
        for velocity_iterations in (0, 1):
            model = _make_contact_floating_tree_cluster(
                device,
                worlds=1,
                articulations_per_world=1,
            )
            state0 = model.state()
            state1 = model.state()
            solver = newton.solvers.SolverPhoenX(
                model,
                joint_mode="maximal_articulated",
                substeps=1,
                solver_iterations=2,
                velocity_iterations=velocity_iterations,
            )
            contacts = model.contacts()
            control = model.control()
            with wp.ScopedCapture(device=device) as capture:
                model.collide(state0, contacts)
                solver.step(state0, state1, control, contacts, 1.0 / 120.0)
            wp.capture_launch(capture.graph)
            self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
            velocities.append(state1.body_qd.numpy())

        unrelaxed, relaxed = velocities
        self.assertTrue(np.isfinite(relaxed).all())
        self.assertLess(float(np.linalg.norm(relaxed)), 0.8 * float(np.linalg.norm(unrelaxed)))

    def test_maximal_articulated_contacts_are_bitwise_deterministic_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("articulated contact tests require CUDA graph capture")

        model = _make_contact_floating_tree_cluster(
            device,
            worlds=2,
            articulations_per_world=2,
        )
        states_a = (model.state(), model.state())
        states_b = (model.state(), model.state())
        solver_a = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_articulated",
            substeps=4,
            solver_iterations=2,
            velocity_iterations=1,
        )
        solver_b = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_articulated",
            substeps=4,
            solver_iterations=2,
            velocity_iterations=1,
        )
        # Each simulation needs its own persistent contact-matching history.
        pipeline_a = newton.CollisionPipeline(model, contact_matching="sticky", broad_phase="explicit")
        contacts_a = pipeline_a.contacts()
        pipeline_b = newton.CollisionPipeline(model, contact_matching="sticky", broad_phase="explicit")
        contacts_b = pipeline_b.contacts()
        control = model.control()
        with wp.ScopedCapture(device=device) as capture:
            pipeline_a.collide(states_a[0], contacts_a)
            solver_a.step(states_a[0], states_a[1], control, contacts_a, 1.0 / 240.0)
            pipeline_a.collide(states_a[1], contacts_a)
            solver_a.step(states_a[1], states_a[0], control, contacts_a, 1.0 / 240.0, state_is_continuation=True)
            pipeline_b.collide(states_b[0], contacts_b)
            solver_b.step(states_b[0], states_b[1], control, contacts_b, 1.0 / 240.0)
            pipeline_b.collide(states_b[1], contacts_b)
            solver_b.step(states_b[1], states_b[0], control, contacts_b, 1.0 / 240.0, state_is_continuation=True)
        for _ in range(16):
            wp.capture_launch(capture.graph)

        np.testing.assert_array_equal(states_a[0].body_q.numpy(), states_b[0].body_q.numpy())
        np.testing.assert_array_equal(states_a[0].body_qd.numpy(), states_b[0].body_qd.numpy())
        np.testing.assert_array_equal(states_a[0].joint_q.numpy(), states_b[0].joint_q.numpy())
        np.testing.assert_array_equal(states_a[0].joint_qd.numpy(), states_b[0].joint_qd.numpy())

    def test_maximal_articulated_inter_articulation_fallback_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("articulated contact tests require CUDA graph capture")

        model = _make_contact_floating_tree_cluster(
            device,
            worlds=2,
            articulations_per_world=2,
            articulation_spacing=0.1,
        )
        state0 = model.state()
        state1 = model.state()
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_articulated",
            substeps=4,
            solver_iterations=2,
            velocity_iterations=1,
        )
        contacts = model.contacts()
        control = model.control()
        with wp.ScopedCapture(device=device) as capture:
            model.collide(state0, contacts)
            solver.step(state0, state1, control, contacts, 1.0 / 2000.0)
            model.collide(state1, contacts)
            solver.step(state1, state0, control, contacts, 1.0 / 2000.0, state_is_continuation=True)
        wp.capture_launch(capture.graph)

        column_count = int(solver.world._ingest_scratch.num_contact_columns.numpy()[0])
        owners = solver.world._contact_cols.articulation_owner.numpy()[:column_count]
        self.assertGreater(int(np.count_nonzero(owners >= 0)), 0)
        self.assertGreater(int(np.count_nonzero(owners < 0)), 0)

        root_slots = solver._maximal_tree_projector.data.body_slot.numpy()[:, 0]
        positions_before = state0.body_q.numpy()[root_slots, :3].copy()
        for _ in range(15):
            wp.capture_launch(capture.graph)
        positions_after = state0.body_q.numpy()[root_slots, :3]
        self.assertTrue(np.isfinite(positions_after).all())
        for world in range(2):
            begin = 2 * world
            distance_before = np.linalg.norm(positions_before[begin + 1] - positions_before[begin])
            distance_after = np.linalg.norm(positions_after[begin + 1] - positions_after[begin])
            self.assertGreater(distance_after, distance_before)

    def test_maximal_projected_mixed_tree_and_hybrid_fallback_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("hybrid articulation tests require CUDA graph capture")

        for joint_mode in ("maximal_projected", "hybrid"):
            with self.subTest(joint_mode=joint_mode):
                model = _make_mixed_tree(device)
                state0 = model.state()
                state1 = model.state()
                qd = np.linspace(-0.3, 0.4, int(model.joint_dof_count), dtype=np.float32)
                for state in (state0, state1):
                    state.joint_qd.assign(qd)
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode=joint_mode,
                    substeps=1,
                    solver_iterations=2,
                    velocity_iterations=1,
                )
                if joint_mode == "maximal_projected":
                    self.assertIsInstance(solver._maximal_tree_projector, GeneralMaximalTreeProjector)
                    self.assertIsNone(solver._reduced_articulation)
                else:
                    self.assertIsNone(solver._maximal_tree_projector)
                    self.assertIsNotNone(solver._reduced_articulation)

                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state0, state1, None, None, 1.0 / 1000.0)
                wp.capture_launch(capture.graph)
                self.assertTrue(np.isfinite(state1.body_q.numpy()).all())
                self.assertTrue(np.isfinite(state1.body_qd.numpy()).all())
                if joint_mode == "maximal_projected":
                    projector = solver._maximal_tree_projector
                    output = projector.data.velocity_out.numpy()[0]
                    transform = projector.data.transform.numpy()[0]
                    motion = projector.data.motion.numpy()[0]
                    parent = projector.data.parent.numpy()[0]
                    dof_count = projector.data.dof_count.numpy()[0]
                    reaction = projector.data.reaction.numpy()[0]
                    body_count = int(projector.data.body_count.numpy()[0])
                    for body in range(body_count):
                        base = np.zeros(6) if parent[body] < 0 else transform[body] @ output[parent[body]]
                        delta = output[body] - base
                        count = int(dof_count[body])
                        basis = motion[body, :, :count]
                        if count:
                            coordinates = np.linalg.lstsq(basis, delta, rcond=None)[0]
                            delta = delta - basis @ coordinates
                            self.assertLess(float(np.max(np.abs(basis.T @ reaction[body]))), 3.0e-5)
                        self.assertLess(float(np.linalg.norm(delta)), 3.0e-5)

    def test_maximal_projected_cylindrical_d6_uses_native_projector_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("projected articulation tests require CUDA graph capture")

        model = _make_cylindrical_d6_tree(device)
        state0 = model.state()
        state1 = model.state()
        qd = np.array([0.4, 0.7], dtype=np.float32)
        for state in (state0, state1):
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )
        self.assertIsInstance(solver._maximal_tree_projector, GeneralMaximalTreeProjector)
        self.assertIsNone(solver._reduced_articulation)
        self.assertFalse(solver._uses_reduced_joint_ownership)
        self.assertEqual(solver._joint_constraints.num_joint_columns, 1)

        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, None, None, 1.0 / 1000.0)
            solver.step(state1, state0, None, None, 1.0 / 1000.0)
        for _ in range(16):
            wp.capture_launch(capture.graph)

        self.assertGreater(float(np.linalg.norm(state0.joint_qd.numpy())), 0.1)
        self.assertTrue(np.isfinite(state0.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.joint_qd.numpy()).all())
        self.assertTrue(np.isfinite(state0.body_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.body_qd.numpy()).all())

    def test_maximal_projected_d6_universal_is_exact_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("projected articulation tests require CUDA graph capture")

        model = _make_d6_universal_tree(device)
        state0 = model.state()
        state1 = model.state()
        initial_velocity = np.array([[0.0, 0.0, 0.0, 0.4, -0.2, 0.9]], dtype=np.float32)
        state0.body_qd.assign(initial_velocity)
        state1.body_qd.assign(initial_velocity)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )
        self.assertIsInstance(solver._maximal_tree_projector, GeneralMaximalTreeProjector)
        self.assertIsNone(solver._reduced_articulation)

        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, None, None, 1.0 / 1000.0)
            solver.step(state1, state0, None, None, 1.0 / 1000.0)
        for _ in range(16):
            wp.capture_launch(capture.graph)

        velocity = state0.body_qd.numpy()[0]
        np.testing.assert_allclose(velocity[:3], 0.0, rtol=0.0, atol=2.0e-5)
        self.assertLess(abs(float(velocity[5])), 2.0e-5)
        self.assertGreater(float(np.linalg.norm(velocity[3:5])), 0.1)
        projector = solver._maximal_tree_projector
        self.assertEqual(int(projector.data.dof_count.numpy()[0, 0]), 2)
        motion = projector.data.motion.numpy()[0, 0, :, :2]
        reaction = projector.data.reaction.numpy()[0, 0]
        self.assertLess(float(np.max(np.abs(motion.T @ reaction))), 2.0e-5)
        self.assertTrue(np.isfinite(state0.body_q.numpy()).all())
        self.assertTrue(np.isfinite(velocity).all())

    def test_maximal_projected_floating_mixed_tree_is_physical_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("projected articulation tests require CUDA graph capture")

        model = _make_floating_mixed_tree(device)
        state0 = model.state()
        state1 = model.state()
        qd = np.linspace(-0.4, 0.55, int(model.joint_dof_count), dtype=np.float32)
        for state in (state0, state1):
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        momentum_before = _total_momentum(model, state0)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )
        self.assertIsInstance(solver._maximal_tree_projector, GeneralMaximalTreeProjector)
        self.assertIsNone(solver._reduced_articulation)

        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, None, None, 1.0 / 2000.0)
            solver.step(state1, state0, None, None, 1.0 / 2000.0)
        for _ in range(128):
            wp.capture_launch(capture.graph)

        momentum_after = _total_momentum(model, state0)
        np.testing.assert_allclose(momentum_after, momentum_before, rtol=3.0e-4, atol=3.0e-5)
        projector = solver._maximal_tree_projector
        output = projector.data.velocity_out.numpy()[0]
        transform = projector.data.transform.numpy()[0]
        motion = projector.data.motion.numpy()[0]
        parent = projector.data.parent.numpy()[0]
        dof_count = projector.data.dof_count.numpy()[0]
        reaction = projector.data.reaction.numpy()[0]
        body_count = int(projector.data.body_count.numpy()[0])

        self.assertLess(float(np.max(np.abs(reaction[0]))), 3.0e-5)
        max_locked_residual = 0.0
        max_allowed_impulse = 0.0
        for body in range(1, body_count):
            delta = output[body] - transform[body] @ output[parent[body]]
            count = int(dof_count[body])
            basis = motion[body, :, :count]
            if count:
                coordinates = np.linalg.lstsq(basis, delta, rcond=None)[0]
                delta = delta - basis @ coordinates
                max_allowed_impulse = max(
                    max_allowed_impulse,
                    float(np.max(np.abs(basis.T @ reaction[body]))),
                )
            max_locked_residual = max(max_locked_residual, float(np.linalg.norm(delta)))
        self.assertLess(max_locked_residual, 3.0e-5)
        self.assertLess(max_allowed_impulse, 3.0e-5)
        self.assertTrue(np.isfinite(state0.body_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.body_qd.numpy()).all())

    def test_maximal_projected_mixed_tree_is_bitwise_deterministic_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("projected articulation tests require CUDA graph capture")

        model = _make_floating_mixed_tree(device)
        states_a = (model.state(), model.state())
        states_b = (model.state(), model.state())
        qd = np.linspace(-0.35, 0.5, int(model.joint_dof_count), dtype=np.float32)
        for state in (*states_a, *states_b):
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver_a = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )
        solver_b = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=1,
        )

        with wp.ScopedCapture(device=device) as capture:
            solver_a.step(states_a[0], states_a[1], None, None, 1.0 / 1000.0)
            solver_a.step(states_a[1], states_a[0], None, None, 1.0 / 1000.0)
            solver_b.step(states_b[0], states_b[1], None, None, 1.0 / 1000.0)
            solver_b.step(states_b[1], states_b[0], None, None, 1.0 / 1000.0)
        for _ in range(32):
            wp.capture_launch(capture.graph)

        np.testing.assert_array_equal(states_a[0].body_q.numpy(), states_b[0].body_q.numpy())
        np.testing.assert_array_equal(states_a[0].body_qd.numpy(), states_b[0].body_qd.numpy())
        np.testing.assert_array_equal(states_a[0].joint_q.numpy(), states_b[0].joint_q.numpy())
        np.testing.assert_array_equal(states_a[0].joint_qd.numpy(), states_b[0].joint_qd.numpy())

    def test_maximal_projected_floating_tree_conserves_momentum_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("hybrid articulation tests require CUDA graph capture")

        model = _make_floating_tree(device)
        state0 = model.state()
        state1 = model.state()
        q = state0.joint_q.numpy()
        q[:3] = np.array([0.2, -0.1, 0.4], dtype=np.float32)
        q[3:7] = np.asarray(wp.quat_rpy(0.2, -0.1, 0.3), dtype=np.float32)
        q[7] = 0.45
        qd = np.array([0.4, -0.2, 0.15, 0.3, -0.25, 0.2, 1.1], dtype=np.float32)
        for state in (state0, state1):
            state.joint_q.assign(q)
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        momentum_before = _total_momentum(model, state0)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        np.testing.assert_array_equal(
            solver.world._joint_pgs_enabled.numpy(),
            np.ones(solver._joint_constraints.num_joint_columns, dtype=np.int32),
        )
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, None, None, 1.0 / 1000.0)
            solver.step(state1, state0, None, None, 1.0 / 1000.0)
        for _ in range(128):
            wp.capture_launch(capture.graph)

        momentum_after = _total_momentum(model, state0)
        momentum_error = momentum_after - momentum_before
        linear_relative_error = np.linalg.norm(momentum_error[:3]) / np.linalg.norm(momentum_before[:3])
        angular_relative_error = np.linalg.norm(momentum_error[3:]) / np.linalg.norm(momentum_before[3:])
        self.assertLess(linear_relative_error, 2.0e-4)
        self.assertLess(angular_relative_error, 2.0e-4)
        self.assertTrue(np.isfinite(state0.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.joint_qd.numpy()).all())

    def test_maximal_projected_position_projection_keeps_anchors_closed_at_three_substeps(self):
        # Regression test for the position-level tree projection
        # (MaximalTreeProjector.project_positions): at 3 substeps x 2
        # iterations a driven free-root tree accumulates ~5e-2 anchor RMS
        # without the pass, ~2e-7 with it.
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("projected articulation tests require CUDA graph capture")

        model, hinges = _make_driven_floating_tree(device)
        state0 = model.state()
        state1 = model.state()
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)
        control = model.control()

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=3,
            solver_iterations=2,
            velocity_iterations=1,
        )
        dt = 1.0 / 60.0
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, control, None, dt)
            solver.step(state1, state0, control, None, dt)

        # Aggressive deterministic pseudo-random drive targets, rewritten
        # into the captured control buffer before each graph launch.
        rng = np.random.default_rng(seed=7)
        schedule = rng.uniform(-1.5, 1.5, size=(50, len(hinges))).astype(np.float32)
        qd_start = model.joint_qd_start.numpy()
        hinge_coords = [int(qd_start[j]) for j in hinges]
        target_buf = np.zeros(model.joint_dof_count, dtype=np.float32)
        for frame_targets in schedule:
            target_buf[hinge_coords] = frame_targets
            control.joint_target_q.assign(target_buf)
            wp.capture_launch(capture.graph)

        self.assertTrue(np.isfinite(state0.body_q.numpy()).all())
        errors = np.array([_loop_closure_error(model, state0, joint) for joint in hinges])
        self.assertLess(float(errors.max()), 1.0e-4)
        self.assertLess(float(np.sqrt(np.mean(errors**2))), 1.0e-5)

    def test_floating_internal_loop_conserves_momentum_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model, loop_joint = _make_floating_triangle_loop(device)
        state = model.state()
        output = model.state()
        qd = state.joint_qd.numpy()
        qd[:6] = np.array([0.2, -0.1, 0.05, 0.1, -0.2, 0.3], dtype=np.float32)
        starts = model.joint_qd_start.numpy()
        qd[int(starts[1])] = 0.8
        qd[int(starts[2])] = -0.45
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        momentum_before = _total_momentum(model, state)
        qd_before = state.joint_qd.numpy().copy()

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        joint_to_cid = solver._joint_constraints.joint_idx_to_cid.numpy()
        tree_joint_mask = solver._reduced_articulation.tree_joint_mask_np
        np.testing.assert_array_equal(joint_to_cid[tree_joint_mask], -1)
        self.assertGreaterEqual(int(joint_to_cid[loop_joint]), 0)
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state, output, None, None, 1.0 / 2000.0)
        wp.capture_launch(capture.graph)

        momentum_after = _total_momentum(model, output)
        np.testing.assert_allclose(momentum_after, momentum_before, rtol=0.0, atol=1.0e-5)
        self.assertLess(_loop_closure_error(model, output, loop_joint), 1.0e-4)
        self.assertGreater(float(np.linalg.norm(output.joint_qd.numpy() - qd_before)), 1.0e-3)

    def test_maximal_projected_floating_loop_is_physical_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("projected articulation tests require CUDA graph capture")

        model, loop_joint = _make_floating_triangle_loop(device)
        state = model.state()
        output = model.state()
        qd = state.joint_qd.numpy()
        qd[:6] = np.array([0.2, -0.1, 0.05, 0.1, -0.2, 0.3], dtype=np.float32)
        starts = model.joint_qd_start.numpy()
        qd[int(starts[1])] = 0.8
        qd[int(starts[2])] = -0.45
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        momentum_before = _total_momentum(model, state)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        self.assertIsNone(solver._maximal_tree_projector)
        self.assertIsNotNone(solver._reduced_articulation)
        self.assertTrue(solver._reduced_articulation.owned_joint_mask_np[loop_joint])

        with wp.ScopedCapture(device=device) as capture:
            solver.step(state, output, None, None, 1.0 / 2000.0)
        wp.capture_launch(capture.graph)

        np.testing.assert_allclose(_total_momentum(model, output), momentum_before, rtol=0.0, atol=1.0e-5)
        self.assertLess(_loop_closure_error(model, output, loop_joint), 1.0e-4)
        self.assertTrue(np.isfinite(output.body_q.numpy()).all())
        self.assertTrue(np.isfinite(output.body_qd.numpy()).all())

    def test_ball_prismatic_and_fixed_loop_rows_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        initial = np.array([0.5, -0.4, 0.3, 0.2, -0.1, 0.35], dtype=np.float32)
        joint_types = (newton.JointType.BALL, newton.JointType.PRISMATIC, newton.JointType.FIXED)
        for joint_type in joint_types:
            with self.subTest(joint_type=joint_type):
                model = _make_free_body_loop(device, joint_type)
                state = model.state()
                output = model.state()
                qd = state.joint_qd.numpy()
                qd[:6] = initial
                state.joint_qd.assign(qd)
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    substeps=1,
                    solver_iterations=2,
                    velocity_iterations=0,
                )
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state, output, None, None, 1.0 / 1000.0)
                wp.capture_launch(capture.graph)
                velocity = output.body_qd.numpy()[0]
                if joint_type == newton.JointType.BALL:
                    self.assertLess(float(np.linalg.norm(velocity[:3])), 4.5e-2)
                    np.testing.assert_allclose(velocity[3:], initial[3:], rtol=0.0, atol=5.0e-5)
                elif joint_type == newton.JointType.PRISMATIC:
                    self.assertAlmostEqual(float(velocity[0]), float(initial[0]), delta=5.0e-5)
                    self.assertLess(float(np.linalg.norm(velocity[1:])), 4.5e-2)
                else:
                    self.assertLess(float(np.linalg.norm(velocity)), 5.0e-2)

    def test_tiled_loop_response_handles_six_dof_roots(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        articulation_count = 64
        model = _make_free_body_loop_cluster(device, newton.JointType.BALL, articulation_count)
        state = model.state()
        output = model.state()
        initial = np.array([0.5, -0.4, 0.3, 0.2, -0.1, 0.35], dtype=np.float32)
        qd = state.joint_qd.numpy()
        qd_start = model.joint_qd_start.numpy()
        articulation_start = model.articulation_start.numpy()
        for joint in articulation_start[:articulation_count]:
            start = int(qd_start[joint])
            qd[start : start + 6] = initial
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=2,
            velocity_iterations=0,
        )
        self.assertEqual(solver._reduced_articulation.loop_system.color_count, 1)
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state, output, None, None, 1.0 / 1000.0)
        wp.capture_launch(capture.graph)

        velocity = output.body_qd.numpy()
        self.assertLess(float(np.max(np.linalg.norm(velocity[:, :3], axis=1))), 4.5e-2)
        expected_angular = np.broadcast_to(initial[3:], velocity[:, 3:].shape)
        np.testing.assert_allclose(velocity[:, 3:], expected_angular, rtol=0.0, atol=5.0e-4)

    def test_loaded_loop_at_rest_reports_no_velocity(self):
        """A truss closed by a loop joint hangs still under gravity, and reports so.

        Two links pinned to the world at both ends carry their weight through the loop
        rows. The relax sweeps must solve those rows rigidly: their softness only scales
        the position correction, and applied without it would leave a velocity in
        ``body_qd`` that the poses never integrate.
        """
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")
        blueprint = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
        points = [np.array((0.0, 0.0, 1.0)), np.array((0.5, 0.0, 1.3)), np.array((1.0, 0.0, 1.0))]
        centers = [0.5 * (points[0] + points[1]), 0.5 * (points[1] + points[2])]
        links = [
            blueprint.add_link(
                xform=wp.transform(tuple(center), wp.quat_identity()), mass=2.0, inertia=wp.mat33(np.eye(3) * 0.01)
            )
            for center in centers
        ]

        def pin(parent, child, point):
            parent_origin = np.zeros(3) if parent < 0 else centers[links.index(parent)]
            return blueprint.add_joint_revolute(
                parent=parent,
                child=child,
                axis=(0.0, 1.0, 0.0),
                parent_xform=wp.transform(tuple(point - parent_origin), wp.quat_identity()),
                child_xform=wp.transform(tuple(point - centers[links.index(child)]), wp.quat_identity()),
            )

        blueprint.add_articulation([pin(-1, links[0], points[0]), pin(links[0], links[1], points[1])])
        loop_joint = pin(-1, links[1], points[2])
        blueprint.joint_articulation[loop_joint] = -1
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
        builder.replicate(blueprint, world_count=4)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced", substeps=4, solver_iterations=8)
        self.assertEqual(solver._reduced_articulation.loop_system.count, 4)
        state0, state1, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state0)
        dt = 1.0 / 60.0
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, control, None, dt)
            solver.step(state1, state0, control, None, dt)
        for _ in range(60):
            wp.capture_launch(capture.graph)
        before = state0.body_q.numpy()[:, :3].copy()
        wp.capture_launch(capture.graph)
        moved = np.linalg.norm(state0.body_q.numpy()[:, :3] - before, axis=1).max()
        speed = np.linalg.norm(state0.body_qd.numpy()[:, :3], axis=1).max()
        # The truss is still to float32 resolution; before the fix it reported 2.8 mm/s.
        self.assertLess(moved, 1.0e-6)
        self.assertLess(speed, 1.0e-5)

    def test_revolute_four_bar_loop_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model, loop_joint = _make_four_bar_loop(device)
        state0 = model.state()
        state1 = model.state()
        qd = state0.joint_qd.numpy()
        starts = model.joint_qd_start.numpy()
        qd[int(starts[0])] = 1.0
        qd[int(starts[1])] = -1.0
        qd[int(starts[2])] = 1.0
        state0.joint_qd.assign(qd)
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)
        state1.joint_q.assign(state0.joint_q)
        state1.joint_qd.assign(state0.joint_qd)
        state1.body_q.assign(state0.body_q)
        state1.body_qd.assign(state0.body_qd)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        loop_cid = int(solver._joint_constraints.joint_idx_to_cid.numpy()[loop_joint])
        self.assertGreaterEqual(loop_cid, 0)
        self.assertEqual(int(solver.world._joint_pgs_enabled.numpy()[loop_cid]), 0)
        self.assertEqual(solver._reduced_articulation.loop_system.count, 1)

        control = model.control()
        dt = 1.0 / 1000.0
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, control, None, dt)
            solver.step(state1, state0, control, None, dt)
        for _ in range(100):
            wp.capture_launch(capture.graph)

        closure_error = _loop_closure_error(model, state0, loop_joint)
        self.assertLess(closure_error, 5.0e-4)
        self.assertTrue(np.all(np.isfinite(state0.joint_q.numpy())))
        self.assertGreater(abs(float(state0.joint_q.numpy()[0] - model.joint_q.numpy()[0])), 0.05)

    def test_contacting_four_bar_loop_remains_closed_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model, loop_joint = _make_contact_four_bar_loop(device)
        state0 = model.state()
        state1 = model.state()
        qd = state0.joint_qd.numpy()
        starts = model.joint_qd_start.numpy()
        qd[int(starts[0])] = 0.5
        qd[int(starts[1])] = -0.5
        qd[int(starts[2])] = 0.5
        state0.joint_qd.assign(qd)
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)
        state1.joint_q.assign(state0.joint_q)
        state1.joint_qd.assign(state0.joint_qd)
        state1.body_q.assign(state0.body_q)
        state1.body_qd.assign(state0.body_qd)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=8,
            velocity_iterations=1,
        )
        contacts = model.contacts()
        control = model.control()
        dt = 1.0 / 2000.0
        with wp.ScopedCapture(device=device) as capture:
            model.collide(state0, contacts)
            solver.step(state0, state1, control, contacts, dt)
            model.collide(state1, contacts)
            solver.step(
                state1,
                state0,
                control,
                contacts,
                dt,
                state_is_continuation=True,
            )
        for _ in range(64):
            wp.capture_launch(capture.graph)

        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertLess(_loop_closure_error(model, state0, loop_joint), 1.0e-3)
        self.assertTrue(np.isfinite(state0.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.joint_qd.numpy()).all())
        self.assertTrue(np.isfinite(state0.body_qd.numpy()).all())

        fk_state = model.state()
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, fk_state)
        np.testing.assert_allclose(state0.body_qd.numpy(), fk_state.body_qd.numpy(), atol=5.0e-5)

    def test_maximal_projected_contacting_loop_inside_graph(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("projected articulation tests require CUDA graph capture")

        model, loop_joint = _make_contact_four_bar_loop(device)
        state0 = model.state()
        state1 = model.state()
        qd = state0.joint_qd.numpy()
        starts = model.joint_qd_start.numpy()
        qd[int(starts[0])] = 0.5
        qd[int(starts[1])] = -0.5
        qd[int(starts[2])] = 0.5
        state0.joint_qd.assign(qd)
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)
        state1.joint_q.assign(state0.joint_q)
        state1.joint_qd.assign(state0.joint_qd)
        state1.body_q.assign(state0.body_q)
        state1.body_qd.assign(state0.body_qd)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="maximal_projected",
            substeps=1,
            solver_iterations=8,
            velocity_iterations=1,
        )
        self.assertIsNone(solver._maximal_tree_projector)
        self.assertIsNotNone(solver._reduced_articulation)
        self.assertTrue(solver._reduced_articulation.owned_joint_mask_np[loop_joint])

        contacts = model.contacts()
        control = model.control()
        dt = 1.0 / 2000.0
        with wp.ScopedCapture(device=device) as capture:
            model.collide(state0, contacts)
            solver.step(state0, state1, control, contacts, dt)
            model.collide(state1, contacts)
            solver.step(state1, state0, control, contacts, dt, state_is_continuation=True)
        for _ in range(64):
            wp.capture_launch(capture.graph)

        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertLess(_loop_closure_error(model, state0, loop_joint), 1.5e-3)
        self.assertTrue(np.isfinite(state0.body_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.body_qd.numpy()).all())

    def test_multi_world_revolute_loops_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        world_count = 8
        model, loop_joints = _make_four_bar_fleet(device, world_count)
        state0 = model.state()
        state1 = model.state()
        qd = state0.joint_qd.numpy()
        qd_start = model.joint_qd_start.numpy()
        articulation_start = model.articulation_start.numpy()
        for world in range(world_count):
            joint = int(articulation_start[world])
            speed = 0.5 + 0.1 * world
            qd[int(qd_start[joint])] = speed
            qd[int(qd_start[joint + 1])] = -speed
            qd[int(qd_start[joint + 2])] = speed
        state0.joint_qd.assign(qd)
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)
        state1.joint_q.assign(state0.joint_q)
        state1.joint_qd.assign(state0.joint_qd)
        state1.body_q.assign(state0.body_q)
        state1.body_qd.assign(state0.body_qd)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        self.assertEqual(solver._reduced_articulation.loop_system.count, world_count)
        joint_to_cid = solver._joint_constraints.joint_idx_to_cid.numpy()
        pgs_enabled = solver.world._joint_pgs_enabled.numpy()
        for loop_joint in loop_joints:
            self.assertEqual(int(pgs_enabled[int(joint_to_cid[loop_joint])]), 0)

        control = model.control()
        dt = 1.0 / 1000.0
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state0, state1, control, None, dt)
            solver.step(state1, state0, control, None, dt)
        for _ in range(50):
            wp.capture_launch(capture.graph)

        errors = np.array([_loop_closure_error(model, state0, int(joint)) for joint in loop_joints])
        self.assertLess(float(np.max(errors)), 5.0e-4)
        q = state0.joint_q.numpy()
        angles = np.array([q[int(model.joint_q_start.numpy()[start])] for start in articulation_start[:world_count]])
        self.assertGreater(float(np.ptp(angles)), 0.02)

    def test_many_articulations_per_world_use_parallel_loop_schedule(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        layouts = ((1, 64, 1, 1), (8, 8, 1, 1), (1, 32, 2, 2))
        for worlds, articulations_per_world, loop_copies, expected_colors in layouts:
            with self.subTest(
                worlds=worlds,
                articulations_per_world=articulations_per_world,
                loop_copies=loop_copies,
            ):
                model, loop_joints = _make_four_bar_clusters(
                    device,
                    worlds=worlds,
                    articulations_per_world=articulations_per_world,
                    loop_copies=loop_copies,
                )
                state0 = model.state()
                state1 = model.state()
                qd = state0.joint_qd.numpy()
                qd_start = model.joint_qd_start.numpy()
                articulation_start = model.articulation_start.numpy()
                for articulation, joint in enumerate(articulation_start[: model.articulation_count]):
                    speed = 0.5 + 0.01 * (articulation % 11)
                    qd[int(qd_start[joint])] = speed
                    qd[int(qd_start[joint + 1])] = -speed
                    qd[int(qd_start[joint + 2])] = speed
                state0.joint_qd.assign(qd)
                newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)
                state1.joint_q.assign(state0.joint_q)
                state1.joint_qd.assign(state0.joint_qd)
                state1.body_q.assign(state0.body_q)
                state1.body_qd.assign(state0.body_qd)
                initial_q = state0.joint_q.numpy().copy()

                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    substeps=1,
                    solver_iterations=4,
                    velocity_iterations=1,
                )
                loop_system = solver._reduced_articulation.loop_system
                self.assertEqual(loop_system.count, 64)
                self.assertEqual(loop_system.color_count, expected_colors)

                control = model.control()
                with wp.ScopedCapture(device=device) as capture:
                    solver.step(state0, state1, control, None, 1.0 / 1000.0)
                    solver.step(state1, state0, control, None, 1.0 / 1000.0)
                for _ in range(30):
                    wp.capture_launch(capture.graph)

                errors = np.array([_loop_closure_error(model, state0, int(joint)) for joint in loop_joints])
                self.assertLess(float(np.max(errors)), 5.0e-4)
                self.assertTrue(np.all(np.isfinite(state0.joint_q.numpy())))
                self.assertGreater(float(np.linalg.norm(state0.joint_q.numpy() - initial_q)), 0.05)

    def test_tree_loop_solve_closes_loop_rows(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA")

        # Two coincident loop joints per four-bar make the loop Delassus matrix singular; the
        # direct solve must still hold every loop row at its bias velocity, rigidly.
        model, _loop_joints = _make_four_bar_clusters(device, worlds=1, articulations_per_world=4, loop_copies=2)
        state0 = model.state()
        state1 = model.state()
        qd = state0.joint_qd.numpy()
        qd_start = model.joint_qd_start.numpy()
        for articulation, joint in enumerate(model.articulation_start.numpy()[: model.articulation_count]):
            qd[int(qd_start[joint]) : int(qd_start[joint]) + 3] = (0.7 + 0.1 * articulation, -0.4, 0.2)
        state0.joint_qd.assign(qd)
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        loop_system = solver._reduced_articulation.loop_system
        self.assertTrue(loop_system.contact_space)
        self.assertEqual(loop_system.max_tree_loops, 2)
        bodies = solver._reduced_articulation.bodies
        joints = loop_system.loop_joint.numpy()
        endpoints = (model.joint_parent.numpy()[joints] + 1, model.joint_child.numpy()[joints] + 1)

        def row_velocities():
            omega = bodies.angular_velocity.numpy()
            twist = np.concatenate([bodies.velocity.numpy() - np.cross(omega, bodies.position.numpy()), omega], 1)
            result = 0.0
            for side, wrench in enumerate((loop_system.row_wrench0, loop_system.row_wrench1)):
                side_twist = np.where((endpoints[side] > 0)[:, None], twist[endpoints[side]], 0.0)
                result = result + np.einsum("lrk,lk->lr", wrench.numpy(), side_twist)
            return result

        captured = {}
        solve = loop_system.solve

        def recording_solve(*args, **kwargs):
            if captured:
                solve(*args, **kwargs)
                return
            captured["multiplier"] = loop_system.multiplier.numpy().copy()
            captured["twists"] = (bodies.velocity.numpy().copy(), bodies.angular_velocity.numpy().copy())
            solve(*args, **kwargs)
            captured["solved"] = loop_system.multiplier.numpy().copy()
            captured["after"] = row_velocities()
            velocity, angular = captured["twists"]
            current = (bodies.velocity.numpy().copy(), bodies.angular_velocity.numpy().copy())
            bodies.velocity.assign(velocity)
            bodies.angular_velocity.assign(angular)
            captured["before"] = row_velocities()
            bodies.velocity.assign(current[0])
            bodies.angular_velocity.assign(current[1])
            captured["warmstart"] = kwargs["warmstart"]
            captured["bias"] = (
                loop_system.row_bias.numpy() if kwargs["use_bias"] else 0.0 * loop_system.row_bias.numpy()
            )

        loop_system.solve = recording_solve
        dt = 1.0 / 1000.0
        solver.step(state0, state1, model.control(), None, dt)
        self.assertTrue(captured["warmstart"])

        counts = loop_system.row_count.numpy()
        inverse = loop_system.inverse_mass.numpy()
        multiplier = captured["solved"]
        tree_start = loop_system.tree_start.numpy()
        tree_loops = loop_system.tree_loops.numpy()
        for tree in range(loop_system.tree_count):
            loops = tree_loops[tree_start[tree] : tree_start[tree + 1]]
            rows = [(s, l, r) for s, l in enumerate(loops) for r in range(counts[l]) if inverse[l, r, r] != 0.0]

            def gather(values, rows=rows):
                return np.array([values[l, r] for (_, l, r) in rows], dtype=np.float64)

            bias = gather(captured["bias"])
            solved = gather(multiplier)
            self.assertTrue(np.all(np.isfinite(solved)))
            # The rows end at their bias velocity: the solve is rigid, without softness.
            scale = float(np.max(np.abs(gather(captured["before"]))))
            residual = gather(captured["after"]) + bias
            self.assertLess(float(np.max(np.abs(residual))), 2.0e-3 * scale)

    def test_cached_impulse_response_matches_aba_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_floating_tree(device)
        state = model.state()
        solver = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        bridge = solver._reduced_articulation
        result = wp.zeros(4, dtype=wp.float32, device=device)
        response_result = wp.zeros(4, dtype=wp.spatial_vector, device=device)
        wrench0 = wp.spatial_vector(0.7, -0.2, 0.4, -0.3, 0.6, 0.1)
        wrench1 = wp.spatial_vector(-0.1, 0.8, -0.5, 0.2, -0.4, 0.9)
        with wp.ScopedCapture(device=device) as capture:
            bridge.import_step(state, model.control())
            bridge.begin_substep(0.0, split_dynamics=False)
            wp.launch(
                _compare_cached_impulse_response,
                dim=1,
                inputs=[solver.bodies, wp.int32(1), wrench0, result, response_result, wp.int32(0)],
                device=device,
            )
            wp.launch(
                _compare_cached_impulse_response,
                dim=1,
                inputs=[solver.bodies, wp.int32(2), wrench1, result, response_result, wp.int32(2)],
                device=device,
            )
        wp.capture_launch(capture.graph)

        values = result.numpy()
        responses = response_result.numpy()
        np.testing.assert_allclose(responses[[1, 3]], responses[[0, 2]], rtol=2.0e-5, atol=2.0e-6)
        np.testing.assert_allclose(values[[1, 3]], values[[0, 2]], rtol=2.0e-5, atol=2.0e-6)

    def test_generalized_contact_rows_match_aba_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_branched_tree(device)
        state = model.state()
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            reduced_backend="aba",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        bridge = solver._reduced_articulation
        block = bridge.contact_block_system
        self.assertEqual(block.contact_dof_width, 8)
        dof_count = int(model.joint_dof_count)
        wrench = wp.spatial_vector(0.7, -0.2, 0.4, -0.3, 0.6, 0.1)
        row_body = np.full(block.row_body.shape, 4, dtype=np.int32)
        rng = np.random.default_rng(20260702)
        row_wrench = rng.uniform(-0.8, 0.8, (*block.row_wrench.shape, 6)).astype(np.float32)
        row_wrench[0, 0] = np.asarray(wrench, dtype=np.float32)
        block.enabled.assign(np.ones(block.enabled.shape, dtype=np.int32))
        block.point_count.assign(np.full(block.point_count.shape, _POINTS_PER_PAGE, dtype=np.int32))
        block.row_count.assign(np.full(block.row_count.shape, 3 * _POINTS_PER_PAGE, dtype=np.int32))
        block.row_body.assign(row_body)
        block.row_wrench.assign(row_wrench)
        point_contact = np.arange(block.point_contact.size, dtype=np.int32).reshape(block.point_contact.shape)
        block.point_contact.assign(point_contact)
        probe_np = np.linspace(-0.35, 0.45, dof_count, dtype=np.float32)
        probe = wp.array(probe_np, device=device)
        exact_response = wp.zeros(dof_count, dtype=wp.float32, device=device)
        virtual_work = wp.zeros(2, dtype=wp.float32, device=device)
        reference_jacobian = wp.zeros(
            (1, block.row_wrench.shape[1], block.contact_dof_width),
            dtype=wp.float32,
            device=device,
        )
        reference_response = wp.zeros_like(reference_jacobian)
        assert block.packed_jacobian is not None
        assert block.packed_response is not None

        with wp.ScopedCapture(device=device) as capture:
            bridge.import_step(state, model.control())
            bridge.begin_substep(0.0, split_dynamics=False)
            wp.launch(
                _build_generalized_contact_rows_kernel,
                dim=(1, block.row_wrench.shape[1]),
                inputs=[
                    solver.bodies,
                    block.enabled,
                    block.point_count,
                    block.row_body,
                    block.row_wrench,
                ],
                outputs=[
                    reference_jacobian,
                    reference_response,
                    block.aba_joint_work,
                    block.aba_body_response,
                ],
                device=device,
            )
            wp.launch(
                _build_packed_generalized_contact_rows_kernel,
                dim=(1, block.row_wrench.shape[1]),
                inputs=[
                    solver.bodies,
                    block.enabled,
                    block.point_count,
                    block.row_count,
                    block.row_body,
                    block.row_wrench,
                    block.row_body_pair,
                    block.row_wrench_pair,
                    block.point_contact,
                    solver.world._contact_container,
                    block.max_page_count,
                    block.page_index,
                    wp.bool(True),
                    block.packed_previous_row_body,
                    block.packed_previous_row_body_pair,
                ],
                outputs=[
                    block.packed_jacobian,
                    block.packed_response,
                    block.aba_joint_work,
                    block.aba_body_response,
                ],
                device=device,
            )
            wp.launch_tiled(
                _transpose_generalized_contact_response_kernel,
                dim=[_RESPONSE_TILES_PER_ARTICULATION],
                block_dim=_RESPONSE_TILE,
                inputs=[
                    solver.bodies,
                    block.enabled,
                    block.point_count,
                    block.row_count,
                    block.page_index,
                    block.max_page_count,
                    wp.bool(True),
                    block.aba_joint_work,
                ],
                outputs=[block.packed_response],
                device=device,
            )
            wp.launch(
                _compare_generalized_contact_row,
                dim=1,
                inputs=[
                    solver.bodies,
                    wp.int32(5),
                    wrench,
                    reference_jacobian,
                    probe,
                    exact_response,
                    virtual_work,
                ],
                device=device,
            )
        wp.capture_launch(capture.graph)

        np.testing.assert_allclose(
            reference_response.numpy()[0, 0, :dof_count],
            exact_response.numpy(),
            rtol=2.0e-5,
            atol=2.0e-6,
        )
        np.testing.assert_array_equal(
            block.packed_jacobian.numpy()[0, :dof_count],
            reference_jacobian.numpy()[0, 0, :dof_count],
        )
        np.testing.assert_array_equal(
            block.packed_response.numpy()[: block.row_wrench.shape[1], :dof_count],
            reference_response.numpy()[0, :, :dof_count],
        )
        np.testing.assert_allclose(virtual_work.numpy()[1], virtual_work.numpy()[0], rtol=2.0e-5, atol=2.0e-6)
        jacobian_row = block.packed_jacobian.numpy()[0, :dof_count]
        response_row = block.packed_response.numpy()[0, :dof_count]
        expected_effective_mass = 1.0 / float(np.dot(jacobian_row, response_row))
        actual_effective_mass = float(contact_tile_rows_numpy(solver.world._contact_container, "derived")[0, 0])
        self.assertAlmostEqual(actual_effective_mass, expected_effective_mass, delta=2.0e-5)

        # Reuse the same cached rows with different source paths. The packed
        # builder must clear every DOF from the prior path before writing the
        # new sparse path, including when the path becomes shorter.
        changed_row_body = rng.integers(0, int(model.body_count), size=block.row_body.shape, dtype=np.int32)
        block.row_body.assign(changed_row_body)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(
            block.packed_jacobian.numpy()[: block.row_wrench.shape[1], :dof_count],
            reference_jacobian.numpy()[0, :, :dof_count],
        )
        np.testing.assert_array_equal(
            block.packed_response.numpy()[: block.row_wrench.shape[1], :dof_count],
            reference_response.numpy()[0, :, :dof_count],
        )

    def test_patch_contact_depth_rows_match_scalar_for_all_topology_widths(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        for child_count, expected_tile_width in ((7, 8), (15, 16), (31, 32)):
            with self.subTest(tile_width=expected_tile_width):
                model = _make_wide_tree(device, child_count)
                state = model.state()
                solver = newton.solvers.SolverPhoenX(
                    model,
                    reduced_backend="aba",
                    joint_mode="reduced",
                    contact_friction_model="patch",
                    substeps=1,
                    solver_iterations=1,
                    velocity_iterations=0,
                )
                bridge = solver._reduced_articulation
                block = bridge.contact_block_system
                self.assertEqual(bridge.system.advance_tile_width, expected_tile_width)
                self.assertIsNotNone(block.build_patch_rows_warp_kernel)
                assert block.packed_jacobian is not None
                assert block.packed_response is not None

                active_rows = 72
                dof_count = int(model.joint_dof_count)
                rng = np.random.default_rng(20260727 + child_count)
                block.enabled.assign(np.ones(block.enabled.shape, dtype=np.int32))
                block.point_count.assign(np.full(block.point_count.shape, active_rows // 3, dtype=np.int32))
                block.row_count.assign(np.full(block.row_count.shape, active_rows, dtype=np.int32))
                block.row_body.assign(rng.integers(0, int(model.body_count), size=block.row_body.shape, dtype=np.int32))
                block.row_wrench.assign(rng.uniform(-0.8, 0.8, (*block.row_wrench.shape, 6)).astype(np.float32))
                block.packed_previous_row_body.fill_(-1)

                reference_jacobian = wp.zeros_like(block.packed_jacobian)
                reference_response = wp.zeros_like(block.packed_response)
                reference_joint_work = wp.zeros_like(block.aba_joint_work)
                reference_body_response = wp.zeros_like(block.aba_body_response)
                reference_previous_row_body = wp.full(
                    block.packed_previous_row_body.shape, -1, dtype=wp.int32, device=device
                )
                reference_previous_row_body_pair = wp.full_like(reference_previous_row_body, value=-1)
                reference_kernel = _get_build_packed_rows_kernel(True)

                with wp.ScopedCapture(device=device) as capture:
                    bridge.import_step(state, model.control())
                    bridge.begin_substep(0.0, split_dynamics=False)
                    wp.launch(
                        reference_kernel,
                        dim=(1, block.row_wrench.shape[1]),
                        block_dim=block.row_wrench.shape[1],
                        inputs=[
                            solver.bodies,
                            block.enabled,
                            block.point_count,
                            block.row_count,
                            block.row_body,
                            block.row_wrench,
                            block.row_body_pair,
                            block.row_wrench_pair,
                            block.point_contact,
                            solver.world._contact_container,
                            block.max_page_count,
                            block.page_index,
                            wp.bool(True),
                            reference_previous_row_body,
                            reference_previous_row_body_pair,
                        ],
                        outputs=[
                            reference_jacobian,
                            reference_response,
                            reference_joint_work,
                            reference_body_response,
                        ],
                        device=device,
                    )
                    wp.launch_tiled(
                        _transpose_generalized_contact_response_kernel,
                        dim=[_RESPONSE_TILES_PER_ARTICULATION],
                        block_dim=_RESPONSE_TILE,
                        inputs=[
                            solver.bodies,
                            block.enabled,
                            block.point_count,
                            block.row_count,
                            block.page_index,
                            block.max_page_count,
                            wp.bool(True),
                            reference_joint_work,
                        ],
                        outputs=[reference_response],
                        device=device,
                    )
                    wp.launch(
                        block.build_patch_rows_warp_kernel,
                        dim=(1, block.row_wrench.shape[1] * expected_tile_width),
                        block_dim=128,
                        inputs=[
                            solver.bodies,
                            block.enabled,
                            block.row_count,
                            block.row_body,
                            block.row_wrench,
                            block.max_page_count,
                            block.page_index,
                            wp.bool(True),
                            wp.int32(bridge.system.advance_max_depth),
                            wp.int32(expected_tile_width),
                            bridge.system.advance_articulation_depth_start,
                            bridge.system.advance_articulation_depth_joint,
                            bridge.system.advance_joint_parent_lane,
                            block.packed_previous_row_body,
                        ],
                        outputs=[block.packed_jacobian, block.packed_response, block.aba_joint_work],
                        device=device,
                    )
                    wp.launch_tiled(
                        _transpose_generalized_contact_response_kernel,
                        dim=[_RESPONSE_TILES_PER_ARTICULATION],
                        block_dim=_RESPONSE_TILE,
                        inputs=[
                            solver.bodies,
                            block.enabled,
                            block.point_count,
                            block.row_count,
                            block.page_index,
                            block.max_page_count,
                            wp.bool(True),
                            block.aba_joint_work,
                        ],
                        outputs=[block.packed_response],
                        device=device,
                    )
                wp.capture_launch(capture.graph)

                np.testing.assert_array_equal(
                    block.packed_jacobian.numpy()[:active_rows, :dof_count],
                    reference_jacobian.numpy()[:active_rows, :dof_count],
                )
                np.testing.assert_array_equal(
                    block.packed_response.numpy()[:active_rows, :dof_count],
                    reference_response.numpy()[:active_rows, :dof_count],
                )

    def test_contact_block_selects_smallest_dof_width_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        for dof_count in range(1, 65):
            self.assertEqual(_aligned_contact_dof_width(dof_count), 4 * ((dof_count + 3) // 4))
        self.assertEqual(_aligned_contact_dof_width(65), 64)

        for child_count, expected_width in ((2, 4), (34, 36), (62, 64)):
            with self.subTest(expected_width=expected_width):
                model = _make_wide_tree(device, child_count)
                state = model.state()
                output = model.state()
                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    substeps=1,
                    solver_iterations=1,
                    velocity_iterations=0,
                )
                block = solver._reduced_articulation.contact_block_system
                self.assertEqual(block.contact_dof_width, expected_width)
                self.assertEqual(block.aba_body_response.shape[0], model.joint_count)
                self.assertEqual(block.aba_joint_work.shape[0], model.joint_dof_count)
                self.assertEqual(block.packed_jacobian.shape, (2 * 96, model.joint_dof_count))
                self.assertEqual(block.packed_response.shape, (2 * 96, model.joint_dof_count))
                contacts = model.contacts()
                with wp.ScopedCapture(device=device) as capture:
                    model.collide(state, contacts)
                    solver.step(state, output, None, contacts, 1.0 / 1000.0)
                wp.capture_launch(capture.graph)
                self.assertTrue(np.isfinite(output.joint_q.numpy()).all())
                self.assertTrue(np.isfinite(output.joint_qd.numpy()).all())

    def test_deferred_contact_response_matches_aba_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_floating_tree(device)
        state = model.state()
        solver = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        bridge = solver._reduced_articulation
        exact_twist = wp.zeros(1, dtype=wp.spatial_vector, device=device)
        deferred_twist = wp.zeros(1, dtype=wp.spatial_vector, device=device)
        exact_qd = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=device)
        initial_qd = bridge.system.joint_qd_internal.numpy().copy()
        point = wp.vec3(0.45, -0.2, 0.35)
        impulse = wp.vec3(-0.7, 0.4, -0.3)
        with wp.ScopedCapture(device=device) as capture:
            bridge.import_step(state, model.control())
            bridge.begin_substep(0.0, split_dynamics=False)
            wp.launch(
                _compare_deferred_contact_response,
                dim=1,
                inputs=[
                    solver.bodies,
                    wp.int32(2),
                    point,
                    impulse,
                    exact_twist,
                    deferred_twist,
                    exact_qd,
                ],
                device=device,
            )
        wp.capture_launch(capture.graph)

        np.testing.assert_allclose(deferred_twist.numpy(), exact_twist.numpy(), rtol=2.0e-5, atol=2.0e-6)
        np.testing.assert_allclose(
            bridge.system.joint_qd_internal.numpy() - initial_qd,
            exact_qd.numpy(),
            rtol=2.0e-5,
            atol=2.0e-6,
        )

    def test_spatial_wrench_pair_conserves_momentum_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_floating_tree(device)
        state = model.state()
        control = model.control()
        solver = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        bridge = solver._reduced_articulation
        self.assertIsNotNone(bridge)
        momentum_before = _total_momentum(model, state)

        with wp.ScopedCapture(device=device) as capture:
            bridge.import_step(state, control)
            bridge.begin_substep(0.0, split_dynamics=False)
            wp.launch(
                _apply_internal_wrench_pair,
                dim=1,
                inputs=[solver.bodies, wp.int32(1), wp.int32(2), wp.vec3(0.3, -0.2, 0.4)],
                device=device,
            )
            bridge.end_substep(0.0, split_dynamics=False)
        wp.capture_launch(capture.graph)

        momentum_after = _total_momentum(model, bridge.state)
        np.testing.assert_allclose(momentum_after, momentum_before, rtol=0.0, atol=1.0e-5)
        self.assertGreater(float(np.linalg.norm(bridge.state.joint_qd.numpy())), 1.0e-4)

    def test_valid_kinematics_import_matches_fk_import_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_branched_tree(device)
        state_fk = model.state()
        state_valid = model.state()
        qd = np.linspace(-0.35, 0.45, int(model.joint_dof_count), dtype=np.float32)
        for state in (state_fk, state_valid):
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        output_fk = model.state()
        output_valid = model.state()
        control = model.control()
        control.joint_f.assign(np.linspace(0.4, -0.3, int(model.joint_dof_count), dtype=np.float32))
        solver_fk = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        solver_valid = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        dt = 1.0 / 240.0

        with wp.ScopedCapture(device=device) as capture:
            solver_fk.step(state_fk, output_fk, control, None, dt)
            solver_valid.step(
                state_valid,
                output_valid,
                control,
                None,
                dt,
                state_kinematics_valid=True,
            )
        wp.capture_launch(capture.graph)

        np.testing.assert_allclose(output_valid.joint_q.numpy(), output_fk.joint_q.numpy(), rtol=0.0, atol=2.0e-6)
        np.testing.assert_allclose(output_valid.joint_qd.numpy(), output_fk.joint_qd.numpy(), rtol=0.0, atol=2.0e-6)
        np.testing.assert_allclose(output_valid.body_q.numpy(), output_fk.body_q.numpy(), rtol=0.0, atol=2.0e-6)
        np.testing.assert_allclose(output_valid.body_qd.numpy(), output_fk.body_qd.numpy(), rtol=0.0, atol=2.0e-6)

    def test_warp_advance_matches_serial_on_branched_tree_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_branched_tree(device)
        state_serial = model.state()
        state_warp = model.state()
        output_serial = model.state()
        output_warp = model.state()
        qd = np.linspace(-0.45, 0.55, int(model.joint_dof_count), dtype=np.float32)
        body_f = np.linspace(-0.7, 0.9, int(model.body_count) * 6, dtype=np.float32).reshape(-1, 6)
        for state in (state_serial, state_warp):
            state.joint_qd.assign(qd)
            state.body_f.assign(body_f)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        control = model.control()
        control.joint_f.assign(np.linspace(0.6, -0.4, int(model.joint_dof_count), dtype=np.float32))
        serial = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        warp = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=0,
        )
        serial._reduced_articulation.system.use_warp_advance = False
        serial._reduced_articulation.system.use_warp_kinematics = False
        serial._reduced_articulation.system.use_warp_publish = False
        warp._reduced_articulation.system.use_warp_kinematics = True
        warp._reduced_articulation.system.use_warp_publish = True
        dt = 1.0 / 240.0

        with wp.ScopedCapture(device=device) as serial_capture:
            serial.step(state_serial, output_serial, control, None, dt)
            serial.step(output_serial, state_serial, control, None, dt)
        with wp.ScopedCapture(device=device) as warp_capture:
            warp.step(state_warp, output_warp, control, None, dt)
            warp.step(output_warp, state_warp, control, None, dt)
        for _ in range(16):
            wp.capture_launch(serial_capture.graph)
            wp.capture_launch(warp_capture.graph)

        np.testing.assert_allclose(state_warp.joint_qd.numpy(), state_serial.joint_qd.numpy(), rtol=2.0e-6, atol=2.0e-6)
        np.testing.assert_allclose(state_warp.joint_q.numpy(), state_serial.joint_q.numpy(), rtol=2.0e-6, atol=2.0e-6)
        np.testing.assert_allclose(state_warp.body_qd.numpy(), state_serial.body_qd.numpy(), rtol=2.0e-6, atol=2.0e-6)

    def test_subwarp_kinematics_advance_and_publish_match_serial_for_all_topology_widths(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        for child_count, expected_tile_width in ((7, 8), (9, 16), (17, 32), (62, 32)):
            with self.subTest(tile_width=expected_tile_width):
                model = _make_wide_tree(device, child_count)
                state_serial = model.state()
                state_warp = model.state()
                output_serial = model.state()
                output_warp = model.state()
                qd = np.linspace(-0.35, 0.45, int(model.joint_dof_count), dtype=np.float32)
                body_f = np.linspace(-0.5, 0.7, int(model.body_count) * 6, dtype=np.float32).reshape(-1, 6)
                for state in (state_serial, state_warp):
                    state.joint_qd.assign(qd)
                    state.body_f.assign(body_f)
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

                control = model.control()
                control.joint_f.assign(np.linspace(0.4, -0.3, int(model.joint_dof_count), dtype=np.float32))
                serial = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    substeps=1,
                    solver_iterations=1,
                    velocity_iterations=0,
                )
                warp = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    substeps=1,
                    solver_iterations=1,
                    velocity_iterations=0,
                )
                serial._reduced_articulation.system.use_warp_advance = False
                serial._reduced_articulation.system.use_warp_kinematics = False
                serial._reduced_articulation.system.use_warp_publish = False
                warp._reduced_articulation.system.use_warp_factor = True
                self.assertEqual(warp._reduced_articulation.system.advance_tile_width, expected_tile_width)
                self.assertEqual(warp._reduced_articulation.system.use_warp_advance, child_count <= 31)
                self.assertTrue(warp._reduced_articulation.system.use_warp_publish)
                dt = 1.0 / 240.0

                with wp.ScopedCapture(device=device) as serial_capture:
                    serial.step(state_serial, output_serial, control, None, dt)
                    serial.step(output_serial, state_serial, control, None, dt)
                with wp.ScopedCapture(device=device) as warp_capture:
                    warp.step(state_warp, output_warp, control, None, dt)
                    warp.step(output_warp, state_warp, control, None, dt)
                for _ in range(4):
                    wp.capture_launch(serial_capture.graph)
                    wp.capture_launch(warp_capture.graph)

                np.testing.assert_allclose(
                    state_warp.joint_qd.numpy(),
                    state_serial.joint_qd.numpy(),
                    rtol=2.0e-6,
                    atol=2.0e-6,
                )
                np.testing.assert_allclose(
                    state_warp.joint_q.numpy(),
                    state_serial.joint_q.numpy(),
                    rtol=2.0e-6,
                    atol=2.0e-6,
                )
                np.testing.assert_allclose(
                    state_warp.body_qd.numpy(),
                    state_serial.body_qd.numpy(),
                    rtol=2.0e-6,
                    atol=2.0e-6,
                )

    def test_common_solver_api_matches_featherstone_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_mixed_tree(device)
        state_phoenx = model.state()
        state_featherstone = model.state()
        output_phoenx = model.state()
        output_featherstone = model.state()
        q = state_phoenx.joint_q.numpy()
        q[0] = 0.35
        q[1] = 0.12
        q[2:6] = np.asarray(wp.quat_rpy(0.2, -0.15, 0.3), dtype=np.float32)
        qd = np.array([0.3, -0.2, 0.1, -0.15, 0.25], dtype=np.float32)
        state_phoenx.joint_q.assign(q)
        state_phoenx.joint_qd.assign(qd)
        state_featherstone.joint_q.assign(q)
        state_featherstone.joint_qd.assign(qd)
        newton.eval_fk(model, state_phoenx.joint_q, state_phoenx.joint_qd, state_phoenx)
        newton.eval_fk(model, state_featherstone.joint_q, state_featherstone.joint_qd, state_featherstone)

        control = model.control()
        control.joint_f.assign(np.array([0.7, -0.4, 0.2, -0.3, 0.5], dtype=np.float32))
        phoenx = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=1,
        )
        featherstone = newton.solvers.SolverFeatherstone(model)
        dt = 1.0 / 240.0

        with wp.ScopedCapture(device=device) as capture_phoenx:
            phoenx.step(state_phoenx, output_phoenx, control, None, dt)
        wp.capture_launch(capture_phoenx.graph)
        with wp.ScopedCapture(device=device) as capture_featherstone:
            featherstone.step(state_featherstone, output_featherstone, control, None, dt)
        wp.capture_launch(capture_featherstone.graph)

        np.testing.assert_allclose(
            output_phoenx.joint_qd.numpy(), output_featherstone.joint_qd.numpy(), rtol=3.0e-4, atol=3.0e-5
        )
        np.testing.assert_allclose(
            output_phoenx.joint_q.numpy(), output_featherstone.joint_q.numpy(), rtol=3.0e-4, atol=3.0e-5
        )
        np.testing.assert_allclose(
            output_phoenx.body_q.numpy(), output_featherstone.body_q.numpy(), rtol=3.0e-4, atol=3.0e-5
        )

    def test_floating_common_solver_api_matches_featherstone_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_floating_tree(device)
        state_phoenx = model.state()
        state_featherstone = model.state()
        output_phoenx = model.state()
        output_featherstone = model.state()
        q = state_phoenx.joint_q.numpy()
        q[:3] = np.array([0.2, -0.1, 0.4], dtype=np.float32)
        q[3:7] = np.asarray(wp.quat_rpy(0.2, -0.1, 0.3), dtype=np.float32)
        q[7] = 0.25
        qd = np.array([0.4, -0.2, 0.15, 0.3, -0.1, 0.2, -0.35], dtype=np.float32)
        body_f = np.array(
            [
                [0.3, -0.2, 0.1, -0.15, 0.25, 0.05],
                [-0.1, 0.15, -0.05, 0.2, -0.1, 0.3],
            ],
            dtype=np.float32,
        )
        for state in (state_phoenx, state_featherstone):
            state.joint_q.assign(q)
            state.joint_qd.assign(qd)
            state.body_f.assign(body_f)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        control = model.control()
        control.joint_f.assign(np.array([0.2, -0.1, 0.15, -0.3, 0.25, 0.1, 0.6], dtype=np.float32))
        phoenx = newton.solvers.SolverPhoenX(
            model, joint_mode="reduced", substeps=1, solver_iterations=1, velocity_iterations=1
        )
        featherstone = newton.solvers.SolverFeatherstone(model)
        dt = 1.0 / 240.0

        with wp.ScopedCapture(device=device) as capture_phoenx:
            phoenx.step(state_phoenx, output_phoenx, control, None, dt)
        wp.capture_launch(capture_phoenx.graph)
        with wp.ScopedCapture(device=device) as capture_featherstone:
            featherstone.step(state_featherstone, output_featherstone, control, None, dt)
        wp.capture_launch(capture_featherstone.graph)

        # PhoenX projects the floating-base rigid-motion coordinates after
        # configuration drift to preserve world momentum. Featherstone uses
        # an unprojected semi-implicit update, so generalized velocities are
        # expected to differ slightly while poses remain much closer.
        np.testing.assert_allclose(
            output_phoenx.joint_qd.numpy(), output_featherstone.joint_qd.numpy(), rtol=2.5e-3, atol=8.0e-5
        )
        np.testing.assert_allclose(
            output_phoenx.joint_q.numpy(), output_featherstone.joint_q.numpy(), rtol=6.0e-4, atol=6.0e-5
        )
        np.testing.assert_allclose(
            output_phoenx.body_q.numpy(), output_featherstone.body_q.numpy(), rtol=6.0e-4, atol=6.0e-5
        )

    def test_multi_world_common_api_matches_featherstone_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        world_count = 8
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
        builder.replicate(_make_mixed_tree_builder(), world_count=world_count)
        model = builder.finalize(device=device)
        state_phoenx = model.state()
        state_featherstone = model.state()
        output_phoenx = model.state()
        output_featherstone = model.state()

        q = state_phoenx.joint_q.numpy().reshape(world_count, -1)
        qd = state_phoenx.joint_qd.numpy().reshape(world_count, -1)
        for world in range(world_count):
            scale = float(world + 1) / float(world_count)
            q[world, 0] = 0.3 * scale
            q[world, 1] = -0.1 * scale
            q[world, 2:6] = np.asarray(wp.quat_rpy(0.1 * scale, -0.2 * scale, 0.15 * scale))
            qd[world] = np.array([0.2, -0.1, 0.05, -0.15, 0.25], dtype=np.float32) * scale
        for state in (state_phoenx, state_featherstone):
            state.joint_q.assign(q.reshape(-1))
            state.joint_qd.assign(qd.reshape(-1))
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        control = model.control()
        joint_f = np.empty((world_count, 5), dtype=np.float32)
        for world in range(world_count):
            scale = float(world + 1) / float(world_count)
            joint_f[world] = np.array([0.6, -0.3, 0.2, -0.4, 0.1], dtype=np.float32) * scale
        control.joint_f.assign(joint_f.reshape(-1))
        phoenx = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=1,
            velocity_iterations=1,
        )
        featherstone = newton.solvers.SolverFeatherstone(model)
        dt = 1.0 / 240.0

        with wp.ScopedCapture(device=device) as capture_phoenx:
            phoenx.step(state_phoenx, output_phoenx, control, None, dt)
        wp.capture_launch(capture_phoenx.graph)
        with wp.ScopedCapture(device=device) as capture_featherstone:
            featherstone.step(state_featherstone, output_featherstone, control, None, dt)
        wp.capture_launch(capture_featherstone.graph)

        np.testing.assert_allclose(
            output_phoenx.joint_qd.numpy(), output_featherstone.joint_qd.numpy(), rtol=4.0e-4, atol=4.0e-5
        )
        np.testing.assert_allclose(
            output_phoenx.joint_q.numpy(), output_featherstone.joint_q.numpy(), rtol=4.0e-4, atol=4.0e-5
        )
        np.testing.assert_allclose(
            output_phoenx.body_q.numpy(), output_featherstone.body_q.numpy(), rtol=4.0e-4, atol=4.0e-5
        )

    def test_self_contact_conserves_spatial_momentum_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        # The articulated-body path solves the links' contact in the fallback, the fused
        # dense substep as a row between two root paths.
        for backend in ("aba", "auto"):
            with self.subTest(backend=backend):
                model = _make_self_contact_model(device)
                state = model.state()
                output = model.state()
                qd = state.joint_qd.numpy()
                qd[0] = 0.4
                qd[1] = -0.15
                qd[5] = 0.2
                qd[6] = -0.3
                qd[7] = 0.25
                state.joint_qd.assign(qd)
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)

                solver = newton.solvers.SolverPhoenX(
                    model,
                    joint_mode="reduced",
                    reduced_backend=backend,
                    substeps=1,
                    solver_iterations=8,
                    velocity_iterations=0,
                )
                contacts = model.contacts()
                momentum_before = _total_momentum(model, state)
                dt = 1.0 / 2000.0

                with wp.ScopedCapture(device=device) as capture:
                    model.collide(state, contacts)
                    solver.step(state, output, None, contacts, dt)
                wp.capture_launch(capture.graph)

                self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
                articulation = solver._reduced_articulation
                if backend == "aba":
                    self.assertFalse(articulation.contact_block_system._skip_fallback_coloring)
                else:
                    self.assertIsNotNone(articulation.fused_substep)
                    self.assertTrue(articulation.contact_block_system.internal_rows)
                momentum_after = _total_momentum(model, output)
                np.testing.assert_allclose(momentum_after, momentum_before, rtol=0.0, atol=1.0e-5)

                fk_state = model.state()
                newton.eval_fk(model, output.joint_q, output.joint_qd, fk_state)
                np.testing.assert_allclose(output.body_qd.numpy(), fk_state.body_qd.numpy(), atol=2.0e-5)

    def test_packed_self_contact_matches_world_serial_fallback_under_graph_capture(self):
        """Match packed two-link self-contact to the serial fallback.

        Both paths solve the same rows in different floating-point order, so
        they agree to rounding rather than bitwise.
        """

        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_self_contact_model(device, worlds=4)
        state_colored = model.state()
        output_colored = model.state()
        state_serial = model.state()
        output_serial = model.state()
        qd = state_colored.joint_qd.numpy().reshape(4, -1)
        qd[:, 0] = np.array([0.4, -0.2, 0.1, -0.3], dtype=np.float32)
        qd[:, 6] = np.array([-0.3, 0.25, -0.15, 0.2], dtype=np.float32)
        state_colored.joint_qd.assign(qd.reshape(-1))
        state_serial.joint_qd.assign(qd.reshape(-1))
        newton.eval_fk(model, state_colored.joint_q, state_colored.joint_qd, state_colored)
        newton.eval_fk(model, state_serial.joint_q, state_serial.joint_qd, state_serial)

        solver_colored = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            reduced_backend="aba",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        solver_serial = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            reduced_backend="aba",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        colored_block = solver_colored._reduced_articulation.contact_block_system
        serial_block = solver_serial._reduced_articulation.contact_block_system
        colored_block._solve_fallback_by_world = False
        colored_block.packed_internal_contacts = True
        serial_block.packed_internal_contacts = False
        serial_block._solve_fallback_by_world = True
        contacts_colored = model.contacts()
        contacts_serial = model.contacts()

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state_colored, contacts_colored)
            solver_colored.step(state_colored, output_colored, None, contacts_colored, 1.0 / 2000.0)
            model.collide(state_serial, contacts_serial)
            solver_serial.step(state_serial, output_serial, None, contacts_serial, 1.0 / 2000.0)
        wp.capture_launch(capture.graph)

        packed_sections = colored_block.schedule_section_end.numpy()
        serial_sections = serial_block.schedule_section_end.numpy()
        self.assertGreater(int(packed_sections[model.articulation_count - 1]), 0)
        self.assertEqual(int(serial_sections[model.articulation_count - 1]), 0)
        self.assertEqual(int(colored_block.fallback_count.numpy()[0]), 0)
        self.assertEqual(int(serial_block.fallback_count.numpy()[0]), 0)
        contact_count = int(contacts_colored.rigid_contact_count.numpy()[0])
        normal_impulse_colored = solver_colored.world._contact_container.impulses.numpy()[0, :contact_count]
        normal_impulse_serial = solver_serial.world._contact_container.impulses.numpy()[0, :contact_count]
        # A loaded contact keeps the comparison meaningful.
        self.assertGreater(float(normal_impulse_serial.max()), 0.1)
        np.testing.assert_allclose(normal_impulse_colored, normal_impulse_serial, rtol=1.0e-4, atol=1.0e-6)
        np.testing.assert_allclose(output_serial.joint_q.numpy(), output_colored.joint_q.numpy(), rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(
            output_serial.joint_qd.numpy(), output_colored.joint_qd.numpy(), rtol=0.0, atol=2.0e-5
        )
        np.testing.assert_allclose(output_serial.body_q.numpy(), output_colored.body_q.numpy(), rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(output_serial.body_qd.numpy(), output_colored.body_qd.numpy(), rtol=0.0, atol=2.0e-5)

    def test_world_serial_fallback_matches_colored_mixed_body_contacts(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_mixed_reduced_maximal_ground_model(device, worlds=4, interacting=True)
        state_colored = model.state()
        output_colored = model.state()
        state_serial = model.state()
        output_serial = model.state()
        newton.eval_fk(model, state_colored.joint_q, state_colored.joint_qd, state_colored)
        newton.eval_fk(model, state_serial.joint_q, state_serial.joint_qd, state_serial)

        solver_colored = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            reduced_backend="aba",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        solver_serial = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            reduced_backend="aba",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        colored_block = solver_colored._reduced_articulation.contact_block_system
        serial_block = solver_serial._reduced_articulation.contact_block_system
        colored_block._solve_fallback_by_world = False
        serial_block._solve_fallback_by_world = True
        contacts_colored = model.contacts()
        contacts_serial = model.contacts()

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state_colored, contacts_colored)
            solver_colored.step(state_colored, output_colored, None, contacts_colored, 1.0 / 2000.0)
            model.collide(state_serial, contacts_serial)
            solver_serial.step(state_serial, output_serial, None, contacts_serial, 1.0 / 2000.0)
        wp.capture_launch(capture.graph)

        self.assertGreaterEqual(int(contacts_colored.rigid_contact_count.numpy()[0]), 12)
        self.assertGreater(int(colored_block.fallback_count.numpy()[0]), 0)
        self.assertEqual(int(serial_block.fallback_count.numpy()[0]), 0)
        np.testing.assert_array_equal(output_serial.joint_q.numpy(), output_colored.joint_q.numpy())
        np.testing.assert_array_equal(output_serial.joint_qd.numpy(), output_colored.joint_qd.numpy())
        np.testing.assert_array_equal(output_serial.body_q.numpy(), output_colored.body_q.numpy())
        np.testing.assert_array_equal(output_serial.body_qd.numpy(), output_colored.body_qd.numpy())

    def test_reduced_contacts_honor_prepare_refresh_stride_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_grounded_articulation_cluster(device, worlds=1, articulations_per_world=1)
        state = model.state()
        output = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            joint_mode="reduced",
            substeps=3,
            solver_iterations=2,
            velocity_iterations=1,
            prepare_refresh_stride=2,
        )
        contacts = model.contacts()
        block = solver._reduced_articulation.contact_block_system
        original_solve = block.solve
        prepare_flags = []

        def record_solve(*args, **kwargs):
            prepare_flags.append(bool(kwargs["prepare"]))
            return original_solve(*args, **kwargs)

        block.solve = record_solve
        try:
            with wp.ScopedCapture(device=device) as capture:
                model.collide(state, contacts)
                solver.step(state, output, None, contacts, 1.0 / 240.0)
        finally:
            block.solve = original_solve
        wp.capture_launch(capture.graph)

        # Biased solves follow the stride; each relax follows integration and always re-prepares.
        self.assertEqual(prepare_flags, [True, True, False, True, True, True])
        self.assertTrue(np.isfinite(output.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(output.joint_qd.numpy()).all())

    def test_multiple_grounded_articulations_per_world_use_grouped_schedule_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        worlds = 3
        articulations_per_world = 2
        model = _make_grounded_articulation_cluster(
            device,
            worlds=worlds,
            articulations_per_world=articulations_per_world,
        )
        state = model.state()
        output = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            joint_mode="reduced",
            substeps=2,
            solver_iterations=2,
            velocity_iterations=1,
        )
        contacts = model.contacts()

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state, contacts)
            solver.step(state, output, None, contacts, 1.0 / 1000.0)
        wp.capture_launch(capture.graph)

        block = solver._reduced_articulation.contact_block_system
        expected = worlds * articulations_per_world
        self.assertEqual(model.world_count, worlds)
        self.assertEqual(model.articulation_count, expected)
        self.assertGreaterEqual(int(contacts.rigid_contact_count.numpy()[0]), expected)
        self.assertTrue(block._schedule_already_grouped)
        self.assertTrue(block._skip_fallback_coloring)
        self.assertEqual(int(np.count_nonzero(block.enabled.numpy())), expected)
        self.assertTrue(np.isfinite(output.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(output.joint_qd.numpy()).all())

    def test_maximal_rigid_contact_retains_fallback_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_mixed_reduced_maximal_ground_model(device)
        state = model.state()
        output = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            reduced_backend="aba",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=1,
        )
        contacts = model.contacts()

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state, contacts)
            solver.step(state, output, None, contacts, 1.0 / 2000.0)
            model.collide(output, contacts)
            solver.step(
                output,
                state,
                None,
                contacts,
                1.0 / 2000.0,
                state_is_continuation=True,
            )
        wp.capture_launch(capture.graph)

        block = solver._reduced_articulation.contact_block_system
        self.assertGreaterEqual(int(contacts.rigid_contact_count.numpy()[0]), 2)
        self.assertFalse(block._skip_fallback_coloring)
        self.assertFalse(block._schedule_already_grouped)
        # The maximal sphere's ground contact belongs to the regular solver.
        self.assertGreater(int(block.classic_column_count.numpy()[0]), 0)
        self.assertEqual(int(block.fallback_count.numpy()[0]), 0)
        self.assertTrue(np.isfinite(state.body_q.numpy()).all())
        self.assertTrue(np.isfinite(state.body_qd.numpy()).all())

    def test_contact_block_skips_deferred_fallback_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_contact_overflow_model(device, contact_count=8)
        state = model.state()
        output = model.state()
        qd = state.joint_qd.numpy()
        qd[2] = -0.2
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            enable_body_pair_grouping=False,  # keep one contact point per sphere
            joint_mode="reduced",
            substeps=1,
            solver_iterations=8,
            velocity_iterations=1,
        )
        contacts = model.contacts()

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state, contacts)
            solver.step(state, output, None, contacts, 1.0 / 2000.0)
        wp.capture_launch(capture.graph)

        block = solver._reduced_articulation.contact_block_system
        self.assertEqual(block.contact_dof_width, 8)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertEqual(int(block.enabled.numpy()[0]), 1)
        self.assertEqual(int(block.deferred_active.numpy()[0]), 0)
        self.assertTrue(block._skip_fallback_coloring)
        self.assertTrue(block._schedule_already_grouped)
        self.assertEqual(int(block.max_page_count.numpy()[0]), 1)
        # The page loop leaves its cursor one past the last solved page.
        self.assertEqual(int(block.page_index.numpy()[0]), 1)
        self.assertTrue(np.isfinite(output.joint_qd.numpy()).all())
        self.assertGreater(float(output.joint_qd.numpy()[2]), -0.2)

    def test_large_contact_articulation_uses_exact_fallback_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_large_contact_articulation(device)
        self.assertGreater(model.joint_dof_count, 64)
        state0 = model.state()
        state1 = model.state()
        qd = state0.joint_qd.numpy()
        qd[2] = -0.2
        state0.joint_qd.assign(qd)
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)
        state1.joint_q.assign(state0.joint_q)
        state1.joint_qd.assign(state0.joint_qd)
        state1.body_q.assign(state0.body_q)
        state1.body_qd.assign(state0.body_qd)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=8,
            velocity_iterations=1,
        )
        contacts = model.contacts()
        dt = 1.0 / 2000.0
        with wp.ScopedCapture(device=device) as capture:
            model.collide(state0, contacts)
            solver.step(state0, state1, None, contacts, dt)
            model.collide(state1, contacts)
            solver.step(state1, state0, None, contacts, dt)
        wp.capture_launch(capture.graph)

        block = solver._reduced_articulation.contact_block_system
        self.assertEqual(block.contact_dof_width, 64)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertEqual(int(block.enabled.numpy()[0]), 0)
        self.assertEqual(int(block.deferred_active.numpy()[0]), 1)
        self.assertTrue(np.isfinite(state0.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(state0.joint_qd.numpy()).all())
        self.assertGreater(float(state0.joint_qd.numpy()[2]), -0.2)

        fk_state = model.state()
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, fk_state)
        np.testing.assert_allclose(state0.body_qd.numpy(), fk_state.body_qd.numpy(), atol=5.0e-5)

    def test_packed_contact_block_pages_arbitrary_contact_count_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_contact_overflow_model(device, contact_count=2 * _POINTS_PER_PAGE + 8)
        state = model.state()
        output = model.state()
        qd = state.joint_qd.numpy()
        qd[2] = -0.2
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            enable_body_pair_grouping=False,  # keep one contact point per sphere
            joint_mode="reduced",
            substeps=1,
            solver_iterations=8,
            velocity_iterations=1,
        )
        block = solver._reduced_articulation.contact_block_system
        if not block.patch_rows:
            block.gather_kernel = _gather_reduced_contact_blocks_packed_kernel
            block.gather_tile_width = _PACKED_GATHER_TILE_WIDTH
        contacts = model.contacts()

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state, contacts)
            solver.step(state, output, None, contacts, 1.0 / 2000.0)
        wp.capture_launch(capture.graph)

        column_count = int(solver.world._ingest_scratch.num_contact_columns.numpy()[0])
        self.assertGreaterEqual(column_count, 1)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 2 * _POINTS_PER_PAGE)
        self.assertEqual(int(block.enabled.numpy()[0]), 1)
        self.assertEqual(int(block.deferred_active.numpy()[0]), 0)
        self.assertGreater(int(block.max_page_count.numpy()[0]), _CACHED_PAGE_COUNT)
        self.assertEqual(int(block.overflow_page_active.numpy()[0]), 1)
        self.assertEqual(int(block.transpose_active.numpy()[0]), 1)
        self.assertEqual(int(block.fallback_count.numpy()[0]), 0)
        self.assertTrue(np.isfinite(output.joint_q.numpy()).all())
        self.assertTrue(np.isfinite(output.joint_qd.numpy()).all())
        self.assertGreater(float(output.joint_qd.numpy()[2]), -0.2)

        fk_state = model.state()
        newton.eval_fk(model, output.joint_q, output.joint_qd, fk_state)
        np.testing.assert_allclose(output.body_qd.numpy(), fk_state.body_qd.numpy(), atol=2.0e-4)

        # The same graph must adapt its conditional page loop to changing
        # device-side contact counts without resizing or recapture.
        contact_q = state.joint_q.numpy()
        separated_q = contact_q.copy()
        separated_q[2] = 2.0
        state.joint_q.assign(separated_q)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        wp.capture_launch(capture.graph)
        self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)
        self.assertEqual(int(block.max_page_count.numpy()[0]), 0)
        self.assertEqual(int(block.multi_page_active.numpy()[0]), 0)
        self.assertEqual(int(block.overflow_page_active.numpy()[0]), 0)
        self.assertEqual(int(block.transpose_active.numpy()[0]), 0)

        state.joint_q.assign(contact_q)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        wp.capture_launch(capture.graph)
        self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 2 * _POINTS_PER_PAGE)
        self.assertGreater(int(block.max_page_count.numpy()[0]), _CACHED_PAGE_COUNT)
        self.assertEqual(int(block.overflow_page_active.numpy()[0]), 1)
        self.assertEqual(int(block.multi_page_active.numpy()[0]), 1)
        self.assertEqual(int(block.transpose_active.numpy()[0]), 1)

    def test_fused_contact_apply_matches_separate_path_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_contact_overflow_model(device)
        state_separate = model.state()
        state_fused = model.state()
        output_separate = model.state()
        output_fused = model.state()
        qd = state_separate.joint_qd.numpy()
        qd[2] = -0.2
        for state in (state_separate, state_fused):
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        separate = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            enable_body_pair_grouping=False,  # keep one contact point per sphere
            joint_mode="reduced",
            substeps=1,
            solver_iterations=8,
            velocity_iterations=1,
        )
        fused = newton.solvers.SolverPhoenX(
            model,
            reduced_backend="aba",
            enable_body_pair_grouping=False,  # keep one contact point per sphere
            joint_mode="reduced",
            substeps=1,
            solver_iterations=8,
            velocity_iterations=1,
        )
        separate._reduced_articulation.contact_block_system.fuse_apply = False
        contacts_separate = model.contacts()
        contacts_fused = model.contacts()
        dt = 1.0 / 2000.0

        with wp.ScopedCapture(device=device) as separate_capture:
            model.collide(state_separate, contacts_separate)
            separate.step(state_separate, output_separate, None, contacts_separate, dt)
        with wp.ScopedCapture(device=device) as fused_capture:
            model.collide(state_fused, contacts_fused)
            fused.step(state_fused, output_fused, None, contacts_fused, dt)
        wp.capture_launch(separate_capture.graph)
        wp.capture_launch(fused_capture.graph)

        self.assertGreater(int(contacts_fused.rigid_contact_count.numpy()[0]), _POINTS_PER_PAGE)
        fused_block = fused._reduced_articulation.contact_block_system
        self.assertEqual(int(fused_block.max_page_count.numpy()[0]), _CACHED_PAGE_COUNT)
        self.assertEqual(int(fused_block.overflow_page_active.numpy()[0]), 0)
        np.testing.assert_allclose(
            output_fused.joint_qd.numpy(),
            output_separate.joint_qd.numpy(),
            rtol=2.0e-6,
            atol=2.0e-6,
        )
        np.testing.assert_allclose(
            output_fused.body_qd.numpy(),
            output_separate.body_qd.numpy(),
            rtol=2.0e-6,
            atol=2.0e-6,
        )
        np.testing.assert_allclose(
            output_fused.joint_q.numpy(),
            output_separate.joint_q.numpy(),
            rtol=2.0e-6,
            atol=2.0e-6,
        )

    def test_reduced_contact_friction_model_is_explicit(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA")

        model = _make_grounded_articulation_cluster(device, worlds=1, articulations_per_world=1)
        point = newton.solvers.SolverPhoenX(model, joint_mode="reduced", contact_friction_model="point")
        patch = newton.solvers.SolverPhoenX(model, joint_mode="reduced", contact_friction_model="patch")

        self.assertFalse(point._reduced_articulation.contact_block_system.patch_rows)
        self.assertTrue(patch._reduced_articulation.contact_block_system.patch_rows)
        self.assertEqual(point.world.contact_friction_model, "point")
        self.assertEqual(patch.world.contact_friction_model, "point")

    def test_velocity_only_relax_publish_matches_full_publish_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model = _make_grounded_articulation_cluster(device, worlds=3, articulations_per_world=2)
        state_reference = model.state()
        state_optimized = model.state()
        output_reference = model.state()
        output_optimized = model.state()
        newton.eval_fk(model, state_reference.joint_q, state_reference.joint_qd, state_reference)
        state_optimized.joint_q.assign(state_reference.joint_q)
        state_optimized.joint_qd.assign(state_reference.joint_qd)
        state_optimized.body_q.assign(state_reference.body_q)
        state_optimized.body_qd.assign(state_reference.body_qd)
        reference = newton.solvers.SolverPhoenX(
            model, joint_mode="reduced", substeps=2, solver_iterations=2, velocity_iterations=1
        )
        optimized = newton.solvers.SolverPhoenX(
            model, joint_mode="reduced", substeps=2, solver_iterations=2, velocity_iterations=1
        )
        reference_reduced = reference._reduced_articulation
        reference_reduced.finish_relax = lambda: reference_reduced._publish_state(0.0)
        contacts_reference = model.contacts()
        contacts_optimized = model.contacts()

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state_reference, contacts_reference)
            reference.step(state_reference, output_reference, None, contacts_reference, 1.0 / 240.0)
            model.collide(state_optimized, contacts_optimized)
            optimized.step(state_optimized, output_optimized, None, contacts_optimized, 1.0 / 240.0)
        wp.capture_launch(capture.graph)

        np.testing.assert_allclose(
            output_optimized.joint_q.numpy(), output_reference.joint_q.numpy(), rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            output_optimized.joint_qd.numpy(), output_reference.joint_qd.numpy(), rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(output_optimized.body_q.numpy(), output_reference.body_q.numpy(), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            output_optimized.body_qd.numpy(), output_reference.body_qd.numpy(), rtol=0.0, atol=0.0
        )

    def test_dense_articulation_contacts_are_deterministic_and_conserve_momentum(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        articulation_count = 48
        model = _make_dense_articulation_contact_chain(device, articulation_count)
        state = model.state()
        output = model.state()
        qd = state.joint_qd.numpy().reshape(articulation_count, 6)
        qd[:, 0] = np.where(np.arange(articulation_count) % 2 == 0, 0.15, -0.15)
        state.joint_qd.assign(qd.reshape(-1))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=6,
            velocity_iterations=0,
        )
        solver._reduced_articulation.contact_block_system.fallback_worker_count = 1
        contacts = model.contacts()
        momentum_before = _total_momentum(model, state)
        dt = 1.0 / 2000.0

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state, contacts)
            solver.step(state, output, None, contacts, dt)
        wp.capture_launch(capture.graph)

        block = solver._reduced_articulation.contact_block_system
        fallback_count = int(block.fallback_count.numpy()[0])
        self.assertGreaterEqual(fallback_count, articulation_count - 1)
        first_columns = block.fallback_column.numpy()[:fallback_count].copy()
        first_colors = block.fallback_partitioner.interaction_id_to_partition.numpy()[:fallback_count].copy()
        momentum_after = _total_momentum(model, output)
        np.testing.assert_allclose(momentum_after, momentum_before, rtol=0.0, atol=1.0e-4)
        self.assertTrue(np.isfinite(output.joint_qd.numpy()).all())

        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(block.fallback_column.numpy()[:fallback_count], first_columns)
        np.testing.assert_array_equal(
            block.fallback_partitioner.interaction_id_to_partition.numpy()[:fallback_count], first_colors
        )

    def test_actual_cloth_contact_keeps_classic_and_reduced_ownership_disjoint(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model, collider = _make_contact_momentum_model(device, with_cloth=True, cloth_contact=True)
        state = model.state()
        output = model.state()
        q = state.joint_q.numpy()
        q[0] = -0.19
        q[6] = 1.0
        state.joint_q.assign(q)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        body_q = state.body_q.numpy()
        body_q[collider, :3] = np.array([0.19, 0.0, 0.0], dtype=np.float32)
        body_q[collider, 3:] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        state.body_q.assign(body_q)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=4,
            velocity_iterations=0,
        )
        contacts = model.contacts()
        with wp.ScopedCapture(device=device) as capture:
            solver.collide(state, contacts)
            solver.step(state, output, None, contacts, 1.0 / 2000.0)
        wp.capture_launch(capture.graph)

        block = solver._reduced_articulation.contact_block_system
        total = int(solver.world._ingest_scratch.num_contact_columns.numpy()[0])
        classic = int(block.classic_column_count.numpy()[0])
        reduced = int(block.reduced_column_count.numpy()[0])
        self.assertGreater(classic, 0)
        self.assertGreater(reduced, 0)
        self.assertEqual(classic + reduced, total)
        self.assertEqual(int(solver.world._num_active_constraints.numpy()[0]), solver.world._contact_offset + classic)
        self.assertTrue(np.isfinite(output.body_qd.numpy()).all())
        self.assertTrue(np.isfinite(output.particle_q.numpy()).all())
        self.assertTrue(np.isfinite(output.particle_qd.numpy()).all())

    def test_mixed_cloth_does_not_double_solve_reduced_contacts(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        outputs = []
        solvers = []
        for with_cloth in (False, True):
            model, collider = _make_contact_momentum_model(device, with_cloth=with_cloth)
            state = model.state()
            output = model.state()
            q = state.joint_q.numpy()
            q[0] = -0.19
            q[6] = 1.0
            qd = np.zeros(model.joint_dof_count, dtype=np.float32)
            qd[0] = 0.5
            state.joint_q.assign(q)
            state.joint_qd.assign(qd)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            body_q = state.body_q.numpy()
            body_q[collider, :3] = np.array([0.19, 0.0, 0.0], dtype=np.float32)
            body_q[collider, 3:] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            state.body_q.assign(body_q)
            body_qd = state.body_qd.numpy()
            body_qd[collider, 0] = -0.5
            state.body_qd.assign(body_qd)

            solver = newton.solvers.SolverPhoenX(
                model,
                joint_mode="reduced",
                reduced_backend="aba",
                substeps=1,
                solver_iterations=8,
                velocity_iterations=0,
            )
            contacts = model.contacts()
            with wp.ScopedCapture(device=device) as capture:
                model.collide(state, contacts)
                solver.step(state, output, None, contacts, 1.0 / 2000.0)
            wp.capture_launch(capture.graph)
            outputs.append((output.joint_qd.numpy()[:7].copy(), output.body_qd.numpy()[:3].copy()))
            solvers.append(solver)

        self.assertFalse(solvers[0].world._regular_pgs_active_this_step)
        self.assertTrue(solvers[1].world._regular_pgs_active_this_step)
        np.testing.assert_allclose(outputs[1][0], outputs[0][0], rtol=0.0, atol=2.0e-6)
        np.testing.assert_allclose(outputs[1][1], outputs[0][1], rtol=0.0, atol=2.0e-6)

    def test_high_degree_fallback_overflow_is_finite_and_conserves_momentum(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        satellite_count = 72
        model = _make_high_degree_articulation_star(device, satellite_count)
        state = model.state()
        output = model.state()
        qd = state.joint_qd.numpy().reshape(satellite_count + 1, 6)
        for index in range(satellite_count):
            angle = 2.0 * np.pi * float(index) / float(satellite_count)
            qd[index + 1, :2] = -0.005 * np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
        state.joint_qd.assign(qd.reshape(-1))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=3,
            velocity_iterations=0,
        )
        contacts = model.contacts()
        momentum_before = _total_momentum(model, state)

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state, contacts)
            solver.step(state, output, None, contacts, 1.0 / 2000.0)
        wp.capture_launch(capture.graph)

        block = solver._reduced_articulation.contact_block_system
        self.assertGreaterEqual(int(block.fallback_count.numpy()[0]), satellite_count)
        self.assertGreater(int(block.fallback_partitioner.num_colors.numpy()[0]), 63)
        self.assertTrue(np.isfinite(output.joint_qd.numpy()).all())
        body_momenta = _body_momenta(model, output)
        momentum_after = np.sum(body_momenta, axis=0, dtype=np.float64)
        residual = momentum_after - momentum_before
        exchanged_momentum = np.linalg.norm(body_momenta[:, :3], axis=1).sum()
        exchanged_momentum += np.linalg.norm(body_momenta[:, 3:], axis=1).sum()
        self.assertLess(np.linalg.norm(residual), 1.0e-3 * exchanged_momentum + 1.0e-6)

    def test_contact_conserves_spatial_momentum_under_graph_capture(self):
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

        model, collider = _make_contact_momentum_model(device)
        state = model.state()
        output = model.state()
        q = state.joint_q.numpy()
        q[0] = -0.19
        q[6] = 1.0
        qd = np.zeros(model.joint_dof_count, dtype=np.float32)
        qd[0] = 0.5
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        body_q = state.body_q.numpy()
        body_q[collider, :3] = np.array([0.19, 0.0, 0.0], dtype=np.float32)
        body_q[collider, 3:] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        state.body_q.assign(body_q)
        body_qd = state.body_qd.numpy()
        body_qd[collider, 0] = -0.5
        state.body_qd.assign(body_qd)

        solver = newton.solvers.SolverPhoenX(
            model,
            joint_mode="reduced",
            substeps=1,
            solver_iterations=8,
            velocity_iterations=0,
        )
        contacts = model.contacts()
        momentum_before = _total_momentum(model, state)
        dt = 1.0 / 2000.0

        with wp.ScopedCapture(device=device) as capture:
            model.collide(state, contacts)
            solver.step(state, output, None, contacts, dt)
        wp.capture_launch(capture.graph)

        momentum_after = _total_momentum(model, output)
        np.testing.assert_allclose(momentum_after[:3], momentum_before[:3], rtol=0.0, atol=1.0e-5)
        np.testing.assert_allclose(momentum_after[3:], momentum_before[3:], rtol=0.0, atol=1.0e-5)

        fk_state = model.state()
        newton.eval_fk(model, output.joint_q, output.joint_qd, fk_state)
        np.testing.assert_allclose(output.body_qd.numpy()[:2], fk_state.body_qd.numpy()[:2], atol=2.0e-5)


def _make_isolated_contact_scene(device, *, chain: bool, box: bool, box_first: bool = False):
    """A three-link chain lying on the ground and, far away, a single-body articulation."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    builder.add_ground_plane()

    def add_box():
        body = builder.add_body(xform=wp.transform(wp.vec3(5.0, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2, cfg=newton.ModelBuilder.ShapeConfig(collision_group=-3))

    if box and box_first:
        add_box()
    if chain:
        previous = -1
        first = builder.joint_count
        for i in range(3):
            body = builder.add_link(xform=wp.transform(wp.vec3(0.3 * i, 0.0, 0.14), wp.quat_identity()))
            builder.add_shape_box(
                body, hx=0.14, hy=0.14, hz=0.14, cfg=newton.ModelBuilder.ShapeConfig(collision_group=-2)
            )
            if previous < 0:
                builder.add_joint_free(body)
            else:
                builder.add_joint_revolute(
                    previous,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
                    axis=newton.Axis.Y,
                )
            previous = body
        builder.add_articulation(list(range(first, builder.joint_count)))
    if box and not box_first:
        add_box()
    return builder.finalize(device=device)


def _simulate_isolated_contact_scene(model, frames: int) -> np.ndarray:
    solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced", substeps=4, solver_iterations=4)
    state_0, state_1 = model.state(), model.state()
    contacts = model._collision_pipeline.contacts()
    with wp.ScopedCapture() as capture:
        solver.collide(state_0, contacts)
        solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)
        for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
            wp.copy(getattr(state_0, name), getattr(state_1, name))
    for _ in range(frames):
        wp.capture_launch(capture.graph)
    return state_0.body_qd.numpy()


def _make_chains_on_free_platforms_scene(device, chains: int = 3):
    """Two-link chains that each rest on a free platform, which rests on the ground."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    builder.default_shape_cfg.gap = 0.005
    builder.add_ground_plane()
    links = []
    for chain in range(chains):
        previous = -1
        first = builder.joint_count
        for i in range(2):
            body = builder.add_link(xform=wp.transform(wp.vec3(2.0 * chain + 0.3 * i, 0.0, 0.34), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.14, hy=0.14, hz=0.14)
            if previous < 0:
                builder.add_joint_free(body)
            else:
                builder.add_joint_revolute(
                    previous,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
                    axis=newton.Axis.Y,
                )
            previous = body
            links.append(body)
        builder.add_articulation(list(range(first, builder.joint_count)))
    platforms = []
    for chain in range(chains):
        body = builder.add_body(xform=wp.transform(wp.vec3(2.0 * chain + 0.15, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.6, hy=0.4, hz=0.1)
        platforms.append(body)
    return builder.finalize(device=device), links, platforms


class TestReducedContactIsolation(unittest.TestCase):
    def test_trees_rest_on_free_bodies_solved_by_the_regular_solver(self):
        """Free bodies beside trees are rigid bodies, and every tree contact on them is still solved."""
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")
        model, links, platforms = _make_chains_on_free_platforms_scene(device)
        pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
        solver = newton.solvers.SolverPhoenX(
            model, collision_pipeline=pipeline, joint_mode="reduced", substeps=4, solver_iterations=4
        )
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        contacts = pipeline.contacts()
        with wp.ScopedCapture() as capture:
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)
            for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                wp.copy(getattr(state_0, name), getattr(state_1, name))
        for _ in range(60):
            wp.capture_launch(capture.graph)

        self.assertEqual(solver._reduced_articulation.model.articulation_count, 3)
        block = solver._reduced_articulation.contact_block_system
        # Platform-ground columns belong to the regular solver, link-platform columns to the trees.
        self.assertEqual(int(block.classic_column_count.numpy()[0]), 3)
        self.assertEqual(int(block.reduced_column_count.numpy()[0]), 6)
        body_q = state_0.body_q.numpy()
        np.testing.assert_allclose(body_q[platforms, 2], 0.1, atol=2.0e-3)
        np.testing.assert_allclose(body_q[links, 2], 0.34, atol=4.0e-3)
        self.assertLess(float(np.abs(state_0.body_qd.numpy()).max()), 2.0e-2)

    def test_free_bodies_keep_their_contacts_beside_a_joint_outside_the_trees(self):
        """Free bodies rest on the ground while the regular solver also holds a jointed mechanism.

        A hinge that belongs to no articulation gives the regular solver joint rows; its
        kernels must still solve the free bodies' contacts, which the trees do not own.
        """
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")
        for backend in ("aba", "auto"):
            with self.subTest(backend=backend):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
                builder.default_shape_cfg.gap = 0.005
                builder.add_ground_plane()
                previous = -1
                for i in range(2):
                    body = builder.add_link(xform=wp.transform(wp.vec3(0.3 * i, 0.0, 0.145), wp.quat_identity()))
                    builder.add_shape_box(body, hx=0.14, hy=0.14, hz=0.14)
                    if previous < 0:
                        builder.add_joint_free(body)
                    else:
                        builder.add_joint_revolute(
                            previous,
                            body,
                            parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
                            child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
                            axis=newton.Axis.Z,
                        )
                    previous = body
                builder.add_articulation(list(range(builder.joint_count)))
                boxes = []
                for i in range(3):
                    box = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.05 + 0.1 * i), wp.quat_identity()))
                    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05)
                    boxes.append(box)
                door = builder.add_body(xform=wp.transform(wp.vec3(-1.0, 0.0, 0.5), wp.quat_identity()))
                builder.add_shape_box(door, hx=0.02, hy=0.3, hz=0.45)
                builder.add_joint_revolute(
                    -1,
                    door,
                    parent_xform=wp.transform(wp.vec3(-1.0, 0.3, 0.5), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(0.0, 0.3, 0.0), wp.quat_identity()),
                    axis=newton.Axis.Z,
                )
                model = builder.finalize(device=device)
                pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
                solver = newton.solvers.SolverPhoenX(
                    model,
                    collision_pipeline=pipeline,
                    joint_mode="reduced",
                    reduced_backend=backend,
                    substeps=4,
                    solver_iterations=4,
                )
                state_0, state_1 = model.state(), model.state()
                newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
                contacts = pipeline.contacts()
                with wp.ScopedCapture() as capture:
                    pipeline.collide(state_0, contacts)
                    solver.step(state_0, state_1, None, contacts, 1.0 / 60.0)
                    for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                        wp.copy(getattr(state_0, name), getattr(state_1, name))
                for _ in range(60):
                    wp.capture_launch(capture.graph)
                body_q = state_0.body_q.numpy()
                np.testing.assert_allclose(body_q[boxes, 2], [0.05, 0.15, 0.25], atol=2.0e-3)
                np.testing.assert_allclose(body_q[:2, 2], 0.14, atol=4.0e-3)
                np.testing.assert_allclose(body_q[door, :3], [-1.0, 0.0, 0.5], atol=2.0e-3)

    def test_articulations_with_different_dof_counts_do_not_share_contact_rows(self):
        """Contact rows of one articulation must not leak into another's DOF columns."""
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")
        frames = 30
        chain = _simulate_isolated_contact_scene(_make_isolated_contact_scene(device, chain=True, box=False), frames)
        box = _simulate_isolated_contact_scene(_make_isolated_contact_scene(device, chain=False, box=True), frames)
        # The chain's 36 contact rows take the transposed response path; the box comes after the
        # chain's DOFs, then before them so that its wider DOF window covers the chain's columns.
        for box_first in (False, True):
            with self.subTest(box_first=box_first):
                scene = _make_isolated_contact_scene(device, chain=True, box=True, box_first=box_first)
                both = _simulate_isolated_contact_scene(scene, frames)
                chain_rows, box_rows = (slice(1, 4), slice(0, 1)) if box_first else (slice(0, 3), slice(3, 4))
                np.testing.assert_allclose(both[chain_rows], chain, atol=1.0e-5)
                # Beside the chain the box is a maximal rigid body; alone it is reduced.
                np.testing.assert_allclose(both[box_rows], box, atol=1.0e-4)


def _make_colliding_chains_model(device):
    """Two free hinge chains crossing at right angles, flying into each other without gravity."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.5, restitution=0.0)
    capsule_x = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * wp.pi)
    for k, (start, yaw) in enumerate(((wp.vec3(-0.5, 0.0, 0.0), 0.0), (wp.vec3(0.0, -0.5, 0.08), 0.5 * wp.pi))):
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
        joints = []
        previous = -1
        for i in range(6):
            body = builder.add_link(
                xform=wp.transform(start + wp.quat_rotate(rotation, wp.vec3(0.2 * i, 0.0, 0.0)), rotation)
            )
            builder.add_shape_capsule(
                body, xform=wp.transform(wp.vec3(0.0), capsule_x), radius=0.05, half_height=0.05, cfg=cfg
            )
            if previous < 0:
                joints.append(builder.add_joint_free(body))
            else:
                joints.append(
                    builder.add_joint_revolute(
                        previous,
                        body,
                        axis=newton.Axis.Z if i % 2 else newton.Axis.Y,
                        parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
                        child_xform=wp.transform(wp.vec3(-0.1, 0.0, 0.0), wp.quat_identity()),
                    )
                )
            previous = body
        builder.add_articulation(joints)
        qd = builder.joint_qd_start[joints[0]]
        builder.joint_qd[qd + 2] = -1.0 if k == 1 else 1.0  # close along z
    return builder.finalize(device=device)


class TestReducedArticulationPairContacts(unittest.TestCase):
    def test_contacts_between_articulations_conserve_momentum(self):
        """Contacts between two articulations are grouped per pair and push both apart equally."""
        device = wp.get_preferred_device()
        if not device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")
        model = _make_colliding_chains_model(device)
        solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced", substeps=4, solver_iterations=4)
        block = solver._reduced_articulation.contact_block_system
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        contacts = model.contacts()
        momentum_before = _total_momentum(model, state_0)[:3]
        with wp.ScopedCapture(device=device) as capture:
            model.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, 1.0 / 240.0)
            state_0, state_1 = state_1, state_0
            model.collide(state_0, contacts)
            solver.step(state_0, state_1, None, contacts, 1.0 / 240.0)
            state_0, state_1 = state_1, state_0
        most_columns = 0
        for _ in range(30):
            wp.capture_launch(capture.graph)
            most_columns = max(most_columns, int(block.fallback_count.numpy()[0]))
            # All contact columns between the two chains form one coloring element.
            self.assertLessEqual(int(block.fallback_run_count.numpy()[0]), 1)
        self.assertGreater(most_columns, 1)
        momentum_after = _total_momentum(model, state_0)[:3]
        np.testing.assert_allclose(momentum_after, momentum_before, atol=1.0e-3)
        # The chains stopped closing: each one's mean z velocity no longer approaches the other.
        qd = state_0.body_qd.numpy()
        self.assertGreater(qd[:6, 2].mean(), qd[6:, 2].mean() - 0.05)
        self.assertTrue(np.isfinite(qd).all())


_CAPSULE_PITCH = 2.0 * (0.07 + 0.045)


def _make_capsule_ball_chain(device, links, *, tilt=0.0, qd=(), falling=False, spheres=False):
    """Free-root chain of thin capsules along their local x axis, joined by ball joints.

    The chain is weightless unless ``falling``, which adds gravity and a ground
    plane with friction 0.5. ``spheres`` swaps the capsules for isotropic spheres.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81 if falling else 0.0), up_axis=newton.Axis.Z)
    builder.default_shape_cfg.mu = 0.5
    if falling:
        builder.add_ground_plane()
    cfg = newton.ModelBuilder.ShapeConfig(density=400.0, mu=0.5)
    cfg.collision_group = -7
    capsule_x = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * wp.pi)
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), tilt)
    joints = []
    previous = -1
    for i in range(links):
        body = builder.add_link(
            xform=wp.transform(
                wp.vec3(0.0, 0.0, 2.0) + wp.quat_rotate(rotation, wp.vec3(_CAPSULE_PITCH * i, 0.0, 0.0)), rotation
            )
        )
        if spheres:
            builder.add_shape_sphere(body, radius=0.06, cfg=cfg)
        else:
            builder.add_shape_capsule(
                body, xform=wp.transform(wp.vec3(0.0), capsule_x), radius=0.045, half_height=0.07, cfg=cfg
            )
        if previous < 0:
            joints.append(builder.add_joint_free(body))
        else:
            joints.append(
                builder.add_joint_ball(
                    previous,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.5 * _CAPSULE_PITCH, 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(-0.5 * _CAPSULE_PITCH, 0.0, 0.0), wp.quat_identity()),
                )
            )
        previous = body
    builder.add_articulation(joints)
    for dof, value in qd:
        builder.joint_qd[dof] = value
    return builder.finalize(device=device)


def _make_capsule_hinge_chain(device, damping):
    """Weightless free-root chain of 10 capsules on hinges alternating about y and z.

    The chain starts bent and its hinges turn at up to 20 rad/s; ``damping`` is
    each hinge's viscous joint damping.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(density=400.0)
    capsule_x = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * wp.pi)
    joints = []
    previous = -1
    for i in range(10):
        body = builder.add_link(xform=wp.transform(wp.vec3(_CAPSULE_PITCH * i, 0.0, 2.0), wp.quat_identity()))
        builder.add_shape_capsule(
            body, xform=wp.transform(wp.vec3(0.0), capsule_x), radius=0.045, half_height=0.07, cfg=cfg
        )
        if previous < 0:
            joints.append(builder.add_joint_free(body))
        else:
            joints.append(
                builder.add_joint_revolute(
                    previous,
                    body,
                    axis=(0.0, 0.0, 1.0) if i % 2 else (0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(0.5 * _CAPSULE_PITCH, 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(-0.5 * _CAPSULE_PITCH, 0.0, 0.0), wp.quat_identity()),
                    limit_lower=-1.0e3,
                    limit_upper=1.0e3,
                    limit_ke=0.0,
                    limit_kd=0.0,
                )
            )
            builder.joint_damping[-1] = damping
        previous = body
    builder.add_articulation(joints)
    for hinge in range(9):
        builder.joint_q[7 + hinge] = 0.5 * float(np.cos(1.3 * hinge))
        builder.joint_qd[6 + hinge] = 20.0 * float(np.sin(0.9 * (hinge + 1)))
    return builder.finalize(device=device)


def _run_reduced_frames(model, state0, state1, frames, *, dt=1.0 / 60.0, substeps=4, reduced_backend="auto"):
    """Advance ``frames`` (even) graph-captured frames and return the final state."""
    solver = newton.solvers.SolverPhoenX(
        model, joint_mode="reduced", reduced_backend=reduced_backend, substeps=substeps, solver_iterations=4
    )
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(state0, state1, None, None, dt)
        solver.step(state1, state0, None, None, dt)
    for _ in range(frames // 2):
        wp.capture_launch(capture.graph)
    return state0


def _link_axial_spin(state):
    """Return each link's angular velocity along its long (local x) axis."""
    body_q = state.body_q.numpy()
    body_qd = state.body_qd.numpy()
    spins = []
    for transform, twist in zip(body_q, body_qd, strict=True):
        axis = np.asarray(wp.quat_rotate(wp.quat(*transform[3:]), wp.vec3(1.0, 0.0, 0.0)))
        spins.append(float(np.dot(twist[3:], axis)))
    return np.asarray(spins)


# Pose and rates of a 6-link capsule rope right after it hit the ground spinning:
# links turn 65, 143, 83 and 81 rad/s about their own axes (state of the
# falling-rope scene below, 38 frames in).
_POST_IMPACT_ROPE_Q = (
    (1.0859, 2.1828, 0.0339, -0.1763, 0.9412, 0.2882, 0.0056),
    (0.4352, 0.0283, 0.0791, 0.8964),
    (-0.9667, -0.0013, 0.0698, 0.2462),
    (-0.8036, 0.0088, -0.0188, 0.5949),
    (-0.0307, -0.1187, -0.2352, 0.9642),
    (-0.0011, 0.0235, 0.0502, 0.9985),
)
_POST_IMPACT_ROPE_QD = (
    (0.215, 0.151, 2.657, -61.372, -21.739, -3.058),
    (77.173, 12.879, 4.68),
    (-59.546, 14.684, -9.166),
    (-0.854, 13.675, -17.905),
    (-80.653, -12.068, -20.829),
    (-1.033, -2.964, -6.475),
)


# Pose and rates of a 14-link rope of the reduced articulation rain one frame before it
# diverged: its links turn at up to 58 rad/s while it flies at 46 m/s.
_RAIN_ROPE_Q = (
    (-6.9913, 2.6882, 1.5699, 0.22946, 0.46064, -0.42158, -0.74661),
    (-0.74897, 0.14657, 0.013767, 0.64604),
    (-0.25242, 0.035538, -0.19128, -0.94786),
    (0.59698, -0.045754, 0.0082601, -0.80091),
    (0.78578, -0.023108, 0.065734, 0.61457),
    (0.96877, 0.057159, -0.066589, 0.23191),
    (0.96268, 0.058557, -0.066578, 0.25571),
    (0.56992, 0.0095554, -0.036475, 0.82083),
    (-0.089009, 0.12838, -0.027595, 0.98734),
    (0.45864, 0.25171, -0.098431, 0.84653),
    (-0.17738, 0.12561, -0.27095, 0.93773),
    (-0.59149, -0.17866, -0.010189, 0.7862),
    (0.021226, -0.15771, 0.13205, 0.97839),
    (0.80782, 0.14427, 0.064692, 0.56782),
)
_RAIN_ROPE_QD = (
    (16.283, 3.3181, -47.214, 22.46, -59.009, 33.451),
    (27.422, 40.192, -30.425),
    (-19.705, -37.645, 2.1276),
    (22.685, 17.485, -37.456),
    (-15.274, -8.3165, -26.062),
    (-2.5756, 7.2938, 31.413),
    (25.066, -21.654, 34.824),
    (7.9963, -11.396, 53.071),
    (-26.06, 38.588, -44.828),
    (15.952, -80.979, 42.855),
    (-3.1051, 13.742, -39.084),
    (-20.43, 16.439, -35.211),
    (-6.6555, -79.545, -22.793),
    (30.085, -14.164, 12.97),
)


# Ball rates of a straight 14-link rope bending in its plane (about z) at up to 20 rad/s.
_BENDING_ROPE_QD = tuple((6 + 3 * (joint - 1) + 2, 20.0 * float(np.sin(0.9 * joint))) for joint in range(1, 14))


def _set_rope_state(model, state, rope_q=_POST_IMPACT_ROPE_Q, rope_qd=_POST_IMPACT_ROPE_QD):
    joint_q = []
    for i, coordinates in enumerate(rope_q):
        values = np.asarray(coordinates, dtype=np.float32)
        rotation = values[3:] if i == 0 else values
        rotation /= np.linalg.norm(rotation)
        joint_q.extend(values)
    state.joint_q.assign(np.asarray(joint_q, dtype=np.float32))
    state.joint_qd.assign(np.concatenate(rope_qd).astype(np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)


def _total_energy(model, state):
    """Kinetic plus gravitational potential energy (gravity along -z)."""
    com = np.array(
        [
            wp.transform_point(wp.transform(*transform), wp.vec3(*offset))
            for transform, offset in zip(state.body_q.numpy(), model.body_com.numpy(), strict=True)
        ]
    )
    gravity = -float(model.gravity.numpy()[0][2])
    return _kinetic_energy(model, state) + gravity * float(np.dot(model.body_mass.numpy(), com[:, 2]))


class TestReducedVelocityProductStep(unittest.TestCase):
    """The variational midpoint step keeps fast spin stable and physical."""

    def setUp(self):
        self.device = wp.get_preferred_device()
        if not self.device.is_cuda:
            self.skipTest("reduced articulation tests require CUDA graph capture")

    def _initial_states(self, model):
        state0, state1 = model.state(), model.state()
        for state in (state0, state1):
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        return state0, state1

    def test_fast_axial_spin_of_ball_chain_tip_stays_finite_without_energy_growth(self):
        # The tip spins at 60 rad/s about its long axis (omega * dt = 0.25 per substep).
        # An explicit velocity-product step pumps energy into the chain until it overflows.
        model = _make_capsule_ball_chain(self.device, 3, qd=((9, 60.0), (10, 3.0)))
        state0, state1 = self._initial_states(model)
        initial_energy = _kinetic_energy(model, state0)
        initial_momentum = _total_momentum(model, state0)

        state = _run_reduced_frames(model, state0, state1, 90)

        self.assertTrue(np.isfinite(state.joint_qd.numpy()).all())
        self.assertTrue(np.isfinite(state.body_q.numpy()).all())
        energy_ratio = _kinetic_energy(model, state) / initial_energy
        self.assertLess(energy_ratio, 1.05)
        self.assertGreater(energy_ratio, 0.9)
        momentum = _total_momentum(model, state)
        np.testing.assert_allclose(momentum[:3], initial_momentum[:3], atol=1.0e-3)
        # The tip keeps spinning about its own axis.
        self.assertGreater(_link_axial_spin(state)[-1], 58.0)

    def test_spinning_translating_free_body_keeps_momentum_energy_and_axial_spin(self):
        # A capsule spins about its symmetry axis while tumbling and translating. Euler's
        # equations keep the axial spin constant, and the COM must move in a straight line.
        model = _make_capsule_ball_chain(
            self.device, 1, qd=((0, 1.0), (1, 0.5), (2, 0.0), (3, 30.0), (4, 2.0), (5, 1.0))
        )
        state0, state1 = self._initial_states(model)
        initial_energy = _kinetic_energy(model, state0)
        initial_momentum = _total_momentum(model, state0)
        initial_position = state0.body_q.numpy()[0, :3].copy()
        frames = 120

        state = _run_reduced_frames(model, state0, state1, frames)

        momentum = _total_momentum(model, state)
        np.testing.assert_allclose(momentum[:3], initial_momentum[:3], atol=1.0e-4)
        energy_ratio = _kinetic_energy(model, state) / initial_energy
        self.assertLess(energy_ratio, 1.0 + 1.0e-3)
        self.assertGreater(energy_ratio, 0.98)
        self.assertAlmostEqual(_link_axial_spin(state)[0], 30.0, delta=0.05)
        velocity = initial_momentum[:3] / float(model.body_mass.numpy()[0])
        expected_position = initial_position + velocity * frames / 60.0
        np.testing.assert_allclose(state.body_q.numpy()[0, :3], expected_position, atol=2.0e-3)

    def test_tilted_two_link_whirl_keeps_each_link_axial_spin(self):
        # A straight two-link chain tilted by 0.3 rad whirls rigidly about world z.
        # Each link's spin about its own axis stays -spin * sin(tilt) for all time.
        tilt = 0.3
        spin = 3.0
        model = _make_capsule_ball_chain(self.device, 2, tilt=tilt, qd=((5, spin),))
        state0, state1 = self._initial_states(model)
        initial_energy = _kinetic_energy(model, state0)
        initial_momentum = _total_momentum(model, state0)

        state = _run_reduced_frames(model, state0, state1, 120)

        np.testing.assert_allclose(_link_axial_spin(state), -spin * np.sin(tilt), atol=5.0e-3)
        momentum = _total_momentum(model, state)
        np.testing.assert_allclose(momentum[:3], initial_momentum[:3], atol=1.0e-4)
        self.assertLess(abs(_kinetic_energy(model, state) / initial_energy - 1.0), 1.0e-2)

    def _velocity_step_matches_explicit_dynamics(self, scale):
        """Return whether one end-of-substep advance equals ``dt * M^-1 (-C)`` for scaled rates."""
        model = _make_capsule_ball_chain(
            self.device, 4, tilt=0.2, qd=((3, 0.3 * scale), (5, 0.2 * scale), (7, 0.4 * scale), (12, 0.5 * scale))
        )
        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        control = model.control()
        solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced", substeps=1, solver_iterations=1)
        bridge = solver._reduced_articulation
        system = bridge.system
        dt = 1.0 / 240.0
        with wp.ScopedCapture(device=self.device) as capture:
            explicit_qdd = wp.clone(system.forward_dynamics(state, control))
            before = wp.clone(system.joint_qd_internal)
            system.advance(state, control, solver.bodies, dt, include_external=False, include_coriolis=True)
        wp.capture_launch(capture.graph)
        step_qdd = (system.joint_qd_internal.numpy() - before.numpy()) / dt
        expected = explicit_qdd.numpy()
        return np.allclose(step_qdd, expected, rtol=1.0e-3, atol=1.0e-3 * np.abs(expected).max())

    def test_slow_tree_keeps_explicit_step_and_fast_tree_switches_to_midpoint(self):
        # Slow trees keep the explicit ABA step, so ordinary robots pay nothing; a fast
        # gyroscopic tumble switches the whole tree to the midpoint step.
        self.assertTrue(self._velocity_step_matches_explicit_dynamics(1.0))
        self.assertFalse(self._velocity_step_matches_explicit_dynamics(40.0))

    def _takes_midpoint_step(self, model):
        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced", substeps=4, solver_iterations=4)
        system = solver._reduced_articulation.system
        control = model.control()
        with wp.ScopedCapture(device=self.device) as capture:
            system.factor(state, control, 1.0 / 240.0)
            system.advance(state, control, solver.bodies, 1.0 / 240.0, include_external=False, include_coriolis=True)
        wp.capture_launch(capture.graph)
        return bool(system.midpoint.flag.numpy()[0])

    def test_switch_follows_explicit_energy_drift_not_spin_rate(self):
        # The switch measures the explicit step's energy drift, not |omega| dt: at 72 rad/s
        # (0.3 rad per 240 Hz step) an isotropic sphere stays explicit, and so does a capsule
        # turning steadily about its symmetry axis, which the explicit step keeps exactly.
        # Tumbling off its principal axes, the capsule drifts and takes the midpoint step.
        rate = ((3, 60.0), (5, 40.0))
        self.assertFalse(self._takes_midpoint_step(_make_capsule_ball_chain(self.device, 1, qd=rate, spheres=True)))
        self.assertFalse(self._takes_midpoint_step(_make_capsule_ball_chain(self.device, 1, qd=((3, 72.0),))))
        self.assertTrue(self._takes_midpoint_step(_make_capsule_ball_chain(self.device, 1, qd=rate)))
        # The same capsule tumbling slowly (0.6 rad/s) stays explicit.
        self.assertFalse(self._takes_midpoint_step(_make_capsule_ball_chain(self.device, 1, qd=((3, 0.5), (5, 0.35)))))

    def test_switch_includes_chain_coupling(self):
        # A straight 14-link rope bends in its plane: every link turns about a transverse
        # principal axis, so no link has gyroscopic motion of its own, yet the chain's
        # Coriolis coupling makes the explicit step drift by several percent per second once
        # the rope has bent.
        model = _make_capsule_ball_chain(self.device, 14, qd=_BENDING_ROPE_QD)
        state0, state1 = self._initial_states(model)
        solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced", substeps=4, solver_iterations=4)
        with wp.ScopedCapture(device=self.device) as capture:
            solver.step(state0, state1, None, None, 1.0 / 60.0)
            solver.step(state1, state0, None, None, 1.0 / 60.0)
        flag = solver._reduced_articulation.system.midpoint.flag
        took_midpoint = []
        for _ in range(3):
            wp.capture_launch(capture.graph)
            took_midpoint.append(bool(flag.numpy()[0]))
        self.assertTrue(all(took_midpoint[1:]))

    def test_switch_grants_joint_damping_dissipation(self):
        # The same bent, whirling hinge chain: undamped, its explicit step drifts and it takes
        # the midpoint step. With joint damping that removes more energy per step than the
        # explicit step's drift, the energy still decreases, so it keeps the explicit step.
        self.assertTrue(self._takes_midpoint_step(_make_capsule_hinge_chain(self.device, 0.0)))
        self.assertFalse(self._takes_midpoint_step(_make_capsule_hinge_chain(self.device, 1.0)))

    def test_coupled_ropes_keep_energy_in_free_flight(self):
        # Ropes whose links turn at 3 to 20 rad/s relative to each other. Each link alone
        # would keep the explicit step, but the chain gains energy on it: the bending rope
        # gained 16% in 30 frames and the tumbling rope tripled.
        tumbling = np.random.default_rng(3)
        tumbling_qd = [(dof, tumbling.normal() * 3.0) for dof in (3, 4, 5)]
        for joint in range(1, 14):
            for axis in range(3):
                tumbling_qd.append((6 + 3 * (joint - 1) + axis, tumbling.normal() * (10.0 if axis == 0 else 3.0)))
        for name, qd in (("bending", _BENDING_ROPE_QD), ("tumbling", tuple(tumbling_qd))):
            with self.subTest(rope=name):
                model = _make_capsule_ball_chain(self.device, 14, qd=qd)
                state0, state1 = self._initial_states(model)
                initial_energy = _kinetic_energy(model, state0)
                initial_momentum = _total_momentum(model, state0)

                state = _run_reduced_frames(model, state0, state1, 30)

                self.assertTrue(np.isfinite(state.body_qd.numpy()).all())
                self.assertLess(abs(_kinetic_energy(model, state) / initial_energy - 1.0), 0.01)
                momentum = _total_momentum(model, state)
                np.testing.assert_allclose(
                    momentum[:3], initial_momentum[:3], atol=2.0e-3 * np.abs(initial_momentum).max()
                )

    def test_midpoint_step_matches_across_execution_paths(self):
        # Serial kernels and the fused warp advance+publish must apply the same
        # midpoint step and publish the same new pose.
        model = _make_capsule_ball_chain(self.device, 4, tilt=0.2, qd=((3, 0.4), (5, 2.0), (12, 25.0), (13, 8.0)))
        results = []
        for path in ("serial", "reference"):
            state0, state1 = self._initial_states(model)
            solver = newton.solvers.SolverPhoenX(
                model,
                reduced_backend="aba",
                joint_mode="reduced",
                substeps=4,
                solver_iterations=4,
            )
            if path == "serial":
                system = solver._reduced_articulation.system
                system.use_warp_advance = False
                system.use_warp_kinematics = False
                system.use_warp_publish = False
            with wp.ScopedCapture(device=self.device) as capture:
                solver.step(state0, state1, None, None, 1.0 / 60.0)
            wp.capture_launch(capture.graph)
            self.assertEqual(int(solver._reduced_articulation.system.midpoint.flag.numpy()[0]), 1)
            results.append((state1.joint_q.numpy(), state1.joint_qd.numpy(), state1.body_q.numpy()))
        # The serial kernels differ only in rounding, which the 25 rad/s tip
        # amplifies to about 1e-5 of its rate within a frame.
        for reference, value in zip(results[1], results[0], strict=True):
            np.testing.assert_allclose(value, reference, rtol=1.0e-4, atol=1.0e-3)

    def test_free_flight_after_impact_keeps_energy_momentum_and_link_spins(self):
        # Right after impact the rope's links spin up to 143 rad/s about their own axes,
        # 0.6 rad per 240 Hz substep. Ball joints act on the link axes and cannot change
        # those spins, the total momentum is conserved, and so is the energy.
        model = _make_capsule_ball_chain(self.device, 6)
        state0, state1 = model.state(), model.state()
        for state in (state0, state1):
            _set_rope_state(model, state)
        initial_energy = _kinetic_energy(model, state0)
        initial_momentum = _total_momentum(model, state0)
        initial_spins = _link_axial_spin(state0)
        self.assertGreater(initial_spins.max(), 140.0)

        # The spin bound below is the articulated-body path's: the spins oscillate by up to
        # 3.4 rad/s at the midpoint solve's residual, and another backend ends at another phase.
        state = _run_reduced_frames(model, state0, state1, 30, reduced_backend="aba")

        self.assertTrue(np.isfinite(state.body_qd.numpy()).all())
        self.assertLess(abs(_kinetic_energy(model, state) / initial_energy - 1.0), 0.01)
        # Steps whose explicit drift fits the energy budget stay explicit and move the spins
        # by up to about 1% of the fastest one.
        np.testing.assert_allclose(_link_axial_spin(state), initial_spins, atol=1.0)
        momentum = _total_momentum(model, state)
        # Float32 rounding moves the 10 kg m/s linear momentum by about 1e-4 of itself.
        np.testing.assert_allclose(momentum[:3], initial_momentum[:3], atol=2.0e-4 * np.abs(initial_momentum[:3]).max())
        np.testing.assert_allclose(momentum[3:], initial_momentum[3:], atol=2.0e-3 * np.abs(initial_momentum[3:]).max())

    def test_tumbling_rope_from_articulation_rain_stays_finite_without_energy_gain(self):
        # In free flight from this state the rope's midpoint step equations lose their
        # nearby solution at 240 Hz: the fixed point stalls, and accepting it gained 37%
        # energy in one substep and overflowed within a frame. Halved substeps converge.
        # Over longer flights the converged steps' 1e-8 residual lets this rope, turning
        # 0.24 rad per substep, drift by a few percent (6% in 30 frames).
        model = _make_capsule_ball_chain(self.device, 14)
        state0, state1 = model.state(), model.state()
        for state in (state0, state1):
            _set_rope_state(model, state, _RAIN_ROPE_Q, _RAIN_ROPE_QD)
        initial_energy = _kinetic_energy(model, state0)
        initial_momentum = _total_momentum(model, state0)

        state = _run_reduced_frames(model, state0, state1, 10)

        self.assertTrue(np.isfinite(state.body_qd.numpy()).all())
        self.assertLess(_kinetic_energy(model, state) / initial_energy, 1.02)
        momentum = _total_momentum(model, state)
        np.testing.assert_allclose(momentum[:3], initial_momentum[:3], atol=1.0e-3 * np.abs(initial_momentum[:3]).max())

    def test_tumbling_tilted_capsule_keeps_energy_and_angular_momentum(self):
        # A capsule tilted by 0.3 rad tumbles at 60 rad/s about world x, 0.25 rad per substep.
        # Its world angular momentum is fixed while the anisotropic inertia rotates.
        model = _make_capsule_ball_chain(self.device, 1, tilt=0.3, qd=((3, 60.0),))
        state0, state1 = self._initial_states(model)
        initial_energy = _kinetic_energy(model, state0)
        initial_momentum = _total_momentum(model, state0)

        state = _run_reduced_frames(model, state0, state1, 120)

        self.assertLess(abs(_kinetic_energy(model, state) / initial_energy - 1.0), 5.0e-3)
        np.testing.assert_allclose(_total_momentum(model, state), initial_momentum, atol=1.0e-4)

    def test_rigidly_spinning_two_link_chain_keeps_energy(self):
        # A straight two-link chain starts turning as one body at 72 rad/s, off its principal axes.
        model = _make_capsule_ball_chain(self.device, 2, qd=((3, 60.0), (5, 40.0)))
        state0, state1 = self._initial_states(model)
        initial_energy = _kinetic_energy(model, state0)
        initial_momentum = _total_momentum(model, state0)

        state = _run_reduced_frames(model, state0, state1, 120)

        self.assertLess(abs(_kinetic_energy(model, state) / initial_energy - 1.0), 5.0e-3)
        # Float32 rounding drifts the momentum by about 4e-7 of its size per substep.
        momentum = _total_momentum(model, state)
        np.testing.assert_allclose(momentum, initial_momentum, atol=1.0e-3 * np.abs(initial_momentum).max())

    def test_spinning_rope_falls_onto_ground_without_gaining_energy(self):
        # A spinning ball-jointed rope lands on rough ground. Friction makes the links roll
        # fast about their own axes; the impact may only remove energy.
        for links in (6, 14):
            with self.subTest(links=links):
                model = _make_capsule_ball_chain(self.device, links, tilt=0.3, qd=((5, 6.0),), falling=True)
                state0, state1 = self._initial_states(model)
                solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced", substeps=4, solver_iterations=4)
                contacts = model.contacts()
                with wp.ScopedCapture(device=self.device) as capture:
                    model.collide(state0, contacts)
                    solver.step(state0, state1, None, contacts, 1.0 / 60.0)
                    model.collide(state1, contacts)
                    solver.step(state1, state0, None, contacts, 1.0 / 60.0)
                impact_energy = None
                took_midpoint = False
                flag = solver._reduced_articulation.system.midpoint.flag
                for _ in range(30):
                    wp.capture_launch(capture.graph)
                    energy = _total_energy(model, state0)
                    self.assertTrue(np.isfinite(state0.body_qd.numpy()).all())
                    if impact_energy is None:
                        if int(contacts.rigid_contact_count.numpy()[0]) > 0:
                            impact_energy = energy
                        continue
                    took_midpoint = took_midpoint or bool(flag.numpy()[0])
                    self.assertLess(energy, impact_energy * 1.002)
                self.assertIsNotNone(impact_energy)
                # The rolling, tumbling links sent the rope through the midpoint step.
                self.assertTrue(took_midpoint)


if __name__ == "__main__":
    unittest.main()
