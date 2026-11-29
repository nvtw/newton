# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Auxiliary constraint solves that finish every dispatcher's solve and relax phases."""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

if TYPE_CHECKING:
    from newton._src.solvers.phoenx.simulation import PhoenXWorld


def solve_auxiliary_constraints(world: PhoenXWorld, idt: wp.float32, *, relax: bool) -> None:
    """Finish a PGS phase: owned or direct contacts, maximal trees, and reduced articulations.

    Mass-splitting dispatchers call this after their copy-state reconciliation.
    """
    projector = world._maximal_tree_projector
    if relax:
        world._solve_direct_contacts(use_bias=False, refresh_mobility=False)
        if projector is not None:
            if not world._direct_tree_contacts:
                projector.project(use_bias=False, idt=idt)
            world._solve_maximal_articulated_contacts(use_bias=False, refresh_mobility=False)
    else:
        world._solve_owned_contacts_after_sweeps()
        if projector is not None:
            # The owned-contact warm start factored the trees at these poses; a
            # bounded drive may have changed some trees' generalized mass since.
            skip_unchanged = bool(world._direct_tree_contacts and world._tree_response_factored)
            if world._direct_tree_contacts:
                projector.factor_contact_response(skip_unchanged=skip_unchanged)
            else:
                projector.project(use_bias=True, idt=idt)
            world._solve_maximal_articulated_contacts(
                use_bias=True, refresh_mobility=True, skip_unchanged=skip_unchanged
            )
    if world._reduced_constraints_active_this_step:
        world._reduced_articulation.solve_constraints(world, idt, relax=relax)


__all__ = ["solve_auxiliary_constraints"]
