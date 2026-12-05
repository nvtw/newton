# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Radix sort over the active prefix of a capacity-sized buffer inside a captured graph."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import warp as wp

# Active-prefix sort: CUB sorts a host-sized range, but the active count is
# device state. Sorting the whole capacity spends most passes on sentinels
# when buffers are sized for worst-case contact counts. A short ladder of
# conditional graph branches sorts the smallest power-of-two prefix that
# strictly contains the active entries. Each sort descends a search tree over
# the levels, a few predicates that cost little next to the skipped radix passes.

#: Smallest prefix worth a separate branch; below this one launch dominates.
_ACTIVE_PREFIX_MIN_ITEMS = 1 << 16
#: Largest capacity reduction tried, as a power of two.
_ACTIVE_PREFIX_MAX_SHIFT = 12


def active_prefix_sort_levels(count: int) -> int:
    """Return the number of prefix sizes ``count >> k`` used for ``count`` keys."""
    levels = 1
    while levels <= _ACTIVE_PREFIX_MAX_SHIFT and (count >> levels) >= _ACTIVE_PREFIX_MIN_ITEMS:
        levels += 1
    return levels


@wp.kernel(enable_backward=False)
def _select_active_prefix_kernel(
    active_length: wp.array[int], count: int, sizes: int, small_items: int, flags: wp.array[wp.int32]
):
    # One flag per node of the search tree over the leaves: whether the chosen
    # leaf lies at or before the node's pivot. Leaf ``k < sizes`` is the prefix
    # size ``count >> k``; leaf ``sizes`` is the small-count path where ``small_items``
    # is not negative.
    node = wp.tid()
    n = active_length[0]
    chosen = int(0)
    for shift in range(1, sizes):
        if n < (count >> shift):
            chosen = shift
    high = sizes - 1
    if small_items >= 0:
        high = sizes
        if n <= small_items:
            chosen = sizes
    # The pivot of a node of the balanced tree over the leaves, nodes in preorder. A table of
    # them would be uploaded while a graph is captured, and uploaded again from memory that
    # is long gone on every replay.
    low = int(0)
    index = int(0)
    pivot = (low + high) // 2
    while index != node:
        # The left subtree holds one node less than its leaves.
        if node <= index + (pivot - low):
            high = pivot
            index += 1
        else:
            index += 1 + (pivot - low)
            low = pivot + 1
        pivot = (low + high) // 2
    flags[node] = wp.int32(1) if chosen <= pivot else wp.int32(0)


@wp.kernel(enable_backward=False)
def _restore_sort_scratch_kernel(keys: wp.array[wp.int64], values: wp.array[int], prefix: int):
    # The prefix sort used [prefix, 2 * prefix) as ping-pong storage. Its
    # last sorted key is a sentinel because the active entries end earlier.
    tid = wp.tid()
    keys[prefix + tid] = keys[prefix - 1]
    values[prefix + tid] = values[prefix - 1]


@wp.kernel(enable_backward=False)
def _restore_sort_scratch_int_kernel(keys: wp.array[int], values: wp.array[int], prefix: int):
    tid = wp.tid()
    keys[prefix + tid] = keys[prefix - 1]
    values[prefix + tid] = values[prefix - 1]


#: Capacity from which a group of kernels is worth launching through :func:`dispatch_active_prefix`:
#: the choice costs about 10 us, a kernel over two million idle threads about as much.
ACTIVE_DISPATCH_MIN_ITEMS = 1 << 21

#: Active entries up to which one pass that ranks every key against all others beats the
#: radix sort, whose eight passes over 64-bit keys each cost a launch however few keys there are.
_RANK_SORT_MAX_ITEMS = 1024


@wp.kernel(enable_backward=False)
def _rank_sort_scatter_kernel(
    keys: wp.array[wp.int64], values: wp.array[int], active_length: wp.array[int], count: int
):
    # Stable: equal keys keep their order. The sorted entries land in the ping-pong half.
    i = wp.tid()
    n = active_length[0]
    if i >= n:
        return
    key = keys[i]
    rank = int(0)
    for j in range(n):
        other = keys[j]
        if other < key or (other == key and j < i):
            rank += 1
    keys[count + rank] = key
    values[count + rank] = values[i]


@wp.kernel(enable_backward=False)
def _rank_sort_scatter_int_kernel(keys: wp.array[int], values: wp.array[int], active_length: wp.array[int], count: int):
    i = wp.tid()
    n = active_length[0]
    if i >= n:
        return
    key = keys[i]
    rank = int(0)
    for j in range(n):
        other = keys[j]
        if other < key or (other == key and j < i):
            rank += 1
    keys[count + rank] = key
    values[count + rank] = values[i]


@wp.kernel(enable_backward=False)
def _rank_sort_gather_kernel(keys: wp.array[wp.int64], values: wp.array[int], active_length: wp.array[int], count: int):
    i = wp.tid()
    if i < active_length[0]:
        keys[i] = keys[count + i]
        values[i] = values[count + i]


@wp.kernel(enable_backward=False)
def _rank_sort_gather_int_kernel(keys: wp.array[int], values: wp.array[int], active_length: wp.array[int], count: int):
    i = wp.tid()
    if i < active_length[0]:
        keys[i] = keys[count + i]
        values[i] = values[count + i]


def dispatch_active_prefix(
    active_length: wp.array[int],
    count: int,
    flags: wp.array[wp.int32],
    body: Callable[[int], None],
    small: Callable[[], None] | None = None,
    small_items: int = 0,
) -> None:
    """Call ``body(prefix)`` for the smallest size ``count >> k`` that strictly contains the active entries.

    ``body`` launches its kernels over ``prefix`` instead of ``count`` threads. Inside a
    captured graph the size is chosen on the device in every replay: ``body`` is captured
    once per size, and a search tree of conditional nodes picks one. ``flags`` must contain
    :func:`active_prefix_sort_levels` entries for ``count``. ``body`` must not allocate.
    ``small``, if given, runs instead when at most ``small_items`` entries are active; it
    is one more leaf of the same search tree.
    """
    levels = flags.shape[0]
    if levels != active_prefix_sort_levels(count):
        raise ValueError(f"flags must contain {active_prefix_sort_levels(count)} entries, got {levels}")
    leaves = levels + (small is not None)
    if leaves == 1 or not flags.device.is_cuda:
        body(count)
        return
    wp.launch(
        _select_active_prefix_kernel,
        dim=leaves - 1,
        inputs=[active_length, count, levels, small_items if small is not None else -1],
        outputs=[flags],
        device=flags.device,
    )

    def leaf(index: int) -> None:
        if index == levels:
            small()
        else:
            body(count >> index)

    # A conditional graph node costs a few microseconds: descend a search tree over the
    # leaves instead of testing each in turn. Nodes are numbered in preorder.
    node = 0

    def descend(low: int, high: int) -> None:
        nonlocal node
        if low == high:
            leaf(low)
            return
        flag = flags[node : node + 1]
        node += 1
        middle = (low + high) // 2
        left_node = node

        def left() -> None:
            nonlocal node
            node = left_node
            descend(low, middle)

        # The right subtree's nodes follow the left subtree's in preorder.
        right_node = left_node + (middle - low)

        def right() -> None:
            nonlocal node
            node = right_node
            descend(middle + 1, high)

        wp.capture_if(flag, on_true=left, on_false=right)

    descend(0, leaves - 1)


def radix_sort_prefix(keys: wp.array, values: wp.array[int], prefix: int, end_bit: int | None = None) -> None:
    """Sort the first ``prefix`` of ``keys.shape[0] // 2`` int32 or int64 keys with their values.

    The sort uses the entries after the prefix as scratch; they get the sentinel back, which
    the last entry of the sorted prefix must hold.
    """
    count = keys.shape[0] // 2
    wp.utils.radix_sort_pairs(keys, values, prefix, end_bit=end_bit)
    if prefix < count:
        wp.launch(
            _restore_sort_scratch_kernel if keys.dtype == wp.int64 else _restore_sort_scratch_int_kernel,
            dim=min(prefix, count - prefix),
            inputs=[keys, values, prefix],
            device=keys.device,
        )


def radix_sort_active_prefix(
    keys: wp.array,
    values: wp.array[int],
    active_length: wp.array[int],
    flags: wp.array[wp.int32],
    end_bit: int | None = None,
    prefix: int | None = None,
) -> None:
    """Sort int32 or int64 ``keys[:count]`` whose entries past ``active_length`` hold one sentinel.

    ``count = keys.shape[0] // 2`` and ``flags`` must contain
    :func:`active_prefix_sort_levels` entries. The sentinel must sort after
    every active key. Afterwards all of ``keys[:count]`` is sorted and its
    tail again holds the sentinel; tail values are unspecified. Few active
    entries are ranked against each other instead, in two launches.

    A caller inside :func:`dispatch_active_prefix` passes its ``prefix`` and the flags of
    that dispatch: only ``keys[:prefix]`` is sorted and needs the sentinel behind the
    active entries.
    """
    radix_sort_active_prefix_group(((keys, values, end_bit),), active_length, flags, prefix=prefix)


def radix_sort_active_prefix_group(
    sorts: Sequence[tuple[wp.array, wp.array[int], int | None]],
    active_length: wp.array[int],
    flags: wp.array[wp.int32],
    prefix: int | None = None,
) -> None:
    """Sort several ``(keys, values, end_bit)`` arrays of one active length as :func:`radix_sort_active_prefix` does.

    All key arrays must have the same length. The size is chosen once for all of them, so
    a captured graph descends one search tree instead of one per sort.
    """
    count = sorts[0][0].shape[0] // 2
    if any(keys.shape[0] // 2 != count for keys, _, _ in sorts):
        raise ValueError("all key arrays of a sort group must have the same length")
    device = sorts[0][0].device

    def rank() -> None:
        for keys, values, _ in sorts:
            wide = keys.dtype == wp.int64
            for kernel in (
                _rank_sort_scatter_kernel if wide else _rank_sort_scatter_int_kernel,
                _rank_sort_gather_kernel if wide else _rank_sort_gather_int_kernel,
            ):
                wp.launch(kernel, dim=_RANK_SORT_MAX_ITEMS, inputs=[keys, values, active_length, count], device=device)

    def radix(size: int) -> None:
        for keys, values, end_bit in sorts:
            radix_sort_prefix(keys, values, size, end_bit)

    ranked = device.is_cuda and count > _RANK_SORT_MAX_ITEMS
    if prefix is None:
        # Ranking is one more leaf of the search tree over the prefix sizes.
        dispatch_active_prefix(
            active_length, count, flags, radix, small=rank if ranked else None, small_items=_RANK_SORT_MAX_ITEMS
        )
    elif not ranked:
        radix(prefix)
    else:
        # The enclosing dispatch already chose the size; its last flag is free.
        few = flags[flags.shape[0] - 1 :]
        wp.launch(
            _select_active_prefix_kernel,
            dim=1,
            inputs=[active_length, prefix, 1, _RANK_SORT_MAX_ITEMS],
            outputs=[few],
            device=device,
        )
        wp.capture_if(few, on_true=lambda: radix(prefix), on_false=rank)


__all__ = [
    "ACTIVE_DISPATCH_MIN_ITEMS",
    "active_prefix_sort_levels",
    "dispatch_active_prefix",
    "radix_sort_active_prefix",
    "radix_sort_active_prefix_group",
    "radix_sort_prefix",
]
