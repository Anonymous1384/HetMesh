"""Exact phase counts, directed port isolation and projection invariants."""

from collections import Counter
from itertools import product
from random import Random

import pytest

from hetmesh.contract import (
    AdmissionPolicy,
    BufferKind,
    ClusterTopology,
    CopyPath,
    DeliveryScope,
    DeliveryTree,
    DirectionalVisibility,
    GpuCapability,
    GpuSpec,
    Hop,
    HopKind,
    MobilityCapability,
    NicSpec,
    OrderingMode,
    RoutedSlice,
    SliceRange,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import EdgeColorCache, build_submission_orders, color_bipartite_edges


def verify(edges):
    colors, count = color_bipartite_edges(edges)
    assert set(colors) == set(edges)
    degrees = Counter(endpoint for edge in set(edges) for endpoint in enumerate(edge))
    assert count == max(degrees.values(), default=0)
    assert set(colors.values()) == set(range(count))
    occupied = set()
    for edge, phase in colors.items():
        for port in enumerate(edge):
            assert (port, phase) not in occupied
            occupied.add((port, phase))
    return colors, count


@pytest.mark.parametrize("m,n", [(8, 8), (32, 8), (8, 32)])
def test_complete_rectangles(m, n):
    edges = [(3 * i, 5 * j + 1) for i, j in product(range(m), range(n))]
    colors, count = verify(edges)
    assert count == max(m, n)
    assert all(colors[3 * i, 5 * j + 1] == (j - i) % count for i, j in product(range(m), range(n)))


def test_disjoint_path_cycle_and_matching():
    cycle = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 0)]
    path = [(3, 3), (3, 4), (4, 4), (4, 5), (5, 5)]
    assert verify(cycle + path)[1] == 2
    assert verify([(3, 1), (1, 3), (2, 2)])[1] == 1


def test_all_three_by_three_subgraphs():
    grid = list(product(range(3), repeat=2))
    for mask in range(1 << len(grid)):
        verify([edge for i, edge in enumerate(grid) if mask & (1 << i)])


def test_random_skewed_graphs():
    rng = Random(42)
    for _ in range(250):
        edges = [
            (i, j)
            for i, j in product(range(8), repeat=2)
            if rng.random() < (0.85 if min(i, j) < 2 else 0.21)
        ]
        rng.shuffle(edges)
        assert verify(edges) == color_bipartite_edges(edges[::-1])


def test_empty_and_cached_results_are_isolated():
    assert color_bipartite_edges([]) == ({}, 0)
    cache = EdgeColorCache()
    edges = [(2, 1), (0, 3), (0, 1), (2, 1)]
    first, count = color_bipartite_edges(edges, cache=cache)
    assert (cache.hits, cache.misses) == (0, 1)
    first.clear()
    assert color_bipartite_edges(edges[::-1], cache=cache) == verify(edges)
    assert count == 2 and (cache.hits, cache.misses) == (1, 1)
    cache.clear()
    assert (cache.hits, cache.misses) == (0, 0)
    color_bipartite_edges(edges, cache=cache)
    assert cache.misses == 1


def topology():
    cap = GpuCapability(
        DirectionalVisibility(Visibility.TENSOR, Visibility.TENSOR),
        MobilityCapability(CopyPath.D2D),
        OrderingMode.STREAM_EVENT,
        TransformationCapability(),
    )
    nodes = ("a", "b", "c", "c")
    gpus = tuple(GpuSpec(i, n, n, n, n, cap) for i, n in enumerate(nodes))
    nics = tuple(NicSpec(n, n, 0, 100) for n in ("a", "b", "c"))
    return ClusterTopology("test", gpus, nics, (), 1, 100, 100)


def route(src, dst, kind=HopKind.FABRIC_RDMA):
    nodes = ("a", "b", "c", "c")
    hop = Hop(src, dst, kind, BufferKind.TENSOR, BufferKind.TENSOR, nodes[src], nodes[dst])
    tree = DeliveryTree(DeliveryScope.FLAT, src, (hop,), (dst,))
    return RoutedSlice(0, tree, 1, (SliceRange(0, 0, 1),))


def test_duplex_projection_and_route_index_grouping():
    routes = [route(0, 1), route(1, 0), route(0, 1), route(2, 3), route(2, 0, HopKind.LOCAL_RELAY)]
    cache = EdgeColorCache()
    orders, count = build_submission_orders(routes, topology(), cache=cache)
    assert count == 1 and [o.gpu_id for o in orders] == [0, 1]
    assert orders[0].entries == orders[1].entries
    tx, rx = orders[0].entries
    assert (tx.phase, tx.edge_id, tx.src_nic, tx.dst_nic) == (0, 0, "a", "b")
    assert (rx.phase, rx.edge_id, rx.src_nic, rx.dst_nic) == (0, 1, "b", "a")
    assert tx.routed_slice_indices == (0, 2) and rx.routed_slice_indices == (1,)
    window, count = build_submission_orders(
        routes, topology(), cache=cache, admission_policy=AdmissionPolicy.WINDOW, window_size=3
    )
    assert count == 1 and cache.hits == 1
    assert all(o.window_size == 3 and o.entries == orders[0].entries for o in window)


def test_phase_order_precedes_edge_id_and_local_only_is_empty():
    routes = [route(2, 1), route(0, 2), route(1, 0), route(0, 1), route(1, 2)]
    orders, count = build_submission_orders(routes, topology())
    assert count == 2
    for order in orders:
        keys = [(e.phase, e.edge_id) for e in order.entries]
        assert keys == sorted(keys)
    assert build_submission_orders([route(2, 3)], topology()) == ((), 0)
