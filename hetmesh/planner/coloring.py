"""Optimal bipartite edge phases and per-GPU submission projections."""

from collections import defaultdict, deque
from collections.abc import Sequence

from ..contract import (
    AdmissionPolicy,
    ClusterTopology,
    HopKind,
    RoutedSlice,
    SubmissionEntry,
    SubmissionOrder,
)
from ..contract.capability import _integer

Edge = tuple[int, int]


class EdgeColorCache:
    """Cache a private copy of each coloring by its set of directed edges."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.hits = self.misses = 0
        self._entries = {}

    def _get(self, key):
        if key in self._entries:
            self.hits += 1
            colors, count = self._entries[key]
            return colors.copy(), count
        self.misses += 1
        return None


def _alternate(edges, adjacent):
    colors = {}
    for edge in edges:
        if edge in colors:
            continue
        colors[edge] = 0
        queue = deque([edge])
        while queue:
            current = queue.popleft()
            for side, gpu in enumerate(current):
                for other in adjacent[side, gpu]:
                    if other not in colors:
                        colors[other] = 1 - colors[current]
                        queue.append(other)
    return colors


def _kempe(edges, degree):
    """Swap two colors along a maximal alternating path from the TX vertex."""
    palette = set(range(degree))
    used = defaultdict(dict)
    colors = {}
    for edge in edges:
        tx, rx = (0, edge[0]), (1, edge[1])
        left = palette.difference(used[tx])
        right = palette.difference(used[rx])
        shared = left & right
        if shared:
            color = min(shared)
        else:
            first, color = min(left), min(right)
            # Start with the color missing at RX. Bipartite parity prevents
            # this chain from ending at RX, so it stays free there.
            vertex, current = tx, color
            chain = []
            while current in used[vertex]:
                old = used[vertex][current]
                chain.append(old)
                side = 1 - vertex[0]
                vertex = (side, old[side])
                current = first if current == color else color
            for old in chain:
                for endpoint in enumerate(old):
                    del used[endpoint][colors[old]]
            for old in chain:
                colors[old] = first if colors[old] == color else color
                for endpoint in enumerate(old):
                    used[endpoint][colors[old]] = old
        colors[edge] = color
        used[tx][color] = used[rx][color] = edge
    return colors


def color_bipartite_edges(
    edges: Sequence[Edge], *, cache: EdgeColorCache | None = None
) -> tuple[dict[Edge, int], int]:
    """Color TX and RX as disjoint vertex sets, even for a duplex GPU."""
    key = frozenset(edges)
    if cache is not None:
        result = cache._get(key)
        if result is not None:
            return result
    ordered = tuple(sorted(key))
    tx = sorted({u for u, _ in ordered})
    rx = sorted({v for _, v in ordered})
    if not ordered:
        colors, count = {}, 0
    elif len(ordered) == len(tx) * len(rx):
        count = max(len(tx), len(rx))
        colors = {(u, v): (j - i) % count for i, u in enumerate(tx) for j, v in enumerate(rx)}
    else:
        adjacent = defaultdict(list)
        for edge in ordered:
            for endpoint in enumerate(edge):
                adjacent[endpoint].append(edge)
        count = max(map(len, adjacent.values()))
        colors = _alternate(ordered, adjacent) if count <= 2 else _kempe(ordered, count)
    if cache is not None:
        cache._entries[key] = (colors.copy(), count)
    return colors, count


def build_submission_orders(
    routes: Sequence[RoutedSlice],
    topology: ClusterTopology,
    *,
    admission_policy: AdmissionPolicy = AdmissionPolicy.UNCONSTRAINED,
    window_size: int | None = None,
    cache: EdgeColorCache | None = None,
) -> tuple[tuple[SubmissionOrder, ...], int]:
    """Group all routed slice indices for each unique inter-node fabric edge."""
    if admission_policy is AdmissionPolicy.WINDOW:
        _integer(window_size, "window_size", 1)
    elif window_size is not None:
        raise ValueError("window_size requires WINDOW admission")
    indices = defaultdict(set)
    nics = {}
    for index, route in enumerate(routes):
        for hop in route.tree.hops:
            if hop.kind is not HopKind.FABRIC_RDMA:
                continue
            src, dst = topology.gpu(hop.src_gpu), topology.gpu(hop.dst_gpu)
            if src.node_id == dst.node_id:
                continue
            edge = (hop.src_gpu, hop.dst_gpu)
            if (hop.src_nic, hop.dst_nic) != (src.nic_id, dst.nic_id):
                raise ValueError(f"inconsistent NICs for edge {edge}")
            nics[edge] = (src.nic_id, dst.nic_id)
            indices[edge].add(index)
    colors, count = color_bipartite_edges(tuple(indices), cache=cache)
    orders = defaultdict(list)
    for edge_id, edge in enumerate(sorted(indices)):
        entry = SubmissionEntry(
            colors[edge], edge_id, *edge, *nics[edge], tuple(sorted(indices[edge]))
        )
        for gpu in edge:
            orders[gpu].append(entry)
    return (
        tuple(
            SubmissionOrder(
                gpu,
                tuple(sorted(entries, key=lambda e: (e.phase, e.edge_id))),
                admission_policy,
                window_size,
            )
            for gpu, entries in sorted(orders.items())
        ),
        count,
    )
