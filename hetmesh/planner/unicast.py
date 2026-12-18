"""Exact rail allocation in normalized bytes with one-thread dual simplex.

Cold solves price omitted same-rail paths against a restricted master.
Persistent replanning keeps a full fixed matrix and updates only bounds.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite

import highspy
import numpy as np

from ..contract import (
    AllocationClass,
    BufferKind,
    ClusterTopology,
    DeliveryScope,
    DeliveryTree,
    LogicalDemand,
    Visibility,
)
from .balp import BalpSolution, _check, _optimize
from .resources import GBPS_TO_BYTES_PER_SEC, ResourceModel

PRICE_TOL = 1e-10
Pair = tuple[int, int, float]
_INF = highspy.kHighsInf
_SIDE_FIELDS = ("gpus", "nics", "nic_of_port", "rail_ids", "nic_bw", "relay_bw", "nodes")


@dataclass(frozen=True)
class UnicastRailSpec:
    """Indexed ports and NICs. Rates are bytes/s, zero disables a NIC or relay.

    Optional node labels partition each side into independent local cliques.
    Relay rates are indexed by the original source or final destination.
    """

    src_gpus: tuple[int, ...]
    dst_gpus: tuple[int, ...]
    src_nics: tuple[str, ...]
    dst_nics: tuple[str, ...]
    src_nic_of_port: tuple[int, ...]
    dst_nic_of_port: tuple[int, ...]
    src_rail_ids: tuple[int, ...]
    dst_rail_ids: tuple[int, ...]
    src_nic_bw: tuple[float, ...]
    dst_nic_bw: tuple[float, ...]
    src_relay_bw: tuple[float, ...]
    dst_relay_bw: tuple[float, ...]
    cross_rail_ratio: float
    src_nodes: tuple[str, ...] = ()
    dst_nodes: tuple[str, ...] = ()

    def __post_init__(self):
        if not 0 <= self.cross_rail_ratio <= 1:
            raise ValueError("cross_rail_ratio must be in [0, 1]")
        for side in ("src", "dst"):
            fields = self._fields(side)
            if not all(isinstance(field, tuple) for field in fields):
                raise TypeError("rail specification arrays must be tuples")
            gpus, nics, mapping, rails, bw, relay, nodes = fields
            if not gpus or len(set(gpus)) != len(gpus) or len(set(nics)) != len(nics):
                raise ValueError("expected unique GPUs and NICs on each side")
            if len(rails) != len(nics) or len(bw) != len(nics):
                raise ValueError("rail and bandwidth arrays must match NIC count")
            if (
                len(mapping) != len(gpus)
                or len(relay) != len(gpus)
                or (nodes and len(nodes) != len(gpus))
            ):
                raise ValueError("port arrays must match GPU count")
            if any(
                not isinstance(i, (int, np.integer)) or i < 0 for i in (*gpus, *rails, *mapping)
            ):
                raise ValueError("GPU, rail and NIC indices must be nonnegative integers")
            if any(i >= len(nics) for i in mapping):
                raise ValueError("invalid port to NIC mapping")
            if any(v < 0 or not isfinite(v) for v in (*bw, *relay)):
                raise ValueError("rates must be finite and nonnegative")

    def _fields(self, side):
        return tuple(getattr(self, side + "_" + name) for name in _SIDE_FIELDS)

    @classmethod
    def from_topology(cls, topology: ClusterTopology, demands: Sequence[LogicalDemand]):
        spec = _rail_spec(ResourceModel(topology), demands)
        if spec is None:
            raise ValueError("topology and demands are not separable unicast")
        return spec


@dataclass(frozen=True)
class UnicastRailSolution:
    flows: dict[tuple[int, int, int, int], float]
    fluid_makespan_s: float
    total_cost_s: float
    formulation: str
    warm_start_used: bool
    stage_stats: dict[str, dict]


def _rail_spec(model, demands):
    """Prove each port choice has exactly the rows represented by the compact LP."""
    if not demands or any(len(d.sources) != 1 or len(d.targets) != 1 for d in demands):
        return None
    topo = model.topology
    gpu = {g.gpu_id: g for g in topo.gpus}
    if any(i not in gpu for d in demands for i in d.sources + d.targets):
        raise ValueError("unknown GPU in unicast demand")
    src = {gpu[d.sources[0]].node_id for d in demands}
    dst = {gpu[d.targets[0]].node_id for d in demands}
    nodes = src | dst
    if src & dst or nodes.intersection(dict(topo.pcie_by_node)):
        return None

    groups = defaultdict(list)
    roles = set()
    for g in topo.gpus:
        if g.node_id not in nodes:
            continue
        vis = g.capability.visibility_for(AllocationClass.APP_TENSOR)
        if Visibility.HOST_ONLY in (vis.send, vis.receive):
            return None
        groups[g.node_id].append(g.gpu_id)
        for prefix in (("tx", "xo") if g.node_id in src else ("rx", "xi")):
            roles.add(f"{prefix}:{g.nic_id}")

    rates = {}
    for link in topo.local_links:
        a, b = link.src_gpu, link.dst_gpu
        node = gpu[a].node_id
        if node not in nodes and gpu[b].node_id not in nodes:
            continue
        if node != gpu[b].node_id or link.shared_engine_id is not None or (a, b) in rates:
            return None
        roles.add(f"local:{a}->{b}:{link.kind}")
        rates[a, b] = link.bandwidth_gbps * GBPS_TO_BYTES_PER_SEC
    if any(role in roles for engine in topo.shared_engines for role, _ in engine.role_rates_gbps):
        return None

    speeds = {}
    for node, ranks in groups.items():
        unique = {rates.get((a, b), 0) for a in ranks for b in ranks if a != b}
        if len(unique) > 1:
            return None
        speeds[node] = next(iter(unique), 0)
        for a in ranks:
            hops = model.legal_local_hops(a)
            if speeds[node] and len(hops) != len(ranks) - 1:
                return None
            if any(BufferKind.PINNED_HOST in (h.src_buffer, h.dst_buffer) for h in hops):
                return None

    fields = {}
    for side, selected in (("src", src), ("dst", dst)):
        ranks = tuple(sorted(i for node in selected for i in groups[node]))
        nics = tuple(nic for nic in topo.nics if nic.node_id in selected)
        names = tuple(nic.nic_id for nic in nics)
        indices = {name: i for i, name in enumerate(names)}
        values = (
            ranks,
            names,
            tuple(indices[gpu[i].nic_id] for i in ranks),
            tuple(n.rail_id for n in nics),
            tuple(n.bandwidth_gbps * GBPS_TO_BYTES_PER_SEC if n.active else 0 for n in nics),
            tuple(speeds[gpu[i].node_id] for i in ranks),
            tuple(gpu[i].node_id for i in ranks),
        )
        for key, val in zip(_SIDE_FIELDS, values):
            fields[side + "_" + key] = val
    return UnicastRailSpec(**fields, cross_rail_ratio=topo.cross_rail_ratio)


def is_separable_unicast_rail_model(model: ResourceModel, demands: Sequence[LogicalDemand]) -> bool:
    return _rail_spec(model, demands) is not None


def _traffic(pairs):
    totals = {}
    for g, h, v in pairs:
        if not isfinite(v) or v <= 0:
            raise ValueError("demand volumes must be finite and positive")
        totals[g, h] = totals.get((g, h), 0) + v
    if not totals:
        raise ValueError("expected nonempty traffic")
    support = tuple(sorted(totals))
    return support, np.fromiter(map(totals.__getitem__, support), float, len(support))


class _Side:
    """Dense endpoint lookups for the sparse physical row indices."""

    def __init__(self, spec, side, ids, capacities, redundant):
        gpus, _, mapping, rails, bw, relay, nodes = spec._fields(side)
        index = {g: i for i, g in enumerate(gpus)}
        if any(i not in index for i in ids):
            raise ValueError(f"unknown {side} GPU")
        self.origin = np.array([index[i] for i in ids], np.int32)
        self.gpus = gpus
        self.rail = np.asarray(rails)[list(mapping)]
        self.nic = np.array(mapping, np.int32) + len(capacities)
        capacities.extend(bw)
        self.gate = np.full(len(gpus), -1, np.int32)
        if 0 < spec.cross_rail_ratio < 1:
            self.gate = np.array(mapping, np.int32) + len(capacities)
            capacities.extend(v * spec.cross_rail_ratio for v in bw)
        node = np.asarray(nodes) if nodes else np.zeros(len(gpus))
        local = (node[:, None] == node) & (np.asarray(relay)[:, None] > 0)
        np.fill_diagonal(local, False)
        a, b = np.nonzero(local)
        self.link = np.full(local.shape, -1, np.int32)
        self.link[a, b] = np.arange(len(a)) + len(capacities)
        capacities.extend(np.asarray(relay)[a])
        # A directed relay carries a subset of its proxy NIC's traffic.
        # Drop implied constraints while retaining their full LP2 cost.
        port_bw = np.asarray(bw)[list(mapping)]
        implied = np.asarray(relay)[a] >= port_bw[b]
        redundant.extend(self.link[a[implied], b[implied]])
        active = port_bw > 0
        np.fill_diagonal(local, True)
        self.legal = local & active
        if not self.legal.any(axis=1)[self.origin].all():
            raise ValueError("infeasible traffic: no reachable active NIC")


class _Problem:
    def __init__(self, spec, support, volumes, epsilon):
        if not isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        self.epsilon = epsilon
        self.support = support
        self.scale = volumes.max()
        self.rhs = volumes / self.scale * 1024
        self.cross = 0 < spec.cross_rail_ratio < 1
        capacities, redundant = [], []
        g, h = zip(*support)
        self.src = _Side(spec, "src", g, capacities, redundant)
        self.dst = _Side(spec, "dst", h, capacities, redundant)
        rates = np.asarray(capacities, dtype=float)
        base = rates[rates > 0].min()
        self.times = np.divide(base, rates, out=np.zeros_like(rates), where=rates > 0)
        keep = rates > 0
        keep[redundant] = False
        if spec.cross_rail_ratio == 0:
            # A sole active NIC on one side carries its rail's entire load.
            # Opposite NICs at least as fast are bounded by it. Keep both
            # sets of service times for the busy-time objective.
            for side, peer in ((self.src, self.dst), (self.dst, self.src)):
                for rail in np.unique(side.rail):
                    nics = np.unique(side.nic[(side.rail == rail) & (rates[side.nic] > 0)])
                    if len(nics) == 1 and keep[nics[0]]:
                        opposite = peer.nic[peer.rail == rail]
                        keep[opposite[rates[opposite] >= rates[nics[0]]]] = False
        self.constraints = np.full(len(rates), -1, np.int32)
        self.row_count = np.count_nonzero(keep)
        self.constraints[keep] = np.arange(self.row_count)
        # Without binding relay rows a double relay costs the same on
        # every rail apart from its two NICs. Factor these choices through
        # a common pool, retaining direct and single-relay discounts.
        self.relay_pool = spec.cross_rail_ratio == 0 and all(
            side.legal.all() and not keep[side.link[side.link >= 0]].any()
            for side in (self.src, self.dst)
        )
        self.seconds = self.scale / (1024 * base)
        for side in (self.src, self.dst):
            side.lower = self.rhs.sum() * base / rates[np.unique(side.nic)].sum()
        self.lower = max(self.src.lower, self.dst.lower)

    def joint(self, d, p, q, n_eq):
        a, b = self.src, self.dst
        rows = np.column_stack((a.nic[p], a.link[a.origin[d], p], b.nic[q], b.link[b.origin[d], q]))
        return _Columns.transfer(self, d, p, q, rows, n_eq)

    def marginal(self, side, origin, n_eq, offset=0):
        d, p = np.nonzero(side.legal[origin])
        rows = np.column_stack((side.nic[p], side.link[origin[d], p], side.gate[p]))
        return _Columns.transfer(self, d, p, None, rows, n_eq, offset)


@dataclass(slots=True)
class _Columns:
    """A batch of CSC columns and their flow coordinates."""

    d: np.ndarray
    p: np.ndarray | None
    q: np.ndarray | None
    cost: np.ndarray
    ends: np.ndarray
    index: np.ndarray
    value: np.ndarray

    @classmethod
    def transfer(cls, problem, d, p, q, rows, n_eq, offset=0):
        physical = np.where(rows >= 0, problem.constraints[rows], -1)
        service = np.where(rows >= 0, problem.times[rows], 0.0)
        indices = np.column_stack((d + offset, physical + n_eq))
        mask = indices >= n_eq
        mask[:, 0] = True
        ends = np.cumsum(mask.sum(axis=1), dtype=np.int32)
        values = np.column_stack((np.ones(len(d)), service))[mask]
        return cls(d, p, q, service.sum(axis=1), ends, indices[mask].astype(np.int32), values)

    @classmethod
    def pool(cls, problem):
        """Debit the demand and credit the corresponding pool balance rows."""
        n = len(problem.support)
        d = np.arange(n, dtype=np.int32)
        if problem.cross:
            cost = np.zeros(n)
            links = (n + problem.src.origin, n + len(problem.src.gpus) + problem.dst.origin)
        else:
            # A double relay pays both endpoint copy costs on entry. The
            # outgoing rail choice accounts for the NIC costs separately.
            times = np.append(problem.times, 0.0)
            cost = sum(
                times[side.link].max(axis=1)[side.origin] for side in (problem.src, problem.dst)
            )
            links = (np.full(n, n, np.int32),)
        ends = (1 + len(links)) * (d + 1)
        index = np.column_stack((d, *links)).ravel()
        values = np.tile([1.0] + [-1.0] * len(links), n)
        return cls(d, None, None, cost, ends, index, values)


def _solver():
    # A preceding general BALP solve can initialize the calling thread's
    # scheduler with the default CPU count. Resize it before the first run.
    h = highspy.Highs()
    if h.getThreadSchedulerNumThreads() > 1:
        h.resetThreadScheduler(True)
    for name, value in (
        ("output_flag", False),
        ("threads", 1),
        ("solver", "simplex"),
        ("simplex_strategy", 1),
        ("primal_feasibility_tolerance", 1e-10),
        ("dual_feasibility_tolerance", 1e-10),
    ):
        _check(h.setOptionValue(name, value), name)
    return h


class _Master:
    """Load one CSC matrix. Column zero is the peak in normalized time."""

    def __init__(self, problem, rhs, blocks, busy=False):
        self.h = _solver()
        self.busy = busy
        self.cap = None
        self.lower = 0.0
        self.rhs = rhs
        self.blocks = list(blocks)
        resource = np.arange(problem.row_count, dtype=np.int32) + len(rhs)
        starts = [np.array([0, len(resource)], np.int32)]
        indices = [resource]
        values = [-np.ones(len(resource))]
        costs = [np.array([0.0 if busy else 1.0])]
        for cols in blocks:
            ends, idx, val = cols.ends, cols.index, cols.value
            if not len(ends):
                continue
            starts.append(ends + starts[-1][-1])
            indices.append(idx)
            values.append(val)
            costs.append(cols.cost if busy else np.zeros(len(ends)))
        lp = highspy.HighsLp()
        lp.col_cost_ = np.concatenate(costs)
        lp.num_col_ = len(lp.col_cost_)
        lp.num_row_ = len(rhs) + len(resource)
        lp.col_lower_ = np.zeros(lp.num_col_)
        lp.col_upper_ = np.full(lp.num_col_, _INF)
        lp.row_lower_ = np.r_[rhs, np.full(len(resource), -_INF)]
        lp.row_upper_ = np.r_[rhs, np.zeros(len(resource))]
        matrix = lp.a_matrix_
        matrix.format_ = highspy.MatrixFormat.kColwise
        matrix.start_ = np.concatenate(starts)
        matrix.index_ = np.concatenate(indices)
        matrix.value_ = np.concatenate(values)
        _check(self.h.passModel(lp), "load rail matrix")

    def update(self, rhs):
        changed = np.flatnonzero(rhs != self.rhs).astype(np.int32)
        if changed.size:
            b = rhs[changed]
            _check(self.h.changeRowsBounds(len(b), changed, b, b), "update traffic")
            self.rhs = rhs

    def initialize(self, problem, lower_bound):
        # Each demand starts on its native rail, each endpoint pool on the
        # cheapest reachable port. Physical slacks complete a triangular basis.
        basic, lower = highspy.HighsBasisStatus.kBasic, highspy.HighsBasisStatus.kLower
        selected = np.zeros(len(self.rhs), dtype=np.int32)
        offset = 1
        for block in self.blocks:
            if block.p is None:
                # A pool entry also covers demands without a same-rail path.
                selected[block.d] = offset + block.d
            elif len(block.d):
                eq = block.index[np.r_[0, block.ends[:-1]]]
                origin = problem.src.origin[block.d] if block.q is not None else block.d
                order = np.lexsort((block.p != origin, block.cost, eq))
                chosen = order[np.r_[True, np.diff(eq[order]) != 0]]
                selected[eq[chosen]] = offset + chosen
            offset += len(block.d)
        columns = [lower] * self.h.getNumCol()
        rows = [basic] * self.h.getNumRow()
        for row, col in enumerate(selected.tolist()):
            if col:
                columns[col] = basic
                rows[row] = lower
        basis = highspy.HighsBasis()
        basis.col_status = columns
        basis.row_status = rows
        self.lower = lower_bound
        _check(self.h.changeColBounds(0, lower_bound, _INF), "total capacity bound")
        _check(self.h.setBasis(basis), "initial rail basis")

    def minimize_busy_time(self):
        """Preserve the restricted master and its basis across the two stages."""
        self.busy = True
        costs = np.concatenate(([0.0], *(block.cost for block in self.blocks)))
        ids = np.arange(len(costs), dtype=np.int32)
        _check(self.h.changeColsCost(len(costs), ids, costs), "busy-time objective")

    def run(self, cap=None, pricing=None):
        if cap is not None and cap != self.cap:
            _check(self.h.changeColBounds(0, self.lower, cap), "set global peak")
            self.cap = cap
        stats = {"iterations": 0, "columns_added": 0, "pricing_rounds": 0}
        while True:
            _optimize(self.h, "rail LP2" if self.busy else "rail LP1")
            stats["iterations"] += self.h.getInfo().simplex_iteration_count
            if pricing is None:
                break
            dual = np.asarray(self.h.getSolution().row_dual)
            cols, minimum = pricing.price(dual, self.busy)
            stats["pricing_rounds"] += 1
            stats["min_reduced_cost"] = minimum
            if cols is None:
                break
            count = len(cols.d)
            cost = cols.cost if self.busy else np.zeros(count)
            _check(
                self.h.addCols(
                    count,
                    cost,
                    np.zeros(count),
                    np.full(count, _INF),
                    len(cols.index),
                    np.r_[np.int32(0), cols.ends],
                    cols.index,
                    cols.value,
                ),
                "add priced columns",
            )
            self.blocks.append(cols)
            stats["columns_added"] += count
        stats["columns"] = self.h.getNumCol() - 1
        self.stats = stats
        return self.h.getObjectiveValue()

    def allocations(self):
        values = np.asarray(self.h.getSolution().col_value)
        start = 1
        for cols in self.blocks:
            x = values[start : start + len(cols.d)]
            start += len(cols.d)
            pos = np.flatnonzero(x > 0)
            yield cols, cols.d[pos], (cols.p[pos] if cols.p is not None else None), (
                cols.q[pos] if cols.q is not None else None
            ), x[pos]


def _transport(left, right):
    """Northwest-corner transport of two ordered equal-mass sparse marginals."""
    i = j = 0
    a = b = 0.0
    while i < len(left) and j < len(right):
        if not a:
            a = left[i][1]
        if not b:
            b = right[j][1]
        amount = min(a, b)
        yield left[i][0], right[j][0], amount
        a -= amount
        b -= amount
        i += int(a == 0)
        j += int(b == 0)


def _couple(marginals, flows):
    for d, (left, right) in marginals.items():
        for p, q, value in _transport(left, right):
            flows[d, p, q] += value


def _solution(problem, flows, peak, cost, formulation, stats):
    result = {}
    for (d, p, q), value in flows.items():
        g, h = problem.support[d]
        result[g, h, problem.src.gpus[p], problem.dst.gpus[q]] = float(value * problem.scale / 1024)
    return UnicastRailSolution(
        result,
        float(peak * problem.seconds),
        float(cost * problem.seconds),
        formulation,
        False,
        stats,
    )


def _split(parts, index, origins, demands, amounts, marginal):
    """Distribute each pooled endpoint allocation back to its incident demands."""
    _, ids, proxies, _, values = marginal
    requests, ports = defaultdict(list), defaultdict(list)
    for d, volume in zip(demands, amounts):
        requests[origins[d]].append((d, volume))
    for origin, port, value in zip(ids, proxies, values):
        ports[origin].append((port, value))
    for origin, items in requests.items():
        for d, p, value in _transport(items, ports[origin]):
            parts[d][index].append((p, value))


def _independent(problem):
    endpoints = []
    peak = 0.0
    for side in (problem.src, problem.dst):
        origin, inverse = np.unique(side.origin, return_inverse=True)
        rhs = np.bincount(inverse, weights=problem.rhs)
        cols = problem.marginal(side, origin, len(rhs))
        master = _Master(problem, rhs, [cols])
        master.initialize(problem, side.lower)
        peak = max(peak, master.run())
        endpoints.append((master, inverse))
    parts = defaultdict(lambda: ([], []))
    stats = {}
    cost = 0.0
    for i, (master, inverse) in enumerate(endpoints):
        label = "src" if i == 0 else "dst"
        stats[label + "_lp1"] = master.stats
        master.minimize_busy_time()
        cost += master.run((1 + problem.epsilon) * peak)
        stats[label + "_lp2"] = master.stats
        _split(parts, i, inverse, range(len(inverse)), problem.rhs, next(master.allocations()))
    flows = defaultdict(float)
    _couple(parts, flows)
    return _solution(problem, flows, peak, cost, "independent_marginal", stats)


class _Pricing:
    """Price same-rail choices in bounded tiles, storing only selected columns."""

    def __init__(self, problem, n_eq):
        self.problem, self.n_eq = problem, n_eq
        a, b = problem.src, problem.dst
        p, q = np.nonzero(
            (a.rail[:, None] == b.rail) & a.legal.any(axis=0)[:, None] & b.legal.any(axis=0)
        )

        def pressure(side, ports):
            nic = side.nic[ports]
            loads = np.bincount(
                side.nic[side.origin], weights=problem.rhs, minlength=len(problem.times)
            )
            return loads[nic] * problem.times[nic]

        tx, rx = pressure(a, p), pressure(b, q)
        order = np.argsort(tx + rx, kind="stable")
        # If both sides have overloaded NICs, keep direct transfers and
        # seed relays with spare capacity at both ends. Gated marginals
        # guarantee feasibility while dual pricing introduces further rails.
        limit = problem.lower * (1 + problem.epsilon)
        self.spare = None
        if problem.cross and np.any(tx > limit) and np.any(rx > limit):
            self.spare = (tx[order] <= limit) & (rx[order] <= limit)
        self.p, self.q = p[order], q[order]
        self.added = []
        self.step = max(1, 262144 // max(1, len(p)))

    def _tiles(self):
        for start in range(0, len(self.problem.support), self.step):
            yield slice(start, start + self.step)

    def _columns(self, parts):
        d, k = np.concatenate(parts, axis=1)
        self.added.append((d, k))
        return self.problem.joint(d, self.p[k], self.q[k], self.n_eq)

    def initial(self):
        a, b = self.problem.src, self.problem.dst
        parts = []
        for tile in self._tiles():
            g, h = a.origin[tile, None], b.origin[tile, None]
            valid = a.legal[g, self.p] & b.legal[h, self.q]
            if not self.problem.cross and not valid.any(axis=1).all():
                raise ValueError("infeasible traffic: no reachable same-rail pair")
            src, dst = (g == self.p), (h == self.q)
            # Bound the seed even when a rail contains many port pairs.
            relay = valid & (src | dst)
            relay &= np.cumsum(relay, axis=1, dtype=np.int32) <= 4
            if not self.problem.relay_pool:
                relay |= valid & (np.cumsum(valid, axis=1, dtype=np.int32) <= 4)
            if self.spare is not None:
                relay &= self.spare
            d, k = np.nonzero(relay | (valid & src & dst))
            parts.append((d + tile.start, k))
        return self._columns(parts)

    def price(self, dual, busy):
        problem = self.problem
        # Missing physical constraints carry zero dual, including relay
        # capacities implied by the NIC. Their busy-time costs remain.
        prices = np.append(dual[self.n_eq :], 0.0)
        weights = np.append(problem.times * (float(busy) - prices[problem.constraints]), 0.0)

        def endpoint(side):
            values = weights[side.link] + weights[side.nic]
            values[~side.legal] = np.inf
            return values

        left = endpoint(problem.src)
        right = endpoint(problem.dst)
        parts = []
        minimum = 0.0
        for tile in self._tiles():
            rc = (
                left[problem.src.origin[tile, None], self.p]
                + right[problem.dst.origin[tile, None], self.q]
            )
            rc -= dual[: len(problem.support)][tile, None]
            for d, k in self.added:
                lo, hi = np.searchsorted(d, (tile.start, tile.stop))
                rc[d[lo:hi] - tile.start, k[lo:hi]] = np.inf
            best_cost = rc.min(axis=1, initial=0.0)
            minimum = min(minimum, float(best_cost.min()))
            improving = np.flatnonzero(best_cost < -PRICE_TOL)
            if not len(improving):
                continue
            width = min(4, rc.shape[1])
            best = np.argpartition(rc[improving], width - 1, axis=1)[:, :width]
            i, j = np.nonzero(rc[improving[:, None], best] < -PRICE_TOL)
            parts.append((improving[i] + tile.start, best[i, j]))
        return (self._columns(parts) if parts else None), minimum


def _priced(problem):
    n = len(problem.support)
    n_eq = n
    blocks = []
    if problem.cross:
        # Pool transfers by endpoint. Each demand retains its own cross
        # volume, so any feasible pair of marginals can be coupled exactly.
        a, b = problem.src, problem.dst
        offset = n + len(a.gpus)
        n_eq = offset + len(b.gpus)
        blocks = [
            _Columns.pool(problem),
            problem.marginal(a, np.arange(len(a.gpus)), n_eq, n),
            problem.marginal(b, np.arange(len(b.gpus)), n_eq, offset),
        ]
    if problem.relay_pool:
        n_eq += 1
    pricing = _Pricing(problem, n_eq)
    if problem.relay_pool:
        p, q = pricing.p, pricing.q
        ports = np.column_stack((problem.src.nic[p], problem.dst.nic[q]))
        blocks = [
            _Columns.pool(problem),
            _Columns.transfer(problem, np.zeros(len(p), np.int32), p, q, ports, n_eq, n),
        ]
    blocks.append(pricing.initial())
    master = _Master(problem, np.pad(problem.rhs, (0, n_eq - n)), blocks)
    master.initialize(problem, problem.lower)
    peak = master.run(pricing=pricing)
    stats = {"lp1": master.stats}
    master.minimize_busy_time()
    cost = master.run((1 + problem.epsilon) * peak, pricing)
    stats["lp2"] = master.stats
    allocations = master.allocations()
    flows = defaultdict(float)
    if problem.cross:
        _, demands, _, _, cross = next(allocations)
        parts = defaultdict(lambda: ([], []))
        for side, endpoint in enumerate((a, b)):
            _split(parts, side, endpoint.origin, demands, cross, next(allocations))
        _couple(parts, flows)
    if problem.relay_pool:
        _, d, _, _, enter = next(allocations)
        _, _, p, q, leave = next(allocations)
        inputs = list(zip(d, enter))
        outputs = list(zip(zip(p, q), leave))
        for i, (x, y), value in _transport(inputs, outputs):
            flows[i, x, y] += value
    for _, ids, p, q, values in allocations:
        for d, x, y, value in zip(ids, p, q, values):
            flows[d, x, y] += value
    name = "cross_column_gen" if problem.cross else "same_rail_column_gen"
    return _solution(problem, flows, peak, cost, name, stats)


class PersistentUnicastSession:
    """Two retained simplex bases for fixed-support, same-rail replanning."""

    def __init__(
        self, spec: UnicastRailSpec, demands_pairs: Sequence[Pair], *, epsilon: float = 1e-6
    ):
        if spec.cross_rail_ratio != 0:
            raise ValueError("persistent sessions require beta zero")
        self.spec = spec
        self.epsilon = epsilon
        support, volumes = _traffic(demands_pairs)
        self.problem = _Problem(spec, support, volumes, epsilon)
        self.init_scale = self.problem.scale
        a, b = self.problem.src, self.problem.dst
        p, q = np.nonzero(a.rail[:, None] == b.rail)
        d, k = np.nonzero(a.legal[a.origin[:, None], p] & b.legal[b.origin[:, None], q])
        if not np.bincount(d, minlength=len(support)).all():
            raise ValueError("infeasible traffic: no reachable same-rail pair")
        blocks = [self.problem.joint(d, p[k], q[k], len(support))]
        self.first = _Master(self.problem, self.problem.rhs, blocks)
        self.second = _Master(self.problem, self.problem.rhs, blocks, True)
        self.ready = False

    def _solve(self, rhs):
        self.first.update(rhs)
        self.second.update(rhs)
        peak = self.first.run()
        cost = self.second.run((1 + self.epsilon) * peak)
        _, d, p, q, x = next(self.second.allocations())
        support = self.problem.support
        src, dst = self.spec.src_gpus, self.spec.dst_gpus
        amounts = (x * (self.init_scale / 1024)).tolist()
        flows = {
            (*support[i], src[a], dst[b]): value
            for i, a, b, value in zip(d.tolist(), p.tolist(), q.tolist(), amounts)
        }
        result = UnicastRailSolution(
            flows,
            float(peak * self.problem.seconds),
            float(cost * self.problem.seconds),
            "explicit_same_rail",
            self.ready,
            {"lp1": self.first.stats, "lp2": self.second.stats},
        )
        self.ready = True
        return result

    def solve(
        self, demands_pairs: Sequence[Pair], *, warm_start: bool = True
    ) -> UnicastRailSolution:
        support, volumes = _traffic(demands_pairs)
        if (
            not warm_start
            or support != self.problem.support
            or not 1 / 16 <= volumes.max() / self.init_scale <= 16
        ):
            return solve_same_rail_explicit(self.spec, demands_pairs, epsilon=self.epsilon)
        return self._solve(volumes / self.init_scale * 1024)


def solve_same_rail_explicit(spec, demands_pairs, *, epsilon=1e-6):
    if spec.cross_rail_ratio != 0:
        raise ValueError("same-rail allocation requires beta zero")
    return _priced(_Problem(spec, *_traffic(demands_pairs), epsilon))


def solve_independent(spec, demands_pairs, *, epsilon=1e-6):
    if spec.cross_rail_ratio != 1:
        raise ValueError("independent marginals require beta one")
    return _independent(_Problem(spec, *_traffic(demands_pairs), epsilon))


def solve_cross_column_gen(spec, demands_pairs, *, epsilon=1e-6):
    if not 0 < spec.cross_rail_ratio < 1:
        raise ValueError("cross pricing requires a strictly intermediate beta")
    return _priced(_Problem(spec, *_traffic(demands_pairs), epsilon))


def solve_unicast_rail_matrix(
    spec: UnicastRailSpec,
    demands_pairs: Sequence[Pair],
    *,
    epsilon: float = 1e-6,
    session: PersistentUnicastSession | None = None,
    warm_start: bool = True,
) -> UnicastRailSolution:
    if session is not None:
        if session.spec != spec or session.epsilon != epsilon:
            raise ValueError("session topology or epsilon mismatch")
        return session.solve(demands_pairs, warm_start=warm_start)
    if spec.cross_rail_ratio == 0:
        return solve_same_rail_explicit(spec, demands_pairs, epsilon=epsilon)
    if spec.cross_rail_ratio == 1:
        return solve_independent(spec, demands_pairs, epsilon=epsilon)
    return solve_cross_column_gen(spec, demands_pairs, epsilon=epsilon)


def _pairs(demands):
    return [(d.sources[0], d.targets[0], d.wire_bytes) for d in demands]


def solve_unicast_demands(
    model: ResourceModel,
    demands: Sequence[LogicalDemand],
    *,
    epsilon: float = 1e-6,
    session: PersistentUnicastSession | None = None,
    warm_start: bool = True,
) -> BalpSolution:
    """Materialize only the optimal support, sharing pair quotas proportionally."""
    spec = _rail_spec(model, demands)
    if spec is None:
        raise ValueError("expected separable unicast demands")
    if len({d.demand_id for d in demands}) != len(demands):
        raise ValueError("duplicate demand ID")
    pairs = _pairs(demands)
    result = solve_unicast_rail_matrix(
        spec, pairs, epsilon=epsilon, session=session, warm_start=warm_start
    )
    local = {
        (h.src_gpu, h.dst_gpu): h
        for i in spec.src_gpus + spec.dst_gpus
        for h in model.legal_local_hops(i)
    }
    allocations = defaultdict(list)
    for (g, h, p, q), volume in result.flows.items():
        hops = []
        if g != p:
            hops.append(local[g, p])
        hops.append(model.legal_fabric_hop(p, q))
        if q != h:
            hops.append(local[q, h])
        tree = DeliveryTree(DeliveryScope.FLAT, g, tuple(hops), (h,))
        allocations[g, h].append((tree, volume))
    quotas = {}
    times = defaultdict(list)
    for demand, (g, h, size) in zip(demands, pairs):
        paths = allocations[g, h]
        total = fsum(v for _, v in paths)
        if not total:
            raise RuntimeError("unicast LP failed demand conservation")
        quota = tuple((tree, v / total * size) for tree, v in paths)
        quotas[demand.demand_id] = quota
        for tree, v in quota:
            for row, seconds in model.column(demand, tree).service_time:
                times[row].append(v * seconds)
    loads = {r.name: fsum(times[r.row_id]) for r in model.rows}
    cost = fsum(loads[r.name] for r in model.rows if r.is_cost_row)
    return BalpSolution(quotas, result.fluid_makespan_s, cost, loads)
