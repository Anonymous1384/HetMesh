"""Sparse per-wire-byte service times for fabric, local and shared resources."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from ..contract import (
    AllocationClass,
    BufferKind,
    ClusterTopology,
    CopyPath,
    DeliveryTree,
    Hop,
    HopKind,
    LogicalDemand,
    RoutedSlice,
    Visibility,
)

GBPS_TO_BYTES_PER_SEC = 1.25e8


@dataclass(frozen=True)
class ResourceRow:
    row_id: int
    name: str
    capacity_bytes_per_sec: float
    is_cost_row: bool


@dataclass(frozen=True, slots=True)
class Column:
    demand_id: int
    tree: DeliveryTree
    service_time: tuple[tuple[int, float], ...]


_DEDICATED = {
    "nvlink": CopyPath.NVLINK,
    "blink": CopyPath.DIRECT_LINK,
    "direct": CopyPath.DIRECT_LINK,
    "direct_link": CopyPath.DIRECT_LINK,
}
_LOCAL = {
    **_DEDICATED,
    "pcie": CopyPath.PCIE_P2P,
    "pcie_p2p": CopyPath.PCIE_P2P,
    "ipc": CopyPath.IPC,
    "d2d": CopyPath.D2D,
    "host_copy": CopyPath.HOST_COPY,
}


def _buffer(gpu, send):
    cap = gpu.capability
    visibility = cap.visibility_for(AllocationClass.APP_TENSOR)
    mode = visibility.send if send else visibility.receive
    if mode is Visibility.HOST_ONLY:
        required = CopyPath.D2H if send else CopyPath.H2D
        if not cap.mobility.copy_paths & (required | CopyPath.HOST_COPY):
            return None
    return BufferKind[mode.name] if mode is not Visibility.HOST_ONLY else BufferKind.PINNED_HOST


class ResourceModel:
    """Bandwidth rows use bytes/s. Engine rows use one second of work per second.

    A shared engine role may name an exact resource row, a host direction
    (d2h/h2d), or an attached local link's kind, local, read or write.
    Hop.local_engine identifies the local transport kind for parallel links.
    """

    def __init__(self, topology: ClusterTopology):
        self.topology = topology
        self._pcie = dict(topology.pcie_by_node)
        self._rows = {}
        self._aggregate = {}
        self._engines = defaultdict(list)
        self._local = defaultdict(list)
        self._links = {}
        beta = topology.cross_rail_ratio
        for nic in topology.active_nics():
            for direction in ("tx", "rx"):
                self._add(f"{direction}:{nic.nic_id}", nic.bandwidth_gbps)
            if 0 < beta < 1:
                for direction in ("xo", "xi"):
                    self._add(f"{direction}:{nic.nic_id}", beta * nic.bandwidth_gbps)

        nodes = sorted({g.node_id for g in topology.gpus})
        if self._pcie.keys() - set(nodes):
            raise ValueError("PCIe topology references an unknown node")
        for node in nodes:
            self._add(f"d2h:{node}", topology.d2h_gbps)
            self._add(f"h2d:{node}", topology.h2d_gbps)
            if node in self._pcie:
                self._add_pcie(node)

        for link in topology.local_links:
            a, b = link.src_gpu, link.dst_gpu
            name = f"local:{a}->{b}:{link.kind}"
            self._add(name, link.bandwidth_gbps)
            self._links[a, b, link.kind] = link
            hop = self._local_hop(link)
            if hop is not None:
                self._local[a].append(hop)
        for engine in topology.shared_engines:
            self._bind_engine(engine)
        self.rows = tuple(self._rows.values())

    def _add(self, name, gbps, cost=True):
        if name in self._rows:
            raise ValueError(f"duplicate resource {name}")
        capacity = gbps * GBPS_TO_BYTES_PER_SEC if gbps is not None else 1.0
        self._rows[name] = ResourceRow(len(self._rows), name, capacity, cost)

    def _add_pcie(self, node):
        tree = self._pcie[node]
        for gpu in self.topology.gpus:
            if gpu.node_id == node and gpu.pcie_bdf not in tree.gpu_bdfs:
                raise ValueError(f"missing PCIe endpoint for GPU {gpu.gpu_id}")
        for nic in self.topology.active_nics():
            if nic.node_id == node and nic.nic_id not in tree.nics:
                raise ValueError(f"missing PCIe endpoint for NIC {nic.nic_id}")
        for term, rate in tree.capacities().items():
            self._add(f"pcie:{node}:{term}", rate, False)
        for link, (terms, rate) in tree.aggregate_rows().items():
            name = f"pcie_agg:{node}:{link}"
            self._add(name, rate, False)
            for term in terms:
                self._aggregate[node, term] = name

    def _bind_engine(self, engine):
        name = f"engine:{engine.engine_id}"
        self._add(name, None, False)
        attached = [
            link for link in self.topology.local_links if link.shared_engine_id == engine.engine_id
        ]
        bound = set()
        for role, rate in engine.role_rates_gbps:
            matches = {role} if role in self._rows and self._rows[role].is_cost_row else set()
            if role in ("h2d", "d2h"):
                matches.update(r for r in self._rows if r.startswith(role + ":"))
            for link in attached:
                if role in ("local", "read", "write", link.kind):
                    matches.add(f"local:{link.src_gpu}->{link.dst_gpu}:{link.kind}")
            if not matches:
                raise ValueError(f"unknown engine role {role} for {name}")
            for resource in matches:
                self._engines[resource].append(
                    (self._rows[name].row_id, rate * GBPS_TO_BYTES_PER_SEC)
                )
            bound.update(matches)
        for link in attached:
            if f"local:{link.src_gpu}->{link.dst_gpu}:{link.kind}" not in bound:
                raise ValueError(f"missing local role rate for {name}")

    def legal_fabric_hop(
        self, src_gpu: int, dst_gpu: int, *, byte_ratio: float = 1.0
    ) -> Hop | None:
        src, dst = self.topology.gpu(src_gpu), self.topology.gpu(dst_gpu)
        tx, rx = self.topology.nic(src.nic_id), self.topology.nic(dst.nic_id)
        if not tx.active or not rx.active or src_gpu == dst_gpu:
            return None
        if tx.rail_id != rx.rail_id and not self.topology.cross_rail_ratio:
            return None
        send, recv = _buffer(src, True), _buffer(dst, False)
        if send is None or recv is None:
            return None
        return Hop(
            src_gpu, dst_gpu, HopKind.FABRIC_RDMA, send, recv, tx.nic_id, rx.nic_id, byte_ratio
        )

    def _local_hop(self, link):
        src, dst = self.topology.gpu(link.src_gpu), self.topology.gpu(link.dst_gpu)
        kind = link.kind.lower()
        if kind not in _LOCAL:
            raise ValueError(f"unknown local transport {link.kind}")
        if src.node_id != dst.node_id and kind not in _DEDICATED:
            raise ValueError("cross-node local links require a dedicated interconnect")
        common = src.capability.mobility.copy_paths & dst.capability.mobility.copy_paths
        staged = kind == "host_copy"
        if not common & _LOCAL[kind]:
            if kind not in ("pcie", "pcie_p2p") or not common & CopyPath.HOST_COPY:
                return None
            staged = True

        def buffer(gpu, send):
            if staged:
                return BufferKind.PINNED_HOST
            vis = gpu.capability.visibility
            mode = vis.send if send else vis.receive
            return BufferKind.GPU_STAGING if mode is Visibility.GPU_STAGING else BufferKind.TENSOR

        return Hop(
            link.src_gpu,
            link.dst_gpu,
            HopKind.LOCAL_RELAY,
            buffer(src, True),
            buffer(dst, False),
            local_engine=link.kind,
        )

    def legal_local_hops(self, src_gpu: int, *, kind_filter=None) -> tuple[Hop, ...]:
        self.topology.gpu(src_gpu)
        return tuple(
            h
            for h in self._local.get(src_gpu, ())
            if kind_filter is None or h.local_engine == kind_filter
        )

    def _local_link(self, hop):
        choices = [
            self._links[h.src_gpu, h.dst_gpu, h.local_engine]
            for h in self._local.get(hop.src_gpu, ())
            if h.dst_gpu == hop.dst_gpu
            and (
                hop.local_engine is None
                or hop.local_engine
                in (
                    h.local_engine,
                    self._links[h.src_gpu, h.dst_gpu, h.local_engine].shared_engine_id,
                )
            )
            and (h.src_buffer, h.dst_buffer) == (hop.src_buffer, hop.dst_buffer)
        ]
        if len(choices) != 1:
            raise ValueError("illegal or ambiguous local hop")
        return choices[0]

    def charge_hop(self, hop: Hop) -> dict[int, float]:
        """Sum traversals, taking the maximum aliased engine charge within this hop."""
        loads = defaultdict(float)
        engines = {}

        def charge(name):
            row = self._rows[name]
            loads[row.row_id] += hop.byte_ratio / row.capacity_bytes_per_sec
            for index, rate in self._engines.get(name, ()):
                engines[index] = max(engines.get(index, 0), hop.byte_ratio / rate)

        def traverse(node, start, end):
            for term in self._pcie[node].lca_pcie_path(start, end):
                charge(f"pcie:{node}:{term}")
                if (node, term) in self._aggregate:
                    charge(self._aggregate[node, term])

        src, dst = self.topology.gpu(hop.src_gpu), self.topology.gpu(hop.dst_gpu)
        if hop.kind is HopKind.FABRIC_RDMA:
            if hop != self.legal_fabric_hop(hop.src_gpu, hop.dst_gpu, byte_ratio=hop.byte_ratio):
                raise ValueError("illegal fabric hop")
            tx, rx = self.topology.nic(src.nic_id), self.topology.nic(dst.nic_id)
            charge(f"tx:{src.nic_id}")
            charge(f"rx:{dst.nic_id}")
            if tx.rail_id != rx.rail_id and self.topology.cross_rail_ratio < 1:
                charge(f"xo:{src.nic_id}")
                charge(f"xi:{dst.nic_id}")
            for gpu, buf, send in ((src, hop.src_buffer, True), (dst, hop.dst_buffer, False)):
                node = gpu.node_id
                host = buf is BufferKind.PINNED_HOST
                if host:
                    charge(f"d2h:{node}" if send else f"h2d:{node}")
                if node in self._pcie:
                    tree = self._pcie[node]
                    path = [gpu.pcie_bdf, tree.nics[gpu.nic_id]]
                    if host:
                        path.insert(1, tree.host(gpu.pcie_bdf))
                    if not send:
                        path.reverse()
                    for a, b in zip(path, path[1:]):
                        traverse(node, a, b)
        elif hop.kind in (HopKind.LOCAL_RELAY, HopKind.LOCAL_FANOUT):
            link = self._local_link(hop)
            charge(f"local:{hop.src_gpu}->{hop.dst_gpu}:{link.kind}")
            node = src.node_id
            host = hop.src_buffer is BufferKind.PINNED_HOST
            if host:
                charge(f"d2h:{node}")
                charge(f"h2d:{node}")
            if node in self._pcie and link.kind.lower() not in _DEDICATED:
                if host:
                    tree = self._pcie[node]
                    traverse(node, src.pcie_bdf, tree.host(src.pcie_bdf))
                    traverse(node, tree.host(dst.pcie_bdf), dst.pcie_bdf)
                else:
                    traverse(node, src.pcie_bdf, dst.pcie_bdf)
        else:
            raise ValueError("only transfer hops have modeled service times")
        loads.update(engines)
        return dict(loads)

    def _service(self, tree):
        service = defaultdict(float)
        for hop in tree.hops:
            for row, seconds in self.charge_hop(hop).items():
                service[row] += seconds
        return service

    def column(self, demand: LogicalDemand, tree: DeliveryTree) -> Column:
        if tree.root_gpu not in demand.sources or set(tree.target_gpus) != set(demand.targets):
            raise ValueError("tree endpoints do not match demand")
        reached = {tree.root_gpu}
        for hop in tree.hops:
            if hop.src_gpu not in reached or hop.dst_gpu in reached:
                raise ValueError("delivery tree must visit each child once after its parent")
            reached.add(hop.dst_gpu)
        if not reached.issuperset(tree.target_gpus):
            raise ValueError("delivery tree does not cover all targets")
        return Column(demand.demand_id, tree, tuple(sorted(self._service(tree).items())))

    def evaluate_loads(self, routes: Sequence[RoutedSlice]) -> dict[str, float]:
        loads = {row.name: 0.0 for row in self.rows}
        for route in routes:
            for i, seconds in self._service(route.tree).items():
                loads[self.rows[i].name] += route.assigned_bytes * seconds
        return loads
