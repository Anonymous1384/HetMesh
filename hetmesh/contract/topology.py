"""Immutable cluster inventory and directional PCIe link accounting.

All *_gbps fields and PcieDevice.gbps use decimal gigabits per second (Gb/s).
This includes NICs, local links, shared engine roles and host transfers.
1 Gbps = 1.25e8 bytes/s.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType

from .capability import GpuCapability, _integer, _items, _name, _pairs, _positive, _require


@dataclass(frozen=True)
class NicSpec:
    nic_id: str
    node_id: str
    rail_id: int
    bandwidth_gbps: float
    active: bool = True

    def __post_init__(self):
        _name(self.nic_id, "nic_id")
        _name(self.node_id, "node_id")
        _integer(self.rail_id, "rail_id")
        _positive(self.bandwidth_gbps, "bandwidth_gbps")
        _require(self.active, bool, "active")


@dataclass(frozen=True)
class PcieDevice:
    parent: str
    link: str | None
    speed_gtps: float
    width: int
    numa_node: int
    class_code: str
    port_type: int | None
    max_payload_bytes: int | None = None
    acs_redirect: bool | None = None

    def __post_init__(self):
        _name(self.parent, "parent")
        if self.link is not None:
            _name(self.link, "link")
        _positive(self.speed_gtps, "speed_gtps")
        _integer(self.width, "width", 1)
        _integer(self.numa_node, "numa_node", -1)
        _name(self.class_code, "class_code")
        if self.port_type is not None:
            _integer(self.port_type, "port_type")
        if self.max_payload_bytes is not None:
            _integer(self.max_payload_bytes, "max_payload_bytes", 1)
        if self.acs_redirect is not None:
            _require(self.acs_redirect, bool, "acs_redirect")

    @property
    def gbps(self) -> float:
        """Effective unidirectional bandwidth in gigabits per second."""
        encoding = 128 / 130 if self.speed_gtps >= 8 else 8 / 10
        payload = self.max_payload_bytes or 256
        return self.speed_gtps * self.width * encoding * payload / (payload + 24)


@dataclass(frozen=True)
class PcieTopology:
    """A forest rooted at NUMA hosts. A link belongs to its child device."""

    devices: Mapping[str, PcieDevice]
    gpu_bdfs: tuple[str, ...]
    nics: Mapping[str, str]
    link_gbps: Mapping[str, float] = field(default_factory=dict)
    aggregate_gbps: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("devices", "nics", "link_gbps", "aggregate_gbps"):
            data = getattr(self, name)
            _require(data, Mapping, name)
            object.__setattr__(self, name, MappingProxyType(dict(data)))
        _items(self.gpu_bdfs, str, "gpu_bdfs", nonempty=True)
        if len(set(self.gpu_bdfs)) != len(self.gpu_bdfs):
            raise ValueError("duplicate GPU BDF")
        for bdf, device in self.devices.items():
            _name(bdf, "device BDF")
            _require(device, PcieDevice, "device")
        for nic, bdf in self.nics.items():
            _name(nic, "NIC name")
            _name(bdf, "NIC BDF")
        for bdf in (*self.gpu_bdfs, *self.nics.values()):
            if bdf not in self.devices:
                raise ValueError(f"unknown PCIe endpoint {bdf}")
        links = set()
        for bdf, device in self.devices.items():
            self._ancestors(bdf)
            if device.link is not None:
                if device.link in links:
                    raise ValueError(f"duplicate PCIe link {device.link}")
                links.add(device.link)
        for rates in (self.link_gbps, self.aggregate_gbps):
            for link, rate in rates.items():
                _name(link, "link")
                if link not in links:
                    raise ValueError(f"unknown PCIe link {link}")
                _positive(rate, "link bandwidth")

    def host(self, bdf: str) -> str:
        if bdf not in self.devices:
            raise ValueError(f"unknown PCIe device {bdf}")
        return f"host:{self.devices[bdf].numa_node}"

    def _ancestors(self, endpoint: str) -> list[str]:
        chain = []
        current = endpoint
        while current in self.devices:
            if current in chain:
                raise ValueError(f"cycle in PCIe ancestry at {current}")
            chain.append(current)
            current = self.devices[current].parent
        if chain:
            if current != self.host(chain[-1]):
                raise ValueError(f"unknown PCIe parent {current}")
        elif current not in {f"host:{d.numa_node}" for d in self.devices.values()}:
            raise ValueError(f"unknown PCIe endpoint or parent {current}")
        return chain

    def lca_pcie_path(
        self,
        src_bdf: str,
        dst_bdf: str,
        *,
        dedicated: bool = False,
    ) -> tuple[str, ...]:
        """Walk up to the lowest common ancestor and down to the destination.

        Host endpoints traverse the full device branch. Dedicated interconnects
        bypass PCIe. Model ACS on either peer branch as a host round trip.
        """
        up, down = self._ancestors(src_bdf), self._ancestors(dst_bdf)
        if dedicated or src_bdf == dst_bdf:
            return ()
        common = 0
        for left, right in zip(reversed(up), reversed(down)):
            if left != right:
                break
            common += 1
        if common:
            # A redirect on a downstream port prevents the local peer shortcut.
            peers = up[:-common] + down[:-common] + [up[-common]]
            if not any(self.devices[bdf].acs_redirect for bdf in peers):
                up, down = up[:-common], down[:-common]
        return tuple(
            f"{direction}:{self.devices[bdf].link}"
            for direction, branch in (("up", up), ("down", reversed(down)))
            for bdf in branch
            if self.devices[bdf].link is not None
        )

    def traffic(self, src_bdf: str, dst_bdf: str) -> dict[str, float]:
        """Per-link units of traffic per unit of payload."""
        return dict.fromkeys(self.lca_pcie_path(src_bdf, dst_bdf), 1.0)

    def capacities(self) -> dict[str, float]:
        """Full-duplex directional capacities with per-link overrides."""
        return {
            f"{direction}:{d.link}": self.link_gbps.get(d.link, d.gbps)
            for d in self.devices.values()
            if d.link is not None
            for direction in ("up", "down")
        }

    def aggregate_rows(self) -> dict[str, tuple[tuple[str, str], float]]:
        """Map each shared budget to its two directional terms and combined limit."""
        return {
            link: ((f"up:{link}", f"down:{link}"), rate)
            for link, rate in self.aggregate_gbps.items()
        }

    def to_dict(self) -> dict:
        return {
            "devices": {key: asdict(device) for key, device in self.devices.items()},
            "gpu_bdfs": list(self.gpu_bdfs),
            "nics": dict(self.nics),
            "link_gbps": dict(self.link_gbps),
            "aggregate_gbps": dict(self.aggregate_gbps),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "PcieTopology":
        devices = {key: PcieDevice(**fields) for key, fields in data["devices"].items()}
        return cls(
            devices,
            tuple(data["gpu_bdfs"]),
            data["nics"],
            data.get("link_gbps", {}),
            data.get("aggregate_gbps", {}),
        )


@dataclass(frozen=True)
class GpuSpec:
    gpu_id: int
    mesh_id: str
    node_id: str
    domain_id: str
    nic_id: str
    capability: GpuCapability
    pcie_bdf: str | None = None

    def __post_init__(self):
        _integer(self.gpu_id, "gpu_id")
        for name in ("mesh_id", "node_id", "domain_id", "nic_id"):
            _name(getattr(self, name), name)
        _require(self.capability, GpuCapability, "capability")
        if self.pcie_bdf is not None:
            _name(self.pcie_bdf, "pcie_bdf")


@dataclass(frozen=True)
class LocalLinkSpec:
    src_gpu: int
    dst_gpu: int
    kind: str
    bandwidth_gbps: float
    shared_engine_id: str | None = None

    def __post_init__(self):
        _integer(self.src_gpu, "src_gpu")
        _integer(self.dst_gpu, "dst_gpu")
        if self.src_gpu == self.dst_gpu:
            raise ValueError("local link endpoints must be distinct")
        _name(self.kind, "kind")
        _positive(self.bandwidth_gbps, "bandwidth_gbps")
        if self.shared_engine_id is not None:
            _name(self.shared_engine_id, "shared_engine_id")


@dataclass(frozen=True)
class SharedEngineSpec:
    engine_id: str
    role_rates_gbps: tuple[tuple[str, float], ...]

    def __post_init__(self):
        _name(self.engine_id, "engine_id")
        _items(self.role_rates_gbps, tuple, "role_rates_gbps", nonempty=True)
        for role, rate in self.role_rates_gbps:
            _name(role, "role")
            _positive(rate, "role rate")
        if len(dict(self.role_rates_gbps)) != len(self.role_rates_gbps):
            raise ValueError("duplicate engine role")


def _index(items: tuple, kind: type, key: str) -> dict:
    _items(items, kind, key)
    index = {getattr(item, key): item for item in items}
    if len(index) != len(items):
        raise ValueError(f"duplicate {key}")
    return index


@dataclass(frozen=True)
class ClusterTopology:
    snapshot_id: str
    gpus: tuple[GpuSpec, ...]
    nics: tuple[NicSpec, ...]
    local_links: tuple[LocalLinkSpec, ...]
    cross_rail_ratio: float
    d2h_gbps: float
    h2d_gbps: float
    pcie_by_node: tuple[tuple[str, PcieTopology], ...] = ()
    shared_engines: tuple[SharedEngineSpec, ...] = ()

    def __post_init__(self):
        _name(self.snapshot_id, "snapshot_id")
        if type(self.cross_rail_ratio) not in (int, float):
            raise TypeError("cross_rail_ratio must be a number")
        if not 0 <= self.cross_rail_ratio <= 1:
            raise ValueError("cross_rail_ratio must be in [0, 1]")
        _positive(self.d2h_gbps, "d2h_gbps")
        _positive(self.h2d_gbps, "h2d_gbps")
        gpus = _index(self.gpus, GpuSpec, "gpu_id")
        nics = _index(self.nics, NicSpec, "nic_id")
        engines = _index(self.shared_engines, SharedEngineSpec, "engine_id")
        _pairs(self.pcie_by_node, str, PcieTopology, "pcie_by_node")
        pcie = dict(self.pcie_by_node)
        for gpu in self.gpus:
            if gpu.nic_id not in nics or nics[gpu.nic_id].node_id != gpu.node_id:
                raise ValueError(f"invalid NIC reference for GPU {gpu.gpu_id}")
            if gpu.pcie_bdf is not None and gpu.node_id in pcie:
                if gpu.pcie_bdf not in pcie[gpu.node_id].gpu_bdfs:
                    raise ValueError(f"unknown GPU BDF {gpu.pcie_bdf}")
        _items(self.local_links, LocalLinkSpec, "local_links")
        for link in self.local_links:
            if link.src_gpu not in gpus or link.dst_gpu not in gpus:
                raise ValueError("unknown GPU in local link")
            if link.shared_engine_id is not None and link.shared_engine_id not in engines:
                raise ValueError(f"unknown shared engine {link.shared_engine_id}")

    def gpu(self, gpu_id: int) -> GpuSpec:
        for gpu in self.gpus:
            if gpu.gpu_id == gpu_id:
                return gpu
        raise ValueError(f"unknown GPU {gpu_id}")

    def nic(self, nic_id: str) -> NicSpec:
        for nic in self.nics:
            if nic.nic_id == nic_id:
                return nic
        raise ValueError(f"unknown NIC {nic_id}")

    def active_nics(self) -> tuple[NicSpec, ...]:
        return tuple(nic for nic in self.nics if nic.active)

    def gpus_in_mesh(self, mesh_id: str) -> tuple[GpuSpec, ...]:
        return tuple(gpu for gpu in self.gpus if gpu.mesh_id == mesh_id)

    def domains(self) -> tuple[str, ...]:
        return tuple(sorted({gpu.domain_id for gpu in self.gpus}))
