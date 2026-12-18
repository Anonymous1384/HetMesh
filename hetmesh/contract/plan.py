"""Immutable descriptions of routes and submission order."""

from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite

from .capability import _integer, _items, _name, _positive, _require
from .demand import LogicalDemand, _ranks


class HopKind(Enum):
    LOCAL_RELAY = auto()
    FABRIC_RDMA = auto()
    LOCAL_FANOUT = auto()
    CONVERT_PACK = auto()
    CONVERT_UNPACK = auto()


class DeliveryScope(Enum):
    FLAT = auto()
    PER_DOMAIN = auto()
    PER_NODE = auto()
    PER_MESH = auto()


class BufferKind(Enum):
    TENSOR = auto()
    GPU_STAGING = auto()
    PINNED_HOST = auto()


@dataclass(frozen=True)
class Hop:
    src_gpu: int
    dst_gpu: int
    kind: HopKind
    src_buffer: BufferKind
    dst_buffer: BufferKind
    src_nic: str | None = None
    dst_nic: str | None = None
    byte_ratio: float = 1.0
    local_engine: str | None = None

    def __post_init__(self):
        _integer(self.src_gpu, "src_gpu")
        _integer(self.dst_gpu, "dst_gpu")
        _require(self.kind, HopKind, "kind")
        _require(self.src_buffer, BufferKind, "src_buffer")
        _require(self.dst_buffer, BufferKind, "dst_buffer")
        for name in ("src_nic", "dst_nic", "local_engine"):
            value = getattr(self, name)
            if value is not None:
                _name(value, name)
        _positive(self.byte_ratio, "byte_ratio")


@dataclass(frozen=True)
class DeliveryTree:
    scope: DeliveryScope
    root_gpu: int
    hops: tuple[Hop, ...]
    target_gpus: tuple[int, ...]

    def __post_init__(self):
        _require(self.scope, DeliveryScope, "scope")
        _integer(self.root_gpu, "root_gpu")
        _items(self.hops, Hop, "hops")
        _ranks(self.target_gpus, "target_gpus")


@dataclass(frozen=True)
class SliceRange:
    slice_index: int
    byte_offset: int
    byte_length: int

    def __post_init__(self):
        _integer(self.slice_index, "slice_index")
        _integer(self.byte_offset, "byte_offset")
        _integer(self.byte_length, "byte_length", 1)


@dataclass(frozen=True)
class RoutedSlice:
    demand_id: int
    tree: DeliveryTree
    assigned_bytes: int
    slice_ranges: tuple[SliceRange, ...]

    def __post_init__(self):
        _integer(self.demand_id, "demand_id")
        _require(self.tree, DeliveryTree, "tree")
        _integer(self.assigned_bytes, "assigned_bytes", 1)
        _items(self.slice_ranges, SliceRange, "slice_ranges", nonempty=True)
        if sum(part.byte_length for part in self.slice_ranges) != self.assigned_bytes:
            raise ValueError("slice ranges must sum to assigned_bytes")


class AdmissionPolicy(Enum):
    UNCONSTRAINED = auto()
    WINDOW = auto()
    PHASE_BARRIER = auto()


@dataclass(frozen=True)
class SubmissionEntry:
    phase: int
    edge_id: int
    src_gpu: int
    dst_gpu: int
    src_nic: str | None
    dst_nic: str | None
    routed_slice_indices: tuple[int, ...]

    def __post_init__(self):
        _integer(self.phase, "phase")
        _integer(self.edge_id, "edge_id")
        _integer(self.src_gpu, "src_gpu")
        _integer(self.dst_gpu, "dst_gpu")
        if self.src_nic is not None:
            _name(self.src_nic, "src_nic")
        if self.dst_nic is not None:
            _name(self.dst_nic, "dst_nic")
        _items(self.routed_slice_indices, int, "routed_slice_indices")
        for index in self.routed_slice_indices:
            _integer(index, "routed slice index")


@dataclass(frozen=True)
class SubmissionOrder:
    gpu_id: int
    entries: tuple[SubmissionEntry, ...]
    admission_policy: AdmissionPolicy
    window_size: int | None = None

    def __post_init__(self):
        _integer(self.gpu_id, "gpu_id")
        _items(self.entries, SubmissionEntry, "entries")
        _require(self.admission_policy, AdmissionPolicy, "admission_policy")
        if self.admission_policy is AdmissionPolicy.WINDOW:
            _integer(self.window_size, "window_size", 1)
        elif self.window_size is not None:
            raise ValueError("window_size requires WINDOW admission")


@dataclass(frozen=True)
class PhysicalPlan:
    snapshot_id: str
    demands: tuple[LogicalDemand, ...]
    routes: tuple[RoutedSlice, ...]
    orders: tuple[SubmissionOrder, ...]
    phase_count: int
    resource_loads: tuple[tuple[str, float], ...]

    def __post_init__(self):
        _name(self.snapshot_id, "snapshot_id")
        _items(self.demands, LogicalDemand, "demands")
        _items(self.routes, RoutedSlice, "routes")
        _items(self.orders, SubmissionOrder, "orders")
        _integer(self.phase_count, "phase_count")
        _items(self.resource_loads, tuple, "resource_loads")
        for resource, load in self.resource_loads:
            _name(resource, "resource")
            if type(load) not in (int, float) or not isfinite(load) or load < 0:
                raise ValueError("resource loads must be finite and nonnegative")
