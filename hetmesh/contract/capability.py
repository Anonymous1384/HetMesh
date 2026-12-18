"""Device capabilities and conversion specifications.

AdapterSpec.throughput_gbps and all *_gbps rates use decimal gigabits per
second (Gb/s). 1 Gbps = 1.25e8 bytes/s.
"""

from dataclasses import dataclass
from enum import Enum, Flag, auto
from math import isfinite


def _require(value, expected: type, name: str) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{name} must be a {expected.__name__}")


def _name(value: str, name: str) -> None:
    _require(value, str, name)
    if not value.strip():
        raise ValueError(f"{name} must be nonempty")


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def _positive(value: float, name: str) -> None:
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a number")
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _items(values: tuple, expected: type, name: str, *, nonempty=False) -> None:
    _require(values, tuple, name)
    if nonempty and not values:
        raise ValueError(f"{name} must be nonempty")
    for value in values:
        _require(value, expected, name)


def _pairs(values: tuple, key_type: type, value_type: type, name: str) -> None:
    _items(values, tuple, name)
    seen = set()
    for key, value in values:
        _require(key, key_type, name)
        _require(value, value_type, name)
        if key in seen:
            raise ValueError(f"duplicate key in {name}: {key}")
        seen.add(key)


class Visibility(Enum):
    HOST_ONLY = auto()
    GPU_STAGING = auto()
    TENSOR = auto()


@dataclass(frozen=True)
class DirectionalVisibility:
    send: Visibility
    receive: Visibility

    def __post_init__(self):
        _require(self.send, Visibility, "send")
        _require(self.receive, Visibility, "receive")


class CopyPath(Flag):
    NONE = 0
    D2D = auto()
    H2D = auto()
    D2H = auto()
    IPC = auto()
    NVLINK = auto()
    DIRECT_LINK = auto()
    PCIE_P2P = auto()
    HOST_COPY = auto()


@dataclass(frozen=True)
class MobilityCapability:
    copy_paths: CopyPath
    async_copy_paths: CopyPath = CopyPath.NONE

    def __post_init__(self):
        _require(self.copy_paths, CopyPath, "copy_paths")
        _require(self.async_copy_paths, CopyPath, "async_copy_paths")
        if self.async_copy_paths & ~self.copy_paths:
            raise ValueError("async_copy_paths must be a subset of copy_paths")


class OrderingMode(Enum):
    STREAM_EVENT = auto()
    BLOCKING_SYNC = auto()


class DType(Enum):
    FP32 = auto()
    FP16 = auto()
    BF16 = auto()
    INT8 = auto()
    FP8_E4M3FN = auto()
    FP8_E4M3FNUZ = auto()

    @property
    def itemsize(self) -> int:
        if self is DType.FP32:
            return 4
        if self in (DType.FP16, DType.BF16):
            return 2
        return 1


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    src_dtype: DType
    dst_dtype: DType
    src_format: str = "contiguous"
    dst_format: str = "contiguous"
    throughput_gbps: float = 0.0
    requires_reduction_axis_complete: bool = False
    companion_scale_dtype: DType | None = None
    writable_regions: tuple[str, ...] = ("payload",)
    alignment_elements: int = 1

    def __post_init__(self):
        _name(self.name, "name")
        _require(self.src_dtype, DType, "src_dtype")
        _require(self.dst_dtype, DType, "dst_dtype")
        _name(self.src_format, "src_format")
        _name(self.dst_format, "dst_format")
        _positive(self.throughput_gbps, "throughput_gbps")
        _require(self.requires_reduction_axis_complete, bool, "requires_reduction_axis_complete")
        if self.companion_scale_dtype is not None:
            _require(self.companion_scale_dtype, DType, "companion_scale_dtype")
        _items(self.writable_regions, str, "writable_regions", nonempty=True)
        for region in self.writable_regions:
            _name(region, "writable region")
        _integer(self.alignment_elements, "alignment_elements", 1)


@dataclass(frozen=True)
class TransformationCapability:
    adapters: tuple[AdapterSpec, ...] = ()

    def __post_init__(self):
        _items(self.adapters, AdapterSpec, "adapters")

    def find_adapter(
        self,
        src_dtype: DType,
        dst_dtype: DType,
        src_format: str = "contiguous",
        dst_format: str = "contiguous",
    ) -> AdapterSpec | None:
        """Return the first exact match in declaration order."""
        for spec in self.adapters:
            if (spec.src_dtype, spec.dst_dtype, spec.src_format, spec.dst_format) == (
                src_dtype,
                dst_dtype,
                src_format,
                dst_format,
            ):
                return spec
        return None


class AllocationClass(Enum):
    APP_TENSOR = auto()
    DEVICE_STAGING = auto()
    PINNED_HOST = auto()


@dataclass(frozen=True)
class GpuCapability:
    visibility: DirectionalVisibility
    mobility: MobilityCapability
    ordering: OrderingMode
    transformation: TransformationCapability
    allocation_visibility: tuple[tuple[AllocationClass, DirectionalVisibility], ...] = ()

    def __post_init__(self):
        _require(self.visibility, DirectionalVisibility, "visibility")
        _require(self.mobility, MobilityCapability, "mobility")
        _require(self.ordering, OrderingMode, "ordering")
        _require(self.transformation, TransformationCapability, "transformation")
        _pairs(
            self.allocation_visibility,
            AllocationClass,
            DirectionalVisibility,
            "allocation_visibility",
        )

    def visibility_for(self, allocation_class: AllocationClass) -> DirectionalVisibility:
        _require(allocation_class, AllocationClass, "allocation_class")
        return dict(self.allocation_visibility).get(allocation_class, self.visibility)
