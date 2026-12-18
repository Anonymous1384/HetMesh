"""Construction, immutability, and lookup invariants."""

from dataclasses import FrozenInstanceError, replace
from math import inf, nan

import pytest

from hetmesh.contract import (
    AdapterSpec,
    AdmissionPolicy,
    AllocationClass,
    BufferKind,
    ClusterTopology,
    CopyPath,
    DType,
    DeliveryScope,
    DeliveryTree,
    DirectionalVisibility,
    DispatchRecord,
    GpuCapability,
    GpuSpec,
    Hop,
    HopKind,
    LocalLinkSpec,
    MobilityCapability,
    NicSpec,
    OrderingMode,
    PcieDevice,
    PhysicalPlan,
    RoutedSlice,
    SharedEngineSpec,
    SliceRange,
    SubmissionEntry,
    SubmissionOrder,
    TensorPlacement,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import lower_dispatch_demands


@pytest.fixture
def capability():
    normal = DirectionalVisibility(Visibility.TENSOR, Visibility.GPU_STAGING)
    host = DirectionalVisibility(Visibility.HOST_ONLY, Visibility.HOST_ONLY)
    return GpuCapability(
        normal,
        MobilityCapability(CopyPath.D2D | CopyPath.IPC, CopyPath.D2D),
        OrderingMode.STREAM_EVENT,
        TransformationCapability(),
        ((AllocationClass.PINNED_HOST, host),),
    )


def test_directional_visibility_and_copy_paths(capability):
    assert capability.visibility_for(AllocationClass.APP_TENSOR) == capability.visibility
    assert capability.visibility_for(AllocationClass.PINNED_HOST).send is Visibility.HOST_ONLY
    assert capability.visibility.receive is Visibility.GPU_STAGING
    with pytest.raises(ValueError, match="subset"):
        MobilityCapability(CopyPath.D2H, CopyPath.H2D)
    with pytest.raises(FrozenInstanceError):
        capability.ordering = OrderingMode.BLOCKING_SYNC
    with pytest.raises(TypeError):
        replace(capability, allocation_visibility=[])


def test_exact_adapter_lookup():
    assert [dtype.itemsize for dtype in DType] == [4, 2, 2, 1, 1, 1]
    adapter = AdapterSpec(
        "quantize",
        DType.BF16,
        DType.FP8_E4M3FN,
        throughput_gbps=128,
        requires_reduction_axis_complete=True,
        companion_scale_dtype=DType.FP32,
        writable_regions=("payload", "scale"),
        alignment_elements=16,
    )
    capability = TransformationCapability((adapter,))
    assert capability.find_adapter(DType.BF16, DType.FP8_E4M3FN) is adapter
    assert capability.find_adapter(DType.BF16, DType.FP8_E4M3FNUZ) is None
    assert capability.find_adapter(DType.BF16, DType.FP8_E4M3FN, dst_format="packed") is None


@pytest.mark.parametrize(
    "changes",
    [
        {"name": " "},
        {"writable_regions": ()},
        {"writable_regions": ("",)},
        {"throughput_gbps": 0},
        {"throughput_gbps": -1},
        {"throughput_gbps": inf},
        {"throughput_gbps": nan},
        {"alignment_elements": 0},
    ],
)
def test_invalid_adapter(changes):
    valid = AdapterSpec("convert", DType.FP16, DType.INT8, throughput_gbps=32)
    with pytest.raises(ValueError):
        replace(valid, **changes)


@pytest.fixture
def cluster(capability):
    gpus = (
        GpuSpec(0, "a", "left", "shared", "a0", capability),
        GpuSpec(1, "a", "right", "shared", "a1", capability),
        GpuSpec(2, "b", "right", "other", "a1", capability),
    )
    nics = (NicSpec("a0", "left", 0, 200), NicSpec("a1", "right", 1, 100, False))
    links = (LocalLinkSpec(0, 1, "direct", 128), LocalLinkSpec(1, 2, "pcie", 64, "copy"))
    engine = SharedEngineSpec("copy", (("read", 32), ("write", 16)))
    return ClusterTopology("snapshot", gpus, nics, links, 0.5, 80, 64, shared_engines=(engine,))


def test_domains_can_span_nodes_and_links_can_cross_domains(cluster):
    assert cluster.gpu(0).node_id != cluster.gpu(1).node_id
    assert cluster.gpu(0).domain_id == cluster.gpu(1).domain_id
    assert cluster.gpu(1).domain_id != cluster.gpu(2).domain_id
    assert cluster.active_nics() == (cluster.nic("a0"),)
    assert cluster.gpus_in_mesh("a") == cluster.gpus[:2]
    assert cluster.domains() == ("other", "shared")
    with pytest.raises(ValueError, match="unknown GPU"):
        cluster.gpu(3)
    with pytest.raises(ValueError, match="unknown NIC"):
        cluster.nic("missing")


@pytest.mark.parametrize(
    "changes",
    [
        {"cross_rail_ratio": -0.1},
        {"cross_rail_ratio": 1.1},
        {"cross_rail_ratio": nan},
        {"d2h_gbps": inf},
        {"h2d_gbps": 0},
        {"nics": ()},
        {"shared_engines": ()},
        {"local_links": (LocalLinkSpec(0, 7, "direct", 10),)},
    ],
)
def test_invalid_cluster(cluster, changes):
    with pytest.raises(ValueError):
        replace(cluster, **changes)


def test_duplicates_and_invalid_rates(cluster):
    with pytest.raises(ValueError, match="duplicate gpu_id"):
        replace(cluster, gpus=cluster.gpus * 2)
    with pytest.raises(ValueError, match="duplicate nic_id"):
        replace(cluster, nics=cluster.nics * 2)
    with pytest.raises(ValueError, match="distinct"):
        LocalLinkSpec(0, 0, "direct", 1)
    with pytest.raises(ValueError):
        replace(cluster.nics[0], bandwidth_gbps=nan)
    with pytest.raises(ValueError):
        SharedEngineSpec("copy", (("read", -1),))


def test_pcie_bandwidth_encoding_and_payload():
    device = PcieDevice("host:0", "link", 5, 8, 0, "0x030000", 0)
    assert device.gbps == pytest.approx(5 * 8 * 0.8 * 256 / 280)
    faster = replace(device, speed_gtps=8, max_payload_bytes=512)
    assert faster.gbps == pytest.approx(8 * 8 * 128 / 130 * 512 / 536)


@pytest.mark.parametrize(
    "box",
    [
        ((0, 1),),
        ((-1, 1), (0, 1)),
        ((0, 4), (1, 1)),
        ((0, 4), (0, 4)),
    ],
)
def test_invalid_boxes(box):
    with pytest.raises(ValueError):
        TensorPlacement((4, 3), ((0, box),), DType.FP32)


def test_rank_and_axis_validation():
    valid = TensorPlacement((4,), ((1, ((0, 4),)),), DType.BF16)
    with pytest.raises(ValueError, match="duplicate rank"):
        replace(valid, rank_boxes=valid.rank_boxes * 2)
    with pytest.raises(ValueError, match="reduction_axis"):
        replace(valid, reduction_axis=1)
    with pytest.raises(TypeError):
        replace(valid, global_shape=(True,))


def test_physical_plan_and_window():
    record = DispatchRecord(0, (1,), 0, (0,), 16, DType.FP32, DType.FP32)
    demands = lower_dispatch_demands([record])
    hop = Hop(0, 1, HopKind.FABRIC_RDMA, BufferKind.TENSOR, BufferKind.GPU_STAGING, "a", "b")
    tree = DeliveryTree(DeliveryScope.FLAT, 0, (hop,), (1,))
    route = RoutedSlice(0, tree, 16, (SliceRange(0, 0, 16),))
    entry = SubmissionEntry(0, 0, 0, 1, "a", "b", (0,))
    order = SubmissionOrder(0, (entry,), AdmissionPolicy.WINDOW, 1)
    plan = PhysicalPlan("snapshot", demands, (route,), (order,), 1, (("a", 16.0),))
    assert plan.routes[0].tree.hops == (hop,)
    with pytest.raises(ValueError, match="assigned_bytes"):
        replace(route, assigned_bytes=15)
    with pytest.raises(ValueError, match="window_size"):
        replace(order, window_size=0)
    with pytest.raises(FrozenInstanceError):
        plan.phase_count = 2
