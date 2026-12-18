"""Rank projection and steady-state execution without a device backend."""

from dataclasses import FrozenInstanceError, replace
import subprocess
import sys

import numpy as np
import pytest

from hetmesh.contract import (
    AdmissionPolicy,
    BufferKind,
    ClusterTopology,
    ConversionSite,
    CopyPath,
    DType,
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
    PhysicalPlan,
    RoutedSlice,
    ShardSpec,
    SliceRange,
    SubmissionEntry,
    SubmissionOrder,
    TensorPlacement,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import PlanCompiler, lower_layout_demands
from hetmesh.runtime import (
    LocalForwarder,
    PlanExecutor,
    PreparedExecution,
    PrimitiveKind,
    RegionKind,
    ResidentArena,
    lower_plan_to_program,
    pack_arena,
)


def test_import_does_not_load_device_libraries():
    code = """
import sys
import hetmesh
import hetmesh.runtime
assert all(hasattr(hetmesh.runtime,k) for k in hetmesh.runtime.__all__)
assert not {'torch','torch.distributed','hetmesh._hetmesh_native','hetmesh._hetmesh_torch'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def topology():
    caps = GpuCapability(
        DirectionalVisibility(Visibility.TENSOR, Visibility.TENSOR),
        MobilityCapability(CopyPath.D2D),
        OrderingMode.STREAM_EVENT,
        TransformationCapability(),
    )
    gpus = tuple(GpuSpec(i, str(i), str(i), str(i), str(i), caps) for i in range(2))
    return ClusterTopology(
        "snapshot", gpus, (NicSpec("0", "0", 0, 100), NicSpec("1", "1", 0, 100)), (), 1, 100, 100
    )


def placement(rank, shape=(4, 8), dtype=DType.BF16):
    return TensorPlacement.from_sharding(shape, (), ((rank,),), dtype, reduction_axis=1)


def hop(a, b, kind=HopKind.FABRIC_RDMA):
    return Hop(a, b, kind, BufferKind.TENSOR, BufferKind.TENSOR)


def physical(demand, hops, ranges=None):
    tree = DeliveryTree(DeliveryScope.FLAT, hops[0].src_gpu, tuple(hops), demand.targets)
    if ranges is None:
        ranges = (SliceRange(0, 0, demand.wire_bytes),)
    route = RoutedSlice(demand.demand_id, tree, sum(r.byte_length for r in ranges), ranges)
    fabric = next(h for h in hops if h.kind == HopKind.FABRIC_RDMA)
    entry = SubmissionEntry(2, 7, fabric.src_gpu, fabric.dst_gpu, "a", "b", (0,))
    orders = tuple(
        SubmissionOrder(rank, (entry,), AdmissionPolicy.WINDOW, 1) for rank in (fabric.src_gpu, fabric.dst_gpu)
    )
    return PhysicalPlan("snapshot", (demand,), (route,), orders, 3, ())


def agreement(plan, src, dst, **kwargs):
    a = lower_plan_to_program(plan, src, **kwargs)
    b = lower_plan_to_program(plan, dst, **kwargs)
    assert a == lower_plan_to_program(plan, src, **kwargs)
    assert a.window_size == b.window_size == 1
    assert a.admission_policy is b.admission_policy is AdmissionPolicy.WINDOW

    def signature(program):
        return [
            (
                op.op_id,
                op.phase,
                op.edge_id,
                op.lane_id,
                op.chunk_count,
                op.total_bytes,
                op.row_width,
                op.rects,
            )
            for op in program.ops
            if op.hop_kind == HopKind.FABRIC_RDMA
        ]

    assert signature(a) == signature(b) and signature(a)
    return a, b


@pytest.mark.parametrize("primitive", list(PrimitiveKind))
def test_both_ends_have_identical_wire_schedule(primitive):
    (d,) = lower_layout_demands(placement(0), placement(1))
    plan = physical(d, [hop(0, 1)])
    a, b = agreement(
        plan,
        0,
        1,
        primitive=primitive,
        chunk_bytes=20,
        tile_bytes=32,
        wr_chunk_bytes=8,
        qp_lanes_per_peer=3,
        grant_lead=2,
    )
    assert all((op.phase, op.edge_id, op.lane_id) == (2, 7, 1) for op in a.ops)
    assert a.ops[0].direction == "send" and b.ops[0].direction == "receive"
    assert sum(x.total_bytes for x in a.ops) == 64 and b.grant_lead == 2
    if primitive is PrimitiveKind.REGISTERED_WRITE:
        assert len(a.ops) == 1 and a.ops[0].chunk_count == 1
    if primitive is PrimitiveKind.STAGED_TRANSFER:
        assert a.ops[0].chunk_count == 4
    with pytest.raises(FrozenInstanceError):
        a.ops[0].op_id = 4


def test_scaled_relay_fanout_and_mirror_requirements():
    src = placement(0, dtype=DType.BF16)
    dst = TensorPlacement.from_sharding((4, 8), (), ((2,), (3,), (4,)), DType.INT8)
    (d,) = lower_layout_demands(src, dst)
    d = replace(
        d,
        conversion_site=ConversionSite.SENDER,
        wire_bytes=48,
        pre_conversion_ratio=64 / 48,
        adapter_name="bf16_to_int8_per_row",
    )
    plan = physical(
        d,
        [
            hop(0, 1, HopKind.LOCAL_RELAY),
            hop(1, 2),
            hop(2, 3, HopKind.LOCAL_FANOUT),
            hop(2, 4, HopKind.LOCAL_FANOUT),
        ],
    )
    options = dict(chunk_bytes=25, mirrored_hbm_regions=2)
    a, b = agreement(plan, 1, 2, **options)
    assert a.ops[1].depends_on_op == a.ops[0].op_id
    assert all(
        o.chunk_bytes == 24 and o.row_width == 8 and o.chunk_count == 2 and o.requires_scale for o in a.ops + b.ops
    )
    assert b.ops[0].fanout_readers == 2
    for child in b.ops[1:]:
        assert child.depends_on_op == b.ops[0].op_id
        assert [r.region_tag for r in child.required_regions] == [0, 1, 2, 3] * 2
        assert child.required_regions[1].kind is RegionKind.COMPANION_SCALE
    assert lower_plan_to_program(plan, 0, **options).ops[0].adapter_name == d.adapter_name
    with pytest.raises(ValueError, match="row"):
        lower_plan_to_program(plan, 1, chunk_bytes=11)
    with pytest.raises(ValueError, match="width"):
        lower_plan_to_program(plan, 1, row_widths={0: 16})
    broken = physical(d, list(plan.routes[0].tree.hops), (SliceRange(0, 1, 24),))
    with pytest.raises(ValueError, match="slice"):
        lower_plan_to_program(broken, 1)


def test_tiled_partial_range_reconstructs_strided_destination():
    src = TensorPlacement.from_sharding((6, 8), (ShardSpec(0, 2),), ((0, 1),), DType.FP16)
    dst = TensorPlacement.from_sharding((6, 8), (ShardSpec(1, 2),), ((2, 3),), DType.FP16)
    demands = lower_layout_demands(src, dst)
    d = next(d for d in demands if d.sources == (1,) and d.targets == (3,))
    plan = replace(physical(d, [hop(1, 3)], (SliceRange(0, 2, 20),)), demands=demands)
    a, b = agreement(plan, 1, 3, primitive=PrimitiveKind.TILED_TRANSFER, tile_bytes=10, wr_chunk_bytes=4)
    assert sum(op.total_bytes for op in a.ops) == 20
    original = np.arange(48, dtype=np.uint8)
    actual = np.zeros_like(original)
    for op in b.ops:
        assert sum(r.width * r.height for r in op.rects) == op.total_bytes <= 10
        for rect in op.rects:
            assert (rect.src_pitch, rect.dst_pitch) == (16, 8)
            for row in range(rect.height):
                s = rect.src_offset + row * rect.src_pitch
                t = rect.dst_offset + row * rect.dst_pitch
                actual[t : t + rect.width] = original[s : s + rect.width]
    expected = np.zeros_like(actual)
    expected[26:46] = original.reshape(3, 16)[:, 8:].flatten()[2:22]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "opts",
    [
        {"chunk_bytes": 0},
        {"pipeline_depth": 0},
        {"qp_lanes_per_peer": -1},
        {"qp_lanes_per_peer": 0},
        {"tile_bytes": 4, "wr_chunk_bytes": 8},
        {"grant_lead": -1},
        {"mirrored_hbm_regions": -1},
    ],
)
def test_invalid_geometry(opts):
    (d,) = lower_layout_demands(placement(0), placement(1))
    with pytest.raises(ValueError):
        lower_plan_to_program(physical(d, [hop(0, 1)]), 0, **opts)


def test_arena_is_zero_copy_and_aligned():
    layout = pack_arena([("payload", 4097), ("scales", 4), ("mirror", 17)])
    assert [s.byte_offset for s in layout.slices_by_name.values()] == [0, 8192, 12288]
    assert layout.total_bytes == 16384
    storage = np.zeros(layout.total_bytes, np.uint8)
    arena = ResidentArena(layout, storage)
    view = arena.view("scales")
    assert np.shares_memory(view, storage) and view is arena.view("scales")
    view[:] = 42
    assert np.all(storage[8192:8196] == 42) and not storage[8196:].any()
    with pytest.raises(TypeError):
        layout.slices_by_name["other"] = None
    for entries, alignment in [([("a", 0)], 1), ([("", 1)], 8), ([("a", 1), ("a", 1)], 8), ([], 3)]:
        with pytest.raises(ValueError):
            pack_arena(entries, alignment=alignment)
    for invalid in (storage[:-1], storage[::2], storage.astype(np.float32)):
        with pytest.raises(ValueError):
            ResidentArena(layout, invalid)


def test_prepare_once_execute_ten_times_and_invalidate():
    compiler = PlanCompiler()
    calls = []

    def run(program, buffers, step, timeout_ms):
        calls.append((program, step, timeout_ms, id(buffers[0])))

    executor = PlanExecutor(compiler, transport_runner=run)
    src, dst = placement(0), placement(1)
    buffers = {0: np.zeros(64, np.uint8)}
    topo = topology()
    prepared = executor.prepare_layout(src, dst, topo, 0, buffers=buffers)
    for _ in range(10):
        prepared.execute()
    assert compiler.plan_cache.misses == 1 and compiler.plan_cache.hits == 0
    assert (executor.lower_misses, executor.prepare_count, executor.execute_count) == (1, 1, 10)
    assert prepared.snapshot_id == topo.snapshot_id and prepared.step_count == 10
    assert calls == [(prepared.program, step, 10000, id(buffers[0])) for step in range(10)]
    assert executor.prepare_layout(src, dst, topo, 0, buffers=buffers) is prepared
    assert executor.lower_hits == 1 and executor.prepare_count == 1
    executor.invalidate_topology("snapshot")
    with pytest.raises(RuntimeError, match="invalidated"):
        prepared.execute()
    replacement = executor.prepare_layout(src, dst, topo, 0, buffers=buffers)
    assert replacement is not prepared and compiler.plan_cache.misses == 2
    assert executor.lower_misses == 2 and executor.prepare_count == 2


class MemoryForwarder(LocalForwarder):
    def __init__(self, events):
        self.events = events

    def relay(self, src_rank, dst_rank, src_buffer, dst_buffer, *, stream=None):
        self.events.append(("relay", src_rank, dst_rank))
        np.copyto(dst_buffer, src_buffer)

    def forward_fanout(self, root_rank, target_ranks, buffer, *, stream=None):
        self.events.append(("fanout", root_rank, target_ranks, int(buffer[0])))


def test_forwarders_observe_tree_dependencies():
    (d,) = lower_layout_demands(placement(0), placement(3))
    plan = physical(d, [hop(0, 1, HopKind.LOCAL_RELAY), hop(1, 2), hop(2, 3, HopKind.LOCAL_FANOUT)])
    events = []
    buffers = {0: np.zeros(64, np.uint8)}

    def run(program, buffers, step, timeout_ms):
        events.append(("wire", program.rank))
        buffers[0][0] = 99

    for rank in (1, 2):
        prepared = PreparedExecution(
            lower_plan_to_program(plan, rank),
            buffers,
            transport_runner=run,
            local_forwarder=MemoryForwarder(events),
        )
        prepared.execute()
    assert events == [("relay", 0, 1), ("wire", 1), ("wire", 2), ("fanout", 2, (3,), 99)]


def test_receiver_conversion_follows_raw_transfer_with_matching_chunk_count():
    src, dst = placement(0), placement(1, dtype=DType.INT8)
    (d,) = lower_layout_demands(src, dst)
    d = replace(d, conversion_site=ConversionSite.RECEIVER, adapter_name="bf16_to_int8_per_row")
    a, b = agreement(physical(d, [hop(0, 1)]), 0, 1, chunk_bytes=36)
    transfer, unpack = b.ops
    assert not transfer.requires_scale and not a.ops[0].adapter_name
    assert (transfer.total_bytes, transfer.chunk_bytes) == (64, 32)
    assert unpack.hop_kind is HopKind.CONVERT_UNPACK and unpack.depends_on_op == transfer.op_id
    assert unpack.requires_scale and unpack.adapter_name == d.adapter_name
    assert unpack.chunk_count == transfer.chunk_count == 2
    assert (unpack.total_bytes, unpack.chunk_bytes) == (48, 24)


def test_tiled_template_repeats_and_tail_has_unique_id():
    (d,) = lower_layout_demands(placement(0), placement(1))
    a, b = agreement(
        physical(d, [hop(0, 1)]), 0, 1, primitive=PrimitiveKind.TILED_TRANSFER, tile_bytes=16, wr_chunk_bytes=8
    )
    assert len(a.ops) == 1 and b.ops[0].chunk_count == 4
    assert a.ops[0].rects[0].width == 16
    a, b = agreement(
        physical(d, [hop(0, 1)], (SliceRange(0, 0, 54),)),
        0,
        1,
        primitive=PrimitiveKind.TILED_TRANSFER,
        tile_bytes=16,
        wr_chunk_bytes=8,
    )
    assert [(o.op_id, o.chunk_count, o.total_bytes) for o in b.ops] == [(0, 3, 48), (1, 1, 6)]


def test_route_ids_are_global_even_when_peer_projects_only_one_route():
    (a,) = lower_layout_demands(placement(0), placement(1))
    (b,) = lower_layout_demands(placement(0), placement(2))
    b = replace(b, demand_id=1)
    first = physical(a, [hop(0, 1)])
    second = physical(b, [hop(0, 2)])
    later = first.orders[0].entries[0]
    earlier = replace(second.orders[0].entries[0], phase=1, edge_id=4, routed_slice_indices=(1,))
    orders = tuple(
        SubmissionOrder(r, e, AdmissionPolicy.WINDOW, 1)
        for r, e in [(0, (earlier, later)), (1, (later,)), (2, (earlier,))]
    )
    plan = replace(first, demands=(a, b), routes=first.routes + second.routes, orders=orders)
    src = lower_plan_to_program(plan, 0)
    dst = lower_plan_to_program(plan, 2)
    assert [(o.phase, o.edge_id) for o in src.ops] == [(1, 4), (2, 7)]
    assert src.ops[0].op_id == dst.ops[0].op_id == 1
    assert dst.route_ids == (1,)
