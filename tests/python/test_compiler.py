"""End-to-end compilation, immutable plans and independent reuse boundaries."""

from dataclasses import FrozenInstanceError, replace
from itertools import permutations

import pytest

from hetmesh.contract import (
    AdapterSpec,
    AdmissionPolicy,
    ClusterTopology,
    ConversionSite,
    CopyPath,
    DType,
    DirectionalVisibility,
    DispatchRecord,
    GpuCapability,
    GpuSpec,
    LocalLinkSpec,
    MobilityCapability,
    NicSpec,
    OrderingMode,
    ShardSpec,
    TensorPlacement,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import (
    EdgeColorCache,
    PlanCache,
    PlanCompiler,
    ResourceModel,
    lower_dispatch_demands,
)


def cluster(source_count=8, beta=0, replicas=False):
    quant = AdapterSpec(
        "quant",
        DType.BF16,
        DType.INT8,
        throughput_gbps=200,
        companion_scale_dtype=DType.FP32,
        requires_reduction_axis_complete=True,
    )
    caps = GpuCapability(
        DirectionalVisibility(Visibility.TENSOR, Visibility.TENSOR),
        MobilityCapability(CopyPath.NVLINK),
        OrderingMode.STREAM_EVENT,
        TransformationCapability((quant,)),
    )
    gpus, nics, links = [], [], []
    for node in range(source_count // 8 + 1):
        name = f"node{node}"
        ranks = range(node * 8, node * 8 + 8)
        src = node * 8 < source_count
        for rank in ranks:
            nic = f"nic{rank}"
            nics.append(NicSpec(nic, name, rank % 8, 200))
            domain = f"domain{rank%2}" if replicas and not src else name
            gpus.append(GpuSpec(rank, "a" if src else "b", name, domain, nic, caps))
        for g, h in permutations(ranks, 2):
            if not replicas or (not src and g % 2 == h % 2):
                links.append(LocalLinkSpec(g, h, "nvlink", 600))
    return ClusterTopology("first", tuple(gpus), tuple(nics), tuple(links), beta, 100, 100)


def verify_plan(plan, topology):
    assert plan.snapshot_id == topology.snapshot_id
    assert plan.resource_loads == tuple(
        sorted(ResourceModel(topology).evaluate_loads(plan.routes).items())
    )
    for demand in plan.demands:
        routes = [r for r in plan.routes if r.demand_id == demand.demand_id]
        assert sum(r.assigned_bytes for r in routes) == demand.wire_bytes
        for route in routes:
            assert route.tree.root_gpu in demand.sources
            assert set(route.tree.target_gpus) == set(demand.targets)
    for order in plan.orders:
        used = set()
        keys = [(entry.phase, entry.edge_id) for entry in order.entries]
        assert keys == sorted(keys)
        for entry in order.entries:
            port = entry.phase, entry.src_gpu == order.gpu_id
            assert entry.phase < plan.phase_count and port not in used
            used.add(port)
            for i in entry.routed_slice_indices:
                assert any(
                    (h.src_gpu, h.dst_gpu) == (entry.src_gpu, entry.dst_gpu)
                    for h in plan.routes[i].tree.hops
                )


@pytest.mark.parametrize("reverse", [False, True], ids=["DP32_to_SP8", "SP8_to_DP32"])
def test_layout_compiler_window_and_cache(reverse):
    topology = cluster(32)
    shape = (128, 256, 16)
    dp = TensorPlacement.from_sharding(shape, (ShardSpec(0, 32),), (tuple(range(32)),), DType.BF16)
    sp = TensorPlacement.from_sharding(
        shape, (ShardSpec(1, 8),), (tuple(range(32, 40)),), DType.BF16
    )
    src, dst = (sp, dp) if reverse else (dp, sp)
    compiler = PlanCompiler()
    options = dict(admission_policy=AdmissionPolicy.WINDOW, window_size=1, alignment_unit=16)
    plan = compiler.compile_layout(src, dst, topology, **options)
    verify_plan(plan, topology)
    assert len(plan.demands) == 256 and len(compiler.warm_sessions) == 1
    assert all(
        o.admission_policy is AdmissionPolicy.WINDOW and o.window_size == 1 for o in plan.orders
    )
    assert compiler.compile_layout(src, dst, topology, **options) is plan
    assert compiler.plan_cache.hits == 1
    with pytest.raises(FrozenInstanceError):
        plan.phase_count = 0


def test_ep8_to_ep2_dp4_sender_companion_scales():
    topology = cluster(beta=1, replicas=True)
    src = TensorPlacement.from_sharding(
        (32, 64), (ShardSpec(0, 8),), (tuple(range(8)),), DType.BF16, reduction_axis=1
    )
    dst = TensorPlacement.from_sharding(
        (32, 64), (ShardSpec(0, 2),), ((8, 9), (10, 11), (12, 13), (14, 15)), DType.INT8
    )
    compiler = PlanCompiler()
    plan = compiler.compile_layout(src, dst, topology)
    verify_plan(plan, topology)
    assert len(plan.demands) == 8 and not compiler.warm_sessions
    for demand in plan.demands:
        assert len(demand.targets) == 4
        assert demand.conversion_site is ConversionSite.SENDER
        assert demand.wire_bytes == 4 * (64 + 4)
        assert demand.pre_conversion_ratio == 512 / 272
    assert sum(route.assigned_bytes for route in plan.routes) == 32 * 68


def records(scale=1, block=0):
    return [
        DispatchRecord(
            i, (i + 8,), block, (block,), scale * 8192 // (i + 1), DType.INT8, DType.INT8
        )
        for i in range(8)
    ]


def test_skewed_dispatch_reuses_bases_and_colors_across_blocks():
    topology = cluster()
    compiler = PlanCompiler(PlanCache(), EdgeColorCache())
    first = compiler.compile_dispatch(records(), topology)
    verify_plan(first, topology)
    assert len(first.demands) == 8
    (session,) = compiler.warm_sessions.values()
    assert session.ready
    assert compiler.compile_dispatch(records(), topology) is first
    second = compiler.compile_dispatch(records(block=256), topology)
    assert first.routes == second.routes and first.demands != second.demands
    assert compiler.color_cache.hits == 1
    changed = [replace(record, payload_bytes=record.payload_bytes + 71) for record in records()]
    third = compiler.compile_dispatch(changed, topology)
    verify_plan(third, topology)
    assert third.resource_loads != first.resource_loads
    assert list(compiler.warm_sessions.values()) == [session]
    assert (compiler.plan_cache.hits, compiler.plan_cache.misses) == (1, 3)
    fourth = compiler.compile_dispatch(changed[:-1], topology)
    assert len(compiler.warm_sessions) == 2 and len(fourth.demands) == 7


def test_invalidate_snapshot_is_selective_and_clear_resets_counters():
    a = cluster()
    b = replace(a, snapshot_id="second")
    compiler = PlanCompiler()
    first = compiler.compile_dispatch(records(), a)
    other = compiler.compile_dispatch(records(), b)
    compiler.invalidate_topology("first")
    assert len(compiler.warm_sessions) == 1
    assert next(iter(compiler.warm_sessions))[0] == "second"
    assert compiler.compile_dispatch(records(), b) is other
    assert compiler.compile_dispatch(records(), a) is not first
    compiler.plan_cache.clear()
    assert compiler.plan_cache.hits == compiler.plan_cache.misses == 0
    assert compiler.compile_dispatch(records(), b) is not other


def test_cache_separates_slack_rounding_and_admission():
    topology = cluster()
    compiler = PlanCompiler()
    first = compiler.compile_dispatch(records(), topology, rounding_units={0: 4, 1: 8})
    assert compiler.compile_dispatch(records(), topology, rounding_units={1: 8, 0: 4}) is first
    other = compiler.compile_dispatch(records(), topology, rounding_units={0: 8, 1: 8})
    assert other is not first
    barrier = compiler.compile_dispatch(
        records(), topology, admission_policy=AdmissionPolicy.PHASE_BARRIER
    )
    assert all(order.admission_policy is AdmissionPolicy.PHASE_BARRIER for order in barrier.orders)
    compiler.compile_dispatch(records(), topology, epsilon=0)
    assert next(iter(compiler.warm_sessions.values())).epsilon == 0
    assert compiler.plan_cache.misses == 4


def test_cached_conversion_cannot_bypass_a_new_reduction_check():
    topology = cluster(beta=1)
    data = [DispatchRecord(0, (8,), 0, (0,), 128, DType.BF16, DType.INT8, reduction_axis=1)]
    # Only the destination can convert this record, so no scale bytes cross the wire.
    first = topology.gpus[0]
    plain = replace(first.capability, transformation=TransformationCapability())
    topology = replace(topology, gpus=(replace(first, capability=plain), *topology.gpus[1:]))
    compiler = PlanCompiler()
    demands = lower_dispatch_demands(data)
    plan = compiler.compile_demands(demands, topology, complete_reduction_sources={0: True})
    assert plan.demands[0].conversion_site is ConversionSite.RECEIVER
    with pytest.raises(ValueError, match="reduction"):
        compiler.compile_demands(demands, topology, complete_reduction_sources={0: False})


def test_empty_plan_and_forced_cold_dispatch():
    compiler = PlanCompiler()
    topology = cluster()
    empty = compiler.compile_dispatch([], topology)
    assert empty.demands == empty.routes == empty.orders == empty.resource_loads == ()
    assert empty.phase_count == 0
    assert compiler.compile_demands((), topology) is empty
    verify_plan(compiler.compile_dispatch(records(), topology, warm_start=False), topology)
    assert not compiler.warm_sessions
