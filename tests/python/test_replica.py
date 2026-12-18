"""Tree coverage and scope selection in calibrated synthetic bandwidth regimes."""

from dataclasses import replace
from itertools import permutations

import pytest

from hetmesh.contract import (
    AdapterSpec,
    ClusterTopology,
    CopyPath,
    DType,
    DeliveryScope,
    DirectionalVisibility,
    DispatchRecord,
    GpuCapability,
    GpuSpec,
    HopKind,
    LocalLinkSpec,
    MobilityCapability,
    NicSpec,
    OrderingMode,
    PcieDevice,
    PcieTopology,
    SharedEngineSpec,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import (
    ResourceModel,
    build_candidate_columns,
    build_submission_orders,
    resolve_conversions,
    round_solution,
    rounding_error_bound,
    enumerate_trees,
    lower_dispatch_demands,
    solve_balp,
)

DOMAIN = DeliveryScope.PER_DOMAIN
NODE = DeliveryScope.PER_NODE
MESH = DeliveryScope.PER_MESH
FLAT = DeliveryScope.FLAT


def capability(paths, host=False):
    visibility = Visibility.HOST_ONLY if host else Visibility.TENSOR
    return GpuCapability(
        DirectionalVisibility(visibility, visibility),
        MobilityCapability(paths),
        OrderingMode.STREAM_EVENT,
        TransformationCapability(),
    )


def demand(targets=(2, 3, 4, 5)):
    record = DispatchRecord(0, targets, 0, (0,) * len(targets), 125_000_000, DType.INT8, DType.INT8)
    return lower_dispatch_demands([record])[0]


def switches():
    def device(name, parent="host:0"):
        return PcieDevice(parent, name, 32, 16, 0, "0x030000", 0)

    devices = {name: device(name) for name in ("left", "right")}
    nics = {}
    for rank in range(2, 6):
        side = "left" if rank < 4 else "right"
        devices[str(rank)] = device(str(rank), side)
        nic = f"r{rank//2}"
        devices[nic] = device(nic, side)
        nics[nic] = nic
    return PcieTopology(
        devices, ("2", "3", "4", "5"), nics, aggregate_gbps={"left": 40, "right": 40}
    )


def regime(name):
    """One unit is 1 Gbit. The two domains share a 120 Gbit/s exchange engine."""
    dual = name == "dual"
    host = name == "host"
    pcie = name == "pcie"
    src = capability(CopyPath.DIRECT_LINK)
    dst = capability(CopyPath.PCIE_P2P if pcie else CopyPath.DIRECT_LINK | CopyPath.H2D, host)
    sources = tuple(GpuSpec(i, "src", "src", "source", f"s{i}", src) for i in range(2))
    targets = tuple(
        GpuSpec(i, "dst", "dst", str(i // 2), f"r{i//2}", dst, str(i)) for i in range(2, 6)
    )
    nics = (
        NicSpec("s0", "src", 0, 200),
        NicSpec("s1", "src", 0, 200, dual),
        NicSpec("r1", "dst", 0, 200),
        NicSpec("r2", "dst", 0, 200),
    )
    links = [LocalLinkSpec(0, 1, "direct", 1000)]
    for a, b in permutations(range(2, 6), 2):
        cross = a // 2 != b // 2
        links.append(
            LocalLinkSpec(
                a, b, "pcie" if pcie else "direct", 800, "exchange" if cross and not pcie else None
            )
        )
    roles = (("local", 40), ("h2d:dst", 800)) if host else (("local", 120),)
    return ResourceModel(
        ClusterTopology(
            name,
            sources + targets,
            nics,
            tuple(links),
            1,
            800,
            800,
            (("dst", switches()),) if pcie else (),
            () if pcie else (SharedEngineSpec("exchange", roles),),
        )
    )


def solve(model, scopes):
    d = demand()
    columns = build_candidate_columns([d], model, scopes=scopes)
    return solve_balp(model, [d], columns, epsilon=0)


@pytest.mark.parametrize(
    "name,winner",
    [
        ("dual", DOMAIN),
        ("single", NODE),
        ("host", DOMAIN),
        ("pcie", DOMAIN),
    ],
    ids=["2x200G_GDR", "1x200G_GDR", "Host-Dst_shared_engine", "No-DirectLink_dual_switch"],
)
def test_policy_inversion(name, winner):
    model = regime(name)
    times = {s: solve(model, (s,)).fluid_makespan_s for s in (DOMAIN, NODE)}
    assert times[DOMAIN] == pytest.approx(1 / (200 if name == "dual" else 100))
    assert times[winner] < times[NODE if winner is DOMAIN else DOMAIN]
    mixed = solve(model, (DOMAIN, NODE))
    share = sum(q for tree, q in mixed.quotas[0] if tree.scope is winner)
    assert share > demand().wire_bytes / 2
    assert mixed.fluid_makespan_s <= times[winner]
    full = solve(model, (FLAT, DOMAIN, NODE, MESH))
    assert full.fluid_makespan_s == pytest.approx(mixed.fluid_makespan_s)


def test_optimal_split_balances_exchange_and_fabric():
    model = regime("single")
    result = solve(model, (DOMAIN, NODE))
    # Node fraction x balances (2-x)/200 seconds on TX and x/120 on the engine.
    fraction = sum(q for tree, q in result.quotas[0] if tree.scope is NODE) / demand().wire_bytes
    assert fraction == pytest.approx(0.75)
    assert result.fluid_makespan_s == pytest.approx(0.75 / 120)
    assert all(
        result.fluid_makespan_s < solve(model, (s,)).fluid_makespan_s for s in (DOMAIN, NODE)
    )


def test_three_domains_and_cross_node_supernode():
    cap = capability(CopyPath.DIRECT_LINK)
    nodes = ("src", "a", "a", "a", "a", "a", "b")
    domains = ("source", "one", "one", "two", "two", "three", "three")
    gpus = tuple(
        GpuSpec(i, "dst" if i else "src", node, domains[i], node, cap)
        for i, node in enumerate(nodes)
    )
    nics = tuple(NicSpec(node, node, 0, 200) for node in ("src", "a", "b"))
    links = tuple(LocalLinkSpec(i, i + 1, "direct", 100) for i in range(1, 6))
    model = ResourceModel(ClusterTopology("three", gpus, nics, links, 1, 80, 80))
    d = demand(tuple(range(1, 7)))
    (domain,) = enumerate_trees(d, model, scopes=(DOMAIN,))
    assert [h.dst_gpu for h in domain.hops if h.kind is HopKind.FABRIC_RDMA] == [1, 5, 3]
    assert any((h.src_gpu, h.dst_gpu) == (5, 6) for h in domain.hops)
    (node,) = enumerate_trees(d, model, scopes=(NODE,))
    assert sum(h.kind is HopKind.LOCAL_RELAY for h in node.hops) == 2
    (mesh,) = enumerate_trees(d, model, scopes=(MESH,))
    assert [h.dst_gpu for h in mesh.hops] == list(range(1, 7))
    assert all(h.kind is HopKind.LOCAL_FANOUT for h in mesh.hops[1:])


def test_source_and_destination_relay_controls_and_deduplication():
    model = regime("dual")
    d = replace(demand((2,)), pre_conversion_ratio=2.0)
    plain = enumerate_trees(d, model, allow_source_relay=False, allow_dest_relay=False)
    assert len(plain) == 1
    trees = enumerate_trees(d, model, scopes=(FLAT,))
    assert trees == enumerate_trees(d, model, scopes=(FLAT,))
    assert any(t.hops[0].kind is HopKind.LOCAL_RELAY for t in trees)
    assert any(t.hops[-1].kind is HopKind.LOCAL_RELAY for t in trees)
    assert all(h.byte_ratio == 1 for t in trees for h in t.hops)
    multi = replace(d, sources=(0, 1))
    assert {t.root_gpu for t in enumerate_trees(multi, model)} == {0, 1}


def test_node_ingress_skips_unusable_first_peer_in_directed_domain():
    data = regime("single").topology
    # The first cross-domain endpoint cannot reach its peer. The other can.
    links = tuple(LocalLinkSpec(a, b, "direct", 100) for a, b in ((2, 3), (2, 4), (2, 5), (5, 4)))
    model = ResourceModel(replace(data, local_links=links, shared_engines=()))
    trees = enumerate_trees(demand(), model, scopes=(NODE,))
    assert len(trees) == 1
    assert [(h.src_gpu, h.dst_gpu) for h in trees[0].hops] == [(0, 2), (2, 3), (2, 5), (5, 4)]


def test_all_enumerated_trees_reach_each_child_once():
    model = regime("dual")
    trees = enumerate_trees(demand(), model)
    assert {tree.scope for tree in trees} == {FLAT, DOMAIN, NODE, MESH}
    assert len({tree.hops for tree in trees}) == len(trees)
    for tree in trees:
        reached = {tree.root_gpu}
        for hop in tree.hops:
            assert hop.src_gpu in reached and hop.dst_gpu not in reached
            reached.add(hop.dst_gpu)
        assert reached.issuperset(tree.target_gpus)


def test_converted_replica_plan_projects_to_unique_fabric_submissions():
    topology = regime("dual").topology
    adapter = AdapterSpec(
        "truncate", DType.FP32, DType.BF16, throughput_gbps=128, alignment_elements=8
    )
    first = topology.gpus[0]
    cap = replace(first.capability, transformation=TransformationCapability((adapter,)))
    topology = replace(topology, gpus=(replace(first, capability=cap), *topology.gpus[1:]))
    model = ResourceModel(topology)
    record = DispatchRecord(0, (2, 3, 4, 5), 0, (0, 0, 0, 0), 4000, DType.FP32, DType.BF16)
    demands = resolve_conversions(lower_dispatch_demands([record]), topology)
    assert demands[0].wire_bytes == 2000 and demands[0].pre_conversion_ratio == 2
    columns = build_candidate_columns(demands, model)
    solution = solve_balp(model, demands, columns)
    routes = round_solution(demands, solution)
    assert sum(route.assigned_bytes for route in routes) == 2000
    assert max(model.evaluate_loads(routes).values()) <= rounding_error_bound(
        model, demands, solution
    )
    orders, count = build_submission_orders(routes, topology)
    assert count > 0
    edges = {
        (hop.src_gpu, hop.dst_gpu, i)
        for i, route in enumerate(routes)
        for hop in route.tree.hops
        if hop.kind is HopKind.FABRIC_RDMA
    }
    for side in ("src_gpu", "dst_gpu"):
        actual = [
            (entry.src_gpu, entry.dst_gpu, i)
            for order in orders
            for entry in order.entries
            if getattr(entry, side) == order.gpu_id
            for i in entry.routed_slice_indices
        ]
        assert len(actual) == len(edges) and set(actual) == edges


def test_host_only_domain_can_enter_through_another_local_gpu():
    data = regime("dual").topology
    host = capability(CopyPath.DIRECT_LINK, host=True)
    gpus = tuple(replace(g, capability=host) if g.gpu_id in (2, 3) else g for g in data.gpus)
    model = ResourceModel(replace(data, gpus=gpus))
    d = demand((2, 3))
    assert not enumerate_trees(d, model, scopes=(DOMAIN,), allow_dest_relay=False)
    trees = enumerate_trees(d, model, scopes=(DOMAIN,))
    assert trees
    for tree in trees:
        assert tree.hops[-2].kind is HopKind.LOCAL_RELAY
        assert tree.hops[-2].src_gpu in (4, 5)
        assert tree.hops[-1].kind is HopKind.LOCAL_FANOUT
