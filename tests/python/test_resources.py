"""Physical service time and capability legality with explicit bandwidth units."""

from dataclasses import replace

import pytest

from hetmesh.contract import (
    BufferKind,
    ClusterTopology,
    CopyPath,
    DeliveryScope,
    DeliveryTree,
    DirectionalVisibility,
    GpuCapability,
    GpuSpec,
    LocalLinkSpec,
    MobilityCapability,
    NicSpec,
    OrderingMode,
    PcieDevice,
    PcieTopology,
    RoutedSlice,
    SharedEngineSpec,
    SliceRange,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import GBPS_TO_BYTES_PER_SEC, ResourceModel


def topology(beta=0.5, visibility=Visibility.TENSOR, paths=CopyPath.PCIE_P2P):
    cap = GpuCapability(
        DirectionalVisibility(visibility, visibility),
        MobilityCapability(paths),
        OrderingMode.STREAM_EVENT,
        TransformationCapability(),
    )
    return ClusterTopology(
        "test",
        (
            GpuSpec(0, "a", "a", "x", "a", cap, "g0"),
            GpuSpec(1, "b", "b", "y", "b", cap, "g1"),
            GpuSpec(2, "b", "b", "z", "b", cap, "g2"),
        ),
        (NicSpec("a", "a", 0, 200), NicSpec("b", "b", 1, 100), NicSpec("off", "b", 0, 100, False)),
        (LocalLinkSpec(1, 2, "pcie", 80), LocalLinkSpec(2, 1, "pcie", 80)),
        beta,
        40,
        50,
    )


def named(model, hop):
    return {model.rows[i].name: time for i, time in model.charge_hop(hop).items()}


@pytest.mark.parametrize("beta", [0, 0.25, 1])
def test_rail_gates_and_units(beta):
    model = ResourceModel(topology(beta))
    rows = {row.name: row for row in model.rows}
    assert GBPS_TO_BYTES_PER_SEC == 125_000_000
    assert rows["tx:a"].capacity_bytes_per_sec == 25_000_000_000
    assert "rx:off" not in rows and "tx:off" not in rows
    assert ("xo:a" in rows) == (0 < beta < 1)
    assert all(row.is_cost_row for row in model.rows)
    hop = model.legal_fabric_hop(0, 1, byte_ratio=2)
    if beta == 0:
        assert hop is None
        return
    expected = {"tx:a": 2 / 25e9, "rx:b": 2 / 12.5e9}
    if beta < 1:
        expected.update({"xo:a": 2 / (25e9 * beta), "xi:b": 2 / (12.5e9 * beta)})
    assert named(model, hop) == expected


def test_offline_and_host_copy_visibility():
    data = topology()
    inactive = replace(data.gpus[1], nic_id="off")
    model = ResourceModel(replace(data, gpus=(data.gpus[0], inactive, data.gpus[2])))
    assert model.legal_fabric_hop(0, 1) is None
    assert model.legal_fabric_hop(1, 0) is None
    for paths in (CopyPath.NONE, CopyPath.H2D, CopyPath.D2H):
        model = ResourceModel(topology(1, Visibility.HOST_ONLY, paths))
        assert model.legal_fabric_hop(0, 1) is None
    model = ResourceModel(topology(1, Visibility.HOST_ONLY, CopyPath.HOST_COPY))
    hop = model.legal_fabric_hop(0, 1)
    assert hop.src_buffer == hop.dst_buffer == BufferKind.PINNED_HOST
    assert named(model, hop) == {
        "tx:a": 1 / 25e9,
        "rx:b": 1 / 12.5e9,
        "d2h:a": 1 / 5e9,
        "h2d:b": 1 / 6.25e9,
    }
    assert model.legal_local_hops(1)[0].src_buffer is BufferKind.PINNED_HOST


def tree():
    def device(parent, link):
        return PcieDevice(parent, link, 16, 16, 0, "0x030000", 0)

    devices = {
        "left": device("host:0", "left"),
        "right": device("host:0", "right"),
        "g1": device("left", "g1"),
        "g2": device("right", "g2"),
        "nic": device("left", "nic"),
    }
    return PcieTopology(devices, ("g1", "g2"), {"b": "nic"}, {"left": 80}, {"left": 100, "g1": 50})


def test_pcie_lca_aggregate_and_fabric_path():
    model = ResourceModel(replace(topology(), pcie_by_node=(("b", tree()),)))
    assert all(not r.is_cost_row for r in model.rows if r.name.startswith("pcie"))
    forward = named(model, model.legal_local_hops(1)[0])
    assert set(forward) == {
        "local:1->2:pcie",
        "pcie:b:up:g1",
        "pcie:b:up:left",
        "pcie:b:down:right",
        "pcie:b:down:g2",
        "pcie_agg:b:left",
        "pcie_agg:b:g1",
    }
    assert forward["pcie:b:up:left"] == 1 / 10e9
    assert forward["pcie_agg:b:left"] == 1 / 12.5e9
    backward = named(model, model.legal_local_hops(2)[0])
    assert backward["pcie_agg:b:left"] == forward["pcie_agg:b:left"]
    fabric = named(model, model.legal_fabric_hop(0, 1))
    assert "pcie:b:up:nic" in fabric and "pcie:b:down:g1" in fabric
    assert "pcie_agg:b:left" not in fabric


def test_shared_engine_max_per_hop_then_sum_across_hops():
    data = topology(1, Visibility.HOST_ONLY, CopyPath.HOST_COPY)
    engine = SharedEngineSpec("copy", (("local", 40), ("d2h:b", 20), ("h2d:b", 10)))
    links = tuple(replace(link, shared_engine_id="copy") for link in data.local_links)
    model = ResourceModel(replace(data, local_links=links, shared_engines=(engine,)))
    row = next(r for r in model.rows if r.name == "engine:copy")
    assert row.capacity_bytes_per_sec == 1 and not row.is_cost_row
    first = model.legal_local_hops(1)[0]
    second = replace(model.legal_local_hops(2)[0], byte_ratio=2)
    assert model.charge_hop(first)[row.row_id] == 1 / 1.25e9
    route = RoutedSlice(
        0,
        DeliveryTree(DeliveryScope.PER_NODE, 1, (first, second), (2,)),
        100,
        (SliceRange(0, 0, 100),),
    )
    assert model.evaluate_loads([route])[row.name] == pytest.approx(300 / 1.25e9, abs=1e-20)


def test_invalid_pcie_or_engine_bindings():
    data = topology()
    with pytest.raises(ValueError, match="NIC"):
        ResourceModel(replace(data, pcie_by_node=(("b", replace(tree(), nics={})),)))
    with pytest.raises(ValueError, match="engine role"):
        ResourceModel(
            replace(data, shared_engines=(SharedEngineSpec("copy", (("unknown", 100),)),))
        )


def test_dedicated_capability_pruning_and_pcie_bypass():
    link = LocalLinkSpec(1, 2, "nvlink", 400)
    assert not ResourceModel(replace(topology(), local_links=(link,))).legal_local_hops(1)
    data = replace(
        topology(paths=CopyPath.NVLINK), local_links=(link,), pcie_by_node=(("b", tree()),)
    )
    model = ResourceModel(data)
    assert not model.legal_local_hops(1, kind_filter="pcie")
    assert named(model, model.legal_local_hops(1)[0]) == {"local:1->2:nvlink": 1 / 50e9}
