"""Synthetic PCIe trees with Linux-style device and class symlinks."""

import json
from dataclasses import replace

import pytest

from hetmesh.contract import PcieTopology
from hetmesh.planner import discover_pcie_topology


def add_device(root, parent, bus, port_type, numa=0, *, redirect=None):
    bdf = f"0000:{bus:02x}:00.0"
    path = parent / bdf
    path.mkdir(parents=True)
    devices = root / "bus" / "pci" / "devices"
    devices.mkdir(parents=True, exist_ok=True)
    (devices / bdf).symlink_to(path)
    config = bytearray(4096)
    config[0x34] = 0x40
    config[0x40:0x42] = bytes([0x01, 0x60])
    config[0x60] = 0x10
    config[0x62] = port_type << 4
    config[0x68] = 2 << 5
    if redirect is not None:
        config[0x100:0x104] = (0x12010001).to_bytes(4, "little")
        config[0x120] = 0x0D
        config[0x126] = 0x04 if redirect else 0
    (path / "config").write_bytes(config)
    (path / "class").write_text("0x060400\n" if port_type else "0x030000\n")
    (path / "numa_node").write_text(f"{numa}\n")
    (path / "current_link_speed").write_text("16.0 GT/s PCIe\n")
    (path / "current_link_width").write_text("16\n")
    return path


def add_branch(root, base, numa, *, count=4):
    port = add_device(root, root / "devices", base, 4, numa)
    switch = add_device(root, port, base + 1, 5, numa, redirect=False)
    endpoints = []
    for index in range(count + 1):
        bus = base + 2 + 2 * index
        downstream = add_device(root, switch, bus, 6, numa)
        endpoints.append(add_device(root, downstream, bus + 1, 0, numa))
    nic = root / "class" / "infiniband" / f"nic{numa}"
    nic.mkdir(parents=True)
    adapter = endpoints.pop()
    (adapter / "class").write_text("0x020700\n")
    (nic / "device").symlink_to(adapter)
    return switch.name, [gpu.name for gpu in endpoints], adapter.name


def test_dual_switch_paths_and_numa_hosts(tmp_path):
    left, a, x = add_branch(tmp_path, 0, 0)
    right, b, y = add_branch(tmp_path, 32, 1)
    topology = discover_pcie_topology(a + b, sysfs=tmp_path)
    assert topology.gpu_bdfs == tuple(a + b)
    assert topology.nics == {"nic0": x, "nic1": y}
    assert topology.host(a[0]) == "host:0"
    assert topology.host(b[0]) == "host:1"
    assert topology.lca_pcie_path(a[0], x) == (f"up:{a[0]}", f"down:{x}")
    assert topology.lca_pcie_path(a[0], b[1]) == (
        f"up:{a[0]}",
        f"up:{left}",
        f"down:{right}",
        f"down:{b[1]}",
    )
    assert topology.lca_pcie_path(a[1], "host:0") == (f"up:{a[1]}", f"up:{left}")
    assert topology.lca_pcie_path("host:1", y) == (f"down:{right}", f"down:{y}")
    assert topology.traffic(x, a[2]) == {f"up:{x}": 1, f"down:{a[2]}": 1}
    assert topology.lca_pcie_path(a[0], b[1], dedicated=True) == ()
    assert topology.lca_pcie_path(a[0], a[0]) == ()
    assert len(topology.capacities()) == 2 * (8 + 2 + 2)
    assert topology.devices[left].port_type == 5
    assert topology.devices[left].acs_redirect is False
    assert topology.devices[x].max_payload_bytes == 512
    assert topology.devices[x].class_code == "0x020700"


def test_single_root_overrides_and_round_trip(tmp_path):
    switch, gpus, _ = add_branch(tmp_path, 0, 0, count=2)
    overrides = {switch: 140.0}
    topology = discover_pcie_topology(
        {1: gpus[1], 0: gpus[0]},
        nic_names=[],
        sysfs=tmp_path,
        link_gbps=overrides,
        aggregate_gbps={switch: 180.0},
    )
    assert topology.gpu_bdfs == tuple(gpus)
    assert topology.nics == {}
    assert topology.lca_pcie_path(*gpus) == (f"up:{gpus[0]}", f"down:{gpus[1]}")
    overrides.clear()
    assert topology.capacities()[f"up:{switch}"] == 140
    assert topology.capacities()[f"down:{switch}"] == 140
    assert topology.capacities()[f"down:{gpus[0]}"] == pytest.approx(
        16 * 16 * 128 / 130 * 512 / 536
    )
    assert topology.aggregate_rows() == {switch: ((f"up:{switch}", f"down:{switch}"), 180)}
    snapshot = topology.to_dict()
    assert PcieTopology.from_dict(json.loads(json.dumps(snapshot))) == topology
    snapshot["devices"].clear()
    assert gpus[0] in topology.devices
    with pytest.raises(TypeError):
        topology.devices["extra"] = topology.devices[switch]
    with pytest.raises(TypeError):
        topology.link_gbps[switch] = 1


def test_unresolved_endpoints_and_cycles(tmp_path):
    switch, gpus, _ = add_branch(tmp_path, 0, 0, count=1)
    topology = discover_pcie_topology(gpus, sysfs=tmp_path, nic_names=["nic0"])
    with pytest.raises(ValueError, match="unknown PCIe"):
        topology.lca_pcie_path(gpus[0], "missing")
    with pytest.raises(ValueError, match="unknown PCIe"):
        replace(topology, nics={"nic": "missing"})
    with pytest.raises(ValueError, match="unknown PCIe"):
        replace(topology, gpu_bdfs=("missing",))
    devices = dict(topology.devices)
    devices[switch] = replace(devices[switch], parent=gpus[0])
    with pytest.raises(ValueError, match="cycle"):
        replace(topology, devices=devices)


@pytest.mark.parametrize("bdf", ["../config", "0000:00:20.0", "0000:00:00.8", "not-a-bdf"])
def test_invalid_bdf(tmp_path, bdf):
    with pytest.raises(ValueError, match="invalid PCI BDF"):
        discover_pcie_topology([bdf], sysfs=tmp_path)


def test_missing_device_or_config(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        discover_pcie_topology(["0000:01:00.0"], sysfs=tmp_path)
    gpu = add_device(tmp_path, tmp_path / "devices", 1, 0)
    (gpu / "config").unlink()
    with pytest.raises(ValueError, match="config"):
        discover_pcie_topology([gpu.name], sysfs=tmp_path)


@pytest.mark.parametrize(
    "pointer,error",
    [
        (0, "missing PCIe capability"),
        (0x40, "invalid PCI capability chain"),
    ],
)
def test_missing_capability_or_cycle(tmp_path, pointer, error):
    gpu = add_device(tmp_path, tmp_path / "devices", 1, 0)
    config = bytearray((gpu / "config").read_bytes())
    config[0x41] = pointer
    (gpu / "config").write_bytes(config)
    with pytest.raises(ValueError, match=error):
        discover_pcie_topology([gpu.name], sysfs=tmp_path)


def test_downstream_redirect_uses_switch_uplink(tmp_path):
    port = add_device(tmp_path, tmp_path / "devices", 0, 4)
    switch = add_device(tmp_path, port, 1, 5)
    left = add_device(tmp_path, switch, 2, 6, redirect=True)
    right = add_device(tmp_path, switch, 3, 6, redirect=False)
    a = add_device(tmp_path, left, 4, 0).name
    b = add_device(tmp_path, right, 5, 0).name
    topology = discover_pcie_topology([a, b], sysfs=tmp_path, nic_names=[])
    assert topology.devices[left.name].acs_redirect is True
    assert topology.lca_pcie_path(a, b) == (
        f"up:{a}",
        f"up:{switch.name}",
        f"down:{switch.name}",
        f"down:{b}",
    )
