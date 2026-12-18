"""Read PCIe ancestry and negotiated link attributes from Linux sysfs."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..contract import PcieDevice, PcieTopology
from ..contract.capability import _integer, _name, _require

_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", re.IGNORECASE)
_PCIE = 0x10
_ACS = 0x0D
_ROOT_PORT = 4
_DOWNSTREAM_PORT = 6


def _bdf(value: str) -> str:
    _require(value, str, "BDF")
    if not _BDF.fullmatch(value):
        raise ValueError(f"invalid PCI BDF {value!r}")
    return value.lower()


def _pcie_offset(config: bytes, bdf: str) -> int:
    if len(config) < 0x40:
        raise ValueError(f"truncated PCI config for {bdf}")
    offset = config[0x34]
    seen = set()
    while offset:
        if offset in seen or offset < 0x40 or offset % 4 or offset + 2 > len(config):
            raise ValueError(f"invalid PCI capability chain for {bdf}")
        seen.add(offset)
        if config[offset] == _PCIE:
            if offset + 10 > len(config):
                raise ValueError(f"truncated PCIe capability for {bdf}")
            return offset
        offset = config[offset + 1]
    raise ValueError(f"missing PCIe capability 0x10 for {bdf}")


def _acs_redirect(config: bytes, bdf: str) -> bool | None:
    """Decode request/completion redirection when ACS control is exposed."""
    if len(config) <= 0x100:
        return None
    offset = 0x100
    seen = set()
    while offset:
        if offset in seen or offset < 0x100 or offset % 4 or offset + 4 > len(config):
            raise ValueError(f"invalid PCIe extended capability chain for {bdf}")
        seen.add(offset)
        header = int.from_bytes(config[offset : offset + 4], "little")
        if header & 0xFFFF == _ACS:
            if offset + 8 > len(config):
                raise ValueError(f"truncated ACS control for {bdf}")
            return bool(config[offset + 6] & 0x0C)
        offset = header >> 20
    return None


def _read_device(path: Path) -> PcieDevice:
    bdf = _bdf(path.name)
    config = (path / "config").read_bytes()
    offset = _pcie_offset(config, bdf)
    port_type = (config[offset + 2] >> 4) & 0xF
    payload_code = config[offset + 8] >> 5
    if payload_code > 5:
        raise ValueError(f"invalid maximum payload encoding for {bdf}")

    numa_node = int((path / "numa_node").read_text())
    parent = path.parent.name
    if not _BDF.fullmatch(parent):
        parent = f"host:{numa_node}"
    speed = (path / "current_link_speed").read_text().split()
    if not speed or speed[1:2] != ["GT/s"]:
        raise ValueError(f"invalid current_link_speed for {bdf}")
    # Root and downstream ports expose the other end of their child's link.
    link = None if port_type in (_ROOT_PORT, _DOWNSTREAM_PORT) else bdf
    return PcieDevice(
        parent=parent,
        link=link,
        speed_gtps=float(speed[0]),
        width=int((path / "current_link_width").read_text()),
        numa_node=numa_node,
        class_code=(path / "class").read_text().strip(),
        port_type=port_type,
        max_payload_bytes=128 << payload_code,
        acs_redirect=_acs_redirect(config, bdf),
    )


def _nic_bdfs(root: Path, names: Sequence[str] | None) -> dict[str, str]:
    directory = root / "class" / "infiniband"
    if names is None:
        if not directory.exists():
            return {}
        names = sorted(entry.name for entry in directory.iterdir())
    if isinstance(names, (str, bytes)):
        raise TypeError("nic_names must be a sequence of names")
    _require(names, Sequence, "nic_names")
    result = {}
    for name in names:
        _name(name, "NIC name")
        if name in (".", "..") or "/" in name or name in result:
            raise ValueError(f"invalid or duplicate NIC name {name!r}")
        path = (directory / name / "device").resolve(strict=True)
        result[name] = _bdf(path.name)
    return result


def discover_pcie_topology(
    gpu_bdfs: Sequence[str] | Mapping[int, str],
    *,
    nic_names: Sequence[str] | None = None,
    sysfs: str | Path = "/sys",
    link_gbps: Mapping[str, float] | None = None,
    aggregate_gbps: Mapping[str, float] | None = None,
) -> PcieTopology:
    """Read explicit GPUs in sequence or sorted ID order and selected RDMA NICs.

    Omit nic_names to enumerate the InfiniBand class, or pass an empty
    sequence for GPU-only discovery. Link overrides use child BDFs.
    """
    if isinstance(gpu_bdfs, Mapping):
        for gpu_id in gpu_bdfs:
            _integer(gpu_id, "GPU ID")
        gpu_bdfs = [gpu_bdfs[key] for key in sorted(gpu_bdfs)]
    if isinstance(gpu_bdfs, (str, bytes)):
        raise TypeError("gpu_bdfs must be a sequence or mapping of BDFs")
    _require(gpu_bdfs, Sequence, "gpu_bdfs")
    gpus = tuple(_bdf(value) for value in gpu_bdfs)
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("expected nonempty, unique GPU BDFs")

    root = Path(sysfs)
    devices = {}
    try:
        nics = _nic_bdfs(root, nic_names)
        for bdf in (*gpus, *nics.values()):
            path = (root / "bus" / "pci" / "devices" / bdf).resolve(strict=True)
            if path.name != bdf or not path.is_dir():
                raise ValueError(f"invalid sysfs PCI device directory for {bdf}")
            while _BDF.fullmatch(path.name) and path.name not in devices:
                devices[path.name] = _read_device(path)
                path = path.parent
    except OSError as error:
        raise ValueError(f"cannot read PCIe sysfs: {error}") from error

    return PcieTopology(
        devices,
        gpus,
        nics,
        {} if link_gbps is None else link_gbps,
        {} if aggregate_gbps is None else aggregate_gbps,
    )
