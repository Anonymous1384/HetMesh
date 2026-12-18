"""Shared launch, buffer and timing helpers for the transport benchmarks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import os
from time import perf_counter_ns

import numpy as np


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--master-addr", default=os.getenv("MASTER_ADDR"))
    p.add_argument("--master-port", type=int, default=os.getenv("MASTER_PORT", 29500))
    p.add_argument("--rank", type=int, default=os.getenv("RANK", 0))
    p.add_argument("--world-size", type=int, default=os.getenv("WORLD_SIZE"))
    p.add_argument("--device", default="cpu", help="cpu, cuda:0 or supa:0")
    p.add_argument("--device-module", default="",
                   help="optional Python module registering a custom PyTorch device")
    p.add_argument("--plugin", default="", help="device backend shared library")
    p.add_argument("--hca", default="")
    p.add_argument("--control-host", default="")
    p.add_argument("--gid-index", type=int, default=0)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    return p


def upload(a, data):
    if a.device == "cpu":
        return data
    import torch
    return torch.from_numpy(data).to(a.device)


def view(data):
    if isinstance(data, np.ndarray):
        from hetmesh import _hetmesh_native as native
        return native.buffer_view(data)
    from hetmesh import _hetmesh_torch as binding
    return binding.tensor_buffer_view(data)


def host(data):
    return data if isinstance(data, np.ndarray) else data.cpu().numpy()


def sync(a):
    if a.device != "cpu":
        import torch
        getattr(torch, a.device.split(":")[0]).synchronize()


def measure(a, group, run):
    if getattr(a, "loopback", False):
        barrier = group.barrier
    else:
        from torch.distributed import barrier
    samples = []
    for _ in range(a.iters + a.warmup):
        sync(a)
        barrier()
        start = perf_counter_ns()
        run()
        sync(a)
        samples.append((perf_counter_ns() - start) / 1e6)
    return samples[a.warmup:]


def launch(a, size, benchmark):
    """Return the slowest rank's elapsed milliseconds for each trial."""
    from hetmesh import _hetmesh_native as n

    if a.iters < 1 or a.warmup < 0 or a.world_size not in (None, size):
        raise ValueError(f"expected {size} ranks, positive iterations and nonnegative warmup")
    if getattr(a, "loopback", False):
        if a.device != "cpu" or a.plugin:
            raise ValueError("loopback requires CPU endpoints")
        root = n.TcpRendezvous("localhost", 0, True)

        def worker(rank):
            ep = n.TransferEndpoint.create()
            rv = root if rank == 0 else n.TcpRendezvous("localhost", root.bound_port())
            group = ep.create_group(rv, n.GroupSpec("bench", rank, size), 30000)
            result = benchmark(rank, group, ep, None)
            group.close()
            return result

        with ThreadPoolExecutor(size) as pool:
            return np.max(list(pool.map(worker, range(size))), axis=0)

    if not a.master_addr or not 0 <= a.rank < size or bool(a.plugin) != (a.device != "cpu"):
        raise ValueError("provide a master address, a valid rank and a plugin for device runs only")
    import torch
    if a.device_module:
        importlib.import_module(a.device_module)
    import torch.distributed as dist
    import hetmesh.torch as hmt

    device = torch.device(a.device)
    if device.type != "cpu":
        getattr(torch, device.type).set_device(device)
    hmt.configure(device_id=device.index or 0, plugin_path=a.plugin, hca=a.hca,
                  control_host=a.control_host, gid_index=a.gid_index)
    dist.init_process_group("gloo", init_method=f"tcp://{a.master_addr}:{a.master_port}",
                            rank=a.rank, world_size=size)
    # Pair groups keep traffic on independent fabrics. Gloo synchronizes all rails.
    rails = getattr(a, "rails", 0)
    if rails:
        pairs = [dist.new_group([i, i + rails], backend="hetmesh") for i in range(rails)]
        pg = pairs[a.rank % rails]
    else:
        pg = dist.new_group(backend="hetmesh")
    group = hmt.group(pg)
    samples = benchmark(a.rank, group, hmt.endpoint(pg), pg)
    results = [None] * size
    dist.all_gather_object(results, samples)
    group.close()
    dist.destroy_process_group()
    if a.rank == 0:
        return np.max(results, axis=0)


def cluster(src, dst, adapters=(), relays=False):
    """Two logical meshes with one 200 Gb/s port per rank for the replay benchmarks."""
    from hetmesh.contract import (
        ClusterTopology, CopyPath, DirectionalVisibility, GpuCapability, GpuSpec,
        LocalLinkSpec, MobilityCapability, NicSpec, OrderingMode, TransformationCapability, Visibility,
    )

    gpus, nics, links = [], [], []
    for mesh, ranks in (("src", src), ("dst", dst)):
        caps = GpuCapability(
            DirectionalVisibility(Visibility.TENSOR, Visibility.GPU_STAGING),
            MobilityCapability(CopyPath.DIRECT_LINK | CopyPath.D2D),
            OrderingMode.STREAM_EVENT, TransformationCapability(adapters if mesh == "src" else ()),
        )
        for rank in ranks:
            gpus.append(GpuSpec(rank, mesh, mesh, mesh, str(rank), caps))
            nics.append(NicSpec(str(rank), mesh, rank, 200))
            if relays:
                links.extend(LocalLinkSpec(rank, j, "direct", 600) for j in ranks if j != rank)
    return ClusterTopology("benchmark", tuple(gpus), tuple(nics), tuple(links), 1, 120, 120)
