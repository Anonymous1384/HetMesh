"""Explicit PyTorch integration for heterogeneous transfer groups."""

import torch
import torch.distributed as dist

import hetmesh
from .. import _hetmesh_native as native
from .. import _hetmesh_torch as bindings
from ..runtime.backend import BackendHetMesh

Options = bindings.Options
configure = hetmesh.configure
__all__ = ["Options", "configure", "register", "endpoint", "group", "prepare", "m2n"]


def _create_backend(spec, options):
    if options is None and hetmesh._configuration is not None:
        options = Options()
        options.runtime, options.config, options.plugin_path, options.control_host = hetmesh._configuration
    return bindings.create_backend(
        spec.store, spec.group_rank, spec.group_size, spec.timeout, options
    )


def register(name="hetmesh"):
    """Register once without changing any device's default process group backend."""
    name = name.lower()
    plugin = dist.Backend._plugins.get(name.upper())
    if plugin is not None:
        if plugin.creator_fn is not _create_backend:
            raise RuntimeError(f"another plugin registered {name}")
        return
    dist.Backend.register_backend(name, _create_backend, extended_api=True, devices=["cpu", "cuda"])
    # Registering a private device directly changes its default backend on PyTorch 2.3.
    private = torch._C._get_privateuse1_backend_name()
    if private != "privateuseone":
        dist.Backend.backend_capability[name].append(private)


def _backend(pg):
    if pg is None:
        pg = dist.group.WORLD
    if pg is None:
        raise ValueError("initialize torch.distributed or pass a HetMesh process group")
    backend = pg._get_backend(torch.device("cpu"))
    if not isinstance(backend, bindings.BackendHetMesh):
        raise ValueError("expected a HetMesh process group")
    return backend


def group(pg):
    return _backend(pg).comm_group()


def endpoint(pg=None):
    if pg is None:
        return native.TransferEndpoint.acquire()
    return _backend(pg).endpoint()


def prepare(program, buffers=None, *, group=None, peer_map=None, timeout_ms=10000):
    """Bind a rank program once. peer_map maps global GPU IDs to group-local ranks."""
    pg = dist.group.WORLD if group is None else group
    backend = _backend(pg)
    ranks = dist.get_process_group_ranks(pg)
    if peer_map is None:
        peer_map = {gpu: rank for rank, gpu in enumerate(ranks)}
    execution = BackendHetMesh(
        backend.comm_group(), backend.endpoint(), rank=dist.get_rank(pg),
        world_size=len(ranks), peer_map=peer_map,
    )
    execution.prepare(program, buffers, timeout_ms=timeout_ms)
    return execution


def m2n(program, buffers=None, *, group=None, async_op=False, peer_map=None, step=None, timeout_ms=30000):
    """Execute a rank program or replay a previously prepared transfer."""
    if isinstance(program, BackendHetMesh):
        if buffers is not None or peer_map is not None:
            raise ValueError("a prepared transfer already has buffers and a rank map")
        if group is not None and _backend(group).comm_group() is not program.group:
            raise ValueError("prepared transfer belongs to a different group")
        execution = program
    else:
        execution = prepare(program, buffers, group=group, peer_map=peer_map, timeout_ms=timeout_ms)
    run = execution.execute_async if async_op else execution.execute
    return run(step, timeout_ms=timeout_ms)


register()
