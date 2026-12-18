"""Lazy PyTorch bindings and store-based peer rendezvous."""

from collections import Counter
from datetime import timedelta
from importlib import import_module
from sys import modules
from time import monotonic

from ..contract import HopKind
from ..contract.capability import _integer
from .lowering import PrimitiveKind, RankProgram


def _extension():
    return import_module("hetmesh._hetmesh_native")


def _torch_extension():
    import_module("torch.distributed")
    return import_module("hetmesh._hetmesh_torch")


def connect_peers_via_store(store, rank, world_size, endpoint, host, *, timeout_ms=10000) -> list[int]:
    """Use a fresh store prefix per rendezvous. Return a global-rank-indexed table.

    The self entry is a local identity only. Each other entry owns one connection.
    """
    _integer(rank, "rank")
    _integer(world_size, "world_size", 1)
    _integer(timeout_ms, "timeout_ms", 1)
    if rank >= world_size or not host:
        raise ValueError("invalid rank or host")
    native = _extension()
    desc = endpoint.local_descriptor()
    if desc.control_host != host:
        raise ValueError("set control_host with hetmesh.configure before activating the endpoint")
    deadline = monotonic() + timeout_ms / 1000
    keys = [f"hetmesh/peers/{i}" for i in range(world_size)]
    store.set(keys[rank], desc.encode())
    store.wait(keys, timedelta(milliseconds=timeout_ms))
    handles = []
    for i, key in enumerate(keys):
        if i == rank:
            handles.append(endpoint.connect_peer("self", desc.incarnation, desc.compat_hash))
        else:
            peer = native.EndpointDescriptor.decode(store.get(key))
            handles.append(endpoint.connect(peer, int((deadline - monotonic()) * 1000)))
    return handles


def _view(native, buffer):
    if isinstance(buffer, native.BufferView):
        return buffer
    # Keep the tensor itself alive when the optional c10d binding is active.
    binding = modules.get("hetmesh._hetmesh_torch")
    if binding is not None and isinstance(buffer, modules["torch"].Tensor):
        return binding.tensor_buffer_view(buffer)
    return native.buffer_view(buffer)


def _binding(native, op, buffers):
    """Bind by operation ID to a tensor, an OpBinding, or a named field mapping."""
    data = buffers[op.op_id]
    if isinstance(data, native.OpBinding):
        return data
    if not isinstance(data, dict):
        if op.direction == "local":
            raise ValueError("local copies require explicitly bound source and destination")
        data = {"src" if op.direction == "send" else "dst": data}
    b = native.OpBinding()
    b.direction = native.Direction.SEND if op.direction == "send" else native.Direction.RECEIVE
    b.row_width = op.row_width
    for field, value in data.items():
        if field in ("src", "dst", "scales", "source_scales"):
            setattr(b, field, _view(native, value))
        elif field in ("scatter", "mirrors"):
            setattr(b, field, [_view(native, v) for v in value])
        elif field == "allocation":
            b.allocation = value
        else:
            raise ValueError(f"unknown binding field {field}")
    if op.adapter_name:
        b.set_adapter(op.adapter_name)
    return b


def _peer_rank(gpu, peer_map, world_size):
    if peer_map is not None and gpu not in peer_map:
        raise ValueError(f"GPU {gpu} is outside the process group")
    rank = gpu if peer_map is None else peer_map[gpu]
    _integer(rank, "peer rank")
    if world_size is not None and rank >= world_size:
        raise ValueError(f"invalid group-local rank {rank}")
    return rank


def _runtime_program(native, rank_program, buffers, external_local, peer_map=None, world_size=None):
    result = native.RuntimeProgram()
    program = native.TransferProgram()
    admission = native.AdmissionConfig()
    admission.policy = getattr(native.AdmissionPolicy, rank_program.admission_policy.name)
    admission.window_size = rank_program.window_size or 0
    program.admission = admission
    direct, staged, tiled, bindings = [], [], [], {}
    ops = [
        o
        for o in rank_program.ops
        if not (
            external_local and o.direction == "local" and o.hop_kind in (HopKind.LOCAL_RELAY, HopKind.LOCAL_FANOUT)
        )
    ]
    ids = {op.op_id for op in ops}
    readers = Counter(o.depends_on_op for o in ops)
    for op in ops:
        if op.primitive is PrimitiveKind.REGISTERED_WRITE:
            item = native.RegisteredWriteOp()
            item.byte_length = op.total_bytes
            item.completion_token = op.op_id
            direct.append(item)
        elif op.primitive is PrimitiveKind.STAGED_TRANSFER:
            item = native.StagedHopOp()
            item.total_bytes = op.total_bytes
            item.chunk_bytes = op.chunk_bytes
            item.chunk_count = op.chunk_count
            item.hop_kind = getattr(native.HopKind, op.hop_kind.name)
            item.depends_on_op = op.depends_on_op if op.depends_on_op in ids else None
            item.fanout_readers = max(1, readers[op.op_id])
            item.requires_scale = op.requires_scale
            staged.append(item)
        else:
            item = native.TiledTransferOp()
            item.tile_count = op.chunk_count
            item.tile_bytes = min(op.total_bytes, op.tile_bytes)
            item.wr_chunk_bytes = min(item.tile_bytes, op.wr_chunk_bytes)
            item.pipeline_depth = op.pipeline_depth
            rectangles = []
            for r in op.rects:
                rect = native.CopyRectSpec()
                for name, val in vars(r).items():
                    setattr(rect, name, val)
                rectangles.append(rect)
            item.rects = rectangles
            tiled.append(item)
        item.op_id = op.op_id
        item.peer_rank = _peer_rank(op.peer_gpu, peer_map, world_size)
        item.lane_id = op.lane_id
        item.phase = op.phase
        item.edge_id = op.edge_id
        if op.primitive is not PrimitiveKind.REGISTERED_WRITE:
            # Multiple tiles or branches of a route need distinct visibility keys.
            item.route_id = op.op_id
            regions = []
            for req in op.required_regions:
                region = native.RegionRequirement()
                region.route_id = item.route_id
                region.chunk_idx = req.chunk_idx
                region.kind = getattr(native.RegionKind, req.kind.name)
                region.region_tag = req.region_tag
                regions.append(region)
            item.required_regions = regions
        bindings[op.op_id] = _binding(native, op, buffers)
    program.registered_writes = direct
    program.staged_hops = staged
    program.tiled_transfers = tiled
    result.program = program
    result.bindings = bindings
    result.grant_lead = rank_program.grant_lead
    return result


class BackendHetMesh:
    """Own the native group and retain its tensors until the next preparation."""

    def __init__(self, group, endpoint=None, *, rank=None, world_size=None, peer_map=None):
        self.group = group
        self.endpoint = endpoint
        self.rank = rank
        self.world_size = world_size
        self.peer_map = peer_map
        self._buffers = None
        self._sum = None
        self._step = 0

    def prepare(self, program, buffers=None, *, external_local=False, timeout_ms=10000):
        if isinstance(program, RankProgram):
            program = _runtime_program(
                _extension(), program, buffers or {}, external_local, self.peer_map, self.world_size
            )
        self.group.prepare(program, timeout_ms)
        self._buffers = buffers
        self._sum = None
        self._step = 0

    def execute(self, step=None, *, timeout_ms=10000):
        step = self._step if step is None else step
        self.group.execute(step, timeout_ms)
        self._step = step + 1

    def execute_async(self, step=None, *, timeout_ms=10000):
        step = self._step if step is None else step
        work = _torch_extension().execute_async(self.group, step, timeout_ms)
        work._buffers = self._buffers
        self._step = step + 1
        return work

    def export_ipc(self, peer_rank, seq, buffer):
        self.endpoint.export_ipc(
            self.group.peer_handle(peer_rank), self.group.group_id, seq, _view(_extension(), buffer)
        )

    def import_ipc(self, peer_rank, seq, *, timeout_ms=10000):
        return self.endpoint.import_ipc(self.group.peer_handle(peer_rank), self.group.group_id, seq, timeout_ms)

    def exchange_sum(self, tensor):
        """Use a dedicated representative group with one staged send and receive per peer."""
        import torch

        if self.rank is None or self.world_size is None or self.endpoint is None:
            raise ValueError("representative exchange requires rank, world_size and endpoint")
        if not 0 <= self.rank < self.world_size:
            raise ValueError("invalid representative rank")
        if self.world_size == 1:
            return
        key = (tuple(tensor.shape), tensor.dtype, tensor.device)
        if self._sum is None or self._sum[0] != key:
            native = _extension()
            program = native.RuntimeProgram()
            transfer = native.TransferProgram()
            chunk = self.endpoint.config.staging_slot_bytes
            size = tensor.numel() * tensor.element_size()
            source = torch.empty_like(tensor)
            ops, bindings, receives = [], {}, []
            for peer in range(self.world_size):
                if peer == self.rank:
                    continue
                recv = torch.empty_like(tensor)
                receives.append(recv)
                for src, dst in ((self.rank, peer), (peer, self.rank)):
                    op = native.StagedHopOp()
                    op.op_id = op.route_id = op.edge_id = src * self.world_size + dst
                    op.peer_rank = peer
                    op.total_bytes = size
                    op.chunk_bytes = chunk
                    op.chunk_count = (size + chunk - 1) // chunk
                    binding = native.OpBinding()
                    if src == self.rank:
                        binding.src = _view(native, source)
                    else:
                        binding.direction = native.Direction.RECEIVE
                        binding.dst = _view(native, recv)
                    ops.append(op)
                    bindings[op.op_id] = binding
            transfer.staged_hops = ops
            program.program = transfer
            program.bindings = bindings
            self.prepare(program, (source, receives))
            self._sum = key, source, receives
        _, source, receives = self._sum
        source.copy_(tensor)
        if tensor.device.type != "cpu":
            torch.get_device_module(tensor.device).synchronize(tensor.device)
        self.execute()
        for recv in receives:
            tensor.add_(recv)


def register_torch_backend(name="hetmesh"):
    from ..torch import register

    register(name)
