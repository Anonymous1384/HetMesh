"""Explicit local forwarding policies for delivery-tree edges."""

from abc import ABC, abstractmethod
from contextlib import nullcontext
from itertools import count


class LocalForwarder(ABC):
    @abstractmethod
    def forward_fanout(self, root_rank, target_ranks, buffer, *, stream=None):
        """Broadcast a complete route buffer to all local readers."""

    @abstractmethod
    def relay(self, src_rank, dst_rank, src_buffer, dst_buffer, *, stream=None):
        """Move a route to its selected egress or ingress."""


class NativeCollectiveForwarder(LocalForwarder):
    """Use global ranks and cache participating native subgroups."""

    def __init__(self, backend=None):
        self.backend = backend
        self._groups = {}

    def _group(self, ranks):
        import torch.distributed as dist

        key = tuple(sorted(ranks))
        if key not in self._groups:
            self._groups[key] = dist.new_group(
                ranks=list(key), backend=self.backend, use_local_synchronization=True
            )
        return self._groups[key]

    @staticmethod
    def _scope(stream):
        if stream is None:
            return nullcontext()
        import torch

        return torch.get_device_module(stream.device).stream(stream)

    def forward_fanout(self, root_rank, target_ranks, buffer, *, stream=None):
        import torch.distributed as dist

        group = self._group((root_rank, *target_ranks))
        with self._scope(stream):
            dist.broadcast(buffer, src=root_rank, group=group)

    def prepare_exchange(self, peer, sends, receives):
        """Prepare reciprocal transfers on one native subgroup in peer FIFO order."""
        import torch.distributed as dist

        group = self._group((dist.get_rank(), peer))
        ops = [dist.P2POp(dist.isend, buf, peer, group) for buf in sends]
        ops.extend(dist.P2POp(dist.irecv, buf, peer, group) for buf in receives)

        def execute():
            for work in dist.batch_isend_irecv(ops):
                work.wait()

        return execute

    def relay(self, src_rank, dst_rank, src_buffer, dst_buffer, *, stream=None):
        import torch.distributed as dist

        group = self._group((src_rank, dst_rank))
        with self._scope(stream):
            if dist.get_rank() == src_rank:
                dist.send(src_buffer, dst=dst_rank, group=group)
            elif dist.get_rank() == dst_rank:
                dist.recv(dst_buffer, src=src_rank, group=group)


class IpcForwarder(LocalForwarder):
    """Pull exported device storage on the destination's native stream.

    The owner retains the exported allocation until the participating ranks
    synchronize. Sequence numbers are independent for each directed peer pair.
    """

    def __init__(self, backend, rank, *, stream=None, synchronize=None):
        self.backend = backend
        self.rank = rank
        self.stream = stream
        self.synchronize = synchronize
        self._sequences = {}

    def relay(self, src_rank, dst_rank, src_buffer, dst_buffer, *, stream=None):
        if self.rank not in (src_rank, dst_rank):
            return
        seq = next(self._sequences.setdefault((src_rank, dst_rank), count()))
        if self.rank == src_rank:
            self.backend.export_ipc(dst_rank, seq, src_buffer)
        else:
            from .. import _hetmesh_native as native

            handle = self.stream if stream is None else stream
            if not handle:
                raise ValueError("IPC forwarding requires a nonzero native stream handle")
            src = self.backend.import_ipc(src_rank, seq)
            dst = native.tensor_buffer_view(dst_buffer)
            if src.bytes != dst.bytes:
                raise ValueError("IPC buffer sizes differ")
            ipc = self.backend.endpoint.ipc()
            event = ipc.copy_d2d_async(dst, src, dst.bytes, handle)
            try:
                ipc.wait_event(event)
            finally:
                ipc.destroy_event(event)
        if self.synchronize is not None:
            self.synchronize(src_rank, dst_rank)

    def forward_fanout(self, root_rank, target_ranks, buffer, *, stream=None):
        for target in target_ranks:
            self.relay(root_rank, target, buffer, buffer, stream=stream)
