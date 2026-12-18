"""Whole-tensor hierarchical sum across independently reduced meshes."""

import numpy as np


def cross_mesh_all_reduce(
    tensor,
    *,
    mesh_id,
    mesh_representative,
    intra_all_reduce,
    intra_broadcast,
    inter_mesh_exchange_sum=None,
    inter_mesh_group=None,
):
    """Each hook updates its argument in place. Return the same tensor."""
    if mesh_id is None or not isinstance(mesh_representative, bool):
        raise ValueError("expected a mesh identity and boolean representative flag")
    if not tensor.shape or any(n <= 0 for n in tensor.shape):
        raise ValueError("expected a nonempty tensor shape")
    if inter_mesh_group is not None and inter_mesh_exchange_sum is not None:
        raise ValueError("choose one inter-mesh exchange")
    if mesh_representative:
        contiguous = tensor.flags.c_contiguous if isinstance(tensor, np.ndarray) else tensor.is_contiguous()
        if not contiguous:
            raise ValueError("representative tensor must be contiguous")
        if inter_mesh_group is None and not callable(inter_mesh_exchange_sum):
            raise ValueError("representative requires an inter-mesh sum")
    intra_all_reduce(tensor)
    if mesh_representative:
        if inter_mesh_group is not None:
            inter_mesh_group.exchange_sum(tensor)
        else:
            inter_mesh_exchange_sum(tensor)
    intra_broadcast(tensor)
    return tensor


def make_torch_cross_mesh_hooks(mesh_group, representative_rank, inter_mesh_comm):
    """Return hook keywords for cross_mesh_all_reduce using global source ranks."""
    import torch.distributed as dist

    def reduce(tensor):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=mesh_group)

    def broadcast(tensor):
        dist.broadcast(tensor, src=representative_rank, group=mesh_group)

    return dict(
        mesh_representative=dist.get_rank() == representative_rank,
        intra_all_reduce=reduce,
        intra_broadcast=broadcast,
        inter_mesh_group=None if callable(inter_mesh_comm) else inter_mesh_comm,
        inter_mesh_exchange_sum=inter_mesh_comm if callable(inter_mesh_comm) else None,
    )
