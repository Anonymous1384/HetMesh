"""Each mesh contributes exactly one complete tensor to the representative sum."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from hetmesh.runtime import cross_mesh_all_reduce


@pytest.mark.parametrize("sizes", [(8, 32), (2, 3, 5)])
def test_asymmetric_whole_tensor_exchange(sizes):
    arrays = [
        [np.full((3, 5), 100 * mesh + i + 1, np.float32) for i in range(size)] for mesh, size in enumerate(sizes)
    ]
    expected = sum(x.copy() for group in arrays for x in group)
    calls = []
    representatives = Barrier(len(sizes))
    snapshots = {}
    reduced = [Barrier(size) for size in sizes]
    broadcast = [Barrier(size) for size in sizes]

    def worker(mesh, i):
        tensor = arrays[mesh][i]

        def intra(value):
            if i == 0:
                value[:] = sum(arrays[mesh])
            reduced[mesh].wait(5)

        def exchange(value):
            assert i == 0 and value is tensor and value.shape == (3, 5)
            calls.append(mesh)
            snapshots[mesh] = value.copy()
            representatives.wait(5)
            value[:] = sum(snapshots.values())

        def distribute(value):
            broadcast[mesh].wait(5)
            value[:] = arrays[mesh][0]

        assert (
            cross_mesh_all_reduce(
                tensor,
                mesh_id=mesh,
                mesh_representative=i == 0,
                intra_all_reduce=intra,
                inter_mesh_exchange_sum=exchange,
                intra_broadcast=distribute,
            )
            is tensor
        )

    with ThreadPoolExecutor(max_workers=sum(sizes)) as pool:
        futures = [pool.submit(worker, m, i) for m, size in enumerate(sizes) for i in range(size)]
        for future in futures:
            future.result()
    assert sorted(calls) == list(range(len(sizes)))
    for group in arrays:
        for tensor in group:
            np.testing.assert_array_equal(tensor, expected)


def test_non_representative_skips_exchange():
    events = []
    cross_mesh_all_reduce(
        np.ones(8),
        mesh_id="a",
        mesh_representative=False,
        intra_all_reduce=lambda _: events.append("reduce"),
        intra_broadcast=lambda _: events.append("broadcast"),
    )
    assert events == ["reduce", "broadcast"]


@pytest.mark.parametrize("invalid", [np.zeros((3, 0)), np.zeros(()), np.zeros((2, 3)).T])
def test_invalid_representative_storage_fails_before_mutation(invalid):
    with pytest.raises(ValueError):
        cross_mesh_all_reduce(
            invalid,
            mesh_id="a",
            mesh_representative=True,
            intra_all_reduce=pytest.fail,
            intra_broadcast=pytest.fail,
            inter_mesh_exchange_sum=pytest.fail,
        )


@pytest.mark.rdma
def test_rdma_marker_and_group_hook(request):
    assert request.node.get_closest_marker("rdma")

    class Group:
        def exchange_sum(self, tensor):
            tensor += 4

    x = np.ones(4)
    cross_mesh_all_reduce(
        x,
        mesh_id=1,
        mesh_representative=True,
        intra_all_reduce=lambda v: v.__imul__(3),
        inter_mesh_group=Group(),
        intra_broadcast=lambda _: None,
    )
    np.testing.assert_array_equal(x, np.full(4, 7))
