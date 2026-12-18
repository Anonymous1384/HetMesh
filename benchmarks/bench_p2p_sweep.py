"""Sweep one sender/receiver pair per rail. Rank i pairs with i + rails."""

from functools import partial

import numpy as np

from _common import host, launch, measure, parser, upload, view


def registered(group, rank, peer, buffers):
    """Bind one direct write per active direction and replay the program."""
    from hetmesh.contract import AdmissionPolicy, HopKind
    from hetmesh.runtime import BackendHetMesh, PrimitiveKind, RankOp, RankProgram

    ops = tuple(RankOp(i, PrimitiveKind.REGISTERED_WRITE, i, i, direction, peer, 0,
                       HopKind.FABRIC_RDMA, 0, i, data.bytes, data.bytes, 1)
                for i, (direction, data) in buffers.items())
    runner = BackendHetMesh(group)
    runner.prepare(RankProgram("sweep", rank, AdmissionPolicy.UNCONSTRAINED, None,
                               ops, (), tuple(buffers)), {i: v for i, (_, v) in buffers.items()})
    return runner.execute


def pattern(rank, size):
    return np.random.default_rng(rank).integers(256, size=size, dtype=np.uint8)


def sweep(a, rank, g, ep, cases):
    side = rank // a.rails
    other = (rank + a.rails) % (2 * a.rails)
    peer = other if a.loopback else 1 - side
    session = ep.open_session(g.peer_handle(peer), "sweep") if a.mode == "session" else None
    send = session.send if session else partial(g.send, peer)
    receive = session.irecv if session else partial(g.irecv, peer)
    results = []
    for size, duplex in cases:
        buffers = {}
        if duplex or side == 0:
            tx = view(upload(a, pattern(rank, size)))
            buffers[side] = ("send", tx)
        if duplex or side == 1:
            out = upload(a, np.zeros(size, np.uint8))
            rx = view(out)
            buffers[1 - side] = ("receive", rx)

        def transfer():
            pending = receive(rx) if duplex or side == 1 else None
            if duplex or side == 0:
                send(tx)
            if pending:
                pending.wait()

        run = transfer
        if a.mode == "registered":
            run = registered(g, rank if a.loopback else side, peer, buffers)
        results.append(measure(a, g, run))
        if duplex or side == 1:
            np.testing.assert_array_equal(host(out), pattern(other, size))
    if session:
        session.close()
    return results


def main():
    p = parser(__doc__)
    p.add_argument("--loopback", action="store_true", help="CPU self-test without PyTorch")
    p.add_argument("--mode", choices=("p2p", "session", "registered"), default="p2p")
    p.add_argument("--rails", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--sizes", nargs="+", type=int, help="message sizes in bytes per rail")
    a = p.parse_args()
    sizes = a.sizes or ([8192, 1 << 20] if a.loopback else [1 << i for i in range(13, 27)])
    if min(sizes) < 1:
        p.error("sizes must be positive")
    cases = [(n, duplex) for n in sizes for duplex in (False, True)]
    samples = launch(a, 2 * a.rails, lambda r, g, e, pg: sweep(a, r, g, e, cases))
    if samples is not None:
        for (size, duplex), times in zip(cases, samples):
            median, tail = np.percentile(times * 1000, [50, 99])
            gbps = 8 * size * a.rails * (1 + duplex) / (median * 1000)
            print(f"{a.mode} rails={a.rails} bytes={size} {'duplex' if duplex else 'uni'} "
                  f"P50={median:.2f} us P99={tail:.2f} us {gbps:.2f} Gbps verified")


if __name__ == "__main__":
    main()
