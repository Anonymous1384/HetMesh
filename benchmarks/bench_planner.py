"""Time two-stage unicast BALP and bipartite edge coloring on one CPU."""

import argparse
from statistics import median
from time import perf_counter_ns

import numpy as np

from hetmesh.planner import (
    EdgeColorCache, PersistentUnicastSession, UnicastRailSpec,
    color_bipartite_edges, solve_unicast_rail_matrix,
)


def topology(g, beta):
    ports = tuple(range(g))
    rails = tuple(i % 8 for i in ports)
    nodes = tuple(str(i // 8) for i in ports)
    nic = (25e9,) * g
    relay = (75e9,) * g
    return UnicastRailSpec(
        ports, tuple(range(g, 2 * g)),
        tuple(f"tx{i}" for i in ports), tuple(f"rx{i}" for i in ports),
        ports, ports, rails, rails, nic, nic, relay, relay, beta, nodes, nodes,
    )


def timed(call, repetitions):
    samples = []
    for i in range(repetitions):
        start = perf_counter_ns()
        result = call(i)
        samples.append((perf_counter_ns() - start) / 1e6)
    return median(samples), result


def benchmark(g, repetitions, rng, peers):
    edges = [(i, g + j) for i in range(g) for j in range(g)]
    support = [(i, j) for i, j in edges if (j - i) % g < peers]
    volumes = rng.integers(10000, 100000, len(support))
    pairs = [(i, j, int(n)) for (i, j), n in zip(support, volumes)]
    for beta in (0.0, 0.25, 1.0):
        spec = topology(g, beta)
        cold, result = timed(lambda _: solve_unicast_rail_matrix(spec, pairs), repetitions)
        if not np.isclose(sum(result.flows.values()), volumes.sum()):
            raise RuntimeError("LP volume mismatch")
        print(f"G={g} beta={beta} demands={len(pairs)} cold_ms={cold:.3f}", flush=True)
        if beta == 0:
            session = PersistentUnicastSession(spec, pairs)
            session.solve(pairs)
            updates = [
                [(i, j, n * factor) for (i, j, n), factor in
                 zip(pairs, rng.uniform(0.95, 1.05, len(support)))]
                for _ in range(repetitions)
            ]
            warm, result = timed(lambda i: session.solve(updates[i]), repetitions)
            if not result.warm_start_used:
                raise RuntimeError("expected retained simplex bases")
            print(f"G={g} beta=0.0 warm_peers={min(peers, g)} warm_ms={warm:.3f}", flush=True)

    cache = EdgeColorCache()
    fresh, expected = timed(lambda _: color_bipartite_edges(edges), repetitions)
    color_bipartite_edges(edges, cache=cache)
    hit, actual = timed(lambda _: color_bipartite_edges(edges, cache=cache), repetitions)
    if actual != expected or actual[1] != g or cache.hits != repetitions:
        raise RuntimeError("coloring cache mismatch")
    print(f"G={g} coloring_ms={fresh:.3f} cache_hit_ms={hit:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="one sample at G=8")
    parser.add_argument("--iters", type=int, default=3, help="samples per median")
    parser.add_argument("--peers", type=int, default=8, help="destinations per source, capped at G")
    args = parser.parse_args()
    if min(args.peers, args.iters) < 1:
        parser.error("--iters and --peers must be positive")
    rng = np.random.default_rng(42)
    for g in ([8] if args.quick else [8, 32, 128]):
        benchmark(g, 1 if args.quick else args.iters, rng, args.peers)


if __name__ == "__main__":
    main()
