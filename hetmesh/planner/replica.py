"""Enumerate transfer trees rooted at any complete source replica."""

from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import replace
from itertools import product

from ..contract import (
    AllocationClass,
    DeliveryScope,
    DeliveryTree,
    HopKind,
    LogicalDemand,
    Visibility,
)
from .resources import Column, ResourceModel


def _groups(ranks, key):
    grouped = defaultdict(list)
    for rank in ranks:
        grouped[key(rank)].append(rank)
    return tuple(tuple(grouped[k]) for k in sorted(grouped))


def _span(seed, targets, outgoing, allowed, domain=None, entries=()):
    """Build a shortest-path tree, pruning branches without requested leaves.

    On a node, a cross-domain edge opens a new domain. Subsequent visits
    must use intra-domain links so that each domain gets one seed.
    """
    queue = deque([seed])
    parents = {seed: None}
    remaining = set(targets) - {seed}
    while queue and remaining:
        rank = queue.popleft()
        for hop in outgoing[rank]:
            peer = hop.dst_gpu
            if peer in parents or not allowed(peer):
                continue
            kind = HopKind.LOCAL_FANOUT
            if domain and domain(rank) != domain(peer):
                if peer not in entries:
                    continue
                kind = HopKind.LOCAL_RELAY
            parents[peer] = replace(hop, kind=kind)
            queue.append(peer)
            remaining.discard(peer)
    if remaining:
        return None
    needed = set(targets)
    for rank, hop in reversed(parents.items()):
        if rank in needed and hop:
            needed.add(hop.src_gpu)
    return tuple(h for rank, h in parents.items() if rank in needed and h)


def enumerate_trees(
    demand: LogicalDemand,
    model: ResourceModel,
    *,
    scopes: tuple[DeliveryScope, ...] = (
        DeliveryScope.FLAT,
        DeliveryScope.PER_DOMAIN,
        DeliveryScope.PER_NODE,
        DeliveryScope.PER_MESH,
    ),
    allow_source_relay: bool = True,
    allow_dest_relay: bool = True,
) -> tuple[DeliveryTree, ...]:
    """All transfer hops follow root conversion, so their byte ratio is one."""
    topology = model.topology
    gpus = {g.gpu_id: g for g in topology.gpus}
    targets = tuple(sorted(demand.targets))
    if not set(demand.sources + targets) <= gpus.keys():
        raise ValueError("unknown GPU in demand")
    outgoing = {
        rank: sorted(model.legal_local_hops(rank), key=lambda h: (h.dst_gpu, h.local_engine))
        for rank in sorted(gpus)
    }
    incoming = defaultdict(list)
    for hops in outgoing.values():
        for hop in hops:
            incoming[hop.dst_gpu].append(hop)

    def domain(rank):
        return gpus[rank].domain_id

    def node(rank):
        return gpus[rank].node_id

    def node_spans(seed, group):
        # A directed domain may have just one viable seed. Try each entry
        # before running BFS, instead of committing to the first cross edge.
        other_domains = sorted({domain(rank) for rank in group} - {domain(seed)})
        candidates = [
            [
                rank
                for rank in sorted(gpus)
                if node(rank) == node(seed)
                and domain(rank) == target_domain
                and any(
                    domain(h.src_gpu) != target_domain and node(h.src_gpu) == node(seed)
                    for h in incoming[rank]
                )
            ]
            for target_domain in other_domains
        ]
        for entries in product(*candidates):
            yield _span(
                seed, group, outgoing, lambda peer: node(peer) == node(seed), domain, entries
            )

    def ingress(egress, seed, scope):
        if seed == egress:
            yield ()
            return
        fabric = model.legal_fabric_hop(egress, seed)
        if fabric:
            yield (fabric,)
        if not allow_dest_relay:
            return
        visibility = gpus[seed].capability.visibility_for(AllocationClass.APP_TENSOR)
        host_seed = scope is DeliveryScope.PER_DOMAIN and visibility.receive is Visibility.HOST_ONLY
        if scope is not DeliveryScope.FLAT and not host_seed:
            return
        for local in incoming[seed]:
            relay = local.src_gpu
            # A different target has its own incoming branch.
            if relay == egress or relay in targets or (host_seed and node(relay) != node(seed)):
                continue
            fabric = model.legal_fabric_hop(egress, relay)
            if fabric:
                yield (fabric, local)

    def branches(egress, group, scope):
        for seed in group:
            prefixes = tuple(ingress(egress, seed, scope))
            if not prefixes:
                continue
            if scope is DeliveryScope.FLAT:
                yield from prefixes
            elif scope is DeliveryScope.PER_NODE:
                for tail in node_spans(seed, group):
                    if tail is not None:
                        yield prefixes[0] + tail
            else:

                def allowed(peer):
                    return scope is DeliveryScope.PER_MESH or domain(peer) == domain(seed)

                tail = _span(seed, group, outgoing, allowed)
                if tail is not None:
                    for prefix in prefixes:
                        yield prefix + tail

    trees = {}
    for root in sorted(demand.sources):
        egresses = [(root, ())]
        if allow_source_relay:
            egresses.extend((hop.dst_gpu, (hop,)) for hop in outgoing[root])
        for egress, prefix in egresses:
            for scope in scopes:
                if scope is DeliveryScope.FLAT:
                    groups = tuple((t,) for t in targets)
                elif scope is DeliveryScope.PER_DOMAIN:
                    groups = _groups(targets, domain)
                elif scope is DeliveryScope.PER_NODE:
                    groups = _groups(targets, node)
                elif scope is DeliveryScope.PER_MESH:
                    groups = (targets,)
                else:
                    raise ValueError(f"unknown delivery scope {scope}")
                for parts in product(*(branches(egress, group, scope) for group in groups)):
                    hops = prefix + tuple(hop for part in parts for hop in part)
                    reached = {root, *(hop.dst_gpu for hop in hops)}
                    if len(reached) == len(hops) + 1:
                        trees.setdefault(hops, DeliveryTree(scope, root, hops, targets))
    return tuple(trees.values())


def build_candidate_columns(
    demands: Sequence[LogicalDemand], model: ResourceModel, **kwargs
) -> tuple[Column, ...]:
    return tuple(
        model.column(demand, tree)
        for demand in demands
        for tree in enumerate_trees(demand, model, **kwargs)
    )
