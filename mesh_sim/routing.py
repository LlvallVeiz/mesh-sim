"""Routing: Dijkstra shortest path on ETX cost, and controlled flooding."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from .topology import Link, Topology


@dataclass(frozen=True)
class Route:
    source: int
    destination: int
    path: list[int]          # empty when unreachable
    links: list[Link]        # one per hop, in order
    total_cost: float        # sum of ETX costs; inf when unreachable

    @property
    def reachable(self) -> bool:
        return bool(self.path)

    @property
    def hops(self) -> int:
        return len(self.links)

    @property
    def expected_delivery_probability(self) -> float:
        """Product of per-hop delivery probabilities along the path.

        This is the probability that one end-to-end attempt (no per-hop
        retransmission) survives every hop, assuming independent hops.
        """
        p = 1.0
        for link in self.links:
            p *= link.delivery_probability
        return p if self.reachable else 0.0


def dijkstra(topology: Topology, source: int, destination: int) -> Route:
    """Shortest path by summed ETX link cost (classic Dijkstra + heap)."""
    adj = topology.adjacency()
    if source not in adj or destination not in adj:
        return Route(source, destination, [], [], math.inf)
    if source == destination:
        return Route(source, destination, [source], [], 0.0)

    dist: dict[int, float] = {source: 0.0}
    prev: dict[int, Link] = {}
    heap: list[tuple[float, int]] = [(0.0, source)]
    visited: set[int] = set()
    while heap:
        cost, node = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)
        if node == destination:
            break
        for link in adj[node]:
            new_cost = cost + link.cost
            if new_cost < dist.get(link.dst, math.inf):
                dist[link.dst] = new_cost
                prev[link.dst] = link
                heapq.heappush(heap, (new_cost, link.dst))

    if destination not in dist:
        return Route(source, destination, [], [], math.inf)

    links: list[Link] = []
    node = destination
    while node != source:
        link = prev[node]
        links.append(link)
        node = link.src
    links.reverse()
    path = [source] + [link.dst for link in links]
    return Route(source, destination, path, links, dist[destination])


@dataclass(frozen=True)
class FloodResult:
    source: int
    destination: int
    reached: set[int]        # nodes that received at least one copy
    transmissions: int       # total radio transmissions (forwards + source)
    receptions: int          # total copies received, duplicates included
    duplicates_suppressed: int
    hops_to_destination: int | None  # depth of first arrival, None if unreached
    depth: dict[int, int]    # first-arrival hop depth per reached node

    @property
    def delivered(self) -> bool:
        return self.hops_to_destination is not None


def flood(
    topology: Topology,
    source: int,
    destination: int,
    ttl: int = 16,
) -> FloodResult:
    """Deterministic flooding with TTL and duplicate suppression.

    Rules: the source transmits once.  A node that receives a copy for the
    first time re-broadcasts it exactly once, provided the copy's remaining
    TTL is > 0; later copies are counted as suppressed duplicates and never
    re-forwarded.  The destination records the packet but does not forward
    it (it is the sink).  Every neighbour of a transmitting node receives a
    copy (broadcast medium, links already filtered by RSSI threshold).

    This is the graph-level idealisation used for the overhead comparison;
    per-link loss is applied in the packet simulation layer, not here.
    """
    if ttl < 0:
        raise ValueError("ttl must be >= 0")
    adj = topology.adjacency()
    if source not in adj:
        return FloodResult(source, destination, set(), 0, 0, 0, None, {})
    if source == destination:
        return FloodResult(source, destination, {source}, 0, 0, 0, 0, {source: 0})

    depth: dict[int, int] = {source: 0}
    # Queue of (node, remaining_ttl) that still have to transmit.
    queue: list[tuple[int, int]] = [(source, ttl)]
    transmissions = 0
    receptions = 0
    duplicates = 0
    while queue:
        node, remaining = queue.pop(0)
        if remaining <= 0 and node != source:
            continue
        if node == destination:
            continue
        transmissions += 1
        for link in adj[node]:
            receptions += 1
            if link.dst in depth:
                duplicates += 1
                continue
            depth[link.dst] = depth[node] + 1
            if remaining - 1 > 0 or link.dst == destination:
                queue.append((link.dst, remaining - 1))
    return FloodResult(
        source=source,
        destination=destination,
        reached=set(depth),
        transmissions=transmissions,
        receptions=receptions,
        duplicates_suppressed=duplicates,
        hops_to_destination=depth.get(destination),
        depth=dict(depth),
    )
