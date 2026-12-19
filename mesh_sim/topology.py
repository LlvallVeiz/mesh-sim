"""Node placement and neighbour topology on a 2-D field."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .pathloss import RadioConfig, delivery_probability, etx_cost


@dataclass(frozen=True)
class Node:
    node_id: int
    x_m: float
    y_m: float
    is_gateway: bool = False


@dataclass(frozen=True)
class Link:
    """A directed view of an undirected neighbour link (symmetric model)."""

    src: int
    dst: int
    distance_m: float
    rssi_dbm: float
    delivery_probability: float
    cost: float  # ETX-like, see pathloss.etx_cost


@dataclass
class Topology:
    """Nodes plus the neighbour graph induced by the radio model.

    ``dead`` holds node ids that have failed; they keep their positions but
    take part in no links.  The gateway is node 0 by construction.
    """

    nodes: list[Node]
    area_m: float
    radio: RadioConfig = field(default_factory=RadioConfig)
    dead: frozenset[int] = frozenset()
    gateway_id: int = 0
    _links_cache: list[Link] | None = field(
        default=None, init=False, repr=False, compare=False)
    _adjacency_cache: dict[int, list[Link]] | None = field(
        default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError("topology needs at least one node")
        ids = [n.node_id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("node ids must be unique")
        if self.gateway_id not in set(ids):
            raise ValueError("gateway_id must be one of the nodes")
        if self.gateway_id in self.dead:
            raise ValueError("the gateway cannot be dead")

    # -- placement ---------------------------------------------------------
    @classmethod
    def random(
        cls,
        node_count: int,
        area_m: float = 200.0,
        seed: int = 42,
        radio: RadioConfig | None = None,
    ) -> "Topology":
        """Seeded uniform placement; gateway (node 0) sits at field centre.

        Putting the gateway in the centre is the usual sink placement for a
        sensor field and avoids edge effects dominating the results.
        """
        if node_count < 1:
            raise ValueError("node_count must be >= 1")
        if area_m <= 0:
            raise ValueError("area_m must be positive")
        rng = np.random.default_rng(seed)
        positions = rng.uniform(0.0, area_m, size=(node_count, 2))
        positions[0] = (area_m / 2.0, area_m / 2.0)
        nodes = [
            Node(i, float(x), float(y), is_gateway=(i == 0))
            for i, (x, y) in enumerate(positions)
        ]
        return cls(nodes=nodes, area_m=area_m, radio=radio or RadioConfig())

    @classmethod
    def from_positions(
        cls,
        positions: list[tuple[float, float]],
        area_m: float = 200.0,
        radio: RadioConfig | None = None,
        gateway_id: int = 0,
    ) -> "Topology":
        """Build from explicit (x, y) positions — handy for tests/examples."""
        nodes = [
            Node(i, float(x), float(y), is_gateway=(i == gateway_id))
            for i, (x, y) in enumerate(positions)
        ]
        return cls(
            nodes=nodes, area_m=area_m, radio=radio or RadioConfig(),
            gateway_id=gateway_id,
        )

    # -- basic accessors ---------------------------------------------------
    @property
    def alive_ids(self) -> list[int]:
        return [n.node_id for n in self.nodes if n.node_id not in self.dead]

    def node(self, node_id: int) -> Node:
        for n in self.nodes:
            if n.node_id == node_id:
                return n
        raise KeyError(f"unknown node {node_id}")

    def distance_m(self, a: int, b: int) -> float:
        na, nb = self.node(a), self.node(b)
        return math.hypot(na.x_m - nb.x_m, na.y_m - nb.y_m)

    def with_dead(self, dead: set[int] | frozenset[int]) -> "Topology":
        """Return a copy with the given nodes failed (gateway excluded)."""
        dead = frozenset(dead) - {self.gateway_id}
        unknown = dead - {n.node_id for n in self.nodes}
        if unknown:
            raise ValueError(f"unknown node ids: {sorted(unknown)}")
        return Topology(
            nodes=list(self.nodes), area_m=self.area_m, radio=self.radio,
            dead=dead, gateway_id=self.gateway_id,
        )

    # -- graph -------------------------------------------------------------
    def links(self) -> list[Link]:
        """All undirected neighbour links among alive nodes (src < dst)."""
        if self._links_cache is not None:
            return self._links_cache
        alive = [n for n in self.nodes if n.node_id not in self.dead]
        result: list[Link] = []
        for i, a in enumerate(alive):
            for b in alive[i + 1:]:
                d = math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)
                rssi = self.radio.rssi_dbm(d)
                if rssi >= self.radio.rssi_threshold_dbm:
                    result.append(Link(
                        src=a.node_id, dst=b.node_id, distance_m=d,
                        rssi_dbm=rssi,
                        delivery_probability=delivery_probability(rssi),
                        cost=etx_cost(rssi),
                    ))
        self._links_cache = result
        return result

    def adjacency(self) -> dict[int, list[Link]]:
        """Adjacency list of directed Link views, keyed by every alive node."""
        if self._adjacency_cache is not None:
            return self._adjacency_cache
        adj: dict[int, list[Link]] = {nid: [] for nid in self.alive_ids}
        for link in self.links():
            adj[link.src].append(link)
            adj[link.dst].append(Link(
                src=link.dst, dst=link.src, distance_m=link.distance_m,
                rssi_dbm=link.rssi_dbm,
                delivery_probability=link.delivery_probability,
                cost=link.cost,
            ))
        for neighbours in adj.values():
            neighbours.sort(key=lambda l: l.dst)
        self._adjacency_cache = adj
        return adj

    def neighbours(self, node_id: int) -> list[int]:
        return [link.dst for link in self.adjacency().get(node_id, [])]

    def degree_stats(self) -> dict[str, float]:
        adj = self.adjacency()
        degrees = [len(v) for v in adj.values()]
        if not degrees:
            return {"min": 0, "mean": 0.0, "max": 0, "isolated": 0}
        return {
            "min": min(degrees),
            "mean": sum(degrees) / len(degrees),
            "max": max(degrees),
            "isolated": sum(1 for d in degrees if d == 0),
        }

    def connected_components(self) -> list[set[int]]:
        adj = self.adjacency()
        unseen = set(adj)
        components: list[set[int]] = []
        while unseen:
            start = min(unseen)
            stack, component = [start], set()
            while stack:
                current = stack.pop()
                if current in component:
                    continue
                component.add(current)
                stack.extend(l.dst for l in adj[current] if l.dst not in component)
            unseen -= component
            components.append(component)
        return sorted(components, key=lambda c: (-len(c), min(c)))

    def reachable_from_gateway(self) -> set[int]:
        for component in self.connected_components():
            if self.gateway_id in component:
                return component
        return set()  # pragma: no cover - gateway is always alive

    def disconnected_nodes(self) -> list[int]:
        """Alive non-gateway nodes with no path to the gateway."""
        reachable = self.reachable_from_gateway()
        return sorted(
            nid for nid in self.alive_ids
            if nid != self.gateway_id and nid not in reachable
        )
