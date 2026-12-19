"""Packet-level simulation: PDR, hops, latency, overhead, resilience.

Traffic model: every alive non-gateway node sends ``packets_per_node``
packets to the gateway.  Two strategies are evaluated on the same topology:

* ``dijkstra`` — unicast along the ETX shortest path.  Each hop succeeds
  independently with the link delivery probability p(RSSI); a packet is
  delivered only if every hop succeeds (no retransmission modelled).
  The analytic expectation (product of p along the path, averaged over
  sources) is reported alongside the seeded Monte-Carlo result.
* ``flooding`` — graph-level flood with TTL + duplicate suppression
  (see routing.flood).  A packet counts as delivered when the gateway is
  reached; the cost is the number of transmissions/receptions.  Per-link
  loss is not applied to flooding, so its PDR is an upper bound — the
  interesting flooding number is the overhead, which is reported in full.

All randomness flows from explicit seeds, so runs are reproducible.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

import numpy as np

from .energy import EnergyModel
from .pathloss import RadioConfig
from .routing import dijkstra, flood
from .topology import Topology


@dataclass(frozen=True)
class SimConfig:
    node_count: int = 60
    area_m: float = 200.0
    seed: int = 42
    packets_per_node: int = 20
    ttl: int = 16
    radio: RadioConfig = field(default_factory=RadioConfig)
    energy: EnergyModel = field(default_factory=EnergyModel)

    def __post_init__(self) -> None:
        if self.node_count < 2:
            raise ValueError("node_count must be >= 2 (gateway + one node)")
        if self.packets_per_node < 1:
            raise ValueError("packets_per_node must be >= 1")
        if self.ttl < 1:
            raise ValueError("ttl must be >= 1")


@dataclass
class StrategyStats:
    strategy: str
    sent: int
    delivered: int
    expected_pdr: float          # analytic (dijkstra) / reachable fraction (flooding)
    mean_hops_delivered: float
    mean_latency_ms_delivered: float
    total_transmissions: int
    total_receptions: int
    total_energy_j: float

    @property
    def pdr(self) -> float:
        return self.delivered / self.sent if self.sent else 0.0

    @property
    def transmissions_per_delivered(self) -> float:
        return self.total_transmissions / self.delivered if self.delivered else float("inf")

    @property
    def energy_per_delivered_j(self) -> float:
        return self.total_energy_j / self.delivered if self.delivered else float("inf")


@dataclass
class SimResult:
    config: SimConfig
    topology: Topology
    dijkstra: StrategyStats
    flooding: StrategyStats
    disconnected: list[int]

    def stats(self, strategy: str) -> StrategyStats:
        if strategy == "dijkstra":
            return self.dijkstra
        if strategy == "flooding":
            return self.flooding
        raise ValueError(f"unknown strategy {strategy!r}")


def _simulate_dijkstra(topology: Topology, config: SimConfig, rng: np.random.Generator) -> StrategyStats:
    sources = [n for n in topology.alive_ids if n != topology.gateway_id]
    sent = delivered = 0
    hops_delivered: list[int] = []
    expected_sum = 0.0
    transmissions = receptions = 0
    energy_j = 0.0
    for source in sources:
        route = dijkstra(topology, source, topology.gateway_id)
        expected_sum += route.expected_delivery_probability
        for _ in range(config.packets_per_node):
            sent += 1
            if not route.reachable:
                continue
            # Walk hop by hop; stop (and stop spending) at the failed hop.
            survived = True
            for link in route.links:
                transmissions += 1
                receptions += 1
                energy_j += config.energy.tx_energy_j + config.energy.rx_energy_j
                if rng.random() >= link.delivery_probability:
                    survived = False
                    break
            if survived:
                delivered += 1
                hops_delivered.append(route.hops)
    mean_hops = statistics.fmean(hops_delivered) if hops_delivered else 0.0
    return StrategyStats(
        strategy="dijkstra",
        sent=sent,
        delivered=delivered,
        expected_pdr=(expected_sum / len(sources)) if sources else 0.0,
        mean_hops_delivered=mean_hops,
        mean_latency_ms_delivered=mean_hops * config.energy.hop_latency_s * 1000.0,
        total_transmissions=transmissions,
        total_receptions=receptions,
        total_energy_j=energy_j,
    )


def _simulate_flooding(topology: Topology, config: SimConfig) -> StrategyStats:
    sources = [n for n in topology.alive_ids if n != topology.gateway_id]
    sent = delivered = 0
    hops_delivered: list[int] = []
    transmissions = receptions = 0
    energy_j = 0.0
    reachable_sources = 0
    for source in sources:
        result = flood(topology, source, topology.gateway_id, ttl=config.ttl)
        if result.delivered:
            reachable_sources += 1
        # Identical flood per packet from the same source (deterministic
        # graph model), so scale the single-flood accounting.
        sent += config.packets_per_node
        if result.delivered:
            delivered += config.packets_per_node
            hops_delivered.extend(
                [result.hops_to_destination] * config.packets_per_node  # type: ignore[list-item]
            )
        transmissions += result.transmissions * config.packets_per_node
        receptions += result.receptions * config.packets_per_node
        energy_j += config.energy.flood_energy_j(
            result.transmissions, result.receptions
        ) * config.packets_per_node
    mean_hops = statistics.fmean(hops_delivered) if hops_delivered else 0.0
    return StrategyStats(
        strategy="flooding",
        sent=sent,
        delivered=delivered,
        expected_pdr=(reachable_sources / len(sources)) if sources else 0.0,
        mean_hops_delivered=mean_hops,
        mean_latency_ms_delivered=mean_hops * config.energy.hop_latency_s * 1000.0,
        total_transmissions=transmissions,
        total_receptions=receptions,
        total_energy_j=energy_j,
    )


def simulate(config: SimConfig, topology: Topology | None = None) -> SimResult:
    """Run both strategies.  Builds the topology from config if not given."""
    topo = topology or Topology.random(
        config.node_count, config.area_m, config.seed, config.radio
    )
    # Packet-loss draws use a stream derived from, but distinct from, the
    # placement seed so placement and loss are not correlated.
    rng = np.random.default_rng(config.seed + 1_000_003)
    return SimResult(
        config=config,
        topology=topo,
        dijkstra=_simulate_dijkstra(topo, config, rng),
        flooding=_simulate_flooding(topo, config),
        disconnected=topo.disconnected_nodes(),
    )


@dataclass
class ResilienceResult:
    killed: list[int]
    before: SimResult
    after: SimResult

    @property
    def pdr_before(self) -> float:
        return self.before.dijkstra.pdr

    @property
    def pdr_after(self) -> float:
        return self.after.dijkstra.pdr

    @property
    def newly_disconnected(self) -> list[int]:
        return sorted(set(self.after.disconnected) - set(self.before.disconnected))


def resilience(config: SimConfig, kill_count: int, kill_seed: int | None = None) -> ResilienceResult:
    """Kill ``kill_count`` random non-gateway nodes (seeded) and re-route.

    Routes are recomputed from scratch on the damaged topology, which models
    a routing protocol that has reconverged after the failures.
    """
    topo = Topology.random(config.node_count, config.area_m, config.seed, config.radio)
    candidates = [n for n in topo.alive_ids if n != topo.gateway_id]
    if kill_count < 0 or kill_count > len(candidates):
        raise ValueError(f"kill_count must be in [0, {len(candidates)}]")
    rng = np.random.default_rng(config.seed + 77 if kill_seed is None else kill_seed)
    killed = sorted(rng.choice(candidates, size=kill_count, replace=False).tolist()) \
        if kill_count else []
    before = simulate(config, topology=topo)
    after = simulate(config, topology=topo.with_dead(set(killed)))
    return ResilienceResult(killed=[int(k) for k in killed], before=before, after=after)


def density_sweep(
    node_counts: list[int],
    area_m: float = 200.0,
    seeds: list[int] | None = None,
    packets_per_node: int = 10,
    radio: RadioConfig | None = None,
) -> list[dict[str, float]]:
    """Mean PDR (both strategies) versus node count, averaged over seeds."""
    seeds = seeds if seeds is not None else [1, 2, 3, 4, 5]
    rows: list[dict[str, float]] = []
    for count in node_counts:
        dijkstra_pdrs, flooding_pdrs, degrees = [], [], []
        for seed in seeds:
            config = SimConfig(
                node_count=count, area_m=area_m, seed=seed,
                packets_per_node=packets_per_node,
                radio=radio or RadioConfig(),
            )
            result = simulate(config)
            dijkstra_pdrs.append(result.dijkstra.expected_pdr)
            flooding_pdrs.append(result.flooding.pdr)
            degrees.append(result.topology.degree_stats()["mean"])
        rows.append({
            "nodes": float(count),
            "density_per_10k_m2": count / (area_m * area_m) * 10_000.0,
            "mean_degree": statistics.fmean(degrees),
            "dijkstra_expected_pdr": statistics.fmean(dijkstra_pdrs),
            "flooding_pdr": statistics.fmean(flooding_pdrs),
        })
    return rows
