"""Command-line interface: simulate / route / resilience / plot.

Examples
--------
    python -m mesh_sim simulate --nodes 60 --seed 42
    python -m mesh_sim route --source 5 --nodes 60 --seed 42
    python -m mesh_sim resilience --kill 10 --nodes 60 --seed 42
    python -m mesh_sim plot --kind topology --out topology.png
    python -m mesh_sim plot --kind density --out pdr.png
"""

from __future__ import annotations

import argparse
import sys

from .energy import EnergyModel
from .pathloss import RadioConfig
from .routing import dijkstra, flood
from .simulation import SimConfig, StrategyStats, resilience, simulate
from .topology import Topology


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--nodes", type=int, default=60, help="node count incl. gateway (default 60)")
    parser.add_argument("--area", type=float, default=200.0, help="square field side in metres (default 200)")
    parser.add_argument("--seed", type=int, default=42, help="placement/loss seed (default 42)")
    parser.add_argument("--tx-power", type=float, default=0.0, help="TX power in dBm (default 0)")
    parser.add_argument("--path-loss-exponent", type=float, default=2.7,
                        help="log-distance exponent n (default 2.7)")
    parser.add_argument("--rssi-threshold", type=float, default=-85.0,
                        help="neighbour RSSI threshold in dBm (default -85)")
    parser.add_argument("--packet-bytes", type=int, default=64, help="packet size in bytes (default 64)")


def _config(args: argparse.Namespace) -> SimConfig:
    return SimConfig(
        node_count=args.nodes,
        area_m=args.area,
        seed=args.seed,
        packets_per_node=getattr(args, "packets", 20),
        ttl=getattr(args, "ttl", 16),
        radio=RadioConfig(
            tx_power_dbm=args.tx_power,
            path_loss_exponent=args.path_loss_exponent,
            rssi_threshold_dbm=args.rssi_threshold,
        ),
        energy=EnergyModel(packet_bytes=args.packet_bytes),
    )


def _print_stats(stats: StrategyStats) -> None:
    print(f"[{stats.strategy}]")
    print(f"  sent={stats.sent} delivered={stats.delivered} "
          f"PDR={stats.pdr:.3f} expected_PDR={stats.expected_pdr:.3f}")
    print(f"  mean hops (delivered)   : {stats.mean_hops_delivered:.2f}")
    print(f"  mean latency (delivered): {stats.mean_latency_ms_delivered:.2f} ms")
    print(f"  transmissions           : {stats.total_transmissions} "
          f"({stats.transmissions_per_delivered:.2f} per delivered packet)")
    print(f"  receptions              : {stats.total_receptions}")
    print(f"  total radio energy      : {stats.total_energy_j * 1000:.2f} mJ "
          f"({stats.energy_per_delivered_j * 1e6:.1f} uJ per delivered packet)")


def _topology_header(topo: Topology) -> None:
    degree = topo.degree_stats()
    print(f"topology: {len(topo.alive_ids)} alive nodes "
          f"({len(topo.dead)} dead), {len(topo.links())} links, "
          f"nominal range {topo.radio.nominal_range_m():.1f} m, "
          f"degree min/mean/max = {degree['min']}/{degree['mean']:.1f}/{degree['max']}, "
          f"disconnected = {topo.disconnected_nodes()}")


def cmd_simulate(args: argparse.Namespace) -> int:
    config = _config(args)
    result = simulate(config)
    _topology_header(result.topology)
    print(f"traffic: {config.packets_per_node} packets/node to gateway, "
          f"{config.energy.packet_bytes} B packets, seed {config.seed}")
    if args.strategy in ("both", "dijkstra"):
        _print_stats(result.dijkstra)
    if args.strategy in ("both", "flooding"):
        _print_stats(result.flooding)
    return 0


def cmd_route(args: argparse.Namespace) -> int:
    config = _config(args)
    topo = Topology.random(config.node_count, config.area_m, config.seed, config.radio)
    _topology_header(topo)
    route = dijkstra(topo, args.source, topo.gateway_id)
    if not route.reachable:
        print(f"node {args.source} -> gateway {topo.gateway_id}: NO ROUTE "
              f"(disconnected)")
        return 0
    print(f"node {args.source} -> gateway {topo.gateway_id}: "
          f"{' -> '.join(str(n) for n in route.path)}")
    for link in route.links:
        print(f"  {link.src:>3} -> {link.dst:<3} {link.distance_m:6.1f} m  "
              f"RSSI {link.rssi_dbm:6.1f} dBm  p={link.delivery_probability:.3f}  "
              f"ETX={link.cost:.3f}")
    print(f"  hops={route.hops} total ETX cost={route.total_cost:.3f} "
          f"expected delivery p={route.expected_delivery_probability:.3f}")
    print(f"  latency={config.energy.route_latency_s(route.hops) * 1000:.2f} ms  "
          f"energy={config.energy.route_energy_j(route.hops) * 1e6:.1f} uJ")
    flood_result = flood(topo, args.source, topo.gateway_id, ttl=args.ttl)
    print(f"  flooding comparison: delivered={flood_result.delivered} "
          f"transmissions={flood_result.transmissions} "
          f"receptions={flood_result.receptions} "
          f"duplicates suppressed={flood_result.duplicates_suppressed} "
          f"hops={flood_result.hops_to_destination}")
    return 0


def cmd_resilience(args: argparse.Namespace) -> int:
    config = _config(args)
    result = resilience(config, kill_count=args.kill, kill_seed=args.kill_seed)
    print(f"killed {len(result.killed)} nodes: {result.killed}")
    print("before failure:")
    _topology_header(result.before.topology)
    _print_stats(result.before.dijkstra)
    print("after failure (routes recomputed):")
    _topology_header(result.after.topology)
    _print_stats(result.after.dijkstra)
    _print_stats(result.after.flooding)
    print(f"PDR (dijkstra) {result.pdr_before:.3f} -> {result.pdr_after:.3f}; "
          f"newly disconnected: {result.newly_disconnected}")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    # Imported lazily so simulate/route/resilience never need matplotlib.
    from . import plotting

    config = _config(args)
    if args.kind == "topology":
        topo = Topology.random(config.node_count, config.area_m, config.seed, config.radio)
        if args.kill:
            result = resilience(config, kill_count=args.kill, kill_seed=args.kill_seed)
            topo = result.after.topology
        path = plotting.plot_topology(topo, args.out)
        print(f"wrote {path}")
    else:
        counts = [int(c) for c in args.counts.split(",") if c.strip()]
        path, rows = plotting.plot_pdr_vs_density(
            args.out, node_counts=counts, area_m=args.area)
        for row in rows:
            print(f"nodes={row['nodes']:.0f} mean_degree={row['mean_degree']:.1f} "
                  f"dijkstra_expected_PDR={row['dijkstra_expected_pdr']:.3f} "
                  f"flooding_PDR={row['flooding_pdr']:.3f}")
        print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mesh-sim",
        description="Wireless mesh-network simulator (log-distance path loss, "
                    "ETX/Dijkstra vs flooding, failure resilience, energy).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="run traffic to the gateway, both strategies")
    _add_common(p)
    p.add_argument("--packets", type=int, default=20, help="packets per node (default 20)")
    p.add_argument("--ttl", type=int, default=16, help="flooding TTL (default 16)")
    p.add_argument("--strategy", choices=["both", "dijkstra", "flooding"], default="both")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("route", help="show the ETX route from one node to the gateway")
    _add_common(p)
    p.add_argument("--source", type=int, default=1, help="source node id (default 1)")
    p.add_argument("--ttl", type=int, default=16, help="flooding TTL (default 16)")
    p.set_defaults(func=cmd_route)

    p = sub.add_parser("resilience", help="kill k random nodes and compare PDR")
    _add_common(p)
    p.add_argument("--packets", type=int, default=20, help="packets per node (default 20)")
    p.add_argument("--ttl", type=int, default=16, help="flooding TTL (default 16)")
    p.add_argument("--kill", type=int, default=10, help="nodes to kill (default 10)")
    p.add_argument("--kill-seed", type=int, default=None, help="seed for choosing victims")
    p.set_defaults(func=cmd_resilience)

    p = sub.add_parser("plot", help="save a topology or PDR-vs-density PNG")
    _add_common(p)
    p.add_argument("--kind", choices=["topology", "density"], default="topology")
    p.add_argument("--out", default="topology.png", help="output PNG path")
    p.add_argument("--kill", type=int, default=0, help="topology plot: kill k nodes first")
    p.add_argument("--kill-seed", type=int, default=None)
    p.add_argument("--counts", default="10,20,30,40,60,80,100,140",
                   help="density plot: comma-separated node counts")
    p.set_defaults(func=cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
