"""Matplotlib plots: network topology and PDR versus density.

Uses the non-interactive Agg backend so plots can be saved on headless
machines/CI.  Functions return the saved path.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .simulation import density_sweep  # noqa: E402
from .topology import Topology  # noqa: E402


def plot_topology(topology: Topology, out_path: str) -> str:
    """Scatter nodes + neighbour links; gateway starred, dead nodes crossed."""
    fig, ax = plt.subplots(figsize=(7, 7))
    for link in topology.links():
        a, b = topology.node(link.src), topology.node(link.dst)
        ax.plot([a.x_m, b.x_m], [a.y_m, b.y_m], color="#9db8d2",
                linewidth=0.6, alpha=0.7, zorder=1)
    alive = [n for n in topology.nodes
             if n.node_id not in topology.dead and not n.is_gateway]
    dead = [n for n in topology.nodes if n.node_id in topology.dead]
    gateway = topology.node(topology.gateway_id)
    disconnected = set(topology.disconnected_nodes())
    connected = [n for n in alive if n.node_id not in disconnected]
    orphaned = [n for n in alive if n.node_id in disconnected]
    if connected:
        ax.scatter([n.x_m for n in connected], [n.y_m for n in connected],
                   s=42, color="#2563eb", label="node (connected)", zorder=3)
    if orphaned:
        ax.scatter([n.x_m for n in orphaned], [n.y_m for n in orphaned],
                   s=42, color="#dc2626", label="node (disconnected)", zorder=3)
    if dead:
        ax.scatter([n.x_m for n in dead], [n.y_m for n in dead], s=70,
                   marker="x", color="#111827", label="failed node", zorder=4)
    ax.scatter([gateway.x_m], [gateway.y_m], s=260, marker="*",
               color="#f59e0b", edgecolors="#111827", label="gateway", zorder=5)
    for n in topology.nodes:
        ax.annotate(str(n.node_id), (n.x_m, n.y_m), fontsize=6,
                    xytext=(2, 2), textcoords="offset points")
    ax.set_xlim(0, topology.area_m)
    ax.set_ylim(0, topology.area_m)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(
        f"Mesh topology: {len(topology.alive_ids)} alive nodes, "
        f"{len(topology.links())} links, range "
        f"{topology.radio.nominal_range_m():.0f} m"
    )
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pdr_vs_density(
    out_path: str,
    node_counts: list[int] | None = None,
    area_m: float = 200.0,
    seeds: list[int] | None = None,
) -> tuple[str, list[dict[str, float]]]:
    """PDR versus node count (fixed area), averaged over seeds."""
    counts = node_counts or [10, 20, 30, 40, 60, 80, 100, 140]
    rows = density_sweep(counts, area_m=area_m, seeds=seeds)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [r["nodes"] for r in rows]
    ax.plot(xs, [r["dijkstra_expected_pdr"] for r in rows], marker="o",
            label="Dijkstra/ETX expected PDR")
    ax.plot(xs, [r["flooding_pdr"] for r in rows], marker="s",
            label="Flooding PDR (reachability)")
    ax.set_xlabel(f"nodes in {area_m:.0f} m x {area_m:.0f} m field")
    ax.set_ylabel("packet delivery ratio")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("PDR vs node density (mean over seeds)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path, rows
