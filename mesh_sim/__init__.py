"""mesh-sim: a wireless mesh-network simulator built from scratch.

Log-distance path loss, RSSI neighbour discovery, ETX-cost Dijkstra routing
versus controlled flooding, node-failure resilience, and CC2420-based
energy accounting.  See README.md for the model and constants.
"""

from .energy import EnergyModel
from .pathloss import RadioConfig, delivery_probability, etx_cost
from .routing import Route, dijkstra, flood
from .simulation import SimConfig, SimResult, density_sweep, resilience, simulate
from .topology import Link, Node, Topology

__version__ = "1.0.0"

__all__ = [
    "EnergyModel", "Link", "Node", "RadioConfig", "Route", "SimConfig",
    "SimResult", "Topology", "delivery_probability", "density_sweep",
    "dijkstra", "etx_cost", "flood", "resilience", "simulate",
]
