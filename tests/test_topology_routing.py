import itertools
import math
import unittest

from mesh_sim.routing import dijkstra, flood
from mesh_sim.topology import Topology


def line_topology(count=5, spacing=30.0):
    """Nodes in a line 30 m apart; range ~46 m so only adjacent nodes link.

    Gateway is node 0 at one end.
    """
    return Topology.from_positions(
        [(i * spacing, 0.0) for i in range(count)], area_m=300.0)


class TestTopology(unittest.TestCase):
    def test_gateway_at_centre_and_seeded_placement(self):
        topo = Topology.random(50, area_m=200.0, seed=7)
        gateway = topo.node(0)
        self.assertEqual((gateway.x_m, gateway.y_m), (100.0, 100.0))
        self.assertTrue(gateway.is_gateway)
        again = Topology.random(50, area_m=200.0, seed=7)
        self.assertEqual(
            [(n.x_m, n.y_m) for n in topo.nodes],
            [(n.x_m, n.y_m) for n in again.nodes])
        other = Topology.random(50, area_m=200.0, seed=8)
        self.assertNotEqual(
            [(n.x_m, n.y_m) for n in topo.nodes],
            [(n.x_m, n.y_m) for n in other.nodes])

    def test_positions_within_area(self):
        topo = Topology.random(100, area_m=150.0, seed=3)
        for node in topo.nodes:
            self.assertTrue(0.0 <= node.x_m <= 150.0)
            self.assertTrue(0.0 <= node.y_m <= 150.0)

    def test_links_respect_rssi_threshold(self):
        topo = Topology.random(60, area_m=200.0, seed=42)
        for link in topo.links():
            self.assertGreaterEqual(link.rssi_dbm, -85.0)
            self.assertLessEqual(link.distance_m, topo.radio.nominal_range_m() + 1e-9)
            self.assertLess(link.src, link.dst)

    def test_adjacency_symmetric(self):
        topo = Topology.random(40, area_m=200.0, seed=1)
        adj = topo.adjacency()
        for src, links in adj.items():
            for link in links:
                self.assertIn(src, [l.dst for l in adj[link.dst]])

    def test_line_topology_neighbours(self):
        topo = line_topology()
        self.assertEqual(topo.neighbours(0), [1])
        self.assertEqual(topo.neighbours(2), [1, 3])
        self.assertEqual(topo.disconnected_nodes(), [])

    def test_disconnected_detection(self):
        # Node 2 is 500 m away: far beyond the ~46 m range.
        topo = Topology.from_positions(
            [(100.0, 100.0), (120.0, 100.0), (600.0, 600.0)], area_m=700.0)
        self.assertEqual(topo.disconnected_nodes(), [2])
        components = topo.connected_components()
        self.assertEqual(sorted(len(c) for c in components), [1, 2])

    def test_dead_nodes_have_no_links(self):
        topo = line_topology().with_dead({2})
        self.assertNotIn(2, topo.adjacency())
        # Killing the middle of the line disconnects nodes 3 and 4.
        self.assertEqual(topo.disconnected_nodes(), [3, 4])

    def test_gateway_cannot_be_killed(self):
        topo = line_topology().with_dead({0, 1})
        self.assertNotIn(0, topo.dead)
        self.assertIn(1, topo.dead)

    def test_degree_stats(self):
        stats = line_topology().degree_stats()
        self.assertEqual(stats["min"], 1)
        self.assertEqual(stats["max"], 2)
        self.assertAlmostEqual(stats["mean"], 8 / 5)


class TestDijkstra(unittest.TestCase):
    def test_line_route(self):
        route = dijkstra(line_topology(), 4, 0)
        self.assertEqual(route.path, [4, 3, 2, 1, 0])
        self.assertEqual(route.hops, 4)
        self.assertTrue(route.reachable)

    def test_same_source_and_destination(self):
        route = dijkstra(line_topology(), 0, 0)
        self.assertEqual(route.path, [0])
        self.assertEqual(route.hops, 0)
        self.assertEqual(route.total_cost, 0.0)

    def test_unreachable_route(self):
        topo = Topology.from_positions(
            [(100.0, 100.0), (600.0, 600.0)], area_m=700.0)
        route = dijkstra(topo, 1, 0)
        self.assertFalse(route.reachable)
        self.assertEqual(route.path, [])
        self.assertEqual(route.total_cost, math.inf)
        self.assertEqual(route.expected_delivery_probability, 0.0)

    def test_prefers_strong_links_at_equal_hops(self):
        # Source 60 m from gateway (no direct link).  Two 2-hop options:
        # via node 2 at (30, 35) — two weak ~46 m links near the RSSI
        # threshold — or via node 3 at (30, 0) — two strong 30 m links.
        # ETX must pick the strong relay.
        topo = Topology.from_positions(
            [(0.0, 0.0), (60.0, 0.0), (30.0, 35.0), (30.0, 0.0)],
            area_m=100.0)
        route = dijkstra(topo, 1, 0)
        self.assertEqual(route.path, [1, 3, 0])

    def test_etx_prefers_one_weak_hop_over_two_strong(self):
        # ETX is >= 1 per hop, so a single weak-but-usable 45 m hop
        # (ETX ~1.15) beats two strong 22.5 m hops (ETX ~2.0 total).
        # This is a known property of ETX, documented in the README.
        topo = Topology.from_positions(
            [(0.0, 0.0), (45.0, 0.0), (22.5, 0.0)], area_m=100.0)
        route = dijkstra(topo, 1, 0)
        self.assertEqual(route.path, [1, 0])

    def test_matches_brute_force_on_small_graph(self):
        topo = Topology.random(9, area_m=120.0, seed=5)
        adj = topo.adjacency()
        cost = {(l.src, l.dst): l.cost for links in adj.values() for l in links}
        for source in range(1, 9):
            route = dijkstra(topo, source, 0)
            best = math.inf
            others = [n for n in range(9) if n not in (source, 0)]
            for length in range(len(others) + 1):
                for middle in itertools.permutations(others, length):
                    path = (source, *middle, 0)
                    if all((a, b) in cost for a, b in zip(path, path[1:])):
                        best = min(best, sum(cost[(a, b)]
                                             for a, b in zip(path, path[1:])))
            if best is math.inf:
                self.assertFalse(route.reachable)
            else:
                self.assertAlmostEqual(route.total_cost, best, places=9)

    def test_expected_delivery_is_product(self):
        route = dijkstra(line_topology(), 2, 0)
        expected = 1.0
        for link in route.links:
            expected *= link.delivery_probability
        self.assertAlmostEqual(route.expected_delivery_probability, expected)
        self.assertTrue(0.0 < expected <= 1.0)


class TestFlooding(unittest.TestCase):
    def test_flood_reaches_all_connected(self):
        topo = Topology.random(60, area_m=200.0, seed=42)
        result = flood(topo, 1, 0, ttl=32)
        component = next(c for c in topo.connected_components() if 1 in c)
        self.assertEqual(result.reached, component)
        self.assertEqual(result.delivered, 0 in component)

    def test_flood_line_counts(self):
        # Line of 5, flood from node 4: nodes 4,3,2,1 transmit (gateway
        # does not forward); each transmission is heard by 1-2 neighbours.
        result = flood(line_topology(), 4, 0, ttl=16)
        self.assertTrue(result.delivered)
        self.assertEqual(result.hops_to_destination, 4)
        self.assertEqual(result.transmissions, 4)
        self.assertEqual(result.reached, {0, 1, 2, 3, 4})
        # Receptions: 4->{3}, 3->{4,2}, 2->{3,1}, 1->{2,0} = 7, dups = 3.
        self.assertEqual(result.receptions, 7)
        self.assertEqual(result.duplicates_suppressed, 3)

    def test_flood_ttl_limits_reach(self):
        result = flood(line_topology(), 4, 0, ttl=2)
        self.assertFalse(result.delivered)
        self.assertEqual(result.reached, {2, 3, 4})

    def test_flood_disconnected_source(self):
        topo = Topology.from_positions(
            [(100.0, 100.0), (120.0, 100.0), (600.0, 600.0)], area_m=700.0)
        result = flood(topo, 2, 0, ttl=16)
        self.assertFalse(result.delivered)
        self.assertEqual(result.reached, {2})

    def test_flood_each_node_forwards_at_most_once(self):
        topo = Topology.random(80, area_m=200.0, seed=9)
        result = flood(topo, 3, 0, ttl=32)
        # Transmissions <= reached nodes (gateway never forwards).
        self.assertLessEqual(result.transmissions, len(result.reached))

    def test_flood_negative_ttl_rejected(self):
        with self.assertRaises(ValueError):
            flood(line_topology(), 1, 0, ttl=-1)


if __name__ == "__main__":
    unittest.main()
