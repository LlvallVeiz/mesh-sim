# mesh-sim

A wireless **mesh-network simulator** for IoT / embedded sensor networks,
built from scratch in Python. It places nodes on a 2-D field, derives the
neighbour graph from a log-distance path-loss radio model, and compares two
routing strategies — **ETX-cost Dijkstra** (unicast) versus **controlled
flooding** — on packet delivery ratio (PDR), hop count, latency,
transmission overhead, and radio energy. It also models **node-failure
resilience** (kill k random nodes, re-route, compare PDR) and can plot the
topology and PDR-versus-density curves.

Everything is seeded, so every run below is exactly reproducible.

## Quick start

Requires Python 3.12+, `numpy`, and `matplotlib` (only for plots).

```bash
pip install -r requirements.txt

python -m mesh_sim simulate   --nodes 60 --seed 42
python -m mesh_sim route      --source 5 --nodes 60 --seed 42
python -m mesh_sim resilience --kill 10 --nodes 60 --seed 42
python -m mesh_sim plot --kind topology --out topology.png
python -m mesh_sim plot --kind density  --out pdr.png

python -m unittest discover -s tests -v   # 65 tests
```

## Example output (real runs, seed 42)

`simulate` — 60 nodes in a 200 m × 200 m field, 20 packets/node to the gateway:

```text
topology: 60 alive nodes (0 dead), 249 links, nominal range 46.2 m, degree min/mean/max = 3/8.3/13, disconnected = []
traffic: 20 packets/node to gateway, 64 B packets, seed 42
[dijkstra]
  sent=1180 delivered=1134 PDR=0.961 expected_PDR=0.956
  mean hops (delivered)   : 2.36
  mean latency (delivered): 7.95 ms
  transmissions           : 2756 (2.43 per delivered packet)
  receptions              : 2756
  total radio energy      : 628.21 mJ (554.0 uJ per delivered packet)
[flooding]
  sent=1180 delivered=1180 PDR=1.000 expected_PDR=1.000
  mean hops (delivered)   : 2.37
  mean latency (delivered): 7.99 ms
  transmissions           : 69620 (59.00 per delivered packet)
  receptions              : 575840
  total radio energy      : 77140.60 mJ (65373.4 uJ per delivered packet)
```

The headline trade-off: flooding reaches the gateway every time but costs
**59 transmissions and ~118× the radio energy per delivered packet**,
because every node re-broadcasts and every neighbour pays the receive cost.

`route` — per-link detail for one source:

```text
node 5 -> gateway 0: 5 -> 20 -> 59 -> 0
    5 -> 20    23.0 m  RSSI  -76.8 dBm  p=0.999  ETX=1.003
   20 -> 59    41.1 m  RSSI  -83.6 dBm  p=0.960  ETX=1.084
   59 -> 0     28.9 m  RSSI  -79.5 dBm  p=0.995  ETX=1.010
  hops=3 total ETX cost=3.097 expected delivery p=0.954
  latency=10.10 ms  energy=683.8 uJ
  flooding comparison: delivered=True transmissions=59 receptions=488 duplicates suppressed=429 hops=3
```

`resilience --kill 10` — 10 of 59 sensor nodes fail, routes recomputed:

```text
killed 10 nodes: [9, 18, 22, 31, 32, 36, 39, 45, 46, 49]
...
PDR (dijkstra) 0.961 -> 0.939; newly disconnected: []
```

The mesh absorbs the failures: no surviving node loses its path to the
gateway, PDR drops only slightly because routes get longer/weaker
(mean hops 2.36 → 2.42).

`plot --kind density` also prints the sweep table (mean over 5 seeds,
200 m × 200 m field):

```text
nodes=10  mean_degree=1.3  dijkstra_expected_PDR=0.345  flooding_PDR=0.356
nodes=20  mean_degree=2.4  dijkstra_expected_PDR=0.559  flooding_PDR=0.589
nodes=30  mean_degree=4.0  dijkstra_expected_PDR=0.717  flooding_PDR=0.766
nodes=40  mean_degree=5.3  dijkstra_expected_PDR=0.907  flooding_PDR=0.974
nodes=60  mean_degree=8.1  dijkstra_expected_PDR=0.946  flooding_PDR=0.997
nodes=140 mean_degree=19.3 dijkstra_expected_PDR=0.954  flooding_PDR=1.000
```

Note the Dijkstra PDR plateau near 0.95: ETX is ≥ 1 per hop, so the router
prefers one weak-but-usable hop (ETX ≈ 1.15 at the RSSI threshold) over two
strong hops (ETX ≈ 2.0). That is optimal for *expected transmissions with
retransmission*, but this simulator models a single attempt per hop with no
retransmission, so the weak hop's loss shows up directly in PDR. Flooding's
PDR is pure reachability (see Limitations), so it saturates at 1.0.

## The model

### Radio / link model (`mesh_sim/pathloss.py`)

Log-distance path loss:

```
PL(d) = PL0 + 10 * n * log10(d / d0)     [dB]
RSSI  = P_tx - PL(d)                     [dBm]
```

| Constant | Value | Source / justification |
|---|---|---|
| Carrier | 2.4 GHz | IEEE 802.15.4 band |
| d0 | 1 m | reference distance |
| PL0 | 40.05 dB | **computed** via Friis: `20*log10(4*pi*d0/lambda)`, lambda = c/f = 0.1249 m |
| n (path-loss exponent) | 2.7 | free space = 2; Rappaport's measured urban range ≈ 2.7–3.5. Configurable (`--path-loss-exponent`) |
| P_tx | 0 dBm | TI CC2420 maximum output. Configurable (`--tx-power`) |
| Neighbour threshold | RSSI ≥ −85 dBm | CC2420 sensitivity ≈ −95 dBm, plus a 10 dB margin. Configurable (`--rssi-threshold`) |
| Nominal range (defaults) | ≈ 46 m | `10**((85 − 40.05)/27)` |

Distances below d0 are clamped to d0 (the model is far-field).

### Link cost: ETX (`mesh_sim/pathloss.py`, `mesh_sim/routing.py`)

ETX (De Couto et al., 2003) = `1 / (d_f * d_r)`, the expected number of
transmissions per successful delivery. Links here are symmetric, so
`ETX = 1 / p²` where `p` is the per-link delivery probability, modelled as a
logistic in RSSI:

```
p(RSSI) = 1 / (1 + exp(-(RSSI + 90) / 2))
```

The midpoint (−90 dBm) sits halfway between the −95 dBm sensitivity floor
and the −85 dBm neighbour threshold; the 2 dB slope gives the steep
transition real PRR curves show near sensitivity. Examples:
p(−70 dBm) ≈ 0.99995, p(−85 dBm) ≈ 0.924, p(−90 dBm) = 0.5.
**This curve is a heuristic, not fitted to measurements of a specific
radio** — it is stated here so nobody mistakes it for data.

Dijkstra minimises total ETX. Flooding uses TTL + duplicate suppression
(each node forwards a packet at most once; the gateway never forwards).

### Energy and latency (`mesh_sim/energy.py`)

TI CC2420 datasheet typicals: V = 3.0 V, I_tx = 17.4 mA @ 0 dBm,
I_rx = 19.7 mA, air rate 250 kbit/s (802.15.4). For a B-byte packet,
air time `t = 8B / 250000`, `E_tx = V*I_tx*t`, `E_rx = V*I_rx*t`.
Default 64 B packet: t = 2.048 ms, **E_tx ≈ 106.9 µJ, E_rx ≈ 121.0 µJ**
(receiving costs more than transmitting on this radio — the reason flooding
is so expensive).

Per-hop latency: `t_hop = t_air + t_backoff + t_proc`
= 2.048 + 0.32 + 1.0 = **3.368 ms** for 64 B, where 0.32 ms is one
802.15.4 unit backoff period (20 symbols × 16 µs) as a CSMA/CA stand-in and
1.0 ms is an **assumed** MCU forwarding delay.

### Traffic and failure model (`mesh_sim/simulation.py`)

- Gateway = node 0 at the field centre; other nodes uniform-random (seeded).
- Every alive non-gateway node sends `--packets` packets to the gateway.
- Dijkstra unicast: each hop succeeds independently with probability
  p(RSSI); no retransmission. Both Monte-Carlo PDR and the analytic
  expectation (mean over sources of the product of p along the path) are
  reported — they agree closely (0.961 vs 0.956 above).
- Flooding: deterministic graph flood; delivered iff the gateway is
  reached within TTL. Transmissions/receptions/energy are counted exactly.
- Resilience: kill k seeded-random non-gateway nodes, recompute routes on
  the damaged topology (models a protocol that has reconverged), report
  PDR before/after and newly disconnected nodes.

## CLI reference

Common options (all subcommands): `--nodes 60`, `--area 200` (metres,
square field), `--seed 42`, `--tx-power 0`, `--path-loss-exponent 2.7`,
`--rssi-threshold -85`, `--packet-bytes 64`.

| Command | Extra options | What it does |
|---|---|---|
| `simulate` | `--packets 20`, `--ttl 16`, `--strategy both\|dijkstra\|flooding` | Traffic to gateway, both strategies |
| `route` | `--source 1`, `--ttl 16` | ETX route detail + flooding comparison for one node |
| `resilience` | `--kill 10`, `--kill-seed`, `--packets`, `--ttl` | PDR before/after k node failures |
| `plot` | `--kind topology\|density`, `--out file.png`, `--kill k`, `--counts 10,20,...` | Save PNG (topology: links, gateway star, disconnected red, failed ✕) |

## Project structure

```
mesh_sim/
  pathloss.py    RadioConfig, log-distance path loss, RSSI, p(RSSI), ETX
  topology.py    Node/Link/Topology: seeded placement, neighbour graph,
                 connected components, disconnected detection, node failure
  routing.py     Dijkstra on ETX cost; flooding with TTL + dup suppression
  energy.py      CC2420 energy-per-packet + per-hop latency model
  simulation.py  SimConfig, PDR/hops/latency/overhead stats, resilience,
                 density sweep
  plotting.py    Topology plot, PDR-vs-density plot (matplotlib, Agg)
  cli.py         argparse CLI: simulate / route / resilience / plot
  __main__.py    python -m mesh_sim
tests/
  test_pathloss.py               hand-computed path-loss/RSSI/ETX cases
  test_topology_routing.py       placement, Dijkstra vs brute force,
                                 flooding counts, disconnection
  test_simulation_energy_cli.py  energy arithmetic, determinism, PDR,
                                 resilience, density sweep, CLI smoke + PNG
```

## Tests

65 unit tests (`unittest`, no pytest needed), all passing:

```bash
python -m unittest discover -s tests -v
```

Highlights: path loss checked against hand-computed values
(PL(10 m) = 67.05 dB, PL(100 m) = 94.05 dB); Dijkstra verified against
brute-force enumeration of all simple paths on a small graph; flooding
transmission/reception/duplicate counts verified exactly on a line
topology; seeded determinism; energy arithmetic checked by hand
(E_tx = 106.9 µJ); CLI smoke tests including real PNG output.

## Limitations

- **No MAC contention**: no collisions, no hidden terminals, no queueing.
  Latency is a per-hop constant model, not a CSMA simulation.
- **No retransmissions / ACKs**: unicast PDR is single-attempt; a real
  stack would retry and trade energy/latency for delivery.
- **Flooding PDR is reachability** (per-link loss not applied), so it is an
  upper bound; its overhead numbers are exact within the model.
- **p(RSSI) is a heuristic logistic**, not a measured PRR curve; no
  shadowing/fading randomness per link (RSSI is deterministic in distance).
- **Energy counts radio TX/RX only**: no idle listening (often dominant in
  real sensor nets), sleep, sensing, or MCU energy.
- Static nodes, symmetric links, single gateway, no mobility, no
  interference from neighbouring networks.

## References

- T. S. Rappaport, *Wireless Communications: Principles and Practice* —
  log-distance path-loss model and exponent ranges.
- D. S. J. De Couto et al., "A High-Throughput Path Metric for Multi-Hop
  Wireless Routing," *MobiCom 2003* — ETX.
- Texas Instruments, *CC2420 datasheet* — TX/RX currents, sensitivity.
- IEEE 802.15.4 — 250 kbit/s PHY, symbol timing, unit backoff period.
