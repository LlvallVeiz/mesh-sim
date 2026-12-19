"""Energy-per-packet accounting and per-hop latency model.

Constants (TI CC2420, 2.4 GHz IEEE 802.15.4 transceiver, datasheet typicals)
---------------------------------------------------------------------------
* Supply voltage V = 3.0 V (datasheet range 2.1-3.6 V).
* TX current 17.4 mA at 0 dBm output power.
* RX current 19.7 mA.
* Air data rate 250 kbit/s (IEEE 802.15.4, 2.4 GHz band).

For a packet of B bytes the radio is on for t_tx = 8*B / 250000 seconds, so

    E_tx = V * I_tx * t_tx,   E_rx = V * I_rx * t_tx.

For the default 64-byte packet: t_tx = 2.048 ms, E_tx ~= 106.9 uJ,
E_rx ~= 121.0 uJ.  Note RX costs *more* than TX on this radio, which is why
flooding (every node receives) is so expensive.

Latency model
-------------
Per hop:  t_hop = t_tx + t_backoff + t_proc, where
* t_tx      = 8*B / 250000 s (air time),
* t_backoff = 0.32 ms — one IEEE 802.15.4 unit backoff period
  (20 symbols x 16 us/symbol at 2.4 GHz), a simple stand-in for CSMA/CA
  channel access,
* t_proc    = 1.0 ms — assumed MCU forwarding/processing delay
  (an explicit assumption, not a measured value).

For 64 bytes: t_hop = 2.048 + 0.32 + 1.0 = 3.368 ms.

What is *not* counted: idle listening, sleep current, sensing, MCU energy
outside forwarding, retransmissions, and ACK frames.  See README
"Limitations".
"""

from __future__ import annotations

from dataclasses import dataclass

SUPPLY_VOLTAGE_V = 3.0
TX_CURRENT_A = 0.0174
RX_CURRENT_A = 0.0197
DATA_RATE_BPS = 250_000
DEFAULT_PACKET_BYTES = 64
BACKOFF_S = 0.00032
PROCESSING_S = 0.001


@dataclass(frozen=True)
class EnergyModel:
    voltage_v: float = SUPPLY_VOLTAGE_V
    tx_current_a: float = TX_CURRENT_A
    rx_current_a: float = RX_CURRENT_A
    data_rate_bps: int = DATA_RATE_BPS
    packet_bytes: int = DEFAULT_PACKET_BYTES
    backoff_s: float = BACKOFF_S
    processing_s: float = PROCESSING_S

    def __post_init__(self) -> None:
        if self.packet_bytes <= 0:
            raise ValueError("packet_bytes must be positive")
        if self.data_rate_bps <= 0:
            raise ValueError("data_rate_bps must be positive")

    @property
    def tx_time_s(self) -> float:
        """Air time of one packet: 8*B / rate."""
        return 8.0 * self.packet_bytes / self.data_rate_bps

    @property
    def tx_energy_j(self) -> float:
        return self.voltage_v * self.tx_current_a * self.tx_time_s

    @property
    def rx_energy_j(self) -> float:
        return self.voltage_v * self.rx_current_a * self.tx_time_s

    @property
    def hop_latency_s(self) -> float:
        return self.tx_time_s + self.backoff_s + self.processing_s

    def route_energy_j(self, hops: int) -> float:
        """Energy of one unicast packet over ``hops`` hops.

        Each hop costs one TX (sender) + one RX (receiver), so the total
        network energy is hops * (E_tx + E_rx).  The gateway's final RX is
        included; if the gateway is mains-powered, subtract one E_rx.
        """
        if hops < 0:
            raise ValueError("hops must be >= 0")
        return hops * (self.tx_energy_j + self.rx_energy_j)

    def flood_energy_j(self, transmissions: int, receptions: int) -> float:
        """Energy of one flood: every transmission plus every reception."""
        if transmissions < 0 or receptions < 0:
            raise ValueError("counts must be >= 0")
        return transmissions * self.tx_energy_j + receptions * self.rx_energy_j

    def route_latency_s(self, hops: int) -> float:
        if hops < 0:
            raise ValueError("hops must be >= 0")
        return hops * self.hop_latency_s
