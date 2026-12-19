"""Radio link model: log-distance path loss, RSSI, delivery probability, ETX.

Model
-----
Log-distance path loss (Rappaport, *Wireless Communications*):

    PL(d) = PL0 + 10 * n * log10(d / d0)          [dB]
    RSSI  = P_tx - PL(d)                          [dBm]

Constants and where they come from
----------------------------------
* Carrier 2.4 GHz (IEEE 802.15.4 band).  Wavelength
  lambda = c / f = 299792458 / 2.4e9 = 0.1249 m.
* Reference distance d0 = 1 m.  PL0 is the free-space path loss at d0,
  PL0 = 20*log10(4*pi*d0/lambda) = 40.05 dB.  It is *computed* from the
  Friis formula below, not hard-coded as a magic number.
* Path-loss exponent n = 2.7 by default.  Free space is n = 2; Rappaport's
  measured ranges are roughly 2.7-3.5 for urban cellular and 1.6-1.8 for
  indoor line-of-sight.  2.7 is a mid-range choice for an outdoor /
  semi-obstructed sensor deployment and is configurable.
* Transmit power P_tx = 0 dBm by default, the maximum of a TI CC2420
  (2.4 GHz IEEE 802.15.4 transceiver).
* Receiver sensitivity of the CC2420 is about -95 dBm.  A link is only
  considered a neighbour link when RSSI >= -85 dBm, i.e. a 10 dB margin
  above sensitivity.  With the defaults that gives a nominal range of
  10**((85 - 40.05) / 27) ~= 46 m.

Delivery probability and ETX-like cost
--------------------------------------
ETX (De Couto et al., 2003) is defined as ETX = 1 / (d_f * d_r), the
expected number of transmissions for one successful delivery, where d_f
and d_r are the forward and reverse delivery ratios.  We assume symmetric
links (d_f = d_r = p), so ETX = 1 / p**2.

p itself is modelled with a logistic curve in RSSI,

    p(RSSI) = 1 / (1 + exp(-(RSSI - RSSI_MID) / RSSI_SLOPE))

with RSSI_MID = -90 dBm (midway between the -95 dBm sensitivity floor and
the -85 dBm neighbour threshold) and RSSI_SLOPE = 2 dB.  This is a smooth
*heuristic* standing in for a measured packet-reception-ratio curve; real
PRR curves are steep near sensitivity, which the logistic captures
qualitatively.  It is not fitted to a specific radio measurement, and the
README says so.  Examples: p(-70 dBm) ~= 0.99995, p(-85 dBm) ~= 0.924,
p(-90 dBm) = 0.5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SPEED_OF_LIGHT_M_S = 299_792_458.0
DEFAULT_FREQUENCY_HZ = 2.4e9
DEFAULT_REFERENCE_DISTANCE_M = 1.0
DEFAULT_PATH_LOSS_EXPONENT = 2.7
DEFAULT_TX_POWER_DBM = 0.0
DEFAULT_RSSI_THRESHOLD_DBM = -85.0
RECEIVER_SENSITIVITY_DBM = -95.0  # CC2420 typical
RSSI_MID_DBM = -90.0
RSSI_SLOPE_DB = 2.0


def free_space_path_loss_db(distance_m: float, frequency_hz: float = DEFAULT_FREQUENCY_HZ) -> float:
    """Friis free-space path loss: 20*log10(4*pi*d/lambda)."""
    if distance_m <= 0:
        raise ValueError("distance_m must be positive")
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    wavelength_m = SPEED_OF_LIGHT_M_S / frequency_hz
    return 20.0 * math.log10(4.0 * math.pi * distance_m / wavelength_m)


@dataclass(frozen=True)
class RadioConfig:
    """Configurable radio parameters (defaults documented in module docstring)."""

    tx_power_dbm: float = DEFAULT_TX_POWER_DBM
    path_loss_exponent: float = DEFAULT_PATH_LOSS_EXPONENT
    reference_distance_m: float = DEFAULT_REFERENCE_DISTANCE_M
    frequency_hz: float = DEFAULT_FREQUENCY_HZ
    rssi_threshold_dbm: float = DEFAULT_RSSI_THRESHOLD_DBM

    def __post_init__(self) -> None:
        if self.path_loss_exponent <= 0:
            raise ValueError("path_loss_exponent must be positive")
        if self.reference_distance_m <= 0:
            raise ValueError("reference_distance_m must be positive")
        if self.frequency_hz <= 0:
            raise ValueError("frequency_hz must be positive")

    @property
    def pl0_db(self) -> float:
        """Path loss at the reference distance, from the Friis formula."""
        return free_space_path_loss_db(self.reference_distance_m, self.frequency_hz)

    def path_loss_db(self, distance_m: float) -> float:
        """PL(d) = PL0 + 10*n*log10(d/d0).

        Distances below d0 are clamped to d0: the log-distance model is a
        far-field model and would otherwise predict gain at tiny distances.
        """
        if distance_m < 0:
            raise ValueError("distance_m must be non-negative")
        d = max(distance_m, self.reference_distance_m)
        return self.pl0_db + 10.0 * self.path_loss_exponent * math.log10(
            d / self.reference_distance_m
        )

    def rssi_dbm(self, distance_m: float) -> float:
        """Received signal strength: RSSI = P_tx - PL(d)."""
        return self.tx_power_dbm - self.path_loss_db(distance_m)

    def is_neighbour(self, distance_m: float) -> bool:
        """Neighbour discovery: a link exists iff RSSI >= threshold."""
        return self.rssi_dbm(distance_m) >= self.rssi_threshold_dbm

    def nominal_range_m(self) -> float:
        """Distance at which RSSI exactly equals the neighbour threshold."""
        budget_db = self.tx_power_dbm - self.rssi_threshold_dbm - self.pl0_db
        return self.reference_distance_m * 10.0 ** (
            budget_db / (10.0 * self.path_loss_exponent)
        )


def delivery_probability(rssi_dbm: float) -> float:
    """Logistic PRR heuristic p(RSSI); see module docstring."""
    x = (rssi_dbm - RSSI_MID_DBM) / RSSI_SLOPE_DB
    # Numerically stable logistic.
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def etx_cost(rssi_dbm: float) -> float:
    """ETX-like link cost 1/p**2 for symmetric links (De Couto et al.)."""
    p = delivery_probability(rssi_dbm)
    if p <= 0.0:
        return math.inf
    return 1.0 / (p * p)
