import math
import unittest

from mesh_sim.pathloss import (
    RadioConfig, delivery_probability, etx_cost, free_space_path_loss_db,
)


class TestPathLoss(unittest.TestCase):
    def setUp(self):
        self.radio = RadioConfig()  # 0 dBm, n=2.7, d0=1 m, 2.4 GHz, thr -85

    def test_pl0_from_friis(self):
        # lambda = c/f = 0.12491 m; PL0 = 20*log10(4*pi/0.12491) = 40.05 dB
        expected = 20 * math.log10(4 * math.pi / (299_792_458 / 2.4e9))
        self.assertAlmostEqual(self.radio.pl0_db, expected, places=9)
        self.assertAlmostEqual(self.radio.pl0_db, 40.05, places=2)

    def test_path_loss_at_reference_distance(self):
        self.assertAlmostEqual(self.radio.path_loss_db(1.0), self.radio.pl0_db)

    def test_path_loss_hand_computed_10m(self):
        # PL(10) = 40.052 + 27*log10(10) = 40.052 + 27 = 67.052 dB
        self.assertAlmostEqual(self.radio.path_loss_db(10.0), 67.052, places=3)

    def test_path_loss_hand_computed_100m(self):
        # PL(100) = 40.052 + 27*2 = 94.052 dB
        self.assertAlmostEqual(self.radio.path_loss_db(100.0), 94.052, places=3)

    def test_rssi_is_tx_minus_path_loss(self):
        self.assertAlmostEqual(self.radio.rssi_dbm(10.0), -67.052, places=3)
        hot = RadioConfig(tx_power_dbm=10.0)
        self.assertAlmostEqual(hot.rssi_dbm(10.0), -57.052, places=3)

    def test_distance_below_d0_clamped(self):
        self.assertAlmostEqual(self.radio.path_loss_db(0.1), self.radio.pl0_db)
        self.assertAlmostEqual(self.radio.path_loss_db(0.0), self.radio.pl0_db)

    def test_negative_distance_rejected(self):
        with self.assertRaises(ValueError):
            self.radio.path_loss_db(-1.0)

    def test_free_space_exponent_two(self):
        # n=2 must reproduce Friis at every distance.
        radio = RadioConfig(path_loss_exponent=2.0)
        for d in (1.0, 5.0, 37.0, 250.0):
            self.assertAlmostEqual(
                radio.path_loss_db(d), free_space_path_loss_db(d), places=9)

    def test_nominal_range_default(self):
        # 10**((85-40.052)/27) = 46.2 m
        self.assertAlmostEqual(self.radio.nominal_range_m(), 46.2, delta=0.1)
        # RSSI at nominal range equals the threshold by construction.
        self.assertAlmostEqual(
            self.radio.rssi_dbm(self.radio.nominal_range_m()), -85.0, places=6)

    def test_neighbour_threshold(self):
        self.assertTrue(self.radio.is_neighbour(40.0))    # RSSI ~ -83.3
        self.assertFalse(self.radio.is_neighbour(60.0))   # RSSI ~ -88.1

    def test_higher_exponent_shortens_range(self):
        self.assertLess(RadioConfig(path_loss_exponent=3.5).nominal_range_m(),
                        self.radio.nominal_range_m())

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            RadioConfig(path_loss_exponent=0)
        with self.assertRaises(ValueError):
            RadioConfig(reference_distance_m=-1)

    def test_delivery_probability_midpoint(self):
        self.assertAlmostEqual(delivery_probability(-90.0), 0.5)

    def test_delivery_probability_known_values(self):
        # p(-85) = 1/(1+exp(-2.5)) = 0.9241; p(-95) = 1/(1+exp(2.5)) = 0.0759
        self.assertAlmostEqual(delivery_probability(-85.0), 0.9241, places=4)
        self.assertAlmostEqual(delivery_probability(-95.0), 0.0759, places=4)
        self.assertGreater(delivery_probability(-70.0), 0.9999)

    def test_delivery_probability_monotonic_and_bounded(self):
        values = [delivery_probability(r) for r in range(-110, -40, 5)]
        self.assertTrue(all(0.0 < v < 1.0 for v in values))
        self.assertEqual(values, sorted(values))

    def test_etx_cost(self):
        # p=0.5 -> ETX = 1/0.25 = 4; strong link -> ETX ~ 1
        self.assertAlmostEqual(etx_cost(-90.0), 4.0)
        self.assertAlmostEqual(etx_cost(-60.0), 1.0, places=5)
        self.assertGreater(etx_cost(-85.0), 1.0)
        self.assertLess(etx_cost(-85.0), 1.2)


if __name__ == "__main__":
    unittest.main()
