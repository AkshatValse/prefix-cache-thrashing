"""Small regression checks for the fleet latency and cost calculations."""
import importlib.util
import json
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("fleet_cost", Path(__file__).with_name("extract_fleet_cost.py"))
fleet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fleet)


def session(arrived, admitted, end, status="completed"):
    return dict(origin="base", arrival_s=arrived, t_admit=admitted, t_end=end, status=status,
                gate_censored="1" if admitted is None else "0")


class FleetCosts(unittest.TestCase):
    def test_window_includes_gate_wait(self):
        rows = [session(2999, 3200, 3201), session(3000, 4000, 4010), session(7000, 7001, 7002)]
        self.assertEqual(fleet.identified(fleet.latency(fleet.arrivals(rows))), 1010)

    def test_censoring(self):
        rows = [session(3000, 3010, 3020), session(3020, 3021, 3100),
                session(3100, None, 8700, "cancelled")]
        data = fleet.latency(rows)
        self.assertEqual(fleet.identified(data), 80)
        self.assertEqual(data["completed_only_s"], 50)
        self.assertIsNone(fleet.identified(fleet.latency(rows[1:])))
        self.assertIsNone(fleet.identified(fleet.latency([session(3000, 3010, 6000),
                                                        session(6900, None, 8700, "cancelled"),
                                                        session(6000, 6001, 6002)])))

    def test_gate_wait(self):
        rows = [session(3000, 3000.5, 3010), session(3010, 3600, 3700), session(3020, 3040, 3100),
                session(3100, None, 8700, "cancelled")]
        self.assertEqual(fleet.gate(rows), {"waited": 3, "median_wait_s": 305, "max_wait_s": 590})
        self.assertEqual(fleet.gate(rows[:1]), {"waited": 0, "median_wait_s": None, "max_wait_s": None})

    def test_independent_request_window(self):
        rows = [dict(status="ok", t_send=t, prompt_tokens=20, cached_tokens=5)
                for t in (2999, 3000, 7001, 8700)]
        self.assertEqual(fleet.request_cost(rows), {"requests": 2, "uncached_tokens": 30})

    def test_per_seed_record(self):
        stored = json.loads(fleet.SUMMARY.read_text(encoding="utf-8"))
        rebuilt = fleet.aggregate({a: arm["per_seed"] for a, arm in stored["arms"].items()})
        self.assertEqual(stored, rebuilt)
        self.assertAlmostEqual(rebuilt["ratios"]["E4_over_EC4_all_lat"], 6.349913681)
        self.assertAlmostEqual(rebuilt["ratios"]["E4_over_EC4_tok"], 7.826299475)
        self.assertLess(rebuilt["ratios"]["E4_over_EC4_all_lat_seed_min"], 6.349913681)
        self.assertGreater(rebuilt["ratios"]["E4_over_EC4_all_lat_seed_max"], 6.349913681)
        self.assertEqual(rebuilt["arms"]["N"]["gate_waited_pct"], 0)
        self.assertIsNone(rebuilt["arms"]["G"]["median_all_s"])
        self.assertIsNone(rebuilt["ratios"]["G_over_EC4_all_lat"])


if __name__ == "__main__":
    unittest.main()
