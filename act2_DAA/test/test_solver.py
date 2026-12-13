"""Pruebas unitarias para visibilidad, zonas no-fly y los tres solvers."""

from __future__ import annotations

import unittest

from common.geometry import segment_is_visible
from common.model import non_dominated_front, precompute_instance
from exact_bb.solver import solve_instance as solve_exact
from geo_heuristic.solver import solve_instance as solve_geo
from metaheuristic.solver import solve_instance as solve_meta


class TestDroneRouting(unittest.TestCase):
    def setUp(self) -> None:
        # Hub en (0, 0), entrega en (20, 0) y cuadrado bloqueante en medio
        self.blocked_data = {
            "name": "detour_check",
            "battery_capacity": 100.0,
            "nodes": [
                {"id": 0, "kind": "hub", "x": 0.0, "y": 0.0, "risk_factor": 1.0},
                {"id": 1, "kind": "delivery", "x": 20.0, "y": 0.0, "risk_factor": 1.0},
            ],
            "no_fly_zones": [
                [[7.0, -4.0], [13.0, -4.0], [13.0, 4.0], [7.0, 4.0]]
            ],
        }

    def test_segment_blocked_and_detour_visible(self) -> None:
        zones = self.blocked_data["no_fly_zones"]
        self.assertFalse(segment_is_visible((0.0, 0.0), (20.0, 0.0), zones))
        self.assertTrue(segment_is_visible((0.0, 0.0), (10.0, 6.0), zones))
        self.assertTrue(segment_is_visible((10.0, 6.0), (20.0, 0.0), zones))

    def test_solvers_find_detour_front(self) -> None:
        inst = precompute_instance(self.blocked_data)
        for fn in (solve_exact, solve_geo, solve_meta):
            res = fn(inst)
            self.assertGreater(len(res["pareto_front"]), 0)
            sol = res["pareto_front"][0]
            self.assertGreater(sol["distance"], 20.0)
            self.assertGreater(len(sol["waypoints"]), 3)

    def test_deduplicate_mirror_objectives(self) -> None:
        dup = [
            {"route": [0, 1, 2, 0], "distance": 50.0, "risk": 60.0, "recharge_stops": 0},
            {"route": [0, 2, 1, 0], "distance": 50.0, "risk": 60.0, "recharge_stops": 0},
        ]
        self.assertEqual(len(non_dominated_front(dup)), 1)


if __name__ == "__main__":
    unittest.main()