"""Generador reproducible de instancias JSON con N in {10, 15, 20, 25} y >=3 polígonos no-fly."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Dict, List


def build_instance(n_deliveries: int, seed: int) -> Dict[str, object]:
    rng = random.Random(seed)
    nodes: List[Dict[str, object]] = [
        {"id": 0, "kind": "hub", "x": 50.0, "y": 50.0, "risk_factor": 1.0}
    ]
    node_id = 1
    for _ in range(n_deliveries):
        nodes.append(
            {
                "id": node_id,
                "kind": "delivery",
                "x": round(rng.uniform(8.0, 92.0), 2),
                "y": round(rng.uniform(8.0, 92.0), 2),
                "risk_factor": round(rng.uniform(0.6, 2.2), 2),
            }
        )
        node_id += 1

    # Estaciones de recarga estratégicas
    for rx, ry in [(15.0, 85.0), (85.0, 15.0), (15.0, 15.0)]:
        nodes.append({"id": node_id, "kind": "recharge", "x": rx, "y": ry, "risk_factor": 1.0})
        node_id += 1

    # 4 polígonos no_fly_zone (>= 3 requeridos)
    no_fly_zones = [
        [[28.0, 28.0], [40.0, 28.0], [40.0, 40.0], [28.0, 40.0]],
        [[60.0, 56.0], [74.0, 56.0], [74.0, 70.0], [60.0, 70.0]],
        [[24.0, 60.0], [36.0, 60.0], [36.0, 72.0], [24.0, 72.0]],
        [[58.0, 24.0], [72.0, 24.0], [72.0, 36.0], [58.0, 36.0]],
    ]

    # Escalar capacidad de batería con N para mantener rutas factibles sin ser triviales
    battery_capacity = round(140.0 + 6.0 * n_deliveries, 1)

    return {
        "name": f"urban_N{n_deliveries}_seed{seed}",
        "battery_capacity": battery_capacity,
        "nodes": nodes,
        "no_fly_zones": no_fly_zones,
    }


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = [(10, 101), (15, 202), (20, 303), (25, 404)]
    for n, seed in configs:
        inst = build_instance(n, seed)
        target = out_dir / f"instance_N{n}.json"
        target.write_text(json.dumps(inst, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Generada {target} (batería={inst['battery_capacity']})")


if __name__ == "__main__":
    main()