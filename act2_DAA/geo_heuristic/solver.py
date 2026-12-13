"""Heurística geométrica guiada por el grafo de visibilidad y pesos distancia/riesgo."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import List

from common.model import (
    PrecomputedInstance,
    build_attribution_report,
    evaluate_order,
    non_dominated_front,
    precompute_instance,
)


def solve_instance(inst: PrecomputedInstance) -> dict:
    """Construye rutas factibles sobre caminos visibles variando el peso entre distancia y riesgo."""
    t0 = time.perf_counter()
    candidates: List[dict] = []
    greedy_steps = 0
    alphas = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)

    for alpha in alphas:
        unvisited = set(inst.delivery_ids)
        curr = inst.hub_id
        order: List[int] = []

        while unvisited:
            best_nxt = None
            best_score = math.inf
            for cand in unvisited:
                d = inst.dist_matrix[(curr, cand)]
                r = inst.risk_matrix[(curr, cand)]
                if math.isinf(d):
                    continue
                score = alpha * d + (1.0 - alpha) * r
                if score < best_score:
                    best_score = score
                    best_nxt = cand

            if best_nxt is None:
                best_nxt = min(unvisited, key=lambda c: inst.dist_matrix[(curr, c)])

            greedy_steps += 1
            order.append(best_nxt)
            unvisited.remove(best_nxt)
            curr = best_nxt

        ok, metrics = evaluate_order(inst, order)
        if ok:
            candidates.append(metrics)

    elapsed = time.perf_counter() - t0
    front = non_dominated_front(candidates)
    return {
        "algorithm": "geo_heuristic",
        "elapsed_sec": round(elapsed, 6),
        "attribution": build_attribution_report(
            inst,
            elapsed,
            {
                "alpha_schedules": len(alphas),
                "greedy_node_selections": greedy_steps,
                "feasible_routes_built": len(candidates),
            },
            front,
        ),
        "pareto_front": front,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Heurística geométrica de visibilidad para rutas de drones")
    parser.add_argument("input_json", help="Ruta al JSON de entrada")
    parser.add_argument("-o", "--output", help="Ruta opcional para guardar la salida JSON")
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    inst = precompute_instance(data)
    result = solve_instance(inst)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()