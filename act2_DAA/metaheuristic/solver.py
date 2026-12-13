"""Simulated Annealing multiobjetivo con escala de iteraciones dependiente de N."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from typing import List

from common.model import (
    PrecomputedInstance,
    build_attribution_report,
    evaluate_order,
    non_dominated_front,
    precompute_instance,
)


def _neighbor(order: List[int], rng: random.Random) -> List[int]:
    n = len(order)
    nxt = list(order)
    if n < 2:
        return nxt
    i, j = sorted(rng.sample(range(n), 2))
    if rng.random() < 0.5:
        nxt[i], nxt[j] = nxt[j], nxt[i]
    else:
        nxt[i : j + 1] = reversed(nxt[i : j + 1])
    return nxt


def solve_instance(inst: PrecomputedInstance, seed: int = 42) -> dict:
    """Ejecuta Simulated Annealing escalando iteraciones con el tamaño de la instancia."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    n = len(inst.delivery_ids)
    total_steps = max(2000, n * 350)

    curr_order = list(inst.delivery_ids)
    rng.shuffle(curr_order)
    feasible, curr_m = evaluate_order(inst, curr_order)
    archive: List[dict] = [curr_m] if feasible else []

    feasible_candidates = 1 if feasible else 0
    archive_insertions = 1 if feasible else 0

    temp = 250.0
    t_min = 0.05
    alpha = math.pow(t_min / temp, 1.0 / max(1, total_steps // 50))
    w_dist = 0.5

    for step in range(total_steps):
        if step % 50 == 0:
            w_dist = rng.uniform(0.1, 0.9)
            temp = max(t_min, temp * alpha)

        cand_order = _neighbor(curr_order, rng)
        ok, cand_m = evaluate_order(inst, cand_order)
        if not ok:
            continue

        feasible_candidates += 1
        prev_keys = {(s["distance"], s["risk"], s["recharge_stops"]) for s in archive}
        archive.append(cand_m)
        archive[:] = non_dominated_front(archive)
        new_keys = {(s["distance"], s["risk"], s["recharge_stops"]) for s in archive}
        if new_keys != prev_keys:
            archive_insertions += 1

        c_curr = (
            w_dist * curr_m["distance"] + (1.0 - w_dist) * curr_m["risk"] + 15.0 * curr_m["recharge_stops"]
            if feasible
            else 1e9
        )
        c_cand = w_dist * cand_m["distance"] + (1.0 - w_dist) * cand_m["risk"] + 15.0 * cand_m["recharge_stops"]
        delta = c_cand - c_curr

        if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
            curr_order, curr_m, feasible = cand_order, cand_m, True

    elapsed = time.perf_counter() - t0
    front = non_dominated_front(archive)
    return {
        "algorithm": "metaheuristic",
        "iterations": total_steps,
        "elapsed_sec": round(elapsed, 6),
        "attribution": build_attribution_report(
            inst,
            elapsed,
            {
                "iterations": total_steps,
                "feasible_candidates": feasible_candidates,
                "archive_insertions": archive_insertions,
            },
            front,
        ),
        "pareto_front": front,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulated Annealing multiobjetivo para rutas de drones")
    parser.add_argument("input_json", help="Ruta al JSON de entrada")
    parser.add_argument("-o", "--output", help="Ruta opcional para guardar la salida JSON")
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    inst = precompute_instance(data)
    result = solve_instance(inst, seed=args.seed)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()