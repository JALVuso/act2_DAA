"""Backtracking / Branch-and-Bound multiobjetivo sobre el grafo de visibilidad."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List

from common.model import (
    PrecomputedInstance,
    build_attribution_report,
    evaluate_order,
    non_dominated_front,
    precompute_instance,
)


def solve_instance(inst: PrecomputedInstance, time_limit_sec: float = 3.0) -> dict:
    """Resuelve con poda por cotas inferiores optimistas de distancia y riesgo."""
    t0 = time.perf_counter()
    deliveries = inst.delivery_ids
    n_deliv = len(deliveries)

    min_out_d: Dict[int, float] = {}
    min_out_r: Dict[int, float] = {}
    for u in inst.node_ids:
        ds = [
            inst.dist_matrix[(u, v)]
            for v in inst.node_ids
            if u != v and not math.isinf(inst.dist_matrix[(u, v)])
        ]
        rs = [
            inst.risk_matrix[(u, v)]
            for v in inst.node_ids
            if u != v and not math.isinf(inst.risk_matrix[(u, v)])
        ]
        min_out_d[u] = min(ds) if ds else 1e9
        min_out_r[u] = min(rs) if rs else 1e9

    global_d = min(min_out_d.values()) if min_out_d else 0.0
    global_r = min(min_out_r.values()) if min_out_r else 0.0

    archive: List[dict] = []
    visited = set()
    current_order: List[int] = []
    completed_exact = True
    nodes_expanded = 0
    branches_pruned = 0

    def can_prune(acc_d: float, acc_r: float, remaining: int, curr: int) -> bool:
        lb_d = acc_d + remaining * global_d + min_out_d.get(curr, 0.0)
        lb_r = acc_r + remaining * global_r + min_out_r.get(curr, 0.0)
        for sol in archive:
            if sol["distance"] <= lb_d + 1e-9 and sol["risk"] <= lb_r + 1e-9:
                if sol["distance"] < lb_d - 1e-9 or sol["risk"] < lb_r - 1e-9:
                    return True
        return False

    def dfs(curr: int, acc_d: float, acc_r: float) -> None:
        nonlocal completed_exact, nodes_expanded, branches_pruned
        if time.perf_counter() - t0 >= time_limit_sec:
            completed_exact = False
            return
        if len(current_order) == n_deliv:
            ok, metrics = evaluate_order(inst, current_order)
            if ok:
                archive.append(metrics)
                archive[:] = non_dominated_front(archive)
            return

        rem = n_deliv - len(current_order)
        if can_prune(acc_d, acc_r, rem, curr):
            branches_pruned += 1
            return

        nodes_expanded += 1
        for nxt in deliveries:
            if nxt in visited:
                continue
            d = inst.dist_matrix[(curr, nxt)]
            r = inst.risk_matrix[(curr, nxt)]
            if math.isinf(d):
                continue
            visited.add(nxt)
            current_order.append(nxt)
            dfs(nxt, acc_d + d, acc_r + r)
            current_order.pop()
            visited.remove(nxt)

    dfs(inst.hub_id, 0.0, 0.0)
    elapsed = time.perf_counter() - t0
    front = non_dominated_front(archive)

    return {
        "algorithm": "exact_bb",
        "elapsed_sec": round(elapsed, 6),
        "exact_completed": completed_exact,
        "attribution": build_attribution_report(
            inst,
            elapsed,
            {
                "nodes_expanded": nodes_expanded,
                "branches_pruned": branches_pruned,
                "feasible_routes_found": len(front),
            },
            front,
        ),
        "pareto_front": front,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Branch-and-Bound multiobjetivo para rutas de drones")
    parser.add_argument("input_json", help="Ruta al JSON de entrada")
    parser.add_argument("-o", "--output", help="Ruta opcional para guardar la salida JSON")
    parser.add_argument("--time-limit", type=float, default=3.0, help="Tiempo límite en segundos")
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    inst = precompute_instance(data)
    result = solve_instance(inst, time_limit_sec=args.time_limit)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()