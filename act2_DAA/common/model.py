"""Modelo del problema de rutas de drones, evaluación con recargas y dominancia de Pareto."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Sequence, Tuple

from common.geometry import Point, Polygon
from common.visibility import AuxStats, build_visibility_graph, shortest_visible_path


@dataclass
class PrecomputedInstance:
    name: str
    battery_capacity: float
    hub_id: int
    delivery_ids: List[int]
    recharge_ids: List[int]
    node_ids: List[int]
    positions: Dict[int, Point]
    risk_factors: Dict[int, float]
    zones: List[Polygon]
    dist_matrix: Dict[Tuple[int, int], float]
    risk_matrix: Dict[Tuple[int, int], float]
    waypoint_matrix: Dict[Tuple[int, int], List[Point]]
    detour_pair_matrix: Dict[Tuple[int, int], bool]
    aux_stats: AuxStats = field(default_factory=AuxStats)


def precompute_instance(data: dict) -> PrecomputedInstance:
    """Precalcula distancias visibles, riesgos, rodeos auxiliares y waypoints."""
    nodes = data["nodes"]
    zones: List[Polygon] = [
        [(float(pt[0]), float(pt[1])) for pt in poly]
        for poly in data.get("no_fly_zones", [])
    ]
    cap = float(data.get("battery_capacity", 150.0))

    hub_candidates = [int(n["id"]) for n in nodes if n["kind"] == "hub"]
    hub_id = hub_candidates[0] if hub_candidates else 0
    delivery_ids = [int(n["id"]) for n in nodes if n["kind"] == "delivery"]
    recharge_ids = [int(n["id"]) for n in nodes if n["kind"] == "recharge"]
    node_ids = [int(n["id"]) for n in nodes]

    positions = {int(n["id"]): (float(n["x"]), float(n["y"])) for n in nodes}
    risk_factors = {int(n["id"]): float(n.get("risk_factor", 1.0)) for n in nodes}

    aux_stats = AuxStats()
    key_points = [positions[nid] for nid in node_ids]
    vertices, adj = build_visibility_graph(key_points, zones, stats=aux_stats)

    dist_matrix: Dict[Tuple[int, int], float] = {}
    risk_matrix: Dict[Tuple[int, int], float] = {}
    waypoint_matrix: Dict[Tuple[int, int], List[Point]] = {}
    detour_pair_matrix: Dict[Tuple[int, int], bool] = {}

    for idx_u, u in enumerate(node_ids):
        for idx_v, v in enumerate(node_ids):
            if u == v:
                dist_matrix[(u, v)] = 0.0
                risk_matrix[(u, v)] = 0.0
                waypoint_matrix[(u, v)] = [positions[u]]
                detour_pair_matrix[(u, v)] = False
                continue
            d, wps, used_detour = shortest_visible_path(
                idx_u, idx_v, vertices, adj, zones=zones, stats=aux_stats
            )
            dist_matrix[(u, v)] = d
            risk_matrix[(u, v)] = d * 0.5 * (risk_factors[u] + risk_factors[v]) if not math.isinf(d) else math.inf
            waypoint_matrix[(u, v)] = wps
            detour_pair_matrix[(u, v)] = used_detour

    return PrecomputedInstance(
        name=str(data.get("name", "instance")),
        battery_capacity=cap,
        hub_id=hub_id,
        delivery_ids=delivery_ids,
        recharge_ids=recharge_ids,
        node_ids=node_ids,
        positions=positions,
        risk_factors=risk_factors,
        zones=zones,
        dist_matrix=dist_matrix,
        risk_matrix=risk_matrix,
        waypoint_matrix=waypoint_matrix,
        detour_pair_matrix=detour_pair_matrix,
        aux_stats=aux_stats,
    )


def evaluate_order(inst: PrecomputedInstance, order: Sequence[int]) -> Tuple[bool, dict]:
    """
    Evalúa una secuencia de entregas partiendo del hub y regresando al hub.
    Registra cuántos tramos usaron línea recta visible frente a rodeo auxiliar.
    """
    if len(order) != len(inst.delivery_ids) or set(order) != set(inst.delivery_ids):
        return False, {}

    battery = inst.battery_capacity
    total_dist = 0.0
    total_risk = 0.0
    stops = 0
    direct_legs = 0
    detour_legs = 0
    curr = inst.hub_id
    route_nodes: List[int] = [inst.hub_id]
    expanded_waypoints: List[Point] = [inst.positions[inst.hub_id]]

    for nxt in list(order) + [inst.hub_id]:
        d = inst.dist_matrix[(curr, nxt)]
        r = inst.risk_matrix[(curr, nxt)]
        if math.isinf(d) or d > inst.battery_capacity:
            return False, {}

        if battery < d:
            best_station = None
            for st in inst.recharge_ids:
                d1 = inst.dist_matrix[(curr, st)]
                d2 = inst.dist_matrix[(st, nxt)]
                if not math.isinf(d1) and not math.isinf(d2) and d1 <= battery and d2 <= inst.battery_capacity:
                    total_leg = d1 + d2
                    if best_station is None or total_leg < best_station[0]:
                        best_station = (total_leg, d1, d2, st)
            if best_station is None:
                return False, {}
            _, d1, d2, st = best_station
            total_dist += d1 + d2
            total_risk += inst.risk_matrix[(curr, st)] + inst.risk_matrix[(st, nxt)]
            stops += 1
            direct_legs += int(not inst.detour_pair_matrix[(curr, st)]) + int(not inst.detour_pair_matrix[(st, nxt)])
            detour_legs += int(inst.detour_pair_matrix[(curr, st)]) + int(inst.detour_pair_matrix[(st, nxt)])
            battery = inst.battery_capacity - d2
            route_nodes.extend([st, nxt])
            expanded_waypoints.extend(inst.waypoint_matrix[(curr, st)][1:])
            expanded_waypoints.extend(inst.waypoint_matrix[(st, nxt)][1:])
        else:
            total_dist += d
            total_risk += r
            battery -= d
            direct_legs += int(not inst.detour_pair_matrix[(curr, nxt)])
            detour_legs += int(inst.detour_pair_matrix[(curr, nxt)])
            route_nodes.append(nxt)
            expanded_waypoints.extend(inst.waypoint_matrix[(curr, nxt)][1:])

        curr = nxt

    return True, {
        "route": route_nodes,
        "waypoints": [[round(p[0], 3), round(p[1], 3)] for p in expanded_waypoints],
        "distance": round(total_dist, 4),
        "risk": round(total_risk, 4),
        "recharge_stops": stops,
        "direct_legs": direct_legs,
        "detour_legs": detour_legs,
    }


def build_attribution_report(
    inst: PrecomputedInstance,
    solver_elapsed_sec: float,
    extra_main_metrics: dict,
    selected_solutions: List[dict],
) -> dict:
    """Resume qué proporción del trabajo corresponde al algoritmo principal frente a auxiliares."""
    aux_sec = max(0.0, inst.aux_stats.aux_time_sec)
    main_sec = max(0.0, solver_elapsed_sec)
    total_sec = main_sec + aux_sec
    aux_share_pct = round((aux_sec / total_sec) * 100.0, 2) if total_sec > 0 else 0.0

    route_direct = sum(int(s.get("direct_legs", 0)) for s in selected_solutions)
    route_detour = sum(int(s.get("detour_legs", 0)) for s in selected_solutions)
    total_legs = route_direct + route_detour
    detour_leg_pct = round((route_detour / total_legs) * 100.0, 2) if total_legs > 0 else 0.0

    return {
        "total_elapsed_sec": round(total_sec, 6),
        "main_algorithm_sec": round(main_sec, 6),
        "aux_visibility_sec": round(aux_sec, 6),
        "aux_time_share_pct": aux_share_pct,
        "aux_graph_queries": {
            "direct_visible_pairs": inst.aux_stats.direct_visible_queries,
            "detour_dijkstra_pairs": inst.aux_stats.detour_path_queries,
            "unreachable_pairs": inst.aux_stats.unreachable_queries,
        },
        "solution_legs": {
            "direct_legs": route_direct,
            "detour_legs": route_detour,
            "detour_leg_share_pct": detour_leg_pct,
        },
        "main_algorithm_activity": extra_main_metrics,
    }

def dominates(a: dict, b: dict) -> bool:
    """Minimización sobre (distance, risk, recharge_stops)."""
    va = (a["distance"], a["risk"], a["recharge_stops"])
    vb = (b["distance"], b["risk"], b["recharge_stops"])
    return all(x <= y + 1e-9 for x, y in zip(va, vb)) and any(x < y - 1e-9 for x, y in zip(va, vb))


def non_dominated_front(solutions: List[dict]) -> List[dict]:
    """Devuelve el frente no dominado sin duplicados espejo ni vectores repetidos."""
    nd: List[dict] = []
    seen_objectives = set()
    for sol in solutions:
        if any(dominates(other, sol) for other in solutions if other is not sol):
            continue
        obj_key = (sol["distance"], sol["risk"], sol["recharge_stops"])
        if obj_key in seen_objectives:
            continue
        seen_objectives.add(obj_key)
        nd.append(sol)
    nd.sort(key=lambda s: (s["distance"], s["risk"], s["recharge_stops"]))
    return nd