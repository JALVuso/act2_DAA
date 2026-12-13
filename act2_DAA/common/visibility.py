"""Grafo de visibilidad sobre vértices de polígonos no-fly y caminos mínimos (Dijkstra)."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
import time
from typing import Dict, List, Tuple

from common.geometry import Point, Polygon, dist_2d, segment_is_visible


@dataclass
class AuxStats:
    """Métricas de uso de la visibilidad y camino mínimo auxiliar."""

    aux_time_sec: float = 0.0
    direct_visible_queries: int = 0
    detour_path_queries: int = 0
    unreachable_queries: int = 0


def build_visibility_graph(
    key_points: List[Point],
    zones: List[Polygon],
    stats: AuxStats | None = None,
) -> Tuple[List[Point], Dict[int, List[Tuple[int, float]]]]:
    """
    Une puntos clave (hub, entregas, recargas) con vértices de zonas no-fly
    y conecta pares visibles mediante aristas ponderadas por distancia euclídea.
    """
    t0 = time.perf_counter()
    vertices: List[Point] = list(key_points)
    for poly in zones:
        for pt in poly:
            if all(dist_2d(pt, existing) > 1e-7 for existing in vertices):
                vertices.append(pt)

    m = len(vertices)
    adj: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(m)}
    for i in range(m):
        for j in range(i + 1, m):
            if segment_is_visible(vertices[i], vertices[j], zones):
                d = dist_2d(vertices[i], vertices[j])
                adj[i].append((j, d))
                adj[j].append((i, d))

    if stats is not None:
        stats.aux_time_sec += time.perf_counter() - t0
    return vertices, adj


def shortest_visible_path(
    src_idx: int,
    dst_idx: int,
    vertices: List[Point],
    adj: Dict[int, List[Tuple[int, float]]],
    zones: List[Polygon] | None = None,
    stats: AuxStats | None = None,
) -> Tuple[float, List[Point], bool]:
    """
    Calcula distancia y waypoints visibles entre src_idx y dst_idx.
    Devuelve (distancia, waypoints, used_detour_aux).
    """
    t0 = time.perf_counter()
    if src_idx == dst_idx:
        if stats is not None:
            stats.direct_visible_queries += 1
            stats.aux_time_sec += time.perf_counter() - t0
        return 0.0, [vertices[src_idx]], False

    if zones is not None and segment_is_visible(vertices[src_idx], vertices[dst_idx], zones):
        d_direct = dist_2d(vertices[src_idx], vertices[dst_idx])
        if stats is not None:
            stats.direct_visible_queries += 1
            stats.aux_time_sec += time.perf_counter() - t0
        return d_direct, [vertices[src_idx], vertices[dst_idx]], False

    n = len(vertices)
    dist: List[float] = [math.inf] * n
    parent: List[int] = [-1] * n
    dist[src_idx] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, src_idx)]

    while pq:
        cur_d, u = heapq.heappop(pq)
        if cur_d > dist[u]:
            continue
        if u == dst_idx:
            break
        for v, w in adj[u]:
            nd = cur_d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))

    if math.isinf(dist[dst_idx]):
        if stats is not None:
            stats.unreachable_queries += 1
            stats.aux_time_sec += time.perf_counter() - t0
        return math.inf, [], True

    path_indices: List[int] = []
    cur = dst_idx
    while cur != -1:
        path_indices.append(cur)
        cur = parent[cur]
    path_indices.reverse()

    if stats is not None:
        stats.detour_path_queries += 1
        stats.aux_time_sec += time.perf_counter() - t0
    return dist[dst_idx], [vertices[idx] for idx in path_indices], True