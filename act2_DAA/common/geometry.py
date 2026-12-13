"""Operaciones geométricas 2D para intersección de segmentos y polígonos no_fly_zone"""

from __future__ import annotations

import math
from typing import List, Tuple

Point = Tuple[float, float]
Polygon = List[Point]
EPS = 1e-9


def dist_2d(a: Point, b: Point) -> float:
    """Distancia euclídea entre dos puntos 2D"""
    return math.hypot(b[0] - a[0], b[1] - a[1])


def cross(o: Point, a: Point, b: Point) -> float:
    """Producto cruz 2D"""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def on_segment(p: Point, a: Point, b: Point) -> bool:
    """Indica si el punto p yace sobre el segmento cerrado ab."""
    if abs(cross(a, b, p)) > EPS:
        return False
    return (
        min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
        and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS
    )


def segments_proper_or_overlap(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True si los segmentos p1p2 y q1q2 se cruzan o solapan"""
    o1 = cross(p1, p2, q1)
    o2 = cross(p1, p2, q2)
    o3 = cross(q1, q2, p1)
    o4 = cross(q1, q2, p2)

    if (o1 > EPS and o2 < -EPS or o1 < -EPS and o2 > EPS) and (
        o3 > EPS and o4 < -EPS or o3 < -EPS and o4 > EPS
    ):
        return True

    if abs(o1) <= EPS and on_segment(q1, p1, p2):
        return True
    if abs(o2) <= EPS and on_segment(q2, p1, p2):
        return True
    if abs(o3) <= EPS and on_segment(p1, q1, q2):
        return True
    if abs(o4) <= EPS and on_segment(p2, q1, q2):
        return True
    return False


def point_strictly_in_polygon(pt: Point, poly: Polygon) -> bool:
    """True solo si pt está estrictamente en el interior del polígono (no en borde/vértice)."""
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        if on_segment(pt, poly[i], poly[(i + 1) % n]):
            return False

    inside = False
    x, y = pt
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        dy = (yj - yi) if abs(yj - yi) > EPS else EPS
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / dy + xi):
            inside = not inside
        j = i
    return inside


def segment_is_visible(a: Point, b: Point, zones: List[Polygon]) -> bool:
    """
    Comprueba si el segmento ab es factible respecto a las zonas no_fly_zone
    Permite tocar un vértice o recorrer un borde exterior sin pasar por su interior
    """
    if dist_2d(a, b) <= EPS:
        return True

    for poly in zones:
        n = len(poly)
        if n < 3:
            continue
        for i in range(n):
            p, q = poly[i], poly[(i + 1) % n]
            if not segments_proper_or_overlap(a, b, p, q):
                continue
 
            shares_endpoint = (
                dist_2d(a, p) <= EPS or dist_2d(a, q) <= EPS or dist_2d(b, p) <= EPS or dist_2d(b, q) <= EPS
            )
            o1 = cross(a, b, p)
            o2 = cross(a, b, q)
            proper_cross = (o1 > EPS and o2 < -EPS) or (o1 < -EPS and o2 > EPS)
            if proper_cross:
                return False

                mid_pq = ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)
                if point_strictly_in_polygon(mid_pq, poly) and not shares_endpoint:
                    return False

        for frac in (0.25, 0.5, 0.75):
            sample = (a[0] + frac * (b[0] - a[0]), a[1] + frac * (b[1] - a[1]))
            if point_strictly_in_polygon(sample, poly):
                return False

    return True