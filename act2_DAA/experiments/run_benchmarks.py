"""Benchmark de 5 réplicas con tiempo medio, memoria pico, hipervolumen y diversidad."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import tracemalloc
from typing import List, Tuple

from common.model import non_dominated_front, precompute_instance
from exact_bb.solver import solve_instance as solve_exact
from geo_heuristic.solver import solve_instance as solve_geo
from metaheuristic.solver import solve_instance as solve_meta


def hypervolume_2d(front: List[dict], ref: Tuple[float, float]) -> float:
    """Hipervolumen 2D (distancia, riesgo) respecto a un punto de referencia común."""
    pts = sorted(
        [(float(s["distance"]), float(s["risk"])) for s in front if s["distance"] < ref[0] and s["risk"] < ref[1]],
        key=lambda p: p[0],
    )
    if not pts:
        return 0.0
    hv = 0.0
    prev_x = ref[0]
    best_y = ref[1]
    for x, y in reversed(pts):
        if y < best_y:
            hv += (best_y - y) * (prev_x - x)
            best_y = y
    return max(0.0, hv)


def diversity_metric(front: List[dict]) -> float:
    """Distancia euclídea media entre soluciones consecutivas en el frente (distancia, riesgo)."""
    if len(front) < 2:
        return 0.0
    pts = sorted([(float(s["distance"]), float(s["risk"])) for s in front], key=lambda p: (p[0], p[1]))
    dists = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    return sum(dists) / len(dists)


def run_benchmarks(instance_paths: List[Path], replicas: int = 5) -> dict:
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    ref_point = (3000.0, 5000.0)
    algos = ["exact_bb", "geo_heuristic", "metaheuristic"]
    summary = {"ref_point": ref_point, "replicas": replicas, "entries": []}

    for path in instance_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        inst = precompute_instance(data)
        n_deliv = len(inst.delivery_ids)

        for algo in algos:
            times: List[float] = []
            peaks_kb: List[float] = []
            hvs: List[float] = []
            divs: List[float] = []
            front_sizes: List[int] = []

            for r in range(replicas):
                seed = 1000 + r * 37 + n_deliv
                tracemalloc.start()
                if algo == "exact_bb":
                    # Límite corto en N grandes para no bloquear el benchmark completo
                    tl = 2.0 if n_deliv <= 12 else 0.5
                    out = solve_exact(inst, time_limit_sec=tl)
                elif algo == "geo_heuristic":
                    out = solve_geo(inst)
                else:
                    out = solve_meta(inst, seed=seed)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                pf = non_dominated_front(out.get("pareto_front", []))
                times.append(float(out["elapsed_sec"]))
                peaks_kb.append(peak / 1024.0)
                hvs.append(hypervolume_2d(pf, ref_point))
                divs.append(diversity_metric(pf))
                front_sizes.append(len(pf))

            summary["entries"].append(
                {
                    "instance": path.name,
                    "N": n_deliv,
                    "algorithm": algo,
                    "mean_time_sec": round(statistics.mean(times), 6),
                    "max_peak_mem_kb": round(max(peaks_kb), 2),
                    "mean_hypervolume": round(statistics.mean(hvs), 2),
                    "mean_diversity": round(statistics.mean(divs), 4),
                    "mean_front_size": round(statistics.mean(front_sizes), 2),
                }
            )

    summary_path = results_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt

        ns = sorted({e["N"] for e in summary["entries"]})

        # 1. Tiempo vs N (escala logarítmica)
        plt.figure()
        for algo in algos:
            ys = [
                next(e["mean_time_sec"] for e in summary["entries"] if e["N"] == n and e["algorithm"] == algo)
                for n in ns
            ]
            plt.plot(ns, [max(y, 1e-6) for y in ys], marker="o", label=algo)
        plt.yscale("log")
        plt.xlabel("Número de destinos (N)")
        plt.ylabel("Tiempo medio (s, escala log)")
        plt.title("Tiempo medio vs. N (5 réplicas)")
        plt.legend()
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        plt.savefig(results_dir / "time_vs_N_log.png", dpi=150)
        plt.close()

        # 2. Hipervolumen vs N
        plt.figure()
        for algo in algos:
            ys = [
                next(e["mean_hypervolume"] for e in summary["entries"] if e["N"] == n and e["algorithm"] == algo)
                for n in ns
            ]
            plt.plot(ns, ys, marker="s", label=algo)
        plt.xlabel("Número de destinos (N)")
        plt.ylabel("Hipervolumen medio")
        plt.title("Hipervolumen dominado vs. N")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(results_dir / "hypervolume_vs_N.png", dpi=150)
        plt.close()

        # 3. Diversidad vs N
        plt.figure()
        for algo in algos:
            ys = [
                next(e["mean_diversity"] for e in summary["entries"] if e["N"] == n and e["algorithm"] == algo)
                for n in ns
            ]
            plt.plot(ns, ys, marker="^", label=algo)
        plt.xlabel("Número de destinos (N)")
        plt.ylabel("Diversidad media de la frontera")
        plt.title("Diversidad de la frontera vs. N")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(results_dir / "diversity_vs_N.png", dpi=150)
        plt.close()
    except ImportError:
        print("Aviso: matplotlib no está instalado; se guardó results/benchmark_summary.json sin PNG.")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta el benchmark multiobjetivo en 5 réplicas")
    parser.add_argument(
        "--instances",
        nargs="+",
        default=[
            "data/instance_N10.json",
            "data/instance_N15.json",
            "data/instance_N20.json",
            "data/instance_N25.json",
        ],
    )
    parser.add_argument("--replicas", type=int, default=5)
    args = parser.parse_args()

    paths = [Path(p) for p in args.instances]
    res = run_benchmarks(paths, replicas=args.replicas)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()