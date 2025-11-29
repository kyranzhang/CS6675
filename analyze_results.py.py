#!/usr/bin/env python3
"""
Analyze simulation logs and compute summary metrics.

Expected input: a CSV file with columns:
    method, time, request_id, server, predicted_ms, actual_ms, load, pressure, cpu_ms

You can adjust column names or remove unused fields as needed.
"""

import csv
import math
import statistics
from collections import defaultdict, Counter
from typing import List, Dict, Any


# ---------- Helpers ----------

def read_log(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert fields safely
            r = {
                "method": row.get("method", "").strip(),
                "time": float(row.get("time", 0.0)),
                "request_id": row.get("request_id", ""),
                "server": row.get("server", "").strip(),
                "predicted_ms": _to_float(row.get("predicted_ms")),
                "actual_ms": _to_float(row.get("actual_ms")),
                "load": _to_float(row.get("load")),
                "pressure": _to_float(row.get("pressure")),
                "cpu_ms": _to_float(row.get("cpu_ms")),
            }
            rows.append(r)
    return rows


def _to_float(val) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def percentile(values: List[float], p: float) -> float:
    """Compute p-th percentile (p between 0 and 100)."""
    if not values:
        return float("nan")
    vals = sorted(values)
    k = (len(vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return vals[int(k)]
    d0 = vals[f] * (c - k)
    d1 = vals[c] * (k - f)
    return d0 + d1


# ---------- Metric Computation ----------

def compute_metrics_for_method(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    # Filter out rows with missing actual latency
    valid = [r for r in rows if not math.isnan(r["actual_ms"])]
    if not valid:
        return {}

    # 1) Average response time
    actuals = [r["actual_ms"] for r in valid]
    avg_rt = statistics.mean(actuals)

    # 2) P95 latency
    p95_rt = percentile(actuals, 95)

    # 3) Load skew: max requests per server / min requests per server
    server_counts = Counter(r["server"] for r in valid if r["server"])
    if server_counts:
        max_load = max(server_counts.values())
        min_load = min(server_counts.values())
        load_skew = max_load / min_load if min_load > 0 else float("inf")
    else:
        load_skew = float("nan")

    # 4) Conflict rate:
    # define conflict as: in a small time window, more than X% of requests go to the same server
    # here we use simple fixed window size in seconds
    window_size = 0.5  # half-second windows; adjust as needed
    conflicts = 0
    windows = 0

    # group by time window
    by_window: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in valid:
        w = int(r["time"] // window_size)
        by_window[w].append(r)

    for w, reqs in by_window.items():
        if len(reqs) < 2:
            continue
        windows += 1
        counts = Counter(r["server"] for r in reqs if r["server"])
        if not counts:
            continue
        max_share = max(counts.values()) / len(reqs)
        # consider it a conflict if more than 60% hit the same server
        if max_share >= 0.6:
            conflicts += 1

    conflict_rate = conflicts / windows if windows > 0 else float("nan")

    # 5) Prediction error (for AI methods that have predicted_ms)
    preds = [r["predicted_ms"] for r in valid if not math.isnan(r["predicted_ms"])]
    if preds:
        mae = statistics.mean(abs(p - a) for p, a in zip(preds, actuals[:len(preds)]))
    else:
        mae = float("nan")

    # 6) CPU overhead (if cpu_ms logged)
    cpu_vals = [r["cpu_ms"] for r in valid if not math.isnan(r["cpu_ms"])]
    if cpu_vals:
        avg_cpu = statistics.mean(cpu_vals)
    else:
        avg_cpu = float("nan")

    return {
        "avg_rt_ms": avg_rt,
        "p95_ms": p95_rt,
        "load_skew": load_skew,
        "conflict_rate": conflict_rate,
        "mae_ms": mae,
        "cpu_ms": avg_cpu,
    }


def summarize_by_method(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        m = r["method"] or "unknown"
        by_method[m].append(r)

    summary = {}
    for method, m_rows in by_method.items():
        summary[method] = compute_metrics_for_method(m_rows)
    return summary


# ---------- Pretty Printing ----------

def print_summary(summary: Dict[str, Dict[str, float]]) -> None:
    header = (
        f"{'Method':30s} | {'Avg RT (ms)':>10s} | {'P95 (ms)':>8s} | "
        f"{'LoadSkew':>8s} | {'Conflict':>8s} | {'MAE (ms)':>9s} | {'CPU (ms)':>9s}"
    )
    print(header)
    print("-" * len(header))

    for method, m in summary.items():
        avg_rt = m.get("avg_rt_ms", float("nan"))
        p95 = m.get("p95_ms", float("nan"))
        skew = m.get("load_skew", float("nan"))
        conflict = m.get("conflict_rate", float("nan"))
        mae = m.get("mae_ms", float("nan"))
        cpu = m.get("cpu_ms", float("nan"))

        def fmt(x, digits=1):
            return f"{x:.{digits}f}" if not math.isnan(x) and not math.isinf(x) else "--"

        print(
            f"{method:30s} | "
            f"{fmt(avg_rt):>10s} | "
            f"{fmt(p95):>8s} | "
            f"{fmt(skew):>8s} | "
            f"{fmt(conflict, 2):>8s} | "
            f"{fmt(mae):>9s} | "
            f"{fmt(cpu):>9s}"
        )


# ---------- Main ----------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze simulation log CSV.")
    parser.add_argument("logfile", help="Path to requests_log.csv")
    args = parser.parse_args()

    rows = read_log(args.logfile)
    if not rows:
        print("No rows found. Check your CSV file.")
        return

    summary = summarize_by_method(rows)
    print_summary(summary)


if __name__ == "__main__":
    main()
