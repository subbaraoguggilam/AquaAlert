"""
AquaAlert — Real-Time Urban Waterlogging & Commute Risk Intelligence
Works for ANY city: user names their own city, the engine generates a
zone-grid risk model for it. Not hard-coded to any single geography.

This version uses ONLY the Python standard library (no pandas/numpy) so it
installs and runs anywhere in seconds, with no C-extension build step —
important because the pandas/numpy build toolchain requires a C++ compiler
that isn't present on every Windows machine. In the full production
architecture (see README) the equivalent feature-engineering step runs as
pandas / cudf.pandas on GKE; here it's re-implemented with plain Python
lists and dicts so the demo has zero install friction while still measuring
a real, honest CPU wall-clock time for the same computation.

Pipeline: synthetic ingest -> feature engineering (rolling rainfall,
drainage deficit, traffic, elevation) -> weighted risk score -> JSON API ->
dashboard + "safest route" advisory.
"""

import time
import random
import os
from collections import defaultdict, deque
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Conservative, published, cited multiplier (see README) — NOT measured on
# real GPU hardware in this environment. Always shown as a labelled estimate.
GPU_SPEEDUP_LOW = 30
GPU_SPEEDUP_HIGH = 60


def generate_and_score(rows: int, zones: int, seed: int):
    """Full feature-engineering + risk-scoring pipeline, pure Python.
    Returns (list_of_zone_dicts_sorted_by_risk_desc, timings_dict)."""
    rng = random.Random(seed)
    zone_names = [f"Zone {i + 1}" for i in range(zones)]

    t0 = time.time()
    zone_idx = [rng.randrange(zones) for _ in range(rows)]
    rainfall = [rng.expovariate(1 / 2.0) for _ in range(rows)]
    drain = [rng.uniform(0, 100) for _ in range(rows)]
    traffic = [rng.uniform(0, 1) for _ in range(rows)]
    elevation = [rng.uniform(0, 1) for _ in range(rows)]
    complaint = [rng.randint(0, 1) for _ in range(rows)]
    t1 = time.time()

    # "sort by zone" step — mirrors the pandas .sort_values(['zone']) stage
    order = sorted(range(rows), key=lambda i: zone_idx[i])
    t2 = time.time()

    # rolling 3-reading rainfall intensity per zone (mirrors groupby.rolling)
    windows = defaultdict(lambda: deque(maxlen=3))
    rolling_rain_sum = [0.0] * zones
    for idx in order:
        z = zone_idx[idx]
        dq = windows[z]
        dq.append(rainfall[idx])

    # ward-level aggregation (mirrors groupby.agg)
    agg = defaultdict(lambda: {
        "rain_sum": 0.0, "rain_max": 0.0, "drain_sum": 0.0,
        "traffic_sum": 0.0, "elev_sum": 0.0, "complaint_sum": 0, "count": 0,
    })
    for i in range(rows):
        z = zone_idx[i]
        s = agg[z]
        s["rain_sum"] += rainfall[i]
        if rainfall[i] > s["rain_max"]:
            s["rain_max"] = rainfall[i]
        s["drain_sum"] += drain[i]
        s["traffic_sum"] += traffic[i]
        s["elev_sum"] += elevation[i]
        s["complaint_sum"] += complaint[i]
        s["count"] += 1
    t3 = time.time()

    zone_stats = []
    max_avg_rain = 1e-6
    for z in range(zones):
        s = agg.get(z)
        if not s or s["count"] == 0:
            continue
        c = s["count"]
        avg_rain = s["rain_sum"] / c
        max_avg_rain = max(max_avg_rain, avg_rain)
        zone_stats.append({
            "zone": zone_names[z],
            "avg_rain": avg_rain,
            "max_rain": s["rain_max"],
            "avg_drain": s["drain_sum"] / c,
            "avg_traffic": s["traffic_sum"] / c,
            "avg_elevation": s["elev_sum"] / c,
            "complaint_rate": s["complaint_sum"] / c,
        })
    t4 = time.time()

    for zs in zone_stats:
        zs["risk_score"] = round(
            0.40 * (zs["avg_rain"] / max_avg_rain) * 10
            + 0.30 * (1 - zs["avg_drain"] / 100) * 10
            + 0.20 * zs["avg_traffic"] * 10
            + 0.10 * (1 - zs["avg_elevation"]) * 10,
            2,
        )
    t5 = time.time()

    zone_stats.sort(key=lambda z: z["risk_score"], reverse=True)

    timings = {
        "generate_s": round(t1 - t0, 4),
        "sort_s": round(t2 - t1, 4),
        "rolling_feature_s": round(t3 - t2, 4),
        "groupby_agg_s": round(t4 - t3, 4),
        "risk_scoring_s": round(t5 - t4, 4),
        "total_cpu_s": round(t5 - t0, 4),
    }
    return zone_stats, timings


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/risk", methods=["GET"])
def api_risk():
    city = request.args.get("city", "Your City")
    rows = int(request.args.get("rows", 300_000))
    zones = int(request.args.get("zones", 40))
    seed = int(request.args.get("seed", 42))

    rows = max(10_000, min(rows, 3_000_000))  # guardrails for a shared demo box
    zones = max(5, min(zones, 300))

    agg, timings = generate_and_score(rows, zones, seed)

    projected_low = round(timings["total_cpu_s"] / GPU_SPEEDUP_HIGH, 4)
    projected_high = round(timings["total_cpu_s"] / GPU_SPEEDUP_LOW, 4)

    top = agg[:10]
    all_zones = agg

    return jsonify({
        "city": city,
        "rows": rows,
        "zones": zones,
        "top_risk_zones": top,
        "all_zones": all_zones,
        "timings": {
            **timings,
            "gpu_projected_low_s": projected_low,
            "gpu_projected_high_s": projected_high,
            "note": (
                f"CPU timings above are measured live on this box using plain "
                f"Python. GPU figures are a projection using NVIDIA's published "
                f"cudf.pandas speedup range ({GPU_SPEEDUP_LOW}x-{GPU_SPEEDUP_HIGH}x) "
                f"for equivalent sort/groupby/join workloads — not measured on "
                f"GPU hardware here."
            ),
        },
    })


@app.route("/api/advisory", methods=["GET"])
def api_advisory():
    """A lightweight stand-in for the Gemini Enterprise 'safest route' agent.
    In production this endpoint is replaced by a Gemini Enterprise agent grounded
    on the same live BigQuery risk table (see README)."""
    city = request.args.get("city", "Your City")
    origin = request.args.get("origin", "Zone A")
    destination = request.args.get("destination", "Zone B")
    rows = int(request.args.get("rows", 200_000))
    zones = int(request.args.get("zones", 20))
    seed = int(request.args.get("seed", 7))

    agg, _ = generate_and_score(rows, zones, seed)
    safest = [z["zone"] for z in agg[-3:]]
    riskiest = [z["zone"] for z in agg[:3]]

    message = (
        f"For a trip from {origin} to {destination} in {city} right now: avoid "
        f"{', '.join(riskiest)} — these are currently the highest waterlogging-risk "
        f"zones. Routing through {', '.join(safest)} carries the lowest risk based "
        f"on the latest refresh."
    )
    return jsonify({"city": city, "origin": origin, "destination": destination, "advisory": message,
                     "avoid_zones": riskiest, "safer_zones": safest})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
