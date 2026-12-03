"""Seeded Edge / Fog / Cloud latency *simulation*.

Per-tier latency parameters are assumptions (see TIERS), not measurements:
round-trip times are drawn from a Gaussian around each tier's base RTT and
frames are dropped with a fixed probability. Given the same seed the output is
identical, which makes the pipeline usable in CI.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .decision_matrix import DecisionMatrixEngine, weights_from_env

logger = logging.getLogger(__name__)

TIERS = [
    {"tier": "Edge (Raspberry Pi/SIMD)", "base_rtt": 14.5, "jitter": 2.1, "cost": 1.0, "acc": 0.91, "drop_rate": 0.00},
    {"tier": "Fog (Local LAN Node)", "base_rtt": 38.2, "jitter": 6.4, "cost": 2.5, "acc": 0.96, "drop_rate": 0.01},
    {"tier": "Cloud (WAN DataCenter)", "base_rtt": 112.4, "jitter": 24.8, "cost": 5.0, "acc": 0.99, "drop_rate": 0.03},
]


def simulate_frames(num_frames: int = 60, seed: Optional[int] = 42) -> pd.DataFrame:
    """One row per (tier, frame): rtt_ms, payload_bytes, dropped."""
    if num_frames <= 0:
        raise ValueError("num_frames must be > 0")
    rng = random.Random(seed)
    rows = []
    for t in TIERS:
        for f in range(num_frames):
            rows.append(
                {
                    "tier": t["tier"],
                    "frame_id": f,
                    "rtt_ms": round(max(2.0, rng.gauss(t["base_rtt"], t["jitter"])), 2),
                    "payload_bytes": 48200 + rng.randint(-800, 800),
                    "dropped": rng.random() < t["drop_rate"],
                }
            )
    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Per-tier latency statistics (delivered frames only) plus loss rate."""
    rows = []
    for t in TIERS:
        sub = raw[raw["tier"] == t["tier"]]
        ok = sub.loc[~sub["dropped"], "rtt_ms"].to_numpy()
        has_ok = len(ok) > 0
        rows.append(
            {
                "tier": t["tier"],
                "frames": len(sub),
                "mean_rtt_ms": round(float(ok.mean()), 1) if has_ok else 0.0,
                "p50_rtt_ms": round(float(np.percentile(ok, 50)), 1) if has_ok else 0.0,
                "p95_rtt_ms": round(float(np.percentile(ok, 95)), 1) if has_ok else 0.0,
                "p99_rtt_ms": round(float(np.percentile(ok, 99)), 1) if has_ok else 0.0,
                "loss_rate": round(float(sub["dropped"].mean()), 3),
                "system_cost_unit": t["cost"],
                "accuracy_score": t["acc"],
            }
        )
    return pd.DataFrame(rows)


def run_empirical_benchmark(
    num_frames: int = 60,
    output_dir: str = "results",
    seed: Optional[int] = 42,
    weights: Optional[Tuple[float, float, float]] = None,
) -> pd.DataFrame:
    """Simulate, score and save results. Returns the ranked decision matrix."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    w_l, w_c, w_a = weights if weights is not None else weights_from_env()
    logger.info("Simulating %d frames per tier (seed=%s)", num_frames, seed)

    raw = simulate_frames(num_frames, seed)
    scored = DecisionMatrixEngine(w_l, w_c, w_a).compute_scores(summarize(raw).to_dict("records"))

    raw.to_csv(out / "raw_telemetry_trials.csv", index=False)
    scored.to_csv(out / "decision_matrix_scores.csv", index=False)
    return scored
