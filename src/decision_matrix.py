"""Weighted-sum multi-criteria scoring of compute tiers.

score_i = w_L * (L_min / L_i) + w_C * (C_min / C_i) + w_A * (A_i / A_max)

Latency and cost are "lower is better" (so use min/value); accuracy is
"higher is better" (value/max). Weights are normalised to sum to 1.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import pandas as pd


def _env_float(name: str, default: str) -> float:
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be numeric, got {raw!r}") from exc


def weights_from_env() -> Tuple[float, float, float]:
    return (
        _env_float("WEIGHT_LATENCY", "0.50"),
        _env_float("WEIGHT_COST", "0.30"),
        _env_float("WEIGHT_ACCURACY", "0.20"),
    )


class DecisionMatrixEngine:
    def __init__(self, w_latency: float = 0.50, w_cost: float = 0.30, w_accuracy: float = 0.20):
        total = w_latency + w_cost + w_accuracy
        if min(w_latency, w_cost, w_accuracy) < 0 or total <= 0:
            raise ValueError("weights must be non-negative and not all zero")
        self.w_L, self.w_C, self.w_A = w_latency / total, w_cost / total, w_accuracy / total

    def compute_scores(self, trials: List[Dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(trials)
        if df.empty:
            return df
        required = {"mean_rtt_ms", "system_cost_unit", "accuracy_score"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
        if (df[["mean_rtt_ms", "system_cost_unit", "accuracy_score"]] < 0).any().any():
            raise ValueError("latency, cost, and accuracy must be non-negative")
        pos_lat = df.loc[df["mean_rtt_ms"] > 0, "mean_rtt_ms"]
        min_lat = pos_lat.min() if not pos_lat.empty else 0.0
        df["norm_latency"] = df["mean_rtt_ms"].apply(lambda v: min_lat / v if v > 0 else 0.0)
        pos_cost = df.loc[df["system_cost_unit"] > 0, "system_cost_unit"]
        min_cost = pos_cost.min() if not pos_cost.empty else 0.0
        df["norm_cost"] = df["system_cost_unit"].apply(lambda v: min_cost / v if v > 0 else 0.0)
        max_acc = df["accuracy_score"].max()
        df["norm_accuracy"] = df["accuracy_score"] / (max_acc if max_acc > 0 else 1.0)
        df["decision_score"] = (
            self.w_L * df["norm_latency"] + self.w_C * df["norm_cost"] + self.w_A * df["norm_accuracy"]
        ).round(3)
        return df.sort_values("decision_score", ascending=False).reset_index(drop=True)
