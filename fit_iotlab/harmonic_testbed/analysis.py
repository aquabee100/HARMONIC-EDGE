from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compare_predictions(prediction_csv: str | Path, measured_csv: str | Path) -> dict:
    pred = pd.read_csv(prediction_csv)
    obs = pd.read_csv(measured_csv)
    df = pred.merge(obs, on=["task_id", "server"], how="inner")
    if df.empty:
        raise ValueError("no prediction/measurement rows matched")

    rho = spearmanr(
        df["pred_latency_s"].to_numpy(float),
        df["measured_end_to_end_s"].to_numpy(float),
    ).statistic

    p_hit = df["pred_met_deadline"].astype(bool)
    m_hit = df["measured_met_deadline"].astype(bool)

    return {
        "n": len(df),
        "spearman_latency": float(rho),
        "deadline_agreement": float((p_hit == m_hit).mean()),
        "pred_hit_measured_miss": int((p_hit & ~m_hit).sum()),
        "pred_miss_measured_hit": int((~p_hit & m_hit).sum()),
        "mean_pred_latency_s": float(df["pred_latency_s"].mean()),
        "mean_measured_latency_s": float(df["measured_end_to_end_s"].mean()),
        "median_abs_error_s": float(
            np.median(np.abs(df["pred_latency_s"] - df["measured_end_to_end_s"]))
        ),
    }
