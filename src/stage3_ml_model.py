"""Stage 3: Feature Extraction Pipeline & LightGBM Reuse Predictor.

Implements:
1. Multi-day chronological dataset builder across Days 1, 2, and 3 for the 1,000 stratified apps:
   - Train: Day 1 (0s .. 86,400s)
   - Validation: Day 2 (86,400s .. 172,800s)
   - Test: Day 3 (172,800s .. 259,200s)
2. Vectorized causal feature extractor (`extract_features_for_stream`) computing features
   strictly from timestamps prior to `t`:
   - Last k=8 inter-arrival times (`dt_1` .. `dt_8`)
   - Summary statistics of available past inter-arrival times (`dt_mean`, `dt_std`, `dt_median`, `dt_min`, `dt_max`, `num_past_intervals`)
   - Sliding-window invocation counts (`count_last_1m`, `count_last_10m`, `count_last_60m`, `count_last_24h`)
   - Cyclical hour-of-day (`hour_sin`, `hour_cos`) and `day_of_week`
   - Categorical `trigger_code`, plus app `mem_mb`, `duration_s`, and `cold_cost_s`
3. LightGBM binary classifier (`y = 1` if reused within horizon `H = 10 minutes = 600s`):
   - `LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31)`
   - Zero future leakage across day boundaries
4. Comprehensive offline evaluation on Train (Day 1), Validation (Day 2), and Held-out Test (Day 3):
   - ROC-AUC, PR-AUC, F1, Precision, Recall, Accuracy, Brier score
   - Per-trigger performance breakdown (highlighting periodic `timer` apps vs `http`/`queue`/`event`)
   - Per-history-depth breakdown (`< k` invocations vs `>= k` invocations, motivating Stage 4 fallback)
   - Inference latency benchmark (microseconds per prediction)
   - 4-panel evaluation figure saved to `outputs/stage3/stage3_evaluation.png`
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.stage0_data import DEFAULT_DATA_DIR, MINUTE_COLS, DayDataset, load_day_full
from src.stage1_simulator import DAY_SECONDS, counts_to_events, sample_apps_stratified

DEFAULT_STAGE3_OUT = Path("outputs/stage3")

TRIGGER_CATEGORIES: list[str] = [
    "timer",
    "http",
    "queue",
    "event",
    "orchestration",
    "storage",
    "others",
    "unknown",
]
TRIGGER_TO_CODE: dict[str, int] = {name: idx for idx, name in enumerate(TRIGGER_CATEGORIES)}

K_LAGS = 8
FEATURE_NAMES: list[str] = [
    *[f"dt_{lag}" for lag in range(1, K_LAGS + 1)],
    "dt_mean",
    "dt_std",
    "dt_median",
    "dt_min",
    "dt_max",
    "num_past_intervals",
    "count_last_1m",
    "count_last_10m",
    "count_last_60m",
    "count_last_24h",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "trigger_code",
    "mem_mb",
    "duration_s",
    "cold_cost_s",
]


@dataclass
class MultiDayStream:
    """Chronological event stream and features across multiple days for a fixed set of apps."""

    app_ids: list[str]
    app_metadata: pd.DataFrame          # Indexed by HashApp (from Day 1 reference metadata)
    day_datasets: dict[int, DayDataset] # day -> DayDataset restricted to `app_ids`
    event_times: np.ndarray             # Global timestamps in seconds: Day d is [(d-1)*86400, d*86400)
    event_app_idx: np.ndarray           # Integer index into `app_ids`
    event_day: np.ndarray               # Day number (1, 2, 3, ...) for each event
    X: np.ndarray                       # Shape (N_events, N_features), float32
    y_reuse: np.ndarray                 # Binary label: 1 if next invocation (within split boundary) <= H_s
    time_to_next_s: np.ndarray          # Exact seconds to next invocation (inf if none)
    num_prior_invocations: np.ndarray   # Number of prior invocations of that app seen before `t`


def load_multiday_stratified_datasets(
    days: list[int] = [1, 2, 3],
    n_apps: int = 1000,
    seed: int = 42,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[list[str], pd.DataFrame, dict[int, DayDataset]]:
    """Select `n_apps` stratified apps on Day 1 and align their invocation tables across `days`."""
    ds_day1_full = load_day_full(d=days[0], data_dir=data_dir)
    ds_day1_sample = sample_apps_stratified(ds_day1_full, n_apps=n_apps, seed=seed)

    app_ids = ds_day1_sample.invocations_per_app.index.astype(str).tolist()
    ref_metadata = ds_day1_sample.app_metadata.loc[app_ids].copy()

    day_datasets: dict[int, DayDataset] = {days[0]: ds_day1_sample}
    for d in days[1:]:
        inv_path = data_dir / f"invocations_per_function_md.anon.d{d:02d}.csv"
        inv_df = pd.read_csv(inv_path)
        app_inv = inv_df.groupby("HashApp", sort=True)[MINUTE_COLS].sum()
        # Reindex to the exact 1,000 apps selected on Day 1 (apps inactive on day d get 0s)
        aligned_inv = app_inv.reindex(app_ids, fill_value=0).astype(np.int64)
        day_meta = ref_metadata.copy()
        inv_mat = aligned_inv.to_numpy(dtype=np.int64)
        day_meta["total_invocations"] = inv_mat.sum(axis=1)
        day_meta["active_minutes"] = (inv_mat > 0).sum(axis=1)
        day_datasets[d] = DayDataset(day=d, invocations_per_app=aligned_inv, app_metadata=day_meta)

    return app_ids, ref_metadata, day_datasets


def build_multiday_feature_stream(
    days: list[int] = [1, 2, 3],
    n_apps: int = 1000,
    horizon_s: float = 600.0,
    k_lags: int = K_LAGS,
    seed: int = 42,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> MultiDayStream:
    """Build the multi-day arrival stream and compute causal features + labels for each event."""
    app_ids, ref_metadata, day_datasets = load_multiday_stratified_datasets(
        days=days, n_apps=n_apps, seed=seed, data_dir=data_dir
    )

    all_times_list: list[np.ndarray] = []
    all_app_idx_list: list[np.ndarray] = []
    all_day_list: list[np.ndarray] = []

    for d in days:
        ds_d = day_datasets[d]
        day_offset_s = float(d - 1) * DAY_SECONDS
        # Distinct deterministic seed per day so arrival offsets within each minute aren't identical across days
        t_d, a_d, _ = counts_to_events(ds_d.invocations_per_app, seed=seed + d * 100, day_offset_s=day_offset_s)
        all_times_list.append(t_d)
        all_app_idx_list.append(a_d)
        all_day_list.append(np.full(len(t_d), d, dtype=np.int32))

    event_times = np.concatenate(all_times_list)
    event_app_idx = np.concatenate(all_app_idx_list)
    event_day = np.concatenate(all_day_list)

    n_events = len(event_times)
    n_features = len(FEATURE_NAMES)
    X = np.full((n_events, n_features), np.nan, dtype=np.float32)
    y_reuse = np.zeros(n_events, dtype=np.int32)
    time_to_next_s = np.full(n_events, np.inf, dtype=np.float64)
    num_prior_invocations = np.zeros(n_events, dtype=np.int32)

    # Pre-extract static app metadata arrays
    mem_arr = ref_metadata["mem_mb"].to_numpy(dtype=np.float32)
    dur_arr = ref_metadata["duration_s"].to_numpy(dtype=np.float32)
    cost_arr = ref_metadata["cold_cost_s"].to_numpy(dtype=np.float32)
    trig_arr = np.array(
        [TRIGGER_TO_CODE.get(str(t), TRIGGER_TO_CODE["unknown"]) for t in ref_metadata["trigger"]],
        dtype=np.float32,
    )

    # Group event indices by app_idx for fast vectorized per-app causal extraction
    order_by_app = np.argsort(event_app_idx, kind="mergesort")
    sorted_apps = event_app_idx[order_by_app]
    split_points = np.flatnonzero(np.diff(sorted_apps) != 0) + 1
    app_event_groups = np.split(order_by_app, split_points)
    unique_active_apps = sorted_apps[np.r_[0, split_points]]

    for a_idx, ev_indices in zip(unique_active_apps, app_event_groups):
        a_idx_int = int(a_idx)
        n_a = len(ev_indices)
        if n_a == 0:
            continue

        t_a = event_times[ev_indices]  # Guaranteed sorted chronologically
        d_a = event_day[ev_indices]
        diffs = np.diff(t_a)           # length n_a - 1

        # 1. Causal lag features: dt_1 .. dt_k (strictly from past arrivals < t)
        lag_mat = np.full((n_a, k_lags), np.nan, dtype=np.float32)
        for lag in range(1, k_lags + 1):
            if n_a > lag:
                lag_mat[lag:, lag - 1] = diffs[: n_a - lag].astype(np.float32)

        X[ev_indices, 0:k_lags] = lag_mat

        # 2. Summary statistics across available past intervals (rows with >= 1 past interval)
        prior_counts = np.arange(n_a, dtype=np.int32)
        num_prior_invocations[ev_indices] = prior_counts
        avail_intervals = np.minimum(prior_counts, k_lags).astype(np.float32)

        dt_mean = np.full(n_a, np.nan, dtype=np.float32)
        dt_std = np.full(n_a, np.nan, dtype=np.float32)
        dt_median = np.full(n_a, np.nan, dtype=np.float32)
        dt_min = np.full(n_a, np.nan, dtype=np.float32)
        dt_max = np.full(n_a, np.nan, dtype=np.float32)

        if n_a > 1:
            valid_lags = lag_mat[1:]
            dt_mean[1:] = np.nanmean(valid_lags, axis=1)
            dt_std[1:] = np.nanstd(valid_lags, axis=1)
            dt_median[1:] = np.nanmedian(valid_lags, axis=1)
            dt_min[1:] = np.nanmin(valid_lags, axis=1)
            dt_max[1:] = np.nanmax(valid_lags, axis=1)

        X[ev_indices, k_lags + 0] = dt_mean
        X[ev_indices, k_lags + 1] = dt_std
        X[ev_indices, k_lags + 2] = dt_median
        X[ev_indices, k_lags + 3] = dt_min
        X[ev_indices, k_lags + 4] = dt_max
        X[ev_indices, k_lags + 5] = avail_intervals

        # 3. Sliding-window invocation counts in [t - W, t) via vectorized binary search
        idx_range = np.arange(n_a, dtype=np.int32)
        c_1m = idx_range - np.searchsorted(t_a, t_a - 60.0, side="left")
        c_10m = idx_range - np.searchsorted(t_a, t_a - 600.0, side="left")
        c_60m = idx_range - np.searchsorted(t_a, t_a - 3600.0, side="left")
        c_24h = idx_range - np.searchsorted(t_a, t_a - 86400.0, side="left")

        X[ev_indices, k_lags + 6] = c_1m.astype(np.float32)
        X[ev_indices, k_lags + 7] = c_10m.astype(np.float32)
        X[ev_indices, k_lags + 8] = c_60m.astype(np.float32)
        X[ev_indices, k_lags + 9] = c_24h.astype(np.float32)

        # 4. Static app & trigger metadata
        X[ev_indices, k_lags + 13] = trig_arr[a_idx_int]
        X[ev_indices, k_lags + 14] = mem_arr[a_idx_int]
        X[ev_indices, k_lags + 15] = dur_arr[a_idx_int]
        X[ev_indices, k_lags + 16] = cost_arr[a_idx_int]

        # 5. Ground-truth label `y_reuse` within each day split (no peeking across day boundaries!)
        if n_a > 1:
            same_day_next = d_a[:-1] == d_a[1:]
            next_dt = np.where(same_day_next, diffs, np.inf)
            time_to_next_s[ev_indices[:-1]] = next_dt
            y_reuse[ev_indices[:-1]] = (next_dt <= horizon_s).astype(np.int32)

    # 6. Vectorized cyclical time-of-day and day-of-week features across all events
    hour_of_day = (event_times % DAY_SECONDS) / 3600.0
    X[:, k_lags + 10] = np.sin(2.0 * np.pi * hour_of_day / 24.0).astype(np.float32)
    X[:, k_lags + 11] = np.cos(2.0 * np.pi * hour_of_day / 24.0).astype(np.float32)
    X[:, k_lags + 12] = ((event_day - 1) % 7).astype(np.float32)

    return MultiDayStream(
        app_ids=app_ids,
        app_metadata=ref_metadata,
        day_datasets=day_datasets,
        event_times=event_times,
        event_app_idx=event_app_idx,
        event_day=event_day,
        X=X,
        y_reuse=y_reuse,
        time_to_next_s=time_to_next_s,
        num_prior_invocations=num_prior_invocations,
    )


def evaluate_predictions(y_true: np.ndarray, p_pred: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute binary classification and probability calibration metrics."""
    y_hat = (p_pred >= threshold).astype(np.int32)
    return {
        "num_samples": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 5),
        "mean_predicted_prob": round(float(p_pred.mean()), 5),
        "roc_auc": round(float(roc_auc_score(y_true, p_pred)), 5),
        "pr_auc": round(float(average_precision_score(y_true, p_pred)), 5),
        "f1": round(float(f1_score(y_true, y_hat, zero_division=0)), 5),
        "precision": round(float(precision_score(y_true, y_hat, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_hat, zero_division=0)), 5),
        "accuracy": round(float(accuracy_score(y_true, y_hat)), 5),
        "brier_score": round(float(brier_score_loss(y_true, p_pred)), 5),
        "log_loss": round(float(log_loss(y_true, np.clip(p_pred, 1e-7, 1.0 - 1e-7))), 5),
    }


def evaluate_by_trigger(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    event_app_idx: np.ndarray,
    app_triggers: np.ndarray,
) -> dict[str, dict]:
    """Break down model accuracy and AUC on Held-Out Test by application trigger type."""
    ev_triggers = app_triggers[event_app_idx]
    breakdown: dict[str, dict] = {}
    for trig in sorted(np.unique(ev_triggers)):
        mask = ev_triggers == trig
        y_sub = y_true[mask]
        p_sub = p_pred[mask]
        if len(y_sub) < 10 or len(np.unique(y_sub)) < 2:
            continue
        metrics = evaluate_predictions(y_sub, p_sub)
        metrics["num_apps_in_test"] = int(len(np.unique(event_app_idx[mask])))
        breakdown[str(trig)] = metrics
    return breakdown


def evaluate_by_history_depth(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    num_prior_invocations: np.ndarray,
    k_threshold: int = K_LAGS,
) -> dict[str, dict]:
    """Compare prediction quality on cold/sparse history (< k invocations) vs rich history (>= k)."""
    result: dict[str, dict] = {}
    masks = {
        f"cold_history_lt_{k_threshold}": num_prior_invocations < k_threshold,
        f"warm_history_ge_{k_threshold}": num_prior_invocations >= k_threshold,
    }
    for label, mask in masks.items():
        if np.sum(mask) > 10 and len(np.unique(y_true[mask])) == 2:
            result[label] = evaluate_predictions(y_true[mask], p_pred[mask])
    return result


def benchmark_inference_latency(model: lgb.LGBMClassifier, X_test: np.ndarray) -> dict:
    """Measure LightGBM prediction latency in microseconds per decision."""
    n_test = len(X_test)
    # 1. Batch prediction latency (amortized per decision when cached on access)
    t0 = time.perf_counter()
    _ = model.predict_proba(X_test)[:, 1]
    batch_total_s = time.perf_counter() - t0
    amortized_us = (batch_total_s / max(1, n_test)) * 1e6

    # 2. Mini-batch (64 events) and single-event online inference using booster.predict
    booster = model.booster_
    sample_rows = X_test[: min(2000, n_test)]

    t0 = time.perf_counter()
    for i in range(0, len(sample_rows), 64):
        _ = booster.predict(sample_rows[i : i + 64])
    minibatch_us = ((time.perf_counter() - t0) / len(sample_rows)) * 1e6

    single_rows = X_test[: min(500, n_test)]
    t0 = time.perf_counter()
    for i in range(len(single_rows)):
        _ = booster.predict(single_rows[i : i + 1])
    single_call_us = ((time.perf_counter() - t0) / len(single_rows)) * 1e6

    return {
        "batch_total_events": int(n_test),
        "batch_total_time_s": round(float(batch_total_s), 4),
        "amortized_batch_us_per_decision": round(float(amortized_us), 3),
        "minibatch_64_us_per_decision": round(float(minibatch_us), 3),
        "single_online_call_us_per_decision": round(float(single_call_us), 3),
    }


def plot_stage3_evaluation(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    trigger_breakdown: dict[str, dict],
    feature_importance_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Generate a 4-panel diagnostic evaluation figure for Stage 3."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=140)
    fig.suptitle(
        "Stage 3: LightGBM Reuse Predictor Evaluation (Train=Day 1, Val=Day 2, Test=Day 3, H=10 min)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: ROC and Precision-Recall Curves on Validation (Day 2) & Test (Day 3)
    ax = axes[0, 0]
    fpr_val, tpr_val, _ = roc_curve(y_val, p_val)
    fpr_test, tpr_test, _ = roc_curve(y_test, p_test)
    auc_val = roc_auc_score(y_val, p_val)
    auc_test = roc_auc_score(y_test, p_test)
    ax.plot(fpr_val, tpr_val, color="#2a9d8f", lw=2, ls="--", label=f"Validation Day 2 (ROC-AUC = {auc_val:.4f})")
    ax.plot(fpr_test, tpr_test, color="#1f77b4", lw=2.2, label=f"Held-Out Test Day 3 (ROC-AUC = {auc_test:.4f})")
    ax.plot([0, 1], [0, 1], color="#888888", ls=":", lw=1.2, label="Random Guess (0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("1. ROC Curve on Future Unseen Days (Days 2 & 3)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="lower right")

    # Panel 2: Per-Trigger Performance on Held-Out Test Day 3 (ROC-AUC & F1)
    ax = axes[0, 1]
    trigs = list(trigger_breakdown.keys())
    aucs = [trigger_breakdown[t]["roc_auc"] for t in trigs]
    f1s = [trigger_breakdown[t]["f1"] for t in trigs]
    pr_aucs = [trigger_breakdown[t]["pr_auc"] for t in trigs]
    x = np.arange(len(trigs))
    width = 0.27
    ax.bar(x - width, aucs, width, label="ROC-AUC", color="#2b5c8f")
    ax.bar(x, pr_aucs, width, label="PR-AUC", color="#2a9d8f")
    ax.bar(x + width, f1s, width, label="F1 Score", color="#e07a5f")
    ax.set_xticks(x)
    ax.set_xticklabels(trigs, rotation=20, ha="right")
    ax.set_ylim(0.5, 1.03)
    ax.set_ylabel("Score")
    ax.set_title("2. Test Performance by Trigger Type (Day 3)")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(loc="lower right")

    # Panel 3: Probability Calibration / Reliability Curve (Day 3 Test)
    ax = axes[1, 0]
    prob_true, prob_pred = calibration_curve(y_test, p_test, n_bins=10, strategy="uniform")
    ax.plot(prob_pred, prob_true, marker="o", lw=2, color="#9b2226", label="LightGBM Predicted p_reuse (Day 3)")
    ax.plot([0, 1], [0, 1], ls="--", color="#555555", lw=1.3, label="Perfectly Calibrated")
    ax.set_xlabel("Mean Predicted Reuse Probability (p_reuse within 10 min)")
    ax.set_ylabel("Empirical Fraction Reused Within 10 min")
    ax.set_title("3. Probability Calibration Curve (Held-Out Test Day 3)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper left")

    # Panel 4: Top-15 Feature Importances (Gain)
    ax = axes[1, 1]
    top_df = feature_importance_df.sort_values("importance_gain", ascending=True).tail(15)
    ax.barh(top_df["feature"], top_df["importance_gain_pct"], color="#3d405b")
    ax.set_xlabel("Share of Total Split Gain (%)")
    ax.set_title("4. Top-15 Features Driving Reuse Prediction (Gain %)")
    ax.grid(True, axis="x", ls="--", alpha=0.4)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def run_stage3_pipeline(
    n_apps: int = 1000,
    horizon_minutes: float = 10.0,
    seed: int = 42,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_STAGE3_OUT,
) -> dict:
    """Execute the full Stage 3 feature engineering, training, and evaluation pipeline."""
    out_dir.mkdir(parents=True, exist_ok=True)
    horizon_s = float(horizon_minutes) * 60.0

    t0 = time.perf_counter()
    print(f"[Stage 3] Building 3-day feature stream (Days 1, 2, 3) for {n_apps} stratified apps...")
    stream = build_multiday_feature_stream(
        days=[1, 2, 3],
        n_apps=n_apps,
        horizon_s=horizon_s,
        k_lags=K_LAGS,
        seed=seed,
        data_dir=data_dir,
    )
    fe_time_s = time.perf_counter() - t0
    print(f"[Stage 3] Extracted {len(stream.event_times):,} events x {stream.X.shape[1]} features in {fe_time_s:.2f}s")

    # Strict temporal split by Day: Day 1 = Train, Day 2 = Validation, Day 3 = Test
    train_mask = stream.event_day == 1
    val_mask = stream.event_day == 2
    test_mask = stream.event_day == 3

    X_train, y_train = stream.X[train_mask], stream.y_reuse[train_mask]
    X_val, y_val = stream.X[val_mask], stream.y_reuse[val_mask]
    X_test, y_test = stream.X[test_mask], stream.y_reuse[test_mask]

    print(
        f"[Stage 3] Split sizes -> Train (Day 1): {len(y_train):,} | "
        f"Val (Day 2): {len(y_val):,} | Test (Day 3): {len(y_test):,}"
    )

    # Train LightGBM classifier exactly as specified in Stage 3 plan
    t_train0 = time.perf_counter()
    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=-1,
        importance_type="gain",
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        feature_name=FEATURE_NAMES,
        categorical_feature=["trigger_code"],
    )
    train_time_s = time.perf_counter() - t_train0
    print(f"[Stage 3] Trained LightGBM (200 trees, 31 leaves) in {train_time_s:.2f}s")

    # Predict probabilities across all 3 splits
    p_train = model.predict_proba(X_train)[:, 1]
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    train_metrics = evaluate_predictions(y_train, p_train)
    val_metrics = evaluate_predictions(y_val, p_val)
    test_metrics = evaluate_predictions(y_test, p_test)

    app_triggers = stream.app_metadata["trigger"].astype(str).to_numpy()
    trigger_breakdown = evaluate_by_trigger(
        y_test, p_test, stream.event_app_idx[test_mask], app_triggers
    )
    history_breakdown = evaluate_by_history_depth(
        y_test, p_test, stream.num_prior_invocations[test_mask], k_threshold=K_LAGS
    )
    latency_bench = benchmark_inference_latency(model, X_test)

    # Feature importance table (both gain and split counts)
    booster = model.booster_
    gains = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    total_gain = max(1e-9, float(gains.sum()))
    fi_df = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "importance_gain": gains,
            "importance_gain_pct": gains / total_gain * 100.0,
            "importance_splits": splits,
        }
    ).sort_values("importance_gain", ascending=False)

    # Save artifacts for Stage 3 inspection and Stage 4 policy integration
    model_path = out_dir / "stage3_lgbm_model.joblib"
    joblib.dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
            "horizon_s": horizon_s,
            "k_lags": K_LAGS,
            "app_ids": stream.app_ids,
        },
        model_path,
    )

    fi_csv_path = out_dir / "stage3_feature_importances.csv"
    fi_df.to_csv(fi_csv_path, index=False)

    trig_csv_path = out_dir / "stage3_test_by_trigger.csv"
    pd.DataFrame.from_dict(trigger_breakdown, orient="index").index.name = "trigger"
    trig_df = pd.DataFrame.from_dict(trigger_breakdown, orient="index")
    trig_df.index.name = "trigger"
    trig_df.to_csv(trig_csv_path)

    # Save cached test-day predictions so Stage 4 can run instantaneously on Day 3 (and Day 1)
    preds_npz_path = out_dir / "stage3_predictions_days123.npz"
    np.savez_compressed(
        preds_npz_path,
        p_train_day1=p_train.astype(np.float32),
        p_val_day2=p_val.astype(np.float32),
        p_test_day3=p_test.astype(np.float32),
        num_prior_day1=stream.num_prior_invocations[train_mask],
        num_prior_day2=stream.num_prior_invocations[val_mask],
        num_prior_day3=stream.num_prior_invocations[test_mask],
    )

    plot_path = out_dir / "stage3_evaluation.png"
    plot_stage3_evaluation(y_val, p_val, y_test, p_test, trigger_breakdown, fi_df, plot_path)

    summary = {
        "config": {
            "horizon_minutes": horizon_minutes,
            "horizon_s": horizon_s,
            "k_lags": K_LAGS,
            "num_features": len(FEATURE_NAMES),
            "feature_names": FEATURE_NAMES,
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "num_apps": len(stream.app_ids),
            "feature_extraction_time_s": round(float(fe_time_s), 3),
            "training_time_s": round(float(train_time_s), 3),
        },
        "splits": {
            "train_day1": train_metrics,
            "validation_day2": val_metrics,
            "test_day3": test_metrics,
        },
        "test_day3_by_trigger": trigger_breakdown,
        "test_day3_by_history_depth": history_breakdown,
        "inference_latency": latency_bench,
        "top_10_features_by_gain_pct": [
            {
                "feature": str(row["feature"]),
                "gain_pct": round(float(row["importance_gain_pct"]), 2),
                "splits": int(row["importance_splits"]),
            }
            for _, row in fi_df.head(10).iterrows()
        ],
    }

    summary_path = out_dir / "stage3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[Stage 3] Model saved to {model_path}")
    print(f"[Stage 3] Predictions saved to {preds_npz_path}")
    print(f"[Stage 3] Summary saved to {summary_path}")
    print(f"[Stage 3] Evaluation plot saved to {plot_path}")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3 feature engineering and LightGBM training.")
    parser.add_argument("--n-apps", type=int, default=1000)
    parser.add_argument("--horizon-minutes", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE3_OUT)
    args = parser.parse_args()

    run_stage3_pipeline(
        n_apps=args.n_apps,
        horizon_minutes=args.horizon_minutes,
        seed=args.seed,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
