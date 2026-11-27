"""Stage 5: Ablation Studies, Prediction-Error Robustness, and Cost-Model Sensitivity.

Implements:
1. Feature Group & Safe-Fallback Ablation Study (Held-Out Test Day 3, M = 25 GB):
   - Full Model (all 25 features + k=8 safe fallback)
   - Ablation 1: No Inter-Arrival Lags & Stats (remove dt_1..dt_8, dt_mean..dt_max, num_past_intervals)
   - Ablation 2: No Sliding-Window Counts (remove count_last_1m..24h)
   - Ablation 3: No Time-of-Day Features (remove hour_sin, hour_cos, day_of_week)
   - Ablation 4: No App & Trigger Metadata (remove trigger_code, mem_mb, duration_s, cold_cost_s)
   - Ablation 5: No Safe Fallback (k_fallback = 0; apply ML score even when prior history < 8)

2. Prediction-Error / Noise Robustness Study (Held-Out Test Day 3, M = 25 GB):
   - Perturbs predicted log-inter-arrival time and logit(p_reuse) with Gaussian noise
     sigma in {0.0, 0.25, 0.5, 1.0, 1.5, 2.5}, plus a 100% Random predictor.
   - Measures how gracefully LA-GD (Rate-Weighted) degrades relative to W-TinyLFU,
     Greedy-Dual (FaasCache), and LRU.

3. Cold-Start Cost Model Sensitivity Analysis (Held-Out Test Day 3 across Low, Medium,
   High, and Heterogeneous High-Variance container initialization cost models):
   - Evaluates LRU, W-TinyLFU, Greedy-Dual (FaasCache), LA-GD (Rate-Weighted), and
     Belady (Offline) across M in {10, 25, 50} GB under each cost model.

4. Generates `outputs/stage5/stage5_summary.json`, CSV tables, and the 4-panel
   figure `outputs/stage5/stage5_ablations_and_sensitivity.png`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.stage0_data import COLD_START_PRESETS, DEFAULT_DATA_DIR
from src.stage1_simulator import DAY_SECONDS, ContainerSimulator
from src.stage2_baselines import BeladyPolicy, GreedyDualPolicy, LRUPolicy, WTinyLFUPolicy
from src.stage3_ml_model import (
    DEFAULT_STAGE3_OUT,
    FEATURE_NAMES,
    K_LAGS,
    MultiDayStream,
    build_multiday_feature_stream,
)
from src.stage4_policy import (
    DEFAULT_STAGE4_OUT,
    RateWeightedLAGDPolicy,
    train_or_load_stage4_predictions,
)

DEFAULT_STAGE5_OUT = Path("outputs/stage5")

FEATURE_GROUPS: dict[str, list[str]] = {
    "inter_arrival_lags_and_stats": [
        *[f"dt_{lag}" for lag in range(1, K_LAGS + 1)],
        "dt_mean",
        "dt_std",
        "dt_median",
        "dt_min",
        "dt_max",
        "num_past_intervals",
    ],
    "sliding_window_counts": [
        "count_last_1m",
        "count_last_10m",
        "count_last_60m",
        "count_last_24h",
    ],
    "time_of_day": [
        "hour_sin",
        "hour_cos",
        "day_of_week",
    ],
    "app_and_trigger_metadata": [
        "trigger_code",
        "mem_mb",
        "duration_s",
        "cold_cost_s",
    ],
}


def train_and_predict_subset(
    stream: MultiDayStream,
    keep_feature_names: list[str],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train LightGBM classifier & regressor on Day 1 using only `keep_feature_names` and predict on Day 3."""
    col_indices = [FEATURE_NAMES.index(fn) for fn in keep_feature_names]
    tr_mask = stream.event_day == 1
    te_mask = stream.event_day == 3

    X_tr = stream.X[tr_mask][:, col_indices]
    y_tr_cls = stream.y_reuse[tr_mask]
    y_tr_reg = np.log1p(np.minimum(stream.time_to_next_s[tr_mask], DAY_SECONDS))

    X_te = stream.X[te_mask][:, col_indices]
    y_te_cls = stream.y_reuse[te_mask]
    y_te_reg = np.log1p(np.minimum(stream.time_to_next_s[te_mask], DAY_SECONDS))

    cat_feats = ["trigger_code"] if "trigger_code" in keep_feature_names else "auto"

    clf = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(X_tr, y_tr_cls, feature_name=keep_feature_names, categorical_feature=cat_feats)
    p_test = clf.predict_proba(X_te)[:, 1].astype(np.float64)
    auc_test = float(roc_auc_score(y_te_cls, p_test))

    reg = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    reg.fit(X_tr, y_tr_reg, feature_name=keep_feature_names, categorical_feature=cat_feats)
    pred_log_dt = np.clip(reg.predict(X_te), 0.0, np.log1p(DAY_SECONDS))
    mae_log_test = float(np.mean(np.abs(pred_log_dt - y_te_reg)))
    pred_dt_test = np.expm1(pred_log_dt).astype(np.float64)

    return p_test, pred_dt_test, auc_test, mae_log_test


def run_ablation_study(
    stream: MultiDayStream,
    sim_day3: ContainerSimulator,
    p_full: np.ndarray,
    dt_full: np.ndarray,
    prior_day3: np.ndarray,
    memory_capacity_gb: float = 25.0,
    seed: int = 42,
) -> list[dict]:
    """Run the 5 feature/component ablations at M = 25 GB on Held-Out Test Day 3."""
    m_mb = memory_capacity_gb * 1024.0
    te_mask = stream.event_day == 3
    y_te_cls = stream.y_reuse[te_mask]
    y_te_reg = np.log1p(np.minimum(stream.time_to_next_s[te_mask], DAY_SECONDS))
    ds_day3 = stream.day_datasets[3]

    full_auc = float(roc_auc_score(y_te_cls, p_full))
    full_mae = float(np.mean(np.abs(np.log1p(dt_full) - y_te_reg)))

    ablation_rows: list[dict] = []

    # 0. Full LA-GD (Rate-Weighted) with all 25 features and k=8 safe fallback
    pol_full = RateWeightedLAGDPolicy(
        ds_day3.app_metadata, p_full, dt_full, prior_day3, k_fallback=K_LAGS, name="Full LA-GD (All Features)"
    )
    res_full = sim_day3.run(pol_full, memory_capacity_mb=m_mb, collect_per_app=False)
    base_lat = res_full.total_cold_start_latency_s
    base_cs = res_full.cold_starts

    ablation_rows.append(
        {
            "variant": "Full LA-GD (All Features + Fallback)",
            "removed_group": "none",
            "num_features": len(FEATURE_NAMES),
            "k_fallback": K_LAGS,
            "test_roc_auc": round(full_auc, 5),
            "test_log_dt_mae": round(full_mae, 4),
            "cold_starts": int(res_full.cold_starts),
            "cold_start_rate": round(float(res_full.cold_start_rate), 6),
            "total_cold_start_latency_s": round(float(res_full.total_cold_start_latency_s), 2),
            "delta_cold_starts_vs_full": 0,
            "delta_latency_s_vs_full": 0.0,
            "delta_latency_pct_vs_full": 0.0,
        }
    )
    print(
        f"  [Ablation: Full Model                 ] CS Rate={res_full.cold_start_rate*100:6.2f}% | "
        f"Cold Lat={res_full.total_cold_start_latency_s:9.1f}s | AUC={full_auc:.4f} | MAE={full_mae:.4f}",
        flush=True,
    )

    # 1-4. Feature group removals
    pretty_labels = {
        "inter_arrival_lags_and_stats": "- Inter-Arrival Lags & Stats",
        "sliding_window_counts": "- Sliding-Window Counts",
        "time_of_day": "- Time-of-Day Encodings",
        "app_and_trigger_metadata": "- App & Trigger Metadata",
    }
    for group_key, removed_cols in FEATURE_GROUPS.items():
        keep_cols = [fn for fn in FEATURE_NAMES if fn not in removed_cols]
        p_ab, dt_ab, auc_ab, mae_ab = train_and_predict_subset(stream, keep_cols, seed=seed)
        label = pretty_labels[group_key]
        pol_ab = RateWeightedLAGDPolicy(
            ds_day3.app_metadata, p_ab, dt_ab, prior_day3, k_fallback=K_LAGS, name=label
        )
        res_ab = sim_day3.run(pol_ab, memory_capacity_mb=m_mb, collect_per_app=False)
        d_lat = res_ab.total_cold_start_latency_s - base_lat
        d_pct = (d_lat / max(1e-9, base_lat)) * 100.0
        ablation_rows.append(
            {
                "variant": label,
                "removed_group": group_key,
                "num_features": len(keep_cols),
                "k_fallback": K_LAGS,
                "test_roc_auc": round(auc_ab, 5),
                "test_log_dt_mae": round(mae_ab, 4),
                "cold_starts": int(res_ab.cold_starts),
                "cold_start_rate": round(float(res_ab.cold_start_rate), 6),
                "total_cold_start_latency_s": round(float(res_ab.total_cold_start_latency_s), 2),
                "delta_cold_starts_vs_full": int(res_ab.cold_starts - base_cs),
                "delta_latency_s_vs_full": round(float(d_lat), 2),
                "delta_latency_pct_vs_full": round(float(d_pct), 3),
            }
        )
        print(
            f"  [Ablation: {label:27s}] CS Rate={res_ab.cold_start_rate*100:6.2f}% | "
            f"Cold Lat={res_ab.total_cold_start_latency_s:9.1f}s ({d_pct:+.2f}%) | "
            f"AUC={auc_ab:.4f} | MAE={mae_ab:.4f}",
            flush=True,
        )

    # 5. No Safe Fallback (k_fallback = 0)
    pol_nofb = RateWeightedLAGDPolicy(
        ds_day3.app_metadata, p_full, dt_full, prior_day3, k_fallback=0, name="- Safe Fallback (k=0)"
    )
    res_nofb = sim_day3.run(pol_nofb, memory_capacity_mb=m_mb, collect_per_app=False)
    d_lat_fb = res_nofb.total_cold_start_latency_s - base_lat
    d_pct_fb = (d_lat_fb / max(1e-9, base_lat)) * 100.0
    ablation_rows.append(
        {
            "variant": "- Safe Fallback (k=0)",
            "removed_group": "safe_fallback",
            "num_features": len(FEATURE_NAMES),
            "k_fallback": 0,
            "test_roc_auc": round(full_auc, 5),
            "test_log_dt_mae": round(full_mae, 4),
            "cold_starts": int(res_nofb.cold_starts),
            "cold_start_rate": round(float(res_nofb.cold_start_rate), 6),
            "total_cold_start_latency_s": round(float(res_nofb.total_cold_start_latency_s), 2),
            "delta_cold_starts_vs_full": int(res_nofb.cold_starts - base_cs),
            "delta_latency_s_vs_full": round(float(d_lat_fb), 2),
            "delta_latency_pct_vs_full": round(float(d_pct_fb), 3),
        }
    )
    print(
        f"  [Ablation: - Safe Fallback (k=0)      ] CS Rate={res_nofb.cold_start_rate*100:6.2f}% | "
        f"Cold Lat={res_nofb.total_cold_start_latency_s:9.1f}s ({d_pct_fb:+.2f}%)",
        flush=True,
    )

    return ablation_rows


def run_noise_robustness_study(
    ds_day3,
    sim_day3: ContainerSimulator,
    p_full: np.ndarray,
    dt_full: np.ndarray,
    prior_day3: np.ndarray,
    memory_capacity_gb: float = 25.0,
    seed: int = 42,
) -> list[dict]:
    """Add synthetic multiplicative/log-normal noise sigma to predictions and measure graceful degradation."""
    m_mb = memory_capacity_gb * 1024.0
    noise_sigmas = [0.0, 0.25, 0.50, 1.00, 1.50, 2.50]
    rows: list[dict] = []

    eps = 1e-6
    p_clipped = np.clip(p_full, eps, 1.0 - eps)
    logits = np.log(p_clipped / (1.0 - p_clipped))
    log_dt = np.log1p(dt_full)

    for idx, sigma in enumerate(noise_sigmas):
        if sigma == 0.0:
            p_noisy = p_full
            dt_noisy = dt_full
        else:
            rng = np.random.default_rng(seed + 500 + idx)
            noisy_logits = logits + rng.normal(0.0, sigma, size=len(logits))
            p_noisy = 1.0 / (1.0 + np.exp(-np.clip(noisy_logits, -20.0, 20.0)))
            noisy_log_dt = np.clip(
                log_dt + rng.normal(0.0, sigma, size=len(log_dt)),
                0.0,
                np.log1p(DAY_SECONDS),
            )
            dt_noisy = np.expm1(noisy_log_dt)

        pol = RateWeightedLAGDPolicy(
            ds_day3.app_metadata,
            p_noisy,
            dt_noisy,
            prior_day3,
            k_fallback=K_LAGS,
            name=f"LA-GD (sigma={sigma:.2f})",
        )
        res = sim_day3.run(pol, memory_capacity_mb=m_mb, collect_per_app=False)
        rows.append(
            {
                "noise_level": f"sigma={sigma:.2f}",
                "sigma": float(sigma),
                "is_random": False,
                "cold_starts": int(res.cold_starts),
                "cold_start_rate": round(float(res.cold_start_rate), 6),
                "total_cold_start_latency_s": round(float(res.total_cold_start_latency_s), 2),
                "wasted_memory_gb_hr": round(float(res.wasted_memory_gb_s / 3600.0), 2),
            }
        )
        print(
            f"  [Noise sigma={sigma:4.2f}] CS Rate={res.cold_start_rate*100:6.2f}% | "
            f"Cold Lat={res.total_cold_start_latency_s:9.1f}s",
            flush=True,
        )

    # Pure random prediction stress test (still with k=8 fallback)
    rng_rand = np.random.default_rng(seed + 999)
    p_rand = rng_rand.uniform(0.0, 1.0, size=len(p_full))
    dt_rand = np.expm1(rng_rand.uniform(0.0, np.log1p(DAY_SECONDS), size=len(dt_full)))
    pol_rand = RateWeightedLAGDPolicy(
        ds_day3.app_metadata, p_rand, dt_rand, prior_day3, k_fallback=K_LAGS, name="LA-GD (Random Preds)"
    )
    res_rand = sim_day3.run(pol_rand, memory_capacity_mb=m_mb, collect_per_app=False)
    rows.append(
        {
            "noise_level": "random",
            "sigma": 4.0,
            "is_random": True,
            "cold_starts": int(res_rand.cold_starts),
            "cold_start_rate": round(float(res_rand.cold_start_rate), 6),
            "total_cold_start_latency_s": round(float(res_rand.total_cold_start_latency_s), 2),
            "wasted_memory_gb_hr": round(float(res_rand.wasted_memory_gb_s / 3600.0), 2),
        }
    )
    print(
        f"  [Noise = Random  ] CS Rate={res_rand.cold_start_rate*100:6.2f}% | "
        f"Cold Lat={res_rand.total_cold_start_latency_s:9.1f}s",
        flush=True,
    )
    return rows


def run_cold_cost_sensitivity_study(
    ds_day3,
    t_day3: np.ndarray,
    a_day3: np.ndarray,
    p_full: np.ndarray,
    dt_full: np.ndarray,
    prior_day3: np.ndarray,
    memory_budgets_gb: list[float] = [10.0, 25.0, 50.0],
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Run sensitivity analysis over 4 cold-start cost models: low, medium, high, and heterogeneous."""
    meta = ds_day3.app_metadata.copy()
    # Add a 4th high-variance heterogeneous cost column where init cost varies strongly across apps
    # (e.g. heavy ML/Java/Python container images vs lightweight Node/Go images of similar RAM)
    rng = np.random.default_rng(seed + 777)
    app_multipliers = rng.lognormal(mean=0.0, sigma=0.85, size=len(meta))
    meta["cold_cost_heterogeneous_s"] = np.clip(
        (0.3 + 0.0025 * meta["mem_mb"]) * app_multipliers,
        0.20,
        8.00,
    )
    ds_day3.app_metadata = meta

    cost_models = [
        ("low", "cold_cost_low_s"),
        ("medium", "cold_cost_medium_s"),
        ("high", "cold_cost_high_s"),
        ("heterogeneous", "cold_cost_heterogeneous_s"),
    ]

    # Note: LRU, W-TinyLFU, and Belady (Offline) eviction decisions are cost-unaware
    # (independent of `cold_cost_col`), so their exact per-app cold-start counts at each M
    # can be simulated once per M and dot-producted with each cost model's `cold_cost_s` vector!
    sim_base = ContainerSimulator(
        ds_day3, event_times=t_day3, event_app_idx=a_day3, seed=seed, cold_cost_col="cold_cost_medium_s"
    )
    cost_unaware_policies = [
        LRUPolicy(),
        WTinyLFUPolicy(window_ratio=0.05, sketch_width=4096, reset_window=10_000),
        BeladyPolicy(t_day3, a_day3, sim_base.app_ids),
    ]
    cached_unaware_cs: dict[tuple[str, float], tuple[float, np.ndarray]] = {}
    for m_gb in memory_budgets_gb:
        m_mb = m_gb * 1024.0
        for pol in cost_unaware_policies:
            res = sim_base.run(pol, memory_capacity_mb=m_mb, collect_per_app=True)
            cached_unaware_cs[(pol.name, m_gb)] = (
                float(res.cold_start_rate),
                res.per_app_stats["cold_starts"].to_numpy(dtype=np.float64),
            )

    sensitivity_results: dict[str, list[dict]] = {}

    for model_name, cost_col in cost_models:
        cost_vec = ds_day3.app_metadata.loc[sim_base.app_ids, cost_col].to_numpy(dtype=np.float64)
        sim = ContainerSimulator(
            ds_day3,
            event_times=t_day3,
            event_app_idx=a_day3,
            seed=seed,
            cold_cost_col=cost_col,
        )
        cost_aware_policies = {
            "Greedy-Dual (FaasCache)": GreedyDualPolicy(ds_day3.app_metadata, cold_cost_col=cost_col),
            "LA-GD (Rate-Weighted)": RateWeightedLAGDPolicy(
                ds_day3.app_metadata,
                p_full,
                dt_full,
                prior_day3,
                k_fallback=K_LAGS,
                cold_cost_col=cost_col,
            ),
        }

        rows_for_model: list[dict] = []
        pol_names_ordered = [
            "LRU",
            "W-TinyLFU",
            "Greedy-Dual (FaasCache)",
            "LA-GD (Rate-Weighted)",
            "Belady (Offline)",
        ]
        for m_gb in memory_budgets_gb:
            m_mb = m_gb * 1024.0
            lru_cs_rate, lru_cs_vec = cached_unaware_cs[("LRU", m_gb)]
            lru_lat = float(np.dot(lru_cs_vec, cost_vec))

            for pname in pol_names_ordered:
                if (pname, m_gb) in cached_unaware_cs:
                    cs_rate, cs_vec = cached_unaware_cs[(pname, m_gb)]
                    tot_lat = float(np.dot(cs_vec, cost_vec))
                else:
                    res = sim.run(cost_aware_policies[pname], memory_capacity_mb=m_mb, collect_per_app=False)
                    cs_rate = float(res.cold_start_rate)
                    tot_lat = float(res.total_cold_start_latency_s)

                rel_red = (lru_lat - tot_lat) / max(1e-9, lru_lat) * 100.0
                rows_for_model.append(
                    {
                        "cost_model": model_name,
                        "memory_capacity_gb": m_gb,
                        "policy_name": pname,
                        "cold_start_rate": round(cs_rate, 6),
                        "total_cold_start_latency_s": round(tot_lat, 2),
                        "latency_reduction_vs_lru_pct": round(float(rel_red), 3),
                    }
                )
            print(
                f"  [CostModel={model_name:13s} | M={m_gb:4.0f} GB] "
                + " | ".join(
                    f"{r['policy_name']}: {r['total_cold_start_latency_s']:.0f}s ({r['latency_reduction_vs_lru_pct']:+.1f}%)"
                    for r in rows_for_model[-len(pol_names_ordered) :]
                ),
                flush=True,
            )
        sensitivity_results[model_name] = rows_for_model

    return sensitivity_results


def plot_stage5_figure(
    ablation_rows: list[dict],
    noise_rows: list[dict],
    sensitivity_results: dict[str, list[dict]],
    stage4_baselines_25gb: dict[str, float],
    out_path: Path,
) -> None:
    """Create the 4-panel Stage 5 Ablation, Robustness, and Cost-Sensitivity figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.4), dpi=140)
    fig.suptitle(
        "Stage 5: Ablation Studies, Prediction-Error Robustness & Cold-Start Cost Sensitivity (Day 03)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Feature Group & Component Ablation at M = 25 GB
    ax = axes[0, 0]
    variants = [r["variant"] for r in ablation_rows]
    lats_k = [r["total_cold_start_latency_s"] / 1e3 for r in ablation_rows]
    colors = ["#2a9d8f" if i == 0 else "#e07a5f" for i in range(len(variants))]
    y_pos = np.arange(len(variants))
    bars = ax.barh(y_pos, lats_k, color=colors, height=0.58)
    ax.axvline(
        stage4_baselines_25gb["Greedy-Dual (FaasCache)"] / 1e3,
        color="#2b5c8f",
        ls="--",
        lw=1.7,
        label="Greedy-Dual (FaasCache)",
    )
    ax.axvline(
        stage4_baselines_25gb["W-TinyLFU"] / 1e3,
        color="#f8961e",
        ls="-.",
        lw=1.7,
        label="W-TinyLFU",
    )
    ax.axvline(
        stage4_baselines_25gb["LRU"] / 1e3,
        color="#577590",
        ls=":",
        lw=1.7,
        label="LRU",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(variants, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(min(lats_k) * 0.92, max(stage4_baselines_25gb["LRU"] / 1e3 * 1.03, max(lats_k) * 1.03))
    for bar, r in zip(bars, ablation_rows):
        pct = r["delta_latency_pct_vs_full"]
        txt = "Baseline (Full)" if pct == 0 else f"{pct:+.1f}%"
        ax.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8,
            fontweight="bold" if pct == 0 else "normal",
        )
    ax.set_xlabel("Total Cold-Start Latency at M = 25 GB (×10³ seconds, lower is better)")
    ax.set_title("1. Feature Group & Safe-Fallback Ablation (M = 25 GB)")
    ax.grid(True, axis="x", ls="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)

    # Panel 2: Prediction-Error / Noise Robustness Curve at M = 25 GB
    ax = axes[0, 1]
    sigmas = [r["sigma"] for r in noise_rows]
    noise_lats_k = [r["total_cold_start_latency_s"] / 1e3 for r in noise_rows]
    ax.plot(
        sigmas,
        noise_lats_k,
        marker="o",
        lw=2.3,
        color="#d62828",
        label="LA-GD (Rate-Weighted) vs. Noise σ",
    )
    ax.axhline(
        stage4_baselines_25gb["W-TinyLFU"] / 1e3,
        color="#f8961e",
        ls="-.",
        lw=1.7,
        label=f"W-TinyLFU ({stage4_baselines_25gb['W-TinyLFU']/1e3:.1f}k s)",
    )
    ax.axhline(
        stage4_baselines_25gb["Greedy-Dual (FaasCache)"] / 1e3,
        color="#2a9d8f",
        ls="--",
        lw=1.7,
        label=f"Greedy-Dual ({stage4_baselines_25gb['Greedy-Dual (FaasCache)']/1e3:.1f}k s)",
    )
    ax.axhline(
        stage4_baselines_25gb["LRU"] / 1e3,
        color="#577590",
        ls=":",
        lw=1.7,
        label=f"LRU ({stage4_baselines_25gb['LRU']/1e3:.1f}k s)",
    )
    ax.set_xticks(sigmas)
    ax.set_xticklabels([f"{r['sigma']:.2f}" if not r["is_random"] else "Random" for r in noise_rows])
    ax.set_xlabel("Injected Prediction Noise Level σ (Log-Normal / Logit Noise)")
    ax.set_ylabel("Total Cold-Start Latency at M = 25 GB (×10³ s)")
    ax.set_title("2. Robustness to Prediction Error (M = 25 GB)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)

    # Panel 3: Cold-Start Cost Model Sensitivity at M = 25 GB (Latency Reduction % vs LRU)
    ax = axes[1, 0]
    cost_model_names = ["low", "medium", "high", "heterogeneous"]
    pol_order = ["Greedy-Dual (FaasCache)", "W-TinyLFU", "LA-GD (Rate-Weighted)", "Belady (Offline)"]
    pol_colors = {
        "Greedy-Dual (FaasCache)": "#2a9d8f",
        "W-TinyLFU": "#f8961e",
        "LA-GD (Rate-Weighted)": "#d62828",
        "Belady (Offline)": "#222222",
    }
    x = np.arange(len(cost_model_names))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(pol_order))
    for offset, pname in zip(offsets, pol_order):
        vals = []
        for cm in cost_model_names:
            match = next(
                r for r in sensitivity_results[cm]
                if r["memory_capacity_gb"] == 25.0 and r["policy_name"] == pname
            )
            vals.append(match["latency_reduction_vs_lru_pct"])
        ax.bar(x + offset, vals, width, label=pname, color=pol_colors[pname], alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(["Low Cost\n(0.25s+1ms/MB)", "Medium Cost\n(0.5s+2ms/MB)", "High Cost\n(1.0s+4ms/MB)", "Heterogeneous\n(High-Variance)"])
    ax.set_ylabel("Cold-Start Latency Reduction vs. LRU (%)")
    ax.set_title("3. Sensitivity to Cold-Start Cost Assumptions (M = 25 GB)")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 4: Sensitivity Across Memory Budgets (10, 25, 50 GB) under Heterogeneous Cold-Start Costs
    ax = axes[1, 1]
    het_rows = sensitivity_results["heterogeneous"]
    mem_pts = [10.0, 25.0, 50.0]
    for pname in ["Greedy-Dual (FaasCache)", "W-TinyLFU", "LA-GD (Rate-Weighted)", "Belady (Offline)"]:
        y_vals = [
            next(r["latency_reduction_vs_lru_pct"] for r in het_rows if r["memory_capacity_gb"] == m and r["policy_name"] == pname)
            for m in mem_pts
        ]
        lw = 2.6 if pname == "LA-GD (Rate-Weighted)" else 1.9
        marker = "*" if pname == "LA-GD (Rate-Weighted)" else "o"
        ls = "--" if pname == "Belady (Offline)" else "-"
        ax.plot(mem_pts, y_vals, label=pname, color=pol_colors[pname], marker=marker, ls=ls, lw=lw, markersize=7)
    ax.set_xticks(mem_pts)
    ax.set_xlabel("Memory Capacity M (GB)")
    ax.set_ylabel("Cold-Start Latency Reduction vs. LRU (%)")
    ax.set_title("4. Heterogeneous Init-Cost Gain Across Memory Budgets")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def run_stage5_experiments(
    n_apps: int = 1000,
    seed: int = 42,
    data_dir: Path = DEFAULT_DATA_DIR,
    stage3_dir: Path = DEFAULT_STAGE3_OUT,
    stage4_dir: Path = DEFAULT_STAGE4_OUT,
    out_dir: Path = DEFAULT_STAGE5_OUT,
) -> dict:
    """Execute all Stage 5 ablation, noise robustness, and cost sensitivity experiments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(f"[Stage 5] Building 3-day feature stream for {n_apps} stratified apps...")
    stream = build_multiday_feature_stream(days=[1, 2, 3], n_apps=n_apps, seed=seed, data_dir=data_dir)
    p_full, dt_full, prior_day3, _ = train_or_load_stage4_predictions(
        stream, stage3_dir=stage3_dir, out_dir=stage4_dir, seed=seed
    )

    te_mask = stream.event_day == 3
    ds_day3 = stream.day_datasets[3]
    t_day3 = stream.event_times[te_mask] - 2.0 * DAY_SECONDS
    a_day3 = stream.event_app_idx[te_mask]
    sim_day3 = ContainerSimulator(ds_day3, event_times=t_day3, event_app_idx=a_day3, seed=seed)

    # Load or compute baseline reference latencies at M = 25 GB on Day 3
    stage4_json = stage4_dir / "stage4_day03_results.json"
    baselines_25gb: dict[str, float] = {}
    if stage4_json.exists():
        s4_data = json.loads(stage4_json.read_text(encoding="utf-8"))
        for pname in ["LRU", "W-TinyLFU", "Greedy-Dual (FaasCache)", "Belady (Offline)"]:
            row_25 = next(r for r in s4_data["policy_sweeps"][pname] if r["memory_capacity_gb"] == 25.0)
            baselines_25gb[pname] = float(row_25["total_cold_start_latency_s"])
    else:
        for pol in [LRUPolicy(), WTinyLFUPolicy(), GreedyDualPolicy(ds_day3.app_metadata)]:
            r = sim_day3.run(pol, memory_capacity_mb=25.0 * 1024.0, collect_per_app=False)
            baselines_25gb[pol.name] = float(r.total_cold_start_latency_s)

    print("\n[Stage 5.1] Running Feature Group & Safe-Fallback Ablation Study (Day 3, M = 25 GB)...")
    ablation_rows = run_ablation_study(
        stream, sim_day3, p_full, dt_full, prior_day3, memory_capacity_gb=25.0, seed=seed
    )

    print("\n[Stage 5.2] Running Prediction-Error / Noise Robustness Study (Day 3, M = 25 GB)...")
    noise_rows = run_noise_robustness_study(
        ds_day3, sim_day3, p_full, dt_full, prior_day3, memory_capacity_gb=25.0, seed=seed
    )

    print("\n[Stage 5.3] Running Cold-Start Cost Model Sensitivity Study (Low, Medium, High, Heterogeneous)...")
    sensitivity_results = run_cold_cost_sensitivity_study(
        ds_day3, t_day3, a_day3, p_full, dt_full, prior_day3, memory_budgets_gb=[10.0, 25.0, 50.0], seed=seed
    )

    total_time_s = time.perf_counter() - t0
    summary = {
        "experiment_info": {
            "test_day": 3,
            "num_apps": sim_day3.num_apps,
            "total_invocations": int(len(t_day3)),
            "reference_memory_gb": 25.0,
            "total_runtime_s": round(total_time_s, 2),
        },
        "baselines_at_25gb_cold_latency_s": baselines_25gb,
        "ablation_study_25gb": ablation_rows,
        "noise_robustness_25gb": noise_rows,
        "cold_cost_sensitivity": sensitivity_results,
    }

    json_path = out_dir / "stage5_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.DataFrame(ablation_rows).to_csv(out_dir / "stage5_ablations_25gb.csv", index=False)
    pd.DataFrame(noise_rows).to_csv(out_dir / "stage5_noise_robustness_25gb.csv", index=False)
    flat_sens = [r for rows in sensitivity_results.values() for r in rows]
    pd.DataFrame(flat_sens).to_csv(out_dir / "stage5_cost_sensitivity.csv", index=False)

    plot_path = out_dir / "stage5_ablations_and_sensitivity.png"
    plot_stage5_figure(ablation_rows, noise_rows, sensitivity_results, baselines_25gb, plot_path)

    print(f"\n[Stage 5] Saved JSON summary to {json_path}")
    print(f"[Stage 5] Saved CSV tables to {out_dir}")
    print(f"[Stage 5] Saved 4-panel figure to {plot_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 5 ablations, robustness, and cost sensitivity.")
    parser.add_argument("--n-apps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--stage3-dir", type=Path, default=DEFAULT_STAGE3_OUT)
    parser.add_argument("--stage4-dir", type=Path, default=DEFAULT_STAGE4_OUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE5_OUT)
    args = parser.parse_args()

    run_stage5_experiments(
        n_apps=args.n_apps,
        seed=args.seed,
        data_dir=args.data_dir,
        stage3_dir=args.stage3_dir,
        stage4_dir=args.stage4_dir,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
