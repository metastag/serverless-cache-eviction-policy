"""Stage 4: Learning-Augmented Greedy-Dual Eviction Policy & Held-Out Test Evaluation.

Implements:
1. `LearningAugmentedGreedyDualPolicy` ("LA-GD (p_reuse)"):
   Plugs LightGBM's predicted reuse probability `p_reuse` (within H = 10 min) directly into
   the Greedy-Dual priority framework:
       priority(app) = clock + score * (cold_cost(app) / mem(app))
   with a scale-aligned safe fallback (`score = min(1.0, freq / k)`) when an app has fewer
   than `k = 8` prior invocations.

2. `RateWeightedLAGDPolicy` ("LA-GD (Rate-Weighted)"):
   Replaces Greedy-Dual's cumulative past frequency `freq` with LightGBM's predicted expected
   reuses over the horizon H = 600s:
       score_ML(app) = p_reuse(app) * (H / max(0.5, pred_dt_s(app)))
       priority(app) = clock + score_ML(app) * (cold_cost(app) / mem(app))
   and falls back safely to plain Greedy-Dual (`score = freq`) when an app has fewer than
   `k = 8` prior invocations.

3. Prediction Caching:
   `p_reuse` and `pred_dt_s` are evaluated/looked up strictly inside `on_access(app, t)`,
   never on every candidate during `choose_victim(candidates, t)`.

4. Held-Out Test Day 3 Benchmark Suite:
   Evaluates all baselines (`LRU`, `W-TinyLFU`, `Greedy-Dual (FaasCache)`, `Fixed TTL`,
   `Belady (Offline)`) against both Learning-Augmented Greedy-Dual policies across 8 memory
   capacities (2..75 GB) on Held-Out Test Day 3 (1,976,430 invocations), with zero data leakage.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage0_data import DEFAULT_DATA_DIR, DayDataset
from src.stage1_simulator import DAY_SECONDS, Container, ContainerSimulator, Policy
from src.stage2_baselines import (
    BeladyPolicy,
    FixedTTLPolicy,
    GreedyDualPolicy,
    LRUPolicy,
    WTinyLFUPolicy,
    split_primary_and_redundant_idle,
)
from src.stage3_ml_model import (
    DEFAULT_STAGE3_OUT,
    FEATURE_NAMES,
    K_LAGS,
    MultiDayStream,
    build_multiday_feature_stream,
)

DEFAULT_STAGE4_OUT = Path("outputs/stage4")


class LearningAugmentedGreedyDualPolicy(Policy):
    """Learning-Augmented Greedy-Dual using binary reuse probability `p_reuse` in [0, 1].

    Formula:
        priority(app) = clock + score(app) * (cold_cost(app) / mem(app))
    where:
        - If num_prior_invocations < k:  score(app) = min(1.0, freq(app) / k)  (Safe Fallback)
        - If num_prior_invocations >= k: score(app) = p_reuse(app)             (LightGBM prediction)
    Predictions are cached on access (`on_access`), so `choose_victim` performs zero ML inference.
    """

    def __init__(
        self,
        app_metadata: pd.DataFrame,
        p_reuse_stream: np.ndarray,
        num_prior_stream: np.ndarray,
        k_fallback: int = K_LAGS,
        cold_cost_col: str = "cold_cost_s",
    ) -> None:
        self.name = "LA-GD (p_reuse)"
        self.cost_over_mem: dict[str, float] = {
            str(app_id): float(row[cold_cost_col]) / float(row["mem_mb"])
            for app_id, row in app_metadata.iterrows()
        }
        self.p_reuse_stream = p_reuse_stream
        self.num_prior_stream = num_prior_stream
        self.k_fallback = int(k_fallback)
        self.clock: float = 0.0
        self.freq: dict[str, int] = {}
        self.priority: dict[str, float] = {}
        self.event_cursor: int = 0
        self.fallback_uses: int = 0
        self.ml_uses: int = 0

    def reset(self) -> None:
        self.clock = 0.0
        self.freq.clear()
        self.priority.clear()
        self.event_cursor = 0
        self.fallback_uses = 0
        self.ml_uses = 0

    def on_insert(self, app: str, t: float) -> None:
        pass

    def on_access(self, app: str, t: float) -> None:
        idx = self.event_cursor
        self.event_cursor += 1
        f = self.freq.get(app, 0) + 1
        self.freq[app] = f

        if int(self.num_prior_stream[idx]) < self.k_fallback:
            score = min(1.0, float(f) / float(self.k_fallback))
            self.fallback_uses += 1
        else:
            score = float(self.p_reuse_stream[idx])
            self.ml_uses += 1

        self.priority[app] = self.clock + score * self.cost_over_mem[app]

    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        primary, redundant = split_primary_and_redundant_idle(candidates)
        if redundant:
            return min(
                redundant,
                key=lambda c: (self.priority.get(c.app_id, 0.0), c.last_used, c.container_id),
            )
        victim = min(
            primary,
            key=lambda c: (self.priority.get(c.app_id, 0.0), c.last_used, c.container_id),
        )
        victim_prio = self.priority.get(victim.app_id, self.clock)
        if victim_prio > self.clock:
            self.clock = victim_prio
        return victim


class RateWeightedLAGDPolicy(Policy):
    """Rate-Weighted Learning-Augmented Greedy-Dual Policy.

    Replaces Greedy-Dual's unbounded past frequency counter `freq` with LightGBM's predicted
    expected reuse count within the keep-alive horizon H = 600s:
        score_ML(app) = p_reuse(app) * (H / max(0.5, pred_dt_s(app)))
        priority(app) = clock + score_ML(app) * (cold_cost(app) / mem(app))
    with a safe fallback to plain Greedy-Dual (`score = freq`) when an app has fewer than
    `k = 8` prior invocations.
    """

    def __init__(
        self,
        app_metadata: pd.DataFrame,
        p_reuse_stream: np.ndarray,
        pred_dt_stream: np.ndarray,
        num_prior_stream: np.ndarray,
        horizon_s: float = 600.0,
        k_fallback: int = K_LAGS,
        cold_cost_col: str = "cold_cost_s",
        name: str = "LA-GD (Rate-Weighted)",
    ) -> None:
        self.name = name
        self.cost_over_mem: dict[str, float] = {
            str(app_id): float(row[cold_cost_col]) / float(row["mem_mb"])
            for app_id, row in app_metadata.iterrows()
        }
        self.p_reuse_stream = p_reuse_stream
        self.pred_dt_stream = pred_dt_stream
        self.num_prior_stream = num_prior_stream
        self.horizon_s = float(horizon_s)
        self.k_fallback = int(k_fallback)
        self.clock: float = 0.0
        self.freq: dict[str, int] = {}
        self.priority: dict[str, float] = {}
        self.event_cursor: int = 0
        self.fallback_uses: int = 0
        self.ml_uses: int = 0

    def reset(self) -> None:
        self.clock = 0.0
        self.freq.clear()
        self.priority.clear()
        self.event_cursor = 0
        self.fallback_uses = 0
        self.ml_uses = 0

    def on_insert(self, app: str, t: float) -> None:
        pass

    def on_access(self, app: str, t: float) -> None:
        idx = self.event_cursor
        self.event_cursor += 1
        f = self.freq.get(app, 0) + 1
        self.freq[app] = f

        if int(self.num_prior_stream[idx]) < self.k_fallback:
            # Safe fallback: plain Greedy-Dual priority for rarely invoked / cold-history apps
            score = float(f)
            self.fallback_uses += 1
        else:
            p = float(self.p_reuse_stream[idx])
            pred_dt = max(0.5, float(self.pred_dt_stream[idx]))
            score = p * (self.horizon_s / pred_dt)
            self.ml_uses += 1

        self.priority[app] = self.clock + score * self.cost_over_mem[app]

    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        primary, redundant = split_primary_and_redundant_idle(candidates)
        if redundant:
            return min(
                redundant,
                key=lambda c: (self.priority.get(c.app_id, 0.0), c.last_used, c.container_id),
            )
        victim = min(
            primary,
            key=lambda c: (self.priority.get(c.app_id, 0.0), c.last_used, c.container_id),
        )
        victim_prio = self.priority.get(victim.app_id, self.clock)
        if victim_prio > self.clock:
            self.clock = victim_prio
        return victim


def train_or_load_stage4_predictions(
    stream: MultiDayStream,
    stage3_dir: Path = DEFAULT_STAGE3_OUT,
    out_dir: Path = DEFAULT_STAGE4_OUT,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load `p_reuse` from Stage 3 and train the companion Day-1 LightGBM inter-arrival regressor."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_mask = stream.event_day == 1
    va_mask = stream.event_day == 2
    te_mask = stream.event_day == 3

    preds_npz_path = stage3_dir / "stage3_predictions_days123.npz"
    if preds_npz_path.exists():
        npz = np.load(preds_npz_path)
        p_test = npz["p_test_day3"].astype(np.float64)
        prior_test = npz["num_prior_day3"].astype(np.int32)
    else:
        clf = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=-1, verbose=-1
        )
        clf.fit(stream.X[tr_mask], stream.y_reuse[tr_mask])
        p_test = clf.predict_proba(stream.X[te_mask])[:, 1].astype(np.float64)
        prior_test = stream.num_prior_invocations[te_mask].astype(np.int32)

    # Train companion LightGBM regressor on Day 1 for log1p(time_to_next_s)
    t0 = time.perf_counter()
    y_reg_train = np.log1p(np.minimum(stream.time_to_next_s[tr_mask], DAY_SECONDS))
    y_reg_val = np.log1p(np.minimum(stream.time_to_next_s[va_mask], DAY_SECONDS))
    y_reg_test = np.log1p(np.minimum(stream.time_to_next_s[te_mask], DAY_SECONDS))

    reg = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=-1,
        importance_type="gain",
        verbose=-1,
    )
    reg.fit(
        stream.X[tr_mask],
        y_reg_train,
        feature_name=FEATURE_NAMES,
        categorical_feature=["trigger_code"],
    )
    reg_train_time_s = time.perf_counter() - t0

    pred_log_val = np.clip(reg.predict(stream.X[va_mask]), 0.0, np.log1p(DAY_SECONDS))
    pred_log_test = np.clip(reg.predict(stream.X[te_mask]), 0.0, np.log1p(DAY_SECONDS))
    pred_dt_test = np.expm1(pred_log_test).astype(np.float64)

    val_mae_log = float(np.mean(np.abs(pred_log_val - y_reg_val)))
    test_mae_log = float(np.mean(np.abs(pred_log_test - y_reg_test)))
    test_corr_log = float(np.corrcoef(pred_log_test, y_reg_test)[0, 1])

    reg_model_path = out_dir / "stage4_lgbm_dt_regressor.joblib"
    joblib.dump({"regressor": reg, "feature_names": FEATURE_NAMES}, reg_model_path)

    reg_info = {
        "training_time_s": round(reg_train_time_s, 3),
        "val_day2_log1p_mae": round(val_mae_log, 4),
        "test_day3_log1p_mae": round(test_mae_log, 4),
        "test_day3_log1p_pearson_r": round(test_corr_log, 4),
    }
    return p_test, pred_dt_test, prior_test, reg_info


def compute_per_class_breakdown_at_budget(
    sim: ContainerSimulator,
    policies: list[Policy],
    memory_capacity_gb: float = 25.0,
) -> dict:
    """Run policies at a fixed memory capacity (e.g. 25 GB) and break down results by trigger & frequency bucket."""
    m_mb = memory_capacity_gb * 1024.0
    by_trigger: dict[str, dict[str, dict]] = {}
    by_freq_bucket: dict[str, dict[str, dict]] = {}

    bins = [0, 1, 10, 100, 500, 2000, 10_000_000]
    labels = ["1", "2-10", "11-100", "101-500", "501-2000", "2001+"]

    for p in policies:
        res = sim.run(p, memory_capacity_mb=m_mb, collect_per_app=True)
        df = res.per_app_stats.copy()
        df = df[df["invocations"] > 0].copy()
        df["freq_bucket"] = pd.cut(df["invocations"], bins=bins, labels=labels)

        # Group by trigger
        trig_grp = df.groupby("trigger", observed=False).agg(
            apps=("invocations", "count"),
            invocations=("invocations", "sum"),
            cold_starts=("cold_starts", "sum"),
            cold_latency_s=("cold_latency_s", "sum"),
        )
        by_trigger[p.name] = {
            str(trig): {
                "apps": int(row["apps"]),
                "invocations": int(row["invocations"]),
                "cold_starts": int(row["cold_starts"]),
                "cold_start_rate": round(float(row["cold_starts"] / max(1, row["invocations"])), 6),
                "cold_latency_s": round(float(row["cold_latency_s"]), 2),
            }
            for trig, row in trig_grp.iterrows()
            if int(row["invocations"]) > 0
        }

        # Group by frequency bucket
        freq_grp = df.groupby("freq_bucket", observed=False).agg(
            apps=("invocations", "count"),
            invocations=("invocations", "sum"),
            cold_starts=("cold_starts", "sum"),
            cold_latency_s=("cold_latency_s", "sum"),
        )
        by_freq_bucket[p.name] = {
            str(fb): {
                "apps": int(row["apps"]),
                "invocations": int(row["invocations"]),
                "cold_starts": int(row["cold_starts"]),
                "cold_start_rate": round(float(row["cold_starts"] / max(1, row["invocations"])), 6),
                "cold_latency_s": round(float(row["cold_latency_s"]), 2),
            }
            for fb, row in freq_grp.iterrows()
            if int(row["invocations"]) > 0
        }

    return {
        "memory_capacity_gb": memory_capacity_gb,
        "by_trigger": by_trigger,
        "by_frequency_bucket": by_freq_bucket,
    }


def plot_stage4_results(results: dict, out_path: Path) -> None:
    """Generate the 4-panel Stage 4 evaluation chart on Held-Out Test Day 3."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sweeps = results["policy_sweeps"]
    ttl_rows = results["fixed_ttl_sweep"]
    info = results["sample_info"]
    breakdown = results["breakdown_at_25gb"]["by_trigger"]

    style_map = {
        "LRU": {"color": "#577590", "marker": "o", "ls": "-"},
        "W-TinyLFU": {"color": "#f8961e", "marker": "^", "ls": "-."},
        "Greedy-Dual (FaasCache)": {"color": "#2a9d8f", "marker": "D", "ls": "-"},
        "LA-GD (p_reuse)": {"color": "#7b2cbf", "marker": "v", "ls": ":"},
        "LA-GD (Rate-Weighted)": {"color": "#d62828", "marker": "*", "ls": "-"},
        "Belady (Offline)": {"color": "#222222", "marker": "s", "ls": "--"},
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.2), dpi=140)
    fig.suptitle(
        f"Stage 4: Learning-Augmented Greedy-Dual vs. Baselines (Held-Out Test Day 03 — "
        f"{info['total_invocations']:,} Invocations)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Pareto Curve — Cold-Start Latency vs. Wasted Memory (GB-hours)
    ax = axes[0, 0]
    for pname, rows in sweeps.items():
        st = style_map[pname]
        x = [r["wasted_memory_gb_s"] / 3600.0 for r in rows]
        y = [r["total_cold_start_latency_s"] / 1e3 for r in rows]
        lw = 2.6 if pname == "LA-GD (Rate-Weighted)" else 1.9
        ms = 8 if pname == "LA-GD (Rate-Weighted)" else 5.5
        ax.plot(x, y, label=pname, color=st["color"], marker=st["marker"], ls=st["ls"], lw=lw, markersize=ms)

    ttl_x = [r["wasted_memory_gb_s"] / 3600.0 for r in ttl_rows]
    ttl_y = [r["total_cold_start_latency_s"] / 1e3 for r in ttl_rows]
    ax.plot(ttl_x, ttl_y, label="Fixed TTL (1m..60m)", color="#8d99ae", marker="P", ls=":", lw=1.8)
    ax.set_xlabel("Wasted Memory Cost (GB·hours of idle container time)")
    ax.set_ylabel("Total Cold-Start Latency (×10³ seconds)")
    ax.set_title("1. Pareto Frontier: Cold-Start Latency vs. Wasted Memory (Day 3)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 2: Cold-Start Rate (%) vs. Memory Capacity M (GB)
    ax = axes[0, 1]
    for pname, rows in sweeps.items():
        st = style_map[pname]
        x = [r["memory_capacity_gb"] for r in rows]
        y = [r["cold_start_rate"] * 100.0 for r in rows]
        lw = 2.6 if pname == "LA-GD (Rate-Weighted)" else 1.9
        ms = 8 if pname == "LA-GD (Rate-Weighted)" else 5.5
        ax.plot(x, y, label=pname, color=st["color"], marker=st["marker"], ls=st["ls"], lw=lw, markersize=ms)
    ax.set_xlabel("Memory Capacity M (GB)")
    ax.set_ylabel("Cold-Start Rate (%)")
    ax.set_title("2. Cold-Start Rate vs. Memory Capacity (Held-Out Day 3)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 3: Cold-Start Latency Reduction (%) Relative to LRU
    ax = axes[1, 0]
    lru_rows = sweeps["LRU"]
    for pname in ["Greedy-Dual (FaasCache)", "W-TinyLFU", "LA-GD (p_reuse)", "LA-GD (Rate-Weighted)", "Belady (Offline)"]:
        st = style_map[pname]
        rows = sweeps[pname]
        x = [r["memory_capacity_gb"] for r in rows]
        rel_red = [
            (lru_r["total_cold_start_latency_s"] - r["total_cold_start_latency_s"])
            / max(1e-9, lru_r["total_cold_start_latency_s"])
            * 100.0
            for lru_r, r in zip(lru_rows, rows)
        ]
        lw = 2.6 if pname == "LA-GD (Rate-Weighted)" else 1.9
        ms = 8 if pname == "LA-GD (Rate-Weighted)" else 5.5
        ax.plot(x, rel_red, label=pname, color=st["color"], marker=st["marker"], ls=st["ls"], lw=lw, markersize=ms)
    ax.axhline(0.0, color="#577590", ls=":", lw=1.2)
    ax.set_xlabel("Memory Capacity M (GB)")
    ax.set_ylabel("Cold-Start Latency Reduction vs. LRU (%)")
    ax.set_title("3. Latency Reduction Over LRU Across Memory Capacities")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 4: Per-Trigger Cold-Start Rate (%) at M = 25 GB on Day 3
    ax = axes[1, 1]
    major_triggers = ["timer", "http", "queue", "event", "orchestration", "storage"]
    compare_policies = ["LRU", "Greedy-Dual (FaasCache)", "W-TinyLFU", "LA-GD (Rate-Weighted)", "Belady (Offline)"]
    x = np.arange(len(major_triggers))
    width = 0.16
    offsets = np.linspace(-2 * width, 2 * width, len(compare_policies))
    for offset, pname in zip(offsets, compare_policies):
        st = style_map[pname]
        rates = [
            breakdown[pname].get(trig, {}).get("cold_start_rate", 0.0) * 100.0
            for trig in major_triggers
        ]
        ax.bar(x + offset, rates, width, label=pname, color=st["color"], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(major_triggers, rotation=20, ha="right")
    ax.set_ylabel("Cold-Start Rate at M = 25 GB (%)")
    ax.set_title("4. Per-Trigger Cold-Start Rate at M = 25 GB (Held-Out Day 3)")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=7.5)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def run_stage4_benchmarks(
    n_apps: int = 1000,
    seed: int = 42,
    memory_budgets_gb: list[float] | None = None,
    ttl_minutes_list: list[float] | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
    stage3_dir: Path = DEFAULT_STAGE3_OUT,
    out_dir: Path = DEFAULT_STAGE4_OUT,
) -> dict:
    """Run the complete Stage 4 benchmark suite on Held-Out Test Day 3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if memory_budgets_gb is None:
        memory_budgets_gb = [2.0, 5.0, 10.0, 15.0, 25.0, 35.0, 50.0, 75.0]
    if ttl_minutes_list is None:
        ttl_minutes_list = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 60.0]

    print(f"[Stage 4] Loading 3-day feature stream for {n_apps} stratified apps...")
    stream = build_multiday_feature_stream(days=[1, 2, 3], n_apps=n_apps, seed=seed, data_dir=data_dir)
    p_test, pred_dt_test, prior_test, reg_info = train_or_load_stage4_predictions(
        stream, stage3_dir=stage3_dir, out_dir=out_dir, seed=seed
    )

    te_mask = stream.event_day == 3
    ds_day3 = stream.day_datasets[3]
    # Shift Day 3 timestamps to [0, 86400) for single-day simulator horizon accounting
    t_day3 = stream.event_times[te_mask] - 2.0 * DAY_SECONDS
    a_day3 = stream.event_app_idx[te_mask]

    sim = ContainerSimulator(ds_day3, event_times=t_day3, event_app_idx=a_day3, seed=seed)

    policies: list[Policy] = [
        LRUPolicy(),
        WTinyLFUPolicy(window_ratio=0.05, sketch_width=4096, reset_window=10_000),
        GreedyDualPolicy(ds_day3.app_metadata),
        LearningAugmentedGreedyDualPolicy(ds_day3.app_metadata, p_test, prior_test, k_fallback=K_LAGS),
        RateWeightedLAGDPolicy(
            ds_day3.app_metadata, p_test, pred_dt_test, prior_test, horizon_s=600.0, k_fallback=K_LAGS
        ),
        BeladyPolicy(t_day3, a_day3, sim.app_ids),
    ]

    policy_sweeps: dict[str, list[dict]] = {p.name: [] for p in policies}

    print(f"[Stage 4] Running Held-Out Test Day 03 sweeps ({len(t_day3):,} invocations) across {memory_budgets_gb} GB...")
    for m_gb in memory_budgets_gb:
        m_mb = m_gb * 1024.0
        for p in policies:
            res = sim.run(p, memory_capacity_mb=m_mb, collect_per_app=False)
            row = res.to_dict()
            row["memory_capacity_gb"] = m_gb
            if hasattr(p, "fallback_uses"):
                row["fallback_uses"] = int(getattr(p, "fallback_uses"))
                row["ml_uses"] = int(getattr(p, "ml_uses"))
            policy_sweeps[p.name].append(row)
            print(
                f"  [{p.name:24s}] M={m_gb:5.1f} GB | "
                f"CS Rate={res.cold_start_rate*100:6.2f}% | "
                f"Cold Lat={res.total_cold_start_latency_s:9.1f}s | "
                f"Wasted={res.wasted_memory_gb_s/3600.0:7.1f} GB·hr | "
                f"({res.runtime_s:.2f}s)",
                flush=True,
            )

    ttl_sweep: list[dict] = []
    for tm in ttl_minutes_list:
        p_ttl = FixedTTLPolicy(ttl_minutes=tm)
        res = sim.run(p_ttl, memory_capacity_mb=float("inf"), collect_per_app=False)
        row = res.to_dict()
        row["ttl_minutes"] = tm
        ttl_sweep.append(row)
        print(
            f"  [{p_ttl.name:24s}] M=  inf GB | "
            f"CS Rate={res.cold_start_rate*100:6.2f}% | "
            f"Cold Lat={res.total_cold_start_latency_s:9.1f}s | "
            f"Wasted={res.wasted_memory_gb_s/3600.0:7.1f} GB·hr | "
            f"({res.runtime_s:.2f}s)",
            flush=True,
        )

    print("[Stage 4] Computing per-trigger and per-frequency-bucket breakdown at M = 25 GB...")
    breakdown_25gb = compute_per_class_breakdown_at_budget(sim, policies, memory_capacity_gb=25.0)

    results = {
        "sample_info": {
            "test_day": 3,
            "train_day": 1,
            "validation_day": 2,
            "num_apps": sim.num_apps,
            "active_apps_on_day3": int((ds_day3.app_metadata["total_invocations"] > 0).sum()),
            "total_invocations": int(len(t_day3)),
            "k_fallback": K_LAGS,
            "horizon_s": 600.0,
            "memory_budgets_gb": memory_budgets_gb,
            "ttl_minutes_list": ttl_minutes_list,
        },
        "dt_regressor_metrics": reg_info,
        "policy_sweeps": policy_sweeps,
        "fixed_ttl_sweep": ttl_sweep,
        "breakdown_at_25gb": breakdown_25gb,
    }

    json_path = out_dir / "stage4_day03_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    flat_rows = []
    for pname, rows in policy_sweeps.items():
        flat_rows.extend(rows)
    flat_rows.extend(ttl_sweep)
    csv_path = out_dir / "stage4_day03_results.csv"
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)

    plot_path = out_dir / "stage4_day03_results.png"
    plot_stage4_results(results, plot_path)

    print(f"[Stage 4] Saved JSON summary to {json_path}")
    print(f"[Stage 4] Saved CSV table to {csv_path}")
    print(f"[Stage 4] Saved plots to {plot_path}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 4 Learning-Augmented Greedy-Dual evaluation.")
    parser.add_argument("--n-apps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--stage3-dir", type=Path, default=DEFAULT_STAGE3_OUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE4_OUT)
    args = parser.parse_args()

    run_stage4_benchmarks(
        n_apps=args.n_apps,
        seed=args.seed,
        data_dir=args.data_dir,
        stage3_dir=args.stage3_dir,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
