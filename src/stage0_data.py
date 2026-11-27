"""Stage 0: Load, align, and inspect the Azure Functions 2019 dataset.

Implements:
1. `load_day(d)`: Aggregate function-level invocation counts (1..1440 minutes) by `HashApp`.
2. Join app-level memory (`mem_mb`, median allocated MB from `app_memory_percentiles`)
   and execution duration (`duration_s`, average duration converted from ms to seconds
   from `function_durations_percentiles`), plus dominant trigger type per app.
3. Cold-start latency model (`cold_cost_s = base_s + alpha_s_per_mb * mem_mb`) with
   presets (`low`, `medium`, `high`) for sensitivity analysis.
4. Summary statistics and exploratory plots so we know exactly what is in the data.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path("data/azure_2019")
DEFAULT_OUTPUT_DIR = Path("outputs/stage0")
MINUTE_COLS: list[str] = [str(i) for i in range(1, 1441)]


@dataclass(frozen=True)
class ColdStartCostConfig:
    """Linear cold-start latency model: cold_cost_s = clip(base_s + alpha_s_per_mb * mem_mb, min_s, max_s)."""

    name: str
    base_s: float
    alpha_s_per_mb: float
    min_s: float = 0.2
    max_s: float = 10.0

    def compute(self, mem_mb: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
        raw = self.base_s + self.alpha_s_per_mb * mem_mb
        return np.clip(raw, self.min_s, self.max_s)


COLD_START_PRESETS: dict[str, ColdStartCostConfig] = {
    # Fast cold starts: ~0.35s for 100MB, ~0.85s for 600MB
    "low": ColdStartCostConfig(name="low", base_s=0.25, alpha_s_per_mb=0.001, min_s=0.25, max_s=2.5),
    # Default medium cold starts: 0.5s base + 2.0ms/MB (~0.7s at 100MB, ~1.5s at 500MB, capped at 5.0s)
    "medium": ColdStartCostConfig(name="medium", base_s=0.50, alpha_s_per_mb=0.002, min_s=0.50, max_s=5.0),
    # Heavy cold starts: 1.0s base + 4.0ms/MB (~1.4s at 100MB, ~3.0s at 500MB, capped at 8.0s)
    "high": ColdStartCostConfig(name="high", base_s=1.00, alpha_s_per_mb=0.004, min_s=1.00, max_s=8.0),
}


@dataclass
class DayDataset:
    """Aligned app-level dataset for a single day of the Azure Functions 2019 trace."""

    day: int
    invocations_per_app: pd.DataFrame  # Index: HashApp, Columns: '1'..'1440' (int64 counts)
    app_metadata: pd.DataFrame         # Index: HashApp, Columns: trigger, num_functions, total_invocations, active_minutes, mem_mb, duration_s, cold_cost_s, cold_cost_low_s, cold_cost_high_s


def load_day(d: int, data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load per-function invocation counts for day `d` and aggregate by `HashApp` (apps x 1440)."""
    inv_path = data_dir / f"invocations_per_function_md.anon.d{d:02d}.csv"
    df = pd.read_csv(inv_path)
    return df.groupby("HashApp")[MINUTE_COLS].sum()


def load_day_full(
    d: int = 1,
    data_dir: Path = DEFAULT_DATA_DIR,
    cold_cost_preset: Literal["low", "medium", "high"] = "medium",
) -> DayDataset:
    """Load and join invocations, durations, and memory for day `d` at the `HashApp` level."""
    inv_path = data_dir / f"invocations_per_function_md.anon.d{d:02d}.csv"
    dur_path = data_dir / f"function_durations_percentiles.anon.d{d:02d}.csv"
    mem_path = data_dir / f"app_memory_percentiles.anon.d{d:02d}.csv"

    # 1. Invocations per function -> aggregate by HashApp
    inv_df = pd.read_csv(inv_path)
    app_inv = inv_df.groupby("HashApp", sort=True)[MINUTE_COLS].sum()

    # Dominant trigger per app (weighted by total function invocations on that day)
    func_totals = inv_df[MINUTE_COLS].sum(axis=1)
    inv_meta = pd.DataFrame(
        {
            "HashApp": inv_df["HashApp"],
            "HashFunction": inv_df["HashFunction"],
            "Trigger": inv_df["Trigger"].fillna("unknown").astype(str),
            "func_invocations": func_totals,
        }
    )
    func_counts = inv_meta.groupby("HashApp")["HashFunction"].nunique().rename("num_functions")

    # Pick the trigger type with the highest invocation count within each app
    trigger_totals = (
        inv_meta.groupby(["HashApp", "Trigger"], as_index=False)["func_invocations"]
        .sum()
        .sort_values(["HashApp", "func_invocations", "Trigger"], ascending=[True, False, True])
    )
    dominant_trigger = (
        trigger_totals.drop_duplicates(subset=["HashApp"], keep="first")
        .set_index("HashApp")["Trigger"]
        .rename("trigger")
    )

    # 2. Durations per function -> aggregate to per-app average duration (in seconds)
    dur_df = pd.read_csv(dur_path)
    # In Azure 2019 trace, 'Average' duration is in milliseconds, 'Count' is invocation count
    dur_df["Average_ms"] = pd.to_numeric(dur_df["Average"], errors="coerce").clip(lower=0.0)
    dur_df["Count_num"] = pd.to_numeric(dur_df["Count"], errors="coerce").clip(lower=0.0).fillna(0.0)
    dur_df["weighted_ms"] = dur_df["Average_ms"] * dur_df["Count_num"]

    dur_grouped = dur_df.groupby("HashApp").agg(
        total_weighted_ms=("weighted_ms", "sum"),
        total_count=("Count_num", "sum"),
        mean_avg_ms=("Average_ms", "mean"),
    )
    app_duration_ms = np.where(
        dur_grouped["total_count"] > 0,
        dur_grouped["total_weighted_ms"] / dur_grouped["total_count"],
        dur_grouped["mean_avg_ms"],
    )
    app_duration_s = pd.Series(app_duration_ms / 1000.0, index=dur_grouped.index, name="duration_s")
    # Clip negative or extreme outliers (e.g. > 600s) and impute missing apps with median duration
    median_duration_s = float(app_duration_s[app_duration_s > 0].median()) if len(app_duration_s) else 0.05
    app_duration_s = app_duration_s.clip(lower=0.001, upper=600.0)

    # 3. Memory per app -> take median allocated memory (`percentile_AverageAllocatedMb_50`)
    mem_df = pd.read_csv(mem_path)
    mem_col = (
        "percentile_AverageAllocatedMb_50"
        if "percentile_AverageAllocatedMb_50" in mem_df.columns
        else "AverageAllocatedMb"
    )
    mem_df["mem_val"] = pd.to_numeric(mem_df[mem_col], errors="coerce")
    app_mem_mb = mem_df.groupby("HashApp")["mem_val"].median().rename("mem_mb")
    median_mem_mb = float(app_mem_mb[app_mem_mb > 0].median()) if len(app_mem_mb) else 128.0

    # 4. Align all metadata on the exact `app_inv.index` (all apps present in invocations file)
    inv_matrix = app_inv.to_numpy(dtype=np.int64)
    total_invocations = pd.Series(inv_matrix.sum(axis=1), index=app_inv.index, name="total_invocations")
    active_minutes = pd.Series((inv_matrix > 0).sum(axis=1), index=app_inv.index, name="active_minutes")

    meta = pd.DataFrame(index=app_inv.index)
    meta["trigger"] = dominant_trigger.reindex(app_inv.index).fillna("unknown")
    meta["num_functions"] = func_counts.reindex(app_inv.index).fillna(1).astype(int)
    meta["total_invocations"] = total_invocations
    meta["active_minutes"] = active_minutes

    meta["mem_mb"] = app_mem_mb.reindex(app_inv.index)
    meta["mem_mb_imputed"] = meta["mem_mb"].isna() | (meta["mem_mb"] <= 0)
    meta["mem_mb"] = meta["mem_mb"].where(meta["mem_mb"] > 0, median_mem_mb).fillna(median_mem_mb).clip(lower=16.0)

    meta["duration_s"] = app_duration_s.reindex(app_inv.index)
    meta["duration_imputed"] = meta["duration_s"].isna() | (meta["duration_s"] <= 0)
    meta["duration_s"] = (
        meta["duration_s"].where(meta["duration_s"] > 0, median_duration_s).fillna(median_duration_s).clip(lower=0.001)
    )

    # 5. Compute cold-start cost presets
    chosen_cfg = COLD_START_PRESETS[cold_cost_preset]
    meta["cold_cost_s"] = chosen_cfg.compute(meta["mem_mb"])
    for preset_name, cfg in COLD_START_PRESETS.items():
        meta[f"cold_cost_{preset_name}_s"] = cfg.compute(meta["mem_mb"])

    return DayDataset(day=d, invocations_per_app=app_inv, app_metadata=meta)


def summarize_day_dataset(ds: DayDataset) -> dict:
    """Compute a comprehensive dictionary of summary statistics for Stage 0 inspection."""
    meta = ds.app_metadata
    total_inv = int(meta["total_invocations"].sum())
    n_apps = len(meta)
    n_funcs = int(meta["num_functions"].sum())

    # Check how much traffic comes from top 1%, 5%, 10% of apps
    sorted_inv = np.sort(meta["total_invocations"].to_numpy())[::-1]
    top_1pct = float(sorted_inv[: max(1, int(0.01 * n_apps))].sum() / max(1, total_inv))
    top_5pct = float(sorted_inv[: max(1, int(0.05 * n_apps))].sum() / max(1, total_inv))
    top_10pct = float(sorted_inv[: max(1, int(0.10 * n_apps))].sum() / max(1, total_inv))

    trigger_summary = (
        meta.groupby("trigger")
        .agg(
            app_count=("total_invocations", "count"),
            total_invocations=("total_invocations", "sum"),
            median_active_minutes=("active_minutes", "median"),
        )
        .sort_values("app_count", ascending=False)
    )

    def quantiles(s: pd.Series) -> dict[str, float]:
        q = s.quantile([0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0])
        return {
            "min": float(q.loc[0.0]),
            "p25": float(q.loc[0.25]),
            "median": float(q.loc[0.5]),
            "p75": float(q.loc[0.75]),
            "p90": float(q.loc[0.9]),
            "p99": float(q.loc[0.99]),
            "max": float(q.loc[1.0]),
            "mean": float(s.mean()),
        }

    return {
        "day": ds.day,
        "num_apps": n_apps,
        "num_functions": n_funcs,
        "minutes_in_day": ds.invocations_per_app.shape[1],
        "total_invocations": total_inv,
        "apps_with_zero_invocations": int((meta["total_invocations"] == 0).sum()),
        "apps_with_single_invocation": int((meta["total_invocations"] == 1).sum()),
        "apps_with_le_10_invocations": int((meta["total_invocations"] <= 10).sum()),
        "traffic_concentration": {
            "top_1pct_apps_share": round(top_1pct, 4),
            "top_5pct_apps_share": round(top_5pct, 4),
            "top_10pct_apps_share": round(top_10pct, 4),
        },
        "imputation_rates": {
            "mem_mb_imputed_apps": int(meta["mem_mb_imputed"].sum()),
            "mem_mb_imputed_pct": round(float(meta["mem_mb_imputed"].mean() * 100), 2),
            "duration_imputed_apps": int(meta["duration_imputed"].sum()),
            "duration_imputed_pct": round(float(meta["duration_imputed"].mean() * 100), 2),
        },
        "distributions": {
            "invocations_per_app": quantiles(meta["total_invocations"]),
            "active_minutes_per_app": quantiles(meta["active_minutes"]),
            "mem_mb": quantiles(meta["mem_mb"]),
            "duration_s": quantiles(meta["duration_s"]),
            "cold_cost_medium_s": quantiles(meta["cold_cost_medium_s"]),
        },
        "trigger_breakdown": {
            trig: {
                "app_count": int(row["app_count"]),
                "app_share_pct": round(float(row["app_count"] / n_apps * 100), 2),
                "total_invocations": int(row["total_invocations"]),
                "invocation_share_pct": round(float(row["total_invocations"] / max(1, total_inv) * 100), 2),
                "median_active_minutes": float(row["median_active_minutes"]),
            }
            for trig, row in trigger_summary.iterrows()
        },
    }


def plot_stage0_eda(ds: DayDataset, out_path: Path) -> None:
    """Generate a 4-panel exploratory data analysis figure for Stage 0."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = ds.app_metadata

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=140)
    fig.suptitle(
        f"Stage 0: Azure Functions 2019 Trace (Day {ds.day:02d}) — {len(meta):,} Apps, "
        f"{int(meta['total_invocations'].sum()):,} Invocations",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: CDF of Invocations per App (log-x scale)
    ax = axes[0, 0]
    inv_sorted = np.sort(meta["total_invocations"].clip(lower=1).to_numpy())
    cdf_y = np.arange(1, len(inv_sorted) + 1) / len(inv_sorted)
    ax.plot(inv_sorted, cdf_y, color="#1f77b4", lw=2)
    ax.set_xscale("log")
    ax.set_xlabel("Total Daily Invocations per App (log scale)")
    ax.set_ylabel("CDF across Apps")
    ax.set_title("1. Heavy-Tailed Invocation Skew Across Apps")
    ax.grid(True, which="both", ls="--", alpha=0.4)

    # Panel 2: Trigger Type Breakdown (App Share vs Invocation Share)
    ax = axes[0, 1]
    trig_df = (
        meta.groupby("trigger")
        .agg(apps=("total_invocations", "count"), invs=("total_invocations", "sum"))
        .sort_values("apps", ascending=False)
    )
    x = np.arange(len(trig_df))
    width = 0.38
    app_pct = trig_df["apps"] / trig_df["apps"].sum() * 100
    inv_pct = trig_df["invs"] / trig_df["invs"].sum() * 100
    ax.bar(x - width / 2, app_pct, width, label="% of Apps", color="#2b5c8f")
    ax.bar(x + width / 2, inv_pct, width, label="% of Invocations", color="#e07a5f")
    ax.set_xticks(x)
    ax.set_xticklabels(trig_df.index, rotation=25, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("2. Trigger Type Distribution (Apps vs. Traffic)")
    ax.legend()
    ax.grid(True, axis="y", ls="--", alpha=0.4)

    # Panel 3: App Allocated Memory Distribution & Cold-Start Cost Presets
    ax = axes[1, 0]
    mem_sorted = np.sort(meta["mem_mb"].to_numpy())
    cdf_mem = np.arange(1, len(mem_sorted) + 1) / len(mem_sorted)
    ax.plot(mem_sorted, cdf_mem, color="#2a9d8f", lw=2, label="App Memory (MB)")
    ax.set_xscale("log")
    ax.set_xlabel("Allocated Memory per App (MB, log scale)")
    ax.set_ylabel("CDF across Apps")
    ax.set_title("3. App Memory Footprint Distribution (Median MB)")
    ax.grid(True, which="both", ls="--", alpha=0.4)

    ax2 = ax.twinx()
    mem_grid = np.geomspace(max(16.0, mem_sorted.min()), mem_sorted.max(), 200)
    for preset_name, color, ls in [("low", "#8ecae6", ":"), ("medium", "#e76f51", "--"), ("high", "#9b2226", "-.")]:
        cfg = COLD_START_PRESETS[preset_name]
        ax2.plot(mem_grid, cfg.compute(mem_grid), color=color, ls=ls, lw=1.6, label=f"Cold Cost ({preset_name})")
    ax2.set_ylabel("Modeled Cold-Start Cost (s)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)

    # Panel 4: Aggregate Per-Minute Invocation Rate Across the Day (1..1440)
    ax = axes[1, 1]
    per_min_totals = ds.invocations_per_app.to_numpy().sum(axis=0)
    hours = np.arange(1, 1441) / 60.0
    ax.plot(hours, per_min_totals / 1e3, color="#3d405b", lw=1.0, alpha=0.85)
    ax.set_xlabel("Hour of Day (0 .. 24h)")
    ax.set_ylabel("Total Invocations / Minute (Thousands)")
    ax.set_title("4. Aggregate Per-Minute Traffic & Periodic Timer Spikes")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    ax.grid(True, ls="--", alpha=0.4)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 0 data loading, alignment, and EDA.")
    parser.add_argument("--day", type=int, default=1, help="Day index (1..14) to load.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 0] Loading and aligning Day {args.day:02d} from {args.data_dir} ...")
    ds = load_day_full(d=args.day, data_dir=args.data_dir)

    summary = summarize_day_dataset(ds)
    summary_path = args.out_dir / f"stage0_day{args.day:02d}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    metadata_parquet_path = args.out_dir / f"stage0_day{args.day:02d}_app_metadata.csv"
    ds.app_metadata.to_csv(metadata_parquet_path)

    plot_path = args.out_dir / f"stage0_day{args.day:02d}_eda.png"
    plot_stage0_eda(ds, plot_path)

    print(f"[Stage 0] Summary saved to {summary_path}")
    print(f"[Stage 0] App metadata table saved to {metadata_parquet_path}")
    print(f"[Stage 0] EDA plot saved to {plot_path}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
