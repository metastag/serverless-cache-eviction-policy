"""Stage 2: Classical and Serverless-Specific Cache Eviction Baselines.

Implements all 5 baselines from the project specification behind the unified `Policy` interface:
1. Fixed TTL (`FixedTTLPolicy`): Industry standard keep-alive window (1m .. 60m).
2. LRU (`LRUPolicy`): Evicts the idle container with the oldest `last_used`.
3. Greedy-Dual / FaasCache (`GreedyDualPolicy`):
     priority = clock + freq * (cold_cost / mem)
   On eviction of a primary container, `clock` advances to the victim's priority.
4. W-TinyLFU (`WTinyLFUPolicy`): Count-Min Sketch frequency estimator with periodic aging
   plus a recency window filter (size- and cost-unaware general cache baseline).
5. Offline Belady / MIN (`BeladyPolicy`): Oracle upper-bound reference that precomputes
   each app's exact next invocation time and evicts the container needed farthest in the future.

Across all policies, if an app has multiple idle containers left over after a concurrency burst,
redundant idle replicas (beyond 1 warm idle container for that app) are evicted before evicting
the sole warm container of another app.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage0_data import DEFAULT_DATA_DIR, DayDataset, load_day_full
from src.stage1_simulator import (
    DAY_SECONDS,
    Container,
    ContainerSimulator,
    Policy,
    SimulationMetrics,
    sample_apps_stratified,
)

DEFAULT_STAGE2_OUT = Path("outputs/stage2")


def split_primary_and_redundant_idle(candidates: list[Container]) -> tuple[list[Container], list[Container]]:
    """Partition idle candidates into (primary_per_app, redundant_burst_replicas).

    For any app with >= 2 idle containers at time `t`, the most recently used one is its
    primary warm container; any older idle containers of the same app are redundant burst replicas.
    """
    best_per_app: dict[str, Container] = {}
    for c in candidates:
        prev = best_per_app.get(c.app_id)
        if prev is None or (c.last_used, c.container_id) > (prev.last_used, prev.container_id):
            best_per_app[c.app_id] = c

    if len(best_per_app) == len(candidates):
        return candidates, []

    primary_ids = {c.container_id for c in best_per_app.values()}
    primary = [c for c in candidates if c.container_id in primary_ids]
    redundant = [c for c in candidates if c.container_id not in primary_ids]
    return primary, redundant


class FixedTTLPolicy(Policy):
    """Fixed Keep-Alive Timeout (OpenWhisk / Azure default baseline)."""

    def __init__(self, ttl_minutes: float = 10.0) -> None:
        self.ttl_minutes = float(ttl_minutes)
        self.ttl_s = self.ttl_minutes * 60.0
        self.name = f"FixedTTL-{self.ttl_minutes:g}m"

    def on_access(self, app: str, t: float) -> None:
        pass

    def on_insert(self, app: str, t: float) -> None:
        pass

    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        primary, redundant = split_primary_and_redundant_idle(candidates)
        pool = redundant if redundant else primary
        return min(pool, key=lambda c: (c.last_used, c.container_id))


class LRUPolicy(Policy):
    """Least Recently Used (LRU) policy with redundant burst-replica cleanup."""

    def __init__(self) -> None:
        self.name = "LRU"

    def on_access(self, app: str, t: float) -> None:
        pass

    def on_insert(self, app: str, t: float) -> None:
        pass

    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        primary, redundant = split_primary_and_redundant_idle(candidates)
        pool = redundant if redundant else primary
        return min(pool, key=lambda c: (c.last_used, c.container_id))


class GreedyDualPolicy(Policy):
    """FaasCache / Greedy-Dual-Size-Frequency (GDSF) eviction policy.

    Priority formula from Stage 2 spec:
        priority(app) = clock + freq(app) * (cold_cost(app) / mem(app))
    When a primary warm container is evicted, `clock` is updated to the victim's priority.
    """

    def __init__(self, app_metadata: pd.DataFrame, cold_cost_col: str = "cold_cost_s") -> None:
        self.name = "Greedy-Dual (FaasCache)"
        self.cost_over_mem: dict[str, float] = {
            str(app_id): float(row[cold_cost_col]) / float(row["mem_mb"])
            for app_id, row in app_metadata.iterrows()
        }
        self.clock: float = 0.0
        self.freq: dict[str, int] = {}
        self.priority: dict[str, float] = {}

    def reset(self) -> None:
        self.clock = 0.0
        self.freq.clear()
        self.priority.clear()

    def on_insert(self, app: str, t: float) -> None:
        # `on_access` is called right after `on_insert` on cold starts in `ContainerSimulator.run`
        pass

    def on_access(self, app: str, t: float) -> None:
        # Update frequency and refresh priority with current clock on every access
        f = self.freq.get(app, 0) + 1
        self.freq[app] = f
        self.priority[app] = self.clock + f * self.cost_over_mem[app]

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


class CountMinSketch:
    """Compact 4-row Count-Min Sketch with periodic aging (halving) for W-TinyLFU."""

    def __init__(self, width: int = 4096, depth: int = 4, reset_window: int = 10_000) -> None:
        self.width = int(width)
        self.depth = int(depth)
        self.reset_window = int(reset_window)
        self.table = np.zeros((self.depth, self.width), dtype=np.float64)
        self.ops = 0
        self._index_cache: dict[str, tuple[int, ...]] = {}

    def reset(self) -> None:
        self.table.fill(0.0)
        self.ops = 0

    def _indices(self, key: str) -> tuple[int, ...]:
        cached = self._index_cache.get(key)
        if cached is not None:
            return cached
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
        idxs = tuple(
            int.from_bytes(digest[i * 4 : (i + 1) * 4], "little") % self.width
            for i in range(self.depth)
        )
        self._index_cache[key] = idxs
        return idxs

    def increment(self, key: str) -> bool:
        """Increment sketch counter for `key`. Returns True if sketch was halved (reset)."""
        idxs = self._indices(key)
        t = self.table
        t[0, idxs[0]] += 1.0
        t[1, idxs[1]] += 1.0
        t[2, idxs[2]] += 1.0
        t[3, idxs[3]] += 1.0
        self.ops += 1
        if self.ops >= self.reset_window:
            self.table *= 0.5
            self.ops = 0
            return True
        return False

    def estimate(self, key: str) -> float:
        idxs = self._indices(key)
        t = self.table
        v0 = t[0, idxs[0]]
        v1 = t[1, idxs[1]]
        v2 = t[2, idxs[2]]
        v3 = t[3, idxs[3]]
        return float(min(v0, v1, v2, v3))


class WTinyLFUPolicy(Policy):
    """Window-TinyLFU (Einziger et al., 2017) adapted to container pool eviction.

    Protects the top `window_ratio` (default 5%) most recently accessed containers in a
    recency admission window and evicts from the remaining main cache using the lowest
    Count-Min Sketch frequency estimate (breaking ties by LRU).
    """

    def __init__(
        self,
        window_ratio: float = 0.05,
        sketch_width: int = 4096,
        reset_window: int = 10_000,
    ) -> None:
        self.name = "W-TinyLFU"
        self.window_ratio = float(window_ratio)
        self.cms = CountMinSketch(width=sketch_width, depth=4, reset_window=reset_window)
        self.freq_cache: dict[str, float] = {}

    def reset(self) -> None:
        self.cms.reset()
        self.freq_cache.clear()

    def on_insert(self, app: str, t: float) -> None:
        pass

    def on_access(self, app: str, t: float) -> None:
        halved = self.cms.increment(app)
        if halved:
            self.freq_cache.clear()
        self.freq_cache[app] = self.cms.estimate(app)

    def _freq(self, app: str) -> float:
        val = self.freq_cache.get(app)
        if val is None:
            val = self.cms.estimate(app)
            self.freq_cache[app] = val
        return val

    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        primary, redundant = split_primary_and_redundant_idle(candidates)
        if redundant:
            return min(
                redundant,
                key=lambda c: (self._freq(c.app_id), c.last_used, c.container_id),
            )
        n_cand = len(primary)
        window_count = max(1, int(round(n_cand * self.window_ratio))) if n_cand > 2 else 0
        if window_count > 0 and n_cand > window_count:
            sorted_by_recency = sorted(
                primary, key=lambda c: (c.last_used, c.container_id), reverse=True
            )
            main_candidates = sorted_by_recency[window_count:]
        else:
            main_candidates = primary

        return min(
            main_candidates,
            key=lambda c: (self._freq(c.app_id), c.last_used, c.container_id),
        )


class BeladyPolicy(Policy):
    """Offline Belady (MIN) policy: evicts the container whose next use is farthest in the future.

    Precomputes the exact arrival timestamps per app from the full event stream.
    Serves as an approximate offline upper bound (exact for equal-size, equal-cost objects).
    """

    def __init__(
        self,
        event_times: np.ndarray,
        event_app_idx: np.ndarray,
        app_ids: list[str],
    ) -> None:
        self.name = "Belady (Offline)"
        self.future_times: dict[str, np.ndarray] = {}
        self.cursor: dict[str, int] = {}
        self.next_use_cache: dict[str, float] = {}

        buckets: dict[int, list[float]] = {i: [] for i in range(len(app_ids))}
        for t, a_idx in zip(event_times, event_app_idx):
            buckets[int(a_idx)].append(float(t))
        for a_idx, app_id in enumerate(app_ids):
            arr = np.asarray(buckets[a_idx], dtype=np.float64)
            self.future_times[app_id] = arr
            self.cursor[app_id] = 0
            self.next_use_cache[app_id] = float(arr[0]) if len(arr) > 0 else float("inf")

    def reset(self) -> None:
        for app_id, arr in self.future_times.items():
            self.cursor[app_id] = 0
            self.next_use_cache[app_id] = float(arr[0]) if len(arr) > 0 else float("inf")

    def on_insert(self, app: str, t: float) -> None:
        pass

    def on_access(self, app: str, t: float) -> None:
        arr = self.future_times.get(app)
        if arr is None:
            return
        idx = self.cursor.get(app, 0)
        n = len(arr)
        while idx < n and arr[idx] <= t:
            idx += 1
        self.cursor[app] = idx
        self.next_use_cache[app] = float(arr[idx]) if idx < n else float("inf")

    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        primary, redundant = split_primary_and_redundant_idle(candidates)
        pool = redundant if redundant else primary
        return max(
            pool,
            key=lambda c: (self.next_use_cache.get(c.app_id, float("inf")), -c.last_used, -c.container_id),
        )


def run_stage2_benchmarks(
    ds_sample: DayDataset,
    memory_budgets_gb: list[float] | None = None,
    ttl_minutes_list: list[float] | None = None,
    seed: int = 42,
) -> dict:
    """Run all 5 Stage 2 baselines across the memory capacity sweep and TTL sweep."""
    if memory_budgets_gb is None:
        memory_budgets_gb = [2.0, 5.0, 10.0, 15.0, 25.0, 35.0, 50.0, 75.0]
    if ttl_minutes_list is None:
        ttl_minutes_list = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 60.0]

    sim = ContainerSimulator(ds_sample, seed=seed)

    policies: list[Policy] = [
        LRUPolicy(),
        WTinyLFUPolicy(window_ratio=0.05, sketch_width=4096, reset_window=10_000),
        GreedyDualPolicy(ds_sample.app_metadata),
        BeladyPolicy(sim.event_times, sim.event_app_idx, sim.app_ids),
    ]

    policy_sweeps: dict[str, list[dict]] = {p.name: [] for p in policies}

    for m_gb in memory_budgets_gb:
        m_mb = m_gb * 1024.0
        for p in policies:
            res = sim.run(p, memory_capacity_mb=m_mb, collect_per_app=False)
            row = res.to_dict()
            row["memory_capacity_gb"] = m_gb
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

    return {
        "sample_info": {
            "day": ds_sample.day,
            "num_apps": sim.num_apps,
            "total_invocations": int(len(sim.event_times)),
            "memory_budgets_gb": memory_budgets_gb,
            "ttl_minutes_list": ttl_minutes_list,
        },
        "policy_sweeps": policy_sweeps,
        "fixed_ttl_sweep": ttl_sweep,
    }


def plot_stage2_results(results: dict, out_path: Path) -> None:
    """Plot the Stage 2 Baseline Comparison:
    1. Cold-Start Rate vs. Memory Capacity M (GB)
    2. Total Cold-Start Latency vs. Memory Capacity M (GB)
    3. Latency vs. Wasted Memory-Seconds Pareto Frontier (including Fixed TTL)
    4. Relative Cold-Start Latency Reduction vs. LRU across Memory Capacities
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sweeps = results["policy_sweeps"]
    ttl_rows = results["fixed_ttl_sweep"]
    info = results["sample_info"]

    style_map = {
        "LRU": {"color": "#577590", "marker": "o", "ls": "-"},
        "W-TinyLFU": {"color": "#f8961e", "marker": "^", "ls": "-."},
        "Greedy-Dual (FaasCache)": {"color": "#2a9d8f", "marker": "D", "ls": "-"},
        "Belady (Offline)": {"color": "#9b2226", "marker": "s", "ls": "--"},
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=140)
    fig.suptitle(
        f"Stage 2 Baseline Evaluation — {info['num_apps']:,} Stratified Apps, "
        f"{info['total_invocations']:,} Invocations (Azure Day {info['day']:02d})",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Cold-Start Rate (%) vs Memory Capacity (GB)
    ax = axes[0, 0]
    for pname, rows in sweeps.items():
        st = style_map[pname]
        x = [r["memory_capacity_gb"] for r in rows]
        y = [r["cold_start_rate"] * 100.0 for r in rows]
        ax.plot(x, y, label=pname, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2)
    ax.set_xlabel("Memory Capacity M (GB)")
    ax.set_ylabel("Cold-Start Rate (%)")
    ax.set_title("1. Cold-Start Rate vs. Memory Capacity")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    # Panel 2: Total Cold-Start Latency (x10^3 s) vs Memory Capacity (GB)
    ax = axes[0, 1]
    for pname, rows in sweeps.items():
        st = style_map[pname]
        x = [r["memory_capacity_gb"] for r in rows]
        y = [r["total_cold_start_latency_s"] / 1e3 for r in rows]
        ax.plot(x, y, label=pname, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2)
    ax.set_xlabel("Memory Capacity M (GB)")
    ax.set_ylabel("Total Cold-Start Latency (×10³ seconds)")
    ax.set_title("2. Cold-Start-Weighted Latency vs. Memory Capacity")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    # Panel 3: Pareto Curve — Cold-Start Latency (y) vs Wasted Memory GB-hours (x)
    ax = axes[1, 0]
    for pname, rows in sweeps.items():
        st = style_map[pname]
        x = [r["wasted_memory_gb_s"] / 3600.0 for r in rows]
        y = [r["total_cold_start_latency_s"] / 1e3 for r in rows]
        ax.plot(x, y, label=pname, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2)

    ttl_x = [r["wasted_memory_gb_s"] / 3600.0 for r in ttl_rows]
    ttl_y = [r["total_cold_start_latency_s"] / 1e3 for r in ttl_rows]
    ax.plot(
        ttl_x,
        ttl_y,
        label="Fixed TTL (1m..60m)",
        color="#6d597a",
        marker="P",
        ls=":",
        lw=2,
    )
    for r in ttl_rows:
        if r["ttl_minutes"] in (1.0, 5.0, 10.0, 20.0, 60.0):
            ax.annotate(
                f"{int(r['ttl_minutes'])}m",
                (r["wasted_memory_gb_s"] / 3600.0, r["total_cold_start_latency_s"] / 1e3),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=7.5,
                color="#6d597a",
            )
    ax.set_xlabel("Wasted Memory Cost (GB·hours of idle container memory)")
    ax.set_ylabel("Total Cold-Start Latency (×10³ seconds)")
    ax.set_title("3. Pareto Trade-off: Cold-Start Latency vs. Wasted Memory")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # Panel 4: Latency Reduction (%) Relative to LRU Across Memory Capacities
    ax = axes[1, 1]
    lru_rows = sweeps["LRU"]
    for pname in ["W-TinyLFU", "Greedy-Dual (FaasCache)", "Belady (Offline)"]:
        st = style_map[pname]
        rows = sweeps[pname]
        x = [r["memory_capacity_gb"] for r in rows]
        rel_reduction = [
            (lru_r["total_cold_start_latency_s"] - r["total_cold_start_latency_s"])
            / max(1e-9, lru_r["total_cold_start_latency_s"])
            * 100.0
            for lru_r, r in zip(lru_rows, rows)
        ]
        ax.plot(x, rel_reduction, label=pname, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2)
    ax.axhline(0.0, color="#577590", ls=":", lw=1.2)
    ax.set_xlabel("Memory Capacity M (GB)")
    ax.set_ylabel("Cold-Start Latency Reduction vs. LRU (%)")
    ax.set_title("4. Improvement Over LRU (Latency Reduction %)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2 baseline policies and plots.")
    parser.add_argument("--day", type=int, default=1)
    parser.add_argument("--n-apps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE2_OUT)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 2] Loading Day {args.day:02d} dataset and sampling {args.n_apps} stratified apps...")
    ds_full = load_day_full(d=args.day, data_dir=args.data_dir)
    ds_sample = sample_apps_stratified(ds_full, n_apps=args.n_apps, seed=args.seed)

    print("[Stage 2] Running baseline sweeps (LRU, W-TinyLFU, Greedy-Dual/FaasCache, Belady, Fixed TTL)...")
    results = run_stage2_benchmarks(ds_sample, seed=args.seed)

    json_path = args.out_dir / f"stage2_day{args.day:02d}_baselines.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Save flat CSV table for easy inspection
    flat_rows = []
    for pname, rows in results["policy_sweeps"].items():
        flat_rows.extend(rows)
    flat_rows.extend(results["fixed_ttl_sweep"])
    csv_path = args.out_dir / f"stage2_day{args.day:02d}_baselines.csv"
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)

    plot_path = args.out_dir / f"stage2_day{args.day:02d}_baselines.png"
    plot_stage2_results(results, plot_path)

    print(f"[Stage 2] Saved JSON summary to {json_path}")
    print(f"[Stage 2] Saved CSV metrics to {csv_path}")
    print(f"[Stage 2] Saved baseline plots to {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
