"""Stage 1: Discrete-Event Replay Simulator for Serverless Container Caching.

Implements:
1. Stratified app sampling (`sample_apps_stratified`) so multi-policy sweeps run in ~1s
   while preserving rare, periodic, HTTP, and bursty apps across frequency buckets & triggers.
2. Minute-count to arrival-timestamp synthesis (`counts_to_events`) with fixed random seed.
3. Discrete-event container pool simulator (`ContainerSimulator`) tracking:
   - Per-app warm container instances (`busy_until`, `last_used`, `mem_mb`)
   - Concurrent invocations (spawning a new container if all existing warm containers for an app are busy)
   - Eviction of idle warm containers (`busy_until <= t`) when `used_memory + mem[app] > M`
   - Exact wasted memory-seconds integral over all idle container intervals
   - Overall and per-app cold-start rate, mean/p95/p99 added latency, and wasted GB-seconds
4. Automated Sanity Checks:
   - Check 1: M = 0 -> 100% cold-start rate, 0 wasted memory-seconds
   - Check 2: M = inf (zero duration) -> cold starts == exact number of active apps (first-invocation only)
   - Check 3: M = inf (real duration) -> 0 evictions, cold starts == exact sum of per-app peak concurrency
   - Check 4: Monotonicity of LRU across memory capacities & Fixed TTL across timeout windows
"""

from __future__ import annotations

import argparse
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage0_data import DEFAULT_DATA_DIR, MINUTE_COLS, DayDataset, load_day_full

DEFAULT_STAGE1_OUT = Path("outputs/stage1")
DAY_SECONDS = 86400.0


@dataclass(slots=True)
class Container:
    """Represents a single warm container instance in memory."""

    container_id: int
    app_id: str
    mem_mb: float
    busy_until: float
    last_used: float
    created_at: float


class Policy(ABC):
    """Unified eviction policy interface (Stages 1-4)."""

    name: str = "BasePolicy"
    ttl_s: float | None = None

    def reset(self) -> None:
        """Reset internal policy state before a new simulation run."""

    @abstractmethod
    def on_access(self, app: str, t: float) -> None:
        """Called on every invocation (both warm hit and cold start) of `app` at time `t`."""

    @abstractmethod
    def on_insert(self, app: str, t: float) -> None:
        """Called when a new container for `app` is inserted into the warm pool at time `t`."""

    @abstractmethod
    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        """Choose one idle container to evict from `candidates` at time `t`."""


class FixedTTLPolicy(Policy):
    """Industry-standard fixed keep-alive timeout policy (e.g., 10 minutes in OpenWhisk).

    Primarily reclaims containers once they have been idle for `ttl_s` seconds.
    If a hard memory cap `M` is also enforced and reached before TTL expiry, falls back
    to evicting the oldest idle container (LRU order).
    """

    def __init__(self, ttl_minutes: float = 10.0) -> None:
        self.ttl_minutes = float(ttl_minutes)
        self.ttl_s = self.ttl_minutes * 60.0
        self.name = f"FixedTTL-{self.ttl_minutes:g}m"

    def on_access(self, app: str, t: float) -> None:
        pass

    def on_insert(self, app: str, t: float) -> None:
        pass

    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        return min(candidates, key=lambda c: (c.last_used, c.container_id))


class LRUPolicy(Policy):
    """Least Recently Used (LRU) eviction policy: evicts the idle container with oldest `last_used`."""

    def __init__(self) -> None:
        self.name = "LRU"

    def on_access(self, app: str, t: float) -> None:
        pass

    def on_insert(self, app: str, t: float) -> None:
        pass

    def choose_victim(self, candidates: list[Container], t: float) -> Container:
        return min(candidates, key=lambda c: (c.last_used, c.container_id))


def sample_apps_stratified(
    ds: DayDataset,
    n_apps: int = 1000,
    max_daily_invocations: int = 10_000,
    seed: int = 42,
) -> DayDataset:
    """Select a reproducible stratified sample of `n_apps` across frequency buckets and trigger types.

    Apps with > `max_daily_invocations` (the top ~8% ultra-high-rate streaming apps that invoke
    continuously every few seconds and never go idle) are excluded so the discrete-event trace
    focuses on apps where keep-alive and eviction decisions actually happen.
    """
    meta = ds.app_metadata.copy()
    eligible = meta[(meta["total_invocations"] >= 1) & (meta["total_invocations"] <= max_daily_invocations)].copy()

    if len(eligible) <= n_apps:
        selected_apps = eligible.index
    else:
        # Define 6 log-spaced frequency buckets matching the heavy-tailed distribution
        bins = [0, 1, 10, 100, 500, 2000, max_daily_invocations + 1]
        labels = ["1", "2-10", "11-100", "101-500", "501-2000", "2001-10000"]
        eligible["freq_bucket"] = pd.cut(eligible["total_invocations"], bins=bins, labels=labels)
        eligible["stratum"] = eligible["freq_bucket"].astype(str) + "__" + eligible["trigger"].astype(str)

        rng = np.random.default_rng(seed)
        strata_counts = eligible["stratum"].value_counts()
        # Allocate proportional quota per stratum, ensuring at least 1 if stratum is non-empty
        raw_quotas = strata_counts / len(eligible) * n_apps
        quotas = np.floor(raw_quotas).astype(int)
        remainder = n_apps - int(quotas.sum())
        if remainder > 0:
            frac = (raw_quotas - quotas).sort_values(ascending=False)
            for st in frac.index[:remainder]:
                quotas[st] += 1

        chosen_indices: list[str] = []
        for stratum, count in quotas.items():
            if count <= 0:
                continue
            pool = eligible.index[eligible["stratum"] == stratum].to_numpy()
            take = min(len(pool), int(count))
            picked = rng.choice(pool, size=take, replace=False)
            chosen_indices.extend(picked.tolist())

        selected_apps = pd.Index(sorted(chosen_indices), name="HashApp")

    sub_inv = ds.invocations_per_app.loc[selected_apps].copy()
    sub_meta = ds.app_metadata.loc[selected_apps].copy()
    return DayDataset(day=ds.day, invocations_per_app=sub_inv, app_metadata=sub_meta)


def counts_to_events(
    invocations_per_app: pd.DataFrame,
    seed: int = 42,
    day_offset_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Convert an (apps x 1440) per-minute count table into time-sorted arrival events.

    For each app and minute `m` (0..1439) with `n > 0` invocations, generates `n` uniform random
    timestamps in `[day_offset_s + m*60, day_offset_s + (m+1)*60)` using a fixed random seed,
    then merges and sorts all events chronologically.

    Returns:
        event_times: float64 array of shape (N_events,) sorted in non-decreasing order
        event_app_idx: int32 array of shape (N_events,) indexing into `app_ids`
        app_ids: list of HashApp strings of length N_apps
    """
    app_ids = invocations_per_app.index.astype(str).tolist()
    counts = invocations_per_app[MINUTE_COLS].to_numpy(dtype=np.int64)

    nz_app_idx, nz_min_idx = np.nonzero(counts > 0)
    nz_counts = counts[nz_app_idx, nz_min_idx]

    total_events = int(nz_counts.sum())
    if total_events == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32), app_ids

    expanded_app_idx = np.repeat(nz_app_idx.astype(np.int32), nz_counts)
    expanded_min_idx = np.repeat(nz_min_idx.astype(np.float64), nz_counts)

    rng = np.random.default_rng(seed)
    offsets_within_minute = rng.uniform(0.0, 60.0, size=total_events)
    raw_times = day_offset_s + expanded_min_idx * 60.0 + offsets_within_minute

    # Stable argsort so ties preserve deterministic app order
    order = np.argsort(raw_times, kind="mergesort")
    return raw_times[order], expanded_app_idx[order], app_ids


@dataclass
class SimulationMetrics:
    """Comprehensive output metrics from a single simulation replay."""

    policy_name: str
    memory_capacity_mb: float
    total_invocations: int
    total_apps: int
    cold_starts: int
    warm_hits: int
    evictions: int
    ttl_expirations: int
    uncached_cold_starts: int
    cold_start_rate: float
    total_cold_start_latency_s: float
    mean_added_latency_s: float
    p95_added_latency_s: float
    p99_added_latency_s: float
    wasted_memory_mb_s: float
    wasted_memory_gb_s: float
    peak_used_memory_mb: float
    peak_total_active_Plus_idle_mb: float
    runtime_s: float
    per_app_stats: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    def to_dict(self) -> dict:
        return {
            "policy_name": self.policy_name,
            "memory_capacity_mb": (
                None if np.isinf(self.memory_capacity_mb) else round(float(self.memory_capacity_mb), 2)
            ),
            "total_invocations": int(self.total_invocations),
            "total_apps": int(self.total_apps),
            "cold_starts": int(self.cold_starts),
            "warm_hits": int(self.warm_hits),
            "evictions": int(self.evictions),
            "ttl_expirations": int(self.ttl_expirations),
            "uncached_cold_starts": int(self.uncached_cold_starts),
            "cold_start_rate": round(float(self.cold_start_rate), 6),
            "total_cold_start_latency_s": round(float(self.total_cold_start_latency_s), 3),
            "mean_added_latency_s": round(float(self.mean_added_latency_s), 5),
            "p95_added_latency_s": round(float(self.p95_added_latency_s), 5),
            "p99_added_latency_s": round(float(self.p99_added_latency_s), 5),
            "wasted_memory_mb_s": round(float(self.wasted_memory_mb_s), 2),
            "wasted_memory_gb_s": round(float(self.wasted_memory_gb_s), 4),
            "peak_used_memory_mb": round(float(self.peak_used_memory_mb), 2),
            "runtime_s": round(float(self.runtime_s), 4),
        }


class ContainerSimulator:
    """Discrete-event serverless container pool simulator."""

    def __init__(
        self,
        ds: DayDataset,
        event_times: np.ndarray | None = None,
        event_app_idx: np.ndarray | None = None,
        seed: int = 42,
        cold_cost_col: str = "cold_cost_s",
        override_duration_s: float | None = None,
    ) -> None:
        self.ds = ds
        self.app_ids = ds.invocations_per_app.index.astype(str).tolist()
        self.num_apps = len(self.app_ids)

        if event_times is None or event_app_idx is None:
            event_times, event_app_idx, _ = counts_to_events(ds.invocations_per_app, seed=seed)
        self.event_times = event_times
        self.event_app_idx = event_app_idx

        meta = ds.app_metadata.loc[self.app_ids]
        self.mem_mb_arr = meta["mem_mb"].to_numpy(dtype=np.float64)
        if override_duration_s is not None:
            self.duration_s_arr = np.full(self.num_apps, float(override_duration_s), dtype=np.float64)
        else:
            self.duration_s_arr = meta["duration_s"].to_numpy(dtype=np.float64)
        self.cold_cost_s_arr = meta[cold_cost_col].to_numpy(dtype=np.float64)
        self.trigger_arr = meta["trigger"].astype(str).to_numpy()

    def run(
        self,
        policy: Policy,
        memory_capacity_mb: float = float("inf"),
        horizon_s: float = DAY_SECONDS,
        collect_per_app: bool = True,
    ) -> SimulationMetrics:
        """Replay the event stream under `policy` and memory limit `memory_capacity_mb`."""
        t0 = time.perf_counter()
        policy.reset()

        M = float(memory_capacity_mb)
        ttl_s = policy.ttl_s

        # Pool state: app_idx -> list of warm Container instances
        containers_by_app: list[list[Container]] = [[] for _ in range(self.num_apps)]
        all_containers: dict[int, Container] = {}
        next_cid = 1

        used_memory_mb = 0.0
        peak_used_memory_mb = 0.0

        cold_starts = 0
        warm_hits = 0
        evictions = 0
        ttl_expirations = 0
        uncached_cold_starts = 0
        total_cold_start_latency_s = 0.0
        wasted_memory_mb_s = 0.0

        app_invocations = np.zeros(self.num_apps, dtype=np.int64)
        app_cold_starts = np.zeros(self.num_apps, dtype=np.int64)
        app_cold_latency_s = np.zeros(self.num_apps, dtype=np.float64)
        app_wasted_mb_s = np.zeros(self.num_apps, dtype=np.float64)
        app_index_map = {app_id: idx for idx, app_id in enumerate(self.app_ids)}

        event_times = self.event_times
        event_app_idx = self.event_app_idx
        mem_mb_arr = self.mem_mb_arr
        duration_s_arr = self.duration_s_arr
        cold_cost_s_arr = self.cold_cost_s_arr
        app_ids = self.app_ids

        n_events = len(event_times)
        added_latencies = np.zeros(n_events, dtype=np.float64)

        for i in range(n_events):
            t = float(event_times[i])
            a_idx = int(event_app_idx[i])
            app_id = app_ids[a_idx]
            app_mem = float(mem_mb_arr[a_idx])
            app_dur = float(duration_s_arr[a_idx])
            app_cost = float(cold_cost_s_arr[a_idx])

            app_invocations[a_idx] += 1

            # 1. If policy uses a TTL, lazily expire any container of this app (or globally when needed)
            app_list = containers_by_app[a_idx]
            if ttl_s is not None and app_list:
                kept: list[Container] = []
                for c in app_list:
                    if c.busy_until + ttl_s <= t:
                        # Expired at c.busy_until + ttl_s
                        wasted = ttl_s * c.mem_mb
                        wasted_memory_mb_s += wasted
                        app_wasted_mb_s[a_idx] += wasted
                        used_memory_mb -= c.mem_mb
                        all_containers.pop(c.container_id, None)
                        ttl_expirations += 1
                    else:
                        kept.append(c)
                if len(kept) != len(app_list):
                    containers_by_app[a_idx] = kept
                    app_list = kept

            # 2. Check if app has an idle warm container at time `t` (c.busy_until <= t)
            hit_container: Container | None = None
            if app_list:
                for c in app_list:
                    if c.busy_until <= t:
                        if hit_container is None or c.last_used > hit_container.last_used:
                            hit_container = c

            if hit_container is not None:
                # Warm hit!
                warm_hits += 1
                idle_time = t - hit_container.busy_until
                if idle_time > 0.0:
                    wasted = idle_time * hit_container.mem_mb
                    wasted_memory_mb_s += wasted
                    app_wasted_mb_s[a_idx] += wasted
                hit_container.last_used = t
                hit_container.busy_until = t + app_dur
                policy.on_access(app_id, t)
            else:
                # Cold start!
                cold_starts += 1
                app_cold_starts[a_idx] += 1
                total_cold_start_latency_s += app_cost
                app_cold_latency_s[a_idx] += app_cost
                added_latencies[i] = app_cost

                # If TTL is active and we are near capacity, sweep expired containers globally first
                if ttl_s is not None and used_memory_mb + app_mem > M and all_containers:
                    expired_cids = [
                        cid for cid, c in all_containers.items() if c.busy_until + ttl_s <= t
                    ]
                    for cid in expired_cids:
                        c = all_containers.pop(cid)
                        c_a_idx = app_index_map[c.app_id]
                        containers_by_app[c_a_idx].remove(c)
                        wasted = ttl_s * c.mem_mb
                        wasted_memory_mb_s += wasted
                        app_wasted_mb_s[c_a_idx] += wasted
                        used_memory_mb -= c.mem_mb
                        ttl_expirations += 1

                # Evict idle containers while used_memory_mb + app_mem > M
                if used_memory_mb + app_mem > M:
                    idle_candidates = [c for c in all_containers.values() if c.busy_until <= t]
                    while used_memory_mb + app_mem > M and idle_candidates:
                        victim = policy.choose_victim(idle_candidates, t)
                        idle_candidates.remove(victim)
                        all_containers.pop(victim.container_id)
                        v_a_idx = app_index_map[victim.app_id]
                        containers_by_app[v_a_idx].remove(victim)

                        idle_time = t - victim.busy_until
                        if ttl_s is not None and idle_time >= ttl_s:
                            wasted = ttl_s * victim.mem_mb
                            ttl_expirations += 1
                        else:
                            wasted = max(0.0, idle_time) * victim.mem_mb
                            evictions += 1

                        wasted_memory_mb_s += wasted
                        app_wasted_mb_s[v_a_idx] += wasted
                        used_memory_mb -= victim.mem_mb

                # Admit new container if it fits within memory capacity M
                if used_memory_mb + app_mem <= M:
                    new_c = Container(
                        container_id=next_cid,
                        app_id=app_id,
                        mem_mb=app_mem,
                        busy_until=t + app_dur,
                        last_used=t,
                        created_at=t,
                    )
                    next_cid += 1
                    containers_by_app[a_idx].append(new_c)
                    all_containers[new_c.container_id] = new_c
                    used_memory_mb += app_mem
                    if used_memory_mb > peak_used_memory_mb:
                        peak_used_memory_mb = used_memory_mb
                    policy.on_insert(app_id, t)
                else:
                    # Cannot fit in cache pool (e.g., M=0 or all pool memory is locked by busy containers)
                    uncached_cold_starts += 1

                policy.on_access(app_id, t)

        # 3. End-of-day accounting: integrate idle memory for containers still warm at `horizon_s`
        for cid, c in list(all_containers.items()):
            c_a_idx = app_index_map[c.app_id]
            if c.busy_until < horizon_s:
                if ttl_s is not None:
                    idle_end = min(horizon_s, c.busy_until + ttl_s)
                    if c.busy_until + ttl_s <= horizon_s:
                        ttl_expirations += 1
                else:
                    idle_end = horizon_s
                idle_time = max(0.0, idle_end - c.busy_until)
                wasted = idle_time * c.mem_mb
                wasted_memory_mb_s += wasted
                app_wasted_mb_s[c_a_idx] += wasted

        runtime_s = time.perf_counter() - t0
        cs_rate = cold_starts / max(1, n_events)
        mean_lat = float(added_latencies.mean()) if n_events > 0 else 0.0
        p95_lat = float(np.percentile(added_latencies, 95)) if n_events > 0 else 0.0
        p99_lat = float(np.percentile(added_latencies, 99)) if n_events > 0 else 0.0

        per_app_df = pd.DataFrame()
        if collect_per_app:
            per_app_df = pd.DataFrame(
                {
                    "HashApp": self.app_ids,
                    "trigger": self.trigger_arr,
                    "mem_mb": self.mem_mb_arr,
                    "duration_s": self.duration_s_arr,
                    "cold_cost_s": self.cold_cost_s_arr,
                    "invocations": app_invocations,
                    "cold_starts": app_cold_starts,
                    "cold_start_rate": np.where(
                        app_invocations > 0, app_cold_starts / app_invocations, 0.0
                    ),
                    "cold_latency_s": app_cold_latency_s,
                    "wasted_memory_mb_s": app_wasted_mb_s,
                }
            ).set_index("HashApp")

        return SimulationMetrics(
            policy_name=policy.name,
            memory_capacity_mb=M,
            total_invocations=n_events,
            total_apps=int((app_invocations > 0).sum()),
            cold_starts=cold_starts,
            warm_hits=warm_hits,
            evictions=evictions,
            ttl_expirations=ttl_expirations,
            uncached_cold_starts=uncached_cold_starts,
            cold_start_rate=cs_rate,
            total_cold_start_latency_s=total_cold_start_latency_s,
            mean_added_latency_s=mean_lat,
            p95_added_latency_s=p95_lat,
            p99_added_latency_s=p99_lat,
            wasted_memory_mb_s=wasted_memory_mb_s,
            wasted_memory_gb_s=wasted_memory_mb_s / 1024.0,
            peak_used_memory_mb=peak_used_memory_mb,
            peak_total_active_Plus_idle_mb=peak_used_memory_mb,
            runtime_s=runtime_s,
            per_app_stats=per_app_df,
        )


def compute_exact_peak_concurrency_per_app(
    event_times: np.ndarray,
    event_app_idx: np.ndarray,
    duration_s_arr: np.ndarray,
    num_apps: int,
) -> np.ndarray:
    """Independently compute the exact peak number of overlapping invocations per app."""
    peak_conc = np.zeros(num_apps, dtype=np.int64)
    for a_idx in range(num_apps):
        mask = event_app_idx == a_idx
        if not np.any(mask):
            continue
        t_arr = event_times[mask]
        dur = float(duration_s_arr[a_idx])
        if dur <= 0.0:
            peak_conc[a_idx] = 1
            continue
        # Track active end times cleanly using the same greedy reuse rule
        busy_end_times: list[float] = []
        for t in t_arr:
            reused_idx = -1
            best_last = -1.0
            for idx, b_end in enumerate(busy_end_times):
                if b_end <= t:
                    if b_end > best_last:
                        best_last = b_end
                        reused_idx = idx
            if reused_idx >= 0:
                busy_end_times[reused_idx] = float(t) + dur
            else:
                busy_end_times.append(float(t) + dur)
        peak_conc[a_idx] = len(busy_end_times)
    return peak_conc


def run_stage1_sanity_checks(ds_sample: DayDataset, seed: int = 42) -> dict:
    """Run and assert all Stage 1 sanity checks on the replay simulator."""
    sim_real = ContainerSimulator(ds_sample, seed=seed)
    sim_zero_dur = ContainerSimulator(
        ds_sample,
        event_times=sim_real.event_times,
        event_app_idx=sim_real.event_app_idx,
        override_duration_s=0.0,
    )

    # Sanity Check 1: Zero Memory (M = 0) -> every invocation is a cold start, 0 wasted memory
    m0_res = sim_real.run(LRUPolicy(), memory_capacity_mb=0.0)
    assert m0_res.cold_starts == m0_res.total_invocations, (
        f"Sanity Check 1 FAILED: Expected {m0_res.total_invocations} cold starts at M=0, got {m0_res.cold_starts}"
    )
    assert m0_res.cold_start_rate == 1.0, "Sanity Check 1 FAILED: Cold-start rate must be 1.0 at M=0"
    assert m0_res.wasted_memory_mb_s == 0.0, "Sanity Check 1 FAILED: Wasted memory must be 0.0 at M=0"

    # Sanity Check 2: Infinite Memory (M = inf, zero duration) -> strictly 1 cold start per active app
    minf_zero_res = sim_zero_dur.run(LRUPolicy(), memory_capacity_mb=float("inf"))
    assert minf_zero_res.cold_starts == minf_zero_res.total_apps, (
        f"Sanity Check 2 FAILED: Expected {minf_zero_res.total_apps} first-invocation cold starts at M=inf (dur=0), "
        f"got {minf_zero_res.cold_starts}"
    )
    assert minf_zero_res.evictions == 0, "Sanity Check 2 FAILED: Expected 0 evictions at M=inf"

    # Sanity Check 3: Infinite Memory (M = inf, real duration) -> 0 evictions, cold starts == exact peak concurrency sum
    minf_real_res = sim_real.run(LRUPolicy(), memory_capacity_mb=float("inf"))
    expected_peak_conc = compute_exact_peak_concurrency_per_app(
        sim_real.event_times, sim_real.event_app_idx, sim_real.duration_s_arr, sim_real.num_apps
    )
    assert minf_real_res.evictions == 0, "Sanity Check 3 FAILED: Expected 0 evictions at M=inf"
    assert minf_real_res.cold_starts == int(expected_peak_conc.sum()), (
        f"Sanity Check 3 FAILED: Expected {int(expected_peak_conc.sum())} cold starts from concurrency bursts, "
        f"got {minf_real_res.cold_starts}"
    )

    # Sanity Check 4: Monotonicity of LRU across memory capacities & Fixed TTL across timeouts
    mem_budgets = [0.0, 2_000.0, 5_000.0, 10_000.0, 25_000.0, 50_000.0, 100_000.0, float("inf")]
    lru_sweep = [sim_real.run(LRUPolicy(), memory_capacity_mb=m, collect_per_app=False) for m in mem_budgets]
    for prev, curr in zip(lru_sweep, lru_sweep[1:]):
        assert curr.cold_starts <= prev.cold_starts, (
            f"Sanity Check 4a FAILED: LRU cold starts increased when memory grew from {prev.memory_capacity_mb} "
            f"to {curr.memory_capacity_mb}"
        )

    ttl_minutes_list = [1.0, 5.0, 10.0, 20.0, 60.0]
    ttl_sweep = [
        sim_real.run(FixedTTLPolicy(ttl_minutes=tm), memory_capacity_mb=float("inf"), collect_per_app=False)
        for tm in ttl_minutes_list
    ]
    for prev, curr in zip(ttl_sweep, ttl_sweep[1:]):
        assert curr.cold_starts <= prev.cold_starts, "Sanity Check 4b FAILED: TTL cold starts must decrease as TTL grows"
        assert curr.wasted_memory_gb_s >= prev.wasted_memory_gb_s, (
            "Sanity Check 4b FAILED: TTL wasted memory must increase as TTL grows"
        )

    return {
        "all_sanity_checks_passed": True,
        "sample_info": {
            "num_apps": sim_real.num_apps,
            "total_events": int(len(sim_real.event_times)),
            "total_unique_app_first_invocations": int(minf_zero_res.total_apps),
            "total_concurrency_burst_cold_starts": int(minf_real_res.cold_starts - minf_zero_res.total_apps),
            "peak_memory_at_inf_mb": round(float(minf_real_res.peak_used_memory_mb), 2),
        },
        "check_1_zero_memory": m0_res.to_dict(),
        "check_2_infinite_memory_zero_duration": minf_zero_res.to_dict(),
        "check_3_infinite_memory_real_duration": minf_real_res.to_dict(),
        "check_4a_lru_memory_sweep": [r.to_dict() for r in lru_sweep],
        "check_4b_fixed_ttl_sweep": [r.to_dict() for r in ttl_sweep],
    }


def plot_stage1_verification(results: dict, out_path: Path) -> None:
    """Plot Stage 1 verification results (LRU memory sweep & Fixed TTL sweep)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lru_rows = results["check_4a_lru_memory_sweep"]
    ttl_rows = results["check_4b_fixed_ttl_sweep"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=140)
    fig.suptitle(
        f"Stage 1 Simulator Verification — {results['sample_info']['num_apps']:,} Stratified Apps, "
        f"{results['sample_info']['total_events']:,} Events (Day 01)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Cold-Start Rate vs Memory Capacity (LRU)
    ax = axes[0]
    finite_rows = [r for r in lru_rows if r["memory_capacity_mb"] is not None]
    inf_row = next(r for r in lru_rows if r["memory_capacity_mb"] is None)
    x_gb = [r["memory_capacity_mb"] / 1024.0 for r in finite_rows]
    y_rate = [r["cold_start_rate"] * 100.0 for r in finite_rows]
    ax.plot(x_gb, y_rate, marker="o", lw=2, color="#1f77b4", label="LRU Cold-Start Rate (%)")
    ax.axhline(
        inf_row["cold_start_rate"] * 100.0,
        color="#2a9d8f",
        ls="--",
        lw=1.6,
        label=f"M = ∞ Floor ({inf_row['cold_start_rate']*100:.2f}%)",
    )
    ax.set_xlabel("Memory Capacity M (GB)")
    ax.set_ylabel("Cold-Start Rate (%)")
    ax.set_title("1. LRU Sanity Sweep: Cold-Start Rate vs. Memory Limit")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    # Panel 2: Latency vs Wasted Memory Trade-off (LRU Memory Sweep vs Fixed TTL Sweep)
    ax = axes[1]
    lru_wasted_gb_hr = [r["wasted_memory_gb_s"] / 3600.0 for r in lru_rows if r["memory_capacity_mb"] != 0]
    lru_tot_lat_k = [r["total_cold_start_latency_s"] / 1e3 for r in lru_rows if r["memory_capacity_mb"] != 0]
    ttl_wasted_gb_hr = [r["wasted_memory_gb_s"] / 3600.0 for r in ttl_rows]
    ttl_tot_lat_k = [r["total_cold_start_latency_s"] / 1e3 for r in ttl_rows]

    ax.plot(
        lru_wasted_gb_hr,
        lru_tot_lat_k,
        marker="o",
        lw=2,
        color="#1f77b4",
        label="LRU (sweeping Memory M)",
    )
    ax.plot(
        ttl_wasted_gb_hr,
        ttl_tot_lat_k,
        marker="s",
        lw=2,
        color="#e76f51",
        ls="--",
        label="Fixed TTL (1m, 5m, 10m, 20m, 60m)",
    )
    for r in ttl_rows:
        ax.annotate(
            r["policy_name"].replace("FixedTTL-", ""),
            (r["wasted_memory_gb_s"] / 3600.0, r["total_cold_start_latency_s"] / 1e3),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_xlabel("Wasted Memory (GB·hours of idle container time)")
    ax.set_ylabel("Total Cold-Start Latency (×10³ seconds)")
    ax.set_title("2. Initial Latency vs. Wasted Memory Trade-off")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 simulator and sanity checks.")
    parser.add_argument("--day", type=int, default=1)
    parser.add_argument("--n-apps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE1_OUT)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1] Loading Day {args.day:02d} dataset...")
    ds_full = load_day_full(d=args.day, data_dir=args.data_dir)
    print(f"[Stage 1] Sampling {args.n_apps} stratified apps (seed={args.seed})...")
    ds_sample = sample_apps_stratified(ds_full, n_apps=args.n_apps, seed=args.seed)

    print("[Stage 1] Running simulator sanity checks and trivial policy sweeps...")
    results = run_stage1_sanity_checks(ds_sample, seed=args.seed)

    summary_path = args.out_dir / f"stage1_day{args.day:02d}_verification.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    plot_path = args.out_dir / f"stage1_day{args.day:02d}_verification.png"
    plot_stage1_verification(results, plot_path)

    print(f"[Stage 1] ALL SANITY CHECKS PASSED! Results saved to {summary_path}")
    print(f"[Stage 1] Verification plot saved to {plot_path}")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
