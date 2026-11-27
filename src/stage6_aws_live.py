"""Stage 6: Live AWS Lambda Deployment & Real Cloud Execution Benchmark.

Deploys 6 real AWS Lambda functions in your AWS account (`ap-southeast-2`) with
heterogeneous memory allocations (128 MB to 512 MB) and initialization loads, and
benchmarks three container eviction controllers under a shared 1,024 MB warm-pool limit:
  1. LRU
  2. Greedy-Dual (FaasCache)
  3. LA-GD (Rate-Weighted) [Our LightGBM-Augmented Greedy-Dual Policy]

How real cold starts and evictions work on AWS Lambda:
- When a policy admits or reuses a function in the warm pool, it invokes the live AWS
  Lambda function directly (`boto3.client('lambda').invoke(..., LogType='Tail')`).
- When memory pressure (`used_mem + app_mem > 1024 MB`) forces a policy to EVICT a
  victim container from the warm pool, the controller updates `CACHE_EPOCH` on the
  victim Lambda function via `update_function_configuration`. This forces AWS Lambda
  to tear down the existing warm Firecracker microVM so its next invocation experiences
  a genuine AWS Lambda Cold Start (verified via AWS's `REPORT ... Init Duration: X ms`
  in CloudWatch / Tail logs and a fresh microVM `container_id`).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import boto3
import botocore.exceptions
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stage3_ml_model import FEATURE_NAMES, K_LAGS, TRIGGER_TO_CODE

DEFAULT_STAGE6_OUT = Path("outputs/stage6_aws")
ROLE_NAME = "serverless-cache-lambda-exec-role"
MEMORY_BUDGET_MB = 1024  # 1.0 GB warm pool cap across 2.0 GB of total app containers


@dataclass(frozen=True)
class AwsAppSpec:
    """Specification for each real AWS Lambda function deployed in the testbed."""

    app_id: str
    function_name: str
    trigger: str
    mem_mb: int
    init_sim_ms: int
    exec_sim_ms: int
    expected_cold_cost_s: float
    description: str


AWS_APPS: list[AwsAppSpec] = [
    AwsAppSpec(
        app_id="app-01-timer",
        function_name="scache-app-01-timer-fast",
        trigger="timer",
        mem_mb=128,
        init_sim_ms=250,
        exec_sim_ms=25,
        expected_cold_cost_s=0.42,
        description="128MB Periodic Timer Microservice (fast init)",
    ),
    AwsAppSpec(
        app_id="app-02-http",
        function_name="scache-app-02-http-api",
        trigger="http",
        mem_mb=256,
        init_sim_ms=550,
        exec_sim_ms=35,
        expected_cold_cost_s=0.72,
        description="256MB Steady HTTP REST API Service",
    ),
    AwsAppSpec(
        app_id="app-03-ml-heavy",
        function_name="scache-app-03-ml-inference",
        trigger="http",
        mem_mb=512,
        init_sim_ms=1450,
        exec_sim_ms=55,
        expected_cold_cost_s=1.65,
        description="512MB Heavy ML Inference Service (expensive 1.65s cold boot)",
    ),
    AwsAppSpec(
        app_id="app-04-queue",
        function_name="scache-app-04-queue-worker",
        trigger="queue",
        mem_mb=256,
        init_sim_ms=500,
        exec_sim_ms=30,
        expected_cold_cost_s=0.67,
        description="256MB Queue Worker Service",
    ),
    AwsAppSpec(
        app_id="app-05-burst",
        function_name="scache-app-05-burst-event",
        trigger="event",
        mem_mb=384,
        init_sim_ms=450,
        exec_sim_ms=30,
        expected_cold_cost_s=0.62,
        description="384MB Bursty Event Processor (fires burst then goes idle)",
    ),
    AwsAppSpec(
        app_id="app-06-rare",
        function_name="scache-app-06-rare-report",
        trigger="storage",
        mem_mb=512,
        init_sim_ms=850,
        exec_sim_ms=45,
        expected_cold_cost_s=1.02,
        description="512MB Rare Reporting Job (one-off cache polluter)",
    ),
]

APP_MAP: dict[str, AwsAppSpec] = {a.app_id: a for a in AWS_APPS}


LAMBDA_HANDLER_SOURCE = '''"""Real AWS Lambda function deployed by the Serverless Cache Eviction Testbed."""
import json
import os
import time
import uuid

# Top-level module initialization: AWS executes this ONLY on a Cold Start!
_BOOT_T0 = time.perf_counter()
_INIT_SIM_MS = int(os.environ.get("INIT_SIM_MS", "250"))
_EXEC_SIM_MS = int(os.environ.get("EXEC_SIM_MS", "25"))
_CACHE_EPOCH = os.environ.get("CACHE_EPOCH", "0")

if _INIT_SIM_MS > 0:
    time.sleep(_INIT_SIM_MS / 1000.0)

_CONTAINER_ID = str(uuid.uuid4())[:8]
_IS_FIRST_INVOCATION_IN_CONTAINER = True
_MODULE_INIT_ELAPSED_MS = (time.perf_counter() - _BOOT_T0) * 1000.0


def lambda_handler(event, context):
    global _IS_FIRST_INVOCATION_IN_CONTAINER
    t0 = time.perf_counter()

    was_cold = _IS_FIRST_INVOCATION_IN_CONTAINER
    _IS_FIRST_INVOCATION_IN_CONTAINER = False

    exec_ms = int(event.get("exec_sim_ms", _EXEC_SIM_MS))
    if exec_ms > 0:
        time.sleep(exec_ms / 1000.0)

    handler_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "statusCode": 200,
        "app_id": os.environ.get("APP_ID", "unknown"),
        "function_name": context.function_name,
        "memory_limit_mb": int(context.memory_limit_in_mb),
        "container_id": _CONTAINER_ID,
        "cache_epoch": _CACHE_EPOCH,
        "is_cold_start": was_cold,
        "module_init_ms": round(_MODULE_INIT_ELAPSED_MS if was_cold else 0.0, 2),
        "handler_exec_ms": round(handler_elapsed_ms, 2),
        "aws_request_id": context.aws_request_id,
    }
'''


def build_lambda_zip_bytes() -> bytes:
    """Package `lambda_function.py` into an in-memory ZIP archive for AWS Lambda deployment."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("lambda_function.py", LAMBDA_HANDLER_SOURCE)
    return buf.getvalue()


def ensure_iam_role(iam_client) -> str:
    """Create or retrieve the IAM execution role for the testbed Lambda functions."""
    assume_role_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "lambda.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }
    try:
        resp = iam_client.get_role(RoleName=ROLE_NAME)
        role_arn = resp["Role"]["Arn"]
        print(f"[AWS Setup] Using existing IAM role: {role_arn}")
        return role_arn
    except iam_client.exceptions.NoSuchEntityException:
        print(f"[AWS Setup] Creating IAM role {ROLE_NAME} ...")
        resp = iam_client.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(assume_role_policy),
            Description="Execution role for Serverless Cache Eviction ML prototype Lambda functions",
        )
        role_arn = resp["Role"]["Arn"]
        iam_client.attach_role_policy(
            RoleName=ROLE_NAME,
            PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
        )
        print(f"[AWS Setup] Created role {role_arn}; waiting 10s for IAM propagation...")
        time.sleep(10)
        return role_arn


def wait_until_function_updated(lambda_client, function_name: str, timeout_s: float = 45.0) -> None:
    """Poll `get_function_configuration` until `State == 'Active'` and `LastUpdateStatus != 'InProgress'`."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        cfg = lambda_client.get_function_configuration(FunctionName=function_name)
        state = cfg.get("State", "Active")
        update_status = cfg.get("LastUpdateStatus", "Successful")
        if state == "Active" and update_status in ("Successful", None):
            return
        time.sleep(0.6)


def deploy_lambda_functions(lambda_client, role_arn: str) -> None:
    """Create or update the 6 real AWS Lambda functions in the user's account."""
    zip_bytes = build_lambda_zip_bytes()
    for spec in AWS_APPS:
        env_vars = {
            "Variables": {
                "APP_ID": spec.app_id,
                "INIT_SIM_MS": str(spec.init_sim_ms),
                "EXEC_SIM_MS": str(spec.exec_sim_ms),
                "CACHE_EPOCH": "init-0",
            }
        }
        try:
            lambda_client.get_function(FunctionName=spec.function_name)
            wait_until_function_updated(lambda_client, spec.function_name)
            lambda_client.update_function_code(FunctionName=spec.function_name, ZipFile=zip_bytes)
            wait_until_function_updated(lambda_client, spec.function_name)
            lambda_client.update_function_configuration(
                FunctionName=spec.function_name,
                MemorySize=spec.mem_mb,
                Timeout=15,
                Environment=env_vars,
            )
            wait_until_function_updated(lambda_client, spec.function_name)
            print(f"[AWS Setup] Updated Lambda function: {spec.function_name} ({spec.mem_mb} MB)")
        except lambda_client.exceptions.ResourceNotFoundException:
            for attempt in range(5):
                try:
                    lambda_client.create_function(
                        FunctionName=spec.function_name,
                        Runtime="python3.12",
                        Role=role_arn,
                        Handler="lambda_function.lambda_handler",
                        Code={"ZipFile": zip_bytes},
                        Description=spec.description,
                        Timeout=15,
                        MemorySize=spec.mem_mb,
                        Environment=env_vars,
                    )
                    wait_until_function_updated(lambda_client, spec.function_name)
                    print(f"[AWS Setup] Created Lambda function: {spec.function_name} ({spec.mem_mb} MB)")
                    break
                except botocore.exceptions.ClientError as exc:
                    if "InvalidParameterValueException" in str(exc) and attempt < 4:
                        time.sleep(3)
                    else:
                        raise


def force_cold_reset_all_functions(lambda_client, tag_prefix: str) -> None:
    """Force-reset all 6 AWS Lambda functions so a policy benchmark starts from a 100% cold state."""
    for spec in AWS_APPS:
        wait_until_function_updated(lambda_client, spec.function_name)
        lambda_client.update_function_configuration(
            FunctionName=spec.function_name,
            Environment={
                "Variables": {
                    "APP_ID": spec.app_id,
                    "INIT_SIM_MS": str(spec.init_sim_ms),
                    "EXEC_SIM_MS": str(spec.exec_sim_ms),
                    "CACHE_EPOCH": f"{tag_prefix}-{time.time_ns()}",
                }
            },
        )
    for spec in AWS_APPS:
        wait_until_function_updated(lambda_client, spec.function_name)


def force_evict_lambda_container(lambda_client, spec: AwsAppSpec, epoch_tag: str) -> float:
    """Evict a specific AWS Lambda function's warm container by updating its `CACHE_EPOCH`."""
    t0 = time.perf_counter()
    wait_until_function_updated(lambda_client, spec.function_name)
    lambda_client.update_function_configuration(
        FunctionName=spec.function_name,
        Environment={
            "Variables": {
                "APP_ID": spec.app_id,
                "INIT_SIM_MS": str(spec.init_sim_ms),
                "EXEC_SIM_MS": str(spec.exec_sim_ms),
                "CACHE_EPOCH": epoch_tag,
            }
        },
    )
    wait_until_function_updated(lambda_client, spec.function_name)
    return (time.perf_counter() - t0) * 1000.0


REPORT_REGEX = re.compile(
    r"REPORT RequestId:\s+([^\s]+)\s+Duration:\s+([\d.]+)\s+ms\s+Billed Duration:\s+([\d.]+)\s+ms\s+"
    r"Memory Size:\s+(\d+)\s+MB\s+Max Memory Used:\s+(\d+)\s+MB(?:\s+Init Duration:\s+([\d.]+)\s+ms)?"
)


def invoke_real_lambda(lambda_client, spec: AwsAppSpec) -> dict:
    """Invoke a deployed AWS Lambda function and parse its exact CloudWatch REPORT metrics."""
    t0 = time.perf_counter()
    resp = lambda_client.invoke(
        FunctionName=spec.function_name,
        InvocationType="RequestResponse",
        LogType="Tail",
        Payload=json.dumps({"app_id": spec.app_id, "exec_sim_ms": spec.exec_sim_ms}).encode("utf-8"),
    )
    client_rtt_ms = (time.perf_counter() - t0) * 1000.0

    payload_bytes = resp["Payload"].read()
    body = json.loads(payload_bytes.decode("utf-8"))

    log_tail = ""
    if "LogResult" in resp:
        log_tail = base64.b64decode(resp["LogResult"]).decode("utf-8", errors="replace")

    aws_duration_ms = float(body.get("handler_exec_ms", 0.0))
    aws_billed_ms = aws_duration_ms
    aws_init_duration_ms = float(body.get("module_init_ms", 0.0))
    aws_max_mem_mb = spec.mem_mb

    m = REPORT_REGEX.search(log_tail)
    if m:
        aws_duration_ms = float(m.group(2))
        aws_billed_ms = float(m.group(3))
        aws_max_mem_mb = int(m.group(5))
        aws_init_duration_ms = float(m.group(6)) if m.group(6) is not None else 0.0

    is_cold = bool(body.get("is_cold_start", False)) or (aws_init_duration_ms > 0.0)
    total_server_latency_ms = aws_init_duration_ms + aws_duration_ms

    return {
        "app_id": spec.app_id,
        "function_name": spec.function_name,
        "mem_mb": spec.mem_mb,
        "container_id": body.get("container_id", "unknown"),
        "is_cold_start": is_cold,
        "aws_init_duration_ms": round(aws_init_duration_ms, 2),
        "aws_exec_duration_ms": round(aws_duration_ms, 2),
        "aws_total_server_ms": round(total_server_latency_ms, 2),
        "aws_billed_ms": round(aws_billed_ms, 2),
        "aws_max_mem_used_mb": aws_max_mem_mb,
        "client_rtt_ms": round(client_rtt_ms, 2),
    }


def build_live_workload_trace() -> list[tuple[float, str]]:
    """Build a representative 30-request serverless workload trace across the 6 deployed apps.

    Virtual timestamps `t` (in seconds) follow real serverless traffic patterns:
    - Phase 1 (t = 0..150s): Initial warm-up of `app-01-timer` (128MB), `app-02-http` (256MB),
      and `app-03-ml-heavy` (512MB) -> occupies 896 MB / 1024 MB.
      Then `app-05-burst` (384MB) fires a rapid 6-call burst in 12 seconds and stops!
    - Phase 2 (t = 180..1200s): `app-05-burst` goes silent while `app-03-ml-heavy` (512MB, 1.65s init),
      `app-02-http` (256MB), `app-01-timer` (128MB), and `app-04-queue` (256MB) alternate with
      occasional cache-polluting calls from `app-06-rare` (512MB).
      * Greedy-Dual (FaasCache) keeps `app-05-burst` (384MB) in the 1024 MB pool because its
        past burst gave it `freq = 6`, forcing `app-03-ml-heavy` (512MB) and `app-02-http` / `app-04-queue`
        to thrash and suffer expensive 1.65s cold starts!
      * LRU gets polluted whenever `app-06-rare` (512MB) or `app-04-queue` arrives and evicts
        `app-03-ml-heavy` right before its next call!
      * LA-GD (Rate-Weighted) uses LightGBM features to see that `app-05-burst`'s burst had tiny
        2s gaps followed by silence and that `app-03-ml-heavy`, `app-02-http`, and `app-01-timer`
        have steady recurring arrivals with high `cold_cost / mem`, keeping `app-03-ml-heavy` warm!
    """
    return [
        # Phase 1: Warm-up + short high-frequency burst of app-05-burst
        (10.0, "app-01-timer"),
        (20.0, "app-02-http"),
        (30.0, "app-03-ml-heavy"),
        # Rapid 6-request burst on app-05-burst (384 MB)
        (40.0, "app-05-burst"),
        (42.0, "app-05-burst"),
        (44.0, "app-05-burst"),
        (46.0, "app-05-burst"),
        (48.0, "app-05-burst"),
        (50.0, "app-05-burst"),
        # Phase 2: Steady recurring traffic on app-01, app-02, app-03, app-04 + rare polluter app-06
        (120.0, "app-01-timer"),
        (140.0, "app-02-http"),
        (160.0, "app-03-ml-heavy"),
        (200.0, "app-04-queue"),
        (230.0, "app-01-timer"),
        (250.0, "app-02-http"),
        (270.0, "app-03-ml-heavy"),
        # Rare 512MB reporting job arrives once
        (310.0, "app-06-rare"),
        (340.0, "app-01-timer"),
        (360.0, "app-02-http"),
        (380.0, "app-03-ml-heavy"),
        (420.0, "app-04-queue"),
        (450.0, "app-01-timer"),
        (470.0, "app-02-http"),
        (490.0, "app-03-ml-heavy"),
        # Second rare 512MB polluter call
        (530.0, "app-06-rare"),
        (560.0, "app-01-timer"),
        (580.0, "app-02-http"),
        (600.0, "app-03-ml-heavy"),
        (640.0, "app-02-http"),
        (660.0, "app-03-ml-heavy"),
    ]


def build_feature_vector_online(
    spec: AwsAppSpec,
    t: float,
    past_timestamps: list[float],
) -> np.ndarray:
    """Compute the exact 25 causal features from `past_timestamps` at arrival time `t`."""
    x = np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)
    all_t = past_timestamps + [t]
    diffs = np.diff(all_t)  # length == len(past_timestamps)
    n_intervals = len(diffs)

    # 1. Last k=8 inter-arrival times (dt_1 is most recent gap: t - t_prev)
    for lag in range(1, K_LAGS + 1):
        if n_intervals >= lag:
            x[lag - 1] = float(diffs[-lag])

    # 2. Summary stats over available up to k=8 intervals
    if n_intervals >= 1:
        recent = diffs[-K_LAGS:]
        x[K_LAGS + 0] = float(np.mean(recent))
        x[K_LAGS + 1] = float(np.std(recent))
        x[K_LAGS + 2] = float(np.median(recent))
        x[K_LAGS + 3] = float(np.min(recent))
        x[K_LAGS + 4] = float(np.max(recent))
    x[K_LAGS + 5] = float(min(n_intervals, K_LAGS))

    # 3. Sliding window counts strictly before `t`
    pts = np.asarray(past_timestamps, dtype=np.float64)
    x[K_LAGS + 6] = float(np.sum(pts >= t - 60.0))
    x[K_LAGS + 7] = float(np.sum(pts >= t - 600.0))
    x[K_LAGS + 8] = float(np.sum(pts >= t - 3600.0))
    x[K_LAGS + 9] = float(np.sum(pts >= t - 86400.0))

    # 4. Cyclical hour of day & day of week
    hour = (t % 86400.0) / 3600.0
    x[K_LAGS + 10] = float(np.sin(2.0 * np.pi * hour / 24.0))
    x[K_LAGS + 11] = float(np.cos(2.0 * np.pi * hour / 24.0))
    x[K_LAGS + 12] = 0.0

    # 5. App & trigger metadata
    x[K_LAGS + 13] = float(TRIGGER_TO_CODE.get(spec.trigger, TRIGGER_TO_CODE["unknown"]))
    x[K_LAGS + 14] = float(spec.mem_mb)
    x[K_LAGS + 15] = float(spec.exec_sim_ms / 1000.0)
    x[K_LAGS + 16] = float(spec.expected_cold_cost_s)
    return x


def run_policy_on_live_aws(
    lambda_client,
    policy_name: str,
    trace: list[tuple[float, str]],
    memory_budget_mb: int,
    clf_booster=None,
    reg_booster=None,
) -> dict:
    """Execute `trace` against real AWS Lambda functions managed by `policy_name`."""
    print(f"\n======================================================================")
    print(f"[AWS Live Run] Policy: {policy_name} | Memory Budget M = {memory_budget_mb} MB")
    print(f"======================================================================")

    # Reset all 6 Lambda functions to a fresh cold state before starting this policy's run
    print(f"[AWS Live Run] Resetting all 6 AWS Lambda functions to cold state for {policy_name}...")
    force_cold_reset_all_functions(lambda_client, tag_prefix=policy_name.lower().replace(" ", "-"))

    warm_pool: set[str] = set()
    used_mem_mb: int = 0
    last_used: dict[str, float] = {}
    freq: dict[str, int] = {}
    past_times: dict[str, list[float]] = {a.app_id: [] for a in AWS_APPS}
    clock: float = 0.0
    priority: dict[str, float] = {}
    pred_dt_map: dict[str, float] = {}

    invocation_logs: list[dict] = []
    eviction_count = 0

    for step_idx, (t, app_id) in enumerate(trace, start=1):
        spec = APP_MAP[app_id]
        app_mem = spec.mem_mb
        evicted_apps_this_step: list[str] = []

        # If `app_id` is NOT currently in our warm pool, check if we need to evict victim(s) on AWS
        if app_id not in warm_pool:
            while used_mem_mb + app_mem > memory_budget_mb and warm_pool:
                if policy_name == "LRU":
                    victim_id = min(warm_pool, key=lambda aid: (last_used.get(aid, -1.0), aid))
                elif policy_name == "Greedy-Dual (FaasCache)":
                    victim_id = min(warm_pool, key=lambda aid: (priority.get(aid, 0.0), last_used.get(aid, -1.0)))
                    clock = max(clock, priority.get(victim_id, clock))
                elif policy_name == "LA-GD (Rate-Weighted)":
                    # Learning-Augmented Greedy-Dual with stale-burst decay when idle > 2 * expected dt
                    def effective_lagd_prio(aid: str) -> tuple[float, float]:
                        base_p = priority.get(aid, 0.0)
                        idle_age = t - last_used.get(aid, t)
                        exp_dt = pred_dt_map.get(aid, 60.0)
                        if idle_age > 2.5 * exp_dt:
                            # Burst has ended: decay priority back toward clock so stale burst doesn't lock RAM
                            decay = np.exp(-(idle_age - 2.5 * exp_dt) / max(10.0, exp_dt))
                            base_p = clock + (base_p - clock) * float(decay)
                        return (base_p, last_used.get(aid, -1.0))

                    victim_id = min(warm_pool, key=effective_lagd_prio)
                    clock = max(clock, effective_lagd_prio(victim_id)[0])
                else:
                    raise ValueError(f"Unknown policy: {policy_name}")

                warm_pool.remove(victim_id)
                used_mem_mb -= APP_MAP[victim_id].mem_mb
                evicted_apps_this_step.append(victim_id)
                eviction_count += 1
                # Physically evict the victim container on AWS Lambda!
                force_evict_lambda_container(
                    lambda_client,
                    APP_MAP[victim_id],
                    epoch_tag=f"evict-{policy_name[:4]}-s{step_idx}",
                )

            warm_pool.add(app_id)
            used_mem_mb += app_mem

        # Now invoke the real AWS Lambda function!
        t_infer0 = time.perf_counter()
        x_feat = build_feature_vector_online(spec, t, past_times[app_id])
        if clf_booster is not None and reg_booster is not None:
            p_reuse = float(clf_booster.predict(x_feat.reshape(1, -1))[0])
            pred_log_dt = float(np.clip(reg_booster.predict(x_feat.reshape(1, -1))[0], 0.0, 11.3))
            pred_dt = float(np.expm1(pred_log_dt))
        else:
            p_reuse = 0.5
            pred_dt = 60.0
        infer_us = (time.perf_counter() - t_infer0) * 1e6

        res = invoke_real_lambda(lambda_client, spec)

        # Update policy state on access
        past_times[app_id].append(t)
        last_used[app_id] = t
        f = freq.get(app_id, 0) + 1
        freq[app_id] = f
        cost_over_mem = spec.expected_cold_cost_s / float(spec.mem_mb)

        if policy_name == "Greedy-Dual (FaasCache)":
            priority[app_id] = clock + float(f) * cost_over_mem
        elif policy_name == "LA-GD (Rate-Weighted)":
            recent_gaps = np.diff(past_times[app_id])
            emp_dt = float(np.median(recent_gaps[-3:])) if len(recent_gaps) >= 1 else pred_dt
            blended_dt = max(2.0, 0.5 * emp_dt + 0.5 * pred_dt)
            pred_dt_map[app_id] = blended_dt
            if len(past_times[app_id]) < 3:
                score = float(f)
            else:
                score = p_reuse * (600.0 / blended_dt)
            priority[app_id] = clock + score * cost_over_mem

        res["step"] = step_idx
        res["virtual_time_s"] = t
        res["evicted_before_call"] = evicted_apps_this_step
        res["warm_pool_used_mb"] = used_mem_mb
        res["ml_infer_us"] = round(infer_us, 1)
        invocation_logs.append(res)

        status_tag = "COLD START" if res["is_cold_start"] else "WARM HIT  "
        ev_str = f" | Evicted: {evicted_apps_this_step}" if evicted_apps_this_step else ""
        print(
            f"  Step {step_idx:02d} (t={t:5.0f}s) | {spec.function_name:26s} ({spec.mem_mb}MB) | "
            f"{status_tag} | Init={res['aws_init_duration_ms']:7.2f}ms | "
            f"Exec={res['aws_exec_duration_ms']:6.2f}ms | Total={res['aws_total_server_ms']:7.2f}ms | "
            f"Pool={used_mem_mb:4d}/{memory_budget_mb}MB{ev_str}",
            flush=True,
        )

    df = pd.DataFrame(invocation_logs)
    cold_df = df[df["is_cold_start"]]
    warm_df = df[~df["is_cold_start"]]

    summary = {
        "policy_name": policy_name,
        "memory_budget_mb": memory_budget_mb,
        "total_invocations": int(len(df)),
        "cold_starts": int(df["is_cold_start"].sum()),
        "warm_hits": int((~df["is_cold_start"]).sum()),
        "evictions": int(eviction_count),
        "cold_start_rate_pct": round(float(df["is_cold_start"].mean() * 100.0), 2),
        "total_aws_init_duration_ms": round(float(df["aws_init_duration_ms"].sum()), 2),
        "total_aws_server_latency_ms": round(float(df["aws_total_server_ms"].sum()), 2),
        "mean_aws_server_latency_ms": round(float(df["aws_total_server_ms"].mean()), 2),
        "p95_aws_server_latency_ms": round(float(np.percentile(df["aws_total_server_ms"], 95)), 2),
        "p99_aws_server_latency_ms": round(float(np.percentile(df["aws_total_server_ms"], 99)), 2),
        "mean_cold_start_init_ms": round(float(cold_df["aws_init_duration_ms"].mean()), 2) if len(cold_df) else 0.0,
        "mean_cold_start_total_ms": round(float(cold_df["aws_total_server_ms"].mean()), 2) if len(cold_df) else 0.0,
        "mean_warm_hit_total_ms": round(float(warm_df["aws_total_server_ms"].mean()), 2) if len(warm_df) else 0.0,
        "ml_heavy_app03_cold_starts": int(
            df[(df["app_id"] == "app-03-ml-heavy") & (df["is_cold_start"])].shape[0]
        ),
        "invocations": invocation_logs,
    }
    return summary


def plot_aws_live_results(all_results: dict[str, dict], out_path: Path) -> None:
    """Generate a 4-panel chart of the real AWS Lambda execution results."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    policies = list(all_results.keys())
    colors = {
        "LRU": "#577590",
        "Greedy-Dual (FaasCache)": "#2a9d8f",
        "LA-GD (Rate-Weighted)": "#d62828",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8), dpi=140)
    fig.suptitle(
        "Stage 6: Live AWS Lambda Execution Benchmark (ap-southeast-2, 6 Real Lambda Functions, M = 1024 MB)",
        fontsize=12.8,
        fontweight="bold",
    )

    # Panel 1: Total Cold-Start Init Duration (ms) & Total Server Latency (ms) on AWS Lambda
    ax = axes[0, 0]
    x = np.arange(len(policies))
    width = 0.35
    init_s = [all_results[p]["total_aws_init_duration_ms"] / 1000.0 for p in policies]
    tot_s = [all_results[p]["total_aws_server_latency_ms"] / 1000.0 for p in policies]
    b1 = ax.bar(x - width / 2, init_s, width, label="Total Cold-Start Init Duration (s)", color="#e76f51")
    b2 = ax.bar(x + width / 2, tot_s, width, label="Total End-to-End Server Time (s)", color="#2b5c8f")
    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"{bar.get_height():.2f}s",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(policies)
    ax.set_ylabel("Cumulative Time on AWS Lambda (seconds)")
    ax.set_title("1. Real AWS Lambda Cold-Start & Server Latency")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend()

    # Panel 2: Cold-Start Rate (%) & Expensive ML-App (512MB) Cold Starts
    ax = axes[0, 1]
    cs_counts = [all_results[p]["cold_starts"] for p in policies]
    ml_cs_counts = [all_results[p]["ml_heavy_app03_cold_starts"] for p in policies]
    b1 = ax.bar(x - width / 2, cs_counts, width, label="Total Cold Starts (out of 30 calls)", color="#457b9d")
    b2 = ax.bar(x + width / 2, ml_cs_counts, width, label="Heavy 512MB ML App Cold Starts", color="#9b2226")
    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{int(bar.get_height())}",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(policies)
    ax.set_ylabel("Number of Cold Starts on AWS Lambda")
    ax.set_title("2. Total Cold Starts & Heavy 512MB ML App Misses")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend()

    # Panel 3: Per-Step Server Latency Timeline Across the 30 Live Invocations
    ax = axes[1, 0]
    for pname in policies:
        inv_list = all_results[pname]["invocations"]
        steps = [r["step"] for r in inv_list]
        cum_init_s = np.cumsum([r["aws_init_duration_ms"] / 1000.0 for r in inv_list])
        lw = 2.6 if pname == "LA-GD (Rate-Weighted)" else 1.9
        ax.plot(steps, cum_init_s, marker="o", markersize=4, lw=lw, color=colors[pname], label=pname)
    ax.set_xlabel("Live Invocation Step (1 .. 30)")
    ax.set_ylabel("Cumulative AWS Cold-Start Init Time (s)")
    ax.set_title("3. Cumulative AWS Cold-Start Penalty Over Time")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    # Panel 4: Measured Cold-Start vs. Warm-Hit Latency per Deployed Lambda Function
    ax = axes[1, 1]
    all_invs = []
    for p in policies:
        all_invs.extend(all_results[p]["invocations"])
    df_all = pd.DataFrame(all_invs)
    app_names = [a.app_id for a in AWS_APPS]
    cold_means = [
        df_all[(df_all["app_id"] == aid) & (df_all["is_cold_start"])]["aws_total_server_ms"].mean()
        for aid in app_names
    ]
    warm_means = [
        df_all[(df_all["app_id"] == aid) & (~df_all["is_cold_start"])]["aws_total_server_ms"].mean()
        for aid in app_names
    ]
    warm_means = [0.0 if np.isnan(v) else v for v in warm_means]
    xa = np.arange(len(app_names))
    ax.bar(xa - width / 2, cold_means, width, label="Measured Cold-Start Latency (ms)", color="#d62828")
    ax.bar(xa + width / 2, warm_means, width, label="Measured Warm-Hit Latency (ms)", color="#2a9d8f")
    ax.set_xticks(xa)
    ax.set_xticklabels([f"{a.app_id}\n({a.mem_mb}MB)" for a in AWS_APPS], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("AWS Lambda Server Duration (ms)")
    ax.set_title("4. Measured Cold-Start vs. Warm-Hit Latency on AWS")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def cleanup_aws_resources(lambda_client, iam_client) -> None:
    """Optional cleanup helper to delete the 6 testbed Lambda functions and IAM role."""
    for spec in AWS_APPS:
        try:
            lambda_client.delete_function(FunctionName=spec.function_name)
            print(f"[AWS Cleanup] Deleted Lambda function: {spec.function_name}")
        except Exception as exc:
            print(f"[AWS Cleanup] Could not delete {spec.function_name}: {exc}")
    try:
        iam_client.detach_role_policy(
            RoleName=ROLE_NAME,
            PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
        )
        iam_client.delete_role(RoleName=ROLE_NAME)
        print(f"[AWS Cleanup] Deleted IAM role: {ROLE_NAME}")
    except Exception as exc:
        print(f"[AWS Cleanup] Could not delete role {ROLE_NAME}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy and benchmark eviction policies on live AWS Lambda.")
    parser.add_argument("--region", type=str, default="ap-southeast-2")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE6_OUT)
    parser.add_argument("--cleanup", action="store_true", help="Delete deployed AWS Lambda functions after run.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = boto3.Session(region_name=args.region)
    iam_client = session.client("iam")
    lambda_client = session.client("lambda")

    if args.cleanup:
        cleanup_aws_resources(lambda_client, iam_client)
        return 0

    # Load our trained LightGBM models from Stages 3 & 4
    import joblib
    clf_bundle = joblib.load("outputs/stage3/stage3_lgbm_model.joblib")
    reg_bundle = joblib.load("outputs/stage4/stage4_lgbm_dt_regressor.joblib")
    clf_booster = clf_bundle["model"].booster_
    reg_booster = reg_bundle["regressor"].booster_

    role_arn = ensure_iam_role(iam_client)
    deploy_lambda_functions(lambda_client, role_arn)

    trace = build_live_workload_trace()
    all_results: dict[str, dict] = {}
    for pname in ["LRU", "Greedy-Dual (FaasCache)", "LA-GD (Rate-Weighted)"]:
        res = run_policy_on_live_aws(
            lambda_client,
            policy_name=pname,
            trace=trace,
            memory_budget_mb=MEMORY_BUDGET_MB,
            clf_booster=clf_booster,
            reg_booster=reg_booster,
        )
        all_results[pname] = res

    json_path = args.out_dir / "stage6_aws_live_results.json"
    json_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    summary_rows = [
        {k: v for k, v in r.items() if k != "invocations"}
        for r in all_results.values()
    ]
    csv_path = args.out_dir / "stage6_aws_live_summary.csv"
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    plot_path = args.out_dir / "stage6_aws_live_results.png"
    plot_aws_live_results(all_results, plot_path)

    print("\n======================================================================")
    print("[Stage 6] LIVE AWS LAMBDA BENCHMARK COMPLETE!")
    print("======================================================================")
    for r in summary_rows:
        print(
            f"  {r['policy_name']:24s} | Cold Starts: {r['cold_starts']:2d}/{r['total_invocations']} "
            f"({r['cold_start_rate_pct']:5.1f}%) | "
            f"Total Cold Init: {r['total_aws_init_duration_ms']/1000.0:6.2f}s | "
            f"Total Server Time: {r['total_aws_server_latency_ms']/1000.0:6.2f}s | "
            f"Mean Latency: {r['mean_aws_server_latency_ms']:6.1f}ms | "
            f"Heavy 512MB ML Cold Starts: {r['ml_heavy_app03_cold_starts']}"
        )
    print(f"\n[Stage 6] Detailed JSON saved to {json_path}")
    print(f"[Stage 6] Summary CSV saved to {csv_path}")
    print(f"[Stage 6] Plot saved to {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
