# ML-Based Serverless Container Eviction Policy

## What This Project Does

When you run an app on a serverless cloud platform (like AWS Lambda or Azure Functions), the cloud server launches a small container in its RAM to run your code.
- If a container for that app is **already warm in RAM**, the request starts instantly (**Warm Hit**).
- If no container is in RAM, the server has to boot a new one from scratch, which adds a delay of a few seconds (**Cold Start**).

Because server RAM is limited, the cloud platform cannot keep every container in memory forever—when RAM gets full, it has to **evict (remove)** an idle container to make room for a new one.

This project uses **Machine Learning (LightGBM)** to learn calling patterns from past requests (such as periodic timers, busy hours, and traffic bursts) and predict when each app will be called next. It combines that prediction with each container's **memory size** and **boot-up cost** to decide which containers to keep warm and which to evict. We test our policy against standard policies (`Fixed TTL`, `LRU`, `W-TinyLFU`, `FaasCache / Greedy-Dual`, and `Offline Belady`) using both Microsoft's real Azure Functions trace and live functions deployed on **AWS Lambda**.

---

## How to Run Stage 6 (Live AWS Lambda Benchmark)

Stage 6 uses the pre-trained LightGBM models already saved in `outputs/stage3/` and `outputs/stage4/`, so you can run it directly without downloading the large Azure dataset CSVs.

### 1. Prerequisites
Install the required Python packages and configure your AWS CLI credentials:
```bash
pip install numpy pandas matplotlib scikit-learn lightgbm joblib boto3
aws configure
```

### 2. Deploy the 6 Lambda Functions and Run the Live Benchmark
```bash
python -m src.stage6_aws_live
```
This will:
- Create the IAM execution role (`serverless-cache-lambda-exec-role`) and deploy 6 real AWS Lambda functions (`scache-app-01` through `scache-app-06`, 128 MB to 512 MB).
- Run a 30-request live workload trace under a `1,024 MB` warm memory limit comparing `LRU`, `Greedy-Dual (FaasCache)`, and `LA-GD (Rate-Weighted)`.
- Save the live results and charts to `outputs/stage6_aws/`.

### 3. Optional Cleanup (Delete Deployed AWS Lambda Functions & IAM Role)
```bash
python -m src.stage6_aws_live --cleanup
```


## Note on Dataset Files (`data/azure_2019/`)

> **Note:** The raw Azure Functions dataset archive (`azurefunctions-dataset2019.tar.xz`) and the extracted `invocations_per_function_md.anon.d*.csv` / duration / memory CSV files inside `data/azure_2019/` are **not included** in the repository because the file sizes are too large (hundreds of MBs).
>
> You can automatically download and extract them by running:
> ```bash
> python scripts/download_azure_2019.py --days 1 2 3
> ```

---

## Project File Structure

```text
serverless_cache/
├── README.md                        # Project overview and file structure
├── scripts/
│   └── download_azure_2019.py       # Downloads and extracts the Azure Functions 2019 dataset
├── data/
│   └── azure_2019/                  # Raw Azure trace CSVs & archive (excluded due to large file size)
├── src/
│   ├── stage0_data.py               # Stage 0: Loads raw Azure data, groups by app, and plots workload stats
│   ├── stage1_simulator.py          # Stage 1: Discrete-event container cache simulator & sanity checks
│   ├── stage2_baselines.py          # Stage 2: Classical baselines (Fixed TTL, LRU, W-TinyLFU, FaasCache, Belady)
│   ├── stage3_ml_model.py           # Stage 3: Feature extraction & LightGBM reuse prediction model
│   ├── stage4_policy.py             # Stage 4: Learning-Augmented Greedy-Dual (LA-GD) policy evaluation
│   ├── stage5_experiments.py        # Stage 5: Feature ablations, noise robustness, and cost sensitivity tests
│   └── stage6_aws_live.py           # Stage 6: Deploys and benchmarks the policies on live AWS Lambda functions
├── outputs/
│   ├── stage0/                      # Stage 0 summary JSON, app metadata CSV, and exploratory charts
│   ├── stage1/                      # Stage 1 simulator sanity-check results and plots
│   ├── stage2/                      # Stage 2 baseline comparison CSVs, JSON, and Pareto plots
│   ├── stage3/                      # Stage 3 trained LightGBM model, predictions, and evaluation plots
│   ├── stage4/                      # Stage 4 held-out test day results and comparison charts
│   ├── stage5/                      # Stage 5 ablation, noise robustness, and sensitivity results
│   └── stage6_aws/                  # Stage 6 live AWS Lambda execution logs, CSV summary, and plots
└── paper/
    └── ieee_serverless_cache_paper.tex  # Research paper in IEEE LaTeX format
```

---