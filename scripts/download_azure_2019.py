"""Download and extract the Azure Functions 2019 dataset (Stage 0).

Fetches the official URL from Azure/AzurePublicDataset's README and downloads/extracts
the Day 1 (or specified days) CSV files for:
  - invocations_per_function_md.anon.dXX.csv
  - function_durations_percentiles.anon.dXX.csv
  - app_memory_percentiles.anon.dXX.csv
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

README_RAW_URL = (
    "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
    "AzureFunctionsDataset2019.md"
)
FALLBACK_TAR_URLS = [
    "https://azurepublicdatasettraces.blob.core.windows.net/azurepublicdatasetv2/azurefunctions_dataset2019/azurefunctions-dataset2019.tar.xz",
    "https://azurecloudpublicdataset2.blob.core.windows.net/azurepublicdatasetv2/azurefunctions_dataset2019/azurefunctions-dataset2019.tar.xz",
]


def resolve_dataset_url() -> str:
    """Resolve the current tarball URL from the AzurePublicDataset README."""
    try:
        req = urllib.request.Request(README_RAW_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        matches = re.findall(r"https://[^\s)\"']+azurefunctions-dataset2019\.tar\.xz", text)
        if matches:
            print(f"[Stage 0] Resolved dataset URL from GitHub README: {matches[0]}")
            return matches[0]
    except Exception as exc:
        print(f"[Stage 0] Could not fetch README ({exc}), using fallback URL list.")
    return FALLBACK_TAR_URLS[0]


def expected_files_for_days(days: list[int]) -> set[str]:
    """Return the exact CSV filenames needed for the requested days."""
    wanted: set[str] = set()
    for d in days:
        wanted.add(f"invocations_per_function_md.anon.d{d:02d}.csv")
        wanted.add(f"function_durations_percentiles.anon.d{d:02d}.csv")
        wanted.add(f"app_memory_percentiles.anon.d{d:02d}.csv")
    return wanted


def download_file(url: str, dest: Path, max_retries: int = 8) -> None:
    """Download URL to dest with HTTP Range resume and automatic retry on connection reset."""
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"[Stage 0] Archive already exists at {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    tmp_dest = dest.with_suffix(".part")
    for attempt in range(1, max_retries + 1):
        existing_bytes = tmp_dest.stat().st_size if tmp_dest.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        mode = "wb"
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"
            mode = "ab"
            print(
                f"[Stage 0] Resuming download (attempt {attempt}/{max_retries}) from {existing_bytes / 1e6:.1f} MB ..."
            )
        else:
            print(f"[Stage 0] Downloading {url} -> {dest} (attempt {attempt}/{max_retries}) ...")

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if existing_bytes > 0 and status == 200:
                    # Server ignored Range header; restart from 0
                    existing_bytes = 0
                    mode = "wb"
                content_len = int(resp.headers.get("Content-Length", 0))
                total = existing_bytes + content_len if content_len > 0 else 0
                downloaded = existing_bytes
                last_pct = int(downloaded * 100 / total) if total > 0 else -1

                with open(tmp_dest, mode) as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int(downloaded * 100 / total)
                            if pct >= last_pct + 10:
                                print(
                                    f"  {pct}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)",
                                    flush=True,
                                )
                                last_pct = pct

            if total == 0 or tmp_dest.stat().st_size >= total:
                tmp_dest.replace(dest)
                print(f"[Stage 0] Download complete: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
                return
        except Exception as exc:
            print(f"[Stage 0] Connection interrupted ({exc}); retrying in 2s...", flush=True)
            time.sleep(2)

    raise RuntimeError(f"Failed to finish downloading {url} after {max_retries} attempts.")


def extract_days(tar_path: Path, out_dir: Path, days: list[int]) -> list[Path]:
    """Extract only the requested day CSV files from the .tar.xz archive."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = expected_files_for_days(days)
    already_present = [out_dir / name for name in sorted(wanted) if (out_dir / name).exists()]
    if len(already_present) == len(wanted):
        print(f"[Stage 0] All {len(wanted)} requested CSV files already extracted in {out_dir}")
        return already_present

    extracted: list[Path] = []
    remaining = {name for name in wanted if not (out_dir / name).exists()}
    print(f"[Stage 0] Extracting {sorted(remaining)} from {tar_path} ...")

    with tarfile.open(tar_path, mode="r:xz") as tf:
        for member in tf:
            basename = Path(member.name).name
            if basename in remaining:
                target_path = out_dir / basename
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, open(target_path, "wb") as dst:
                    while True:
                        buf = src.read(1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
                print(f"  Extracted {basename} ({target_path.stat().st_size / 1e6:.1f} MB)")
                extracted.append(target_path)
                remaining.remove(basename)
                if not remaining:
                    break

    return [out_dir / name for name in sorted(wanted) if (out_dir / name).exists()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Azure Functions 2019 trace files.")
    parser.add_argument(
        "--days",
        type=int,
        nargs="+",
        default=[1],
        help="Day numbers (1..14) to extract (default: 1).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/azure_2019"),
        help="Directory to store the archive and extracted CSVs.",
    )
    args = parser.parse_args()

    tar_path = args.data_dir / "azurefunctions-dataset2019.tar.xz"
    wanted = expected_files_for_days(args.days)
    if all((args.data_dir / f).exists() for f in wanted):
        print(f"[Stage 0] Requested CSVs already present in {args.data_dir}.")
        return 0

    url = resolve_dataset_url()
    urls_to_try = [url] + [u for u in FALLBACK_TAR_URLS if u != url]
    last_err = None
    for candidate_url in urls_to_try:
        try:
            download_file(candidate_url, tar_path)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            print(f"[Stage 0] Download failed from {candidate_url}: {exc}")

    if last_err is not None and not tar_path.exists():
        print(f"[Stage 0] ERROR: Failed to download dataset: {last_err}", file=sys.stderr)
        return 1

    extract_days(tar_path, args.data_dir, args.days)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
