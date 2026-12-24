#!/usr/bin/env python3
"""Download Spider, BIRD, and ScienceQA datasets into data/raw/ and record manifests.

Uses HF_ENDPOINT=https://hf-mirror.com by default when huggingface.co is unreachable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_DIR = ROOT / "data" / "manifests"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[SKIP] Already exists: {dest} ({dest.stat().st_size} bytes)")
        return dest
    print(f"[DL] {url} -> {dest}")
    cmd = ["curl", "-fL", "--retry", "3", "--retry-delay", "3", "-o", str(dest), url]
    subprocess.run(cmd, check=True)
    return dest


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[UNZIP] {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def download_bird() -> Dict:
    bird_dir = RAW_DIR / "bird"
    bird_dir.mkdir(parents=True, exist_ok=True)
    urls = {
        "train.zip": "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip",
        "dev.zip": "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip",
    }
    manifest = {"dataset": "BIRD", "source": "bird-bench.oss-cn-beijing.aliyuncs.com", "files": {}}
    for fname, url in urls.items():
        zp = download_url(url, bird_dir / fname)
        manifest["files"][fname] = {"path": str(zp), "size": zp.stat().st_size, "sha256": sha256_file(zp)}
        extract_zip(zp, bird_dir)

    # Extract nested database zips if present
    for nested in list(bird_dir.rglob("*databases*.zip")):
        target = nested.parent
        marker = target / f".extracted_{nested.stem}"
        if not marker.exists():
            extract_zip(nested, target)
            marker.write_text("ok\n", encoding="utf-8")

    (MANIFEST_DIR / "bird_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def download_scienceqa() -> Dict:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from datasets import load_dataset

    sqa_dir = RAW_DIR / "scienceqa"
    sqa_dir.mkdir(parents=True, exist_ok=True)

    print("[DL] Loading derek-thomas/ScienceQA via HuggingFace...")
    ds = load_dataset("derek-thomas/ScienceQA")
    summary = {"dataset": "ScienceQA", "source": "derek-thomas/ScienceQA", "splits": {}}

    for split_name in ["train", "validation", "test"]:
        split_ds = ds[split_name]
        out_path = sqa_dir / f"{split_name}.jsonl"
        total = 0
        no_image = 0
        with out_path.open("w", encoding="utf-8") as f:
            for idx, row in enumerate(split_ds):
                total += 1
                has_img = row.get("image") is not None
                if not has_img:
                    no_image += 1
                rec = {
                    "id": f"{split_name}_{idx}",
                    "has_image": has_img,
                    "question": row.get("question"),
                    "choices": row.get("choices"),
                    "answer": row.get("answer"),
                    "hint": row.get("hint"),
                    "task": row.get("task"),
                    "grade": row.get("grade"),
                    "subject": row.get("subject"),
                    "topic": row.get("topic"),
                    "category": row.get("category"),
                    "skill": row.get("skill"),
                    "lecture": row.get("lecture"),
                    "solution": row.get("solution"),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary["splits"][split_name] = {
            "total": total,
            "no_image": no_image,
            "with_image": total - no_image,
            "path": str(out_path),
            "sha256": sha256_file(out_path),
        }
        print(f"[ScienceQA] {split_name}: total={total}, no_image={no_image}")

    (MANIFEST_DIR / "scienceqa_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def download_spider() -> Dict:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import snapshot_download

    spider_dir = RAW_DIR / "spider"
    spider_dir.mkdir(parents=True, exist_ok=True)

    # Try well-known HuggingFace mirrors that contain full Spider JSONs + SQLite databases
    candidates = [
        ("richardr1126/spider-sqlite", "dataset"),
        ("xlangai/spider", "dataset"),
    ]
    used_repo = None
    for repo_id, repo_type in candidates:
        try:
            print(f"[DL] Trying Spider from {repo_id}...")
            snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                local_dir=str(spider_dir / repo_id.replace("/", "__")),
                ignore_patterns=["*.git*"],
            )
            used_repo = repo_id
            # Check if sqlite files exist
            sqlites = list((spider_dir / repo_id.replace("/", "__")).rglob("*.sqlite"))
            zips = list((spider_dir / repo_id.replace("/", "__")).rglob("*.zip"))
            if zips:
                for zp in zips:
                    marker = zp.parent / f".extracted_{zp.stem}"
                    if not marker.exists():
                        extract_zip(zp, zp.parent)
                        marker.write_text("ok\n", encoding="utf-8")
                sqlites = list((spider_dir / repo_id.replace("/", "__")).rglob("*.sqlite"))
            print(f"[Spider] {repo_id}: found {len(sqlites)} sqlite databases")
            if len(sqlites) >= 150:
                break
        except Exception as exc:
            print(f"[WARN] Failed {repo_id}: {exc}")

    manifest = {
        "dataset": "Spider",
        "source": used_repo,
        "sqlite_count": len(list(spider_dir.rglob("*.sqlite"))),
        "json_files": [str(p) for p in sorted(spider_dir.rglob("*.json"))],
    }
    (MANIFEST_DIR / "spider_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "bird", "spider", "scienceqa"], default="all")
    args = parser.parse_args()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "scienceqa"):
        download_scienceqa()
    if args.only in ("all", "bird"):
        download_bird()
    if args.only in ("all", "spider"):
        download_spider()


if __name__ == "__main__":
    main()
