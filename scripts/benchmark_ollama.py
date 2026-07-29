#!/usr/bin/env python3
"""Measure de-identified, case-level end-to-end extraction latency."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

from structured_reporting.engine import create_live_engine
from structured_reporting.optimizer import load_prompt_artifact
from structured_reporting.profile import load_profile
from structured_reporting.providers import resolve_provider_config


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--input-dir", required=True, type=Path)
    result.add_argument("--profile", required=True, type=Path)
    result.add_argument("--prompt", type=Path)
    result.add_argument("--model", required=True)
    result.add_argument("--base-url", default="http://localhost:11434/v1")
    result.add_argument("--warmup", type=int, default=3)
    result.add_argument("--limit", type=int)
    result.add_argument("--output", required=True, type=Path)
    return result


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def main() -> int:
    args = parser().parse_args()
    if args.warmup < 0:
        raise ValueError("--warmup cannot be negative")
    files = sorted(args.input_dir.glob("*.txt"))
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least 1")
        files = files[: args.limit]
    if not files:
        raise ValueError("No .txt reports found")

    profile = load_profile(args.profile)
    prompt = (
        load_prompt_artifact(args.prompt, profile=profile)
        if args.prompt is not None
        else None
    )
    config = resolve_provider_config(
        provider="ollama", model=args.model, base_url=args.base_url
    )
    engine = create_live_engine(profile, config=config, prompt=prompt)
    reports = [path.read_text(encoding="utf-8") for path in files]

    for _ in range(args.warmup):
        engine.extract(reports[0])

    rows: list[dict[str, object]] = []
    for index, report in enumerate(reports, start=1):
        started = time.perf_counter()
        success = True
        error_type = ""
        try:
            engine.extract(report)
        except Exception as error:  # benchmark records type, not sensitive text
            success = False
            error_type = type(error).__name__
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "sequence": index,
                "report_sha256": hashlib.sha256(report.encode("utf-8")).hexdigest(),
                "latency_seconds": f"{elapsed:.6f}",
                "success": str(success).lower(),
                "error_type": error_type,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    successful = [
        float(row["latency_seconds"]) for row in rows if row["success"] == "true"
    ]
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "n_reports": len(rows),
        "n_successful": len(successful),
        "warmup_requests": args.warmup,
        "median_seconds": statistics.median(successful) if successful else None,
        "q1_seconds": percentile(successful, 0.25) if successful else None,
        "q3_seconds": percentile(successful, 0.75) if successful else None,
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
