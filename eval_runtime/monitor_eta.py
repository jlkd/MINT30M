#!/usr/bin/env python3
"""Live, read-only ETA display for a MINT-Light LIBERO evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path


PUBLISHED_RATES = {
    "libero_spatial": 98.6,
    "libero_object": 99.2,
    "libero_goal": 97.4,
    "libero_10": 93.2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--refresh-seconds", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    # The evaluator may be appending the final line as we read it.
                    continue
    except (FileNotFoundError, OSError):
        pass
    return records


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "calculating..."
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    return f"{minutes}m {seconds:02d}s"


def render(output_dir: Path) -> tuple[str, bool]:
    metadata = load_json(output_dir / "run_metadata.json")
    records = load_records(output_dir / "episodes.jsonl")
    suites = metadata.get(
        "suites", ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    )
    episodes_per_task = int(metadata.get("episodes_per_task", 50))
    task_ids = metadata.get("task_ids") or list(range(10))
    expected = len(suites) * len(task_ids) * episodes_per_task
    completed = len(records)
    successes = sum(bool(record.get("success")) for record in records)
    percent = (100.0 * completed / expected) if expected else 0.0

    now = time.time()
    started = float(metadata.get("created_unix_time", now))
    elapsed = max(0.0, now - started)
    resumed = int(metadata.get("resumed_records", 0))
    completed_this_session = max(0, completed - resumed)
    if completed_this_session:
        seconds_per_episode = elapsed / completed_this_session
    elif records:
        recent = records[-100:]
        seconds_per_episode = sum(float(r.get("eval_seconds", 0.0)) for r in recent) / len(recent)
    else:
        seconds_per_episode = None
    remaining = max(0, expected - completed)
    eta_seconds = remaining * seconds_per_episode if seconds_per_episode else None
    finish_time = (
        datetime.now().astimezone() + timedelta(seconds=eta_seconds)
        if eta_seconds is not None
        else None
    )

    log_path = output_dir / "episodes.jsonl"
    try:
        age = max(0.0, now - log_path.stat().st_mtime)
    except OSError:
        age = float("inf")
    finished = expected > 0 and completed >= expected
    if finished:
        status = "COMPLETE"
    elif age < 30:
        status = "RUNNING"
    elif age < 120:
        status = "WAITING FOR CURRENT EPISODE"
    else:
        status = "NO RECENT LOG UPDATE"

    terminal_width = shutil.get_terminal_size((100, 30)).columns
    bar_width = max(20, min(60, terminal_width - 34))
    filled = min(bar_width, int(bar_width * completed / expected)) if expected else 0
    bar = "█" * filled + "░" * (bar_width - filled)
    success_rate = (100.0 * successes / completed) if completed else 0.0

    lines = [
        "MINT-30M / MINT-Light — Full LIBERO Evaluation",
        "=" * min(terminal_width, 78),
        f"Status:       {status}",
        f"Progress:     [{bar}] {completed:,}/{expected:,} ({percent:5.1f}%)",
        f"Successes:    {successes:,}/{completed:,} ({success_rate:5.2f}%)  |  reference 97.10%",
        f"Elapsed:      {format_duration(elapsed)}",
        f"ETA:          {format_duration(eta_seconds)}",
        f"Finish near:  {finish_time.strftime('%a %b %d, %I:%M:%S %p %Z') if finish_time else 'calculating...'}",
        f"Pace:         {seconds_per_episode:0.2f} seconds/episode" if seconds_per_episode else "Pace:         calculating...",
        "",
        "Per-suite results",
    ]

    suite_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        suite = str(record.get("suite", "unknown"))
        suite_stats[suite][0] += int(bool(record.get("success")))
        suite_stats[suite][1] += 1
    suite_expected = len(task_ids) * episodes_per_task
    for suite in suites:
        suite_successes, suite_completed = suite_stats[suite]
        suite_rate = 100.0 * suite_successes / suite_completed if suite_completed else 0.0
        reference = PUBLISHED_RATES.get(suite)
        reference_text = f"ref {reference:4.1f}%" if reference is not None else "no reference"
        lines.append(
            f"  {suite:<17} {suite_completed:>3}/{suite_expected:<3}  "
            f"success {suite_rate:6.2f}%  ({reference_text})"
        )

    if records:
        last = records[-1]
        lines.extend(
            [
                "",
                "Last completed episode",
                f"  {last.get('suite')} | task {int(last.get('task_id', -1)):02d} | "
                f"init {int(last.get('init_state_index', -1)):02d} | "
                f"{'SUCCESS' if last.get('success') else 'FAILURE'} | "
                f"{float(last.get('eval_seconds', 0.0)):0.1f}s",
            ]
        )
    lines.extend(
        [
            "",
            f"Updated: {datetime.now().astimezone().strftime('%I:%M:%S %p %Z')}",
            "This monitor is read-only. Press Ctrl+C to close it; evaluation will continue.",
        ]
    )
    return "\n".join(lines), finished


def main() -> int:
    args = parse_args()
    try:
        while True:
            display, _ = render(args.output_dir.resolve())
            if not args.once:
                sys.stdout.write("\033[2J\033[H")
            print(display, flush=True)
            if args.once:
                return 0
            time.sleep(max(0.25, args.refresh_seconds))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
