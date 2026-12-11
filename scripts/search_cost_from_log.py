#!/usr/bin/env python3
"""Calculate DSA search GPU-hours from a timestamped KAIR training log."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


TIME_RE = re.compile(r"(?P<t>\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)")
ITER_RE = re.compile(r"iter:\s*(?P<i>[\d,]+)")
TIME_FORMAT = "%y-%m-%d %H:%M:%S.%f"


def parse_time(value):
    return datetime.strptime(value, TIME_FORMAT)


def parse_args():
    here = Path(__file__).resolve().parent
    default_log = here.parent / "outputs" / "nous_search" / "train.log"
    parser = argparse.ArgumentParser(
        description="Compute wall time and active GPU-hours for the DSA search stage."
    )
    parser.add_argument("--log", type=Path, default=default_log)
    parser.add_argument("--start-time", required=True, help="YY-MM-DD HH:MM:SS.ffffff")
    parser.add_argument("--end-time", required=True, help="YY-MM-DD HH:MM:SS.ffffff")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument(
        "--max-gap-minutes",
        type=float,
        default=60.0,
        help="Larger gaps count as stopped time, not active search time.",
    )
    parser.add_argument("--output", type=Path, default=here.parent / "results" / "search_cost.json")
    return parser.parse_args()


def read_records(log_path, start, end):
    records = []
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            time_match = TIME_RE.search(line)
            iter_match = ITER_RE.search(line)
            if time_match is None or iter_match is None:
                continue
            timestamp = parse_time(time_match.group("t"))
            if start <= timestamp <= end:
                records.append(
                    {
                        "time": timestamp,
                        "iter": int(iter_match.group("i").replace(",", "")),
                        "line": line_number,
                    }
                )
    return records


def main():
    args = parse_args()
    log_path = args.log.resolve()
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    if args.gpus < 1 or args.max_gap_minutes <= 0:
        raise ValueError("--gpus and --max-gap-minutes must be positive")

    start = parse_time(args.start_time)
    end = parse_time(args.end_time)
    if end <= start:
        raise ValueError("--end-time must be later than --start-time")

    records = read_records(log_path, start, end)
    if len(records) < 2:
        raise RuntimeError("Fewer than two iteration records were found in the interval")

    active_seconds = 0.0
    excluded_gaps = []
    max_gap_seconds = args.max_gap_minutes * 60.0
    for previous, current in zip(records, records[1:]):
        seconds = (current["time"] - previous["time"]).total_seconds()
        iteration_is_monotonic = current["iter"] >= previous["iter"]
        if 0 <= seconds <= max_gap_seconds and iteration_is_monotonic:
            active_seconds += seconds
        else:
            excluded_gaps.append(
                {
                    "from": previous["time"].isoformat(),
                    "to": current["time"].isoformat(),
                    "hours": seconds / 3600.0,
                    "iteration_reset": not iteration_is_monotonic,
                }
            )

    first = records[0]
    last = records[-1]
    wall_hours = (last["time"] - first["time"]).total_seconds() / 3600.0
    active_hours = active_seconds / 3600.0
    result = {
        "log": str(log_path),
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "first_record": {
            "time": first["time"].isoformat(),
            "iteration": first["iter"],
            "line": first["line"],
        },
        "last_record": {
            "time": last["time"].isoformat(),
            "iteration": last["iter"],
            "line": last["line"],
        },
        "records": len(records),
        "gpus": args.gpus,
        "wall_span_hours": wall_hours,
        "active_logged_hours": active_hours,
        "active_gpu_hours": active_hours * args.gpus,
        "max_gap_minutes": args.max_gap_minutes,
        "excluded_gaps": excluded_gaps,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    print("Wall span:       {:.3f} h".format(wall_hours))
    print("Active log time:  {:.3f} h".format(active_hours))
    print("Search cost:      {:.3f} GPU-h ({} GPU)".format(active_hours * args.gpus, args.gpus))
    print("Excluded gaps:    {}".format(len(excluded_gaps)))
    print("Saved:            {}".format(args.output.resolve()))


if __name__ == "__main__":
    main()
