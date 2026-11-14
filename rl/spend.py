"""Spend ledger for Experiment 4 pods (restarts.jsonl): estimated dollars per pod and in total.

A pod's estimate is its uptime x hourly price x GPUs on the pod; the total adds the latest estimate of every pod that
has written to the ledger. `check` warns past budget_usd.soft and refuses (exit 4) when the spend so far plus the most
this pod_run may still spend under its wall limit would cross budget_usd.hard.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from brbench.schema import append_row, read_rows
from rl.common import DEFAULT_CONFIG, load_rl_config

HARD_LIMIT_EXIT = 4


def pod_uptime_hours() -> float:
    return float(Path("/proc/uptime").read_text().split()[0]) / 3600


def total_usd(rows: list[dict[str, Any]], pod: str, current_pod_usd: float) -> float:
    """Latest estimate per pod; the current pod's comes from its live uptime, not the ledger."""
    latest: dict[str, float] = {}
    for r in rows:
        if r.get("pod") and r.get("pod_usd_estimate") is not None:
            latest[r["pod"]] = r["pod_usd_estimate"]
    latest[pod] = current_pod_usd
    return sum(latest.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "check"))
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--kind", default="check", help="row kind for record: start, restart, exit")
    parser.add_argument("--mode", required=True)
    parser.add_argument("--pod", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--ngpu", type=int, required=True)
    parser.add_argument("--pod-gpus", type=int, required=True)
    parser.add_argument("--usd-per-hour", type=float, required=True)
    parser.add_argument("--run-seconds", type=float, default=0.0, help="seconds since this pod_run started")
    parser.add_argument("--field", nargs=2, action="append", default=[], metavar=("KEY", "VALUE"))
    args = parser.parse_args()
    cfg = load_rl_config(args.config)["supervisor"]

    rows = read_rows(args.ledger)[0] if args.ledger.exists() else []
    uptime = pod_uptime_hours()
    pod_usd = uptime * args.usd_per_hour * args.pod_gpus
    total = total_usd(rows, args.pod, pod_usd)
    run_limit = float(cfg["wall_limit_usd"][args.mode])
    run_spent = args.run_seconds / 3600 * args.usd_per_hour * args.pod_gpus
    worst_case = total + max(run_limit - run_spent, 0.0)
    soft, hard = float(cfg["budget_usd"]["soft"]), float(cfg["budget_usd"]["hard"])
    base = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "pod": args.pod,
        "gpu": args.gpu,
        "ngpu": args.ngpu,
        "pod_gpus": args.pod_gpus,
        "pod_uptime_hours": round(uptime, 3),
        "pod_usd_estimate": round(pod_usd, 2),
        "total_usd_estimate": round(total, 2),
    }

    if args.action == "record":
        extra = {k: int(v) if v.lstrip("-").isdigit() else v for k, v in args.field}
        append_row(args.ledger, {**base, "kind": args.kind, **extra})
        return 0

    print(f"estimated spend: this pod ${pod_usd:.2f}, all pods ${total:.2f}; worst case for this run ${worst_case:.2f}")
    if worst_case > hard:
        append_row(args.ledger, {**base, "kind": "hard_limit_refusal", "worst_case_usd": round(worst_case, 2)})
        print(f"hard limit: ${worst_case:.2f} could be spent, above budget_usd.hard ${hard:g}; no new attempt")
        return HARD_LIMIT_EXIT
    if total > soft:
        append_row(args.ledger, {**base, "kind": "soft_limit_warning", "soft_usd": soft})
        print(f"WARNING: ${total:.2f} spent, above the soft target of ${soft:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
