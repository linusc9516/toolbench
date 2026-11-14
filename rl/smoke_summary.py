"""Machine-readable summary of a smoke run (smoke_summary.json); the full launch is gated on it.

Seconds per step are wall time per optimiser step; the memory limit applies to each GPU.

Step 0's rollouts come from the untrained policy (LoRA starts as the identity), so their parse-failure rate is the
base model's at the training temperature.
"""

import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from brbench.schema import read_rows
from rl.common import DEFAULT_CONFIG, eval_path, load_rl_config, read_rollouts, write_json_atomic


def finite(values: list[Any]) -> list[float]:
    return [float(v) for v in values if isinstance(v, int | float) and math.isfinite(v)]


def has_nan(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({k for r in rows for k, v in r.items() if isinstance(v, float) and not math.isfinite(v)})


def summarise(run: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    logs, bad_logs = read_rows(run / "train_log.jsonl")
    rollouts, bad_rollouts = read_rollouts(run)
    attempts = read_rows(run / "attempts.jsonl")[0]
    last = max((r["attempt"] for r in logs), default=None)
    steps = [r for r in logs if r["attempt"] == last and "loss" in r]
    timed = finite([r["seconds_since_last_log"] for r in steps[1:]])  # the first step includes vLLM start-up
    s_per_step = statistics.median(timed) if timed else None
    projected = s_per_step * cfg["grpo"]["max_steps"] / 3600 if s_per_step else None
    cap = cfg["grpo"]["max_completion_length"]

    groups: dict[tuple, list[float]] = defaultdict(list)
    by_step: dict[int, list[float]] = defaultdict(list)
    for r in rollouts:
        groups[(r["attempt"], r["global_step"], r["episode_id"])].append(r["reward"])
        by_step[r["global_step"]].append(r["reward"])
    group_std = [statistics.pstdev(v) for v in groups.values() if len(v) > 1]
    within_std = statistics.fmean(group_std) if group_std else None
    rewards = finite([r["reward"] for r in rollouts])
    lengths = [r["completion_tokens"] for r in rollouts if r["completion_tokens"] is not None]
    step0 = [r for r in rollouts if r["global_step"] == 0]
    kl = finite([r.get("kl") for r in steps])
    per_gpu = [finite(r.get("peak_gpu_used_gb") or []) for r in steps]
    peak_by_gpu = [max(col) for col in zip(*per_gpu, strict=False)] if per_gpu and all(per_gpu) else []
    peak = max(peak_by_gpu, default=None)
    layout = attempts[-1] if attempts else {}

    base_greedy = None
    if eval_path(run, "public").exists():
        base = [r for r in read_rows(eval_path(run, "public"))[0] if r["policy"] == "base"]
        base_greedy = sum(r["dist"] is None for r in base) / len(base) if base else None
    base_sampled = sum(r["dist"] is None for r in step0) / len(step0) if step0 else None
    base_failure, base_source = (
        (base_greedy, "public split, greedy") if base_greedy is not None else (base_sampled, "step 0, sampled")
    )

    non_finite = has_nan(logs)
    crashed = len(attempts) != 1 or not (run / "DONE.json").exists()
    lc = cfg["launch_criteria"]
    criteria = {
        "no_crash_or_nan": {
            "pass": not crashed and not non_finite and len(rewards) == len(rollouts) and bool(rollouts),
            "value": {"attempts": len(attempts), "finished": (run / "DONE.json").exists(), "nan_fields": non_finite},
        },
        "peak_gpu_memory_gb_per_gpu": {"pass": peak is not None and peak < lc["max_peak_gpu_gb"], "value": peak},
        "base_parse_failure_rate": {
            "pass": base_failure is not None and base_failure < lc["max_base_parse_failure"],
            "value": base_failure,
            "source": base_source,
        },
        "within_group_reward_std_mean": {"pass": within_std is not None and within_std > 0, "value": within_std},
        "projected_hours_full": {
            "pass": projected is not None and projected <= lc["max_projected_hours"],
            "value": projected,
        },
    }
    launch_ok = all(c["pass"] for c in criteria.values())
    ok_but_slow = all(c["pass"] for k, c in criteria.items() if k != "projected_hours_full")
    switch = projected is not None and projected > lc["max_projected_hours"]
    if launch_ok:
        next_step = "launch the full run on this GPU"
    elif ok_but_slow and switch:
        next_step = (
            "move to an H100 SXM in the volume's data centre with the same config; "
            "if none is free within 30 minutes, launch on the A40s"
        )
    else:
        next_step = "do not launch: " + ", ".join(k for k, c in criteria.items() if not c["pass"])

    return {
        "launch_ok": launch_ok,
        "switch_gpu_to_a100": switch,
        "next_step": next_step,
        "criteria": criteria,
        "run": str(run),
        "world_size": layout.get("world_size"),
        "micro_batch": layout.get("micro_batch"),
        "gradient_accumulation_steps": layout.get("gradient_accumulation_steps"),
        "completions_per_step": layout.get("completions_per_step"),
        "steps_logged": len(steps),
        "seconds_per_step_median": s_per_step,
        "seconds_per_step_mean": statistics.fmean(timed) if timed else None,
        "projected_hours_full": projected,
        "peak_gpu_used_gb_by_gpu": peak_by_gpu,
        "peak_allocated_gb_rank0": max(finite([r.get("peak_allocated_gb_rank0") for r in steps]), default=None),
        "base_parse_failure_rate_public_greedy": base_greedy,
        "base_parse_failure_rate_step0_sampled": base_sampled,
        "parse_failure_rate_all_rollouts": sum(r["dist"] is None for r in rollouts) / len(rollouts)
        if rollouts
        else None,
        "reward_mean": statistics.fmean(rewards) if rewards else None,
        "reward_std": statistics.pstdev(rewards) if rewards else None,
        "reward_mean_by_step": {str(s): statistics.fmean(v) for s, v in sorted(by_step.items())},
        "within_group_reward_std_mean": within_std,
        "groups_with_zero_reward_std": sum(s == 0 for s in group_std) / len(group_std) if group_std else None,
        "kl_last": kl[-1] if kl else None,
        "kl_max": max(kl) if kl else None,
        "completion_tokens_mean": statistics.fmean(lengths) if lengths else None,
        "share_at_completion_cap": sum(n >= cap for n in lengths) / len(lengths) if lengths else None,
        "unreadable_lines": {"train_log": bad_logs, "rollouts": bad_rollouts},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="smoke training directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    summary = summarise(args.run, load_rl_config(args.config))
    write_json_atomic(args.run / "smoke_summary.json", summary)
    for k, v in summary.items():
        if k not in ("reward_mean_by_step", "criteria"):
            print(f"{k}: {v}")
    for k, c in summary["criteria"].items():
        print(f"{'PASS' if c['pass'] else 'FAIL'}  {k}: {c['value']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
