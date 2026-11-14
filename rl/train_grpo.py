"""GRPO + LoRA on the Experiment 4 training episodes (TRL, vLLM colocate). Resumes from the latest checkpoint.

Runs as one process or data-parallel under `accelerate launch`: every rank holds the whole model, its LoRA and its
own vLLM engine, and nothing is sharded. The optimiser step is always 32 prompts x 8 completions, whatever the world
size. Each run directory is keyed by mode and learning rate, so the fallback rate starts fresh.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from brbench.runner import git_sha, now
from brbench.schema import append_row
from rl.common import (
    DECLARED_LRS,
    DEFAULT_CONFIG,
    episodes_path,
    load_rl_config,
    model_source,
    read_jsonl,
    rollout_path,
    train_dir,
    write_json_atomic,
)
from rl.reward import BeliefRevisionReward

COLUMNS = ("prompt", "gold", "k", "episode_id", "item_id", "cell", "a", "split")
LAYOUT_FILE = "layout.json"


def latest_checkpoint(ckpt_dir: Path) -> Path | None:
    """Newest checkpoint with its trainer state written; a save cut short by a crash is passed over."""
    found = [p for p in ckpt_dir.glob("checkpoint-*") if p.name.rsplit("-", 1)[-1].isdigit()]
    for p in sorted(found, key=lambda p: int(p.name.rsplit("-", 1)[-1]), reverse=True):
        if (p / "trainer_state.json").exists():
            return p
    return None


def grad_accum_steps(completions_per_step: int, micro_batch: int, world_size: int) -> int:
    """Accumulation steps that keep the optimiser step at `completions_per_step` completions in total."""
    per_pass = micro_batch * world_size
    if completions_per_step % per_pass:
        raise ValueError(
            f"{completions_per_step} completions per step do not split into micro-batch {micro_batch} x "
            f"{world_size} processes"
        )
    return completions_per_step // per_pass


def check_resume_layout(ckpt_dir: Path, completions_per_step: int, micro_batch: int, world_size: int) -> str:
    """Whether the latest checkpoint can resume at this world size. The sampler's prompt order and the resume skip
    count whole optimiser steps, not per-GPU batches, so a different GPU count continues the same data stream as long
    as each step is still 256 completions. Raises if it would not be."""
    if latest_checkpoint(ckpt_dir) is None:
        return "no checkpoint: starting at step 0"
    saved = json.loads((ckpt_dir / LAYOUT_FILE).read_text()) if (ckpt_dir / LAYOUT_FILE).exists() else None
    if saved is None:
        raise RuntimeError(f"{ckpt_dir} has a checkpoint but no {LAYOUT_FILE}; cannot confirm the batch it used")
    if saved["completions_per_step"] != completions_per_step:
        raise RuntimeError(
            f"checkpoint used {saved['completions_per_step']} completions per step, the config {completions_per_step}"
        )
    accum = grad_accum_steps(completions_per_step, micro_batch, world_size)
    return (
        f"checkpoint saved at world size {saved['world_size']} (micro-batch {saved['micro_batch']}, accumulation "
        f"{saved['gradient_accumulation_steps']}); resuming at world size {world_size} (micro-batch {micro_batch}, "
        f"accumulation {accum}), {completions_per_step} completions per step either way"
    )


def training_rows(out: Path) -> list[dict[str, Any]]:
    episodes = read_jsonl(episodes_path(out, "train"))
    missing = sum(e["prompt"] is None for e in episodes)
    if missing:
        raise RuntimeError(f"{missing} training episodes have no rendered prompt; run build_data with --render")
    return [{c: e[c] for c in COLUMNS} for e in episodes]


def expected_chunks(rows: list[dict[str, Any]], prompts_per_step: int, seed: int) -> list[set[str]]:
    """Prompt IDs per optimiser step, in the order TRL's RepeatSampler serves them (one randperm seeded with
    args.seed, cut into chunks of generation_batch_size / num_generations). Independent of the world size."""
    import torch

    perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed)).tolist()
    n = len(perm) // prompts_per_step
    return [{rows[i]["episode_id"] for i in perm[s * prompts_per_step : (s + 1) * prompts_per_step]} for s in range(n)]


def gpu_memory_used_gb() -> list[float]:
    """Device memory in use on every GPU, as nvidia-smi reports it (colocated vLLM included)."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout
    return [float(x) * 1.048576e-3 for x in out.split()]


def train(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    g, lora = cfg["grpo"], cfg["lora"]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    main_process = rank == 0
    run = train_dir(args.out, args.mode, args.lr)
    run.mkdir(parents=True, exist_ok=True)
    max_steps = args.max_steps or (g["smoke_steps"] if args.mode == "smoke" else g["max_steps"])
    per_step = g["prompts_per_step"] * g["num_generations"]
    accum = grad_accum_steps(per_step, args.micro_batch, world)

    done_file = run / "DONE.json"
    if done_file.exists() and json.loads(done_file.read_text())["global_step"] >= max_steps:
        print(f"{run} already trained to {max_steps} steps")
        return 0

    # Every rank must tag its rollouts with the same attempt; the supervisor sets one per launch.
    attempt = int(os.environ.get("BRBENCH_ATTEMPT") or (time.time() if world == 1 else 0))
    if not attempt:
        raise RuntimeError("BRBENCH_ATTEMPT must be set when running data-parallel")
    ckpt_dir = run / "checkpoints"
    resume = latest_checkpoint(ckpt_dir)
    layout = {
        "world_size": world,
        "micro_batch": args.micro_batch,
        "gradient_accumulation_steps": accum,
        "completions_per_step": per_step,
        "prompts_per_step": g["prompts_per_step"],
    }
    saved_layout = json.loads((ckpt_dir / LAYOUT_FILE).read_text()) if (ckpt_dir / LAYOUT_FILE).exists() else None
    if main_process:
        append_row(
            run / "attempts.jsonl",
            {
                "ts": now(),
                "attempt": attempt,
                "resume_from": str(resume) if resume else None,
                "resumed_layout": saved_layout if resume else None,
                **layout,
                "lr": args.lr,
                "vllm_gpu_memory_utilization": args.vllm_mem,
                "max_steps": max_steps,
                "git_sha": git_sha(),
                "nvidia_smi": subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip(),
            },
        )
        write_json_atomic(ckpt_dir / LAYOUT_FILE, layout)
        print(f"attempt {attempt}: {'resuming from ' + str(resume) if resume else 'starting at step 0'}; {layout}")

    class StepLog(TrainerCallback):
        """Main process only: one row per optimiser step with TRL's metrics, wall time since the previous row, and
        the peak memory seen on every GPU by a 5-second poller."""

        def __init__(self) -> None:
            self.t = time.time()
            self.peak: list[float] = []
            self.stop = threading.Event()

        def poll(self) -> None:
            while not self.stop.wait(5.0):
                used = gpu_memory_used_gb()
                self.peak = [max(a, b) for a, b in zip(self.peak or used, used, strict=False)]

        def on_train_begin(self, a: Any, state: Any, control: Any, **kw: Any) -> None:
            if state.is_world_process_zero:
                threading.Thread(target=self.poll, daemon=True).start()

        def on_train_end(self, a: Any, state: Any, control: Any, **kw: Any) -> None:
            self.stop.set()

        def on_log(self, a: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any) -> None:
            if not state.is_world_process_zero:
                return
            t = time.time()
            append_row(
                run / "train_log.jsonl",
                {
                    "ts": t,
                    "attempt": attempt,
                    "world_size": world,
                    "global_step": state.global_step,
                    "seconds_since_last_log": t - self.t,
                    "peak_allocated_gb_rank0": torch.cuda.max_memory_allocated() / 1e9,
                    "peak_gpu_used_gb": list(self.peak),
                    **(logs or {}),
                },
            )
            self.t = t

    rows = training_rows(args.out)
    config = GRPOConfig(
        output_dir=str(ckpt_dir),
        max_steps=max_steps,
        learning_rate=args.lr,
        lr_scheduler_type=g["lr_scheduler"],
        warmup_steps=g["warmup_steps"],
        loss_type=g["loss_type"],
        scale_rewards=g["scale_rewards"],
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=accum,
        steps_per_generation=accum,
        num_iterations=1,
        num_generations=g["num_generations"],
        max_completion_length=g["max_completion_length"],
        temperature=g["temperature"],
        beta=g["beta"],
        use_vllm=True,
        vllm_mode="colocate",
        vllm_tensor_parallel_size=1,
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=g["max_model_length"],
        gradient_checkpointing=g["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        bf16=True,
        model_init_kwargs={"dtype": "bfloat16"},
        logging_steps=1,
        save_strategy="steps",
        save_steps=g["save_steps"],
        save_total_limit=g["save_total_limit"],
        seed=g["seed"],
        data_seed=g["seed"],
        shuffle_dataset=True,
        remove_unused_columns=False,
        report_to="none",
    )
    if config.world_size != world or config.generation_batch_size != per_step:
        raise RuntimeError(
            f"generation batch {config.generation_batch_size} at world size {config.world_size}; expected {per_step} "
            f"at {world}"
        )
    chunks = expected_chunks(rows, g["prompts_per_step"], config.seed)
    if max_steps > len(chunks):
        raise RuntimeError(
            f"{max_steps} steps need more than one pass over {len(rows)} prompts (the order check covers one)"
        )
    reward = BeliefRevisionReward(
        cfg["reward"]["log_loss_floor"],
        rollout_path(run, rank),
        attempt,
        rank=rank,
        world_size=world,
        expected_chunks=chunks,
        num_generations=g["num_generations"],
    )
    trainer = GRPOTrainer(
        model=model_source(cfg, require_local=True)[0],
        reward_funcs=reward,
        args=config,
        train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
            task_type="CAUSAL_LM",
        ),
        callbacks=[StepLog()],
    )
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    trainer.save_model(str(run / "adapter"))
    trainer.accelerator.wait_for_everyone()
    if main_process:
        write_json_atomic(run / "run_manifest.json", {"ts": now(), "lr": args.lr, "max_steps": max_steps, **layout})
        write_json_atomic(done_file, {"ts": now(), "global_step": trainer.state.global_step, **layout})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="run directory holding data/ from build_data")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--max-steps", type=int, help="override the mode's step count")
    parser.add_argument("--lr", type=float, choices=DECLARED_LRS, help="declared rate or its fallback only")
    parser.add_argument("--micro-batch", type=int, help="completions per forward pass per GPU; a memory knob")
    parser.add_argument("--vllm-mem", type=float, help="vLLM's share of each GPU's memory; a memory knob")
    parser.add_argument("--print-dir", action="store_true", help="print the training directory and exit")
    parser.add_argument("--check-resume", type=int, metavar="NGPU", help="check the checkpoint can resume on NGPU")
    args = parser.parse_args()
    cfg = load_rl_config(args.config)
    args.lr = args.lr or float(cfg["grpo"]["learning_rate"])
    args.micro_batch = args.micro_batch or cfg["grpo"]["micro_batch"]
    args.vllm_mem = args.vllm_mem or cfg["grpo"]["vllm_gpu_memory_utilization"]
    if args.print_dir:
        print(train_dir(args.out, args.mode, args.lr))
        return 0
    if args.check_resume:
        per_step = cfg["grpo"]["prompts_per_step"] * cfg["grpo"]["num_generations"]
        ckpt_dir = train_dir(args.out, args.mode, args.lr) / "checkpoints"
        try:
            print(check_resume_layout(ckpt_dir, per_step, args.micro_batch, args.check_resume))
        except (RuntimeError, ValueError) as e:
            print(f"cannot resume on {args.check_resume} GPUs: {e}")
            return 1
        return 0
    return train(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
