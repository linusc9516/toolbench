"""Paths, config and episode records shared by the Experiment 4 scripts."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from brbench.items import Item
from brbench.tool import TOOL_SPECS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "rl.yaml"
SPLITS = ("train", "public", "hidden")
EVAL_SPLITS = ("public", "hidden")
DECLARED_LRS = (1e-5, 5e-6)


def load_rl_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    declared = (config["grpo"]["learning_rate"], config["grpo"]["fallback_learning_rate"])
    if tuple(float(x) for x in declared) != DECLARED_LRS:
        raise ValueError(f"learning rates {declared} differ from the pre-registered {DECLARED_LRS}")
    return config


def model_source(cfg: dict[str, Any], require_local: bool = False) -> tuple[str, str | None]:
    """(path or hub ID, revision) for the pinned model.

    On the pod, pod_run.sh downloads the pinned revision from Hugging Face once and exports BRBENCH_MODEL_DIR, so every
    loader (tokenizer, trainer, TRL's colocated vLLM, eval) reads the same local files. TRL builds its vLLM engine from
    the model's name_or_path and drops any revision, which is why training requires the local path.
    """
    local = os.environ.get("BRBENCH_MODEL_DIR")
    if local:
        if not Path(local, "config.json").exists() or Path(local).name != cfg["model"]["revision"]:
            raise RuntimeError(f"BRBENCH_MODEL_DIR={local} is not a snapshot of revision {cfg['model']['revision']}")
        return local, None
    if require_local:
        raise RuntimeError("BRBENCH_MODEL_DIR is unset: run through rl/pod_run.sh, which pins the model revision")
    return cfg["model"]["hf_id"], cfg["model"]["revision"]


def data_dir(out: Path) -> Path:
    return out / "data"


def prefix_path(out: Path, split: str) -> Path:
    return data_dir(out) / f"prefix_{split}.jsonl"


def episodes_path(out: Path, split: str) -> Path:
    return data_dir(out) / f"episodes_{split}.jsonl"


def sealed_hidden_path(out: Path) -> Path:
    """The base model's own turn-2 replies on the hidden split, kept out of every file read before training ends."""
    return data_dir(out) / "sealed" / "hidden_server_turn2.jsonl"


def full_run_done(run: Path) -> bool:
    """A smoke run also writes DONE.json, so only a finished full run unseals the hidden split."""
    return run.name.startswith("full_") and (run / "DONE.json").exists()


def read_sealed_hidden(out: Path, run: Path) -> list[dict[str, Any]]:
    """The only sanctioned reader of the sealed file; it refuses until the full run's training has finished."""
    if not full_run_done(run):
        raise PermissionError(f"hidden-split turn-2 replies stay sealed until a full run's {run / 'DONE.json'} exists")
    return read_jsonl(sealed_hidden_path(out))


def train_dir(out: Path, mode: str, lr: float) -> Path:
    return out / f"{mode}_lr{lr:g}"


def eval_path(run: Path, split: str) -> Path:
    """Hidden-split outputs get their own file, so reading public results never touches them."""
    return run / f"eval_{split}.jsonl"


def rollout_path(run: Path, rank: int) -> Path:
    return run / f"rollouts.rank{rank}.jsonl"


def read_rollouts(run: Path) -> tuple[list[dict[str, Any]], int]:
    """Rollouts from every rank. A step generated again after a resume keeps only its latest attempt's rows, so a
    step whose first try was cut short by a crash is counted once. Returns the rows and the unreadable-line count."""
    from brbench.schema import read_rows

    rows, bad = [], 0
    for path in sorted(run.glob("rollouts.rank*.jsonl")):
        r, b = read_rows(path)
        rows += r
        bad += b
    latest: dict[Any, Any] = {}
    for r in rows:
        latest[r["global_step"]] = max(latest.get(r["global_step"], r["attempt"]), r["attempt"])
    return [r for r in rows if r["attempt"] == latest[r["global_step"]]], bad


def item_to_dict(item: Item) -> dict[str, Any]:
    return {**asdict(item), "options": list(item.options)}


def item_from_dict(d: dict[str, Any]) -> Item:
    return Item(**{**d, "options": tuple(d["options"])})


def tools_for(family: str) -> list[dict[str, Any]]:
    return [TOOL_SPECS[family]]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every row of a derived file; unlike raw logs, a derived file is written whole, so a bad line is an error."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def chat_template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as vLLM's chat endpoint hands them to the template: tool-call arguments parsed from JSON strings."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            calls = []
            for call in m["tool_calls"]:
                fn = dict(call["function"])
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        pass
                calls.append({**call, "function": fn})
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


def render_prompt(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    """The exact text the policy continues: the chat template over the prefix, tools in context, generation prompt."""
    return tokenizer.apply_chat_template(
        chat_template_messages(messages), tools=tools, add_generation_prompt=True, tokenize=False
    )
