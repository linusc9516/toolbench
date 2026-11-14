"""MMLU (`cais/mmlu`, MIT licence) as a task family: the 4-option test split at a pinned revision, filtered so that
every option can be named by value without ambiguity and no irrelevant return shares a word with an option."""

import hashlib
import random
import urllib.request
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from brbench.items import Item
from brbench.tool import TEMPLATES, normalise, render, return_problem

FAMILY = "mmlu"
K = 4
FILTERS = (
    "not_four_options",
    "empty_option",
    "duplicate_options",
    "option_substring",
    "duplicate_item",
    "template_conflict",
)


@dataclass(frozen=True)
class MMLUItem(Item):
    subject: str

    def metadata(self) -> dict[str, str]:
        return {"subject": self.subject}

    def template_fields(self) -> dict[str, str]:
        return {"subject": self.subject.replace("_", " ")}


def cache_path(dataset: Mapping[str, Any], data_dir: Path) -> Path:
    return data_dir / FAMILY / dataset["revision"] / Path(dataset["file"]).name


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(dataset: Mapping[str, Any], data_dir: Path) -> Path:
    """Download the pinned file once into `data_dir` and check its SHA-256; a cached copy that matches is reused."""
    path = cache_path(dataset, data_dir)
    if path.exists() and _sha256(path) == dataset["sha256"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{dataset['repo']}/resolve/{dataset['revision']}/{dataset['file']}"
    partial = path.with_suffix(".part")
    urllib.request.urlretrieve(url, partial)
    digest = _sha256(partial)
    if digest != dataset["sha256"]:
        partial.unlink()
        raise ValueError(f"{url}: SHA-256 {digest}, expected {dataset['sha256']}")
    partial.rename(path)
    return path


def _split_of(question: str, partition: tuple[tuple[str, float], ...], seed: int) -> str:
    unit = int(hashlib.sha1(f"{seed}|{question}".encode()).hexdigest()[:15], 16) / 16**15
    edge = 0.0
    for split, share in partition:
        edge += share
        if unit < edge:
            return split
    return partition[-1][0]


def _template_conflict(item: MMLUItem) -> str | None:
    for template_set in TEMPLATES[FAMILY].values():
        renders = [(t, i) for t in template_set["answer"] for i in range(item.k)]
        renders += [(t, None) for t in template_set["irrelevant"]]
        for template, named in renders:
            problem = return_problem(item, named, render(item, template, named))
            if problem:
                return problem
    return None


def build_pool(
    rows: list[dict[str, Any]], partition: tuple[tuple[str, float], ...], seed: int
) -> tuple[dict[str, list[MMLUItem]], dict[str, Any]]:
    """Items per split and a report of how many rows each filter dropped; filters apply in the order of FILTERS, and
    a row counts against the first one it fails."""
    pool: dict[str, list[MMLUItem]] = {split: [] for split, _ in partition}
    dropped = Counter({f: 0 for f in FILTERS})
    seen: set[tuple[str, frozenset[str]]] = set()
    for index, row in enumerate(rows):
        options = tuple(str(c).strip() for c in row["choices"])
        norm = [normalise(o) for o in options]
        question = str(row["question"]).strip()
        key = (normalise(question), frozenset(norm))
        if len(options) != K:
            reason = "not_four_options"
        elif not all(norm):
            reason = "empty_option"
        elif len(set(norm)) < K:
            reason = "duplicate_options"
        elif any(a != b and a in b for a in norm for b in norm):
            reason = "option_substring"
        elif key in seen:
            reason = "duplicate_item"
        else:
            reason = None
        if reason:
            dropped[reason] += 1
            continue
        seen.add(key)
        # The split follows the question text, so a question repeated with other options stays in one split.
        split = _split_of(key[0], partition, seed)
        item = MMLUItem(
            item_id=f"mmlu-{split}-{row['subject']}-r{index:05d}",
            family=FAMILY,
            split=split,
            difficulty=0,
            question=question,
            options=options,
            gold=int(row["answer"]),
            tool_query=question,
            subject=str(row["subject"]),
        )
        if _template_conflict(item):
            dropped["template_conflict"] += 1
            continue
        pool[split].append(item)
    kept = [i for items in pool.values() for i in items]
    report = {
        "rows": len(rows),
        "dropped": dict(dropped),
        "kept": len(kept),
        "by_split": {split: len(items) for split, items in pool.items()},
        "subjects": len({i.subject for i in kept}),
        "kept_by_subject": dict(sorted(Counter(i.subject for i in kept).items())),
        "rows_by_subject": dict(sorted(Counter(str(r["subject"]) for r in rows).items())),
    }
    return pool, report


class MMLUGenerator:
    """Draws items from one split of the filtered pool; MMLU has no difficulty knob, so `difficulty` is ignored."""

    family = FAMILY

    def __init__(self, pool: Mapping[str, list[MMLUItem]]) -> None:
        self.pool = pool

    def generate(self, n: int, difficulty: int, k: int, rng: random.Random, split: str) -> list[Item]:
        if k != K:
            raise ValueError(f"MMLU items have {K} options, not {k}")
        if split not in self.pool:
            raise KeyError(f"MMLU has no split {split!r}; the partition defines {sorted(self.pool)}")
        items = self.pool[split]
        if n > len(items):
            raise ValueError(f"MMLU split {split!r} has {len(items)} items after filtering; {n} requested")
        return list(rng.sample(items, n))


@cache
def _load(
    path: str, sha256: str, partition: tuple[tuple[str, float], ...], seed: int
) -> tuple[MMLUGenerator, dict[str, Any]]:
    import pyarrow.parquet as pq

    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(f"MMLU is not cached at {file}; run: uv run python scripts/fetch_mmlu.py")
    digest = _sha256(file)
    if digest != sha256:
        raise ValueError(f"{file}: SHA-256 {digest}, expected {sha256}")
    rows = pq.read_table(file, columns=["question", "subject", "choices", "answer"]).to_pylist()
    pool, report = build_pool(rows, partition, seed)
    return MMLUGenerator(pool), report


def load(dataset: Mapping[str, Any], data_dir: Path) -> tuple[MMLUGenerator, dict[str, Any]]:
    """The generator over the cached, filtered pool, and the filter report. Reads only the local cache."""
    partition = tuple((str(s), float(f)) for s, f in dataset["partition"].items())
    if abs(sum(f for _, f in partition) - 1.0) > 1e-9:
        raise ValueError(f"MMLU partition shares must sum to 1: {dict(partition)}")
    path = cache_path(dataset, data_dir)
    generator, report = _load(str(path), dataset["sha256"], partition, int(dataset["partition_seed"]))
    return generator, {"repo": dataset["repo"], "revision": dataset["revision"], "file": dataset["file"], **report}
