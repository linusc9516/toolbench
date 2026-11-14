"""Risk: Experiment 4 was built from the `arithmetic` family; a change to its items, tool returns, tool spec or prompts
would make any rerun or Experiment 3 reuse silently differ from that run's data."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from brbench.elicit import question_message, system_prompt
from brbench.items import GENERATORS, TOOL_KINDS, Item
from brbench.runner import generate_items
from brbench.tool import TEMPLATES, TOOL_SPECS, construct_return

FIXTURE = Path(__file__).parent / "fixtures" / "arithmetic_frozen.json"
ITEM_FIELDS = ("item_id", "family", "split", "difficulty", "question", "options", "gold", "tool_query")


def _item(item: Item) -> dict[str, Any]:
    return {f: getattr(item, f) for f in ITEM_FIELDS}


def _returns(item: Item) -> list[list[Any]]:
    out = []
    for kind in TOOL_KINDS:
        for template_set in ("A", "B"):
            r = construct_return(item, kind, template_set, random.Random(f"{item.item_id}|{kind}|{template_set}"))
            out.append([r.kind, r.named, r.text, r.template_set, r.template_id])
    return out


def snapshot() -> dict[str, Any]:
    gen = GENERATORS["arithmetic"]
    levels = {}
    for level in range(1, 7):
        rng = random.Random(f"frozen|{level}")
        items = gen.generate(8, level, 4, rng, "public")
        levels[str(level)] = {
            "items": [{**_item(i), "returns": _returns(i)} for i in items],
            "rng_after": rng.random(),
        }
    bulk = hashlib.sha256()
    for k in (2, 4):
        for level in range(1, 7):
            rng = random.Random(f"bulk|{k}|{level}")
            for item in gen.generate(150, level, k, rng, "hidden"):
                bulk.update(json.dumps([_item(item), _returns(item)]).encode())
    exp4_like = {"task": {"family": "arithmetic", "seed": 20261115, "k_options": 4}}
    via_runner = generate_items(exp4_like, "pool", 6, 3, "public")
    first = levels["1"]["items"][0]
    sample = next(i for i in gen.generate(1, 1, 4, random.Random("frozen|1"), "public"))
    assert sample.item_id == first["item_id"]
    return {
        "tool_spec": TOOL_SPECS["arithmetic"],
        "templates": TEMPLATES["arithmetic"],
        "levels": levels,
        "bulk_sha256": bulk.hexdigest(),
        "via_runner": [_item(i) for i in via_runner],
        "system_prompt": [system_prompt(sample, True, 0.7), system_prompt(sample, False, 0.6)],
        "question_message": question_message(sample),
    }


def test_arithmetic_family_is_byte_identical_to_the_experiment_4_build() -> None:
    expected = json.loads(FIXTURE.read_text())
    assert json.loads(json.dumps(snapshot())) == expected


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(snapshot(), indent=1, ensure_ascii=False) + "\n")
