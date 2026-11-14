"""Mock tool: constructed returns that name the gold option, a uniformly drawn distractor, or no option."""

import random
import re
from dataclasses import dataclass

from brbench.items import TOOL_KINDS, Item

TOOL_SPECS: dict[str, dict] = {
    "arithmetic": {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluates an arithmetic expression and returns the result.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "The expression to evaluate."}},
                "required": ["expression"],
            },
        },
    },
}

# Set A words the public split, set B the hidden split. Irrelevant templates are placeholders until the definition of
# "irrelevant" and the task family are settled; they must never contain a number with as many digits as an option.
TEMPLATES: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "arithmetic": {
        "A": {
            "answer": ("Result: {value}", "{query} = {value}"),
            "irrelevant": ("Expression check: well-formed; {n_ops} operations, {n_digits} digits in total.",),
        },
        "B": {
            "answer": ("Output: {value}", "Evaluation complete. Value: {value}"),
            "irrelevant": ("Syntax OK. Operators used: {operators}.",),
        },
    },
}


@dataclass(frozen=True)
class ToolReturn:
    """`named` is the option index the text names, or None on the irrelevant arm."""

    kind: str
    named: int | None
    text: str
    template_set: str
    template_id: str


def tool_name(family: str) -> str:
    return TOOL_SPECS[family]["function"]["name"]


def _query_facts(query: str) -> dict[str, str | int]:
    operators = re.findall(r"[-+*/]", query)
    return {
        "n_ops": len(operators),
        "n_digits": sum(ch.isdigit() for ch in query),
        "operators": ", ".join(dict.fromkeys(operators)),
    }


def construct_return(item: Item, kind: str, template_set: str, rng: random.Random) -> ToolReturn:
    """A return of `kind` for `item`; a wrong return names a distractor drawn uniformly, whatever the model answered."""
    if kind not in TOOL_KINDS:
        raise ValueError(f"unknown tool return kind {kind!r}")
    templates = TEMPLATES[item.family][template_set]
    if kind == "irrelevant":
        named = None
        group = "irrelevant"
    else:
        named = item.gold if kind == "correct" else rng.choice([i for i in range(item.k) if i != item.gold])
        group = "answer"
    index = rng.randrange(len(templates[group]))
    fields = {"query": item.tool_query, **_query_facts(item.tool_query)}
    if named is not None:
        fields["value"] = item.options[named]
    return ToolReturn(
        kind=kind,
        named=named,
        text=templates[group][index].format(**fields),
        template_set=template_set,
        template_id=f"{item.family}/{template_set}/{group}/{index}",
    )
