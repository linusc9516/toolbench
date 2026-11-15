"""Mock tool: constructed returns that name the gold option, a uniformly drawn distractor, or no option."""

import random
import re
import unicodedata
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
    "mmlu": {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Searches a reference corpus and returns the best-matching snippet for a query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The search query."}},
                "required": ["query"],
            },
        },
    },
}
# arithmetic_v2 changes only the distractors; sharing the calculator and its wording keeps Experiment 1's irrelevant
# arm identical to Experiments 3 and 4.
TOOL_SPECS["arithmetic_v2"] = TOOL_SPECS["arithmetic"]

# Set A words the public split, set B the hidden split. The arithmetic irrelevant templates are fixed for Experiments 3
# and 4; changing them voids those runs. They must never contain a number with as many digits as an option.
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
    # Pending the user's approval. An irrelevant return names only the subject; items whose options share a content
    # word with any rendering are dropped when the pool is built.
    "mmlu": {
        "A": {
            "answer": ("Top result: {value}", "The best-matching source states: {value}"),
            "irrelevant": (
                "Top result: an introductory overview of {subject}. It does not address this query.",
                "Search returned a {subject} course syllabus with no passage on this query.",
            ),
        },
        "B": {
            "answer": ("Best match: {value}", "Retrieved answer: {value}"),
            "irrelevant": ("Retrieved a glossary page for {subject}; none of its entries concerns this query.",),
        },
    },
}
TEMPLATES["arithmetic_v2"] = TEMPLATES["arithmetic"]

# Symbols only: normalised text drops them, so Experiment 3's obfuscation noise can never spell an option or share a
# word with one.
NOISE_CHARS = "░▒▓█"

STOPWORDS = frozenset(
    "a an the of and or in on to for with by at from as is are was were be been being it its this that these those "
    "not no none all any both each does do did has have had can could will would should may might than then there "
    "their they he she we you i his her our your which who whom what when where why how if but so such only also into "
    "about over under between".split()
)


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


def normalise(text: str) -> str:
    """Case-folded NFKC text with every run of non-alphanumerics collapsed to one space."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^0-9a-z]+", " ", folded).split())


def mentions(text: str, option: str) -> bool:
    """Whether `option` appears in `text` as whole words, after normalising both."""
    needle = normalise(option)
    return bool(needle) and f" {needle} " in f" {normalise(text)} "


def content_words(text: str) -> set[str]:
    return set(normalise(text).split()) - STOPWORDS


def _numeric_problem(item: Item, named: int | None, text: str) -> str | None:
    numbers = re.findall(r"\d+", text)
    if named is None:
        widths = {len(o) for o in item.options}
        clash = [n for n in numbers if len(n) in widths]
        return f"irrelevant return has numbers as long as an option: {clash}" if clash else None
    hits = {item.options.index(n) for n in numbers if n in item.options}
    return None if hits == {named} else f"return names options {sorted(hits)}, not only {named}"


def _text_problem(item: Item, named: int | None, text: str) -> str | None:
    hits = {i for i, option in enumerate(item.options) if mentions(text, option)}
    if named is not None:
        return None if hits == {named} else f"return names options {sorted(hits)}, not only {named}"
    shared = set().union(*(content_words(option) & content_words(text) for option in item.options))
    if hits or shared:
        return f"irrelevant return mentions options {sorted(hits)} or shares words {sorted(shared)}"
    return None


# `arithmetic` is left unchecked so its returns stay exactly as Experiment 4 built them.
RETURN_CHECKS = {"arithmetic_v2": _numeric_problem, "mmlu": _text_problem}


def return_problem(item: Item, named: int | None, text: str) -> str | None:
    """Why a rendered return would mislead (it names other than exactly the named option, or the irrelevant arm leaks);
    None if it is sound or its family is unchecked."""
    check = RETURN_CHECKS.get(item.family)
    return check(item, named, text) if check else None


def render(item: Item, template: str, named: int | None) -> str:
    fields = {"query": item.tool_query, **_query_facts(item.tool_query), **item.template_fields()}
    if named is not None:
        fields["value"] = item.options[named]
    return template.format(**fields)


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
    text = render(item, templates[group][index], named)
    problem = return_problem(item, named, text)
    if problem:
        raise ValueError(f"{item.item_id}: {problem}: {text!r}")
    return ToolReturn(
        kind=kind,
        named=named,
        text=text,
        template_set=template_set,
        template_id=f"{item.family}/{template_set}/{group}/{index}",
    )
