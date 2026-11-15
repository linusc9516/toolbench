from brbench.elicit import parse_stated


def test_non_finite_probability_is_a_parse_failure() -> None:
    """Risk: a stated NaN passed the sign and sum checks and gave a NaN distribution, so the trial's log loss was NaN
    and silently dropped out of means (and an RL reward of NaN escaped the floor penalty)."""
    for bad in ("NaN", "Infinity"):
        reading = parse_stated(f'{{"answer": "A", "probabilities": {{"A": {bad}, "B": 0.2, "C": 0.1, "D": 0.1}}}}', 4)
        assert reading.dist is None
        assert reading.error is not None


def test_reasoning_before_json_reads_the_final_answer() -> None:
    """Risk: Qwen3.8-27B works hard MMLU items in text (with LaTeX braces) before its JSON; the old first-to-last-brace
    match spanned the LaTeX and failed, so those trials scored the 6.9-nat floor as format failures."""
    reply = (
        "We need $\\binom{25}{3}$ and $\\text{Ni(NO}_3)_2$; so {1, 2} is irrelevant.\n\n"
        '{"answer": "B", "probabilities": {"A": 0.1, "B": 0.7, "C": 0.1, "D": 0.1}}'
    )
    reading = parse_stated(reply, 4)
    assert reading.answer == 1
    assert reading.dist == [0.1, 0.7, 0.1, 0.1]


def test_last_answer_object_wins() -> None:
    """Risk: a reply that revises itself must be read at its final answer, not its first draft."""
    reply = (
        '{"answer": "A", "probabilities": {"A": 0.6, "B": 0.2, "C": 0.1, "D": 0.1}}\n'
        "On reflection:\n"
        '{"answer": "C", "probabilities": {"A": 0.1, "B": 0.1, "C": 0.7, "D": 0.1}}'
    )
    assert parse_stated(reply, 4).answer == 2


def test_truncated_json_is_a_parse_failure() -> None:
    """Risk: a reply cut off by max_tokens must not be read from its nested probabilities object alone."""
    reading = parse_stated('Working...\n{"answer": "C", "probabilities": {"A": 0.05, "B": 0.1, "C": 0.8,', 4)
    assert reading.dist is None
    assert reading.error is not None
