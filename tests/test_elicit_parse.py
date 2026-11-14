from brbench.elicit import parse_stated


def test_non_finite_probability_is_a_parse_failure() -> None:
    """Risk: a stated NaN passed the sign and sum checks and gave a NaN distribution, so the trial's log loss was NaN
    and silently dropped out of means (and an RL reward of NaN escaped the floor penalty)."""
    for bad in ("NaN", "Infinity"):
        reading = parse_stated(f'{{"answer": "A", "probabilities": {{"A": {bad}, "B": 0.2, "C": 0.1, "D": 0.1}}}}', 4)
        assert reading.dist is None
        assert reading.error is not None
