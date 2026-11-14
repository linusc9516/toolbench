from pathlib import Path

from brbench.schema import append_row, read_rows


def test_a_row_containing_a_unicode_line_break_reads_back_whole(tmp_path: Path) -> None:
    """Risk: an MMLU question containing U+0085 split its trial row on read, so the trial was counted as a crash
    fragment and silently dropped (found in the MMLU positive control)."""
    path = tmp_path / "rows.jsonl"
    texts = ["a\x85b", "c d", "e f"]
    for text in texts:
        append_row(path, {"question": text})
    rows, bad = read_rows(path)
    assert bad == 0
    assert [r["question"] for r in rows] == texts
