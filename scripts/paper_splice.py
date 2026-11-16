"""Refresh the generated blocks of the single-file paper from the files the generators write.

paper_tables.py and paper_appendix.py write sections/*.tex; main.tex holds a copy of each between
`% >>> generated: <path>` and `% <<< generated: <path>` markers, so SyncTeX jumps land in main.tex.
"""

import argparse
import re
import sys
from pathlib import Path

BLOCK = re.compile(r"(% >>> generated: (\S+)\n)(.*?)(% <<< generated: \2\n)", re.S)


def splice(main: Path) -> int:
    text = main.read_text()
    root = main.parent
    count = 0

    def fill(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        body = (root / m.group(2)).read_text()
        return m.group(1) + body + ("" if body.endswith("\n") else "\n") + m.group(4)

    main.write_text(BLOCK.sub(fill, text))
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_tex", type=Path, help="paper/main.tex")
    args = parser.parse_args()
    print(f"refreshed {splice(args.main_tex)} generated blocks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
