# Paper

Build: `latexmk -pdf main.tex`. `.latexmkrc` turns on SyncTeX and skips BibTeX; the bibliography is inline in `main.tex`.

- `main.tex` is a single file. Tables, Figure 2 and the Prompts and Transcripts appendices sit between `% >>> generated:` and `% <<< generated:` markers. Do not edit inside them: change `scripts/paper_tables.py` or `scripts/paper_appendix.py`, regenerate into `sections/`, then run `uv run python scripts/paper_splice.py paper/main.tex`.
- Figure 1 is TikZ in `figures/fig_overview.tex`.
- `main.pdf` is the submitted version.
