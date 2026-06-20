# Thesis LaTeX Project

Main file:

```text
main.tex
```

Recommended Overleaf compiler:

```text
pdfLaTeX + BibTeX
```

Compile sequence for a local TeX installation:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The bibliography uses BibTeX with IEEE style. `references.bib` contains entries extracted from the local `papers/` PDFs where metadata could be verified, plus repository-local dataset/result artifacts. Missing DOI, journal, author, or year fields are intentionally left blank or noted instead of being guessed.

The thesis structure keeps each chapter source in a separate file for easier review. Final result tables are provided in both source form and compact LaTeX form under `tables/`.

The paper audit matrix is available at:

```text
../docs/thesis_paper_matrix.csv
../docs/paper_metadata_raw.csv
```

The local Windows MiKTeX installation on this machine produced setup/update warnings during compilation. The thesis source is Overleaf-compatible; upload the complete `thesis/` directory and set `main.tex` as the main document.
