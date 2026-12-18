#!/usr/bin/env bash
# Build the arXiv submission package: paper/arxiv_submission.tar.gz
# arXiv does not run BibTeX, so the compiled main.bbl is included. The package is test-compiled from a clean
# directory with pdflatex only, as arXiv would.
set -euo pipefail
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null
stage=$(mktemp -d)
mkdir -p "$stage/figures"
cp main.tex numbers.tex tab_limits.tex main.bbl "$stage/"
cp figures/fig_fields.pdf figures/fig_lightcurves.pdf figures/fig_completeness.pdf figures/fig_limits.pdf "$stage/figures/"
tar -czf arxiv_submission.tar.gz -C "$stage" .
test=$(mktemp -d)
tar -xzf arxiv_submission.tar.gz -C "$test"
( cd "$test" && pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null )
if grep -q "undefined" "$test/main.log"; then echo "undefined references in the test build"; exit 1; fi
echo "arxiv_submission.tar.gz: $(tar -tzf arxiv_submission.tar.gz | grep -vc '/$') files, $(pdfinfo "$test/main.pdf" | awk '/Pages/{print $2}') pages, test build clean"
rm -rf "$stage" "$test"
