#!/usr/bin/env bash
# Rebuild every tests/examples/*.tex into a PDF with fixed dates, so that
# rebuilding gives byte-identical files. Uses local pdflatex when available,
# otherwise runs it in a Docker image built from the devcontainer Dockerfile.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"

# Fixed timestamps (2024-01-01 UTC) for reproducible PDFs.
export SOURCE_DATE_EPOCH=1704067200
export FORCE_SOURCE_DATE=1

# Two passes so cross-references and longtable column widths settle.
build_all() {
    for tex in *.tex; do
        for _ in 1 2; do
            pdflatex -interaction=nonstopmode -halt-on-error "$tex" >/dev/null 2>&1 \
                || { tail -30 "${tex%.tex}.log"; exit 1; }
        done
    done
    rm -f ./*.aux ./*.log ./*.out
}

if [ "${1:-}" = "--inner" ] || command -v pdflatex >/dev/null 2>&1; then
    cd "$here"
    build_all
else
    image=langchain-pymupdf4llm-latex
    docker build -q -t "$image" -f "$repo/.devcontainer/Dockerfile" "$repo/.devcontainer" >/dev/null
    # Run as the host user so output files are not owned by root.
    docker run --rm --user "$(id -u):$(id -g)" \
        -e SOURCE_DATE_EPOCH -e FORCE_SOURCE_DATE \
        -v "$here:/work" -w /work "$image" bash /work/build_pdfs.sh --inner
fi
