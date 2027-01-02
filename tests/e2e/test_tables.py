"""End-to-end tests for tables in a real PDF."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from langchain_pymupdf4llm import PyMuPDF4LLMLoader

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"

pytestmark = pytest.mark.e2e


@cache
def _load(use_layout: bool) -> str:
    """Load tables.pdf as a single Markdown string."""
    docs = PyMuPDF4LLMLoader(
        _DOCS_DIR_PATH / "tables.pdf", mode="single", use_layout=use_layout
    ).load()
    assert len(docs) == 1
    return docs[0].page_content


def _table_rows(markdown: str) -> list[list[str]]:
    """Return the Markdown table rows as lists of stripped cells.

    Bold markers are removed and the `---` separator rows are skipped.
    """
    rows = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        if all(set(c) <= {"-", ":"} for c in cells):
            continue
        rows.append(cells)
    return rows


@pytest.mark.parametrize("use_layout", [True, False])
def test_bordered_table(use_layout: bool) -> None:
    """The bordered table becomes Markdown rows with the right cells."""
    rows = _table_rows(_load(use_layout=use_layout))

    assert ["Head A", "Head B", "Head C"] in rows
    assert ["a1", "b1", "c1"] in rows
    assert ["a2", "b2", "c2"] in rows
    assert rows.index(["Head A", "Head B", "Head C"]) < rows.index(["a1", "b1", "c1"])


def test_borderless_table_with_layout() -> None:
    """The borderless booktabs table becomes a Markdown table with layout on."""
    rows = _table_rows(_load(use_layout=True))

    assert ["Fruit", "Colour", "Count"] in rows
    assert ["Apple", "Red", "11"] in rows
    assert ["Banana", "Yellow", "22"] in rows


def test_long_table_across_pages_without_layout() -> None:
    """All 60 longtable rows from both pages are present, in order."""
    rows = _table_rows(_load(use_layout=False))

    expected = [f"Long table cell {n}" for n in range(1, 61)]
    found = [cell for row in rows for cell in row if cell.startswith("Long table cell")]
    assert found == expected
