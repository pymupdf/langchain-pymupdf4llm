"""End-to-end tests for text formatting on the text example PDF."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from langchain_pymupdf4llm import PyMuPDF4LLMLoader

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"

pytestmark = pytest.mark.e2e


def _load_text(use_layout: bool) -> str:
    """Load text.pdf and return its Markdown."""
    docs = PyMuPDF4LLMLoader(
        str(_DOCS_DIR_PATH / "text.pdf"), use_layout=use_layout
    ).load()
    return docs[0].page_content


def test_text_pdf_with_layout() -> None:
    """Layout mode keeps headings, styles, nested bullets, accents and URLs."""
    text = _load_text(use_layout=True)

    assert re.search(r"^# .*Alpha Heading", text, re.MULTILINE)
    assert re.search(r"^## .*Beta Subheading", text, re.MULTILINE)
    assert re.search(r"^### .*Gamma Subsubheading", text, re.MULTILINE)

    assert "**boldword**" in text
    assert "_italicword_" in text
    assert "`monoword`" in text

    assert re.search(r"^- Bullet first", text, re.MULTILINE)
    assert re.search(r"^ +- Bullet nested one", text, re.MULTILINE)
    assert text.index("Bullet first") < text.index("Bullet nested one")
    assert text.index("Bullet nested one") < text.index("Bullet second")

    assert "café" in text
    assert "naïve" in text
    assert "über" in text
    assert "Ångström" in text
    assert "office fluffy efficient" in text
    assert "https://example.org/bare" in text


def test_text_pdf_without_layout() -> None:
    """Layout-off mode rejoins a hyphenated word and keeps accents and ligatures."""
    text = _load_text(use_layout=False)

    assert "extraordinarily" in text
    assert "café" in text
    assert "Ångström" in text
    assert "office fluffy efficient" in text
    assert "https://example.org/bare" in text
