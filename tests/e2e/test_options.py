"""End-to-end tests that loader options give consistent results on real PDFs."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.document_loaders import Blob

from langchain_pymupdf4llm import PyMuPDF4LLMParser

pytestmark = pytest.mark.e2e

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"
_LONG_PDF = _DOCS_DIR_PATH / "long.pdf"


def _page_texts(blob: Blob, *, use_layout: bool = True) -> list[str]:
    """Parse a blob in page mode and return the text of each page."""
    parser = PyMuPDF4LLMParser(mode="page", use_layout=use_layout)
    return [doc.page_content for doc in parser.lazy_parse(blob)]


def test_single_mode_joins_page_texts_with_delimiter() -> None:
    """Single mode equals the page texts joined with the custom delimiter."""
    blob = Blob.from_path(_LONG_PDF)
    delimiter = "\n<<<PAGE>>>\n"

    pages = _page_texts(blob, use_layout=False)
    single = list(
        PyMuPDF4LLMParser(
            mode="single", pages_delimiter=delimiter, use_layout=False
        ).lazy_parse(blob)
    )

    assert len(single) == 1
    assert single[0].page_content == delimiter.join(pages)
