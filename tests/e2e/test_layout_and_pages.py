"""End-to-end tests for page types and long documents using real PDFs."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from langchain_pymupdf4llm import PyMuPDF4LLMLoader

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"

pytestmark = pytest.mark.e2e

_HEADER = "Running header text"
_FOOTER = "Running footer page"


def _load_layout(*, header: bool = True, footer: bool = True) -> list[Document]:
    """Load layout.pdf in page mode with layout on."""
    return PyMuPDF4LLMLoader(
        _DOCS_DIR_PATH / "layout.pdf",
        use_layout=True,
        header=header,
        footer=footer,
    ).load()


def test_blank_and_landscape_pages() -> None:
    """A blank page is empty and a landscape page keeps its text."""
    docs = _load_layout()

    assert len(docs) == 3
    assert docs[1].page_content.strip() == ""
    assert "Landscape page body text." in docs[2].page_content


@pytest.mark.parametrize(
    ("header", "footer"),
    [(True, False), (False, True)],
)
def test_header_and_footer_options(header: bool, footer: bool) -> None:
    """The header and footer options control the running text on page 1."""
    content = _load_layout(header=header, footer=footer)[0].page_content

    assert (_HEADER in content) is header
    assert (_FOOTER in content) is footer


def test_long_document_page_mode() -> None:
    """Each page of a 30-page PDF becomes one document with only its text."""
    docs = PyMuPDF4LLMLoader(
        _DOCS_DIR_PATH / "long.pdf", mode="page", use_layout=False
    ).load()

    assert len(docs) == 30
    for i, doc in enumerate(docs):
        assert doc.metadata["page"] == i
        assert doc.metadata["total_pages"] == 30
        assert f"This is page {i + 1} of the long document." in doc.page_content
        for other in range(30):
            if other != i:
                sentence = f"This is page {other + 1} of the long document."
                assert sentence not in doc.page_content
