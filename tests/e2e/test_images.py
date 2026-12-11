"""End-to-end tests for image extraction using the real images.pdf."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.document_loaders import BaseBlobParser, Blob
from langchain_core.documents import Document

from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_pymupdf4llm.pymupdf4llm_parser import PyMuPDF4LLMParser

pytestmark = pytest.mark.e2e

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"
_IMAGES_PDF = _DOCS_DIR_PATH / "images.pdf"


class FakeImageParser(BaseBlobParser):
    """Image parser returning fixed text."""

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        """Return the same text for every image."""
        del blob
        yield Document(page_content="FAKE IMAGE TEXT")


def test_both_images_replaced_and_captions_kept() -> None:
    """Test both images on page 1 are replaced and the captions stay."""
    parser = PyMuPDF4LLMParser(
        mode="page",
        extract_images=True,
        images_parser=FakeImageParser(),
    )

    docs = list(parser.lazy_parse(Blob.from_path(_IMAGES_PDF)))

    assert len(docs) == 2
    page_1 = docs[0].page_content
    assert page_1.count("![FAKE IMAGE TEXT](#)") == 2
    assert "![](" not in page_1
    assert "Large image caption" in page_1
    assert "Small image caption" in page_1


def test_image_only_page_gives_empty_text() -> None:
    """Test a page with only an image parses without error and has no text."""
    docs = PyMuPDF4LLMLoader(_IMAGES_PDF, mode="page").load()

    assert len(docs) == 2
    assert docs[1].page_content.strip() == ""


class EmptyImageParser(BaseBlobParser):
    """Image parser that yields no document for any image."""

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        """Yield nothing."""
        del blob
        return iter(())


def test_image_parser_without_output_keeps_document() -> None:
    """Test an image parser that yields nothing does not fail the document."""
    parser = PyMuPDF4LLMParser(
        mode="page",
        extract_images=True,
        images_parser=EmptyImageParser(),
    )

    docs = list(parser.lazy_parse(Blob.from_path(_IMAGES_PDF)))

    assert len(docs) == 2
    page_1 = docs[0].page_content
    assert page_1.count("![](#)") == 2
    assert "![](/" not in page_1
    assert "Large image caption" in page_1
    assert "Small image caption" in page_1
