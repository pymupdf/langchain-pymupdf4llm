"""End-to-end tests for image extraction using the real images.pdf."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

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


@pytest.mark.parametrize("use_layout", [True, False])
def test_bytes_blob_with_images_is_parsed(
    use_layout: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a bytes blob (e.g. a URL download) with images is parsed."""
    monkeypatch.chdir(tmp_path)
    parser = PyMuPDF4LLMParser(
        mode="single",
        extract_images=True,
        images_parser=FakeImageParser(),
        use_layout=use_layout,
    )

    docs = list(parser.lazy_parse(Blob.from_data(_IMAGES_PDF.read_bytes())))

    assert docs[0].metadata["source"] == ""
    assert list(tmp_path.iterdir()) == []
    assert len(docs) == 1
    assert docs[0].page_content.count("![FAKE IMAGE TEXT](#)") == 3
    assert "![](" not in docs[0].page_content


def test_images_replaced_when_filename_has_parentheses(tmp_path: Path) -> None:
    """Test images are described when the PDF filename contains parentheses."""
    pdf_path = tmp_path / "report (1).pdf"
    shutil.copy(_IMAGES_PDF, pdf_path)
    parser = PyMuPDF4LLMParser(
        mode="single",
        extract_images=True,
        images_parser=FakeImageParser(),
        use_layout=False,
    )

    docs = list(parser.lazy_parse(Blob.from_path(pdf_path)))

    assert docs[0].page_content.count("![FAKE IMAGE TEXT](#)") == 3


def test_lazy_load_describes_images_page_by_page() -> None:
    """Test images on later pages are not described before they are needed."""
    images_parser = Mock(wraps=FakeImageParser())
    loader = PyMuPDF4LLMLoader(
        _IMAGES_PDF, extract_images=True, images_parser=images_parser, use_layout=False
    )

    next(loader.lazy_load())

    assert images_parser.lazy_parse.call_count == 2
