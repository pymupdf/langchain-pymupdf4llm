"""Unit tests for the PyMuPDF4LLM parser."""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Self, cast
from unittest.mock import Mock

import pymupdf
import pymupdf4llm  # type: ignore[import-untyped]
import pytest
from langchain_core.document_loaders import BaseBlobParser, Blob
from langchain_core.documents import Document

from langchain_pymupdf4llm.pymupdf4llm_parser import PyMuPDF4LLMParser

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize(
    ("mode", "pdf_filename", "expected_output_doc_count", "expected_content_substring"),
    [
        ("single", "sample_1.pdf", 1, "Sample Document 1"),
        ("page", "sample_1.pdf", 2, "Row 2, Col 2"),
    ],
)
def test_pymupdf4llm_parser_modes(
    mode: str,
    pdf_filename: str,
    expected_output_doc_count: int,
    expected_content_substring: str,
) -> None:
    """Test supported parser modes."""
    doc_path = _DOCS_DIR_PATH / pdf_filename
    assert doc_path.exists()
    blob = Blob.from_path(doc_path)

    parser = PyMuPDF4LLMParser(mode=cast("Literal['single', 'page']", mode))

    doc_generator = parser.lazy_parse(blob)
    assert isinstance(doc_generator, Iterator)
    docs = list(doc_generator)
    assert len(docs) == expected_output_doc_count

    content = docs[0].page_content
    assert isinstance(content, str)
    assert expected_content_substring in content

    metadata = docs[0].metadata
    assert isinstance(metadata, dict)
    assert metadata["source"] == str(doc_path)


def test_page_mode_metadata_includes_page_numbers_and_total_pages() -> None:
    """Test page mode preserves per-page metadata."""
    doc_path = _DOCS_DIR_PATH / "sample_1.pdf"
    docs = list(PyMuPDF4LLMParser(mode="page").lazy_parse(Blob.from_path(doc_path)))

    assert len(docs) == 2
    assert [doc.metadata["page"] for doc in docs] == [0, 1]
    assert {doc.metadata["total_pages"] for doc in docs} == {2}
    assert {doc.metadata["source"] for doc in docs} == {str(doc_path)}
    assert "Row 2, Col 2" in docs[0].page_content
    assert "Code Block and Image" in docs[1].page_content
    assert 'print("Hello, World!")' in docs[1].page_content


def test_single_mode_metadata_and_custom_pages_delimiter() -> None:
    """Test single mode joins pages with the configured delimiter."""
    doc_path = _DOCS_DIR_PATH / "sample_1.pdf"
    pages_delimiter = "\n<<<PAGE BREAK>>>\n"

    docs = list(
        PyMuPDF4LLMParser(
            mode="single",
            pages_delimiter=pages_delimiter,
        ).lazy_parse(Blob.from_path(doc_path)),
    )

    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata["total_pages"] == 2
    assert doc.metadata["source"] == str(doc_path)
    assert "page" not in doc.metadata
    assert doc.page_content.count(pages_delimiter) == 1
    assert "Row 2, Col 2" in doc.page_content
    assert "Sample Document 1" in doc.page_content


@pytest.mark.parametrize("mode", ["page", "single"])
def test_heading_levels_are_consistent_across_pages(
    mode: Literal["page", "single"],
) -> None:
    """Test a heading style gets the same level on every page."""
    with pymupdf.open() as pdf:  # type: ignore[no-untyped-call]
        page = pdf.new_page()
        page.insert_text((72, 80), "Main Title", fontsize=24, fontname="hebo")
        page.insert_text((72, 130), "Section One", fontsize=16, fontname="hebo")
        page.insert_text((72, 160), "Body text of section one.", fontsize=10)
        page = pdf.new_page()
        page.insert_text((72, 80), "Section Two", fontsize=16, fontname="hebo")
        page.insert_text((72, 110), "Body text of section two.", fontsize=10)
        blob = Blob.from_data(pdf.tobytes())

    docs = PyMuPDF4LLMParser(mode=mode).lazy_parse(blob)
    lines = "\n".join(doc.page_content for doc in docs).splitlines()

    levels = [line.split()[0] for line in lines if line.startswith("#")]
    assert levels == ["#", "##", "##"]


def test_invalid_mode() -> None:
    """Test that an invalid mode raises ValueError."""
    with pytest.raises(ValueError, match="mode must be single or page"):
        PyMuPDF4LLMParser(mode="invalid_mode")  # type: ignore[arg-type]


def test_missing_images_parser() -> None:
    """Test that image extraction requires an image parser."""
    with pytest.raises(
        ValueError,
        match="images_parser must be provided if extract_images is True",
    ):
        PyMuPDF4LLMParser(extract_images=True)


class DummyParser(BaseBlobParser):
    """Small parser used to satisfy the image parser type in tests."""

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        """Return deterministic image content."""
        del blob
        yield Document(page_content="image text")


def test_extract_images_replaces_markdown_images_with_parser_output() -> None:
    """Test image extraction replaces Markdown image links."""
    doc_path = _DOCS_DIR_PATH / "sample_1.pdf"
    parser = PyMuPDF4LLMParser(
        mode="page",
        extract_images=True,
        images_parser=DummyParser(),
    )

    docs = list(parser.lazy_parse(Blob.from_path(doc_path)))

    assert len(docs) == 2
    assert "![image text](#)" in docs[1].page_content
    assert "![](" not in docs[1].page_content


def test_extract_images_escapes_closing_bracket_once() -> None:
    """Test a closing bracket in image text gets a single backslash."""

    class BracketParser(BaseBlobParser):
        """Image parser returning text with a closing bracket."""

        def lazy_parse(self, blob: Blob) -> Iterator[Document]:
            """Return image text containing a closing bracket."""
            del blob
            yield Document(page_content="a]b")

    parser = PyMuPDF4LLMParser(
        mode="page",
        extract_images=True,
        images_parser=BracketParser(),
    )

    docs = list(parser.lazy_parse(Blob.from_path(_DOCS_DIR_PATH / "sample_1.pdf")))

    assert r"![a\]b](#)" in docs[1].page_content


def _parse_in_thread(pool: ThreadPoolExecutor, pdf_filename: str) -> list[Document]:
    """Parse in another thread, so a held lock gives a timeout instead of a hang."""
    blob = Blob.from_path(_DOCS_DIR_PATH / pdf_filename)
    parser = PyMuPDF4LLMParser(use_layout=False)
    return pool.submit(lambda: list(parser.lazy_parse(blob))).result(timeout=3)


def test_second_parse_runs_while_first_is_partly_consumed() -> None:
    """Test an unfinished lazy_parse generator does not block another parse."""
    blob = Blob.from_path(_DOCS_DIR_PATH / "sample_1.pdf")
    docs = cast("Generator[Document]", PyMuPDF4LLMParser().lazy_parse(blob))

    # On failure, closing the first generator lets the blocked thread finish.
    with ThreadPoolExecutor() as pool, closing(docs):
        next(docs)

        assert len(_parse_in_thread(pool, "text.pdf")) == 1


def test_images_parser_can_use_the_pdf_parser() -> None:
    """Test an images_parser can itself parse a PDF without a deadlock."""

    class NestedParser(BaseBlobParser):
        """Image parser that parses a PDF with PyMuPDF4LLMParser."""

        def lazy_parse(self, blob: Blob) -> Iterator[Document]:
            """Return the page count of the nested PDF as image text."""
            del blob
            docs = _parse_in_thread(pool, "text.pdf")
            yield Document(page_content=f"nested pages: {len(docs)}")

    parser = PyMuPDF4LLMParser(
        extract_images=True,
        images_parser=NestedParser(),
        use_layout=False,
    )

    with ThreadPoolExecutor() as pool:
        docs = list(parser.lazy_parse(Blob.from_path(_DOCS_DIR_PATH / "sample_1.pdf")))

    assert "![nested pages: 1](#)" in docs[1].page_content


@pytest.mark.parametrize(
    "conflicting_kwarg",
    [
        "ignore_images",
        "ignore_graphics",
    ],
)
def test_conflicting_image_kwargs(conflicting_kwarg: str) -> None:
    """Test conflicting image kwargs raise ValueError when extracting images."""
    kwargs = {conflicting_kwarg: True}
    with pytest.raises(
        ValueError,
        match=(
            f"PyMuPDF4LLM argument: {conflicting_kwarg} is managed by the parser "
            "and cannot be passed when extract_images is True."
        ),
    ):
        PyMuPDF4LLMParser(
            extract_images=True,
            images_parser=DummyParser(),
            **kwargs,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "unsupported_kwarg",
    [
        "write_images",
        "embed_images",
        "image_path",
        "filename",
        "page_chunks",
        "extract_words",
        "show_progress",
        "pages",
    ],
)
def test_unsupported_kwargs(unsupported_kwarg: str) -> None:
    """Test unsupported PyMuPDF4LLM kwargs raise ValueError."""
    kwargs = {unsupported_kwarg: True}
    with pytest.raises(
        ValueError,
        match=(
            f"PyMuPDF4LLM argument: {unsupported_kwarg} is managed by the parser "
            "and cannot be passed."
        ),
    ):
        PyMuPDF4LLMParser(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("valid_kwarg_key", "valid_kwarg_value"),
    [
        ("table_strategy", "lines"),
        ("ignore_code", True),
    ],
)
def test_valid_pymupdf4llm_kwargs(
    valid_kwarg_key: str,
    valid_kwarg_value: object,
) -> None:
    """Test valid PyMuPDF4LLM kwargs do not raise during initialization."""
    kwargs = {valid_kwarg_key: valid_kwarg_value}
    PyMuPDF4LLMParser(**kwargs)  # type: ignore[arg-type]


def test_ignored_options_log_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Test options that layout mode ignores are named in a single warning."""
    PyMuPDF4LLMParser(margins=50, tabel_output="html", use_ocr=False)

    assert len(caplog.messages) == 1
    assert caplog.records[0].levelname == "WARNING"
    assert "margins" in caplog.text
    assert "tabel_output" in caplog.text
    assert "use_ocr" not in caplog.text


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="defaults"),
        pytest.param(
            {"footer": False, "use_ocr": False, "table_output": "html"},
            id="layout-options",
        ),
        pytest.param({"use_layout": False, "margins": 50}, id="layout-off"),
    ],
)
def test_used_options_log_no_warning(
    kwargs: dict[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test options the selected backend uses do not log a warning."""
    parser = PyMuPDF4LLMParser(**kwargs)  # type: ignore[arg-type]
    list(parser.lazy_parse(Blob.from_path(_DOCS_DIR_PATH / "text.pdf")))

    assert caplog.messages == []


@pytest.mark.parametrize(
    ("is_encrypted", "expected_auth_calls"),
    [
        (False, []),
        (True, ["test-password"]),
    ],
)
def test_password_authenticates_only_encrypted_documents(
    is_encrypted: bool,
    expected_auth_calls: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test password authentication is only attempted for encrypted PDFs."""

    class FakeDoc:
        """Minimal PDF document shape for parser authentication tests."""

        def __init__(self, *, encrypted: bool) -> None:
            self.is_encrypted = encrypted
            self.metadata: dict[str, str] = {}
            self.auth_calls: list[str | None] = []

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def __len__(self) -> int:
            return 1

        def authenticate(self, password: str | None) -> bool:
            self.auth_calls.append(password)
            return True

    fake_doc = FakeDoc(encrypted=is_encrypted)
    fake_to_markdown = Mock(return_value=[{"text": "page markdown"}])
    fake_module = SimpleNamespace(to_markdown=fake_to_markdown)
    monkeypatch.setitem(sys.modules, "pymupdf4llm", fake_module)
    monkeypatch.setattr(pymupdf, "open", Mock(return_value=fake_doc))
    auth_value = "test-password"

    docs = list(
        PyMuPDF4LLMParser(password=auth_value).lazy_parse(
            Blob.from_data(b"%PDF-1.7"),
        ),
    )

    assert len(docs) == 1
    assert docs[0].page_content == "page markdown"
    assert fake_doc.auth_calls == expected_auth_calls


def test_use_layout_is_ignored_when_not_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test parsing works when pymupdf4llm has no use_layout support."""
    fake_to_markdown = Mock(return_value=[{"text": "page markdown"}])
    fake_module = SimpleNamespace(to_markdown=fake_to_markdown)
    monkeypatch.setitem(sys.modules, "pymupdf4llm", fake_module)

    parser = PyMuPDF4LLMParser(use_layout=True)

    assert parser._get_pages_in_md(doc=object(), image_dir="") == ["page markdown"]  # type: ignore[arg-type]
    fake_to_markdown.assert_called_once()
    _, kwargs = fake_to_markdown.call_args
    assert kwargs["page_chunks"] is True
    assert kwargs["show_progress"] is False
    assert kwargs["graphics_limit"] == 5000


def test_use_layout_is_called_when_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the parser forwards the configured use_layout value when available."""
    fake_to_markdown = Mock(return_value=[{"text": "page markdown"}])
    fake_use_layout = Mock()
    fake_module = SimpleNamespace(
        to_markdown=fake_to_markdown,
        use_layout=fake_use_layout,
    )
    monkeypatch.setitem(sys.modules, "pymupdf4llm", fake_module)

    parser = PyMuPDF4LLMParser(use_layout=True)

    assert parser._get_pages_in_md(doc=object(), image_dir="") == ["page markdown"]  # type: ignore[arg-type]
    fake_use_layout.assert_called_once_with(True)
    fake_to_markdown.assert_called_once()


def test_document_is_closed_after_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the opened PDF is closed once parsing is finished."""
    opened: list[pymupdf.Document] = []
    real_open = cast("Callable[..., pymupdf.Document]", pymupdf.open)

    def recording_open(*args: object, **kwargs: object) -> pymupdf.Document:
        doc = real_open(*args, **kwargs)
        opened.append(doc)
        return doc

    monkeypatch.setattr(pymupdf, "open", recording_open)

    blob = Blob.from_path(_DOCS_DIR_PATH / "sample_1.pdf")
    list(PyMuPDF4LLMParser().lazy_parse(blob))

    assert len(opened) == 1
    assert opened[0].is_closed


@pytest.mark.parametrize("password", ["wrong-password", None])
def test_wrong_or_missing_password_raises_value_error(
    password: str | None,
    tmp_path: Path,
) -> None:
    """Test an encrypted PDF with a wrong or missing password fails clearly."""
    encrypted_path = tmp_path / "encrypted.pdf"
    with pymupdf.open(_DOCS_DIR_PATH / "sample_1.pdf") as doc:
        doc.save(
            encrypted_path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="right-password",
            owner_pw="owner-password",
        )

    parser = PyMuPDF4LLMParser(password=password)

    with pytest.raises(ValueError, match="password is wrong or missing"):
        list(parser.lazy_parse(Blob.from_path(encrypted_path)))


def test_pdf_with_no_pages_raises_value_error(tmp_path: Path) -> None:
    """Test a damaged PDF that opens with no pages fails clearly."""
    damaged_path = tmp_path / "damaged.pdf"
    damaged_path.write_bytes((_DOCS_DIR_PATH / "sample_1.pdf").read_bytes()[:3000])

    parser = PyMuPDF4LLMParser()

    with pytest.raises(ValueError, match="no pages"):
        list(parser.lazy_parse(Blob.from_path(damaged_path)))


@pytest.mark.parametrize(
    "blob",
    [
        pytest.param(Blob.from_path(_DOCS_DIR_PATH / "sample.png"), id="path"),
        pytest.param(
            Blob.from_data((_DOCS_DIR_PATH / "sample.png").read_bytes()),
            id="bytes",
        ),
        pytest.param(
            Blob.from_data(b"P6 1 1 255 " + bytes(3), path="pixel.ppm"),
            id="ppm",
        ),
    ],
)
def test_image_file_raises_value_error(blob: Blob) -> None:
    """Test an image file fails with a clear message."""
    with pytest.raises(ValueError, match=r"(?i)images? .*not supported"):
        list(PyMuPDF4LLMParser().lazy_parse(blob))


def test_text_file_is_still_parsed(tmp_path: Path) -> None:
    """Test rejecting images does not reject other non-PDF files."""
    text_path = tmp_path / "note.txt"
    text_path.write_text("Plain text file.")

    docs = list(PyMuPDF4LLMParser().lazy_parse(Blob.from_path(text_path)))

    assert "Plain text file." in docs[0].page_content


def test_total_pages_matches_the_pages_returned_for_html(tmp_path: Path) -> None:
    """Without layout mode, PyMuPDF4LLM turns an HTML file into one long page."""
    html_path = tmp_path / "sample.html"
    html_path.write_text("<p>Hello</p>" * 200)

    docs = list(
        PyMuPDF4LLMParser(use_layout=False).lazy_parse(Blob.from_path(html_path))
    )

    assert [doc.metadata["total_pages"] for doc in docs] == [1]


def test_parsing_restores_the_global_layout_setting() -> None:
    """Test parsing leaves pymupdf4llm's global layout setting as it was."""
    pymupdf4llm.use_layout(True)
    try:
        parser = PyMuPDF4LLMParser(use_layout=False)
        list(parser.lazy_parse(Blob.from_path(_DOCS_DIR_PATH / "sample_1.pdf")))

        # PyMuPDF4LLM has no public getter, so read its private flag.
        assert pymupdf4llm._use_layout is True
    finally:
        pymupdf4llm.use_layout(True)


def test_bytes_blob_metadata_source_is_empty() -> None:
    """Test a blob without a path gets an empty source, not the string 'None'."""
    data = (_DOCS_DIR_PATH / "sample_1.pdf").read_bytes()

    docs = list(PyMuPDF4LLMParser().lazy_parse(Blob.from_data(data)))

    assert docs[0].metadata["source"] == ""
    assert docs[0].metadata["file_path"] == ""


def test_path_source_in_blob_metadata_becomes_text() -> None:
    """Test a Path given as the blob's source is stored as a string."""
    data = (_DOCS_DIR_PATH / "sample_1.pdf").read_bytes()
    blob = Blob.from_data(data, metadata={"source": Path("docs/a.pdf")})

    metadata = next(PyMuPDF4LLMParser().lazy_parse(blob)).metadata

    assert metadata["source"] == metadata["file_path"] == str(Path("docs/a.pdf"))
