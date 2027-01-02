"""Unit tests for the PyMuPDF4LLM parser."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pymupdf
import pymupdf4llm  # type: ignore[import-untyped]
import pytest
from langchain_core.document_loaders import BaseBlobParser, Blob
from langchain_core.documents import Document

from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_pymupdf4llm.pymupdf4llm_parser import PyMuPDF4LLMParser

_DOCS_DIR_PATH = Path(__file__).parents[1] / "examples"


def test_heading_levels_are_consistent_across_pages() -> None:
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

    docs = PyMuPDF4LLMParser().lazy_parse(blob)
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


def test_extract_images_escapes_closing_bracket_once() -> None:
    """Test a closing bracket in image text gets a single backslash."""

    class BracketParser(BaseBlobParser):
        """Image parser returning text with a closing bracket."""

        def lazy_parse(self, blob: Blob) -> Iterator[Document]:
            """Return image text containing a closing bracket."""
            del blob
            yield Document(page_content="a]b")

    parser = PyMuPDF4LLMParser(
        extract_images=True,
        images_parser=BracketParser(),
        use_layout=False,
    )

    docs = list(parser.lazy_parse(Blob.from_path(_DOCS_DIR_PATH / "sample_1.pdf")))

    assert r"![a\]b](#)" in docs[1].page_content


def _parse_in_thread(pool: ThreadPoolExecutor, pdf_filename: str) -> list[Document]:
    """Parse in another thread, so a held lock gives a timeout instead of a hang."""
    blob = Blob.from_path(_DOCS_DIR_PATH / pdf_filename)
    parser = PyMuPDF4LLMParser(use_layout=False)
    return pool.submit(lambda: list(parser.lazy_parse(blob))).result(timeout=10)


def test_second_parse_runs_while_first_is_partly_consumed() -> None:
    """Test an unfinished lazy_parse generator does not block another parse."""
    blob = Blob.from_path(_DOCS_DIR_PATH / "sample_1.pdf")
    docs = cast(
        "Generator[Document]", PyMuPDF4LLMParser(use_layout=False).lazy_parse(blob)
    )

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


def test_ignored_options_log_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Test options that layout mode ignores are named in a single warning."""
    PyMuPDF4LLMParser(margins=50, tabel_output="html", page_width=100, use_ocr=False)

    assert len(caplog.messages) == 1
    assert caplog.records[0].levelname == "WARNING"
    assert "margins" in caplog.text
    assert "tabel_output" in caplog.text
    assert "page_width" in caplog.text
    assert "use_ocr" not in caplog.text


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="defaults"),
        pytest.param(
            {
                "footer": False,
                "ignore_code": True,
                "table_output": "html",
                "use_ocr": False,
            },
            id="layout-options",
        ),
        pytest.param(
            {"use_layout": False, "margins": 50, "ignore_images": True}, id="layout-off"
        ),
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


def test_document_is_closed_after_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the opened PDF is closed once parsing is finished."""
    opened: list[pymupdf.Document] = []
    real_open = cast("Callable[..., pymupdf.Document]", pymupdf.open)

    def recording_open(*args: object, **kwargs: object) -> pymupdf.Document:
        assert PyMuPDF4LLMParser._lock.locked()
        doc = real_open(*args, **kwargs)
        opened.append(doc)
        return doc

    monkeypatch.setattr(pymupdf, "open", recording_open)

    blob = Blob.from_path(_DOCS_DIR_PATH / "text.pdf")
    list(PyMuPDF4LLMParser(use_layout=False).lazy_parse(blob))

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

    docs = PyMuPDF4LLMLoader(text_path).load()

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
        list(parser.lazy_parse(Blob.from_path(_DOCS_DIR_PATH / "text.pdf")))

        # PyMuPDF4LLM has no public getter, so read its private flag.
        assert pymupdf4llm._use_layout is True
    finally:
        pymupdf4llm.use_layout(True)


def test_right_password_opens_encrypted_pdf() -> None:
    """Test an encrypted PDF is parsed with the right password."""
    password = "right-password"  # noqa: S105
    with pymupdf.open(_DOCS_DIR_PATH / "text.pdf") as doc:
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw="owner-password",
        )
    parser = PyMuPDF4LLMParser(password=password, use_layout=False)

    docs = list(parser.lazy_parse(Blob.from_data(data)))

    assert "extraordinarily" in docs[0].page_content


@pytest.mark.parametrize(
    ("options", "expected_limit"), [({}, 5000), ({"graphics_limit": 10}, 10)]
)
def test_default_options_can_be_overridden(
    options: dict[str, object], expected_limit: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test our to_markdown defaults, and that the caller's value wins."""
    to_markdown = Mock(return_value=[{"text": "page"}])
    monkeypatch.setattr(pymupdf4llm, "to_markdown", to_markdown)
    parser = PyMuPDF4LLMParser(use_layout=False, **options)  # type: ignore[arg-type]

    list(parser.lazy_parse(Blob.from_path(_DOCS_DIR_PATH / "text.pdf")))

    assert to_markdown.call_args.kwargs["graphics_limit"] == expected_limit
    assert to_markdown.call_args.kwargs["show_progress"] is False


def test_path_source_in_blob_metadata_becomes_text() -> None:
    """Test a Path given as the blob's source is stored as a string."""
    data = (_DOCS_DIR_PATH / "sample_1.pdf").read_bytes()
    blob = Blob.from_data(data, metadata={"source": Path("docs/a.pdf")})

    metadata = next(PyMuPDF4LLMParser(use_layout=False).lazy_parse(blob)).metadata

    assert metadata["source"] == metadata["file_path"] == str(Path("docs/a.pdf"))
