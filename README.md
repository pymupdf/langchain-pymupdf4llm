# langchain-pymupdf4llm

An independent LangChain integration package connecting PyMuPDF4LLM to LangChain
as a document loader.

[![LangChain v1.0+](https://img.shields.io/badge/LangChain-v1.0+-blue)](https://pypi.org/project/langchain-core/)
[![PyMuPDF](https://img.shields.io/badge/PyMuPDF-2.2+-blue)](https://pypi.org/project/pymupdf/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-orange.svg)](LICENSE)
[![PyPI Downloads](https://static.pepy.tech/badge/langchain-pymupdf4llm/month)](https://pepy.tech/projects/langchain-pymupdf4llm)
[![Discord](https://img.shields.io/discord/770681584617652264?color=6A7EC2&logo=discord&logoColor=ffffff)](https://artifex.com/discord/artifex?utm_source=github&utm_medium=referral&utm_campaign=pymupdf_github&utm_content=badges&utm_term=discord)
[![Forum](https://img.shields.io/badge/Forum-ff6600?logo=python&logoColor=ffffff)](https://forum.mupdf.com/c/general/4?utm_source=github&utm_medium=referral&utm_campaign=pymupdf_github&utm_content=badges&utm_term=forum)
[![Twitter](https://img.shields.io/twitter/follow/pymupdf4llm)](https://x.com/pymupdf4llm)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-007ec6)](https://huggingface.co/artifex-software)
[![Demo](https://img.shields.io/badge/PyMuPDF4LLM-live?badge&label=DEMO&logo=python&logoColor=ffffff)](https://demo.pymupdf.io?utm_source=github&utm_medium=referral&utm_campaign=pymupdf_github&utm_content=badges&utm_term=demo)

## Introduction

`langchain-pymupdf4llm` integrates PyMuPDF4LLM with LangChain as a document
loader. It extracts PDF content into Markdown for LLM and retrieval-augmented
generation workflows.

## Features

PyMuPDF4LLM provides Markdown extraction for standard text, tables, headers,
lists, code blocks, multi-column pages, images, and vector graphics.

> [!NOTE]
> Since version 1.28.0 `langchain-pymupdf4llm` uses enhanced layout analysis by default powered by [pymupdf4llm](https://pymupdf.io/4llm/?utm_source=github&utm_medium=referral&utm_campaign=pymupdf_github&utm_content=footer&utm_term=website).
> Pass `use_layout=False` to turn it off. With PyMuPDF 2.x, the Markdown output may
> differ slightly from 1.x.

This integration adds LangChain loader and parser APIs, including optional image
description replacement when an image parser is provided.

## Requirements

- Python 3.11 or higher
- LangChain Core v1.0.0 or higher
- PyMuPDF v2.2 or higher (PyMuPDF 2.x includes PyMuPDF4LLM)

If you need PyMuPDF 1.x or Python 3.10, use `langchain-pymupdf4llm<2`.

## Versioning

Our version number follows the PyMuPDF version a release is built and tested
against, which is also the minimum PyMuPDF version it needs. A 4th number marks
our own releases on top of that. For example, `2.2.0` needs PyMuPDF `>=2.2,<3`,
and `2.2.0.1` is our first fix to it. See [docs/versioning.md](docs/versioning.md).

## Installation

Install the package using pip:

```bash
pip install -U langchain-pymupdf4llm
```

Before installing, make sure the AGPL/commercial licensing model of the
PyMuPDF stack works for your use case.

For optional image parsing capabilities, you may also want to install:

```bash
pip install langchain-community
```

## Usage

```python
from langchain_pymupdf4llm import PyMuPDF4LLMLoader

loader = PyMuPDF4LLMLoader(
    file_path="/path/to/input.pdf",
    mode="single",
    pages_delimiter="\n\f"
)

docs = loader.load()
print(docs[0].page_content[:100])
print(docs[0].metadata)
```

Use `lazy_load()` to get the pages one at a time. The whole PDF is converted before the first page is returned, so that heading levels match across pages:

```python
for doc in loader.lazy_load():
    print(doc.metadata)
```

Use the parser with LangChain blob loaders:

```python
from langchain_community.document_loaders import FileSystemBlobLoader
from langchain_community.document_loaders.generic import GenericLoader
from langchain_pymupdf4llm import PyMuPDF4LLMParser

loader = GenericLoader(
    blob_loader=FileSystemBlobLoader(path="path/to/docs/", glob="*.pdf"),
    blob_parser=PyMuPDF4LLMParser(),
)
```

### Image options

By default, the Markdown has no image links or descriptions. To add a description of each image, pass an image parser, such as the LangChain Community `LLMImageBlobParser`.

For example:

```python
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_community.document_loaders.parsers import LLMImageBlobParser
from langchain_openai import ChatOpenAI

loader = PyMuPDF4LLMLoader(
    "test.pdf",
    mode="page",
    extract_images=True,
    images_parser=LLMImageBlobParser(
        model=ChatOpenAI(model="gpt-5.5", max_tokens=1024),
        prompt="Describe the content of each image in a few sentences."
    ),
)
docs = loader.load()

print(docs[0].page_content[0:])
```

### Image parser failures

If the image parser fails on one image (for example, an LLM call with an expired API token), the whole document fails to load. To keep going, wrap your image parser in one that catches the error and returns placeholder text:

```python
import logging
from collections.abc import Iterator

from langchain_core.document_loaders import BaseBlobParser, Blob
from langchain_core.documents import Document

from langchain_pymupdf4llm import PyMuPDF4LLMLoader

logger = logging.getLogger(__name__)


class SafeImageParser(BaseBlobParser):
    """Wrap an image parser so that one failed image does not fail the whole PDF."""

    def __init__(self, parser: BaseBlobParser) -> None:
        self.parser = parser

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        try:
            docs = list(self.parser.lazy_parse(blob))
        except Exception:
            logger.exception("Could not parse image %s", blob.source)
            docs = [Document(page_content="Image could not be described")]
        yield from docs


loader = PyMuPDF4LLMLoader(
    "test.pdf",
    extract_images=True,
    images_parser=SafeImageParser(my_image_parser),
)
```

To handle expired tokens, refresh your model's credentials in the `except` block and call `self.parser.lazy_parse(blob)` again before using the placeholder. The wrapper works with any LangChain loader that takes an `images_parser`.

### OCR messages

PyMuPDF prints "Warning: RapidOCR is missing" when the RapidOCR engine is not
installed. Install `rapidocr` to remove it and get better OCR results. To turn
OCR off, pass `use_ocr=False` to `PyMuPDF4LLMLoader` or `PyMuPDF4LLMParser`.
To silence PyMuPDF messages across your app, use `pymupdf.set_messages`.

```python
loader = PyMuPDF4LLMLoader("test.pdf", use_ocr=False)
```

### Page numbers and footers

Footers, such as page numbers, are included in the page text by default. To leave them out, pass `footer=False`. This works only with layout on (the default); with `use_layout=False`, PyMuPDF ignores the option and prints a warning.

```python
loader = PyMuPDF4LLMLoader("test.pdf", footer=False)
```

### Options that need `use_layout=False`

Some PyMuPDF4LLM options, such as `margins`, `table_strategy`, and `graphics_limit`, work only with `use_layout=False`. With layout on (the default), they have no effect, and a warning names the ignored options.

```python
loader = PyMuPDF4LLMLoader("test.pdf", use_layout=False, margins=50)
```

### Options you can't pass

The loader and parser set these PyMuPDF4LLM options themselves, so passing one raises a `ValueError`: `pages`, `page_chunks`, `write_images`, `embed_images`, `image_path`, `filename`, `extract_words`, and `show_progress`. With `extract_images=True`, this also applies to `ignore_images` and `ignore_graphics`.

## Development

Open the workspace in the devcontainer, then install dependencies manually:

```bash
uv sync --group dev --group test --group lint --group typing
```

Install lightweight pre-commit hooks for formatting and hygiene checks:

```bash
uv run pre-commit install
```

Common commands are available as Cursor/VS Code tasks:

- `uv sync`
- `test`
- `coverage`
- `lint`
- `format`
- `typecheck`
- `jupyter`

JupyterLab is configured as a foreground task on port `8888`. It does not start automatically when the container starts.

Run checks locally:

```bash
uv run --group test python -m pytest
uv run pytest --cov=src/langchain_pymupdf4llm --cov-report=term-missing --cov-fail-under=90
uv run black --check .
uv run ruff check .
uv run mypy .
uv run pre-commit run --all-files
```

The default pytest run disables sockets and skips tests marked `network`. To run
network tests explicitly:

```bash
uv run --group test python -m pytest --force-enable-socket -m network
```

Docker tests start a real MinIO container and need Docker. To run them:

```bash
uv run --group test python -m pytest -m docker
```

## Releasing

1. Set the new `version` in `pyproject.toml` and merge it to `main`.
2. Create a GitHub release with a tag that matches that version exactly (for example `2.2.0`), and write the release notes.
3. Publishing the release runs the Release workflow. It checks that the tag matches the version, builds the package, and uploads it to PyPI after a maintainer approves the `pypi` environment.

## Creating Test Documents

To recreate the example PDF documents from LaTeX:

```bash
./tests/examples/build_pdfs.sh
```

The script rebuilds every `.tex` file in `tests/examples` with fixed dates, so rebuilding gives identical files. It uses `pdflatex` when it is installed (as in the devcontainer) and otherwise runs it in Docker. CI uses the committed PDFs and does not need LaTeX.

## Jupyter Notebooks

Start JupyterLab from the devcontainer:

```bash
uv run jupyter lab --ip 0.0.0.0 --port 8888 --no-browser
```

## Licensing

This package depends directly on `pymupdf` (which includes `pymupdf4llm`), published
by [Artifex](https://artifex.com?utm_source=github&utm_medium=referral&utm_campaign=pymupdf_github&utm_content=footer&utm_term=website) under AGPL/commercial terms. Because this integration wraps that stack directly, this repository is distributed under `AGPL-3.0-only`.

PyMuPDF4LLM and PyMuPDF are maintained by [Artifex Software, Inc.](https://artifex.com?utm_source=github&utm_medium=referral&utm_campaign=pymupdf_github&utm_content=footer&utm_term=website)

- **Open source** — [GNU AGPL v3](https://www.gnu.org/licenses/agpl-3.0.html). Free for open-source projects.
- **Commercial** — separate commercial licences available from [Artifex](https://artifex.com/licensing?utm_source=github&utm_medium=referral&utm_campaign=pymupdf_github&utm_content=footer&utm_term=licensing) for proprietary applications.

---

## Contributing

Contributions are welcome. Please open an issue before submitting large pull requests.

- [Issue tracker](https://github.com/pymupdf/langchain-pymupdf4llm/issues)
- [Discord community](https://artifex.com/discord/artifex?utm_source=github&utm_medium=referral&utm_campaign=pymupdf_github&utm_content=footer&utm_term=discord)

## ⭐ Support this project

If you find this useful, please consider giving it a star — it helps others discover it!

[![Star on GitHub](https://img.shields.io/github/stars/pymupdf/langchain-pymupdf4llm.svg?style=for-the-badge&label=Star&logo=github)](https://github.com/pymupdf/langchain-pymupdf4llm/)
