# Versioning

**In short:** our version follows the PyMuPDF version we build and test against. A 4th number is for our own releases. We depend on a range of PyMuPDF versions, never one exact version.

## The version number: `A.B.C.N`

- `A.B.C` is the PyMuPDF version this release is built and tested against. It's also the minimum PyMuPDF version it needs. PyMuPDF `2.2` is written `2.2.0`.
- `N` counts our own releases on top of that PyMuPDF version (fixes, small features). The first release leaves it out.

| Our version | Meaning |
|---|---|
| `2.2.0` | first release for PyMuPDF 2.2 |
| `2.2.0.1` | our first fix on top of it |
| `2.4.0` | now needs PyMuPDF 2.4 or newer |

## The dependency

We require `pymupdf>=A.B.C,<next major`. For example, `2.2.0` requires `pymupdf>=2.2,<3`.

- **No exact pin.** Users can upgrade PyMuPDF within the same major version without waiting for us.
- **Capped at the next major version.** Breaking changes usually come with a major version, as they did in 2.0.

## When we release

- **We need a newer PyMuPDF** (a new feature or fix): raise the minimum, and release with the matching `A.B.C`.
- **Our own fix or feature:** bump `N`.
- **The weekly CI run against the newest dependencies fails:** fix it, then release as above.
- **A new PyMuPDF version on its own** doesn't need a release from us, as long as CI stays green.
- **A new PyMuPDF major version** (e.g. 3.0): test it, update the cap and release. CI won't catch this automatically because of the cap, so we watch PyMuPDF releases.

## Our own breaking changes

The version number can't signal them. We avoid them where we can. When one is needed, we warn first, with a deprecation warning in at least one release, and list it in the release notes.

## Why

- It matches the numbering used across the PyMuPDF family, so users see which PyMuPDF a release is for.
- It avoids exact pins. An exact pin caused [#21](https://github.com/pymupdf/langchain-pymupdf4llm/issues/21): users on a newer PyMuPDF couldn't install us.
- Background: `pymupdf4llm` started with its own numbering and a minimum-version dependency. In 1.27.2.1 it switched to matching numbers with exact pins, and in 2.0 it merged into `pymupdf`.

## History

- Up to 0.5.0: our own numbering.
- 1.27.2 and 1.28.0: PyMuPDF's numbering with an exact pin.
- From 2.2.0: this scheme.
