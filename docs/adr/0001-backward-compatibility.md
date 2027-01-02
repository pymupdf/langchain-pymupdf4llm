# 1. Keep backward compatibility

- **Status:** accepted
- **Date:** 2027-01-02

## Context

People use this package in real projects. A change that looks like a cleanup to us can break their code.

## Decision

**Code that works with the current release must keep working with the next one.**

- Don't rename, remove or change the meaning of anything users can see: classes, arguments, public attributes, metadata keys and values, and error types.
- Keep the duplicate metadata keys: `source` and `file_path`, `creationdate` and `creationDate`, `moddate` and `modDate`. They look redundant, but users may rely on either one, and other LangChain loaders have them too.
- Fixing a wrong result is allowed, even if the output changes. List the change in the release notes.
- If a breaking change can't be avoided, a maintainer must agree first. Then follow [Our own breaking changes](../versioning.md#our-own-breaking-changes).

## Consequences

- Users can upgrade safely.
- We keep some code that looks untidy.
- Before a cleanup, compare the output with the current release.
