# 1. Keep backward compatibility

Accepted, 2027-01-02

**Code that works with the current release must keep working with the next one.** Users depend on it.

- Don't rename, remove or change anything users can see: classes, arguments, attributes, metadata and error types.
- Keep the duplicate metadata keys, such as `source` and `file_path`. Users may rely on either one.
- Fixing a wrong result is fine. List it in the release notes.
- If a breaking change is unavoidable, ask a maintainer first, then follow [versioning](../versioning.md#our-own-breaking-changes).
