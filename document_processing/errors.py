"""Exception for documents that cannot be accepted or read."""
from __future__ import annotations


class DocumentError(Exception):
    """Raised with a user-friendly message when a document is rejected."""
