"""
Utility helpers for file handling, hashing, and ID generation.
"""

import hashlib
import uuid
from pathlib import Path

from app.core.logging import get_logger

logger = get_logger("utils.file_utils")

ALLOWED_EXTENSIONS = {".pdf"}
ALLOWED_CONTENT_TYPES = {"application/pdf"}


def generate_paper_id() -> str:
    """Generate a unique paper ID using a UUID4 prefix."""
    short = uuid.uuid4().hex[:12]
    return f"paper_{short}"


def compute_file_hash(file_path: Path, algorithm: str = "sha256") -> str:
    """
    Compute the hash of a file for duplicate detection.
    Reads in 64 KB chunks to handle large files efficiently.
    """
    h = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_bytes_hash(data: bytes, algorithm: str = "sha256") -> str:
    """Compute hash directly from bytes (for in-memory duplicate check)."""
    return hashlib.new(algorithm, data).hexdigest()


def validate_pdf(file_name: str, content_type: str | None = None) -> tuple[bool, str]:
    """
    Validate that the uploaded file is a PDF.

    Returns:
        (is_valid, error_message)
    """
    suffix = Path(file_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return False, f"Invalid file extension '{suffix}'. Only .pdf files are accepted."

    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        return False, f"Invalid content type '{content_type}'. Expected application/pdf."

    return True, ""


def validate_pdf_header(data: bytes) -> tuple[bool, str]:
    """Check if binary data starts with the PDF magic bytes."""
    if not data[:5] == b"%PDF-":
        return False, "File does not appear to be a valid PDF (missing %PDF- header)."
    return True, ""


def sanitize_filename(name: str) -> str:
    """Sanitize a filename, keeping only safe characters."""
    # Keep alphanumeric, hyphens, underscores, periods
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    return safe.strip("_")
