"""
Unit tests for file utility functions.
"""

from pathlib import Path

from app.utils.file_utils import (
    compute_bytes_hash,
    compute_file_hash,
    generate_paper_id,
    sanitize_filename,
    validate_pdf,
    validate_pdf_header,
)


class TestGeneratePaperId:
    def test_format(self):
        pid = generate_paper_id()
        assert pid.startswith("paper_")
        assert len(pid) == 18  # "paper_" + 12 hex chars

    def test_uniqueness(self):
        ids = {generate_paper_id() for _ in range(100)}
        assert len(ids) == 100


class TestComputeHash:
    def test_bytes_hash_deterministic(self):
        data = b"hello world"
        h1 = compute_bytes_hash(data)
        h2 = compute_bytes_hash(data)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex length

    def test_different_data_different_hash(self):
        h1 = compute_bytes_hash(b"file_a")
        h2 = compute_bytes_hash(b"file_b")
        assert h1 != h2

    def test_file_hash(self, sample_pdf_path: Path):
        h = compute_file_hash(sample_pdf_path)
        assert len(h) == 64


class TestValidatePdf:
    def test_valid_pdf(self):
        is_valid, msg = validate_pdf("paper.pdf", "application/pdf")
        assert is_valid
        assert msg == ""

    def test_invalid_extension(self):
        is_valid, msg = validate_pdf("paper.docx", "application/pdf")
        assert not is_valid
        assert "Invalid file extension" in msg

    def test_invalid_content_type(self):
        is_valid, msg = validate_pdf("paper.pdf", "text/plain")
        assert not is_valid
        assert "Invalid content type" in msg

    def test_no_content_type(self):
        is_valid, msg = validate_pdf("paper.pdf")
        assert is_valid


class TestValidatePdfHeader:
    def test_valid_header(self):
        is_valid, msg = validate_pdf_header(b"%PDF-1.4 some content")
        assert is_valid

    def test_invalid_header(self):
        is_valid, msg = validate_pdf_header(b"This is not a PDF")
        assert not is_valid
        assert "missing %PDF-" in msg


class TestSanitizeFilename:
    def test_normal_filename(self):
        assert sanitize_filename("paper.pdf") == "paper.pdf"

    def test_special_chars(self):
        result = sanitize_filename("my paper (2024) [v2].pdf")
        assert "(" not in result
        assert " " not in result

    def test_empty_after_sanitize(self):
        result = sanitize_filename("!!!.pdf")
        assert result.endswith(".pdf")
