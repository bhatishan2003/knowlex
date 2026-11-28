"""
Test configuration and fixtures.
"""

import asyncio
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Set test environment before importing app modules
os.environ["DATABASE_URL"] = "postgresql+asyncpg://knowlex:knowlex_dev_pass@localhost:5432/knowlex_test"
os.environ["DATABASE_URL_SYNC"] = "postgresql://knowlex:knowlex_dev_pass@localhost:5432/knowlex_test"
os.environ["UPLOAD_DIR"] = "/tmp/knowlex_test/raw"
os.environ["PROCESSED_DIR"] = "/tmp/knowlex_test/processed"


@pytest.fixture(scope="session")
def event_loop():
    """Create a session-scoped event loop."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_pdf_path(tmp_path: Path) -> Path:
    """Create a minimal valid PDF for testing."""
    pdf_content = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj

2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj

3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>
endobj

4 0 obj
<< /Length 44 >>
stream
BT /F1 12 Tf 72 720 Td (Test Paper Title) Tj ET
endstream
endobj

5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj

xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000266 00000 n 
0000000360 00000 n 

trailer
<< /Size 6 /Root 1 0 R >>
startxref
441
%%EOF"""

    pdf_path = tmp_path / "test_paper.pdf"
    pdf_path.write_bytes(pdf_content)
    return pdf_path


@pytest.fixture
def non_pdf_file(tmp_path: Path) -> Path:
    """Create a non-PDF file for testing validation."""
    txt_path = tmp_path / "not_a_pdf.txt"
    txt_path.write_text("This is not a PDF file.")
    return txt_path
