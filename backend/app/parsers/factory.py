"""
Parser factory — returns the appropriate parser based on configuration.
"""

from app.core.config import get_settings
from app.core.logging import get_logger
from app.parsers.base import BaseParser

logger = get_logger("parsers.factory")


def get_primary_parser() -> BaseParser:
    """Return the primary parser (Docling by default)."""
    settings = get_settings()
    return _create_parser(settings.PRIMARY_PARSER)


def get_fallback_parser() -> BaseParser:
    """Return the fallback parser (PyMuPDF by default)."""
    settings = get_settings()
    return _create_parser(settings.FALLBACK_PARSER)


def _create_parser(name: str) -> BaseParser:
    """Instantiate a parser by name."""
    if name == "docling":
        from app.parsers.docling_parser import DoclingParser

        return DoclingParser()
    elif name == "pymupdf":
        from app.parsers.pymupdf_parser import PyMuPDFParser

        return PyMuPDFParser()
    else:
        raise ValueError(f"Unknown parser: {name!r}. Choose 'docling' or 'pymupdf'.")
