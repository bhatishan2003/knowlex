"""
Bulk arXiv Paper Ingestion Service.

Queries the public arXiv API for research papers (e.g. cs.CL, cs.LG, cs.AI,
or keyword queries like 'large language models'), downloads their PDFs,
and feeds them through the standard ingestion + Qdrant indexing pipeline.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from io import BytesIO

import httpx
from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.schemas.paper import BatchUploadResponse, UploadResult
from app.services.paper_service import upload_and_ingest_paper
from app.utils.file_utils import sanitize_filename

logger = get_logger("services.arxiv_service")

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


async def fetch_and_ingest_arxiv(
    query: str,
    max_results: int,
    db: AsyncSession,
) -> BatchUploadResponse:
    """Search arXiv, download matching PDFs, and ingest them into Knowlex."""
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }

    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        resp = await client.get(ARXIV_API_URL, params=params)
        resp.raise_for_status()

        entries = _parse_arxiv_feed(resp.text)
        logger.info("arXiv query %r returned %d entries", query, len(entries))

        results: list[UploadResult] = []
        successful = 0
        failed = 0
        duplicates = 0

        for entry in entries:
            pdf_url = entry["pdf_url"]
            title = entry["title"]
            arxiv_id = entry["arxiv_id"]
            if not pdf_url:
                results.append(
                    UploadResult(
                        paper_id="",
                        title=title,
                        status="failed",
                        message=f"No PDF URL found for arXiv:{arxiv_id}",
                    )
                )
                failed += 1
                continue

            try:
                pdf_resp = await client.get(pdf_url)
                pdf_resp.raise_for_status()
                filename = sanitize_filename(f"{arxiv_id}_{title[:50]}.pdf")
                upload_file = UploadFile(
                    file=BytesIO(pdf_resp.content),
                    filename=filename,
                    headers={"content-type": "application/pdf"},
                )
                res = await upload_and_ingest_paper(upload_file, db)
            except Exception as e:
                logger.warning("Failed to ingest arXiv:%s: %s", arxiv_id, e)
                res = UploadResult(
                    paper_id="",
                    title=title,
                    status="failed",
                    message=f"Download/ingest failed: {e}",
                )

            results.append(res)
            if res.status == "parsed":
                successful += 1
            elif res.status == "duplicate":
                duplicates += 1
            else:
                failed += 1

    return BatchUploadResponse(
        total=len(results),
        successful=successful,
        failed=failed,
        duplicates=duplicates,
        results=results,
    )


def _parse_arxiv_feed(xml_text: str) -> list[dict]:
    """Extract arxiv_id, title, and pdf_url from an arXiv Atom XML response."""
    root = ET.fromstring(xml_text)
    entries: list[dict] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        id_url = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        arxiv_id = id_url.rsplit("/", 1)[-1]
        title = " ".join(
            (entry.findtext("atom:title", default="untitled", namespaces=ATOM_NS) or "").split()
        )
        pdf_url = ""
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", "")
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        entries.append({"arxiv_id": arxiv_id, "title": title, "pdf_url": pdf_url})

    return entries
