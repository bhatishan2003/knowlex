"""
API v1 Router — Phase 5: Research Intelligence Endpoints.

5.1 Individual Paper Analyzer (/analyze/{paper_id}, /analyze-all)
5.2 Multi-Paper Comparison (/compare)
5.3 Mathematical Explainer (/math-explain)
5.4 Architecture Visualizer (/architecture/{paper_id})
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.schemas.intelligence import (
    ArchitectureDiagramResponse,
    ComparePapersRequest,
    ComparisonResponse,
    MathExplainRequest,
    MathExplainResponse,
    PaperAnalysisResponse,
)
from app.services import intelligence_service

router = APIRouter(prefix="/intelligence", tags=["Research Intelligence"])


@router.post(
    "/analyze/{paper_id}",
    response_model=PaperAnalysisResponse,
    summary="Analyze a paper across 12 structured dimensions",
)
async def analyze_paper(
    paper_id: str,
    force: bool = Query(False, description="Re-run analysis even if cached"),
    db: AsyncSession = Depends(get_db),
) -> PaperAnalysisResponse:
    res = await intelligence_service.analyze_paper(paper_id, db, force=force)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' not found.",
        )
    return res


@router.post(
    "/analyze-all",
    response_model=list[PaperAnalysisResponse],
    summary="Analyze all parsed papers",
)
async def analyze_all_papers(
    force: bool = Query(False, description="Re-run analysis even if cached"),
    db: AsyncSession = Depends(get_db),
) -> list[PaperAnalysisResponse]:
    return await intelligence_service.analyze_all_papers(db, force=force)


@router.post(
    "/compare",
    response_model=ComparisonResponse,
    summary="Compare 2+ papers across architectures, datasets, metrics, and results",
)
async def compare_papers(
    payload: ComparePapersRequest,
    db: AsyncSession = Depends(get_db),
) -> ComparisonResponse:
    return await intelligence_service.compare_papers(
        paper_ids=payload.paper_ids,
        db=db,
        focus=payload.focus,
    )


@router.post(
    "/math-explain",
    response_model=MathExplainResponse,
    summary="Extract and explain mathematical equations from a paper",
)
async def explain_math(
    payload: MathExplainRequest,
    db: AsyncSession = Depends(get_db),
) -> MathExplainResponse:
    res = await intelligence_service.explain_math(
        paper_id=payload.paper_id,
        db=db,
        formula=payload.formula,
        focus=payload.focus,
    )
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{payload.paper_id}' not found.",
        )
    return res


@router.get(
    "/architecture/{paper_id}",
    response_model=ArchitectureDiagramResponse,
    summary="Generate a Mermaid architecture diagram for a paper",
)
async def visualize_architecture(
    paper_id: str,
    db: AsyncSession = Depends(get_db),
) -> ArchitectureDiagramResponse:
    res = await intelligence_service.visualize_architecture(paper_id, db)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' not found.",
        )
    return res
