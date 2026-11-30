"""
API v1 Router — Phase 6: Literature Review & Research Discovery Endpoints.

6.1 Literature Review Generator (/literature-review)
6.2 Research Timeline (/timeline)
6.3 Trend Analysis (/trends)
6.4 Research Gap Identification (/gaps)
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.schemas.intelligence import (
    GapAnalysisRequest,
    GapAnalysisResponse,
    LitReviewRequest,
    LitReviewResponse,
    TimelineResponse,
    TrendAnalysisResponse,
)
from app.services import discovery_service

router = APIRouter(prefix="/discovery", tags=["Literature & Discovery"])


@router.post(
    "/literature-review",
    response_model=LitReviewResponse,
    summary="Generate a structured 7-section literature review with citations",
)
async def generate_literature_review(
    payload: LitReviewRequest,
    db: AsyncSession = Depends(get_db),
) -> LitReviewResponse:
    return await discovery_service.generate_literature_review(
        topic=payload.topic,
        db=db,
        paper_ids=payload.paper_ids,
        top_k=payload.top_k,
    )


@router.get(
    "/timeline",
    response_model=TimelineResponse,
    summary="Get chronological research timeline",
)
async def get_timeline(
    year_min: int | None = Query(None),
    year_max: int | None = Query(None),
    topic: str | None = Query(None),
    db: AsyncSession = Depends(get_db),
) -> TimelineResponse:
    return await discovery_service.get_research_timeline(
        db=db,
        year_min=year_min,
        year_max=year_max,
        topic=topic,
    )


@router.get(
    "/trends",
    response_model=TrendAnalysisResponse,
    summary="Analyze trends in architectures, datasets, metrics, and limitations",
)
async def get_trends(
    year_min: int | None = Query(None),
    year_max: int | None = Query(None),
    db: AsyncSession = Depends(get_db),
) -> TrendAnalysisResponse:
    return await discovery_service.analyze_trends(
        db=db,
        year_min=year_min,
        year_max=year_max,
    )


@router.post(
    "/gaps",
    response_model=GapAnalysisResponse,
    summary="Identify recurring limitations and underexplored research gaps",
)
async def identify_gaps(
    payload: GapAnalysisRequest,
    db: AsyncSession = Depends(get_db),
) -> GapAnalysisResponse:
    return await discovery_service.identify_research_gaps(
        db=db,
        topic=payload.topic,
        paper_ids=payload.paper_ids,
    )
