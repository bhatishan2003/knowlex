"""
Knowlex — FastAPI Application Entry Point.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.agents import router as agents_router
from app.api.v1.discovery import router as discovery_router
from app.api.v1.intelligence import router as intelligence_router
from app.api.v1.papers import router as papers_router
from app.api.v1.rag import router as rag_router
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.db.session import close_db, init_db

settings = get_settings()
logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle events."""
    setup_logging(settings.LOG_LEVEL)
    logger.info("Starting Knowlex — %s", settings.APP_NAME)

    # Create database tables
    await init_db()
    logger.info("Database initialised.")

    yield

    # Cleanup
    await close_db()
    logger.info("Knowlex shut down.")


app = FastAPI(
    title="Knowlex API",
    description=(
        "An intelligent AI-powered research assistant. "
        "This API handles research paper ingestion, parsing, and metadata management."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routers
app.include_router(papers_router, prefix=settings.API_V1_PREFIX)
app.include_router(rag_router, prefix=settings.API_V1_PREFIX)
app.include_router(intelligence_router, prefix=settings.API_V1_PREFIX)
app.include_router(discovery_router, prefix=settings.API_V1_PREFIX)
app.include_router(agents_router, prefix=settings.API_V1_PREFIX)


@app.get("/", tags=["Health"])
async def root():
    """Root health check endpoint."""
    return {
        "app": settings.APP_NAME,
        "version": "0.1.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Detailed health check."""
    return {
        "status": "healthy",
        "database": "connected",
        "primary_parser": settings.PRIMARY_PARSER,
        "fallback_parser": settings.FALLBACK_PARSER,
    }
