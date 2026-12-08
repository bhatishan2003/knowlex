"""
Database session and engine configuration.
"""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings

settings = get_settings()

# Async engine for FastAPI operations
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
)

# Session factory
async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


async def get_db() -> AsyncSession:
    """Dependency that yields a database session."""
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Create all database tables and apply lightweight additive column migrations."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # Ensure analysis columns exist on pre-existing PostgreSQL tables
        await conn.execute(text("ALTER TABLE papers ADD COLUMN IF NOT EXISTS analysis JSONB"))
        await conn.execute(
            text("ALTER TABLE papers ADD COLUMN IF NOT EXISTS analysis_updated_at TIMESTAMPTZ")
        )


async def close_db() -> None:
    """Dispose of the database engine."""
    await engine.dispose()
