"""
SQLAlchemy async database setup.

Provides the declarative base, async engine, and session factory.
"""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from miserver.core.config import settings


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    pass


# Create async engine
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
    # 056 D38 (FR-056.60, found by T-CAP-1): with DEBUG on, `echo` logs every statement WITH its bound parameters, so
    # stored user text (steered-text captures, probe transcripts, decoded probe contexts) reached the logs. The SQL
    # still logs; its parameters never do.
    hide_parameters=True,
    pool_pre_ping=True,
    pool_size=20,
    max_overflow=30,
)

# Session factory
async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Dependency for FastAPI routes.

    Yields an async session and ensures cleanup after request.

    Usage:
        @router.get("/items")
        async def get_items(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with async_session_factory() as session:
        try:
            yield session
        finally:
            await session.close()
