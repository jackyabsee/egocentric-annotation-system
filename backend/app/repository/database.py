"""Database engine and session factory configuration."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.model.entities import Base

DATABASE_URL_ENV_KEY = "ANNOTATION_DATABASE_URL"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def resolveDatabaseUrl() -> str:
    """Resolve database connection string from environment or local SQLite default."""
    configuredUrl = os.getenv(DATABASE_URL_ENV_KEY)
    if configuredUrl:
        return configuredUrl
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    sqlitePath = (DEFAULT_DATA_DIR / "annotations.sqlite3").as_posix()
    return f"sqlite:///{sqlitePath}"


def buildEngine(databaseUrl: str | None = None) -> Engine:
    """Create a SQLAlchemy engine and ensure schema tables exist."""
    effectiveUrl = databaseUrl or resolveDatabaseUrl()
    connectArgs = {"check_same_thread": False} if effectiveUrl.startswith("sqlite") else {}
    engine = create_engine(effectiveUrl, connect_args=connectArgs, future=True)
    Base.metadata.create_all(bind=engine)
    return engine


DEFAULT_ENGINE = buildEngine()
SessionLocal = sessionmaker(bind=DEFAULT_ENGINE, autoflush=False, autocommit=False, future=True)


def getDatabaseSession() -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session for FastAPI dependency injection."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
