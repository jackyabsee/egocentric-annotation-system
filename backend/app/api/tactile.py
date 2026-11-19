"""Read-only FastAPI router exposing synchronized 2x11 tactile glove streams for clips."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.repository.database import getDatabaseSession
from app.repository.storage import ClipRepository, TactileRepository
from app.schema.tactile import TactileStreamRecord
from app.service.tactile import TactileSignalService

router = APIRouter(prefix="/api/tactile", tags=["tactile"])


def getTactileService(
    session: Session = Depends(getDatabaseSession),
) -> TactileSignalService:
    """Wire ClipRepository and TactileRepository into TactileSignalService."""
    return TactileSignalService(
        clipRepository=ClipRepository(session),
        tactileRepository=TactileRepository(session),
    )


@router.get(
    "/{clipId}",
    response_model=TactileStreamRecord,
    response_model_by_alias=True,
)
def getClipTactileStreamEndpoint(
    clipId: str,
    maxSamples: int = Query(default=600, ge=20, le=5000, alias="max_samples"),
    service: TactileSignalService = Depends(getTactileService),
) -> TactileStreamRecord:
    """Retrieve the synchronized raw + artifact-filtered 2x11 tactile stream for one clip."""
    stream = service.getStreamForClip(clipId=clipId, maxSamples=maxSamples)
    if stream is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No synchronized 2x11 tactile stream found for clip '{clipId}'. "
                "Ingest a hardware log or synthesize a glove stream via backend/cli/tactile.py."
            ),
        )
    return stream
