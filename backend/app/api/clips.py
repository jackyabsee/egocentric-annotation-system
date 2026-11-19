"""FastAPI router for clip visualization, side-by-side runs, HITL review, and export."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.repository.database import getDatabaseSession
from app.repository.storage import ClipRepository
from app.schema.annotations import (
    AnnotationRunPayload,
    ClipRecord,
    SegmentEditRequest,
)
from app.service.clips import ClipManagementService

router = APIRouter(prefix="/api/clips", tags=["clips"])


def getClipService(
    session: Session = Depends(getDatabaseSession),
) -> ClipManagementService:
    """Wire ClipRepository into ClipManagementService without exposing DB to endpoints."""
    repository = ClipRepository(session)
    return ClipManagementService(repository)


@router.get("", response_model=list[ClipRecord], response_model_by_alias=True)
def listAllClipsEndpoint(
    service: ClipManagementService = Depends(getClipService),
) -> list[ClipRecord]:
    """List all ingested video clips and their side-by-side annotation runs."""
    return service.listClips()


@router.get("/{clipId}", response_model=ClipRecord, response_model_by_alias=True)
def getClipDetailEndpoint(
    clipId: str,
    service: ClipManagementService = Depends(getClipService),
) -> ClipRecord:
    """Fetch container diagnostics, evidence frames, contact sheets, and runs for one clip."""
    try:
        return service.getClipOrRaise(clipId)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{clipId}/video")
def streamLocalClipVideoEndpoint(
    clipId: str,
    service: ClipManagementService = Depends(getClipService),
) -> FileResponse:
    """Stream a local MP4 container with HTTP byte-range support for HTML5 video seeking."""
    try:
        localPath = service.resolveLocalVideoPath(clipId)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return FileResponse(path=str(localPath), media_type="video/mp4")


@router.post(
    "/{clipId}/runs",
    response_model=AnnotationRunPayload,
    response_model_by_alias=True,
    status_code=status.HTTP_201_CREATED,
)
def saveManualOrImportedRunEndpoint(
    clipId: str,
    runPayload: AnnotationRunPayload,
    service: ClipManagementService = Depends(getClipService),
) -> AnnotationRunPayload:
    """Register or update a manual HITL or imported annotation run under a clip."""
    try:
        return service.registerRun(clipId=clipId, runPayload=runPayload)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{clipId}/runs/{runId}/segments/{segmentId}",
    response_model=AnnotationRunPayload,
    response_model_by_alias=True,
)
def editSegmentEndpoint(
    clipId: str,
    runId: str,
    segmentId: str,
    editRequest: SegmentEditRequest,
    service: ClipManagementService = Depends(getClipService),
) -> AnnotationRunPayload:
    """Apply a HITL segment edit with coupled subtask-boundary validation."""
    try:
        return service.editRunSegment(
            clipId=clipId,
            runId=runId,
            segmentId=segmentId,
            editRequest=editRequest,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.post(
    "/{clipId}/runs/{runId}/ground-truth",
    response_model=AnnotationRunPayload,
    response_model_by_alias=True,
)
def markGroundTruthEndpoint(
    clipId: str,
    runId: str,
    service: ClipManagementService = Depends(getClipService),
) -> AnnotationRunPayload:
    """Promote one annotation run to serve as the clip's Ground Truth reference."""
    try:
        return service.promoteGroundTruth(clipId=clipId, runId=runId)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{clipId}/runs/{runId}/export/json")
def exportRunJsonEndpoint(
    clipId: str,
    runId: str,
    service: ClipManagementService = Depends(getClipService),
) -> dict[str, object]:
    """Export one annotation run as an ego-atlas v0.3.0 JSON clip object."""
    try:
        return service.exportRunAsEgoAtlasClip(clipId=clipId, runId=runId)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{clipId}/runs/{runId}/export/csv")
def exportRunCsvEndpoint(
    clipId: str,
    runId: str,
    service: ClipManagementService = Depends(getClipService),
) -> Response:
    """Export one annotation run as a 10-column ego-atlas CSV attachment."""
    try:
        csvText = service.exportRunAsCsv(clipId=clipId, runId=runId)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return Response(
        content=csvText,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{clipId}_{runId}_annotations.csv"'
        },
    )
