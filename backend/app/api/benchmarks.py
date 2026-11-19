"""Read-only FastAPI router exposing quantitative benchmark suites and live clip metrics."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.repository.database import getDatabaseSession
from app.repository.storage import BenchmarkRepository, ClipRepository
from app.schema.benchmarks import (
    BenchmarkSuiteReport,
    LabelMatchMode,
    SceneGeneralizationReport,
)
from app.service.benchmark import BenchmarkEvaluationService

router = APIRouter(prefix="/api/benchmarks", tags=["benchmarks"])


def getBenchmarkService(
    session: Session = Depends(getDatabaseSession),
) -> BenchmarkEvaluationService:
    """Wire ClipRepository and BenchmarkRepository into BenchmarkEvaluationService."""
    return BenchmarkEvaluationService(
        clipRepository=ClipRepository(session),
        benchmarkRepository=BenchmarkRepository(session),
    )


@router.get("", response_model=list[BenchmarkSuiteReport], response_model_by_alias=True)
def listBenchmarkSuitesEndpoint(
    service: BenchmarkEvaluationService = Depends(getBenchmarkService),
) -> list[BenchmarkSuiteReport]:
    """List all CLI-persisted BenchmarkSuiteReport records."""
    return service.listSavedSuites()


@router.get(
    "/live/{clipId}",
    response_model=BenchmarkSuiteReport,
    response_model_by_alias=True,
)
def evaluateLiveClipBenchmarkEndpoint(
    clipId: str,
    referenceRunId: str | None = Query(default=None, alias="reference_run_id"),
    matchMode: LabelMatchMode = Query(default="verb_or_token", alias="match_mode"),
    service: BenchmarkEvaluationService = Depends(getBenchmarkService),
) -> BenchmarkSuiteReport:
    """Compute live quantitative segmentation metrics across all runs stored on one clip."""
    try:
        return service.evaluateClipRunsLive(
            clipId=clipId,
            referenceRunId=referenceRunId,
            matchMode=matchMode,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/scene-generalization/{clipId}",
    response_model=SceneGeneralizationReport,
    response_model_by_alias=True,
)
def evaluateSceneGeneralizationEndpoint(
    clipId: str,
    referenceRunId: str | None = Query(default=None, alias="reference_run_id"),
    matchMode: LabelMatchMode = Query(default="verb_or_token", alias="match_mode"),
    service: BenchmarkEvaluationService = Depends(getBenchmarkService),
) -> SceneGeneralizationReport:
    """Validate in-the-wild cross-scene robustness across unstructured scenarios on one clip."""
    try:
        return service.evaluateSceneGeneralization(
            clipId=clipId,
            referenceRunId=referenceRunId,
            matchMode=matchMode,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{suiteId}",
    response_model=BenchmarkSuiteReport,
    response_model_by_alias=True,
)
def getBenchmarkSuiteDetailEndpoint(
    suiteId: str,
    service: BenchmarkEvaluationService = Depends(getBenchmarkService),
) -> BenchmarkSuiteReport:
    """Retrieve one persisted BenchmarkSuiteReport by ID."""
    try:
        return service.getSuiteOrRaise(suiteId)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{suiteId}/export/csv")
def exportBenchmarkSuiteCsvEndpoint(
    suiteId: str,
    service: BenchmarkEvaluationService = Depends(getBenchmarkService),
) -> Response:
    """Download a persisted benchmark suite report as a flat CSV table."""
    try:
        report = service.getSuiteOrRaise(suiteId)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    csvText = service.formatSuiteAsCsv(report)
    return Response(
        content=csvText,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{suiteId}_benchmark.csv"'
        },
    )
