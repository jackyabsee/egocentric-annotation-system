"""Repository layer encapsulating all relational persistence for clips and runs."""

from __future__ import annotations

import json
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.model.entities import (
    AnnotationRunModel,
    BenchmarkSuiteModel,
    ClipModel,
    TactileStreamModel,
)
from app.schema.annotations import (
    AnnotationRunPayload,
    ClipCreditMeta,
    ClipRecord,
    ContactSheetItem,
    SampledFrameMeta,
    SamplingSummary,
)
from app.schema.benchmarks import BenchmarkSuiteReport
from app.schema.tactile import TactileStreamRecord


class ClipRepository:
    """Data-access object isolating SQLAlchemy queries from upper layers."""

    def __init__(self, session: Session) -> None:
        """Initialize repository with an active database session."""
        self.session = session

    def upsertClip(self, clip: ClipRecord) -> ClipRecord:
        """Insert or update container metadata and cached visual assets for a clip."""
        existing = self.session.get(ClipModel, clip.clipId)
        creditJson = json.dumps(clip.credit.model_dump(by_alias=True))
        samplingJson = json.dumps(clip.sampling.model_dump(by_alias=True))
        framesJson = json.dumps([f.model_dump(by_alias=True) for f in clip.sampledFrames])
        sheetsJson = json.dumps([s.model_dump(by_alias=True) for s in clip.contactSheets])

        if existing is None:
            entity = ClipModel(
                clipId=clip.clipId,
                title=clip.title,
                sourceUri=clip.sourceUri,
                sha256=clip.sha256,
                durationSeconds=clip.durationSeconds,
                width=clip.width,
                height=clip.height,
                fpsFraction=clip.fpsFraction,
                decodedFrameCount=clip.decodedFrameCount,
                audioStreamCount=clip.audioStreamCount,
                sourceStartPtsSeconds=clip.sourceStartPtsSeconds,
                playbackTimeOffsetSeconds=clip.playbackTimeOffsetSeconds,
                frameIntervalMinSeconds=clip.frameIntervalMinSeconds,
                frameIntervalMaxSeconds=clip.frameIntervalMaxSeconds,
                nonincreasingPtsCount=clip.nonincreasingPtsCount,
                creditJson=creditJson,
                samplingJson=samplingJson,
                sampledFramesJson=framesJson,
                contactSheetsJson=sheetsJson,
            )
            self.session.add(entity)
        else:
            existing.title = clip.title
            existing.sourceUri = clip.sourceUri
            existing.sha256 = clip.sha256
            existing.durationSeconds = clip.durationSeconds
            existing.width = clip.width
            existing.height = clip.height
            existing.fpsFraction = clip.fpsFraction
            existing.decodedFrameCount = clip.decodedFrameCount
            existing.audioStreamCount = clip.audioStreamCount
            existing.sourceStartPtsSeconds = clip.sourceStartPtsSeconds
            existing.playbackTimeOffsetSeconds = clip.playbackTimeOffsetSeconds
            existing.frameIntervalMinSeconds = clip.frameIntervalMinSeconds
            existing.frameIntervalMaxSeconds = clip.frameIntervalMaxSeconds
            existing.nonincreasingPtsCount = clip.nonincreasingPtsCount
            existing.creditJson = creditJson
            existing.samplingJson = samplingJson
            existing.sampledFramesJson = framesJson
            existing.contactSheetsJson = sheetsJson

        self.session.commit()
        fetched = self.getClipById(clip.clipId)
        if fetched is None:
            raise RuntimeError(f"Failed to reload persisted clip {clip.clipId}")
        return fetched

    def saveAnnotationRun(self, run: AnnotationRunPayload) -> AnnotationRunPayload:
        """Persist or overwrite a named annotation run side-by-side under its clip."""
        stmt = select(AnnotationRunModel).where(
            AnnotationRunModel.clipId == run.clipId,
            AnnotationRunModel.runName == run.runName,
        )
        existingByName = self.session.execute(stmt).scalar_one_or_none()
        existingById = self.session.get(AnnotationRunModel, run.runId)
        target = existingById or existingByName

        # NOTE: At most one run per clip may hold the ground-truth flag at any instant.
        if run.isGroundTruth:
            self._clearGroundTruthFlag(run.clipId)

        if target is not None and target.runId != run.runId:
            run = run.model_copy(update={"runId": target.runId})

        serialized = json.dumps(run.model_dump(by_alias=True))
        if target is None:
            entity = AnnotationRunModel(
                runId=run.runId,
                clipId=run.clipId,
                runName=run.runName,
                isGroundTruth=run.isGroundTruth,
                payloadJson=serialized,
                createdAt=run.createdAt,
            )
            self.session.add(entity)
        else:
            target.runName = run.runName
            target.isGroundTruth = run.isGroundTruth
            target.payloadJson = serialized
            target.createdAt = run.createdAt

        self.session.commit()
        return run

    def listAllClips(self) -> list[ClipRecord]:
        """Return all stored clips ordered by clip identifier with their runs."""
        stmt = select(ClipModel).order_by(ClipModel.clipId)
        entities = self.session.execute(stmt).scalars().all()
        return [self._toClipRecord(entity) for entity in entities]

    def getClipById(self, clipId: str) -> ClipRecord | None:
        """Fetch a single clip and all side-by-side annotation runs by clip ID."""
        entity = self.session.get(ClipModel, clipId)
        if entity is None:
            return None
        return self._toClipRecord(entity)

    def getAnnotationRun(self, clipId: str, runId: str) -> AnnotationRunPayload | None:
        """Fetch a specific annotation run belonging to a clip."""
        entity = self.session.get(AnnotationRunModel, runId)
        if entity is None or entity.clipId != clipId:
            return None
        return AnnotationRunPayload.model_validate(json.loads(entity.payloadJson))

    def markRunAsGroundTruth(self, clipId: str, runId: str) -> AnnotationRunPayload | None:
        """Promote one annotation run to be the sole ground-truth reference of its clip."""
        target = self.session.get(AnnotationRunModel, runId)
        if target is None or target.clipId != clipId:
            return None

        self._clearGroundTruthFlag(clipId)
        payload = AnnotationRunPayload.model_validate(json.loads(target.payloadJson))
        updatedPayload = payload.model_copy(update={"isGroundTruth": True})
        target.isGroundTruth = True
        target.payloadJson = json.dumps(updatedPayload.model_dump(by_alias=True))
        self.session.commit()
        return updatedPayload

    def _clearGroundTruthFlag(self, clipId: str) -> None:
        """Unset isGroundTruth across all existing runs of the given clip."""
        stmt = select(AnnotationRunModel).where(
            AnnotationRunModel.clipId == clipId,
            AnnotationRunModel.isGroundTruth.is_(True),
        )
        for row in self.session.execute(stmt).scalars().all():
            payload = AnnotationRunPayload.model_validate(json.loads(row.payloadJson))
            cleared = payload.model_copy(update={"isGroundTruth": False})
            row.isGroundTruth = False
            row.payloadJson = json.dumps(cleared.model_dump(by_alias=True))

    def _toClipRecord(self, entity: ClipModel) -> ClipRecord:
        """Deserialize ORM columns and child runs into a validated ClipRecord."""
        runs: list[AnnotationRunPayload] = []
        for runRow in entity.runs:
            runs.append(AnnotationRunPayload.model_validate(json.loads(runRow.payloadJson)))

        return ClipRecord(
            clipId=entity.clipId,
            title=entity.title,
            sourceUri=entity.sourceUri,
            sha256=entity.sha256,
            durationSeconds=entity.durationSeconds,
            width=entity.width,
            height=entity.height,
            fpsFraction=entity.fpsFraction,
            decodedFrameCount=entity.decodedFrameCount,
            audioStreamCount=entity.audioStreamCount,
            sourceStartPtsSeconds=entity.sourceStartPtsSeconds,
            playbackTimeOffsetSeconds=entity.playbackTimeOffsetSeconds,
            frameIntervalMinSeconds=entity.frameIntervalMinSeconds,
            frameIntervalMaxSeconds=entity.frameIntervalMaxSeconds,
            nonincreasingPtsCount=entity.nonincreasingPtsCount,
            credit=ClipCreditMeta.model_validate(json.loads(entity.creditJson)),
            sampling=SamplingSummary.model_validate(json.loads(entity.samplingJson)),
            sampledFrames=[
                SampledFrameMeta.model_validate(item)
                for item in json.loads(entity.sampledFramesJson)
            ],
            contactSheets=[
                ContactSheetItem.model_validate(item)
                for item in json.loads(entity.contactSheetsJson)
            ],
            runs=runs,
        )


class BenchmarkRepository:
    """Data-access object managing persisted BenchmarkSuiteReport records."""

    def __init__(self, session: Session) -> None:
        """Initialize repository with an active SQLAlchemy session."""
        self.session = session

    def saveSuiteReport(self, report: BenchmarkSuiteReport) -> BenchmarkSuiteReport:
        """Insert or overwrite a named benchmark suite report."""
        stmt = select(BenchmarkSuiteModel).where(
            BenchmarkSuiteModel.suiteName == report.suiteName
        )
        existingByName = self.session.execute(stmt).scalar_one_or_none()
        existingById = self.session.get(BenchmarkSuiteModel, report.suiteId)
        target = existingById or existingByName

        if target is not None and target.suiteId != report.suiteId:
            report = report.model_copy(update={"suiteId": target.suiteId})

        serialized = json.dumps(report.model_dump(by_alias=True))
        if target is None:
            entity = BenchmarkSuiteModel(
                suiteId=report.suiteId,
                suiteName=report.suiteName,
                matchMode=report.matchMode,
                payloadJson=serialized,
                createdAt=report.createdAt,
            )
            self.session.add(entity)
        else:
            target.suiteName = report.suiteName
            target.matchMode = report.matchMode
            target.payloadJson = serialized
            target.createdAt = report.createdAt

        self.session.commit()
        return report

    def listSuiteReports(self) -> list[BenchmarkSuiteReport]:
        """List all persisted benchmark suite reports ordered newest-first."""
        stmt = select(BenchmarkSuiteModel).order_by(BenchmarkSuiteModel.createdAt.desc())
        rows = self.session.execute(stmt).scalars().all()
        return [
            BenchmarkSuiteReport.model_validate(json.loads(row.payloadJson))
            for row in rows
        ]

    def getSuiteReportById(self, suiteId: str) -> BenchmarkSuiteReport | None:
        """Retrieve a single BenchmarkSuiteReport by suite ID."""
        row = self.session.get(BenchmarkSuiteModel, suiteId)
        if row is None:
            return None
        return BenchmarkSuiteReport.model_validate(json.loads(row.payloadJson))


class TactileRepository:
    """Data-access object encapsulating persistence for 2x11 tactile glove streams."""

    def __init__(self, session: Session) -> None:
        """Initialize repository with an active SQLAlchemy session."""
        self.session = session

    def upsertTactileStream(self, stream: TactileStreamRecord) -> TactileStreamRecord:
        """Insert or update the aligned tactile stream associated with a clip."""
        existing = self.session.get(TactileStreamModel, stream.clipId)
        serialized = json.dumps(stream.model_dump(by_alias=True))

        if existing is None:
            entity = TactileStreamModel(
                clipId=stream.clipId,
                sourceLabel=stream.sourceLabel,
                sampleRateHz=stream.sampleRateHz,
                publishTimeOffsetSeconds=stream.publishTimeOffsetSeconds,
                payloadJson=serialized,
                createdAt=stream.createdAt,
            )
            self.session.add(entity)
        else:
            existing.sourceLabel = stream.sourceLabel
            existing.sampleRateHz = stream.sampleRateHz
            existing.publishTimeOffsetSeconds = stream.publishTimeOffsetSeconds
            existing.payloadJson = serialized
            existing.createdAt = stream.createdAt

        self.session.commit()
        return stream

    def getTactileStreamByClipId(self, clipId: str) -> TactileStreamRecord | None:
        """Fetch the aligned tactile stream for a clip if available."""
        row = self.session.get(TactileStreamModel, clipId)
        if row is None:
            return None
        return TactileStreamRecord.model_validate(json.loads(row.payloadJson))
