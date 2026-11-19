"""SQLAlchemy ORM models for video clips and side-by-side annotation runs."""

from __future__ import annotations

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base class for all persistent relational entities."""


class ClipModel(Base):
    """Stores container-level diagnostics and cached visual evidence for one video."""

    __tablename__ = "clips"

    clipId: Mapped[str] = mapped_column("clip_id", String(128), primary_key=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    sourceUri: Mapped[str] = mapped_column("source_uri", Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    durationSeconds: Mapped[float] = mapped_column("duration_s", Float, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    fpsFraction: Mapped[str] = mapped_column("fps_fraction", String(64), nullable=False)
    decodedFrameCount: Mapped[int] = mapped_column("decoded_frame_count", Integer, nullable=False)
    audioStreamCount: Mapped[int] = mapped_column("audio_stream_count", Integer, default=0)
    sourceStartPtsSeconds: Mapped[float] = mapped_column("source_start_pts_s", Float, default=0.0)
    playbackTimeOffsetSeconds: Mapped[float] = mapped_column(
        "playback_time_offset_s",
        Float,
        default=0.0,
    )
    frameIntervalMinSeconds: Mapped[float] = mapped_column("frame_interval_min_s", Float, default=0.0)
    frameIntervalMaxSeconds: Mapped[float] = mapped_column("frame_interval_max_s", Float, default=0.0)
    nonincreasingPtsCount: Mapped[int] = mapped_column("nonincreasing_pts_count", Integer, default=0)
    creditJson: Mapped[str] = mapped_column("credit_json", Text, nullable=False)
    samplingJson: Mapped[str] = mapped_column("sampling_json", Text, nullable=False)
    sampledFramesJson: Mapped[str] = mapped_column("sampled_frames_json", Text, nullable=False)
    contactSheetsJson: Mapped[str] = mapped_column("contact_sheets_json", Text, nullable=False)

    runs: Mapped[list[AnnotationRunModel]] = relationship(
        back_populates="clip",
        cascade="all, delete-orphan",
        order_by="AnnotationRunModel.createdAt",
    )


class AnnotationRunModel(Base):
    """Stores one annotation version (manual, VLM, Qwen-VL, or Agent) under a clip."""

    __tablename__ = "annotation_runs"
    __table_args__ = (
        UniqueConstraint("clip_id", "run_name", name="uq_clip_run_name"),
    )

    runId: Mapped[str] = mapped_column("run_id", String(128), primary_key=True)
    clipId: Mapped[str] = mapped_column(
        "clip_id",
        String(128),
        ForeignKey("clips.clip_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    runName: Mapped[str] = mapped_column("run_name", String(256), nullable=False)
    isGroundTruth: Mapped[bool] = mapped_column("is_ground_truth", Boolean, default=False)
    payloadJson: Mapped[str] = mapped_column("payload_json", Text, nullable=False)
    createdAt: Mapped[str] = mapped_column("created_at", String(64), nullable=False)

    clip: Mapped[ClipModel] = relationship(back_populates="runs")


class BenchmarkSuiteModel(Base):
    """Stores persisted multi-run quantitative benchmark suite reports."""

    __tablename__ = "benchmark_suites"
    __table_args__ = (
        UniqueConstraint("suite_name", name="uq_benchmark_suite_name"),
    )

    suiteId: Mapped[str] = mapped_column("suite_id", String(128), primary_key=True)
    suiteName: Mapped[str] = mapped_column("suite_name", String(256), nullable=False)
    matchMode: Mapped[str] = mapped_column("match_mode", String(64), nullable=False)
    payloadJson: Mapped[str] = mapped_column("payload_json", Text, nullable=False)
    createdAt: Mapped[str] = mapped_column("created_at", String(64), nullable=False)


class TactileStreamModel(Base):
    """Stores aligned 2x11-channel wearable glove waveforms and artifact flags per clip."""

    __tablename__ = "tactile_streams"

    clipId: Mapped[str] = mapped_column(
        "clip_id",
        String(128),
        ForeignKey("clips.clip_id", ondelete="CASCADE"),
        primary_key=True,
    )
    sourceLabel: Mapped[str] = mapped_column("source_label", String(256), nullable=False)
    sampleRateHz: Mapped[float] = mapped_column("sample_rate_hz", Float, nullable=False)
    publishTimeOffsetSeconds: Mapped[float] = mapped_column(
        "publish_time_offset_s",
        Float,
        default=0.0,
    )
    payloadJson: Mapped[str] = mapped_column("payload_json", Text, nullable=False)
    createdAt: Mapped[str] = mapped_column("created_at", String(64), nullable=False)
