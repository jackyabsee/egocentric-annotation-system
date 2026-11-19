"""Pydantic v2 schemas for 2x11-channel wearable tactile glove streams and artifact events."""

from __future__ import annotations

from typing import Literal
from pydantic import Field

from app.schema.annotations import CamelAliasModel, HandSide

ADC_MAX_VALUE = 16380
TAXELS_PER_HAND = 11

ArtifactKind = Literal[
    "flexion_crosstalk_suppressed",
    "lateral_blindspot_recovered",
]


class TaxelLayoutItem(CamelAliasModel):
    """Anatomical metadata and normalized palmar 2D coordinates for one glove taxel."""

    taxelIndex: int = Field(..., alias="taxel_index", ge=0, lt=TAXELS_PER_HAND)
    taxelName: str = Field(..., alias="taxel_name", min_length=1)
    fingerGroup: str = Field(..., alias="finger_group", min_length=1)
    palmarX: float = Field(..., alias="palmar_x", ge=0.0, le=1.0)
    palmarY: float = Field(..., alias="palmar_y", ge=0.0, le=1.0)


DEFAULT_TAXEL_LAYOUT: tuple[TaxelLayoutItem, ...] = (
    TaxelLayoutItem(taxelIndex=0, taxelName="thumb_tip", fingerGroup="thumb", palmarX=0.16, palmarY=0.42),
    TaxelLayoutItem(taxelIndex=1, taxelName="index_tip", fingerGroup="index", palmarX=0.33, palmarY=0.14),
    TaxelLayoutItem(taxelIndex=2, taxelName="middle_tip", fingerGroup="middle", palmarX=0.50, palmarY=0.10),
    TaxelLayoutItem(taxelIndex=3, taxelName="ring_tip", fingerGroup="ring", palmarX=0.67, palmarY=0.15),
    TaxelLayoutItem(taxelIndex=4, taxelName="pinky_tip", fingerGroup="pinky", palmarX=0.83, palmarY=0.25),
    TaxelLayoutItem(taxelIndex=5, taxelName="thumb_prox", fingerGroup="thumb", palmarX=0.24, palmarY=0.56),
    TaxelLayoutItem(taxelIndex=6, taxelName="index_prox", fingerGroup="index", palmarX=0.36, palmarY=0.36),
    TaxelLayoutItem(taxelIndex=7, taxelName="middle_prox", fingerGroup="middle", palmarX=0.52, palmarY=0.35),
    TaxelLayoutItem(taxelIndex=8, taxelName="palm_thenar", fingerGroup="palm", palmarX=0.34, palmarY=0.70),
    TaxelLayoutItem(taxelIndex=9, taxelName="palm_center", fingerGroup="palm", palmarX=0.53, palmarY=0.62),
    TaxelLayoutItem(taxelIndex=10, taxelName="palm_hypothenar", fingerGroup="palm", palmarX=0.72, palmarY=0.71),
)


class TactileFrameSample(CamelAliasModel):
    """Single timestamped bimanual 2x11 tactile sample with raw and denoised estimates."""

    timeSeconds: float = Field(..., alias="time_s", ge=0.0)
    leftRawAdc: list[int] = Field(..., alias="left_raw_adc", min_length=11, max_length=11)
    rightRawAdc: list[int] = Field(..., alias="right_raw_adc", min_length=11, max_length=11)
    leftFilteredAdc: list[float] = Field(
        ...,
        alias="left_filtered_adc",
        min_length=11,
        max_length=11,
    )
    rightFilteredAdc: list[float] = Field(
        ...,
        alias="right_filtered_adc",
        min_length=11,
        max_length=11,
    )
    leftVisualOverlap: float = Field(default=0.5, alias="left_visual_overlap", ge=0.0, le=1.0)
    rightVisualOverlap: float = Field(default=0.5, alias="right_visual_overlap", ge=0.0, le=1.0)
    leftWristSpeed: float = Field(default=0.2, alias="left_wrist_speed", ge=0.0)
    rightWristSpeed: float = Field(default=0.2, alias="right_wrist_speed", ge=0.0)
    leftContactProb: float = Field(..., alias="left_contact_prob", ge=0.0, le=1.0)
    rightContactProb: float = Field(..., alias="right_contact_prob", ge=0.0, le=1.0)
    leftRawActive: bool = Field(..., alias="left_raw_active")
    rightRawActive: bool = Field(..., alias="right_raw_active")
    leftFilteredActive: bool = Field(..., alias="left_filtered_active")
    rightFilteredActive: bool = Field(..., alias="right_filtered_active")
    artifactFlags: list[str] = Field(default_factory=list, alias="artifact_flags")


class TactileArtifactEvent(CamelAliasModel):
    """Contiguous interval where flexion crosstalk was suppressed or a blind spot recovered."""

    eventId: str = Field(..., alias="event_id")
    hand: HandSide
    kind: ArtifactKind
    startSeconds: float = Field(..., alias="start_s", ge=0.0)
    endSeconds: float = Field(..., alias="end_s", gt=0.0)
    peakRawAdc: int = Field(..., alias="peak_raw_adc", ge=0)
    meanContactProb: float = Field(..., alias="mean_contact_prob", ge=0.0, le=1.0)
    note: str


class TactileContactBout(CamelAliasModel):
    """Merged bimanual or single-hand contact bout extracted from raw or filtered streams."""

    hand: HandSide
    startSeconds: float = Field(..., alias="start_s", ge=0.0)
    endSeconds: float = Field(..., alias="end_s", gt=0.0)
    peakAdc: float = Field(..., alias="peak_adc", ge=0.0)
    meanConfidence: float = Field(..., alias="mean_confidence", ge=0.0, le=1.0)
    dominantTaxel: str = Field(..., alias="dominant_taxel")


class TactileDiagnosticsSummary(CamelAliasModel):
    """Aggregate statistics quantifying crosstalk suppression and blind-spot recovery."""

    totalSamples: int = Field(..., alias="total_samples", ge=0)
    flexionCrosstalkFramesSuppressed: int = Field(
        default=0,
        alias="flexion_crosstalk_frames_suppressed",
        ge=0,
    )
    lateralBlindspotFramesRecovered: int = Field(
        default=0,
        alias="lateral_blindspot_frames_recovered",
        ge=0,
    )
    rawContactCoveragePct: float = Field(
        default=0.0,
        alias="raw_contact_coverage_pct",
        ge=0.0,
        le=100.0,
    )
    filteredContactCoveragePct: float = Field(
        default=0.0,
        alias="filtered_contact_coverage_pct",
        ge=0.0,
        le=100.0,
    )


class TactileStreamRecord(CamelAliasModel):
    """Complete aligned 2x11 wearable tactile stream attached to a ClipRecord."""

    clipId: str = Field(..., alias="clip_id", min_length=1)
    sourceLabel: str = Field(..., alias="source_label", min_length=1)
    sampleRateHz: float = Field(..., alias="sample_rate_hz", gt=0.0)
    publishTimeOffsetSeconds: float = Field(default=0.0, alias="publish_time_offset_s")
    adcMax: int = Field(default=ADC_MAX_VALUE, alias="adc_max")
    taxelLayout: list[TaxelLayoutItem] = Field(
        default_factory=lambda: list(DEFAULT_TAXEL_LAYOUT),
        alias="taxel_layout",
    )
    samples: list[TactileFrameSample] = Field(default_factory=list)
    rawContactBouts: list[TactileContactBout] = Field(
        default_factory=list,
        alias="raw_contact_bouts",
    )
    filteredContactBouts: list[TactileContactBout] = Field(
        default_factory=list,
        alias="filtered_contact_bouts",
    )
    artifactEvents: list[TactileArtifactEvent] = Field(
        default_factory=list,
        alias="artifact_events",
    )
    diagnostics: TactileDiagnosticsSummary
    createdAt: str = Field(..., alias="created_at")
