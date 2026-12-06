from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, EmailStr, Field, StringConstraints


def _as_utc(value: dt.datetime) -> dt.datetime:
    # SQLite hands back naive datetimes; everything we store is UTC.
    return value if value.tzinfo else value.replace(tzinfo=dt.UTC)


UtcDateTime = Annotated[dt.datetime, AfterValidator(_as_utc)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Verdict = Literal["confirmed", "false_positive"]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --- auth -------------------------------------------------------------------
class InstructorCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: ShortText


class InstructorOut(ORM):
    id: str
    email: EmailStr
    name: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 - OAuth2 scheme name, not a secret


# --- courses & students -------------------------------------------------------
class CourseCreate(BaseModel):
    code: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30)]
    name: ShortText


class CourseOut(ORM):
    id: str
    code: str
    name: str


class StudentCreate(BaseModel):
    external_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
    name: ShortText


class StudentOut(ORM):
    id: str
    external_id: str
    name: str


class CourseSummary(BaseModel):
    n_students: int
    n_submissions: int
    n_flagged: int  # high + critical
    n_awaiting_review: int  # flagged (medium and above) with no instructor verdict yet
    severity_counts: dict[str, int]
    n_labeled: int
    labels_needed: int
    risk_model_calibrated: bool


# --- submissions ---------------------------------------------------------------
class SimilarityFlagOut(BaseModel):
    chunk_index: int
    query_text: str
    matched_student_id: str
    matched_student_name: str
    matched_text: str
    similarity: float


class VerdictOut(ORM):
    verdict: Verdict
    notes: str | None
    created_at: UtcDateTime


class SubmissionListItem(BaseModel):
    id: str
    student_id: str
    student_name: str
    student_external_id: str
    assignment_title: str
    filename: str
    word_count: int
    submitted_at: UtcDateTime
    status: str
    risk_probability: float | None
    severity: str | None
    components: dict[str, float] | None
    verdict: Verdict | None
    # Writing-style drift vs. the student's own earlier work (None until a baseline exists).
    style_drift_normalized: float | None = None
    style_baseline_samples: int | None = None


class SubmissionOut(SubmissionListItem):
    explanation: str | None
    analysis_meta: dict | None
    similarity_flags: list[SimilarityFlagOut]
    verdict_notes: str | None
    contributions: dict[str, float] | None  # each signal's weighted share of the score (log-odds)


# --- feedback & model -------------------------------------------------------------
class FeedbackCreate(BaseModel):
    verdict: Verdict
    notes: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] | None = None


class RetrainResult(BaseModel):
    trained: bool
    reason: str | None = None
    n_samples: int | None = None
    n_confirmed: int | None = None
    n_false_positive: int | None = None
    learned_weights: dict[str, float] | None = None
    previous_weights: dict[str, float] | None = None


class ModelStatus(BaseModel):
    calibrated: bool
    weights: dict[str, float]
    bias: float
    default_weights: dict[str, float]
    n_training_samples: int
    n_labeled: int
    n_confirmed: int
    n_false_positive: int
    labels_needed: int
    min_per_class: int


class SystemStatus(BaseModel):
    status: str
    version: str
    embedder: str
    ai_detector: str
    ai_calibrated: bool
    report_engine: str
