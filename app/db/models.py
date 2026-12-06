from __future__ import annotations

import datetime as dt
import uuid

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .session import Base


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class Instructor(Base):
    __tablename__ = "instructors"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String, unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String)
    name: Mapped[str] = mapped_column(String)

    courses: Mapped[list[Course]] = relationship(back_populates="instructor")


class Course(Base):
    __tablename__ = "courses"
    __table_args__ = (UniqueConstraint("instructor_id", "code", name="uq_course_instructor_code"),)

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    code: Mapped[str] = mapped_column(String, index=True)
    name: Mapped[str] = mapped_column(String)
    instructor_id: Mapped[str] = mapped_column(ForeignKey("instructors.id"), index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)

    instructor: Mapped[Instructor] = relationship(back_populates="courses")
    students: Mapped[list[Student]] = relationship(
        back_populates="course", cascade="all, delete-orphan", order_by="Student.name"
    )
    submissions: Mapped[list[Submission]] = relationship(back_populates="course", cascade="all, delete-orphan")
    fusion_model: Mapped[FusionModelRecord | None] = relationship(
        back_populates="course", cascade="all, delete-orphan", uselist=False
    )


class Student(Base):
    __tablename__ = "students"
    __table_args__ = (UniqueConstraint("course_id", "external_id", name="uq_student_course_external"),)

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    external_id: Mapped[str] = mapped_column(String, index=True)  # roll number etc.
    name: Mapped[str] = mapped_column(String)
    course_id: Mapped[str] = mapped_column(ForeignKey("courses.id"), index=True)

    course: Mapped[Course] = relationship(back_populates="students")
    submissions: Mapped[list[Submission]] = relationship(
        back_populates="student", cascade="all, delete-orphan", order_by="Submission.submitted_at"
    )
    style_profile: Mapped[StyleProfileRecord | None] = relationship(
        back_populates="student", cascade="all, delete-orphan", uselist=False
    )


class Submission(Base):
    __tablename__ = "submissions"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    course_id: Mapped[str] = mapped_column(ForeignKey("courses.id"), index=True)
    student_id: Mapped[str] = mapped_column(ForeignKey("students.id"), index=True)
    assignment_title: Mapped[str] = mapped_column(String, default="Untitled assignment")
    filename: Mapped[str] = mapped_column(String)
    raw_text: Mapped[str] = mapped_column(Text)
    word_count: Mapped[int] = mapped_column(Integer, default=0)
    submitted_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)

    status: Mapped[str] = mapped_column(String, default="pending")  # pending|processed|error
    risk_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity: Mapped[str | None] = mapped_column(String, nullable=True)
    components: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Which backends produced this result (embedder, AI detector, report engine, ...):
    # lets the UI be honest about how a score was computed.
    analysis_meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)

    course: Mapped[Course] = relationship(back_populates="submissions")
    student: Mapped[Student] = relationship(back_populates="submissions")
    similarity_flags: Mapped[list[SimilarityFlag]] = relationship(
        back_populates="submission", cascade="all, delete-orphan", order_by="SimilarityFlag.similarity.desc()"
    )
    verdict: Mapped[InstructorVerdict | None] = relationship(
        back_populates="submission", cascade="all, delete-orphan", uselist=False
    )
    chunks: Mapped[list[ChunkEmbedding]] = relationship(back_populates="submission", cascade="all, delete-orphan")


class SimilarityFlag(Base):
    __tablename__ = "similarity_flags"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    submission_id: Mapped[str] = mapped_column(ForeignKey("submissions.id"), index=True)
    chunk_index: Mapped[int] = mapped_column()
    query_text: Mapped[str] = mapped_column(Text)

    matched_submission_id: Mapped[str] = mapped_column(String)
    matched_student_id: Mapped[str] = mapped_column(String)
    matched_chunk_index: Mapped[int] = mapped_column()
    matched_text: Mapped[str] = mapped_column(Text)
    similarity: Mapped[float] = mapped_column(Float)

    submission: Mapped[Submission] = relationship(back_populates="similarity_flags")


class InstructorVerdict(Base):
    __tablename__ = "instructor_verdicts"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    submission_id: Mapped[str] = mapped_column(ForeignKey("submissions.id"), unique=True)
    instructor_id: Mapped[str] = mapped_column(ForeignKey("instructors.id"))
    verdict: Mapped[str] = mapped_column(String)  # "confirmed" | "false_positive"
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)

    submission: Mapped[Submission] = relationship(back_populates="verdict")


class StyleProfileRecord(Base):
    __tablename__ = "style_profiles"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    student_id: Mapped[str] = mapped_column(ForeignKey("students.id"), unique=True)
    n_samples: Mapped[int] = mapped_column(default=0)
    mean_json: Mapped[dict] = mapped_column(JSON, default=dict)
    m2_json: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    student: Mapped[Student] = relationship(back_populates="style_profile")


class ChunkEmbedding(Base):
    """One embedded chunk of a submission - the persistent semantic-search index.

    Stored in the database (not on local disk) so the index survives restarts
    and redeploys on hosts with ephemeral filesystems. Vectors are float16
    bytes: half the size, and cosine similarity is unaffected at that precision.
    """

    __tablename__ = "chunk_embeddings"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    course_id: Mapped[str] = mapped_column(ForeignKey("courses.id"), index=True)
    submission_id: Mapped[str] = mapped_column(ForeignKey("submissions.id"), index=True)
    student_id: Mapped[str] = mapped_column(String)
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    embedder: Mapped[str] = mapped_column(String)  # backend name; vectors are only comparable within one
    embedding: Mapped[bytes] = mapped_column(LargeBinary)

    submission: Mapped[Submission] = relationship(back_populates="chunks")


class FusionModelRecord(Base):
    """A course's learned fusion weights (plain numbers - no pickled sklearn objects)."""

    __tablename__ = "fusion_models"

    course_id: Mapped[str] = mapped_column(ForeignKey("courses.id"), primary_key=True)
    weights: Mapped[dict] = mapped_column(JSON)  # {feature_name: coefficient}
    bias: Mapped[float] = mapped_column(Float)
    n_samples: Mapped[int] = mapped_column(Integer)
    trained_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)

    course: Mapped[Course] = relationship(back_populates="fusion_model")
