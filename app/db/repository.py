"""SQL-backed adapters for the storage interfaces the detection core defines.

The detection core (``app.pipeline``, ``app.embeddings``, ``app.fusion``,
``app.stylometry``) never imports SQLAlchemy; it talks to small interfaces
(``ChunkRepository``, ``FusionStore``, profile load/save callbacks). This
module is where those interfaces meet the database. None of these adapters
commits - the caller (the service layer) owns the transaction, so a failed
analysis rolls back *everything* it touched, index rows and style baseline
included.
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.embeddings.vector_store import ChunkRef
from app.fusion.risk_model import LearnedWeights
from app.ingestion.parser import Chunk
from app.stylometry import StyleProfile

from . import models


class SqlChunkRepository:
    def __init__(self, db: Session):
        self._db = db

    def fetch_course_chunks(
        self, course_id: str, exclude_submission_id: str, embedder_name: str
    ) -> tuple[np.ndarray, list[ChunkRef]]:
        rows = self._db.execute(
            select(models.ChunkEmbedding).where(
                models.ChunkEmbedding.course_id == course_id,
                models.ChunkEmbedding.submission_id != exclude_submission_id,
                models.ChunkEmbedding.embedder == embedder_name,
            )
        ).scalars().all()  # fmt: skip
        if not rows:
            return np.zeros((0, 0), dtype=np.float32), []
        matrix = np.vstack([np.frombuffer(r.embedding, dtype=np.float16) for r in rows]).astype(np.float32)
        refs = [ChunkRef(r.submission_id, r.student_id, r.chunk_index, r.text) for r in rows]
        return matrix, refs

    def replace_submission_chunks(
        self,
        course_id: str,
        submission_id: str,
        student_id: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder_name: str,
    ) -> None:
        self._db.execute(delete(models.ChunkEmbedding).where(models.ChunkEmbedding.submission_id == submission_id))
        self._db.add_all(
            models.ChunkEmbedding(
                course_id=course_id,
                submission_id=submission_id,
                student_id=student_id,
                chunk_index=chunk.index,
                text=chunk.text,
                embedder=embedder_name,
                embedding=vector.astype(np.float16).tobytes(),
            )
            for chunk, vector in zip(chunks, embeddings, strict=True)
        )
        self._db.flush()


class SqlFusionStore:
    def __init__(self, db: Session):
        self._db = db

    def load(self, course_id: str) -> LearnedWeights | None:
        record = self._db.get(models.FusionModelRecord, course_id)
        if record is None:
            return None
        return LearnedWeights(weights=dict(record.weights), bias=record.bias, n_samples=record.n_samples)

    def save(self, course_id: str, learned: LearnedWeights) -> None:
        record = self._db.get(models.FusionModelRecord, course_id)
        if record is None:
            record = models.FusionModelRecord(course_id=course_id)
            self._db.add(record)
        record.weights = learned.weights
        record.bias = learned.bias
        record.n_samples = learned.n_samples
        self._db.flush()


class SqlStyleProfiles:
    def __init__(self, db: Session):
        self._db = db

    def load(self, student_id: str) -> StyleProfile:
        record = self._db.execute(
            select(models.StyleProfileRecord).where(models.StyleProfileRecord.student_id == student_id)
        ).scalar_one_or_none()
        if record is None:
            return StyleProfile(student_id=student_id)
        return StyleProfile.from_dict(
            {
                "student_id": student_id,
                "n_samples": record.n_samples,
                "mean": record.mean_json,
                "m2": record.m2_json,
            }
        )

    def save(self, profile: StyleProfile) -> None:
        record = self._db.execute(
            select(models.StyleProfileRecord).where(models.StyleProfileRecord.student_id == profile.student_id)
        ).scalar_one_or_none()
        if record is None:
            record = models.StyleProfileRecord(student_id=profile.student_id)
            self._db.add(record)
        record.n_samples = profile.n_samples
        record.mean_json = dict(profile.mean)
        record.m2_json = dict(profile.m2)
        self._db.flush()
