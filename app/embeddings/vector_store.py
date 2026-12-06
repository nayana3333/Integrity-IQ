"""Chunk-level semantic similarity search across a course's past submissions.

Every submission is embedded chunk-by-chunk (see
``app.ingestion.parser.chunk_text``) and the vectors are kept per course. A
new submission's chunks are compared against everything *other students*
already handed in: a chunk that lands very close to someone else's chunk is
the "reworded a classmate's paragraph" case that plain string matching
misses, because the words change while the content - and therefore the
embedding - stays close.

Search is brute-force cosine similarity (one matrix product per query), not
a vector database. That is deliberate: a course holds a few thousand chunks
(dozens of students x a handful of assignments x ~10 chunks), and at that
scale an ANN index adds a dependency and operational cost while saving
microseconds. Past ~100K vectors, swap in FAISS/pgvector behind the same
``ChunkRepository`` seam.

Persistence is *not* this module's job. ``VectorStore`` talks to a small
``ChunkRepository`` interface, so the same logic runs against an in-memory
repository (unit tests, offline evaluation) or the SQL-backed one in
``app.db.repository`` (the API) - which keeps the index in the database,
where it survives restarts and redeploys on hosts with ephemeral disks.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.ingestion.parser import Chunk

from .backends import Embedder


@dataclass
class SimilarityMatch:
    query_chunk_index: int
    query_text: str
    matched_submission_id: str
    matched_student_id: str
    matched_chunk_index: int
    matched_text: str
    similarity: float  # raw cosine, 0..1 (1 = identical content)


@dataclass
class ChunkRef:
    """Metadata for one stored chunk (parallel to one row of the matrix)."""

    submission_id: str
    student_id: str
    chunk_index: int
    text: str


class ChunkRepository(Protocol):
    def fetch_course_chunks(
        self, course_id: str, exclude_submission_id: str, embedder_name: str
    ) -> tuple[np.ndarray, list[ChunkRef]]:
        """All stored chunks for a course (minus one submission) as (matrix, refs)."""
        ...

    def replace_submission_chunks(
        self,
        course_id: str,
        submission_id: str,
        student_id: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder_name: str,
    ) -> None:
        """Upsert: drop any existing chunks of this submission, then store the new ones."""
        ...


class InMemoryChunkRepository:
    """Process-local repository for tests and the offline evaluation harness."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: list[tuple[str, str, str, ChunkRef, np.ndarray]] = []  # course, embedder, ...

    def fetch_course_chunks(
        self, course_id: str, exclude_submission_id: str, embedder_name: str
    ) -> tuple[np.ndarray, list[ChunkRef]]:
        with self._lock:
            rows = [
                r for r in self._rows
                if r[0] == course_id and r[1] == embedder_name and r[3].submission_id != exclude_submission_id
            ]  # fmt: skip
        if not rows:
            return np.zeros((0, 0), dtype=np.float32), []
        return np.vstack([r[4] for r in rows]), [r[3] for r in rows]

    def replace_submission_chunks(
        self,
        course_id: str,
        submission_id: str,
        student_id: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder_name: str,
    ) -> None:
        with self._lock:
            self._rows = [r for r in self._rows if r[3].submission_id != submission_id]
            for chunk, vector in zip(chunks, embeddings, strict=True):
                ref = ChunkRef(submission_id, student_id, chunk.index, chunk.text)
                self._rows.append((course_id, embedder_name, student_id, ref, vector))


def anchored_similarity(raw: float, threshold: float) -> float:
    """Map a raw cosine (>= the backend's match threshold) onto 0.8..1.0.

    The fusion model's default weights were set against a 0.8 match
    threshold. Anchoring each backend's own threshold to 0.8 lets every
    embedder - whatever its native cosine scale - feed the same fusion model
    without re-tuning it.
    """
    if raw < threshold:
        return 0.0
    return 0.8 + 0.2 * (raw - threshold) / max(1.0 - threshold, 1e-9)


class VectorStore:
    def __init__(self, embedder: Embedder, repository: ChunkRepository | None = None):
        self.embedder = embedder
        self.repository: ChunkRepository = repository or InMemoryChunkRepository()

    def add_submission(self, course_id: str, submission_id: str, student_id: str, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        embeddings = self.embedder.encode([c.text for c in chunks])
        self.repository.replace_submission_chunks(
            course_id, submission_id, student_id, chunks, embeddings, self.embedder.name
        )

    def find_similar(
        self,
        chunks: list[Chunk],
        course_id: str,
        exclude_submission_id: str,
        top_k: int = 3,
        similarity_threshold: float | None = None,
        exclude_student_id: str | None = None,
    ) -> dict[int, list[SimilarityMatch]]:
        """For each query chunk, the best matches from *other* submissions in the course.

        ``exclude_student_id`` additionally drops the author's own earlier
        work: re-using your own phrasing across assignments is not
        plagiarism of a classmate, and would otherwise create false flags.
        """
        if not chunks:
            return {}
        threshold = self.embedder.match_threshold if similarity_threshold is None else similarity_threshold

        candidates, refs = self.repository.fetch_course_chunks(course_id, exclude_submission_id, self.embedder.name)
        if exclude_student_id is not None and refs:
            keep = np.array([r.student_id != exclude_student_id for r in refs], dtype=bool)
            candidates = candidates[keep]
            refs = [r for r, k in zip(refs, keep, strict=True) if k]
        if not refs:
            return {}

        queries = self.embedder.encode([c.text for c in chunks])
        similarities = queries @ candidates.T  # (n_query, n_candidates); vectors are L2-normalised

        matches_by_chunk: dict[int, list[SimilarityMatch]] = {}
        for query_pos, chunk in enumerate(chunks):
            sims = similarities[query_pos]
            found: list[SimilarityMatch] = []
            for idx in np.argsort(-sims)[:top_k]:
                sim = float(sims[idx])
                if sim < threshold:
                    break  # sorted descending: nothing further can clear the bar
                ref = refs[idx]
                found.append(
                    SimilarityMatch(
                        query_chunk_index=chunk.index,
                        query_text=chunk.text,
                        matched_submission_id=ref.submission_id,
                        matched_student_id=ref.student_id,
                        matched_chunk_index=ref.chunk_index,
                        matched_text=ref.text,
                        similarity=min(sim, 1.0),
                    )
                )
            if found:
                matches_by_chunk[chunk.index] = found
        return matches_by_chunk
