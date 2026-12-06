from __future__ import annotations

from app.db.models import Student, Submission

from .schemas import SimilarityFlagOut, SubmissionListItem, SubmissionOut


def submission_list_item(submission: Submission) -> SubmissionListItem:
    meta = submission.analysis_meta or {}
    return SubmissionListItem(
        id=submission.id,
        student_id=submission.student_id,
        student_name=submission.student.name,
        student_external_id=submission.student.external_id,
        assignment_title=submission.assignment_title,
        filename=submission.filename,
        word_count=submission.word_count,
        submitted_at=submission.submitted_at,
        status=submission.status,
        risk_probability=submission.risk_probability,
        severity=submission.severity,
        components=submission.components,
        verdict=submission.verdict.verdict if submission.verdict else None,
        style_drift_normalized=meta.get("style_drift_normalized"),
        style_baseline_samples=meta.get("style_baseline_samples"),
    )


def submission_detail(submission: Submission, students: list[Student]) -> SubmissionOut:
    names = {s.id: s.name for s in students}
    meta = submission.analysis_meta or {}
    return SubmissionOut(
        **submission_list_item(submission).model_dump(),
        explanation=submission.explanation,
        analysis_meta=submission.analysis_meta,
        similarity_flags=[
            SimilarityFlagOut(
                chunk_index=flag.chunk_index,
                query_text=flag.query_text,
                matched_student_id=flag.matched_student_id,
                matched_student_name=names.get(flag.matched_student_id, "Another student"),
                matched_text=flag.matched_text,
                similarity=flag.similarity,
            )
            for flag in submission.similarity_flags
        ],
        verdict_notes=submission.verdict.notes if submission.verdict else None,
        contributions=meta.get("contributions"),
    )
