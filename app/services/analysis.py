"""Use-case layer: run one submission through the full detect -> explain graph
and persist the outcome atomically.

Routes stay thin (parse request, call a service, shape the response); all of
the "what actually happens when a file is uploaded" lives here, so it can be
reused by the demo seeder and exercised by tests without HTTP in the way.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.agents.orchestrator import run_integrity_check
from app.db.models import Course, SimilarityFlag, Student, Submission

from .runtime import build_pipeline, fusion_model_for, get_runtime

logger = logging.getLogger(__name__)


class AnalysisError(RuntimeError):
    """The pipeline failed; the submission was stored with status='error'."""


def analyze_submission(
    db: Session,
    course: Course,
    student: Student,
    filename: str,
    text: str,
    assignment_title: str,
) -> Submission:
    runtime = get_runtime()
    submission = Submission(
        course_id=course.id,
        student_id=student.id,
        assignment_title=assignment_title,
        filename=filename,
        raw_text=text,
        word_count=len(text.split()),
        status="pending",
    )
    db.add(submission)
    db.flush()  # assigns the id the pipeline needs, without committing yet

    labels = {s.id: f"{s.name} ({s.external_id})" for s in course.students}
    try:
        state = run_integrity_check(
            build_pipeline(db),
            runtime.explainer,
            course_id=course.id,
            submission_id=submission.id,
            student_id=student.id,
            student_label=labels[student.id],
            assignment_title=assignment_title,
            text=text,
            student_names={sid: label.rsplit(" (", 1)[0] for sid, label in labels.items()},
            ai_is_calibrated=runtime.ai_detector.is_calibrated,
        )
        result, report = state["detection_result"], state["report"]

        submission.status = "processed"
        submission.risk_probability = result.risk_report.probability
        submission.severity = result.risk_report.severity.value
        submission.components = result.risk_report.components
        fusion = fusion_model_for(db, course.id)
        submission.analysis_meta = {
            **result.backends,
            "report_engine": report.engine,
            "n_matches": sum(len(m) for m in result.similarity_matches.values()),
            "style_drift_raw": (
                round(result.style_drift.drift_score, 3) if result.style_drift.n_baseline_samples else None
            ),
            "style_drift_normalized": (
                round(result.style_drift.normalized_drift, 3) if result.style_drift.n_baseline_samples else None
            ),
            "style_confidence": round(result.style_drift.confidence, 3),
            "style_baseline_samples": result.style_drift.n_baseline_samples,
            "ai_proba": round(result.ai_proba, 4),
            "contributions": fusion.contributions(result.risk_report.components),
            "bias": fusion.bias,
        }
        submission.explanation = report.text
        for chunk_index, matches in result.similarity_matches.items():
            for match in matches:
                db.add(
                    SimilarityFlag(
                        submission_id=submission.id,
                        chunk_index=chunk_index,
                        query_text=match.query_text,
                        matched_submission_id=match.matched_submission_id,
                        matched_student_id=match.matched_student_id,
                        matched_chunk_index=match.matched_chunk_index,
                        matched_text=match.matched_text,
                        similarity=match.similarity,
                    )
                )
        db.commit()
    except Exception as exc:
        logger.exception("Analysis failed for submission %s", submission.id)
        db.rollback()  # discards the half-built submission, index rows and style update together
        failed = Submission(
            course_id=course.id,
            student_id=student.id,
            assignment_title=assignment_title,
            filename=filename,
            raw_text=text,
            word_count=len(text.split()),
            status="error",
        )
        db.add(failed)
        db.commit()
        raise AnalysisError("The analysis pipeline failed; the submission was saved with status 'error'.") from exc

    db.refresh(submission)
    return submission
