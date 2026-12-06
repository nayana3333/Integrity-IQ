from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from app.agents.feedback_loop import FeedbackLoopAgent
from app.core.config import get_settings
from app.db import get_db
from app.db.models import Instructor, InstructorVerdict
from app.fusion import DEFAULT_WEIGHTS, MIN_PER_CLASS
from app.services.runtime import fusion_model_for
from app.services.style import rebuild_style_profile

from .access import get_owned_course, get_owned_submission
from .auth import get_current_instructor
from .schemas import FeedbackCreate, ModelStatus, RetrainResult

router = APIRouter(tags=["feedback"])


@router.post("/submissions/{submission_id}/feedback", status_code=status.HTTP_201_CREATED)
def submit_feedback(
    submission_id: str,
    payload: FeedbackCreate,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    submission = get_owned_submission(db, submission_id, instructor)
    previous = submission.verdict.verdict if submission.verdict else None

    if submission.verdict:
        submission.verdict.verdict = payload.verdict
        submission.verdict.notes = payload.notes
        submission.verdict.instructor_id = instructor.id
    else:
        db.add(
            InstructorVerdict(
                submission_id=submission.id,
                instructor_id=instructor.id,
                verdict=payload.verdict,
                notes=payload.notes,
            )
        )
    db.flush()

    # A confirmed submission must not shape the student's "normal" writing style
    # (and un-confirming one must put it back).
    if "confirmed" in (previous, payload.verdict) and previous != payload.verdict:
        db.refresh(submission)
        rebuild_style_profile(db, submission.student_id)
    db.commit()
    return {"status": "recorded", "verdict": payload.verdict}


@router.delete("/submissions/{submission_id}/feedback", status_code=status.HTTP_204_NO_CONTENT)
def clear_feedback(
    submission_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    submission = get_owned_submission(db, submission_id, instructor)
    if submission.verdict:
        was_confirmed = submission.verdict.verdict == "confirmed"
        db.delete(submission.verdict)
        db.flush()
        db.refresh(submission)
        if was_confirmed:
            rebuild_style_profile(db, submission.student_id)
        db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _labeled(course) -> list[tuple[dict, str]]:
    return [(s.components, s.verdict.verdict) for s in course.submissions if s.verdict is not None and s.components]


@router.get("/courses/{course_id}/model", response_model=ModelStatus)
def model_status(
    course_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    course = get_owned_course(db, course_id, instructor)
    model = fusion_model_for(db, course.id)
    labeled = _labeled(course)
    n_confirmed = sum(1 for _, verdict in labeled if verdict == "confirmed")
    return ModelStatus(
        calibrated=model.is_calibrated,
        weights=model.weights,
        bias=model.bias,
        default_weights=DEFAULT_WEIGHTS,
        n_training_samples=model.n_training_samples,
        n_labeled=len(labeled),
        n_confirmed=n_confirmed,
        n_false_positive=len(labeled) - n_confirmed,
        labels_needed=get_settings().min_labels_to_train,
        min_per_class=MIN_PER_CLASS,
    )


@router.post("/courses/{course_id}/retrain", response_model=RetrainResult)
def retrain_course_model(
    course_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    course = get_owned_course(db, course_id, instructor)
    agent = FeedbackLoopAgent(get_fusion_model=lambda cid: fusion_model_for(db, cid))
    result = agent.retrain_course(course.id, _labeled(course))
    db.commit()
    return RetrainResult(**result)
