from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, UploadFile, status
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.db import get_db
from app.db.models import Instructor, Submission
from app.ingestion.parser import extract_text
from app.services.analysis import AnalysisError, analyze_submission
from app.services.style import rebuild_style_profile

from .access import get_owned_course, get_owned_student, get_owned_submission
from .auth import get_current_instructor
from .schemas import SubmissionListItem, SubmissionOut
from .serializers import submission_detail, submission_list_item

router = APIRouter(tags=["submissions"])

AssignmentTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class TextSubmission(BaseModel):
    text: str = Field(min_length=1, max_length=500_000)
    assignment_title: AssignmentTitle = "Untitled assignment"
    label: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)] = "pasted-text.txt"


def _check_length(text: str) -> None:
    minimum = get_settings().min_submission_words
    words = len(text.split())
    if words < minimum:
        raise HTTPException(
            422,
            f"This submission has only {words} words; at least {minimum} are needed for a reliable analysis.",
        )


def _run(db: Session, course, student, filename: str, text: str, title: str) -> SubmissionOut:
    _check_length(text)
    try:
        submission = analyze_submission(db, course, student, filename, text, title)
    except AnalysisError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc
    return submission_detail(submission, course.students)


@router.post(
    "/courses/{course_id}/students/{student_id}/submissions",
    response_model=SubmissionOut,
    status_code=status.HTTP_201_CREATED,
)
def upload_submission(
    course_id: str,
    student_id: str,
    file: UploadFile,
    assignment_title: AssignmentTitle = Query("Untitled assignment"),
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    course = get_owned_course(db, course_id, instructor)
    student = get_owned_student(db, course, student_id)

    limit = get_settings().max_upload_bytes
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, f"File exceeds the {get_settings().max_upload_mb} MB limit")
    filename = file.filename or "submission.txt"
    try:
        text = extract_text(raw, filename)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return _run(db, course, student, filename, text, assignment_title)


@router.post(
    "/courses/{course_id}/students/{student_id}/submissions/text",
    response_model=SubmissionOut,
    status_code=status.HTTP_201_CREATED,
)
def submit_text(
    course_id: str,
    student_id: str,
    payload: TextSubmission,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    course = get_owned_course(db, course_id, instructor)
    student = get_owned_student(db, course, student_id)
    return _run(db, course, student, payload.label, payload.text.strip(), payload.assignment_title)


@router.get("/courses/{course_id}/submissions", response_model=list[SubmissionListItem])
def list_submissions(
    course_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    """All submissions in a course, highest risk first (unanalyzed/errored ones last)."""
    course = get_owned_course(db, course_id, instructor)
    submissions = (
        db.execute(
            select(Submission)
            .where(Submission.course_id == course.id)
            .options(joinedload(Submission.student), joinedload(Submission.verdict))
        )
        .unique()
        .scalars()
        .all()
    )
    submissions.sort(key=lambda s: (s.risk_probability is None, -(s.risk_probability or 0.0)))
    return [submission_list_item(s) for s in submissions]


@router.get("/submissions/{submission_id}", response_model=SubmissionOut)
def get_submission(
    submission_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    submission = get_owned_submission(db, submission_id, instructor)
    return submission_detail(submission, submission.course.students)


@router.delete("/submissions/{submission_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_submission(
    submission_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    submission = get_owned_submission(db, submission_id, instructor)
    student_id = submission.student_id
    db.delete(submission)  # also removes its index rows, flags and verdict
    db.flush()
    rebuild_style_profile(db, student_id)  # its text must leave the student's baseline too
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
