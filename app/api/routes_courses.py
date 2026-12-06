from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import get_db
from app.db.models import Course, Instructor, Student

from .access import get_owned_course
from .auth import get_current_instructor
from .schemas import CourseCreate, CourseOut, CourseSummary, StudentCreate, StudentOut

router = APIRouter(prefix="/courses", tags=["courses"])


@router.post("", response_model=CourseOut, status_code=status.HTTP_201_CREATED)
def create_course(
    payload: CourseCreate,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    course = Course(code=payload.code, name=payload.name, instructor_id=instructor.id)
    db.add(course)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f"You already have a course with code '{payload.code}'") from exc
    db.refresh(course)
    return course


@router.get("", response_model=list[CourseOut])
def list_courses(db: Session = Depends(get_db), instructor: Instructor = Depends(get_current_instructor)):
    return db.scalars(select(Course).where(Course.instructor_id == instructor.id).order_by(Course.code)).all()


@router.delete("/{course_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_course(
    course_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    course = get_owned_course(db, course_id, instructor)
    db.delete(course)  # cascades to students, submissions, index rows, fusion model
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{course_id}/summary", response_model=CourseSummary)
def course_summary(
    course_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    course = get_owned_course(db, course_id, instructor)
    processed = [s for s in course.submissions if s.status == "processed"]
    severity_counts = dict.fromkeys(("low", "medium", "high", "critical"), 0)
    for submission in processed:
        severity_counts[submission.severity or "low"] += 1
    reviewable = [s for s in processed if s.severity in ("medium", "high", "critical")]
    return CourseSummary(
        n_students=len(course.students),
        n_submissions=len(processed),
        n_flagged=severity_counts["high"] + severity_counts["critical"],
        n_awaiting_review=sum(1 for s in reviewable if s.verdict is None),
        severity_counts=severity_counts,
        n_labeled=sum(1 for s in processed if s.verdict is not None),
        labels_needed=get_settings().min_labels_to_train,
        risk_model_calibrated=course.fusion_model is not None,
    )


@router.post("/{course_id}/students", response_model=StudentOut, status_code=status.HTTP_201_CREATED)
def add_student(
    course_id: str,
    payload: StudentCreate,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    course = get_owned_course(db, course_id, instructor)
    student = Student(external_id=payload.external_id, name=payload.name, course_id=course.id)
    db.add(student)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"A student with ID '{payload.external_id}' already exists in this course"
        ) from exc
    db.refresh(student)
    return student


@router.get("/{course_id}/students", response_model=list[StudentOut])
def list_students(
    course_id: str,
    db: Session = Depends(get_db),
    instructor: Instructor = Depends(get_current_instructor),
):
    return get_owned_course(db, course_id, instructor).students
