from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import Course, Instructor, Student
from app.demo.sample_data import (
    DEMO_COURSE_CODE,
    DEMO_COURSE_NAME,
    DEMO_STUDENTS,
    DEMO_SUBMISSIONS,
)

from .analysis import analyze_submission


def course_code_taken(db: Session, instructor: Instructor) -> bool:
    return any(c.code == DEMO_COURSE_CODE for c in instructor.courses)


def seed_demo_course(db: Session, instructor: Instructor) -> Course:
    """Create the demo course and push every sample essay through the *real* pipeline."""
    course = Course(code=DEMO_COURSE_CODE, name=DEMO_COURSE_NAME, instructor_id=instructor.id)
    db.add(course)
    db.flush()
    students = {
        external_id: Student(external_id=external_id, name=name, course_id=course.id)
        for external_id, name in DEMO_STUDENTS
    }
    db.add_all(students.values())
    db.commit()
    db.refresh(course)

    for sample in DEMO_SUBMISSIONS:
        analyze_submission(
            db, course, students[sample.student_external_id], sample.filename, sample.text, sample.assignment_title
        )
    return course
