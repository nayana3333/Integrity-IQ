"""Ownership checks shared by the route modules.

Every resource is reachable only through the instructor who owns the course;
a miss and a forbidden access both return 404 so ids can't be probed.
"""

from __future__ import annotations

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.db.models import Course, Instructor, Student, Submission


def get_owned_course(db: Session, course_id: str, instructor: Instructor) -> Course:
    course = db.get(Course, course_id)
    if course is None or course.instructor_id != instructor.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found")
    return course


def get_owned_student(db: Session, course: Course, student_id: str) -> Student:
    student = db.get(Student, student_id)
    if student is None or student.course_id != course.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Student not found in this course")
    return student


def get_owned_submission(db: Session, submission_id: str, instructor: Instructor) -> Submission:
    submission = db.get(Submission, submission_id)
    if submission is None or submission.course.instructor_id != instructor.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Submission not found")
    return submission
