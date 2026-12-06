from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.db.models import Instructor
from app.demo.sample_data import DEMO_COURSE_CODE
from app.services.analysis import AnalysisError
from app.services.demo import course_code_taken, seed_demo_course

from .auth import get_current_instructor
from .schemas import CourseOut

router = APIRouter(prefix="/demo", tags=["demo"])


@router.post("/course", response_model=CourseOut, status_code=status.HTTP_201_CREATED)
def create_demo_course(db: Session = Depends(get_db), instructor: Instructor = Depends(get_current_instructor)):
    """Load a sample course (4 fictional students, 9 essays) analysed by the real pipeline."""
    if course_code_taken(db, instructor):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"You already have a course with code '{DEMO_COURSE_CODE}'. Delete it first to reload the demo.",
        )
    try:
        return seed_demo_course(db, instructor)
    except AnalysisError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc
