from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.db.models import Instructor

from .auth import create_access_token, get_current_instructor, hash_password, verify_password
from .schemas import InstructorCreate, InstructorOut, Token

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=InstructorOut, status_code=status.HTTP_201_CREATED)
def register(payload: InstructorCreate, db: Session = Depends(get_db)):
    email = payload.email.lower()
    if db.scalar(select(func.count()).select_from(Instructor).where(func.lower(Instructor.email) == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")

    instructor = Instructor(email=email, name=payload.name, hashed_password=hash_password(payload.password))
    db.add(instructor)
    db.commit()
    db.refresh(instructor)
    return instructor


@router.post("/login", response_model=Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    instructor = db.execute(
        select(Instructor).where(func.lower(Instructor.email) == form.username.strip().lower())
    ).scalar_one_or_none()
    if not instructor or not verify_password(form.password, instructor.hashed_password):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Token(access_token=create_access_token(subject=instructor.id))


@router.get("/me", response_model=InstructorOut)
def me(instructor: Instructor = Depends(get_current_instructor)):
    return instructor
