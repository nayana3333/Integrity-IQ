from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import models
from app.db.repository import SqlStyleProfiles
from app.stylometry import StyleProfile


def rebuild_style_profile(db: Session, student_id: str) -> StyleProfile:
    """Recompute a student's writing baseline from scratch.

    The online (Welford) update is cheap but cannot *remove* a sample, and
    two events require removing one: an instructor confirming a submission
    as misconduct (a ghostwritten essay must not become part of the
    student's own "normal"), and a submission being deleted. Replaying the
    student's remaining genuine submissions is exact and cheap - a student
    has a handful of essays, not millions.
    """
    submissions = (
        db.execute(
            select(models.Submission)
            .where(models.Submission.student_id == student_id, models.Submission.status == "processed")
            .order_by(models.Submission.submitted_at)
        )
        .scalars()
        .all()
    )
    profile = StyleProfile(student_id=student_id)
    for submission in submissions:
        if submission.verdict is not None and submission.verdict.verdict == "confirmed":
            continue
        profile.update(submission.raw_text)
    SqlStyleProfiles(db).save(profile)
    return profile
