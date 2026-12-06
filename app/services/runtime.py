"""Process-wide, expensive-to-build objects (embedding model, AI detector,
LLM client) plus the factory that binds them to a request's DB session.

The models are built once, lazily, on first use - not at import time - so the
API process starts instantly (Render health checks and port binding don't
wait on a model load) and tests that never run an analysis never pay for one.
Everything *stateful* (vector index, style profiles, fusion weights) lives in
the database, so any number of worker processes can serve requests safely.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.agents.explain import ExplanationAgent
from app.agents.llm_client import GraniteClient
from app.ai_detector import AITextDetector, build_ai_detector
from app.core.config import get_settings
from app.db.repository import SqlChunkRepository, SqlFusionStore, SqlStyleProfiles
from app.embeddings import Embedder, VectorStore, build_embedder
from app.fusion import RiskFusionModel
from app.pipeline import DetectionPipeline


@dataclass
class Runtime:
    embedder: Embedder
    ai_detector: AITextDetector
    granite: GraniteClient
    explainer: ExplanationAgent

    def describe(self) -> dict[str, str | bool]:
        return {
            "embedder": self.embedder.name,
            "ai_detector": self.ai_detector.label,
            "ai_calibrated": self.ai_detector.is_calibrated,
            "report_engine": self.granite.backend,
        }


@functools.lru_cache(maxsize=1)
def get_runtime() -> Runtime:
    settings = get_settings()
    granite = GraniteClient(settings)
    return Runtime(
        embedder=build_embedder(settings),
        ai_detector=build_ai_detector(settings),
        granite=granite,
        explainer=ExplanationAgent(granite),
    )


def fusion_model_for(db: Session, course_id: str) -> RiskFusionModel:
    return RiskFusionModel(course_id, store=SqlFusionStore(db), min_labels=get_settings().min_labels_to_train)


def build_pipeline(db: Session) -> DetectionPipeline:
    runtime = get_runtime()
    profiles = SqlStyleProfiles(db)
    return DetectionPipeline(
        vector_store=VectorStore(runtime.embedder, SqlChunkRepository(db)),
        ai_detector=runtime.ai_detector,
        load_profile=profiles.load,
        save_profile=profiles.save,
        get_fusion_model=lambda course_id: fusion_model_for(db, course_id),
    )
