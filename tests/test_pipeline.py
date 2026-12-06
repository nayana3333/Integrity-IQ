"""The detection core must run with no web framework and no database."""

from app.agents.explain import ExplanationAgent
from app.agents.llm_client import GraniteClient
from app.agents.orchestrator import run_integrity_check
from app.ai_detector import AITextDetector
from app.core.config import Settings
from app.embeddings import InMemoryChunkRepository, LexicalEmbedder, VectorStore
from app.fusion import InMemoryFusionStore, RiskFusionModel
from app.pipeline import DetectionPipeline
from app.stylometry import StyleProfile

from .samples import LIGHT_EDIT, ORIGINAL


class ScriptedGranite:
    """Stands in for watsonx: records the prompt it was given."""

    uses_llm = True
    backend = "watsonx"

    def __init__(self, fail=False):
        self.fail, self.prompts = fail, []

    def generate(self, prompt, **_):
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("watsonx unreachable")
        return "[granite] report"


def _pipeline():
    profiles: dict[str, StyleProfile] = {}
    fusion_store = InMemoryFusionStore()
    pipeline = DetectionPipeline(
        vector_store=VectorStore(LexicalEmbedder(), InMemoryChunkRepository()),
        ai_detector=AITextDetector(backend="lite", model_path="does-not-exist.json"),
        load_profile=lambda sid: profiles.get(sid, StyleProfile(sid)),
        save_profile=lambda p: profiles.__setitem__(p.student_id, p),
        get_fusion_model=lambda cid: RiskFusionModel(cid, store=fusion_store),
    )
    return pipeline, profiles


def _run(pipeline, agent, submission_id, student_id, text):
    return run_integrity_check(
        pipeline, agent, course_id="c1", submission_id=submission_id, student_id=student_id,
        student_label=f"{student_id} (X)", assignment_title="HW1", text=text,
        student_names={"alice": "Alice", "bob": "Bob"},
    )  # fmt: skip


def test_copy_is_flagged_and_original_is_not():
    pipeline, _ = _pipeline()
    agent = ExplanationAgent(GraniteClient(Settings(granite_backend="template")))

    first = _run(pipeline, agent, "s1", "alice", ORIGINAL)
    second = _run(pipeline, agent, "s2", "bob", LIGHT_EDIT)

    assert not first["detection_result"].similarity_matches
    assert first["report"].engine == "template"
    flagged = second["detection_result"]
    assert flagged.similarity_matches and flagged.risk_report.components["max_similarity"] >= 0.8
    assert flagged.risk_report.probability > first["detection_result"].risk_report.probability
    assert "Alice" in second["report"].text  # evidence names the matched student
    assert flagged.backends["embedder"] == "lexical"


def test_style_baseline_grows_after_each_analysis():
    pipeline, profiles = _pipeline()
    agent = ExplanationAgent(GraniteClient(Settings(granite_backend="template")))
    _run(pipeline, agent, "s1", "alice", ORIGINAL)
    _run(pipeline, agent, "s2", "alice", LIGHT_EDIT)
    assert profiles["alice"].n_samples == 2


def test_granite_report_is_used_when_available_and_prompt_contains_evidence():
    pipeline, _ = _pipeline()
    granite = ScriptedGranite()
    _run(pipeline, ExplanationAgent(granite), "s1", "alice", ORIGINAL)
    state = _run(pipeline, ExplanationAgent(granite), "s2", "bob", LIGHT_EDIT)
    assert state["report"].engine == "granite" and state["report"].text == "[granite] report"
    assert "Alice" in granite.prompts[-1] and "semantic match" in granite.prompts[-1]


def test_report_degrades_to_template_when_granite_fails():
    pipeline, _ = _pipeline()
    state = _run(pipeline, ExplanationAgent(ScriptedGranite(fail=True)), "s1", "alice", ORIGINAL)
    assert state["report"].engine == "template-fallback"
    assert "not a verdict" in state["report"].text
