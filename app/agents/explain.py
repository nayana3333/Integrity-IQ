"""Turns raw detection signals into a human-readable, evidence-cited report
for the instructor - the "agent" step that makes this more than a scoring
script.

Framing matters. The prompt tells Granite to (1) stay evidence-based and cite
specific matched passages rather than assert a verdict, (2) use hedged,
non-accusatory language ("warrants review", never "this student cheated"),
and (3) state the reliability caveats an instructor should weigh (e.g. few
prior submissions => weak style signal). A wrongly confident accusation is a
far worse failure than a missed detection, so the agent is told to
under-claim, not over-claim.

If the LLM is unavailable (no credentials, network down, rate-limited) -
or the deployment deliberately has none - the agent falls back to a
deterministic template. The report is blander, but analysis never fails
because a text-generation call did, and ``Report.engine`` records which
path produced the text so the UI can show it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

from app.fusion import Severity
from app.pipeline import DetectionResult

from .llm_client import GraniteClient

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an academic-integrity assistant that writes short, \
evidence-based reports for instructors reviewing a flagged assignment submission. \
Rules you must follow:
- Never assert the student cheated. Describe evidence and its strength; let the \
instructor decide.
- Cite specific matched passages or style deviations, don't just state a score.
- If the underlying signal has low confidence (e.g. few prior submissions on file), \
say so explicitly.
- Keep it to 4-6 sentences, plain language, no headers.
"""

_SEVERITY_PHRASE = {
    Severity.LOW: "shows no significant indicators of concern",
    Severity.MEDIUM: "shows some indicators worth a quick manual look",
    Severity.HIGH: "shows multiple indicators that warrant review",
    Severity.CRITICAL: "shows strong, multi-signal indicators that warrant prompt review",
}


def _probability_text(value: float) -> str:
    """Model outputs are estimates, never certainties: don't print 0% or 100%."""
    if value >= 0.995:
        return ">99%"
    if value < 0.005:
        return "<1%"
    return f"{value:.0%}"


@dataclass
class Report:
    text: str
    engine: str  # "granite" | "template" | "template-fallback"


class ExplanationAgent:
    def __init__(self, client: GraniteClient | None = None):
        self._client = client or GraniteClient()

    def generate_report(
        self,
        result: DetectionResult,
        student_label: str,
        assignment_title: str,
        student_names: Mapping[str, str] | None = None,
        ai_is_calibrated: bool = True,
    ) -> Report:
        names = student_names or {}
        if self._client.uses_llm:
            prompt = self._build_prompt(result, student_label, assignment_title, names)
            try:
                return Report(self._client.generate(f"{_SYSTEM_PROMPT}\n\n{prompt}"), engine="granite")
            except Exception:
                logger.warning("Granite report generation failed; using template", exc_info=True)
                engine = "template-fallback"
        else:
            engine = "template"
        return Report(self._template_report(result, student_label, assignment_title, names, ai_is_calibrated), engine)

    # ------------------------------------------------------------------
    @staticmethod
    def _top_matches(result: DetectionResult, limit: int = 3):
        return sorted(
            (m for matches in result.similarity_matches.values() for m in matches),
            key=lambda m: m.similarity,
            reverse=True,
        )[:limit]

    def _build_prompt(
        self,
        result: DetectionResult,
        student_label: str,
        assignment_title: str,
        names: Mapping[str, str],
    ) -> str:
        matches_text = (
            "\n".join(
                f"- {m.similarity:.0%} semantic match with {names.get(m.matched_student_id, 'another student')}'s "
                f'submission: "{m.query_text[:150]}..." <-> "{m.matched_text[:150]}..."'
                for m in self._top_matches(result)
            )
            or "- No high-similarity passages found."
        )
        return f"""Assignment: {assignment_title}
Student: {student_label}
Overall risk score: {result.risk_report.probability:.0%} ({result.risk_report.severity.value})

Semantic similarity evidence:
{matches_text}

AI-generated-text likelihood: {result.ai_proba:.0%}

Writing style vs. the student's own baseline: {result.style_drift.explain()}

Write the instructor-facing report now."""

    def _template_report(
        self,
        result: DetectionResult,
        student_label: str,
        assignment_title: str,
        names: Mapping[str, str],
        ai_is_calibrated: bool,
    ) -> str:
        report = result.risk_report
        parts = [
            f"{student_label}'s submission for '{assignment_title}' "
            f"{_SEVERITY_PHRASE[report.severity]} (overall risk {report.probability:.0%})."
        ]

        top = self._top_matches(result, limit=2)
        if top:
            cited = "; ".join(
                f"{m.similarity:.0%} match with {names.get(m.matched_student_id, 'another student')}'s work "
                f'("{m.query_text[:90].strip()}...")'
                for m in top
            )
            n_flagged = len(result.similarity_matches)
            parts.append(f"Similarity: {n_flagged} passage(s) closely match other students' submissions - {cited}.")
        else:
            parts.append("Similarity: no passage closely matches another student's submission.")

        ai_note = "" if ai_is_calibrated else " (uncalibrated heuristic - treat as indicative only)"
        parts.append(f"AI-generated-text likelihood is estimated at {_probability_text(result.ai_proba)}{ai_note}.")
        parts.append(f"Style: {result.style_drift.explain()[0].upper()}{result.style_drift.explain()[1:]}")
        parts.append(
            "This is an automated signal, not a verdict - please review the highlighted passages "
            "before taking any action."
        )
        return " ".join(parts)
