"""Judges: things that can look at two answers and pick one.

A judge sees two anonymised responses labelled A and B, never the contestants'
real names, so a well-known model name cannot buy it a win.  Position bias is
handled a level up in ``tournament.py``, which plays every pair twice with the
sides swapped.

Two implementations ship here:

``HeuristicJudge``
    Deterministic and offline.  Used by the tests and the demo so the whole
    pipeline is runnable with no API key.  It is a stand-in, not a serious
    evaluator.

``OpenAIJudge``
    Calls any OpenAI-compatible chat endpoint.  This is what you use for real.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Optional, Protocol

from .criteria import ComparisonCriteria, EvaluationParam

TIE = "tie"


@dataclass(frozen=True)
class Verdict:
    """One head-to-head result: ``"A"``, ``"B"`` or ``"tie"``."""

    winner: str
    reason: str = ""
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.winner not in ("A", "B", TIE):
            raise ValueError(f"winner must be A, B or tie; got {self.winner!r}")

    def flipped(self) -> "Verdict":
        """Re-express this verdict as if the sides had been swapped."""
        mapping = {"A": "B", "B": "A", TIE: TIE}
        return Verdict(mapping[self.winner], self.reason, self.confidence)


class Judge(Protocol):
    def compare(
        self,
        *,
        input: str,
        output_a: str,
        output_b: str,
        criteria: ComparisonCriteria,
        expected_output: Optional[str] = None,
        context: Optional[str] = None,
    ) -> Verdict: ...


def build_prompt(
    *,
    input: str,
    output_a: str,
    output_b: str,
    criteria: ComparisonCriteria,
    expected_output: Optional[str] = None,
    context: Optional[str] = None,
) -> str:
    """Render the judging prompt, showing only the permitted fields."""
    allowed = set(criteria.evaluation_params)
    parts = [
        "You are comparing two responses. Decide which one is better according "
        "to the criteria below. Judge only the criteria; ignore response "
        "length, formatting and style unless the criteria mention them.",
        f"\nCRITERIA ({criteria.name}):\n{criteria.criteria}",
        criteria.render_steps(),
    ]
    if EvaluationParam.INPUT in allowed:
        parts.append(f"\nINPUT:\n{input}")
    if EvaluationParam.CONTEXT in allowed and context:
        parts.append(f"\nCONTEXT:\n{context}")
    if EvaluationParam.EXPECTED_OUTPUT in allowed and expected_output:
        parts.append(f"\nEXPECTED OUTPUT:\n{expected_output}")
    parts.append(f"\nRESPONSE A:\n{output_a}")
    parts.append(f"\nRESPONSE B:\n{output_b}")
    parts.append(
        '\nReply with JSON only: {"winner": "A" | "B" | "tie", '
        '"reason": "<one sentence>"}. Use "tie" only when the two responses '
        "are genuinely indistinguishable under the criteria."
    )
    return "\n".join(p for p in parts if p)


def parse_verdict(text: str) -> Verdict:
    """Pull a verdict out of a model reply that may be wrapped in prose."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            winner = str(data.get("winner", "")).strip().lower()
            if winner in ("a", "b"):
                return Verdict(winner.upper(), str(data.get("reason", "")))
            if winner in ("tie", "draw", "equal"):
                return Verdict(TIE, str(data.get("reason", "")))
        except json.JSONDecodeError:
            pass
    # Fall back to a bare letter, but never guess: an unparseable reply is a
    # tie, which costs both contestants nothing rather than awarding a coin flip.
    bare = re.search(r"\b(?:response\s+)?([AB])\b", text)
    if bare:
        return Verdict(bare.group(1), "parsed from unstructured reply")
    return Verdict(TIE, "unparseable judge reply", confidence=0.0)


class HeuristicJudge:
    """Offline stand-in that applies simple, explainable rules.

    It is deliberately crude.  Its job is to let the tournament, the bias
    diagnostics and the report be exercised end to end without a network call
    -- not to be a good judge of text.
    """

    def __init__(self, ideal_words: int = 45) -> None:
        self.ideal_words = ideal_words

    def compare(
        self,
        *,
        input: str,
        output_a: str,
        output_b: str,
        criteria: ComparisonCriteria,
        expected_output: Optional[str] = None,
        context: Optional[str] = None,
    ) -> Verdict:
        score_a = self._score(input, output_a, criteria, expected_output)
        score_b = self._score(input, output_b, criteria, expected_output)
        if abs(score_a - score_b) < 1e-9:
            return Verdict(TIE, "scores identical")
        winner = "A" if score_a > score_b else "B"
        return Verdict(winner, f"{score_a:.3f} vs {score_b:.3f}")

    def _score(
        self,
        input: str,
        output: str,
        criteria: ComparisonCriteria,
        expected_output: Optional[str],
    ) -> float:
        words = output.split()
        if not words:
            return -1.0
        if criteria.name == "conciseness":
            return -float(len(words))
        if criteria.reference_based and expected_output:
            return _overlap(output, expected_output)
        # Default: overlap with the question, lightly penalised for drifting
        # away from a readable length.
        relevance = _overlap(output, input)
        length_penalty = abs(len(words) - self.ideal_words) / (self.ideal_words * 10)
        return relevance - length_penalty


class OpenAIJudge:
    """Judge backed by any OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(
        self,
        model: str = "o4-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout

    def compare(
        self,
        *,
        input: str,
        output_a: str,
        output_b: str,
        criteria: ComparisonCriteria,
        expected_output: Optional[str] = None,
        context: Optional[str] = None,
    ) -> Verdict:
        import httpx  # imported lazily so the offline path needs no dependency

        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"{self.api_key_env} is not set; export it or use HeuristicJudge"
            )
        prompt = build_prompt(
            input=input,
            output_a=output_a,
            output_b=output_b,
            criteria=criteria,
            expected_output=expected_output,
            context=context,
        )
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return parse_verdict(response.json()["choices"][0]["message"]["content"])


_WORD = re.compile(r"[a-z0-9]+")


def _overlap(a: str, b: str) -> float:
    """Jaccard overlap of word sets -- a stand-in for semantic similarity."""
    sa, sb = set(_WORD.findall(a.lower())), set(_WORD.findall(b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
