"""What "better" means for a given evaluation.

The criteria object is the whole editorial decision of an eval suite.  "More
helpful", "more concise" and "more polite" rank the same outputs differently,
and pretending there is a single objective ordering is how eval suites end up
measuring something nobody asked for.  Writing it down as prose keeps the
choice explicit and reviewable.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class EvaluationParam(str, Enum):
    """Fields the judge is allowed to see."""

    INPUT = "input"
    OUTPUT = "output"
    EXPECTED_OUTPUT = "expected_output"
    CONTEXT = "context"


DEFAULT_PARAMS = (EvaluationParam.INPUT, EvaluationParam.OUTPUT)


@dataclass(frozen=True)
class ComparisonCriteria:
    """A named, plain-English definition of "better"."""

    name: str
    criteria: str
    evaluation_params: Sequence[EvaluationParam] = DEFAULT_PARAMS
    # Steps make the judgement auditable and cut variance between runs, the
    # same way a chain-of-thought rubric does for absolute scoring.
    steps: Sequence[str] = ()

    def __post_init__(self) -> None:
        if not self.criteria.strip():
            raise ValueError("criteria text must not be empty")
        if EvaluationParam.OUTPUT not in self.evaluation_params:
            raise ValueError("evaluation_params must include OUTPUT")

    @property
    def reference_based(self) -> bool:
        return EvaluationParam.EXPECTED_OUTPUT in self.evaluation_params

    def render_steps(self) -> str:
        if not self.steps:
            return ""
        lines = "\n".join(f"{i}. {s}" for i, s in enumerate(self.steps, start=1))
        return f"\nFollow these steps:\n{lines}\n"


HELPFULNESS = ComparisonCriteria(
    name="helpfulness",
    criteria=(
        "Pick the response that most directly and completely answers the "
        "user's question. Prefer a response that resolves the request over one "
        "that restates it, asks for clarification it does not need, or hedges."
    ),
    steps=(
        "Identify what the user actually needs.",
        "Check which response supplies it without the user having to ask again.",
        "Break ties in favour of the response that is easier to act on.",
    ),
)

CONCISENESS = ComparisonCriteria(
    name="conciseness",
    criteria=(
        "Pick the response that conveys the same information in fewer words. "
        "Padding, restated questions and filler preambles count against a "
        "response; dropping information the user asked for is worse than "
        "being long."
    ),
)

FAITHFULNESS = ComparisonCriteria(
    name="faithfulness",
    criteria=(
        "Pick the response that agrees most closely with the expected output. "
        "Contradicting it is disqualifying; adding correct detail beyond it is "
        "acceptable, and inventing unsupported detail is not."
    ),
    evaluation_params=(
        EvaluationParam.INPUT,
        EvaluationParam.OUTPUT,
        EvaluationParam.EXPECTED_OUTPUT,
    ),
)
