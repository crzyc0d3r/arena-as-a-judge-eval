"""Pairwise, arena-style evaluation of LLM outputs."""

from .case import ArenaTestCase, Contestant
from .criteria import ComparisonCriteria, EvaluationParam
from .judge import HeuristicJudge, Judge, OpenAIJudge, Verdict
from .report import render_markdown
from .tournament import Tournament, TournamentResult

__all__ = [
    "ArenaTestCase",
    "Contestant",
    "ComparisonCriteria",
    "EvaluationParam",
    "Judge",
    "HeuristicJudge",
    "OpenAIJudge",
    "Verdict",
    "Tournament",
    "TournamentResult",
    "render_markdown",
]
