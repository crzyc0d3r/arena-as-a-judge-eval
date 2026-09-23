"""Run every pair, both ways, and turn the wins into a ranking.

Three things make the difference between a tournament and a pile of pairwise
calls:

*Position swapping.*  LLM judges have a measurable preference for whichever
answer they read first.  Every pair is therefore played twice with the sides
exchanged, and the second verdict is flipped back before counting.  A pair that
disagrees with itself is recorded as a tie and counted as position bias -- a
number worth watching, because a high rate means the judge is reading order,
not content.

*Aggregation.*  Win rate alone is fine for two contestants and misleading for
five, since it ignores who you beat.  A Bradley-Terry strength is fitted
alongside it, which does not.

*Consistency.*  Intransitive triples (A beats B beats C beats A) are counted
and reported.  They are not an error, but a suite full of them is not measuring
a stable preference.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .case import ArenaTestCase, validate_suite
from .criteria import ComparisonCriteria
from .judge import TIE, Judge, Verdict


@dataclass(frozen=True)
class Matchup:
    """One resolved head-to-head, after both orderings were played."""

    case_index: int
    left: str
    right: str
    winner: Optional[str]  # contestant name, or None for a tie
    position_bias: bool
    verdicts: Tuple[Verdict, Verdict]


@dataclass
class TournamentResult:
    criteria: str
    contestants: List[str]
    matchups: List[Matchup] = field(default_factory=list)
    wins: Dict[str, int] = field(default_factory=dict)
    losses: Dict[str, int] = field(default_factory=dict)
    ties: Dict[str, int] = field(default_factory=dict)
    strength: Dict[str, float] = field(default_factory=dict)

    @property
    def decisive_matchups(self) -> int:
        return sum(1 for m in self.matchups if m.winner is not None)

    @property
    def position_bias_rate(self) -> float:
        """Share of pairs whose verdict flipped when the sides were swapped."""
        if not self.matchups:
            return 0.0
        return sum(1 for m in self.matchups if m.position_bias) / len(self.matchups)

    def win_rate(self, name: str) -> float:
        played = self.wins.get(name, 0) + self.losses.get(name, 0)
        return self.wins.get(name, 0) / played if played else 0.0

    def ranking(self) -> List[Tuple[str, float, float]]:
        """``(name, win_rate, strength)`` ordered best first."""
        rows = [
            (name, self.win_rate(name), self.strength.get(name, 0.0))
            for name in self.contestants
        ]
        return sorted(rows, key=lambda r: (r[2], r[1]), reverse=True)

    def head_to_head(self) -> Dict[Tuple[str, str], int]:
        table: Dict[Tuple[str, str], int] = {}
        for m in self.matchups:
            if m.winner is None:
                continue
            loser = m.right if m.winner == m.left else m.left
            key = (m.winner, loser)
            table[key] = table.get(key, 0) + 1
        return table

    def intransitive_triples(self) -> List[Tuple[str, str, str]]:
        """Triples where the head-to-head record forms a cycle."""
        beats = self.head_to_head()

        def dominates(x: str, y: str) -> bool:
            return beats.get((x, y), 0) > beats.get((y, x), 0)

        cycles = []
        for a, b, c in itertools.combinations(self.contestants, 3):
            for x, y, z in ((a, b, c), (a, c, b)):
                if dominates(x, y) and dominates(y, z) and dominates(z, x):
                    cycles.append((x, y, z))
        return cycles


class Tournament:
    """Round-robin arena evaluation over a suite of test cases."""

    def __init__(self, judge: Judge, criteria: ComparisonCriteria) -> None:
        self.judge = judge
        self.criteria = criteria

    def run(self, cases: Iterable[ArenaTestCase]) -> TournamentResult:
        cases = validate_suite(cases)
        names = cases[0].names
        result = TournamentResult(criteria=self.criteria.name, contestants=list(names))
        for name in names:
            result.wins[name] = 0
            result.losses[name] = 0
            result.ties[name] = 0

        for index, case in enumerate(cases):
            for left, right in itertools.combinations(names, 2):
                matchup = self._play(index, case, left, right)
                result.matchups.append(matchup)
                if matchup.winner is None:
                    result.ties[left] += 1
                    result.ties[right] += 1
                else:
                    loser = right if matchup.winner == left else left
                    result.wins[matchup.winner] += 1
                    result.losses[loser] += 1

        result.strength = bradley_terry(names, result.head_to_head())
        return result

    def _play(
        self, index: int, case: ArenaTestCase, left: str, right: str
    ) -> Matchup:
        kwargs = dict(
            input=case.input,
            criteria=self.criteria,
            expected_output=case.expected_output,
            context=case.context,
        )
        # Round 1: left is A.  Round 2: right is A, then flip the verdict back
        # into left/right terms so the two are directly comparable.
        first = self.judge.compare(
            output_a=case.output_for(left), output_b=case.output_for(right), **kwargs
        )
        second = self.judge.compare(
            output_a=case.output_for(right), output_b=case.output_for(left), **kwargs
        ).flipped()

        if first.winner == second.winner and first.winner != TIE:
            winner = left if first.winner == "A" else right
            return Matchup(index, left, right, winner, False, (first, second))
        # Disagreement between the two orderings, or a tie from either side,
        # is not a win for anyone.
        biased = first.winner != second.winner and TIE not in (
            first.winner,
            second.winner,
        )
        return Matchup(index, left, right, None, biased, (first, second))


def bradley_terry(
    names: Sequence[str],
    head_to_head: Dict[Tuple[str, str], int],
    iterations: int = 200,
    tolerance: float = 1e-9,
) -> Dict[str, float]:
    """Fit Bradley-Terry strengths by minorisation-maximisation.

    Win rate treats every opponent as equal.  Bradley-Terry does not: beating
    the strongest contestant counts for more than beating the weakest, which is
    what you want as soon as the roster is larger than two.  Returned strengths
    are log-scale and centred on zero, so positive means above average.
    """
    names = list(names)
    if not names:
        return {}
    # One phantom win and loss against a neutral opponent keeps an undefeated
    # or winless contestant from running off to infinity.
    prior = 0.5
    p = {n: 1.0 for n in names}
    wins = {n: sum(v for (w, _), v in head_to_head.items() if w == n) for n in names}

    for _ in range(iterations):
        new = {}
        for n in names:
            denom = prior / (p[n] + 1.0)
            for m in names:
                if m == n:
                    continue
                games = head_to_head.get((n, m), 0) + head_to_head.get((m, n), 0)
                if games:
                    denom += games / (p[n] + p[m])
            new[n] = (wins[n] + prior) / denom if denom else p[n]
        scale = sum(new.values()) / len(new) or 1.0
        new = {n: v / scale for n, v in new.items()}
        delta = max(abs(new[n] - p[n]) for n in names)
        p = new
        if delta < tolerance:
            break

    mean_log = sum(math.log(v) for v in p.values()) / len(p)
    return {n: round(math.log(v) - mean_log, 4) for n, v in p.items()}
