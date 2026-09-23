"""The unit of comparison: one input, several candidate answers.

Absolute scoring evaluates a single output at a time and hands back a number
such as 0.72.  Nobody can act on that: is 0.74 better?  Within noise?  Better
in a way anyone would notice?  An arena test case sidesteps the question by
holding *all* the candidates for one input together, so the judge is never
asked to invent a scale -- only to pick a winner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence


@dataclass(frozen=True)
class Contestant:
    """One system's answer to the shared input."""

    name: str
    output: str
    # Free-form provenance (model id, prompt version, temperature...).  Carried
    # through to the report so a win can be traced to a configuration.
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ArenaTestCase:
    """One input plus every contestant's response to it.

    ``expected_output`` is optional.  Supplying it turns the evaluation from
    referenceless ("which of these is more helpful?") into reference-based
    ("which of these is closer to this known-good answer?").
    """

    input: str
    contestants: Sequence[Contestant]
    expected_output: Optional[str] = None
    context: Optional[str] = None

    def __post_init__(self) -> None:
        if len(self.contestants) < 2:
            raise ValueError("an arena needs at least two contestants")
        names = [c.name for c in self.contestants]
        if len(set(names)) != len(names):
            raise ValueError(f"contestant names must be unique, got {names}")

    @property
    def names(self) -> List[str]:
        return [c.name for c in self.contestants]

    def output_for(self, name: str) -> str:
        for contestant in self.contestants:
            if contestant.name == name:
                return contestant.output
        raise KeyError(name)

    @classmethod
    def from_mapping(
        cls,
        input: str,
        outputs: Dict[str, str],
        expected_output: Optional[str] = None,
        context: Optional[str] = None,
    ) -> "ArenaTestCase":
        """Convenience constructor for the common ``{name: output}`` shape."""
        return cls(
            input=input,
            contestants=[Contestant(name=n, output=o) for n, o in outputs.items()],
            expected_output=expected_output,
            context=context,
        )


def validate_suite(cases: Iterable[ArenaTestCase]) -> List[ArenaTestCase]:
    """Check that every case rates the same roster.

    Ranking across cases only means something if each contestant answered every
    input; otherwise a system can look strong purely by having skipped the hard
    ones.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("empty suite")
    roster = set(cases[0].names)
    for index, case in enumerate(cases[1:], start=1):
        if set(case.names) != roster:
            raise ValueError(
                f"case {index} has roster {sorted(case.names)}, expected {sorted(roster)}"
            )
    return cases
