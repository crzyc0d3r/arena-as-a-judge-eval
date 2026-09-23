#!/usr/bin/env python3
"""Run a small arena end to end with the offline heuristic judge.

No API key, no network.  Swap in ``OpenAIJudge`` for a real evaluation:

    from arena import OpenAIJudge
    tournament = Tournament(OpenAIJudge(model="o4-mini"), HELPFULNESS)
"""

from __future__ import annotations

from arena import ArenaTestCase, Tournament, render_markdown
from arena.criteria import CONCISENESS, HELPFULNESS
from arena.judge import HeuristicJudge

SUITE = [
    ArenaTestCase.from_mapping(
        input="How do I rotate a database password without downtime?",
        outputs={
            "baseline": (
                "You should rotate the database password carefully. Rotating a "
                "password without downtime is possible with planning."
            ),
            "prompt-v2": (
                "Add the new password as a second valid credential, deploy the "
                "application with the new password, confirm every instance has "
                "reconnected, then revoke the old password. Two credentials are "
                "valid during the overlap, so no connection is dropped."
            ),
            "prompt-v3": (
                "Create the new credential, roll it out, verify, revoke the old one."
            ),
        },
    ),
    ArenaTestCase.from_mapping(
        input="What does a database connection pool do?",
        outputs={
            "baseline": (
                "A database connection pool is a pool of database connections "
                "that your application uses to connect to the database."
            ),
            "prompt-v2": (
                "A connection pool keeps a set of open database connections and "
                "hands them out to requests, so the application avoids paying the "
                "handshake cost on every query and the database is protected from "
                "unbounded concurrent connections."
            ),
            "prompt-v3": "It reuses open database connections instead of opening new ones.",
        },
    ),
]


def main() -> None:
    judge = HeuristicJudge()
    for criteria in (HELPFULNESS, CONCISENESS):
        result = Tournament(judge, criteria).run(SUITE)
        print(render_markdown(result))
        print()

    print(
        "Note: HeuristicJudge scores word overlap with the question, so under "
        "'helpfulness' it rewards the response that parrots the prompt back. "
        "That is the point of the demo -- the tournament machinery is sound, "
        "the judge is not. Use OpenAIJudge for a real evaluation."
    )


if __name__ == "__main__":
    main()
