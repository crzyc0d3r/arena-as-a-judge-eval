"""Turn a tournament result into something a human reads in ten seconds."""

from __future__ import annotations

from typing import List

from .tournament import TournamentResult


def render_markdown(result: TournamentResult) -> str:
    lines: List[str] = [
        f"# Arena evaluation: {result.criteria}",
        "",
        f"- contestants: {len(result.contestants)}",
        f"- matchups played: {len(result.matchups)} "
        f"({result.decisive_matchups} decisive)",
        f"- position-bias rate: {result.position_bias_rate:.1%}",
        "",
        "## Ranking",
        "",
        "| # | contestant | win rate | strength | W | L | T |",
        "|---|---|---|---|---|---|---|",
    ]
    for rank, (name, win_rate, strength) in enumerate(result.ranking(), start=1):
        lines.append(
            f"| {rank} | {name} | {win_rate:.1%} | {strength:+.3f} | "
            f"{result.wins.get(name, 0)} | {result.losses.get(name, 0)} | "
            f"{result.ties.get(name, 0)} |"
        )

    table = result.head_to_head()
    if table:
        lines += ["", "## Head to head", "", "| winner | loser | wins |", "|---|---|---|"]
        for (winner, loser), count in sorted(
            table.items(), key=lambda kv: kv[1], reverse=True
        ):
            lines.append(f"| {winner} | {loser} | {count} |")

    cycles = result.intransitive_triples()
    if cycles:
        lines += ["", "## Consistency warnings", ""]
        for a, b, c in cycles:
            lines.append(f"- intransitive: {a} > {b} > {c} > {a}")

    if result.position_bias_rate > 0.2:
        lines += [
            "",
            "> The judge changed its mind on more than a fifth of pairs when the "
            "sides were swapped. Treat this ranking as weak evidence and "
            "tighten the criteria before acting on it.",
        ]
    return "\n".join(lines) + "\n"
