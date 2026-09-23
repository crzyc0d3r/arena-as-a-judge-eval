"""Tests for case validation, judging, position bias and aggregation."""

from __future__ import annotations

import pytest

from arena.case import ArenaTestCase, Contestant, validate_suite
from arena.criteria import (
    CONCISENESS,
    FAITHFULNESS,
    HELPFULNESS,
    ComparisonCriteria,
    EvaluationParam,
)
from arena.judge import HeuristicJudge, Verdict, build_prompt, parse_verdict
from arena.report import render_markdown
from arena.tournament import Tournament, bradley_terry


def case(**outputs) -> ArenaTestCase:
    return ArenaTestCase.from_mapping(input="the question", outputs=outputs)


# --- test cases -------------------------------------------------------------


def test_a_single_contestant_is_not_an_arena():
    with pytest.raises(ValueError, match="at least two"):
        ArenaTestCase(input="q", contestants=[Contestant("only", "x")])


def test_duplicate_contestant_names_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        ArenaTestCase(
            input="q", contestants=[Contestant("a", "x"), Contestant("a", "y")]
        )


def test_suite_roster_must_match_across_cases():
    with pytest.raises(ValueError, match="roster"):
        validate_suite([case(a="1", b="2"), case(a="1", c="2")])


# --- criteria ---------------------------------------------------------------


def test_criteria_must_show_the_output():
    with pytest.raises(ValueError, match="OUTPUT"):
        ComparisonCriteria(
            name="x", criteria="y", evaluation_params=(EvaluationParam.INPUT,)
        )


def test_reference_based_flag():
    assert FAITHFULNESS.reference_based
    assert not HELPFULNESS.reference_based


def test_prompt_hides_fields_the_criteria_did_not_request():
    prompt = build_prompt(
        input="q",
        output_a="a",
        output_b="b",
        criteria=HELPFULNESS,
        expected_output="SECRET-REFERENCE",
    )
    assert "SECRET-REFERENCE" not in prompt
    assert "RESPONSE A" in prompt and "RESPONSE B" in prompt


def test_prompt_includes_reference_when_requested():
    prompt = build_prompt(
        input="q",
        output_a="a",
        output_b="b",
        criteria=FAITHFULNESS,
        expected_output="SECRET-REFERENCE",
    )
    assert "SECRET-REFERENCE" in prompt


# --- verdict parsing --------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"winner": "A", "reason": "clearer"}', "A"),
        ('Sure!\n```json\n{"winner":"b"}\n```', "B"),
        ('{"winner": "draw"}', "tie"),
        ("I prefer Response B overall.", "B"),
        ("hopeless gibberish", "tie"),
    ],
)
def test_parse_verdict(text, expected):
    assert parse_verdict(text).winner == expected


def test_unparseable_reply_has_zero_confidence():
    assert parse_verdict("hopeless gibberish").confidence == 0.0


def test_verdict_rejects_nonsense_winner():
    with pytest.raises(ValueError):
        Verdict("C")


def test_flipping_a_verdict():
    assert Verdict("A").flipped().winner == "B"
    assert Verdict("tie").flipped().winner == "tie"


# --- tournament -------------------------------------------------------------


def test_conciseness_ranks_the_shortest_answer_first():
    suite = [
        case(
            terse="short answer",
            middling="a somewhat longer answer with more words in it",
            verbose=" ".join(["padding"] * 40),
        )
    ]
    result = Tournament(HeuristicJudge(), CONCISENESS).run(suite)
    assert [name for name, _, _ in result.ranking()] == [
        "terse",
        "middling",
        "verbose",
    ]
    assert result.position_bias_rate == 0.0


def test_every_pair_is_played_in_both_orders():
    played = []

    class Recorder(HeuristicJudge):
        def compare(self, **kwargs):
            played.append((kwargs["output_a"], kwargs["output_b"]))
            return Verdict("A")

    Tournament(Recorder(), HELPFULNESS).run([case(a="AAA", b="BBB")])
    assert played == [("AAA", "BBB"), ("BBB", "AAA")]


def test_a_judge_that_always_picks_the_first_option_yields_no_winner():
    class FirstAlways:
        def compare(self, **kwargs):
            return Verdict("A")

    result = Tournament(FirstAlways(), HELPFULNESS).run([case(a="x", b="y")])
    assert result.decisive_matchups == 0
    assert result.position_bias_rate == 1.0
    assert result.wins == {"a": 0, "b": 0}


def test_a_tie_from_either_side_is_not_a_win():
    class SometimesTie:
        def __init__(self):
            self.calls = 0

        def compare(self, **kwargs):
            self.calls += 1
            return Verdict("A") if self.calls == 1 else Verdict("tie")

    result = Tournament(SometimesTie(), HELPFULNESS).run([case(a="x", b="y")])
    assert result.decisive_matchups == 0
    assert not result.matchups[0].position_bias
    assert result.ties == {"a": 1, "b": 1}


# --- aggregation ------------------------------------------------------------


def test_bradley_terry_rewards_beating_strong_opponents():
    # "giant" beats the strongest rival; "bully" beats only the weakest.
    # Both have the same raw win count.
    strength = bradley_terry(
        ["giant", "strong", "weak", "bully"],
        {
            ("giant", "strong"): 3,
            ("strong", "weak"): 3,
            ("bully", "weak"): 3,
        },
    )
    assert strength["giant"] > strength["bully"]


def test_bradley_terry_is_finite_for_an_undefeated_contestant():
    strength = bradley_terry(["a", "b"], {("a", "b"): 5})
    assert all(abs(v) < 100 for v in strength.values())


def test_intransitive_cycles_are_detected():
    result = Tournament(HeuristicJudge(), HELPFULNESS).run([case(a="x", b="y", c="z")])
    result.matchups.clear()
    from arena.tournament import Matchup

    for winner, left, right in (("a", "a", "b"), ("b", "b", "c"), ("c", "c", "a")):
        result.matchups.append(
            Matchup(0, left, right, winner, False, (Verdict("A"), Verdict("A")))
        )
    assert result.intransitive_triples()


# --- report -----------------------------------------------------------------


def test_report_warns_about_position_bias():
    class FirstAlways:
        def compare(self, **kwargs):
            return Verdict("A")

    result = Tournament(FirstAlways(), HELPFULNESS).run([case(a="x", b="y")])
    report = render_markdown(result)
    assert "position-bias rate: 100.0%" in report
    assert "swapped" in report
