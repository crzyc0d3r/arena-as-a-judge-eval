# arena-as-a-judge-eval

A pairwise evaluation harness for LLM outputs. Instead of scoring one response
at a time, it plays candidates against each other and produces a ranking you
can act on.

## What it does and why

Absolute LLM-as-a-judge scoring hands back a number: prompt A scores 0.72,
prompt B scores 0.74. Nobody can act on that. Is 0.74 better? Better in a way a
user would notice? Within run-to-run noise? Classical ML did not have this
problem — accuracy, F1 and RMSE are anchored to something real — but "rate this
answer 0 to 10" is a scale the judge invents fresh on every call, and it drifts.

Arena evaluation removes the scale. The judge only ever answers *which of these
two is better*, under a definition of "better" that you wrote down. Relative
comparison is far more stable than absolute scoring, and the resulting wins
aggregate into a ranking with real meaning.

Getting that right takes more than looping over pairs, which is what this
repository is:

- **Position bias is measured, not ignored.** Judges favour whichever answer
  they read first. Every pair is played twice with the sides swapped; a pair
  that disagrees with itself scores no win for anyone and is counted as bias.
  A high bias rate is reported as a warning, because it means the judge is
  reading order rather than content.
- **Ranking uses Bradley-Terry, not just win rate.** Win rate treats every
  opponent as equal, so a contestant that only ever beat the weakest entry
  looks as good as one that beat the strongest. Bradley-Terry strengths fix
  that as soon as the roster is larger than two.
- **Contestants are anonymised.** The judge sees "Response A" and "Response B",
  never a model name, so reputation cannot buy a win.
- **Consistency is checked.** Intransitive triples (A > B > C > A) are counted
  and surfaced. A suite full of them is not measuring a stable preference.
- **It runs offline.** `HeuristicJudge` makes the whole pipeline testable with
  no API key; swap in `OpenAIJudge` for a real run.

Evaluation can be referenceless ("which is more helpful?") or reference-based
(supply `expected_output` and use criteria that request it). The judge is only
shown the fields the criteria declare, so a reference cannot leak into a
referenceless comparison.

## Architecture

```mermaid
flowchart TD
    subgraph Inputs
      A["ArenaTestCase<br/>input + N contestants<br/>(optional expected_output)"]
      B["ComparisonCriteria<br/>plain-English 'better'<br/>+ evaluation_params"]
    end
    A --> C["Tournament.run()<br/>validate_suite()"]
    B --> C
    C --> D["for each case,<br/>for each pair"]
    D --> E["round 1: left as A"]
    D --> F["round 2: right as A"]
    E --> G["build_prompt()<br/>shows only permitted fields"]
    F --> G
    G --> H{"Judge.compare()"}
    H --> I["HeuristicJudge<br/>offline, deterministic"]
    H --> J["OpenAIJudge<br/>/chat/completions"]
    I --> K["parse_verdict()<br/>A / B / tie"]
    J --> K
    K --> L{"do both orderings<br/>agree?"}
    L -->|"yes"| M["record a win"]
    L -->|"no"| N["no win<br/>flag position bias"]
    M --> O["TournamentResult<br/>W / L / T, head-to-head"]
    N --> O
    O --> P["bradley_terry()<br/>MM fit, log strengths"]
    P --> Q["render_markdown()<br/>ranking + warnings"]
```

## Code map

| File | Responsibility |
|---|---|
| `arena/case.py` | `Contestant` and `ArenaTestCase` — one input with every candidate answer to it, plus optional `expected_output` and `context`. Rejects single-contestant arenas and duplicate names at construction. `validate_suite` enforces that every case rates the same roster, so a system cannot look strong by skipping the hard inputs. |
| `arena/criteria.py` | `ComparisonCriteria` — the editorial decision of the suite, written as prose, with `evaluation_params` controlling which fields the judge may see and optional `steps` acting as a rubric. Ships `HELPFULNESS`, `CONCISENESS` and the reference-based `FAITHFULNESS`. |
| `arena/judge.py` | The `Judge` protocol and its two implementations. `build_prompt` renders the anonymised A/B prompt honouring `evaluation_params`; `parse_verdict` extracts a verdict from a possibly-chatty reply and returns a tie rather than guessing; `Verdict.flipped()` re-expresses a result after a side swap. `HeuristicJudge` is the offline stand-in, `OpenAIJudge` calls any OpenAI-compatible endpoint. |
| `arena/tournament.py` | `Tournament.run` plays round-robin with both orderings and resolves each pair into a `Matchup`. `TournamentResult` holds W/L/T, the head-to-head table, `position_bias_rate` and `intransitive_triples()`. `bradley_terry` fits opponent-weighted strengths by minorisation-maximisation, with a small prior so an undefeated contestant stays finite. |
| `arena/report.py` | `render_markdown` — ranking table, head-to-head table, consistency warnings, and an explicit caveat when the position-bias rate exceeds 20%. |
| `demo.py` | Two criteria over the same suite, showing that the ranking flips when the definition of "better" changes. Runs offline. |
| `tests/test_arena.py` | Case and criteria validation, reference leakage, verdict parsing, both-orderings guarantee, a first-position-always judge producing zero winners, Bradley-Terry opponent weighting, cycle detection, report warnings. |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python demo.py     # offline, no API key
pytest -q
```

The demo deliberately shows the offline judge failing: `HeuristicJudge` scores
word overlap with the question, so under `helpfulness` it rewards the response
that parrots the prompt back. The tournament machinery is what is being
demonstrated, not the judge.

For a real evaluation, supply a strong judge model:

```python
from arena import ArenaTestCase, OpenAIJudge, Tournament, render_markdown
from arena.criteria import HELPFULNESS

suite = [
    ArenaTestCase.from_mapping(
        input="How do I rotate a database password without downtime?",
        outputs={"prompt-v1": "...", "prompt-v2": "...", "prompt-v3": "..."},
    ),
]

result = Tournament(OpenAIJudge(model="o4-mini"), HELPFULNESS).run(suite)
print(render_markdown(result))
```

```bash
export OPENAI_API_KEY=...   # read at call time; never written to disk
```

Point `OpenAIJudge` at a local server (`base_url="http://localhost:11434/v1"`)
to run the whole evaluation on your own machine.

### Writing your own criteria

```python
from arena.criteria import ComparisonCriteria, EvaluationParam

POLITENESS = ComparisonCriteria(
    name="politeness",
    criteria="Pick the response a frustrated customer would find less abrasive.",
    steps=("Look for blame directed at the user.", "Prefer an offer of help."),
    evaluation_params=(EvaluationParam.INPUT, EvaluationParam.OUTPUT),
)
```

Add `EvaluationParam.EXPECTED_OUTPUT` to make it reference-based, and set
`expected_output` on the test cases.

### Reading the output

- **Position-bias rate** first. Above ~20%, the ranking is weak evidence; the
  criteria are probably too vague to discriminate.
- **Strength** over win rate when there are more than two contestants.
- **Intransitive triples** mean the preference is not stable — usually a sign
  the criteria mix two incompatible goals (for example brevity and completeness).
- **Decisive matchups** well below the total means the judge is returning ties
  or contradicting itself; scale the suite up before trusting small gaps.

## Cost

A round-robin run is `cases x C(n,2) x 2` judge calls: 3 contestants over 20
cases is 120 calls. Start with a small suite and a cheap judge while tuning the
criteria, then re-run the final comparison with a stronger one.

## Related work

- [confident-ai/deepeval](https://github.com/confident-ai/deepeval) — the
  open-source evaluation framework whose Arena G-Eval metric this pattern comes
  from.
- [Arena G-Eval documentation](https://deepeval.com/docs/metrics-arena-g-eval)
- [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634)
  — the absolute-scoring algorithm that arena comparison adapts.
