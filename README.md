# fund-docs-agent

An AI engineering sandbox to demo retrival with citation verification and full tracing, evals that expose misleading metrics, and confidence calibration.

You ask a question about [Artemis funds](https://www.artemisfunds.com/resources/literature/) in plain English, and an agent answers it from the funds' own documents: six annual reports and 43 key investor documents. It can only see them through a search tool, with six searches per question. Each answer gives the lines it used and the pages they're on, how confident the agent is and why. 

It's built to show three things that demos usually hide: 

- where each figure came from
- when a score makes the agent look better than it is
- how far to trust an answer. 

So, every quoted line is checked against the page it cites, and that page is checked against the pages the searches actually returned. Each answer is scored on two separate results: whether its facts match the ground truth, and whether the agent abstained by saying the pages didn't let it answer. The scorecard counts the answers in those four groups, counts the runs that ended without an answer on their own, lists each answer that didn't match next to the expected one, and shows how often the answers matched at each confidence level.

## Setup

You need [uv](https://docs.astral.sh/uv/) and access to the Claude API: sign in with `ant auth login`, or set `ANTHROPIC_API_KEY`.

```bash
uv sync
./download_pdfs.sh
uv run build-index
uv run pytest
```

`download_pdfs.sh` puts the PDFs in `data/pdfs/`, and `build-index` turns them into page text in `data/index.json`. The tests use a fake model, so they don't need the API.

Then ask it something:

```bash
uv run fund-docs ask "Which Artemis fund had the highest operating charges?"
```

## Seeing each step

Runs can be sent to [langfuse-lite](https://pypi.org/project/langfuse-lite/), a local trace viewer that comes with the dev dependencies. Start it in one terminal:

```bash
uv run langfuse-lite serve
```

Then, in another, point the agent at it and ask or eval as usual:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:3000/api/public/otel
uv run fund-docs ask "Which Artemis fund had the highest operating charges?"
```

Open http://localhost:3000. Each question is one trace: every request to Claude with its tokens, every search with what it returned, and the answer. An eval's traces also carry both results (match and abstained) and the quote checks, and they share a session named after the run's folder in `runs/eval/`. The viewer keeps them in `.langfuse/`, which git ignores. If the variable isn't set, nothing is sent.

## Getting the same results

Every scored run is kept in `runs/eval/`. The first two are the starting point that later changes are measured against:

- `runs/eval/20261208-155517`: the 8 questions in `evals/questions.json`, once each
- `runs/eval/20261208-155631`: the 25 questions now in `evals/development.json`, twice each. At the time they were the held-out set, in `evals/heldout.json`, and no change to the agent had been chosen from them.

To run them again:

```bash
uv run check-ground-truth
uv run fund-docs eval
uv run fund-docs eval --questions evals/development.json --reps 2
```

`check-ground-truth` checks that every expected figure is on its page in your copy of the index. With `--questions <file>`, it checks only that file, which can be anywhere and must give its evidence lines the way `evals/development.json` does. The two `eval` runs ask every question on Haiku 5.5 and Sonnet 5.5, which is 116 answers. They're paid API calls: last time they used about 8.5 million tokens in and 340,000 out.

Your scores won't match exactly, because the models don't give the same answer every time. Your documents will match, though: the download script checks each PDF against its SHA-256 hash in `documents.txt`, and stops if Artemis has replaced one since.

## The pass mark

After a change, run the eval again and check the new run against an earlier one:

```bash
uv run fund-docs gate <new run> --against 20261208-155631
```

Both are folder names in `runs/eval/`. The two runs must have the same models and the same questions.

The gate gives each question a score: the share of its answers that match the ground truth.

It scores entire questions because two answers to the same question are not independent. It then compares the two runs question by question (as per [Miller 2024, §4.2](https://arxiv.org/abs/2411.00640)) with an exact permutation test. If the change to the code made no difference, each question's change would be as likely to have gone the other way, by the same amount.

The gate compares two runs instead of checking a fixed score, because the models give different answers each time. In the held-out baseline, Sonnet's answers matched the ground truth on 21 of the 25 questions the first time and on 16 of 25 the second, with exactly the same code. 

Its limits:

- With 25 questions, a model fails only if at least 5 questions do worse when none does better.
- Unchanged code can still fail: with two models, up to about 1 run in 10.
- Scores change from one day to the next, so compare with a run of the old code made on the same day ([Anthropic's guide to improving an app against an eval, line 221](https://github.com/anthropics/skills/blob/c82f95bc9d46711013adb11f692bcd915f559ce0/skills/claude-api/shared/evals/eval-hillclimb.md#L221)).
