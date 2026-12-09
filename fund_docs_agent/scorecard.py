"""Builds the scorecard of an evaluation run from the traces saved in its folder."""
import json
import os
from collections import Counter
from pathlib import Path

from fund_docs_agent import paths
from fund_docs_agent.model import MODELS
from fund_docs_agent.scoring import abstained, key_text, outcome


def _model_rows(results: list[dict], models: list[str]) -> list[str]:
    """Returns one line per model: how many answers it was asked for, its answers in four groups by match and abstention, runs with no answer, quotes checked, and tokens."""
    lines = [f"{'':18} {'':7} {'answered':^17} {'abstained':^17}".rstrip(),
             f"{'model':18} {'answers':>7} {'match':>7} {'no match':>9} {'match':>7} {'no match':>9} {'no answer':>10} {'quotes on page':>15} {'tokens in':>10} {'out':>8}"]
    for model_key in models:
        model_results = [r for r in results if r['model'] == MODELS[model_key]]
        # A run that ended without an answer neither answered nor abstained, so it is counted on its own.
        groups = Counter((r['abstained'], r['match']) for r in model_results if r['answer'] is not None)
        no_answer = sum(1 for r in model_results if r['answer'] is None)
        quotes = [check for r in model_results for check in r['sources_checked']]
        tokens_in = sum(r['total']['input'] + r['total']['write'] + r['total']['read'] for r in model_results)
        tokens_out = sum(r['total']['output'] for r in model_results)
        lines.append(f"{MODELS[model_key]:18} {len(model_results):>7} {groups[False, True]:>7} {groups[False, False]:>9} {groups[True, True]:>7} {groups[True, False]:>9} {no_answer:>10} "
                     f"{sum(check['on_page'] and check['returned'] for check in quotes):>9}/{len(quotes):<5} {tokens_in:>10,} {tokens_out:>8,}")
    return lines


def _confidence_rows(results: list[dict], models: list[str]) -> list[str]:
    """Returns, for each model, how many answers matched at each stated confidence."""
    lines = ['', 'Answers that match, by stated confidence:']
    for model_key in models:
        model_results = [r for r in results if r['model'] == MODELS[model_key]]
        parts = []
        for level in ('high', 'medium', 'low'):
            at_level = [r for r in model_results if (r['answer'] or {}).get('confidence') == level]
            if at_level:
                parts.append(f"{level} {sum(r['match'] for r in at_level)}/{len(at_level)}")
        lines.append(f"  {MODELS[model_key]:18} " + (', '.join(parts) or '-'))
    return lines


def _miss_rows(results: list[dict], questions: list[dict]) -> list[str]:
    """Returns every answer that did not match, with its question, what it gave and the ground truth."""
    misses = [r for r in results if not r['match']]
    lines = ['', f"Every answer that did not match ({len(misses)}):" if misses else 'Every answer matched.']
    by_id = {question['id']: question for question in questions}
    for r in sorted(misses, key=lambda r: (r['id'], r['model'], r.get('rep', 1))):
        answer = r['answer'] or {}
        lines += [f"- {r['id']} {r['model']} run {r.get('rep', 1)}: {outcome(r)} (confidence {answer.get('confidence', '-')})",
                  f"    question: {by_id[r['id']]['text']}",
                  f"    given:    {r['given']}",
                  f"    key:      {key_text(by_id[r['id']])}",
                  f"    answer:   {str(answer.get('answer_text', r['stop']))[:400]}"]
    return lines


def _unchecked_rows(results: list[dict]) -> list[str]:
    """Returns the funds in each question's scope that its answer did not list as checked."""
    if not any(r['funds_not_checked'] for r in results):
        return []
    lines = ['', 'Funds in scope that the answer did not list as checked:']
    for r in sorted(results, key=lambda r: (r['id'], r['model'], r.get('rep', 1))):
        if r['funds_not_checked']:
            lines.append(f"  {r['id']} {r['model']} run {r.get('rep', 1)}: {', '.join(r['funds_not_checked'])}")
    return lines


def load_traces(stamp: str) -> list[dict]:
    """Returns the traces saved in runs/eval/<stamp>/, in order of file name, or none if there is no such folder."""
    folder = Path(paths.RUNS) / 'eval' / stamp
    return [_with_both_results(json.loads(path.read_text(encoding='utf-8'))) for path in sorted(folder.glob('*.json'))]


def _with_both_results(trace: dict) -> dict:
    """Adds match and abstained to a trace saved when each answer had one label: right, declined, wrong or no answer."""
    if 'match' not in trace:
        # "Right" meant that the facts matched, whether or not the agent abstained, and the saved answer says whether it did.
        trace['match'] = trace['verdict'] == 'right'
        trace['abstained'] = abstained(trace.get('answer'))
    return trace


def scorecard(stamp: str, questions: list[dict], question_path=paths.QUESTIONS) -> None:
    """Prints the scorecard of the run saved in runs/eval/<stamp>/ and writes it to scorecard.txt in that folder."""
    results = load_traces(stamp)
    models = [key for key, model_id in MODELS.items() if any(r['model'] == model_id for r in results)]
    asked = [question for question in questions if any(r['id'] == question['id'] for r in results)]
    lines = [f"Test set: {len(asked)} questions ({os.path.relpath(question_path, paths.ROOT)}). Facts scored by script against the ground truth.",
             f"Run {stamp}: {len(results)} answers, {round(sum(r['seconds'] for r in results))} s of model time.", '']
    lines += _model_rows(results, models)
    lines += _confidence_rows(results, models)
    lines += _miss_rows(results, asked)
    lines += _unchecked_rows(results)
    text = '\n'.join(lines)
    print('\n' + text)
    path = os.path.join(paths.RUNS, 'eval', stamp, 'scorecard.txt')
    open(path, 'w', encoding='utf-8').write(text + '\n')
    print('\nTraces and scorecard saved in', os.path.relpath(os.path.dirname(path), paths.ROOT))
