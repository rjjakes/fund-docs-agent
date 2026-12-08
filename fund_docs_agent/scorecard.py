"""Builds the scorecard of an evaluation run from the traces saved in its folder."""
import json
import os
from collections import Counter
from pathlib import Path

from fund_docs_agent import paths
from fund_docs_agent.model import MODELS
from fund_docs_agent.scoring import key_text


def _model_rows(results: list[dict], models: list[str]) -> list[str]:
    """Returns one line per model: answers right, declined and wrong, quotes checked, and tokens."""
    lines = [f"{'model':18} {'right':>6} {'declined':>9} {'wrong':>6} {'quotes on page':>15} {'tokens in':>10} {'out':>8}"]
    for model_key in models:
        model_results = [r for r in results if r['model'] == MODELS[model_key]]
        verdicts = Counter(r['verdict'] for r in model_results)
        quotes = [check for r in model_results for check in r['sources_checked']]
        tokens_in = sum(r['total']['input'] + r['total']['write'] + r['total']['read'] for r in model_results)
        tokens_out = sum(r['total']['output'] for r in model_results)
        # A run that ended without an answer counts as wrong.
        wrong = verdicts['wrong'] + verdicts['no answer']
        lines.append(f"{MODELS[model_key]:18} {verdicts['right']:>4}/{len(model_results)} {verdicts['declined']:>9} {wrong:>6} "
                     f"{sum(check['on_page'] and check['returned'] for check in quotes):>9}/{len(quotes):<5} {tokens_in:>10,} {tokens_out:>8,}")
    return lines


def _confidence_rows(results: list[dict], models: list[str]) -> list[str]:
    """Returns, for each model, how many answers were right at each stated confidence."""
    lines = ['', 'Right by stated confidence:']
    for model_key in models:
        model_results = [r for r in results if r['model'] == MODELS[model_key]]
        parts = []
        for level in ('high', 'medium', 'low'):
            at_level = [r for r in model_results if (r['answer'] or {}).get('confidence') == level]
            if at_level:
                parts.append(f"{level} {sum(r['verdict'] == 'right' for r in at_level)}/{len(at_level)}")
        lines.append(f"  {MODELS[model_key]:18} " + (', '.join(parts) or '-'))
    return lines


def _miss_rows(results: list[dict], questions: list[dict]) -> list[str]:
    """Returns every answer that was not right, with its question, what it gave and the ground truth."""
    misses = [r for r in results if r['verdict'] != 'right']
    lines = ['', f"Every answer that was not right ({len(misses)}):" if misses else 'Every answer was right.']
    by_id = {question['id']: question for question in questions}
    for r in sorted(misses, key=lambda r: (r['id'], r['model'], r.get('rep', 1))):
        answer = r['answer'] or {}
        lines += [f"- {r['id']} {r['model']} run {r.get('rep', 1)}: {r['verdict']} (confidence {answer.get('confidence', '-')})",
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
    return [json.loads(path.read_text(encoding='utf-8')) for path in sorted(folder.glob('*.json'))]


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
