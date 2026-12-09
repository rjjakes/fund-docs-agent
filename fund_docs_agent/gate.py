"""Checks an eval run against an earlier one, question by question, and fails a model whose drop is larger than chance would explain."""
import math
import statistics
import sys
from collections import Counter
from fractions import Fraction

from fund_docs_agent.scorecard import load_traces

# A model fails when its drop would happen by chance less than 1 time in 20. That level is a convention: Fisher took it as a
# convenient limit (Statistical Methods for Research Workers, 1925, chapter III, page 47), and Dror et al. call it an
# arbitrary threshold that is fixed in advance (https://aclanthology.org/P18-1128, section 2.1).
SIGNIFICANCE = 0.05
# The smallest drop a comparison can catch is the one it would catch 8 times in 10. Card et al. report that 80% power
# is often taken as the minimum (https://arxiv.org/abs/2010.06595, figure 3).
POWER = 0.8
NORMAL = statistics.NormalDist()


class NotComparableError(Exception):
    """Raised when a run has no traces, or two runs do not have the same models and questions."""


def load_run(run: str) -> dict:
    """Returns, for each model in a saved eval run, each question's answers: True for an answer that matches the ground truth."""
    traces = load_traces(run)
    if not traces:
        raise NotComparableError(f'no traces in the run folder {run}')
    results = {}
    for trace in traces:
        results.setdefault(trace['model'], {}).setdefault(trace['id'], []).append(trace['match'])
    return results


def permutation_test(differences: list[Fraction]) -> float:
    """The chance of a total change at least this far below zero, if each question's change were as likely to have gone the other way."""
    # This is the exact paired permutation test. Dror et al. give a permutation or bootstrap test for a small test set
    # whose distribution is unknown (https://aclanthology.org/P18-1128, section 3.3 and figure 1). A sign test counts only the direction of
    # each change, and this test also counts its size (section 3.2.2).
    observed = sum(differences)
    # How many of the sign flips give each total, built up one question at a time so that 2^n totals need not be listed.
    totals = Counter({Fraction(0): 1})
    for difference in differences:
        flipped = Counter()
        for total, count in totals.items():
            flipped[total + difference] += count
            flipped[total - difference] += count
        totals = flipped
    return sum(count for total, count in totals.items() if total <= observed) / 2 ** len(differences)


def compare(later: dict, earlier: dict) -> list[dict]:
    """Compares two runs question by question, and returns one result for each model."""
    # A run is compared with an earlier run because a fixed score inside the margin of error would pass or fail by chance.
    # Anthropic's guide to improving an app against an eval gives that margin and says not to set a gate inside it
    # (https://github.com/anthropics/skills/blob/c82f95bc9d46711013adb11f692bcd915f559ce0/skills/claude-api/shared/evals/eval-hillclimb.md, lines 213 and 221).
    if later.keys() != earlier.keys():
        raise NotComparableError(f'the runs have different models: {sorted(later)} and {sorted(earlier)}')
    results = []
    for model_name in sorted(later):
        later_questions, earlier_questions = later[model_name], earlier[model_name]
        if later_questions.keys() != earlier_questions.keys():
            raise NotComparableError(f'the runs have different questions for {model_name}')
        # Each question counts once, by the share of its answers that match, because answers to the same question
        # are not independent (https://arxiv.org/abs/2411.00640, section 3.1). The questions are compared in pairs (section 4.2).
        changes = [_share_matched(later_questions[question_id]) - _share_matched(earlier_questions[question_id]) for question_id in later_questions]
        worse = sum(1 for change in changes if change < 0)
        better = sum(1 for change in changes if change > 0)
        p = permutation_test(changes)
        results.append(dict(model=model_name, worse=worse, better=better, same=len(changes) - worse - better, p=p,
                            passed=p >= SIGNIFICANCE, smallest_drop=_smallest_drop(changes),
                            before=_summary(earlier_questions), now=_summary(later_questions)))
    return results


def _smallest_drop(changes: list[Fraction]) -> float | None:
    """The smallest drop in the share of matching answers that the comparison would catch 8 times in 10, or None if it cannot be worked out."""
    # This is Miller's minimum detectable effect (https://arxiv.org/abs/2411.00640, equation 10), one-sided like the test, with the variance
    # taken from the question differences (equation 7 and section 5). Card et al. advise working it out whenever a run is
    # compared with a baseline (https://arxiv.org/abs/2010.06595, section 6).
    standard_error = _standard_error(changes)
    if standard_error is None or standard_error == 0:
        return None
    return (NORMAL.inv_cdf(1 - SIGNIFICANCE) + NORMAL.inv_cdf(POWER)) * standard_error


def _standard_error(values: list[Fraction]) -> float | None:
    """The standard error of the mean of the values, or None with fewer than two values."""
    if len(values) < 2:
        return None
    return math.sqrt(statistics.variance(values) / len(values))


def _share_matched(answers: list[bool]) -> Fraction:
    # A Fraction keeps 1 of 2 equal to 2 of 4, and keeps the totals in the permutation test exact.
    return Fraction(sum(answers), len(answers))


def _summary(questions: dict) -> dict:
    """One model's answers that match, all its answers, and its margin of error, in one run."""
    return dict(matched=sum(sum(answers) for answers in questions.values()),
                answers=sum(len(answers) for answers in questions.values()),
                margin=_margin(questions))


def _margin(questions: dict) -> float | None:
    """The half-width of the 95% confidence interval on the share of answers that match, or None with fewer than two questions."""
    # The margin is worked out from each question's share of answers that match (https://arxiv.org/abs/2411.00640, equations 1 and 3, and
    # section 3.1). Treating every answer as independent, as 1/sqrt(questions x runs) does, gives a narrower margin than
    # the data supports.
    standard_error = _standard_error([_share_matched(answers) for answers in questions.values()])
    if standard_error is None:
        return None
    return NORMAL.inv_cdf(0.975) * standard_error


def _margin_text(margin: float | None) -> str:
    if margin is None:
        return 'no margin with one question'
    return f'±{round(margin * 100)} points'


def _drop_text(smallest_drop: float | None) -> str:
    if smallest_drop is None:
        return 'not known, because it needs at least two questions that changed by different amounts'
    return f'{round(smallest_drop * 100)} points'


def check(run: str, against: str) -> int:
    """Prints the pass mark of a run against an earlier one, and returns the exit code: 0 passed, 1 failed, 2 not comparable."""
    try:
        results = compare(load_run(run), load_run(against))
    except NotComparableError as error:
        print(f'Cannot compare {run} with {against}: {error}.', file=sys.stderr)
        return 2
    print(f'Pass mark for {run}, against {against}. A model fails if its drop would happen by chance less than 1 time in 20.')
    for result in results:
        before, now = result['before'], result['now']
        print(f"\n{result['model']}")
        print(f"  answers that match: {before['matched']}/{before['answers']} before ({_margin_text(before['margin'])}), "
              f"{now['matched']}/{now['answers']} now ({_margin_text(now['margin'])})")
        print(f"  questions: {result['worse']} worse, {result['better']} better, {result['same']} the same")
        print(f"  chance of a drop at least this large if nothing had changed: p = {result['p']:.3f}")
        print(f"  smallest drop this comparison would catch 8 times in 10: {_drop_text(result['smallest_drop'])}")
        print(f"  {'passed' if result['passed'] else 'failed'}")
    passed = all(result['passed'] for result in results)
    print(f"\nResult: {'passed' if passed else 'failed'}")
    return 0 if passed else 1
