"""Tests for the pass mark: an eval run checked against an earlier one, question by question."""
import os
import sys
from fractions import Fraction

import pytest

from fund_docs_agent import cli, gate, model, paths, scorecard

HAIKU = model.MODELS['haiku']


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Saves and reads runs in an empty folder for the test."""
    monkeypatch.setattr(paths, 'RUNS', tmp_path / 'runs')


def answers(**questions: str) -> dict:
    """One model's answers, each question written as its answers in order, such as 'RW' for an answer that matches then one that does not."""
    return {HAIKU: {question_id: [mark == 'R' for mark in marks] for question_id, marks in questions.items()}}


def ten_questions(worse: int) -> tuple[dict, dict]:
    """An earlier run with ten questions whose answers all match, and a later one with the first few of them now not matching."""
    earlier = answers(**{f'Q{n}': 'RR' for n in range(1, 11)})
    later = answers(**{f'Q{n}': 'WW' if n <= worse else 'RR' for n in range(1, 11)})
    return later, earlier


def test_the_permutation_test_matches_the_sign_test_when_every_change_is_the_same_size():
    assert gate.permutation_test([Fraction(-1)] * 5 + [Fraction(0)] * 5) == 1 / 32
    assert gate.permutation_test([Fraction(-1)] * 4) == 1 / 16
    assert gate.permutation_test([Fraction(0)] * 3) == 1


def test_the_permutation_test_counts_how_much_each_question_changed():
    # A sign test would put this at 7/64, because it counts the small gain as much as each large drop.
    assert gate.permutation_test([Fraction(-1)] * 5 + [Fraction(1, 2)]) == 1 / 32


def test_five_questions_worse_and_none_better_fails():
    [result] = gate.compare(*ten_questions(worse=5))

    assert (result['worse'], result['better'], result['same']) == (5, 0, 5)
    assert result['p'] == 1 / 32
    assert result['passed'] is False


def test_four_questions_worse_could_be_chance_and_passes():
    [result] = gate.compare(*ten_questions(worse=4))

    assert result['p'] == 1 / 16
    assert result['passed'] is True


def test_a_question_does_better_or_worse_by_the_share_of_its_answers_that_match():
    later = answers(Q1='RR', Q2='WR', Q3='WW')
    earlier = answers(Q1='RW', Q2='RW', Q3='RW')

    [result] = gate.compare(later, earlier)

    assert (result['better'], result['same'], result['worse']) == (1, 1, 1)
    assert (result['now']['matched'], result['now']['answers'], result['before']['matched'], result['before']['answers']) == (3, 6, 3, 6)


def test_a_large_drop_on_five_questions_is_not_cancelled_by_a_small_gain_on_one():
    earlier = answers(**{f'Q{n}': 'RR' for n in range(1, 6)}, Q6='RW')
    later = answers(**{f'Q{n}': 'WW' for n in range(1, 6)}, Q6='RR')

    [result] = gate.compare(later, earlier)

    assert (result['worse'], result['better'], result['p'], result['passed']) == (5, 1, 1 / 32, False)


def test_each_runs_margin_of_error_comes_from_its_question_averages():
    later = answers(Q1='RR', Q2='WW', Q3='RW', Q4='RW')

    [result] = gate.compare(later, later)

    # The question averages are 1, 0, 1/2 and 1/2, so the margin is 1.96 x the square root of (their variance, 1/6, over 4
    # questions). Treating the 8 answers as independent would give about 0.35 instead.
    assert result['now']['margin'] == pytest.approx(0.400, abs=0.001)


def test_the_smallest_drop_a_comparison_can_catch_comes_from_the_spread_of_its_question_differences():
    later = answers(Q1='W', Q2='R', Q3='R', Q4='R')
    earlier = answers(Q1='R', Q2='R', Q3='R', Q4='R')

    [result] = gate.compare(later, earlier)

    # The differences are -1, 0, 0 and 0, so the standard error is 0.25. The smallest drop is that times 1.645 + 0.842, for a
    # one-sided 5% test with 80% power.
    assert result['smallest_drop'] == pytest.approx(0.622, abs=0.001)


def test_the_smallest_drop_is_not_known_when_no_question_changed():
    runs = answers(Q1='R', Q2='W')

    [result] = gate.compare(runs, runs)

    assert result['smallest_drop'] is None


def test_runs_with_different_questions_cannot_be_compared():
    with pytest.raises(gate.NotComparableError, match='questions'):
        gate.compare(answers(Q1='R', Q2='R'), answers(Q1='R', Q3='R'))


def test_runs_with_different_models_cannot_be_compared():
    with pytest.raises(gate.NotComparableError, match='models'):
        gate.compare(answers(Q1='R'), {model.MODELS['sonnet']: {'Q1': [True]}})


def save_run(run: str, matches: dict) -> None:
    """Saves a run's traces the way eval does, with only the fields the pass mark reads, and a scorecard beside them."""
    for (question_id, rep), match in matches.items():
        cli.save(dict(model=HAIKU, id=question_id, rep=rep, match=match, abstained=False), 'eval', run, f'haiku-{question_id}-r{rep}.json')
    open(os.path.join(paths.RUNS, 'eval', run, 'scorecard.txt'), 'w', encoding='utf-8').write('model right\n')


def test_a_saved_run_gives_each_question_whether_each_answer_matched(runs):
    save_run('before', {('H01', 1): True, ('H01', 2): False, ('H02', 1): False, ('H02', 2): True})

    assert gate.load_run('before') == {HAIKU: {'H01': [True, False], 'H02': [False, True]}}


def test_a_run_saved_with_one_label_per_answer_is_read_as_match_and_abstained(runs):
    # Runs saved before the two results were split have only the label, and "right" counted an answer whose facts matched even if it abstained.
    old_traces = [('H01', 1, 'right', {'answerable': True}), ('H01', 2, 'right', {'answerable': False}),
                  ('H02', 1, 'declined', {'answerable': False}), ('H02', 2, 'no answer', None), ('H03', 1, 'wrong', {'answerable': True})]
    for question_id, rep, verdict, saved_answer in old_traces:
        cli.save(dict(model=HAIKU, id=question_id, rep=rep, verdict=verdict, answer=saved_answer), 'eval', 'old', f'haiku-{question_id}-r{rep}.json')

    results = [(trace['id'], trace['rep'], trace['match'], trace['abstained']) for trace in scorecard.load_traces('old')]
    assert results == [('H01', 1, True, False), ('H01', 2, True, True), ('H02', 1, False, True), ('H02', 2, False, False), ('H03', 1, False, False)]
    assert gate.load_run('old') == {HAIKU: {'H01': [True, True], 'H02': [False, False], 'H03': [False]}}


def test_a_run_folder_without_traces_cannot_be_compared(runs):
    with pytest.raises(gate.NotComparableError, match='no traces'):
        gate.load_run('missing')


def run_gate_command(monkeypatch, after: dict) -> int:
    """Saves a run whose five answers all match, then a later run with the given matches, and checks the later one against the first."""
    save_run('before', {(f'H0{n}', 1): True for n in range(1, 6)})
    save_run('after', after)
    monkeypatch.setattr(sys, 'argv', ['fund-docs', 'gate', 'after', '--against', 'before'])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    return exit_info.value.code


def test_the_gate_command_exits_with_1_when_a_run_fails(runs, monkeypatch, capsys):
    code = run_gate_command(monkeypatch, {(f'H0{n}', 1): False for n in range(1, 6)})

    output = capsys.readouterr().out
    assert code == 1
    assert 'answers that match: 5/5 before (±0 points), 0/5 now (±0 points)' in output
    assert 'questions: 5 worse, 0 better, 0 the same' in output
    assert output.rstrip().endswith('Result: failed')


def test_the_gate_command_exits_with_0_when_a_run_passes(runs, monkeypatch, capsys):
    code = run_gate_command(monkeypatch, {(f'H0{n}', 1): n > 1 for n in range(1, 6)})

    assert code == 0
    assert capsys.readouterr().out.rstrip().endswith('Result: passed')


def test_the_gate_command_exits_with_2_when_the_runs_cannot_be_compared(runs, monkeypatch, capsys):
    code = run_gate_command(monkeypatch, {('H09', 1): True})

    assert code == 2
    assert 'Cannot compare' in capsys.readouterr().err
