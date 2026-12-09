"""Tests for the ask and eval commands and the scorecard, run against a fake model and a small index."""
import argparse
import json

import pytest
from fake_model import FakeClient, reply, tool_use
from opentelemetry.trace import StatusCode

from fund_docs_agent import cli, model, paths
from fund_docs_agent.search import Search

REPORT = 'Annual-report_Artemis-Investment-Funds-ICVC_28-02-2026_UK-Indiv_UK-Prof_LU-Prof'
QUESTION = {'id': 'H03', 'kind': 'count', 'scope': 'ICVC report', 'text': 'How many funds held more than £1 billion?',
            'key_number': 2, 'key_funds': ['US Select', 'Corporate Bond']}


def answer(number, answerable=True):
    return dict(answerable=answerable, answer_text=f'{number} funds', funds=['US Select', 'Corporate Bond'], number=number,
                funds_considered=['US Select', 'Corporate Bond', 'Atlas'], sources=[dict(file=REPORT, page=88, quote='Net assets 1,542,352')],
                confidence='medium', why_not_higher='Only one report.')


def search_then_answer(number, answerable=True):
    return [reply(tool_use('s1', 'search_documents', {'query': 'net assets'})), reply(tool_use('a1', 'give_answer', answer(number, answerable)))]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Points the commands at a small index, a question file and a runs folder in a temporary folder."""
    index_path = tmp_path / 'index.json'
    index_path.write_text(json.dumps([{'id': f'{REPORT}|p88', 'document': REPORT, 'page': 88, 'text': 'Net assets 1,542,352'}]))
    question_path = tmp_path / 'questions.json'
    question_path.write_text(json.dumps({'questions': [QUESTION]}))
    monkeypatch.setattr(cli, 'Search', lambda: Search(index_path))
    monkeypatch.setattr(paths, 'RUNS', tmp_path / 'runs')
    return tmp_path


def eval_args(question_path, **changes):
    args = dict(questions=str(question_path), only='', models='haiku', into='test', workers=1, reps=1)
    return argparse.Namespace(**{**args, **changes})


def test_eval_saves_each_trace_with_both_results_and_its_checks(project, monkeypatch):
    monkeypatch.setattr(model, 'new_client', lambda: FakeClient(search_then_answer(2)))

    cli.evaluate(eval_args(project / 'questions.json'))

    trace = json.loads((project / 'runs' / 'eval' / 'test' / 'haiku-H03.json').read_text())
    assert (trace['match'], trace['abstained'], trace['given'], trace['rep']) == (True, False, '2', 1)
    assert trace['sources_checked'][0]['on_page'] and trace['sources_checked'][0]['returned']
    assert trace['funds_not_checked'] == ['Short-Duration Strategic Bond', 'SmartGARP Global Emerging Markets Equity', 'US Extended Alpha', 'US Smaller Companies']


def test_eval_writes_a_scorecard_with_tokens_and_no_costs(project, monkeypatch):
    monkeypatch.setattr(model, 'new_client', lambda: FakeClient(search_then_answer(3)))

    cli.evaluate(eval_args(project / 'questions.json'))

    lines = (project / 'runs' / 'eval' / 'test' / 'scorecard.txt').read_text().splitlines()
    assert lines[3] == "                               answered          abstained"
    assert lines[4] == "model              answers   match  no match   match  no match  no answer  quotes on page  tokens in      out"
    assert lines[5] == "claude-haiku-5-5         1       0         1       0         0          0         1/1            200       40"
    assert '- H03 claude-haiku-5-5 run 1: no match (confidence medium)' in lines


def test_the_scorecard_counts_answers_by_match_and_abstention_and_runs_with_no_answer_on_their_own(project, monkeypatch):
    replies = [RuntimeError('connection lost'), *search_then_answer(2), *search_then_answer(2, answerable=False), *search_then_answer(3, answerable=False)]
    monkeypatch.setattr(model, 'new_client', lambda: FakeClient(replies))

    cli.evaluate(eval_args(project / 'questions.json', reps=4))

    lines = (project / 'runs' / 'eval' / 'test' / 'scorecard.txt').read_text().splitlines()
    assert lines[5] == "claude-haiku-5-5         4       1         0       1         1          1         3/3            600      120"
    assert '- H03 claude-haiku-5-5 run 1: no answer (confidence -)' in lines
    assert '- H03 claude-haiku-5-5 run 4: no match, abstained (confidence medium)' in lines


def test_a_run_that_fails_is_recorded_and_the_others_go_on(project, monkeypatch):
    monkeypatch.setattr(model, 'new_client', lambda: FakeClient([RuntimeError('connection lost'), *search_then_answer(2)]))

    cli.evaluate(eval_args(project / 'questions.json', reps=2))

    failed = json.loads((project / 'runs' / 'eval' / 'test' / 'haiku-H03-r1.json').read_text())
    assert (failed['stop'], failed['answer'], failed['match'], failed['abstained']) == ('error: RuntimeError: connection lost', None, False, False)
    assert json.loads((project / 'runs' / 'eval' / 'test' / 'haiku-H03-r2.json').read_text())['match'] is True


def test_ask_prints_the_answer_its_quote_checks_and_tokens_and_saves_the_trace(project, monkeypatch, capsys):
    monkeypatch.setattr(model, 'new_client', lambda: FakeClient(search_then_answer(2)))

    cli.ask(argparse.Namespace(question=QUESTION['text'], model='haiku'))

    printed = capsys.readouterr().out
    assert 'ANSWER: 2 funds' in printed
    assert 'checked: line is on that page: yes; page was returned by a search: yes' in printed
    assert 'claude-haiku-5-5 | searches 1 of 6 | tokens in 200 (0 from cache), out 40 |' in printed
    assert len(list((project / 'runs' / 'ask').glob('*-haiku.json'))) == 1


def test_document_names_are_shortened_for_display():
    assert cli.short(REPORT) == 'Annual report, Investment Funds ICVC (28-02-2026)'
    assert cli.short('notes.txt') == 'notes.txt'


def test_ask_puts_the_question_and_answer_on_one_trace_with_every_step_under_it(project, monkeypatch, spans):
    monkeypatch.setattr(model, 'new_client', lambda: FakeClient(search_then_answer(2)))

    cli.ask(argparse.Namespace(question=QUESTION['text'], model='haiku'))

    *steps, root = spans.get_finished_spans()
    assert (root.name, root.parent) == ('ask', None)
    assert all(step.parent.span_id == root.context.span_id for step in steps)
    assert root.attributes['langfuse.observation.input'] == QUESTION['text']
    assert json.loads(root.attributes['langfuse.observation.output'])['answer_text'] == '2 funds'
    assert tuple(root.attributes['langfuse.trace.tags']) == ('ask', 'claude-haiku-5-5')
    assert root.attributes['langfuse.trace.metadata.stop'] == 'answered'


def test_eval_puts_both_results_and_the_quote_checks_on_each_questions_trace(project, monkeypatch, spans):
    monkeypatch.setattr(model, 'new_client', lambda: FakeClient(search_then_answer(2)))

    cli.evaluate(eval_args(project / 'questions.json'))

    root = spans.get_finished_spans()[-1]
    assert (root.name, root.attributes['langfuse.session.id']) == ('eval H03', 'test')
    assert tuple(root.attributes['langfuse.trace.tags']) == ('eval', 'claude-haiku-5-5', 'match')
    assert (root.attributes['langfuse.trace.metadata.match'], root.attributes['langfuse.trace.metadata.abstained']) == ('true', 'false')
    assert root.attributes['langfuse.trace.metadata.quotes_on_page'] == '1/1'
    assert json.loads(root.attributes['langfuse.trace.metadata.quote_checks'])[0]['on_page'] is True


def test_a_run_that_fails_marks_its_trace_as_an_error(project, monkeypatch, spans):
    monkeypatch.setattr(model, 'new_client', lambda: FakeClient([RuntimeError('connection lost')]))

    cli.evaluate(eval_args(project / 'questions.json'))

    root = spans.get_finished_spans()[-1]
    assert root.status.status_code is StatusCode.ERROR
    assert tuple(root.attributes['langfuse.trace.tags']) == ('eval', 'claude-haiku-5-5', 'no answer')
