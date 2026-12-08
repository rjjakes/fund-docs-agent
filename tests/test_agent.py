"""Tests for the agent loop, run against a fake model that plays back fixed replies."""
import hashlib
import json

import pytest
from fake_model import FakeClient, reply, text, thinking, tool_use

from fund_docs_agent.agent import SYSTEM, TOOLS, run
from fund_docs_agent.search import Search

REPORT = 'Annual-report_Artemis-Strategic-Bond-Fund_31-03-2026'
GOOD_ANSWER = dict(answerable=True, answer_text='0.59%', funds=['Strategic Bond'], number=0.59, funds_considered=['Strategic Bond'],
                   sources=[dict(file=REPORT, page=32, quote='Operating charges 0.59%')], confidence='high', why_not_higher='None.')


@pytest.fixture
def search(tmp_path):
    pages = [{'id': f'{REPORT}|p{n}', 'document': REPORT, 'page': n, 'text': f'Page {n}\nOperating charges 0.{n}%'} for n in range(30, 37)]
    index_path = tmp_path / 'index.json'
    index_path.write_text(json.dumps(pages))
    return Search(index_path)


def search_call(tool_id, query):
    return tool_use(tool_id, 'search_documents', {'query': query})


def answer_call(tool_id, answer):
    return tool_use(tool_id, 'give_answer', answer)


def tool_results(client, request_number):
    """Returns the tool results the agent sent back in the given request."""
    return client.requests[request_number]['messages'][-1]['content']


def test_the_system_prompt_and_tools_have_not_changed():
    assert hashlib.sha256(SYSTEM.encode()).hexdigest() == '51801403819c24674a778861daa3ff6da478b89936dcec607f188bbc2b8b67f4'
    assert hashlib.sha256(repr(TOOLS).encode()).hexdigest() == '922ed9432350d8f62cd5ac93ad2f41d11bbb8c4f48d753a9fb40f3c610d0ca62'


def test_each_request_carries_the_model_settings(search):
    client = FakeClient([reply(answer_call('a1', GOOD_ANSWER))])
    run('Which fund?', 'sonnet', search, client=client)

    request = client.requests[0]
    assert request['model'] == 'claude-sonnet-5-5'
    assert request['max_tokens'] == 16000
    assert request['system'] == SYSTEM
    assert request['thinking'] == {'type': 'adaptive', 'display': 'summarized'}
    assert request['cache_control'] == {'type': 'ephemeral'}


def test_a_search_then_an_answer_is_recorded_step_by_step(search):
    client = FakeClient([reply(thinking('Look up charges'), search_call('s1', 'operating charges')),
                         reply(text('Found it'), answer_call('a1', GOOD_ANSWER), input_tokens=300, read=50, output_tokens=40)])
    shown = []

    trace = run('Which fund?', 'haiku', search, on_step=shown.append, client=client)

    assert trace['stop'] == 'answered'
    assert trace['answer'] == GOOD_ANSWER
    assert [step['kind'] for step in trace['steps']] == ['thinking', 'search', 'text', 'answer']
    assert shown == trace['steps']
    assert trace['searches'] == 1
    assert len(trace['pages_returned']) == 5
    assert trace['total'] == {'input': 400, 'write': 0, 'read': 50, 'output': 60}
    assert tool_results(client, 1)[0]['content'].startswith(f'Search 1 of 6.\n\n=== Result 1: file {REPORT}, page ')


def test_a_reply_without_a_tool_call_gets_one_reminder_then_the_run_stops(search):
    client = FakeClient([reply(text('I think 0.59'), stop_reason='end_turn'), reply(text('Still thinking'), stop_reason='end_turn')])

    trace = run('Which fund?', 'haiku', search, client=client)

    assert client.requests[1]['messages'][-1] == {'role': 'user', 'content': 'Call give_answer with your answer.'}
    assert trace['stop'] == 'no answer'
    assert trace['answer'] is None


def test_searches_after_the_sixth_are_refused(search):
    client = FakeClient([reply(*[search_call(f's{n}', f'query {n}') for n in range(7)]), reply(answer_call('a1', GOOD_ANSWER))])

    trace = run('Which fund?', 'haiku', search, client=client)

    assert trace['searches'] == 6
    assert trace['steps'][6] == {'n': 7, 'kind': 'search', 'query': 'query 6', 'refused': True}
    assert tool_results(client, 1)[6]['content'] == 'Search limit reached: all 6 searches are used. Answer from the pages already returned.'


def test_an_empty_query_is_an_error_and_does_not_count(search):
    client = FakeClient([reply(search_call('s1', '  ')), reply(answer_call('a1', GOOD_ANSWER))])

    trace = run('Which fund?', 'haiku', search, client=client)

    assert trace['searches'] == 0
    assert tool_results(client, 1)[0] == {'type': 'tool_result', 'tool_use_id': 's1', 'is_error': True, 'content': 'The query must be a non-empty string.'}


def test_an_incomplete_answer_is_sent_back(search):
    client = FakeClient([reply(answer_call('a1', {**GOOD_ANSWER, 'confidence': 'certain'})), reply(answer_call('a2', GOOD_ANSWER))])

    trace = run('Which fund?', 'haiku', search, client=client)

    assert tool_results(client, 1)[0]['content'] == 'Answer not accepted: confidence must be high, medium or low. Call give_answer again.'
    assert trace['stop'] == 'answered'


def test_an_unknown_tool_is_an_error(search):
    client = FakeClient([reply(tool_use('u1', 'read_pdf', {})), reply(answer_call('a1', GOOD_ANSWER))])

    run('Which fund?', 'haiku', search, client=client)

    assert tool_results(client, 1)[0] == {'type': 'tool_result', 'tool_use_id': 'u1', 'is_error': True, 'content': 'Unknown tool read_pdf.'}


def test_a_refusal_stops_the_run(search):
    trace = run('Which fund?', 'haiku', search, client=FakeClient([reply(thinking('Hmm'), stop_reason='refusal')]))

    assert trace['stop'] == 'refusal'
    assert trace['steps'][-1] == {'n': 2, 'kind': 'stop', 'text': 'The model refused: None'}


def test_reaching_the_token_limit_stops_the_run(search):
    trace = run('Which fund?', 'haiku', search, client=FakeClient([reply(text('Partial'), stop_reason='max_tokens')]))

    assert trace['stop'] == 'max_tokens'
    assert trace['steps'][-1]['text'] == 'The response reached the token limit.'


def test_a_reply_the_sdk_cannot_parse_is_requested_again_up_to_three_times(search):
    client = FakeClient([ValueError('bad tool input'), ValueError('bad tool input'), reply(answer_call('a1', GOOD_ANSWER))])
    assert run('Which fund?', 'haiku', search, client=client)['stop'] == 'answered'

    with pytest.raises(ValueError):
        run('Which fund?', 'haiku', search, client=FakeClient([ValueError('a'), ValueError('b'), ValueError('c')]))


def test_the_run_stops_after_twenty_requests(search):
    client = FakeClient([reply(search_call(f's{n}', f'query {n}')) for n in range(20)])

    trace = run('Which fund?', 'haiku', search, client=client)

    assert trace['stop'] == 'turn limit'
    assert len(client.requests) == 20


def step_names(spans) -> list[tuple[str, str]]:
    return [(span.name, span.attributes['langfuse.observation.type']) for span in spans.get_finished_spans()]


def test_each_request_and_tool_call_becomes_a_step_of_the_trace(search, spans):
    client = FakeClient([reply(thinking('Look up the charges.'), search_call('s1', 'operating charges'), written=50, read=30),
                         reply(answer_call('a1', GOOD_ANSWER))])
    run('Which fund?', 'haiku', search, client=client)

    assert step_names(spans) == [('chat claude-haiku-5-5', 'generation'), ('execute_tool search_documents', 'retriever'),
                                 ('chat claude-haiku-5-5', 'generation'), ('execute_tool give_answer', 'tool')]


def test_a_request_step_holds_the_conversation_sent_the_reply_and_its_tokens(search, spans):
    client = FakeClient([reply(thinking('Look up the charges.'), search_call('s1', 'operating charges'), written=50, read=30),
                         reply(answer_call('a1', GOOD_ANSWER))])
    run('Which fund?', 'haiku', search, client=client)

    first_request = spans.get_finished_spans()[0].attributes
    assert json.loads(first_request['langfuse.observation.input']) == [{'role': 'user', 'content': 'Which fund?'}]
    assert json.loads(first_request['langfuse.observation.output']) == [
        {'type': 'thinking', 'thinking': 'Look up the charges.'},
        {'type': 'tool_use', 'id': 's1', 'name': 'search_documents', 'input': {'query': 'operating charges'}}]
    assert first_request['gen_ai.request.model'] == 'claude-haiku-5-5'
    assert (first_request['gen_ai.usage.input_tokens'], first_request['gen_ai.usage.cache_creation.input_tokens'],
            first_request['gen_ai.usage.cache_read.input_tokens'], first_request['gen_ai.usage.output_tokens']) == (180, 50, 30, 20)


def test_a_search_step_holds_the_query_and_the_pages_sent_back(search, spans):
    client = FakeClient([reply(search_call('s1', 'operating charges')), reply(answer_call('a1', GOOD_ANSWER))])
    run('Which fund?', 'haiku', search, client=client)

    search_step = spans.get_finished_spans()[1].attributes
    assert json.loads(search_step['langfuse.observation.input']) == {'query': 'operating charges'}
    assert search_step['langfuse.observation.output'].startswith('Search 1 of 6.\n\n=== Result 1: file ')
    assert 'langfuse.observation.level' not in search_step


def test_an_answer_that_is_sent_back_is_an_error_step(search, spans):
    incomplete = {key: value for key, value in GOOD_ANSWER.items() if key != 'sources'}
    client = FakeClient([reply(answer_call('a1', incomplete)), reply(answer_call('a2', GOOD_ANSWER))])
    run('Which fund?', 'haiku', search, client=client)

    rejected, accepted = [span.attributes for span in spans.get_finished_spans() if span.name == 'execute_tool give_answer']
    assert rejected['langfuse.observation.level'] == 'ERROR'
    assert rejected['langfuse.observation.status_message'].startswith('Answer not accepted: ')
    assert accepted['langfuse.observation.output'] == 'Answer recorded.'


def test_an_unknown_tool_is_an_error_step(search, spans):
    client = FakeClient([reply(tool_use('x1', 'browse', {})), reply(answer_call('a1', GOOD_ANSWER))])
    run('Which fund?', 'haiku', search, client=client)

    unknown = spans.get_finished_spans()[1]
    assert (unknown.name, unknown.attributes['langfuse.observation.level']) == ('execute_tool browse', 'ERROR')
