"""Tests for the client: a request through the real SDK, answered by a fake HTTP server in place of Claude's API."""
import json

import httpx2

from fund_docs_agent import model

# One reply from Claude as the API streams it: a short text answer, with its tokens.
EVENTS = [
    {'type': 'message_start', 'message': {'id': 'msg_1', 'type': 'message', 'role': 'assistant', 'model': 'claude-haiku-5-5',
                                          'content': [], 'stop_reason': None, 'stop_sequence': None,
                                          'usage': {'input_tokens': 10, 'output_tokens': 1}}},
    {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
    {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': '2 funds'}},
    {'type': 'content_block_stop', 'index': 0},
    {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None}, 'usage': {'output_tokens': 5}},
    {'type': 'message_stop'},
]


def streamed_reply(request: httpx2.Request) -> httpx2.Response:
    body = ''.join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in EVENTS)
    return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=body.encode())


def test_a_request_to_claude_adds_no_step_of_the_sdks_own(monkeypatch, spans):
    # The SDK makes a span of its own for each request, with the same tokens as the agent's, so a trace would count them twice.
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test-key')
    client = model.new_client().with_options(http_client=httpx2.Client(transport=httpx2.MockTransport(streamed_reply)))

    reply = model.request(client, 'claude-haiku-5-5', 'system', [], [{'role': 'user', 'content': 'How many funds?'}])

    assert reply.content[0].text == '2 funds'
    assert [span.name for span in spans.get_finished_spans()] == []
