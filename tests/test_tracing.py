"""Tests for sending traces: the switch that turns tracing on, the JSON a step holds, and a real langfuse-lite server receiving a run."""
import json
import os
import subprocess
import sys
from pathlib import Path

from anthropic.types import ThinkingBlock, ToolUseBlock

from fund_docs_agent import tracing

RUN_WITH_FAKE_MODEL = Path(__file__).parent / 'run_with_fake_model.py'


def test_tracing_stays_off_without_an_endpoint(monkeypatch):
    monkeypatch.delenv('OTEL_EXPORTER_OTLP_ENDPOINT', raising=False)
    monkeypatch.delenv('OTEL_EXPORTER_OTLP_TRACES_ENDPOINT', raising=False)

    assert tracing.start_tracing() is None


def test_the_sdks_content_blocks_become_plain_json_without_thinking_signatures():
    blocks = [ThinkingBlock(type='thinking', thinking='Search first.', signature='EqQBCkgIARABGAIi'),
              ToolUseBlock(type='tool_use', id='s1', name='search_documents', input={'query': 'net assets'})]

    assert json.loads(tracing.as_json(blocks)) == [
        {'type': 'thinking', 'thinking': 'Search first.'},
        {'type': 'tool_use', 'id': 's1', 'name': 'search_documents', 'input': {'query': 'net assets'}}]


def traced_run(langfuse_lite, command: str, folder: Path) -> tuple[dict, list[dict]]:
    """Runs a command with tracing sent to langfuse-lite, and returns the newest trace's root and all its steps."""
    environment = dict(os.environ, OTEL_EXPORTER_OTLP_ENDPOINT=langfuse_lite.url + '/api/public/otel')
    subprocess.run([sys.executable, str(RUN_WITH_FAKE_MODEL), command, str(folder)], env=environment, check=True, capture_output=True)
    root = json.loads(langfuse_lite.cli('observations', '--json'))[0]
    steps = json.loads(langfuse_lite.cli('tree', root['trace_id'], '--json'))['observations']
    return root, steps


def test_an_ask_reaches_langfuse_lite_as_one_trace_with_its_steps_and_tokens(langfuse_lite, tmp_path):
    root, steps = traced_run(langfuse_lite, 'ask', tmp_path)

    assert (root['name'], root['type'], root['input']) == ('ask', 'AGENT', 'How many funds held more than £1 billion?')
    assert sorted(step['type'] for step in steps) == ['AGENT', 'GENERATION', 'GENERATION', 'RETRIEVER', 'TOOL']
    # 120 + 900 written to the cache + 40 out, then 300 + 900 read from the cache + 60 out: the same as the JSON trace.
    assert root['total_tokens'] == 2320


def test_an_eval_reaches_langfuse_lite_with_its_session_and_both_results(langfuse_lite, tmp_path):
    root, steps = traced_run(langfuse_lite, 'eval', tmp_path)

    assert (root['name'], root['session_id']) == ('eval H03', 'fake-run')
    root_step = next(step for step in steps if step['type'] == 'AGENT')
    assert (root_step['metadata']['match'], root_step['metadata']['abstained'], root_step['metadata']['quotes_on_page']) == (True, False, '1/1')
