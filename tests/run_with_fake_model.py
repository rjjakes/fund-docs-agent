"""Runs `fund-docs ask` or `fund-docs eval` against the fake model and a one-page index, in a process of its own.

The end-to-end tracing test runs it, because OpenTelemetry allows one tracing setup per process and pytest's is already set.
Usage: python tests/run_with_fake_model.py ask|eval <working folder>
"""
import json
import sys
from pathlib import Path

from fake_model import FakeClient, reply, thinking, tool_use

from fund_docs_agent import cli, model, paths
from fund_docs_agent.search import Search

REPORT = 'Annual-report_Artemis-Investment-Funds-ICVC_28-02-2026_UK-Indiv_UK-Prof_LU-Prof'
QUESTION = {'id': 'H03', 'kind': 'count', 'scope': 'ICVC report', 'text': 'How many funds held more than £1 billion?',
            'key_number': 2, 'key_funds': ['US Select', 'Corporate Bond']}
ANSWER = dict(answerable=True, answer_text='2 funds', funds=['US Select', 'Corporate Bond'], number=2,
              funds_considered=['US Select', 'Corporate Bond'], sources=[dict(file=REPORT, page=88, quote='Net assets 1,542,352')],
              confidence='medium', why_not_higher='Only one report.')


def replies() -> list:
    """A search, then an answer, with tokens written to the cache on the first request and read from it on the second."""
    return [reply(thinking('Search for net assets.'), tool_use('s1', 'search_documents', {'query': 'net assets'}),
                  input_tokens=120, written=900, output_tokens=40),
            reply(tool_use('a1', 'give_answer', ANSWER), input_tokens=300, read=900, output_tokens=60)]


def main() -> None:
    command, folder = sys.argv[1], Path(sys.argv[2])
    index_path = folder / 'index.json'
    index_path.write_text(json.dumps([{'id': f'{REPORT}|p88', 'document': REPORT, 'page': 88, 'text': 'Net assets 1,542,352'}]))
    question_path = folder / 'questions.json'
    question_path.write_text(json.dumps({'questions': [QUESTION]}))
    cli.Search = lambda: Search(index_path)
    paths.RUNS = folder / 'runs'
    model.new_client = lambda: FakeClient(replies())
    if command == 'ask':
        sys.argv = ['fund-docs', 'ask', QUESTION['text']]
    else:
        sys.argv = ['fund-docs', 'eval', '--models', 'haiku', '--questions', str(question_path), '--into', 'fake-run']
    cli.main()


if __name__ == '__main__':
    main()
