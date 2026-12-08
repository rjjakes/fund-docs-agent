"""Tests for the check on the agent's answer and the messages it sends back."""
import pytest

from fund_docs_agent.answer import answer_problem, to_number

GOOD_ANSWER = dict(answerable=False, answer_text='The pages do not say.', funds=[], number=None, funds_considered=['Atlas'],
                   sources=[dict(file='KIID_Artemis-Atlas-Fund', page='2', quote='Ongoing charges 0.85%')], confidence='low', why_not_higher='Missing.')


def test_numbers_are_read_from_numbers_and_strings():
    assert to_number('0.59') == 0.59
    assert to_number(4) == 4.0
    assert to_number('0.59%') is None
    assert to_number(None) is None


def test_a_complete_answer_has_no_problem():
    assert answer_problem(GOOD_ANSWER) is None


@pytest.mark.parametrize('answer, problem', [
    ('not a dict', 'the input is not an object'),
    ({**GOOD_ANSWER, 'answerable': 'no'}, 'answerable is missing or has the wrong type'),
    ({key: value for key, value in GOOD_ANSWER.items() if key != 'why_not_higher'}, 'why_not_higher is missing or has the wrong type'),
    ({**GOOD_ANSWER, 'confidence': 'certain'}, 'confidence must be high, medium or low'),
    ({key: value for key, value in GOOD_ANSWER.items() if key != 'number'}, 'number must be a number or null'),
    ({**GOOD_ANSWER, 'number': 'about four'}, 'number must be a number or null'),
    ({**GOOD_ANSWER, 'sources': [{'file': 'f', 'quote': 'q'}]}, 'each source needs file, page and quote'),
])
def test_an_incomplete_answer_is_named(answer, problem):
    assert answer_problem(answer) == problem
