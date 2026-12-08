"""Tests for the scorer's score(), canon() and key_text(), including fund names matched as text instead of by ID."""
import pytest

from fund_docs_agent.scoring import canon, funds_not_checked, key_text, score

COUNT = {'id': 'H03', 'kind': 'count', 'key_number': 3, 'key_funds': ['Atlas', 'US Select', 'US Smaller Companies']}
TOP3 = {'id': 'H05', 'kind': 'top3', 'key_funds_ordered': ['US Select', 'Corporate Bond', 'Atlas']}
BEST = {'id': 'H20', 'kind': 'best', 'key_funds': ['US Smaller Companies'], 'key_number': -27.4, 'signless': True, 'key_class': 'I acc', 'note': 'Year 2022.'}
Q4 = {'id': 'Q4', 'key_funds': ['SmartGARP Global Emerging Markets Equity'], 'key_number': 0.1, 'evidence': 'Z accumulation GBP 0.10% (ICVC p101)'}


def answer(**fields):
    return {'answerable': True, 'answer_text': '', 'why_not_higher': '', 'share_class': '', 'funds': [], 'number': None, **fields}


@pytest.mark.parametrize('name, standard', [
    ('Artemis SmartGARP Global Emerging Markets Equity Fund', 'SmartGARP Global Emerging Markets Equity'),
    ('Artemis Short-Duration Strategic Bond Fund', 'Short-Duration Strategic Bond'),
    ('Artemis Strategic Bond Fund', 'Strategic Bond'),
    ('US Extended Alpha', 'US Extended Alpha'),
    ('Artemis Income Fund', '?Artemis Income Fund'),
])
def test_fund_names_are_matched_by_their_words(name, standard):
    assert canon(name) == standard


def test_no_answer_scores_as_no_answer():
    assert score(COUNT, None) == ('no answer', '-')


def test_a_count_must_match_exactly():
    assert score(COUNT, answer(number=3)) == ('right', '3')
    assert score(COUNT, answer(number='3')) == ('right', '3')
    assert score(COUNT, answer(number=4)) == ('wrong', '4')


def test_a_wrong_answer_marked_not_answerable_counts_as_declined():
    assert score(COUNT, answer(number=None, answerable=False)) == ('declined', 'None')


def test_a_top_three_must_be_in_order():
    assert score(TOP3, answer(funds=['Artemis US Select Fund', 'Corporate Bond', 'Atlas']))[0] == 'right'
    assert score(TOP3, answer(funds=['Corporate Bond', 'US Select', 'Atlas'])) == ('wrong', 'Corporate Bond, US Select, Atlas')


def test_a_best_answer_needs_the_first_fund_and_its_figure_and_signless_accepts_a_positive_loss():
    assert score(BEST, answer(funds=['US Smaller Companies'], number=27.4, share_class='I acc')) == ('right', 'US Smaller Companies I acc 27.4')
    assert score(BEST, answer(funds=['US Select'], number=-27.4))[0] == 'wrong'


def test_the_lowest_charge_question_also_accepts_the_z_class_left_out():
    assert score(Q4, answer(funds=['SmartGARP Global Emerging Markets Equity'], number=0.1))[0] == 'right'
    left_out = answer(funds=['Short-Duration Strategic Bond'], number=0.29, answer_text='The Z class launched in January, so it is left out.')
    assert score(Q4, left_out) == ('right', 'Short-Duration Strategic Bond  0.29 (Z class named and left out)')
    assert score(Q4, answer(funds=['Short-Duration Strategic Bond'], number=0.29))[0] == 'wrong'


def test_the_ground_truth_is_written_as_one_line():
    assert key_text(COUNT) == '3 (Atlas, US Select, US Smaller Companies)'
    assert key_text(BEST) == 'US Smaller Companies I acc -27.4. Year 2022.'
    assert key_text(Q4) == 'Z accumulation GBP 0.10% (ICVC p101)'


def test_funds_not_checked_leave_out_the_closed_fund():
    question = {'id': 'Q1', 'scope': 'ICVC report'}
    missing = funds_not_checked(question, answer(funds_considered=['Atlas', 'Corporate Bond', 'US Select']))
    assert missing == ['Short-Duration Strategic Bond', 'SmartGARP Global Emerging Markets Equity', 'US Extended Alpha', 'US Smaller Companies']
