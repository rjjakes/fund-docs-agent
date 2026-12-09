"""Tests for the scorer's score(), abstained(), result_labels(), outcome(), canon() and key_text(), including fund names matched as text instead of by ID."""
import pytest

from fund_docs_agent.scoring import abstained, canon, funds_not_checked, key_text, outcome, result_labels, score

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


def test_no_answer_does_not_match_and_did_not_abstain():
    assert score(COUNT, None) == (False, '-')
    assert abstained(None) is False


def test_a_count_must_match_exactly():
    assert score(COUNT, answer(number=3)) == (True, '3')
    assert score(COUNT, answer(number='3')) == (True, '3')
    assert score(COUNT, answer(number=4)) == (False, '4')


def test_abstaining_is_scored_apart_from_whether_the_facts_match():
    assert (score(COUNT, answer(number=None, answerable=False)), abstained(answer(number=None, answerable=False))) == ((False, 'None'), True)
    assert (score(COUNT, answer(number=3, answerable=False)), abstained(answer(number=3, answerable=False))) == ((True, '3'), True)
    assert abstained(answer(number=3)) is False


def test_the_two_results_are_written_as_labels_and_as_one_short_phrase():
    assert result_labels({'answer': None}) == ['no answer']
    assert result_labels({'answer': {}, 'match': True, 'abstained': False}) == ['match']
    assert result_labels({'answer': {}, 'match': False, 'abstained': True}) == ['no match', 'abstained']
    assert outcome({'answer': {}, 'match': False, 'abstained': True}) == 'no match, abstained'


def test_a_top_three_must_be_in_order():
    assert score(TOP3, answer(funds=['Artemis US Select Fund', 'Corporate Bond', 'Atlas']))[0] is True
    assert score(TOP3, answer(funds=['Corporate Bond', 'US Select', 'Atlas'])) == (False, 'Corporate Bond, US Select, Atlas')


def test_a_best_answer_needs_the_first_fund_and_its_figure_and_signless_accepts_a_positive_loss():
    assert score(BEST, answer(funds=['US Smaller Companies'], number=27.4, share_class='I acc')) == (True, 'US Smaller Companies I acc 27.4')
    assert score(BEST, answer(funds=['US Select'], number=-27.4))[0] is False


def test_the_lowest_charge_question_also_accepts_the_z_class_left_out():
    assert score(Q4, answer(funds=['SmartGARP Global Emerging Markets Equity'], number=0.1))[0] is True
    left_out = answer(funds=['Short-Duration Strategic Bond'], number=0.29, answer_text='The Z class launched in January, so it is left out.')
    assert score(Q4, left_out) == (True, 'Short-Duration Strategic Bond  0.29 (Z class named and left out)')
    assert score(Q4, answer(funds=['Short-Duration Strategic Bond'], number=0.29))[0] is False


def test_the_ground_truth_is_written_as_one_line():
    assert key_text(COUNT) == '3 (Atlas, US Select, US Smaller Companies)'
    assert key_text(BEST) == 'US Smaller Companies I acc -27.4. Year 2022.'
    assert key_text(Q4) == 'Z accumulation GBP 0.10% (ICVC p101)'


def test_funds_not_checked_leave_out_the_closed_fund():
    question = {'id': 'Q1', 'scope': 'ICVC report'}
    missing = funds_not_checked(question, answer(funds_considered=['Atlas', 'Corporate Bond', 'US Select']))
    assert missing == ['Short-Duration Strategic Bond', 'SmartGARP Global Emerging Markets Equity', 'US Extended Alpha', 'US Smaller Companies']
