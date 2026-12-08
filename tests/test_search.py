"""Tests for the search."""
import json

import pytest

from fund_docs_agent.search import Search, compact, tokens

ATLAS_KIID = 'KIID_Artemis-Atlas-Fund_18-02-2026'
BOND_REPORT = 'Annual-report_Artemis-Strategic-Bond-Fund_31-03-2026'


@pytest.fixture
def search(tmp_path):
    pages = [
        {'id': f'{ATLAS_KIID}|p1', 'document': ATLAS_KIID, 'page': 1, 'text': 'Ongoing charges 0.85%\nThe Atlas fund invests globally.'},
        {'id': f'{BOND_REPORT}|p32', 'document': BOND_REPORT, 'page': 32, 'text': 'Operating charges 0.59%\nClosing units 1,234,567'},
        {'id': f'{BOND_REPORT}|p33', 'document': BOND_REPORT, 'page': 33, 'text': 'Comparative tables'},
        {'id': f'{BOND_REPORT}|p34', 'document': BOND_REPORT, 'page': 34, 'text': 'Distributions'},
    ]
    index_path = tmp_path / 'index.json'
    index_path.write_text(json.dumps(pages))
    return Search(index_path)


def pages_found(search, query, limit=5):
    return [page['page'] for page in search(query, limit)]


def test_tokens_are_lower_case_words_and_numbers_without_thousands_commas():
    assert tokens('Ongoing charges 0.85%, units 1,234,567 and 12.5 GBP-Hedged') == ['ongoing', 'charges', '0.85', 'units', '1234567', 'and', '12.5', 'gbp', 'hedged']


def test_compact_shortens_runs_of_spaces_and_blank_lines():
    assert compact('a\tb    c   \n\n\n\nd  \n e') == 'a  b  c\n\nd\n e'


def test_the_best_matching_page_comes_first(search):
    assert pages_found(search, 'atlas ongoing charges') == [1, 32, 33, 34]
    assert pages_found(search, 'operating charges') == [32, 1, 33, 34]


def test_numbers_match_with_or_without_thousands_commas(search):
    assert pages_found(search, '1,234,567 units') == [32, 1, 33, 34]


def test_words_in_the_file_name_count_and_shorter_pages_rank_higher(search):
    assert pages_found(search, 'strategic bond') == [34, 33, 32, 1]


def test_pages_that_match_nothing_are_still_returned_in_index_order(search):
    assert pages_found(search, 'nothing here') == [1, 32, 33, 34]


def test_a_word_on_half_the_pages_has_no_weight(search):
    assert search.idf['charges'] == 0.0
    assert pages_found(search, 'charges', limit=2) == [1, 32]


def test_pages_can_be_looked_up_by_id(search):
    assert search.by_id[f'{BOND_REPORT}|p33']['text'] == 'Comparative tables'
