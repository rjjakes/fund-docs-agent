"""Tests for the quote checks, including one known fault: a cited file name that ends in a page, such as ", page 32", is not matched."""
import json

import pytest

from fund_docs_agent.checks import check_sources
from fund_docs_agent.search import Search

REPORT = 'Annual-report_Artemis-Strategic-Bond-Fund_31-03-2026'


@pytest.fixture
def search(tmp_path):
    pages = [{'id': f'{REPORT}|p32', 'document': REPORT, 'page': 32, 'text': 'Operating charges      0.59%\nClosing   units 1,234,567'}]
    index_path = tmp_path / 'index.json'
    index_path.write_text(json.dumps(pages))
    return Search(index_path)


def checked(search, file_name, page, quote, returned=(f'{REPORT}|p32',)):
    result = {'answer': {'sources': [{'file': file_name, 'page': page, 'quote': quote}]}, 'pages_returned': list(returned)}
    return check_sources(result, search)[0]


def test_a_quote_on_its_page_passes_whatever_its_spacing_and_case(search):
    check = checked(search, REPORT, 32, 'operating CHARGES 0.59%')
    assert check['on_page'] and check['returned']


def test_a_quote_passes_with_every_space_removed(search):
    assert checked(search, REPORT, 32, 'Closing units 1, 234, 567')['on_page']


def test_a_folder_and_a_txt_or_page_ending_are_removed_from_the_file_name(search):
    assert checked(search, f'docs/{REPORT}__p32.txt', 32, 'Operating charges 0.59%')['page_id'] == f'{REPORT}|p32'


def test_a_file_name_ending_in_page_2_is_not_matched(search):
    # A known fault: ", page 32" copied from a search result's header stays in the name, so a true quote fails.
    assert not checked(search, f'{REPORT}, page 32', 32, 'Operating charges 0.59%')['on_page']


def test_a_quote_not_on_the_page_fails(search):
    assert not checked(search, REPORT, 32, 'Operating charges 0.60%')['on_page']


def test_a_page_no_search_returned_is_flagged(search):
    assert not checked(search, REPORT, 32, 'Operating charges 0.59%', returned=())['returned']


def test_an_answer_with_no_sources_gives_no_checks(search):
    assert check_sources({'answer': None, 'pages_returned': []}, search) == []
