"""Tests for the ground-truth check: reading figures and their pages from the first question set, and finding them on a page."""
from fund_docs_agent.check_ground_truth import check, figure_on_page, figure_references

ICVC = 'Annual-report_Artemis-Investment-Funds-ICVC_28-02-2026_UK-Indiv_UK-Prof_LU-Prof'


def test_each_figure_is_read_with_the_document_and_pages_after_it():
    text = 'US Extended Alpha 0.89% (ICVC p122); next 0.86% (p157); SmartGARP GEM 0.85% (p141, p100); Strategic Bond 0.59% (SB p32, p34)'
    assert figure_references(text) == [('0.89%', 'ICVC', [122]), ('0.86%', 'ICVC', [157]), ('0.85%', 'ICVC', [141, 100]), ('0.59%', 'SB', [32, 34])]


def test_dates_are_not_read_as_figures():
    assert figure_references('Monthly Distribution 1,534,308 at 31 Dec 2025 (MD p18); closed, no net assets (ICVC p54)') == [('1,534,308', 'MD', [18])]


def test_a_figure_is_found_with_more_decimal_places_but_not_inside_a_longer_number():
    assert figure_on_page('0.09%', 'Z accumulation *   0.090%')
    assert not figure_on_page('0.09%', 'Z accumulation *   0.091%')
    assert not figure_on_page('21,550', 'Total 121,550')


def test_missing_evidence_is_listed():
    index = {f'{ICVC}|p88': 'Net assets  2,671,792'}
    first_set = [{'id': 'Q1', 'evidence': {'SmartGARP': '2,671,792 (ICVC p88)', 'US Select': '1,542,352 (ICVC p88)'}}]
    development_set = [{'id': 'H01', 'evidence': [{'doc': ICVC, 'page': 88, 'find': 'Net   assets 2,671,792'}, {'doc': ICVC, 'page': 88, 'find': 'Gross'}]}]
    assert check(index, [ICVC], first_set, development_set) == [f'H01: {ICVC}|p88 :: Gross', 'Q1: 1,542,352 not on ICVC p88']
