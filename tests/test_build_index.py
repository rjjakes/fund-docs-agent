"""Tests for how the index builder reads and cleans each page."""
# pypdf is used only to write a blank PDF, which pdfplumber cannot do.
from pypdf import PdfWriter

from fund_docs_agent.build_index import clean_page_text, document_names, page_passages, sort_key


def test_document_names_are_the_file_names_in_the_list_without_pdf(tmp_path):
    document_list = tmp_path / 'documents.txt'
    document_list.write_text(
        'aaaa  https://example.com/literature/X1/KIID_Artemis-One_18-02-2026.pdf\n'
        'bbbb  https://example.com/literature/X2/Annual-report_Artemis-Two_31-12-2025.pdf\n'
    )

    assert document_names(document_list) == ['KIID_Artemis-One_18-02-2026', 'Annual-report_Artemis-Two_31-12-2025']


def test_the_invisible_zero_width_non_joiner_is_removed():
    assert clean_page_text('Ongoing‌ charges') == 'Ongoing charges'


def test_runs_of_three_or_more_blank_lines_are_cut_to_two():
    assert clean_page_text('a\n\n\n\n\nb\n\n\nc') == 'a\n\n\nb\n\n\nc'


def test_blank_lines_at_either_end_are_removed_but_leading_spaces_are_kept():
    # Leading spaces keep a table's columns in place.
    assert clean_page_text('\n\n    Class A    0.85%\n\n') == '    Class A    0.85%'


def test_spaces_at_line_ends_are_removed_so_lines_of_spaces_count_as_blank():
    assert clean_page_text('  Class A   0.85%   \n      \n\n\n\nTotal  ') == '  Class A   0.85%\n\n\nTotal'


def test_page_100_sorts_between_pages_10_and_11():
    pages = [{'document': 'Annual-report', 'page': n} for n in (11, 100, 10, 9)]

    assert [p['page'] for p in sorted(pages, key=sort_key)] == [9, 10, 100, 11]


def test_a_page_with_no_text_gives_no_passage(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    pdf_path = tmp_path / 'blank.pdf'
    writer.write(pdf_path)

    assert page_passages('blank', pdf_path) == []
