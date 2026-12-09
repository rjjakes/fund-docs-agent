"""Checks the ground truth of both question sets against the page text in data/index.json.

The ground truth names the page each figure or line is on, and a change in how the PDFs are read can change the page text,
so the ground truth is checked again whenever the index is rebuilt.
The development set gives each evidence line with its document and page. The first set gives figures in its text,
such as "2,671,792 (ICVC p88)", and each figure is looked for on the pages named after it.
With --questions, only the given file is checked. Its questions give evidence lines, as the development set's do,
which is the format a new question set is written in.
Usage, from the repository root: uv run check-ground-truth [--questions FILE]
"""
import argparse
import json
import re

from fund_docs_agent import paths

# The short names the first question set uses for documents, and a part of each document's file name.
DOCUMENTS = {'ICVC': 'Investment-Funds-ICVC', 'MD': 'Monthly-Distribution-Fund', 'Monthly Distribution report': 'Monthly-Distribution-Fund',
             'HI': 'High-Income-Fund', 'SB': 'Annual-report_Artemis-Strategic-Bond-Fund', 'UKSS': 'UK-Special-Situations-Fund',
             'SGSC': 'SmartGARP-Global-Smaller-Companies-Fund'}
REFERENCE = re.compile(r'\(((?:' + '|'.join(DOCUMENTS) + r') )?p(\d+)((?:, p\d+)*)[^)]*\)')
# A figure has a thousands comma or a decimal point, so that dates such as 9 July 2025 are not taken for one.
FIGURE = re.compile(r'\d{1,3}(?:,\d{3})+|\d+\.\d+%?')


def collapse(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def figure_references(text: str) -> list[tuple[str, str, list[int]]]:
    """Returns each figure in a ground-truth text with the document and pages named after it.

    A reference without a document, such as "(p157)", means the document named last; the first reference defaults to the ICVC report.
    """
    found = []
    document = 'ICVC'
    start = 0
    for reference in REFERENCE.finditer(text):
        document = reference.group(1).strip() if reference.group(1) else document
        pages = [int(reference.group(2))] + [int(page) for page in re.findall(r'\d+', reference.group(3))]
        figure = FIGURE.search(text[start:reference.start()])
        if figure:
            found.append((figure.group(), document, pages))
        start = reference.end()
    return found


def figure_on_page(figure: str, page_text: str) -> bool:
    """Returns whether the figure is on the page, with or without its % sign, and not as part of a longer number."""
    number = re.escape(figure.rstrip('%'))
    # A page can print a decimal with more places, such as 0.090% for 0.09%.
    if '.' in figure:
        number += '0*'
    return re.search(rf'(?<![\d.,]){number}(?![\d])', page_text) is not None


def check(index: dict[str, str], document_names: list[str], first_set: list[dict], development_set: list[dict]) -> list[str]:
    """Returns one line for each evidence line or figure that is not on its page."""
    missing = []
    for question in development_set:
        for evidence in question['evidence']:
            page_id = f"{evidence['doc']}|p{evidence['page']}"
            if collapse(evidence['find']) not in collapse(index.get(page_id, '')):
                missing.append(f"{question['id']}: {page_id} :: {evidence['find']}")
    for question in first_set:
        texts = list(question['evidence'].values()) if isinstance(question.get('evidence'), dict) else [question.get('evidence', '')]
        for text in texts + [question.get('also_right', '')]:
            for figure, short_name, pages in figure_references(text):
                document = next(name for name in document_names if DOCUMENTS[short_name] in name and name.startswith('Annual-report'))
                for page in pages:
                    if not figure_on_page(figure, index.get(f'{document}|p{page}', '')):
                        missing.append(f"{question['id']}: {figure} not on {short_name} p{page}")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--questions', help='check only this question file, given from the repository root or as an absolute path')
    args = parser.parse_args()
    index = {page['id']: page['text'] for page in json.loads(paths.INDEX.read_text(encoding='utf-8'))}
    document_names = sorted({page_id.split('|')[0] for page_id in index})
    if args.questions:
        check_one_file(index, document_names, args.questions)
        return
    first_set = json.loads(paths.QUESTIONS.read_text(encoding='utf-8'))['questions']
    development_set = json.loads((paths.ROOT / 'evals' / 'development.json').read_text(encoding='utf-8'))['questions']
    missing = check(index, document_names, first_set, development_set)
    evidence_lines = sum(len(question['evidence']) for question in development_set)
    figures = sum(len(figure_references(text)) for question in first_set
                  for text in (list(question['evidence'].values()) if isinstance(question.get('evidence'), dict) else [question.get('evidence', '')]) + [question.get('also_right', '')])
    print(f'Development set evidence lines: {evidence_lines}. Figures in the first set: {figures}. Not found on their page: {len(missing)}.')
    for line in missing:
        print('  ' + line)


def check_one_file(index: dict[str, str], document_names: list[str], question_file: str) -> None:
    """Prints how many evidence lines a question file gives and each one that is not on its page."""
    # Joining an absolute path to the root gives the absolute path, so both kinds of path work.
    questions = json.loads((paths.ROOT / question_file).read_text(encoding='utf-8'))['questions']
    missing = check(index, document_names, [], questions)
    evidence_lines = sum(len(question['evidence']) for question in questions)
    print(f'Evidence lines in {question_file}: {evidence_lines}. Not found on their page: {len(missing)}.')
    for line in missing:
        print('  ' + line)


if __name__ == '__main__':
    main()
