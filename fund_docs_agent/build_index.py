"""Builds the search index, data/index.json, from the PDFs that download_pdfs.sh puts in data/pdfs/.

Each page becomes one passage, so every table stays with its headers.
Usage, from the repository root: uv run build-index
"""
import json
import re
from pathlib import Path

import pdfplumber

from fund_docs_agent.paths import DOCUMENT_LIST, INDEX, PDF_FOLDER


def document_names(document_list: Path) -> list[str]:
    """Returns each listed document's name: the file name in its URL, without .pdf."""
    names = []
    for line in document_list.read_text(encoding='utf-8').splitlines():
        url = line.split()[1]
        names.append(url.rsplit('/', 1)[1].removesuffix('.pdf'))
    return names


def clean_page_text(text: str) -> str:
    """Removes the invisible zero-width non-joiner, spaces at line ends, blank lines at either end, and runs of more than two blank lines."""
    text = text.replace('‌', '')
    # pdfplumber pads every line with spaces to the page's width. Without this, a line of spaces would not count as blank.
    text = '\n'.join(line.rstrip() for line in text.splitlines())
    # Only newlines are stripped from the ends, because leading spaces keep a table's columns in place.
    return re.sub(r'\n{4,}', '\n\n\n', text.strip('\n'))


def sort_key(passage: dict) -> str:
    """Returns the key the index is sorted by: the document name, then the page number."""
    # The page number is padded to two digits, so page 100 sorts between pages 10 and 11.
    # The search breaks ties between equal scores by index order, so changing this order changes what some searches return.
    return f"{passage['document']}__p{passage['page']:02d}.txt"


def page_passages(document: str, pdf_path: Path) -> list[dict]:
    """Returns one passage for each page of the PDF that has text."""
    passages = []
    with pdfplumber.open(pdf_path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            # Layout mode keeps text where it is printed, so a table's figures stay under their column headings.
            # pypdf was tried first and dropped: its layout mode split figures such as 51.54 into "5" and "1.54".
            text = clean_page_text(page.extract_text(layout=True))
            if text.strip():
                passages.append({'id': f'{document}|p{number}', 'document': document, 'page': number, 'text': text})
    return passages


def build_index(document_list: Path, pdf_folder: Path, index_path: Path) -> None:
    """Writes the index for every document in the list and prints its size."""
    names = document_names(document_list)
    passages = []
    for number, name in enumerate(names, start=1):
        # Reading all 49 PDFs takes about 20 seconds, so each document is shown as it starts.
        print(f'[{number}/{len(names)}] {name}', flush=True)
        passages += page_passages(name, pdf_folder / f'{name}.pdf')
    passages.sort(key=sort_key)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(passages), encoding='utf-8')

    print(f'{len(names)} documents, {len(passages)} passages')
    lengths = sorted(len(p['text']) for p in passages)
    print('passage length: median', lengths[len(lengths) // 2], 'max', lengths[-1])


def main() -> None:
    """Builds the project's index from its document list and downloaded PDFs."""
    build_index(DOCUMENT_LIST, PDF_FOLDER, INDEX)


if __name__ == '__main__':
    main()
