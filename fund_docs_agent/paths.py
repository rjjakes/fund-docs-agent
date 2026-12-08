"""Where the project keeps its files: the document list, the PDFs, the index, the question sets and the saved runs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_LIST = ROOT / 'documents.txt'
PDF_FOLDER = ROOT / 'data' / 'pdfs'
INDEX = ROOT / 'data' / 'index.json'
QUESTIONS = ROOT / 'evals' / 'questions.json'
RUNS = ROOT / 'runs'
