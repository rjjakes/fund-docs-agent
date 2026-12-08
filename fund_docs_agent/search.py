"""Searches the index of document pages with Okapi BM25, a standard formula for ranking pages against the words of a query."""
import json
import math
import re
from collections import Counter
from pathlib import Path

from fund_docs_agent.paths import INDEX

# The settings follow NumTrace (arXiv 2610.34887): Okapi BM25 with k1 1.5 and b 0.75 (its Appendix D),
# and five passages per search (its section 2.4). Here a passage is one whole page.
TOP_K = 5
K1 = 1.5
B = 0.75
# A word on more than half the pages would get a negative weight, so it gets this share of the average weight instead.
EPS = 0.25


def tokens(text: str) -> list[str]:
    """Splits text into lower-case words and numbers, with thousands commas removed so that 1,234 matches 1234."""
    return [token.replace(',', '') for token in re.findall(r'[a-z]+|\d+(?:[.,]\d+)*', text.lower())]


def compact(text: str) -> str:
    """Shortens runs of spaces and blank lines in a page's text, so that five pages fit in one tool result."""
    # A tab copied into a quote breaks the JSON of the model's tool input.
    text = text.replace('\t', '  ')
    text = re.sub(r' {3,}', '  ', text)
    text = re.sub(r'[ \t]+\n', '\n', text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


class Search:
    """Ranks every page of the index against a query and returns the best ones."""

    def __init__(self, index_path: Path = INDEX):
        self.pages = json.loads(Path(index_path).read_text(encoding='utf-8'))
        self.by_id = {page['id']: page for page in self.pages}
        # The file name's words are searched along with the page, so a query can name a fund or a document type.
        page_tokens = [tokens(page['document'].replace('-', ' ').replace('_', ' ') + ' ' + page['text']) for page in self.pages]
        self.lengths = [len(page) for page in page_tokens]
        self.average_length = sum(self.lengths) / len(page_tokens)
        self.counts = [Counter(page) for page in page_tokens]
        page_count = len(page_tokens)
        pages_with_word = Counter(word for counts in self.counts for word in counts)
        idf = {word: math.log(page_count - n + 0.5) - math.log(n + 0.5) for word, n in pages_with_word.items()}
        floor = EPS * sum(idf.values()) / len(idf)
        self.idf = {word: (weight if weight >= 0 else floor) for word, weight in idf.items()}

    def __call__(self, query: str, limit: int = TOP_K) -> list[dict]:
        query_tokens = tokens(query)
        scores = []
        for i, counts in enumerate(self.counts):
            score = 0.0
            for token in query_tokens:
                count = counts.get(token, 0)
                if count:
                    score += self.idf.get(token, 0) * count * (K1 + 1) / (count + K1 * (1 - B + B * self.lengths[i] / self.average_length))
            scores.append(score)
        # Python's sort keeps equal scores in index order, which decides ties.
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.pages[i] for i in ranked[:limit]]
