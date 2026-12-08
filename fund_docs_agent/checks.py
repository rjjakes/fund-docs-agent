"""Checks each line the agent quoted: is it on the page it cites, and did a search in the same run return that page?"""
import os
import re

from fund_docs_agent.answer import to_number


def normalise(text) -> str:
    """Joins runs of whitespace into single spaces, removes the invisible zero-width non-joiner, and lower-cases the text."""
    return re.sub(r'\s+', ' ', str(text).replace('‌', '')).strip().lower()


def check_sources(result: dict, search) -> list[dict]:
    """Returns one check for each source in the run's answer."""
    checks = []
    for source in (result['answer'] or {}).get('sources') or []:
        # The cited file name loses any folder, any .txt or .pdf ending and any page ending such as __p05.
        # Other forms, such as ", page 2" copied from a search result's header, are not removed.
        file_name = re.sub(r'(__p\d+)?(\.txt|\.pdf)?$', '', os.path.basename(str(source.get('file'))))
        page_id = f"{file_name}|p{int(to_number(source.get('page')) or 0)}"
        quote = normalise(source.get('quote'))
        page_text = normalise(search.by_id.get(page_id, {}).get('text', ''))
        # A quote also counts if it matches with every space removed, because a copied line can be spaced differently.
        on_page = bool(quote) and (quote in page_text or quote.replace(' ', '') in page_text.replace(' ', ''))
        checks.append(dict(source=source, page_id=page_id, on_page=on_page, returned=page_id in result['pages_returned']))
    return checks
