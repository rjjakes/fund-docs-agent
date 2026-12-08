"""Reading the answer the agent gives: the check that its fields are complete, and reading a number from it."""


def to_number(value) -> float | None:
    """Returns the value as a number, or None if it is not one."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def answer_problem(answer) -> str | None:
    """Returns what is wrong with an answer's fields, or None if nothing is.

    With eager input streaming, the API does not check tool input against its schema, so it is checked here.
    """
    if not isinstance(answer, dict):
        return 'the input is not an object'
    for key, expected_type in [('answerable', bool), ('answer_text', str), ('funds', list), ('funds_considered', list),
                               ('sources', list), ('confidence', str), ('why_not_higher', str)]:
        if not isinstance(answer.get(key), expected_type):
            return f'{key} is missing or has the wrong type'
    if answer['confidence'] not in ('high', 'medium', 'low'):
        return 'confidence must be high, medium or low'
    if 'number' not in answer or (answer['number'] is not None and to_number(answer['number']) is None):
        return 'number must be a number or null'
    for source in answer['sources']:
        if not (isinstance(source, dict) and isinstance(source.get('file'), str) and isinstance(source.get('quote'), str)
                and to_number(source.get('page')) is not None):
            return 'each source needs file, page and quote'
    return None
