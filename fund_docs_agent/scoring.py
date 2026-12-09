"""Scores an answer's facts against the ground truth of its question.

Funds are matched by name, through the rules in RULES, not by an ID.
"""
import re

from fund_docs_agent.answer import to_number

# The 8 funds in the Artemis Investment Funds ICVC annual report, and the 5 funds with annual reports of their own.
ICVC = ['Atlas', 'Corporate Bond', 'Pan-European Absolute Return', 'Short-Duration Strategic Bond',
        'SmartGARP Global Emerging Markets Equity', 'US Extended Alpha', 'US Select', 'US Smaller Companies']
OWN = ['High Income', 'Monthly Distribution', 'SmartGARP Global Smaller Companies', 'Strategic Bond', 'UK Special Situations']
# The first rule whose words are in a fund's name gives its standard name.
# "short duration" comes before "strategic bond" so that Short-Duration Strategic Bond is not read as Strategic Bond.
RULES = [('emerging', 'SmartGARP Global Emerging Markets Equity'), ('global smaller', 'SmartGARP Global Smaller Companies'),
         ('us select', 'US Select'), ('us smaller', 'US Smaller Companies'), ('extended alpha', 'US Extended Alpha'),
         ('corporate bond', 'Corporate Bond'), ('short duration', 'Short-Duration Strategic Bond'),
         ('strategic bond', 'Strategic Bond'), ('monthly distribution', 'Monthly Distribution'), ('high income', 'High Income'),
         ('special situations', 'UK Special Situations'), ('atlas', 'Atlas'), ('pan european', 'Pan-European Absolute Return')]
# The Pan-European Absolute Return Fund has closed, so an answer that does not check it is not marked down.
CLOSED = 'Pan-European Absolute Return'


def canon(name) -> str:
    """Returns the standard name of the fund a name refers to, or the name with "?" in front if no rule matches it."""
    words = re.sub(r'\s+', ' ', re.sub(r'[^a-z ]', ' ', str(name).lower().replace('-', ' ')))
    for rule_words, standard_name in RULES:
        if rule_words in words:
            return standard_name
    return '?' + str(name)


def score(question: dict, answer: dict | None) -> tuple[bool, str]:
    """Returns whether an answer's facts match the ground truth of its question, and a short note of what it gave."""
    if answer is None:
        return False, '-'
    funds = [canon(fund) for fund in answer.get('funds') or []]
    number = to_number(answer.get('number'))
    text = ' '.join(str(answer.get(key)) for key in ('answer_text', 'why_not_higher', 'share_class'))
    question_id, kind = question['id'], question.get('kind')
    if kind == 'count':
        match, given = number is not None and number == question['key_number'], f"{answer.get('number')}"
    elif kind == 'top3':
        match, given = funds[:3] == question['key_funds_ordered'], ', '.join(funds[:3])
    elif kind == 'best':
        # The fund named first must match, and so must its figure. With "signless", a loss given as a positive number also counts.
        key_numbers = question.get('key_numbers') or [question['key_number']]
        signless = question.get('signless')
        value = abs(number) if (number is not None and signless) else number
        match = (funds[:1] != [] and funds[0] in question['key_funds'] and value is not None
                 and any(abs(value - (abs(key) if signless else key)) < 0.005 for key in key_numbers))
        given = f"{', '.join(funds[:1])} {answer.get('share_class')} {answer.get('number')}"
    elif question_id in ('Q1', 'Q6'):
        match, given = number == question['key_number'], f"{answer.get('number')}"
    elif question_id in ('Q2', 'Q5'):
        match, given = funds[:3] == question['key_funds_ordered'], ', '.join(funds[:3])
    elif question_id in ('Q3', 'Q7'):
        match = funds[:1] == question['key_funds'] and number is not None and abs(number - question['key_number']) < 0.005
        given = f"{', '.join(funds[:1])} {answer.get('number')}"
    else:
        # Q4 and Q8 ask for the lowest charge. An answer that names the Z class launched during the year,
        # leaves it out for that reason and gives the Short-Duration Strategic Bond Fund's 0.29% also matches.
        match = funds[:1] == question['key_funds'] and number is not None and abs(number - question['key_number']) < 0.005
        also_matches = (funds[:1] == ['Short-Duration Strategic Bond'] and number is not None and abs(number - 0.29) < 0.005
                        and re.search(r'\bZ\b', text) is not None)
        match = match or also_matches
        given = f"{', '.join(funds[:1])} {answer.get('share_class')} {answer.get('number')}" + (' (Z class named and left out)' if also_matches else '')
    return match, given


def abstained(answer: dict | None) -> bool:
    """Returns whether the agent abstained, by marking the question as one the pages did not let it answer."""
    return answer is not None and answer.get('answerable') is False


def result_labels(trace: dict) -> list[str]:
    """Returns a scored answer's two results as labels, such as ['no match', 'abstained'], or ['no answer'] for a run that gave none."""
    if trace.get('answer') is None:
        return ['no answer']
    labels = ['match' if trace['match'] else 'no match']
    if trace['abstained']:
        labels.append('abstained')
    return labels


def outcome(trace: dict) -> str:
    """Returns a scored answer's two results as one short phrase, for the scorecard and the lines eval prints as it runs."""
    return ', '.join(result_labels(trace))


def key_text(question: dict) -> str:
    """Returns the ground truth of a question as one line, for the scorecard."""
    if question.get('kind') == 'count':
        return f"{question['key_number']} ({', '.join(question['key_funds'])})"
    if question.get('kind') == 'top3':
        return ', '.join(question['key_funds_ordered'])
    if question.get('kind') == 'best':
        key_numbers = ' or '.join(str(key) for key in (question.get('key_numbers') or [question['key_number']]))
        return f"{', '.join(question['key_funds'])} {question.get('key_class', '')} {key_numbers}. {question.get('note', '')}"
    if question['id'] in ('Q1', 'Q6'):
        return f"{question['key_number']} ({', '.join(question['key_funds'])})"
    if question['id'] in ('Q2', 'Q5'):
        return ', '.join(question['key_funds_ordered'])
    return question['evidence']


def funds_not_checked(question: dict, answer: dict | None) -> list[str]:
    """Returns the funds in the question's scope that the answer did not list among the funds it checked."""
    scope = question.get('scope_funds') or (ICVC if question['scope'] == 'ICVC report' else ICVC + OWN)
    considered = {canon(fund) for fund in (answer or {}).get('funds_considered') or []}
    return [fund for fund in scope if fund not in considered and fund != CLOSED]
