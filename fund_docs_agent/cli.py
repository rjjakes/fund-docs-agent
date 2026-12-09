"""Ask the agent a question about Artemis funds, or run the test questions and score two models.

The agent sees the fund documents only through a search tool, and every step it takes is shown and saved.

  uv run fund-docs ask "Which Artemis fund had the highest operating charges?"   (default model: haiku)
  uv run fund-docs ask --model sonnet "..."
  uv run fund-docs eval                       (all test questions, haiku and sonnet)
  uv run fund-docs eval --models haiku --only Q1,Q3
  uv run fund-docs eval --questions evals/development.json --reps 2
  uv run fund-docs scorecard 20261208-120000
  uv run fund-docs gate 20261209-120000 --against 20261208-120000   (exits with 1 if the run did worse)

Data: data/index.json, built by download_pdfs.sh and uv run build-index.
Test sets: evals/questions.json, 8 questions, and evals/development.json, 25 questions, both used while changing the agent.
The 25 were held out until the baseline runs of 2026-12-08, before any change was chosen from their answers.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from fund_docs_agent import gate, model, paths, tracing
from fund_docs_agent.agent import SEARCH_LIMIT, run
from fund_docs_agent.checks import check_sources
from fund_docs_agent.scorecard import scorecard
from fund_docs_agent.scoring import abstained, funds_not_checked, outcome, score
from fund_docs_agent.search import Search


def short(document) -> str:
    """Returns a document's file name in a shorter form, such as 'Annual report, Investment Funds ICVC (28-02-2026)'."""
    match = re.match(r'(Annual-report|KIID)_Artemis-(.+?)_(\d\d-\d\d-\d{4})', str(document))
    if not match:
        return str(document)
    kind = 'Annual report' if match.group(1) == 'Annual-report' else 'KIID'
    return f"{kind}, {match.group(2).replace('-', ' ')} ({match.group(3)})"


def show_step(step: dict, width: int = 500) -> None:
    """Prints one step of a run as it happens."""
    kind = step['kind']
    if kind == 'thinking':
        words = step['text'].replace('\n', ' ')
        print(f"\n[{step['n']}] thinking: {words[:width]}{' ...' if len(words) > width else ''}")
    elif kind == 'text':
        print(f"\n[{step['n']}] says: {step['text']}")
    elif kind == 'search' and step.get('refused'):
        print(f"\n[{step['n']}] search refused, limit reached: \"{step['query']}\"")
    elif kind == 'search':
        print(f"\n[{step['n']}] search {step['number']} of {SEARCH_LIMIT}: \"{step['query']}\"")
        for result in step['results']:
            print(f"      -> {short(result['document'])}, p{result['page']}")
    elif kind == 'stop':
        print(f"\n[{step['n']}] stopped: {step['text']}")
    sys.stdout.flush()


def save(trace: dict, *parts: str) -> str:
    """Saves a trace as JSON under runs/ and returns its path from the repository root."""
    path = os.path.join(paths.RUNS, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(trace, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    return os.path.relpath(path, paths.ROOT)


def ask(args) -> None:
    """Answers one question, showing each step, then the answer, its quote checks and its tokens."""
    if tracing.start_tracing():
        print('Sending traces to the OpenTelemetry endpoint in the environment.')
    search = Search()
    print(f"Question: {args.question}\nModel: {model.MODELS[args.model]}")
    tags = ['ask', model.MODELS[args.model]]
    with tracing.tracer.start_as_current_span('ask', attributes=tracing.question_attributes(args.question, tags)) as root:
        trace = run(args.question, args.model, search, on_step=show_step)
        root.set_attributes(tracing.outcome_attributes(trace))
    answer, total = trace['answer'], trace['total']
    print('\n' + '=' * 70)
    if answer is None:
        print(f"No answer ({trace['stop']}).")
    else:
        print(('ANSWER: ' if answer['answerable'] else 'NOT ANSWERABLE: ') + answer['answer_text'])
        print('\nWhere it came from:')
        for check in check_sources(trace, search):
            source = check['source']
            print(f"  - {short(source['file'])}, p{source['page']}: \"{source['quote']}\"")
            print(f"      checked: line is on that page: {'yes' if check['on_page'] else 'NO'}; "
                  f"page was returned by a search: {'yes' if check['returned'] else 'NO'}")
        print(f"\nHow sure: {answer['confidence']}. Why not higher: {answer['why_not_higher']}")
    print(f"\n{trace['model']} | searches {trace['searches']} of {SEARCH_LIMIT} | tokens in {total['input'] + total['write'] + total['read']:,} "
          f"({total['read']:,} from cache), out {total['output']:,} | {trace['seconds']} s")
    print('Trace saved:', save(trace, 'ask', time.strftime('%Y%m%d-%H%M%S') + f'-{args.model}.json'))


def evaluate(args) -> None:
    """Runs each test question on each model, scores and checks every answer, saves each trace, and prints the scorecard."""
    if tracing.start_tracing():
        print('Sending traces to the OpenTelemetry endpoint in the environment.')
    search = Search()
    question_path = os.path.join(paths.ROOT, args.questions) if not os.path.isabs(args.questions) else args.questions
    data = json.load(open(question_path, encoding='utf-8'))
    questions = [question for question in data['questions'] if not args.only or question['id'] in args.only.split(',')]
    models = args.models.split(',')
    stamp = args.into or time.strftime('%Y%m%d-%H%M%S')
    client = model.new_client()
    jobs = [(model_key, question, rep) for model_key in models for question in questions for rep in range(1, args.reps + 1)]
    print(f"Running {len(questions)} questions x {args.reps} on {', '.join(model.MODELS[m] for m in models)} "
          f"({len(jobs)} runs, {args.workers} at a time)...")

    def one(job):
        model_key, question, rep = job
        tags = ['eval', model.MODELS[model_key]]
        with tracing.tracer.start_as_current_span(f"eval {question['id']}", attributes=tracing.question_attributes(question['text'], tags)) as root:
            try:
                trace = run(question['text'], model_key, search, client=client)
            except Exception as error:
                # One failed run is recorded and does not stop the others.
                tracing.mark_failed(root, error)
                trace = dict(question=question['text'], model=model.MODELS[model_key], answer=None,
                             stop=f'error: {type(error).__name__}: {str(error)[:300]}', searches=0, pages_returned=[], steps=[],
                             requests=[], total=dict(input=0, write=0, read=0, output=0), seconds=0)
            trace['id'], trace['rep'] = question['id'], rep
            trace['match'], trace['given'] = score(question, trace['answer'])
            trace['abstained'] = abstained(trace['answer'])
            trace['sources_checked'] = check_sources(trace, search)
            trace['funds_not_checked'] = funds_not_checked(question, trace['answer'])
            root.set_attributes(tracing.outcome_attributes(trace) | tracing.score_attributes(trace, stamp))
        save(trace, 'eval', stamp, f"{model_key}-{question['id']}" + (f"-r{rep}" if args.reps > 1 else '') + '.json')
        print(f"  done: {model.MODELS[model_key]} {question['id']} run {rep} -> {outcome(trace)} ({trace['seconds']} s)")
        sys.stdout.flush()
        return trace

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, jobs))
    scorecard(stamp, data['questions'], question_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='cmd', required=True)
    ask_parser = commands.add_parser('ask', help='ask one question and see every step')
    ask_parser.add_argument('question')
    ask_parser.add_argument('--model', default='haiku', choices=sorted(model.MODELS))
    eval_parser = commands.add_parser('eval', help='run the test questions and score the models')
    eval_parser.add_argument('--models', default='haiku,sonnet')
    eval_parser.add_argument('--only', default='', help='comma-separated question ids, e.g. Q1,Q3')
    eval_parser.add_argument('--workers', type=int, default=4)
    eval_parser.add_argument('--into', default='', help='add the answers to an existing run folder under runs/eval/')
    eval_parser.add_argument('--questions', default=os.path.relpath(paths.QUESTIONS, paths.ROOT), help='question file, e.g. evals/development.json')
    eval_parser.add_argument('--reps', type=int, default=1, help='runs of each question on each model')
    scorecard_parser = commands.add_parser('scorecard', help='print the scorecard of a saved run')
    scorecard_parser.add_argument('run', help='run folder name under runs/eval/')
    scorecard_parser.add_argument('--questions', default=os.path.relpath(paths.QUESTIONS, paths.ROOT))
    gate_parser = commands.add_parser('gate', help='check a run against an earlier one, question by question')
    gate_parser.add_argument('run', help='run folder name under runs/eval/')
    gate_parser.add_argument('--against', required=True, help='the earlier run folder name to compare with')
    args = parser.parse_args()
    if args.cmd == 'ask':
        ask(args)
    elif args.cmd == 'eval':
        evaluate(args)
    elif args.cmd == 'gate':
        sys.exit(gate.check(args.run, args.against))
    else:
        question_path = os.path.join(paths.ROOT, args.questions)
        scorecard(args.run, json.load(open(question_path, encoding='utf-8'))['questions'], question_path)


if __name__ == '__main__':
    main()
