"""The agent: Claude answers a question about Artemis funds by searching the fund documents, and every step it takes is recorded."""
import time
from pathlib import Path

from fund_docs_agent import model, tracing
from fund_docs_agent.answer import answer_problem
from fund_docs_agent.search import compact

# The prompt file ends with a newline, which is not part of the prompt.
SYSTEM = (Path(__file__).parent / 'prompts' / 'system.md').read_text(encoding='utf-8').strip()
# Six searches per question follow NumTrace (arXiv 2610.34887, its section 2.4).
SEARCH_LIMIT = 6
# The most requests to the model for one question.
TURN_LIMIT = 20

TOOLS = [
    {"name": "search_documents",
     "description": "Search the Artemis fund documents. Returns the five best-matching pages, each with its file name and page number. At most 6 searches per question.",
     "eager_input_streaming": True,
     "input_schema": {"type": "object", "properties": {"query": {"type": "string", "description": "Words to search for"}},
                      "required": ["query"]}},
    {"name": "give_answer",
     "description": "Give the final answer. Call it once, when you have finished.",
     "eager_input_streaming": True,
     "input_schema": {"type": "object", "properties": {
         "answerable": {"type": "boolean", "description": "false if the pages do not let you answer"},
         "answer_text": {"type": "string", "description": "The answer in plain words"},
         "funds": {"type": "array", "items": {"type": "string"},
                   "description": "The fund or funds the answer names, in the order the question asks for"},
         "share_class": {"type": "string", "description": "The share class the answer names, if any"},
         "number": {"type": ["number", "null"],
                    "description": "The single number the question asks for (a count, or a percentage without the % sign), or null"},
         "funds_considered": {"type": "array", "items": {"type": "string"}, "description": "Every fund you checked"},
         "sources": {"type": "array", "items": {"type": "object", "properties": {
             "file": {"type": "string"}, "page": {"type": "integer"},
             "quote": {"type": "string", "description": "One line copied exactly from the page"}},
             "required": ["file", "page", "quote"]}},
         "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
         "why_not_higher": {"type": "string"}},
         "required": ["answerable", "answer_text", "funds", "number", "funds_considered", "sources", "confidence",
                      "why_not_higher"]}},
]


class _Run:
    """What one run has done so far: its steps, its searches, the pages they returned and the accepted answer."""

    def __init__(self, on_step):
        self.on_step = on_step
        self.steps = []
        self.searches = 0
        self.pages_returned = []
        self.answer = None

    def record(self, kind: str, **details) -> None:
        step = dict(n=len(self.steps) + 1, kind=kind, **details)
        self.steps.append(step)
        if self.on_step:
            self.on_step(step)


def _search_result(block, run: _Run, search) -> dict:
    """Runs one search the model asked for, unless its query is empty or the search limit is used up."""
    query = block.input.get('query') if isinstance(block.input, dict) else None
    if not isinstance(query, str) or not query.strip():
        return dict(type='tool_result', tool_use_id=block.id, is_error=True, content='The query must be a non-empty string.')
    if run.searches >= SEARCH_LIMIT:
        run.record('search', query=query, refused=True)
        return dict(type='tool_result', tool_use_id=block.id,
                    content=f'Search limit reached: all {SEARCH_LIMIT} searches are used. Answer from the pages already returned.')
    run.searches += 1
    pages = search(query)
    run.pages_returned += [page['id'] for page in pages]
    run.record('search', query=query, number=run.searches,
               results=[dict(id=page['id'], document=page['document'], page=page['page']) for page in pages])
    body = '\n\n'.join(f"=== Result {rank}: file {page['document']}, page {page['page']} ===\n{compact(page['text'])}"
                       for rank, page in enumerate(pages, 1))
    return dict(type='tool_result', tool_use_id=block.id, content=f'Search {run.searches} of {SEARCH_LIMIT}.\n\n{body}')


def _answer_result(block, run: _Run) -> dict:
    """Accepts the model's answer if its fields are complete, and otherwise asks for it again."""
    problem = answer_problem(block.input)
    if problem:
        return dict(type='tool_result', tool_use_id=block.id, is_error=True,
                    content=f'Answer not accepted: {problem}. Call give_answer again.')
    run.answer = block.input
    run.record('answer', answer=block.input)
    return dict(type='tool_result', tool_use_id=block.id, content='Answer recorded.')


def _tool_result(block, run: _Run, search) -> dict:
    """Carries out one tool call and returns the result to send back to the model."""
    if block.name == 'search_documents':
        return _search_result(block, run, search)
    if block.name == 'give_answer':
        return _answer_result(block, run)
    return dict(type='tool_result', tool_use_id=block.id, is_error=True, content=f'Unknown tool {block.name}.')


def run(question: str, model_key: str, search, on_step=None, client=None) -> dict:
    """Answers one question with one model, and returns the answer and the full trace of the run."""
    model_name = model.MODELS[model_key]
    client = client or model.new_client()
    messages = [{"role": "user", "content": question}]
    this_run = _Run(on_step)
    requests = []
    nudged, stop = False, None
    started = time.time()

    for _ in range(TURN_LIMIT):
        with tracing.tracer.start_as_current_span(f'chat {model_name}', attributes=tracing.request_attributes(model_name, messages)) as step:
            reply = model.request(client, model_name, SYSTEM, TOOLS, messages)
            counts = model.token_counts(reply)
            step.set_attributes(tracing.reply_attributes(reply, counts))
        requests.append(counts)
        for block in reply.content:
            if block.type == 'thinking' and (block.thinking or '').strip():
                this_run.record('thinking', text=block.thinking.strip())
            elif block.type == 'text' and block.text.strip():
                this_run.record('text', text=block.text.strip())
        if reply.stop_reason == 'refusal':
            stop = 'refusal'
            this_run.record('stop', text=f"The model refused: {getattr(reply, 'stop_details', None)}")
            break
        if reply.stop_reason == 'max_tokens':
            stop = 'max_tokens'
            this_run.record('stop', text='The response reached the token limit.')
            break
        messages.append({"role": "assistant", "content": reply.content})
        tool_uses = [block for block in reply.content if block.type == 'tool_use']
        if not tool_uses:
            if nudged:
                stop = 'no answer'
                break
            # A reply without a tool call gets one reminder before the run stops.
            nudged = True
            messages.append({"role": "user", "content": "Call give_answer with your answer."})
            continue
        results = []
        for block in tool_uses:
            with tracing.tracer.start_as_current_span(f'execute_tool {block.name}', attributes=tracing.tool_call_attributes(block)) as step:
                result = _tool_result(block, this_run, search)
                step.set_attributes(tracing.tool_result_attributes(result))
            results.append(result)
        messages.append({"role": "user", "content": results})
        if this_run.answer is not None:
            stop = 'answered'
            break

    total = {key: sum(counts[key] for counts in requests) for key in ('input', 'write', 'read', 'output')}
    return dict(question=question, model=model_name, answer=this_run.answer, stop=stop or 'turn limit',
                searches=this_run.searches, pages_returned=this_run.pages_returned, steps=this_run.steps,
                requests=requests, total=total, seconds=round(time.time() - started, 1))
