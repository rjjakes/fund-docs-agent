"""Sends each run to an OpenTelemetry collector, such as langfuse-lite, as one trace per question.

Attribute names follow OpenTelemetry's conventions for generative AI (gen_ai.*) where those cover a value, and Langfuse's
own names (langfuse.*) for what they do not, such as a step's type, input and output.
Nothing is sent unless OTEL_EXPORTER_OTLP_ENDPOINT or OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is set: without a provider,
OpenTelemetry's spans record nothing.
"""
import json
import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode

from fund_docs_agent.scoring import result_labels

# A tracer taken before start_tracing() still sends its spans to the provider set there.
tracer = trace.get_tracer('fund_docs_agent')


def start_tracing() -> TracerProvider | None:
    """Sends spans to the endpoint set in the environment, if there is one, and returns the provider that sends them."""
    if not (os.environ.get('OTEL_EXPORTER_OTLP_ENDPOINT') or os.environ.get('OTEL_EXPORTER_OTLP_TRACES_ENDPOINT')):
        return None
    # The provider sends any spans still waiting when the program exits.
    provider = TracerProvider(resource=Resource.create({'service.name': 'fund-docs-agent'}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return provider


def as_json(value) -> str:
    """Returns the value as JSON, with the SDK's content blocks turned into plain data."""
    return json.dumps(value, default=_plain_block, ensure_ascii=False)


def _plain_block(block) -> dict:
    fields = block.model_dump(exclude_none=True) if hasattr(block, 'model_dump') else dict(vars(block))
    # A thinking block's signature is a long encoded string that means nothing to a reader.
    fields.pop('signature', None)
    return fields


def question_attributes(question: str, tags: list[str]) -> dict:
    """The attributes of a run's root step, which holds the question."""
    return {'langfuse.observation.type': 'agent', 'gen_ai.operation.name': 'invoke_agent', 'gen_ai.agent.name': 'fund-docs-agent',
            'langfuse.observation.input': question, 'langfuse.trace.tags': tags}


def outcome_attributes(result: dict) -> dict:
    """The answer and how the run stopped, added to the root step when the run ends."""
    answer = result['answer']
    return {'langfuse.observation.output': as_json(answer) if answer else result['stop'],
            'langfuse.trace.metadata.model': result['model'], 'langfuse.trace.metadata.stop': result['stop'],
            'langfuse.trace.metadata.searches': str(result['searches'])}


def score_attributes(result: dict, stamp: str) -> dict:
    """In an eval, the two results of the answer and the quote checks, added to the root step. One eval run's traces share a session."""
    checks = result['sources_checked']
    on_page = sum(1 for check in checks if check['on_page'])
    return {'langfuse.session.id': stamp, 'langfuse.trace.tags': ['eval', result['model'], *result_labels(result)],
            'langfuse.trace.metadata.question_id': result['id'], 'langfuse.trace.metadata.rep': str(result['rep']),
            'langfuse.trace.metadata.match': as_json(result['match']), 'langfuse.trace.metadata.abstained': as_json(result['abstained']),
            'langfuse.trace.metadata.given': result['given'],
            'langfuse.trace.metadata.quotes_on_page': f'{on_page}/{len(checks)}',
            'langfuse.trace.metadata.quote_checks': as_json(checks),
            'langfuse.trace.metadata.funds_not_checked': as_json(result['funds_not_checked'])}


def mark_failed(step, error: Exception) -> None:
    """Marks a run's root step as failed. The error itself is caught, so that the other runs of an eval go on."""
    step.record_exception(error)
    step.set_status(Status(StatusCode.ERROR, f'{type(error).__name__}: {error}'))


def request_attributes(model_name: str, messages: list) -> dict:
    """The attributes of one request to Claude, including the whole conversation sent with it."""
    return {'langfuse.observation.type': 'generation', 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'anthropic',
            'gen_ai.request.model': model_name, 'langfuse.observation.input': as_json(messages)}


def reply_attributes(reply, counts: dict) -> dict:
    """Claude's reply and its tokens, added to the request's step when the reply arrives."""
    return {'langfuse.observation.output': as_json(reply.content), 'gen_ai.response.finish_reasons': [reply.stop_reason],
            'gen_ai.usage.input_tokens': counts['input'] + counts['write'] + counts['read'],
            'gen_ai.usage.cache_creation.input_tokens': counts['write'],
            'gen_ai.usage.cache_read.input_tokens': counts['read'],
            'gen_ai.usage.output_tokens': counts['output']}


def tool_call_attributes(block) -> dict:
    """The attributes of one tool call. A search is a retriever step; any other call is a tool step."""
    return {'langfuse.observation.type': 'retriever' if block.name == 'search_documents' else 'tool',
            'gen_ai.operation.name': 'execute_tool', 'gen_ai.tool.name': block.name, 'gen_ai.tool.call.id': block.id,
            'langfuse.observation.input': as_json(block.input)}


def tool_result_attributes(result: dict) -> dict:
    """What the tool sent back to Claude, added to the tool call's step. A result Claude is told is an error marks the step as one."""
    attributes = {'langfuse.observation.output': result['content']}
    if result.get('is_error'):
        attributes['langfuse.observation.level'] = 'ERROR'
        attributes['langfuse.observation.status_message'] = result['content']
    return attributes
