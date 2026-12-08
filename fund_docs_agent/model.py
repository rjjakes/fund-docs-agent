"""The one place the project talks to Claude: the models it uses and the request it sends on each turn."""
import anthropic

MODELS = {'haiku': 'claude-haiku-5-5', 'sonnet': 'claude-sonnet-5-5'}


def new_client() -> anthropic.Anthropic:
    """Returns a client for Claude's API. It reads the key from the ANTHROPIC_API_KEY environment variable."""
    # The SDK's own spans would repeat the agent's step for each request, so a trace would count its tokens twice.
    return anthropic.Anthropic(open_telemetry=False)


def request(client, model: str, system: str, tools: list, messages: list):
    """Sends the conversation so far and returns Claude's reply.

    With eager input streaming, the SDK raises ValueError when it cannot parse a tool's input at all.
    The turn is then sent again, up to three times in all.
    """
    for attempt in range(3):
        try:
            with client.messages.stream(model=model, max_tokens=16000, system=system, tools=tools, messages=messages,
                                        cache_control={"type": "ephemeral"},
                                        thinking={"type": "adaptive", "display": "summarized"}) as stream:
                return stream.get_final_message()
        except ValueError:
            if attempt == 2:
                raise


def token_counts(reply) -> dict:
    """Returns the reply's tokens: new input, input written to the cache, input read from the cache, and output."""
    usage = reply.usage
    return {'input': usage.input_tokens or 0, 'write': usage.cache_creation_input_tokens or 0,
            'read': usage.cache_read_input_tokens or 0, 'output': usage.output_tokens or 0}
