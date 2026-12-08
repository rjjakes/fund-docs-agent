"""A stand-in for Claude's API that plays back fixed replies and records each request, so tests need no API key and cost nothing."""
from types import SimpleNamespace


def thinking(text: str) -> SimpleNamespace:
    return SimpleNamespace(type='thinking', thinking=text)


def text(words: str) -> SimpleNamespace:
    return SimpleNamespace(type='text', text=words)


def tool_use(tool_id: str, name: str, tool_input) -> SimpleNamespace:
    return SimpleNamespace(type='tool_use', id=tool_id, name=name, input=tool_input)


def reply(*content, stop_reason: str = 'tool_use', input_tokens: int = 100, written: int = 0, read: int = 0, output_tokens: int = 20) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=input_tokens, cache_creation_input_tokens=written, cache_read_input_tokens=read, output_tokens=output_tokens)
    return SimpleNamespace(content=list(content), stop_reason=stop_reason, usage=usage)


class FakeClient:
    """Answers each request with the next reply in its list. An exception in the list is raised instead, as the SDK would raise it."""

    def __init__(self, replies: list):
        self.replies = list(replies)
        self.requests = []
        # The agent calls client.messages.stream(...), so the client stands in for its own messages attribute.
        self.messages = self

    def stream(self, **request):
        # The agent adds to its message list after each turn, so a copy records what was sent at the time.
        self.requests.append({**request, 'messages': list(request['messages'])})
        next_reply = self.replies.pop(0)
        if isinstance(next_reply, Exception):
            raise next_reply
        return _Stream(next_reply)


class _Stream:
    def __init__(self, final_reply):
        self.final_reply = final_reply

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        return False

    def get_final_message(self):
        return self.final_reply
