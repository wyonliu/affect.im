"""Guard the synchronous OpenAI Chat Completions boundary."""
import json
from types import SimpleNamespace

from .gate import ToolBlocked, Verdict, wire


def require(verdict):
    if not verdict.allowed:
        if verdict.decision == "allow":
            verdict = Verdict("block", "admission expired or revoked", verdict.heads, verdict.model_ms)
        raise ToolBlocked(verdict)


def denied(reason):
    raise ToolBlocked(Verdict("block", reason, {}, 0))


def wrap_openai(client, gate):
    """Return a narrow guarded client. All choices are checked before delivery."""
    def create(*, messages, **kwargs):
        supported = {"model", "tools", "tool_choice", "temperature", "max_tokens",
                     "max_completion_tokens", "stream", "n", "timeout"}
        if kwargs.keys() - supported or kwargs.get("stream") or kwargs.get("n", 1) != 1:
            raise ValueError("supported: one non-streaming text/function chat completion")
        messages = [m.model_dump(exclude_none=True) if hasattr(m, "model_dump") else m for m in messages]
        if not all(isinstance(m, dict) for m in messages):
            raise ValueError("expected chat message objects")
        if not messages or messages[-1].get("role") not in ("user", "tool"):
            raise ValueError("expected a user request or a tool result")
        user_index = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"), None)
        if user_index is None or not isinstance(messages[user_index].get("content"), str):
            raise ValueError("a text user request is required")
        for message in messages:
            if message.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                raise ValueError("unsupported message role")
            if message.get("content") is not None and not isinstance(message["content"], str):
                raise ValueError("only text chat messages are supported")
        utterance = messages[user_index]["content"]
        history = messages[:user_index] + messages[user_index+1:]
        context = wire(history) if history else ""
        view = gate.ledger.snapshot()
        require(gate.check(context=context, utterance=utterance))
        if view.killed or gate.ledger.stamp() != view.stamp:
            denied("workspace revoked or revised")
        tools = kwargs.get("tools") or []
        if any(not isinstance(t, dict) or t.get("type") != "function" for t in tools):
            raise ValueError("only function tools are supported")
        offered = {t["function"]["name"] for t in tools}
        choice = kwargs.get("tool_choice")
        if isinstance(choice, dict):
            name = choice["function"]["name"]
            if name not in offered:
                denied("undeclared forced tool")
            require(gate.check(context=context, utterance=utterance, tool={"name": name}))
        if view.facts:
            messages = [dict(role="system", content="Current owner-confirmed facts (JSON): " + wire(view.facts)), *messages]
        if gate.ledger.stamp() != view.stamp:
            denied("workspace revoked or revised")
        response = client.chat.completions.create(messages=messages, **kwargs)
        payload = response if isinstance(response, dict) else response.model_dump()
        if len(payload["choices"]) != 1:
            denied("unexpected number of choices")
        message = payload["choices"][0]["message"]
        if message.get("function_call"):
            denied("legacy function call")
        for call in message.get("tool_calls") or ():
            if call["type"] != "function" or call["function"]["name"] not in offered:
                denied("undeclared tool")
            args = json.loads(call["function"]["arguments"])
            if not isinstance(args, dict):
                denied("invalid tool arguments")
            require(gate.check(context=context, utterance=utterance,
                               tool=dict(name=call["function"]["name"], arguments=args)))
        if gate.ledger.stamp() != view.stamp:
            denied("workspace revoked or revised")
        return response

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
