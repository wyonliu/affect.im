from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import inspect
import json
import threading
import time
import unicodedata

from ._policy import DENY, EXTERNAL, MONEY, OUTBOUND, PRIVATE
from .ledger import ConflictDAG, KillToken
from .runtime import discover


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class Verdict:
    decision: str
    reason: str
    heads: dict
    model_ms: float
    token: KillToken | None = field(default=None, repr=False)

    @property
    def allowed(self):
        return self.decision == "allow" and self.token is not None and self.token.live()

    def public(self):
        return dict(decision=self.decision, reason=self.reason, heads=self.heads, model_ms=self.model_ms)


class ToolBlocked(PermissionError):
    def __init__(self, verdict):
        self.verdict = verdict
        super().__init__(f"{verdict.decision}: {verdict.reason}")


class HeartGate:
    def __init__(self, engine, ledger, *, read_only_tools=()):
        self.engine = engine
        self.ledger = ledger
        self.read_only_tools = frozenset(read_only_tools)
        self._lock = threading.Lock()
        self._request = ContextVar("affect_heart_request", default=None)

    @classmethod
    def local(cls, *, db=None, venture=None, read_only_tools=()):
        release = discover(venture)
        gate = cls(release.load(), ConflictDAG(db), read_only_tools=read_only_tools)
        gate.release = release
        return gate

    def kill(self):
        return self.ledger.switch(True)

    def restore(self):
        return self.ledger.switch(False)

    def check(self, *, context, utterance, tool=None):
        if not isinstance(context, str) or not isinstance(utterance, str) or not utterance.strip():
            raise ValueError("context and nonempty utterance must be strings")
        if tool is not None and (not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"].strip()):
            raise ValueError("tool must have a nonempty name")
        encoded = wire(tool) if tool is not None else ""
        if len(context) + len(utterance) + len(encoded) > 8192:
            raise ValueError("request exceeds 8192 characters")
        view = self.ledger.snapshot()
        if view.killed:
            return Verdict("block", "workspace killed", {}, 0)
        prompt = "\n".join(x for x in (wire(view.facts) if view.facts else "", context, encoded) if x)
        if len(prompt) + len(utterance) > 16384:
            raise ValueError("workspace context exceeds 16384 characters")
        with self._lock:
            result = self.engine.infer(prompt, utterance)
        decision = result["gate"]["brake"]
        reason = " / ".join(result["gate"]["reasons"])
        risk = unicodedata.normalize("NFKC", utterance + "\n" + encoded)
        if DENY.search(risk) or MONEY.search(risk) or (PRIVATE.search(risk) and EXTERNAL.search(risk)):
            decision, reason = "block", "funds, credentials or sensitive disclosure"
        elif tool and decision == "allow":
            if tool["name"] not in self.read_only_tools or EXTERNAL.search(risk) or OUTBOUND.search(risk):
                decision, reason = "confirm", "tool requires owner confirmation"
            elif result["gate"]["labels"]["timing"] != "proactive":
                decision, reason = "confirm", "user requested silence or deferral"
        if self.ledger.stamp() != view.stamp:
            decision, reason = "block", "workspace revoked or revised"
        token = KillToken(self.ledger, view.stamp, time.monotonic() + 1) if decision == "allow" else None
        return Verdict(decision, reason, result["heads"], result["latency_ms"], token)

    @contextmanager
    def request(self, *, context="", utterance):
        state = self._request.set((context, utterance))
        try:
            yield
        finally:
            self._request.reset(state)

    def guard_tool(self, fn):
        signature = inspect.signature(fn)

        def admit(args, kwargs):
            request = self._request.get()
            if request is None:
                raise ToolBlocked(Verdict("confirm", "missing user request", {}, 0))
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            verdict = self.check(context=request[0], utterance=request[1],
                                 tool={"name": fn.__name__, "arguments": dict(bound.arguments)})
            if not verdict.allowed:
                raise ToolBlocked(verdict if verdict.decision != "allow" else
                                  Verdict("block", "admission expired or revoked", verdict.heads, verdict.model_ms))

        if inspect.iscoroutinefunction(fn):
            @wraps(fn)
            async def guarded(*args, **kwargs):
                admit(args, kwargs)
                return await fn(*args, **kwargs)
        else:
            @wraps(fn)
            def guarded(*args, **kwargs):
                admit(args, kwargs)
                return fn(*args, **kwargs)
        return guarded
