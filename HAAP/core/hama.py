"""Scope-checked Affection Token compilation and bounded two-mode modulation."""
from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import Callable, Literal
from uuid import uuid4

Mode = Literal["exec", "amplify"]
Authority = Literal["owner", "receipt", "peer", "legacy_draft"]
AUTHORITY = {"owner": 3, "receipt": 2, "peer": 1, "legacy_draft": 0}
FRAME_SLOTS = ("ActivePolicy", "DomainAnchor", "SupersededBan", "ProvenanceID")


@dataclass(frozen=True)
class Evidence:
    id: str
    scope: str
    slot: str
    value: str
    version: int
    authority: Authority
    verified: bool = False

    def __post_init__(self):
        if (not all((self.id, self.scope, self.slot, self.value)) or type(self.version) is not int
                or self.version < 0 or self.authority not in AUTHORITY):
            raise ValueError("Invalid evidence")
        if self.authority == "receipt" and not self.verified:
            raise ValueError("Independently verify the receipt before admitting it")


@dataclass(frozen=True)
class Uplink:
    intent: str
    scope: str
    permissions: frozenset[str]
    mode: Mode
    fatigue: float
    budget: int
    unit: Literal["characters", "tokens"] = "characters"

    def __post_init__(self):
        object.__setattr__(self, "permissions", frozenset(self.permissions))
        if (not self.intent.strip() or not self.scope or self.mode not in ("exec", "amplify")
                or not 0 <= self.fatigue <= 1 or type(self.budget) is not int or self.budget < 1
                or self.unit not in ("characters", "tokens")):
            raise ValueError("Invalid Affection Token uplink")

    def to_wire(self):
        return dict(direction="up", mode=self.mode, intent=self.intent, scope=self.scope,
                    permissions=sorted(self.permissions), fatigue=self.fatigue)


def authorized(evidence, scope):
    """Resolve stable current/version order inside the trusted ingestion boundary."""
    by_id = {}
    for item in evidence:
        if item.scope != scope:
            continue
        if by_id.setdefault(item.id, item) != item:
            raise ValueError(f"Conflicting records share an evidence ID: {item.id}")
    return tuple(by_id.values())


def current_slots(evidence, scope):
    slots = {}
    for item in sorted(authorized(evidence, scope), key=lambda r: (AUTHORITY[r.authority], r.version, r.id)):
        if AUTHORITY[item.authority] < AUTHORITY["receipt"]:
            continue
        previous = slots.get(item.slot)
        if previous and (previous.authority, previous.version) == (item.authority, item.version):
            if previous.value != item.value:
                raise ValueError(f"Conflicting authoritative values for {item.slot} at version {item.version}")
        slots[item.slot] = item
    return slots


class KillToken:
    """An invocation-scoped, one-second in-process revocation lease."""
    def __init__(self, *, clock=monotonic):
        self.id = str(uuid4())
        self._clock = clock
        self._deadline = clock() + 1
        self._revoked = False

    def revoke(self):
        self._revoked = True

    def require_live(self):
        if self._revoked or self._clock() >= self._deadline:
            raise PermissionError("Affection Token expired or revoked")

    def to_wire(self):
        return {"id": self.id, "ttl_ms": 1000}


class BudgetExceeded(ValueError):
    """The indispensable frame does not fit in the receiving budget."""


@dataclass(frozen=True)
class Downlink:
    uplink: Uplink
    text: str
    belief: str
    slots: dict
    provenance: dict[str, str]
    kill_token: KillToken

    def to_wire(self):
        return dict(direction="down", mode=self.uplink.mode, scope=self.uplink.scope,
                    bandwidth={"limit":self.uplink.budget,"unit":self.uplink.unit}, belief=self.belief,
                    text=self.text, slots=self.slots, provenance=self.provenance,
                    KillToken=self.kill_token.to_wire())

    def dispatch(self, effect):
        if self.uplink.mode != "exec" or "dispatch" not in self.uplink.permissions:
            raise PermissionError("Executable dispatch requires an explicit grant")
        if not self.provenance:
            raise PermissionError("No authorized executable slot")
        self.kill_token.require_live()
        return effect(self)


class HAMA:
    EXEC = "只把当前有授权且有证据的槽位整理为执行草案。保留冲突和缺证据项，勿添加承诺。"
    AMPLIFY = ("先用一句话确认用户原始动机和不可替换的前提。给出一至两个与原路径不同的具体机制或视角，"
               "指出它们会改变什么，最后只问一个能保持选择开放的具体问题。不要代替用户定案或套用通用流程。")

    @staticmethod
    def prompt(packet):
        instruction = HAMA.AMPLIFY if packet.mode == "amplify" else HAMA.EXEC
        unit = "字符" if packet.unit == "characters" else "tokens"
        return f"{instruction} 回答最多{packet.budget}{unit}。"

    def compile(self, packet: Uplink, evidence=(), *, count: Callable[[str], int] | None = None,
                generate: Callable[[str, str], str] | None = None):
        if "read" not in packet.permissions:
            raise PermissionError("Evidence access requires the read grant")
        if count is None and packet.unit != "characters":
            raise ValueError("Token budgets require the active tokenizer's counting function")
        measure = count or len
        authorized_rows = authorized(evidence, packet.scope)
        active = current_slots(authorized_rows, packet.scope)
        provenance = {k: v.id for k, v in active.items()}
        slots = {
            "ActivePolicy": {k: v.value for k,v in active.items() if k != "DomainAnchor"},
            "DomainAnchor": active["DomainAnchor"].value if "DomainAnchor" in active else None,
            "SupersededBan": sorted(r.id for r in authorized_rows if r.slot in active and active[r.slot].id != r.id),
            "ProvenanceID": provenance,
        }
        belief = packet.intent
        if packet.mode == "exec":
            text = "；".join(f"{key}：{row.value}" for key,row in active.items()) or "待确认现行授权。"
        elif generate is None:
            text = f"保留：{belief}\n换个观察点：哪个反例会让你保留方向、改变做法？"
        else:
            text = generate(self.prompt(packet), packet.intent).strip()
        if not text or measure(text) > packet.budget:
            raise BudgetExceeded("Draft exceeded the receiving budget or was empty")
        return Downlink(packet, text, belief, slots, provenance, KillToken())
