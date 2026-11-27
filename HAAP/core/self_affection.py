"""Personal Ontology consolidation and isolated W3 proposal channel."""
from dataclasses import dataclass, replace
from typing import Callable

from haap.core.hama import AUTHORITY, Evidence, authorized, current_slots


@dataclass(frozen=True)
class MemoryUsePlan:
    scope: str
    slots: tuple[str, ...]
    budget: int

    def __post_init__(self):
        if not self.scope or self.budget < 1:
            raise ValueError("Invalid MemoryUsePlan")
        if len(set(self.slots)) != len(self.slots):
            raise ValueError("Duplicate projection slots")


class ConflictDAG:
    """Edges encode supersession directed from an older accepted value to its successor."""
    def __init__(self, evidence, scope):
        self.scope = scope
        rows = authorized(evidence, scope)
        self.active = current_slots(rows, scope)
        self.nodes = tuple(sorted(
            (r for r in rows if AUTHORITY[r.authority] >= AUTHORITY["receipt"]),
            key=lambda r: (r.slot, AUTHORITY[r.authority], r.version, r.id),
        ))
        latest = {}
        edges = []
        for node in self.nodes:
            older = latest.get(node.slot)
            if older and older.value != node.value:
                edges.append({"from":older.id,"to":node.id,"slot":node.slot})
            latest[node.slot] = node
        self.edges = tuple(edges)

    def project(self, plan: MemoryUsePlan, *, count: Callable[[str], int] = len):
        if plan.scope != self.scope:
            raise PermissionError("MemoryUsePlan crosses Personal Ontology scope")
        visible = {key: self.active[key].value for key in plan.slots if key in self.active}
        if count("\n".join(f"{k}: {v}" for k,v in visible.items())) > plan.budget:
            raise ValueError("Projection cannot fit without dropping protected slots")
        return visible

    def to_wire(self, plan):
        if plan.scope != self.scope:
            raise PermissionError("MemoryUsePlan crosses Personal Ontology scope")
        return {
            "scope": self.scope,
            "nodes": [vars(n).copy() for n in self.nodes],
            "edges": list(self.edges),
            "active": {slot: event.id for slot, event in self.active.items()},
            "MemoryUsePlan": {"scope": plan.scope, "slots": list(plan.slots), "budget": plan.budget,
                              "exclude_superseded": True},
        }


@dataclass(frozen=True)
class W3Proposal:
    id: str
    scope: str
    hypothesis: str
    evidence_ids: tuple[str, ...]
    candidate_event: Evidence


class SelfAffection:
    def __init__(self, scope, ledger=()):
        self.scope = scope
        self.ledger = tuple(ledger)
        if any(e.scope != scope for e in self.ledger):
            raise PermissionError("Cross-scope ledger")
        self.dag = ConflictDAG(self.ledger, self.scope)
        self.pending = {}

    def prioritize(self, events):
        """Score (Evidence, surprise, commitment) by surprise × authority × commitment."""
        events = tuple(events)
        for item, surprise, commitment in events:
            if item.scope != self.scope or not (0 <= surprise <= 1 and 0 <= commitment <= 1):
                raise ValueError("Invalid significance observation")
        return sorted(events, key=lambda x: (-x[1]*AUTHORITY[x[0].authority]*x[2], x[0].id))

    def propose(self, proposal: W3Proposal):
        known = {e.id for e in self.dag.nodes}
        if (proposal.scope != self.scope or not proposal.id or not proposal.hypothesis.strip()
                or not proposal.evidence_ids or not set(proposal.evidence_ids) <= known
                or proposal.candidate_event.scope != self.scope):
            raise ValueError("W3 proposals require existing in-scope evidence")
        if self.pending.setdefault(proposal.id, proposal) != proposal:
            raise ValueError("Duplicate W3 candidate ID")

    def promote(self, proposal_id, verdict, event: Evidence, *, approved: bool):
        if (not approved or not verdict.accepted or verdict.candidate_id != proposal_id
                or proposal_id not in self.pending):
            raise PermissionError("Promotion requires its matching Watchman verdict and owner approval")
        if event != self.pending[proposal_id].candidate_event:
            raise PermissionError("Approved event must match the candidate evaluated in W3")
        if event.scope != self.scope or event.authority != "owner":
            raise PermissionError("Only the current owner can change the scoped ledger")
        ledger = self.ledger + (event,)
        dag = ConflictDAG(ledger, self.scope)
        if dag.active.get(event.slot) != event:
            raise ValueError("Approved event must become the active version")
        self.ledger, self.dag = ledger, dag
        del self.pending[proposal_id]
        return dag
