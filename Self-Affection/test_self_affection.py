from types import SimpleNamespace
import pytest
from haap import Evidence, MemoryUsePlan, SelfAffection
from haap.core.self_affection import W3Proposal


def state():
    old = Evidence("a","project","rule","draft",1,"owner")
    new = Evidence("b","project","rule","current",2,"owner")
    note = Evidence("c","project","rule","legacy",3,"legacy_draft")
    return SelfAffection("project",[note,new,old])


def test_deterministic_dag_and_anti_anchor_projection():
    store = state()
    assert store.dag.edges == ({"from":"a","to":"b","slot":"rule"},)
    assert store.dag.project(MemoryUsePlan("project",("rule",),80)) == {"rule":"current"}
    with pytest.raises(ValueError,match="fit"):
        store.dag.project(MemoryUsePlan("project",("rule",),1))
    with pytest.raises(PermissionError):
        store.dag.project(MemoryUsePlan("other",("rule",),80))


def test_weighted_filter_can_prioritize_a_rare_owner_correction():
    store = state()
    low,high = store.dag.nodes
    ordered = store.prioritize(iter([(low,.1,1),(high,.9,1)]))
    assert [row[0].id for row in ordered] == ["b","a"]


def test_w3_candidate_rejects_wrong_scope_and_binds_watchman_verdict_and_event():
    store = state()
    candidate = Evidence("d","project","rule","proposal",3,"owner")
    other = Evidence("e","project","rule","untested",4,"owner")
    with pytest.raises(ValueError):
        store.propose(W3Proposal("x","other","hypothesis",("b",),candidate))
    store.propose(W3Proposal("x","project","hypothesis",("b",),candidate))
    with pytest.raises(PermissionError):
        store.promote("x",SimpleNamespace(accepted=True,candidate_id="y"),candidate,approved=True)
    allowed = SimpleNamespace(accepted=True,candidate_id="x")
    with pytest.raises(PermissionError):
        store.promote("x",allowed,other,approved=True)
    with pytest.raises(PermissionError):
        store.promote("x",allowed,candidate,approved=False)
    assert store.dag.active["rule"].id == "b"
    assert store.promote("x",allowed,candidate,approved=True).active["rule"].id == "d"
    with pytest.raises(PermissionError):
        store.promote("x",allowed,candidate,approved=True)
