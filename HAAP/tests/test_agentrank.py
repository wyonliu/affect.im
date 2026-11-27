from math import isclose
import pytest
from haap import AgentRankV2, Receipt, settle_credit


def rank_fixture(*, negative=False, **solver):
    nodes={n:"Agent" for n in "rabhxyz"}
    ring=[Receipt(a+b,a,b,"K",0,1) for a,b in ["xy","yx","xz","zx","yz","zy"]]
    trusted = [
        Receipt("rr","b","r","K",0,.5,verified_by="independent"),
        Receipt("ar","r","a","K",0,1,verified_by="independent"),
        Receipt("br","r","b","K",0,1,verified_by="independent"),
        Receipt("h","r","h","L",0,1,verified_by="independent"),
    ]
    # A closed farm can receive an unverified incoming link yet be down-ranked
    # by conductance. r -> x is not an external verified receipt.
    rows = trusted+ring+[Receipt("inbound","a","x","K",0,1)]
    if negative:
        rows += [Receipt(str(i),"r","a","K",0,negative=1) for i in range(12)]
    return AgentRankV2(**solver).solve(nodes,["K","L"],rows,now=0,trusted_verifiers={"independent"})


def test_outcome_anchor_and_cross_domain_mass_conservation():
    full = rank_fixture()
    uncoupled = rank_fixture(coupling=0.)
    assert full.anchors["K"]["x"] == 0
    assert full.anchors["L"]["h"] == 1
    assert uncoupled.scores["K"]["h"] == 0 < full.scores["K"]["h"]
    assert full.residual < 1e-9
    assert isclose(sum(sum(d.values()) for d in full.scores.values()),2)


def test_conductance_is_not_canceled_by_normalization():
    with_discount = rank_fixture()
    no_discount = rank_fixture(conductance_power=0.)
    assert with_discount.conductance["x"] == 0
    assert sum(with_discount.scores["K"][x] for x in "xyz") < sum(no_discount.scores["K"][x] for x in "xyz")


def test_failed_outcomes_reduce_edge_strength():
    plus = rank_fixture()
    minus = rank_fixture(negative=True)
    assert minus.scores["K"]["a"] < plus.scores["K"]["a"]


def test_unverified_claim_cannot_anchor_any_domain():
    with pytest.raises(ValueError,match="No independently"):
        AgentRankV2().solve({"a":"Agent","b":"Agent"},["test"],[
            Receipt("x","a","b","test",0,1,verified_by="b")],now=0,trusted_verifiers=["b"])


def test_provenance_dedup_and_unverified_credit():
    person={"step":"s","contributor":"a","share_bps":6000}
    ghost={"step":"q","contributor":"x","share_bps":4000}
    receipt={"artifact":"demo","contributions":[person,person,ghost]}
    assert settle_credit(receipt,verified=lambda a,s,c:c=="a") == {
        "artifact":"demo","attributed_bps":{"a":6000},"unassigned_bps":4000
    }
    with pytest.raises(ValueError,match="exceeds"):
        settle_credit({"artifact":"demo","contributions":[person,{**ghost,"share_bps":4001}]},
                      verified=lambda *_:True)


def test_duplicate_rank_receipts_do_not_gain_anchoring_credit():
    a = Receipt("a","r","a","d",0,1,verified_by="v")
    b = Receipt("b","r","b","d",0,1,verified_by="v")
    ranking = AgentRankV2().solve(dict.fromkeys("rab","Agent"),["d"],[a,a,b],now=0,trusted_verifiers={"v"})
    assert ranking.anchors["d"] == {"a":.5,"b":.5,"r":0.}


def test_cross_domain_eligibility_prevents_unqualified_illustrator_takeover():
    translators = [f"t{i:02d}" for i in range(20)]
    nodes = {"client":"Personal Ontology", "illustrator":"Agent", **{t:"Agent" for t in translators}}
    receipts = [Receipt("ill","client","illustrator","illustration",0,1,verified_by="auditor")]
    receipts += [Receipt(f"tr-{t}","client",t,"translation",0,1,verified_by="auditor") for t in translators]
    ranking = AgentRankV2().solve(nodes,["illustration","translation"],receipts,now=0,trusted_verifiers={"auditor"})
    # Verify exact Proposition 1 closed-form stationary scores (N=20 > 1/(0.85*0.12)).
    assert round(ranking.scores["translation"]["illustrator"], 6) == 0.092559
    assert round(ranking.scores["translation"]["t00"], 6) == 0.045372
    assert ranking.scores["translation"]["illustrator"] > ranking.scores["translation"]["t00"]
    # Explicit target-domain eligibility or require_domain_anchor=True blocks zero-anchor takeover.
    assert ranking.route("translation", nodes.keys()-{"client"}, require_domain_anchor=True) in translators
    assert ranking.route("translation", translators) in translators

