import jsonschema
import pytest

from haap import Evidence, HAMA, MemoryUsePlan, SelfAffection, Uplink
from haap.interop import a2a_message, a2a_send, from_a2a_message, mcp_call, mcp_result, mcp_tool, prov_document
from haap.spec import load_schema


@pytest.mark.parametrize("name",["affection_token","agentrank_receipt","conflict_dag"])
def test_schema_is_valid_draft_2020_12(name):
    jsonschema.Draft202012Validator.check_schema(load_schema(name))


def test_payloads_and_interop_are_consistent():
    packet = Uplink("Find the legal current version.","scope",{"read"},"exec",.3,72)
    e = Evidence("a","scope","place","stoa",1,"owner")
    up,down = packet.to_wire(),HAMA().compile(packet,[e]).to_wire()
    tool = mcp_tool()
    for schema,t in ((tool["inputSchema"],up),(tool["outputSchema"],down)):
        jsonschema.validate(t,schema)
        jsonschema.validate(t,load_schema("affection_token"))
        assert from_a2a_message(a2a_message(t)) == t
    assert a2a_send(up,request_id=3)["method"] == "message/send"
    assert mcp_call(up,request_id=3)["params"]["name"] == tool["name"]
    assert mcp_result(down)["structuredContent"] == down
    with pytest.raises(ValueError):
        from_a2a_message({**a2a_message(down),"role":"user"})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(down,tool["inputSchema"])


def test_conflict_dag_and_prov_receipt_wire_format():
    store=SelfAffection("scope",[Evidence("a","scope","place","stoa",1,"owner")])
    jsonschema.validate(store.dag.to_wire(MemoryUsePlan("scope",("place",),90)),load_schema("conflict_dag"))
    r={"id":"u","domain":"d","artifact":"a","contributions":[{"step":"s","contributor":"p","share_bps":6500}]}
    jsonschema.validate(r,load_schema("agentrank_receipt"))
    graph=prov_document(r)["@graph"]
    assert [e["@type"] for e in graph]==["prov:Entity","prov:Activity","prov:Agent"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**r,"contributions":[{**r["contributions"][0],"share_bps":10_001}]},
                            load_schema("agentrank_receipt"))
