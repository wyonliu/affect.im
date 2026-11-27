"""HAAP payloads for MCP 2025-11-25 and A2A 0.3 JSON-RPC hosts."""
import json
from uuid import uuid4

from haap.spec import load_schema

TOOL = "haap_exchange"


def mcp_tool():
    schema = load_schema("affection_token")
    schema.pop("oneOf")
    schema.pop("$id")
    return {"name":TOOL, "description":"Exchange a scoped Affection Token",
            "inputSchema":{**schema, "$ref":"#/$defs/uplink"},
            "outputSchema":{**schema, "$ref":"#/$defs/downlink"}}


def mcp_call(token, *, request_id):
    if token.get("direction") != "up":
        raise ValueError("MCP tools/call expects an uplink")
    return {"jsonrpc":"2.0", "id":request_id, "method":"tools/call",
            "params":{"name":TOOL,"arguments":token}}


def mcp_result(token):
    if token.get("direction") != "down":
        raise ValueError("MCP tool result expects a downlink")
    return {"content":[{"type":"text","text":json.dumps(token,ensure_ascii=False)}],"structuredContent":token}


def a2a_message(token, *, message_id=None, context_id=None):
    roles = {"up":"user","down":"agent"}
    if token.get("direction") not in roles:
        raise ValueError("Invalid Affection Token direction")
    msg = {"kind":"message","messageId":message_id or str(uuid4()),
           "role":roles[token["direction"]],"parts":[{"kind":"data","data":{"haap_token":token}}]}
    if context_id is not None:
        msg["contextId"] = context_id
    return msg


def a2a_send(token, *, request_id, context_id=None):
    if token.get("direction") != "up":
        raise ValueError("An A2A client message/send expects an uplink")
    return {"jsonrpc":"2.0","id":request_id,"method":"message/send",
            "params":{"message":a2a_message(token,context_id=context_id)}}


def from_a2a_message(message):
    matches = [p["data"]["haap_token"] for p in message.get("parts",())
               if p.get("kind")=="data" and "haap_token" in p.get("data",{})]
    if len(matches)!=1 or not isinstance(matches[0],dict):
        raise ValueError("Expected a single HAAP data part")
    expected = {"user":"up","agent":"down"}.get(message.get("role"))
    if expected is None or matches[0].get("direction")!=expected:
        raise ValueError("A2A role and HAAP direction disagree")
    return matches[0]


def prov_document(receipt):
    """Export the Entity → Activity → Agent part of a verified receipt as JSON-LD."""
    artifact = receipt["artifact"]
    contributions = receipt["contributions"]
    links = {}
    for r in contributions:
        links.setdefault(r["step"],set()).add(r["contributor"])
    steps = sorted(links)
    agents = sorted({a for b in links.values() for a in b})
    def uri(kind,value):
        from urllib.parse import quote
        return "urn:haap:"+kind+":"+quote(value,safe="")
    graph = [{"@id":uri("artifact",artifact),"@type":"prov:Entity",
              "prov:wasGeneratedBy":[{"@id":uri("step",s)} for s in steps]}]
    graph.extend({"@id":uri("step",s),"@type":"prov:Activity",
                  "prov:wasAssociatedWith":[{"@id":uri("agent",a)} for a in sorted(links[s])]} for s in steps)
    graph.extend({"@id":uri("agent",a),"@type":"prov:Agent"} for a in agents)
    return {"@context":{"prov":"http://www.w3.org/ns/prov#"},"@graph":graph}
