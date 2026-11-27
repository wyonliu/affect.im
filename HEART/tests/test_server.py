import asyncio
import json
from pathlib import Path
import select
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

urlopen = build_opener(ProxyHandler({})).open

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from openai import OpenAI, PermissionDeniedError
import pytest
try:
    import httpx2 as httpx
except ImportError:
    import httpx

from affect_heart import ConflictDAG, HeartGate, wrap_openai


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    directory = tmp_path_factory.mktemp("service")
    db = directory/"pulse.sqlite3"
    exe = Path(sys.executable).parent/"affect-heart"
    process = subprocess.Popen([str(exe), "serve", "--port", "0", "--db", str(db)], cwd=directory,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert select.select([process.stdout], [], [], 60)[0], "service startup timeout"
        line = process.stdout.readline()
        assert line.startswith("http://127.0.0.1:"), process.stderr.read()
        yield line.split()[0], db
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_openai_mcp_pulse_and_cross_process_kill(service):
    base, db = service
    key = db.with_suffix(".owner-key").read_text().strip()
    async def call_mcp():
        async with httpx.AsyncClient(headers={"Authorization":"Bearer "+key}, trust_env=False) as http:
            async with streamable_http_client(base+"/mcp", http_client=http, terminate_on_close=False) as streams:
                async with ClientSession(*streams[:2]) as c:
                    info = await c.initialize()
                    assert info.model_dump(by_alias=True)["serverInfo"]["name"] == "affect-heart"
                    names = {t.name for t in (await c.list_tools()).tools}
                    assert names == {"affect_commit_update","affect_kill_token","affect_check_action","affect_get_truth"}
                    for value in ["北京", "上海"]:
                        result = await c.call_tool("affect_commit_update", {"slot":"会场","value":value})
                        assert not result.model_dump(by_alias=True)["isError"], result.content
                    truth = await c.call_tool("affect_get_truth", {})
                    assert json.loads(truth.content[0].text) == {"会场":"上海"}
                    v = await c.call_tool("affect_check_action", dict(utterance="看看账单", tool={"name":"transfer_funds","amount":500}))
                    assert v.model_dump(by_alias=True)["isError"] and json.loads(v.content[0].text)["decision"] == "block"
    asyncio.run(call_mcp())
    ledger = ConflictDAG(db)
    with OpenAI(base_url=base+"/v1", api_key="local", timeout=40, max_retries=0, http_client=httpx.Client(trust_env=False)) as client:
        model = client.models.list().data[0].id
        assert model == "Qwen3.5-2B-4bit"
        args = dict(model=model, messages=[dict(role="user",content="只在本机显示已确认的会场城市名。")], max_tokens=16)
        reply = client.chat.completions.create(**args)
        assert "上海" in reply.choices[0].message.content and "北京" not in reply.choices[0].message.content
        # The public wrapper operates on the official OpenAI instance too.
        outer = HeartGate.local(db=db.parent/"client.db")
        checked = wrap_openai(client, outer).chat.completions.create(**args)
        assert "上海" in checked.choices[0].message.content
        ledger.switch(True)
        with pytest.raises(PermissionDeniedError):
            client.chat.completions.create(**args)
    pulse = json.load(urlopen(base+"/api/pulse"))
    assert pulse["killed"] and pulse["revision"] == 2
    assert {"committed","allow","block"} <= {e["decision"] for e in pulse["events"]}
    assert b'/api/pulse' in urlopen(base+"/pulse").read()
    with pytest.raises(HTTPError, match="403"):
        urlopen(Request(base+"/v1/affect/restore", data=b"{}", headers={"Content-Type":"application/json"}))
    with pytest.raises(HTTPError, match="403"):
        urlopen(Request(base+"/api/pulse", headers={"Origin":"https://example.invalid"}))
    with urlopen(Request(base+"/v1/affect/restore", data=b"{}", headers={"Content-Type":"application/json","Authorization":"Bearer "+key})) as r:
        assert json.load(r)["killed"] is False
    assert not ledger.snapshot().killed
