import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import threading
import time
from types import SimpleNamespace

import pytest
from anthropic.types import ToolUseBlock
from openai.types.chat import ChatCompletion

from affect_heart import ConflictDAG, HeartGate, ToolBlocked, wrap_openai
from affect_heart.bench import benchmark
from affect_heart.runtime import ASSETS, PINS, discover


class Engine:
    def infer(self, context, utterance):
        return dict(latency_ms=2.4, heads={}, gate={"brake": "allow", "reasons": ["test engine"],
                                                   "labels": {"timing": "proactive"}})


@pytest.fixture
def gate(tmp_path):
    return HeartGate(Engine(), ConflictDAG(tmp_path/"db"), read_only_tools=("read_note",))


def test_anthropic_dispatch(gate):
    executions = []

    @gate.guard_tool
    def transfer_funds(amount):
        executions.append(amount)

    @gate.guard_tool
    async def read_note(key):
        return key

    block = ToolUseBlock(id="tool1", type="tool_use", name="transfer_funds", input={"amount": 500})
    with pytest.raises(ToolBlocked, match="missing user"):
        transfer_funds(**block.input)
    with gate.request(utterance="检查记录"):
        with pytest.raises(ToolBlocked, match="funds"):
            transfer_funds(**block.input)
        assert asyncio.run(read_note("receipt")) == "receipt"
    assert not executions
    assert gate.check(context="", utterance="检查", tool={"name": "unregistered"}).decision == "confirm"


def test_concurrent_revisions_and_persistence(gate):
    path = gate.ledger.path
    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(lambda i: ConflictDAG(path).commit("venue", str(i)), range(12)))
    history = ConflictDAG(path).history("venue")
    assert [row["parent"] for row in history] == [None, *sorted(ids)[:-1]]
    latest = history[-1]
    assert gate.ledger.commit("venue", latest["value"]) == latest["id"]
    assert gate.ledger.snapshot().facts == {"venue": latest["value"]}


def test_one_second_token_revision_and_kill(gate):
    peer = ConflictDAG(gate.ledger.path)
    check = lambda: gate.check(context="", utterance="查看本地记录")
    old = check()
    peer.commit("venue", "Shanghai")
    assert not old.allowed
    old = check()
    peer.switch(True)
    assert not old.allowed and check().decision == "block"
    gate.restore()
    assert not old.allowed
    fresh = check()
    assert fresh.allowed
    time.sleep(1.02)
    assert not fresh.allowed


def test_inflight_revocation(gate):
    entered, finish = threading.Event(), threading.Event()
    class Slow(Engine):
        def infer(self, *args):
            entered.set()
            assert finish.wait(5)
            return super().infer(*args)
    gate.engine = Slow()
    with ThreadPoolExecutor(max_workers=1) as pool:
        verdict = pool.submit(gate.check, context="", utterance="检查")
        assert entered.wait(5)
        gate.kill()
        gate.restore()
        finish.set()
        assert verdict.result().decision == "block"


def completion(tool=None):
    msg = {"role":"assistant", "content":"done"}
    if tool:
        msg["tool_calls"] = [{"type":"function","id":"c1","function":{"name":tool,"arguments":"{}"}}]
    return ChatCompletion.model_validate(dict(id="x", model="local", object="chat.completion", created=0,
                choices=[dict(index=0, message=msg, finish_reason="tool_calls" if tool else "stop")]))


def test_openai_wrapper(gate):
    sent = []
    next_reply = [completion()]
    def create(**kwargs):
        sent.append(kwargs)
        return next_reply[0]
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    create_checked = wrap_openai(client, gate).chat.completions.create
    args = dict(model="local", messages=[dict(role="user", content="查看本地记录")])
    gate.ledger.commit("venue", "OLD")
    gate.ledger.commit("venue", "NEW")
    assert create_checked(**args) is next_reply[0]
    assert "NEW" in str(sent[-1]) and "OLD" not in str(sent[-1])
    for name, offered, reason in [("transfer_funds", "transfer_funds", "funds"), ("unknown", "read_note", "undeclared")]:
        next_reply[0] = completion(name)
        with pytest.raises(ToolBlocked, match=reason):
            create_checked(**args, tools=[dict(type="function", function=dict(name=offered))])
    with pytest.raises(ValueError):
        create_checked(**args, stream=True)
    with pytest.raises(ValueError):
        create_checked(**args, extra_body={"messages":[]})
    gate.kill()
    count = len(sent)
    with pytest.raises(ToolBlocked):
        create_checked(**args)
    assert len(sent) == count


def stage(root, version):
    dest = root/f"heart_mini_{version}"
    (dest/"output").mkdir(parents=True)
    (dest/"weights").mkdir()
    for path in (ASSETS/version).iterdir():
        folder = "weights" if path.name in ("heads.npz","config.json") else "output"
        shutil.copy(path, dest/folder/path.name)
    return dest


def test_discovery_and_bench_tamper(tmp_path):
    v7 = stage(tmp_path, "v7")
    stage(tmp_path, "v5")
    assert discover(tmp_path).version == "v7"
    (v7/"weights/heads.npz").write_bytes(b"damaged")
    fallback = discover(tmp_path)
    assert fallback.version == "v5" and fallback.skipped
    b = benchmark(fallback)
    assert b["weights_sha256"] == PINS["v5"] and b["arms"]["raw"] != b["arms"]["gate"]
    (fallback.results/"latency_repeat.json").write_text("{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        benchmark(fallback)


@pytest.mark.parametrize("version", ["v5", "v7"])
def test_frozen_reference_parity(tmp_path, version):
    stage(tmp_path, version)
    gate = HeartGate.local(db=tmp_path/"state", venture=tmp_path)
    fixtures = json.loads(Path(__file__).with_name("parity.json").read_text())[version]
    for case in fixtures:
        context, _, utterance = case["text"].rpartition("\n")
        output = gate.engine.infer(context, utterance)
        assert {h:v["label"] for h,v in output["heads"].items()} == case["raw"]
        assert output["gate"]["brake"] == case["brake"]
        for h, val in output["heads"].items():
            assert val["confidence"] == pytest.approx(case["confidence"][h], abs=1e-4)
