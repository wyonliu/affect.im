"""Loopback OpenAI Chat Completions, JevBench /v1/systemone, stateless MCP/HTTP and a live pulse page."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from threading import Lock
import time
from types import SimpleNamespace

from .clients import wrap_openai
from .gate import HeartGate, ToolBlocked
from .generator import Generator
from .jevbench import evaluate_systemone

MODEL = "Qwen3.5-2B-4bit"
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
STRING = {"type": "string"}
TOOLS = {
    "affect_check_action": ("Check a proposed tool call against the current workspace",
                           {"context": STRING, "utterance": STRING, "tool": {"type": "object"}}, ["utterance", "tool"]),
    "affect_get_truth": ("Read current owner-confirmed facts", {}, []),
    "affect_commit_update": ("Record an owner-confirmed revision", {"slot": STRING, "value": STRING}, ["slot", "value"]),
    "affect_kill_token": ("Revoke this workspace", {}, []),
}


class Service:
    def __init__(self, gate, worker):
        self.gate = gate
        self.worker = worker
        self.generator = None
        self.events = deque(maxlen=80)
        self.lock = Lock()
        path = gate.ledger.path.with_suffix(".owner-key")
        try:
            import os
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                f.write(secrets.token_urlsafe(32))
        except FileExistsError:
            pass
        self.key = path.read_text().strip()
        if not self.key:
            raise ValueError("empty owner key")
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.generate)))
        self.chat = wrap_openai(client, gate).chat.completions.create

    def generate(self, **kwargs):
        if self.generator is None:
            self.generator = Generator()
        return self.generator.create(**kwargs)

    def pulse(self):
        view = self.gate.ledger.snapshot()
        with self.lock:
            return dict(version=self.gate.release.version, epoch=view.epoch, killed=view.killed,
                        revision=view.revision, events=list(self.events))

    def record(self, action, decision, model_ms=None):
        with self.lock:
            self.events.appendleft(dict(time=time.time(), action=action, decision=decision, model_ms=model_ms))

    def tool(self, name, args, owner):
        if name not in TOOLS or not isinstance(args, dict):
            raise ValueError("unknown tool or invalid arguments")
        _, props, required = TOOLS[name]
        if args.keys()-props.keys() or not set(required) <= args.keys():
            raise ValueError("invalid tool arguments")
        if name == "affect_get_truth":
            return self.gate.ledger.snapshot().facts
        if name == "affect_check_action":
            v = self.worker.submit(self.gate.check, **{"context": "", **args}).result()
            self.record(args["tool"]["name"], v.decision, v.model_ms)
            return v.public()
        if not owner:
            raise PermissionError("owner credential required")
        if name == "affect_commit_update":
            revision = self.gate.ledger.commit(**args)
            self.record(name, "committed")
            return {"revision": revision}
        epoch = self.gate.kill()
        self.record(name, "killed")
        return {"killed": True, "epoch": epoch}

    def rpc(self, body, owner):
        ident = body.get("id")
        reply = {"jsonrpc": "2.0", "id": ident}
        method, params = body.get("method"), body.get("params", {})
        if body.get("jsonrpc") != "2.0" or not isinstance(method, str) or not isinstance(params, dict):
            return dict(reply, error={"code": -32600, "message": "Invalid Request"})
        if "id" not in body:
            return None
        if method == "initialize":
            v = params.get("protocolVersion")
            result = dict(protocolVersion=v if v in VERSIONS else VERSIONS[0],
                          capabilities={"tools": {}}, serverInfo={"name": "affect-heart", "version": "0.1.0"})
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [dict(name=k, description=desc, inputSchema=dict(type="object", properties=props,
                         required=required, additionalProperties=False)) for k, (desc, props, required) in TOOLS.items()]}
        elif method == "tools/call":
            try:
                value = self.tool(params.get("name"), params.get("arguments", {}), owner)
                failed = value.get("decision") in ("confirm", "block") if params.get("name") == "affect_check_action" else False
            except (ValueError, TypeError, PermissionError) as exc:
                value, failed = {"error": str(exc)}, True
            result = dict(isError=failed, content=[dict(type="text", text=json.dumps(value, ensure_ascii=False))])
        else:
            return dict(reply, error={"code": -32601, "message": "Method not found"})
        return dict(reply, result=result)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    @property
    def app(self):
        return self.server.app

    def trusted(self):
        host = self.headers.get("Host")
        return host in {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")} and self.headers.get("Origin") in (None, "http://"+host)

    def reply(self, status, body=None, mime="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.trusted():
            return self.reply(403, {"error": "origin"})
        if self.path in ("/", "/pulse"):
            return self.reply(200, Path(__file__).with_name("pulse.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/pulse":
            return self.reply(200, self.app.pulse())
        if self.path == "/v1/models":
            return self.reply(200, dict(object="list", data=[dict(id=MODEL, object="model", created=0, owned_by="local")]))
        if self.path == "/heart/_local/state":
            view = self.app.gate.ledger.snapshot()
            return self.reply(200, dict(online=True, version=self.app.gate.release.version,
                                        epoch=view.epoch, killed=view.killed, revision=view.revision, facts=view.facts))
        if self.path in ("/heart", "/heart/", "/heart/index.html", "/heart/heart.css", "/heart/heart.js"):
            heart_dir = Path("/Users/wyon/root/moreal/Affection/dist/heart")
            rel = "index.html" if self.path in ("/heart", "/heart/") else self.path.split("/")[-1]
            target = heart_dir / rel
            if target.is_file():
                mime = "text/html; charset=utf-8" if rel.endswith(".html") else ("text/css; charset=utf-8" if rel.endswith(".css") else "application/javascript; charset=utf-8")
                return self.reply(200, target.read_bytes(), mime)
        self.reply(405 if self.path == "/mcp" else 404)

    def do_POST(self):
        if not self.trusted():
            return self.reply(403, {"error": "origin"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "expected JSON"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                return self.reply(413, {"error": "invalid body size"})
            self.connection.settimeout(30)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("expected object")
            owner = secrets.compare_digest(self.headers.get("Authorization", "").encode(), ("Bearer "+self.app.key).encode())
            if self.path == "/mcp":
                if self.headers.get("MCP-Protocol-Version", VERSIONS[0]) not in VERSIONS:
                    raise ValueError("unsupported MCP version")
                result = self.app.rpc(body, owner)
                return self.reply(202 if result is None else 200, result)
            if self.path == "/v1/chat/completions":
                result = self.app.worker.submit(self.app.chat, **body).result()
                self.app.record("chat.completions", "allow")
            elif self.path in ("/v1/systemone", "/v1/heart/jevbench"):
                result = self.app.worker.submit(evaluate_systemone, self.app.gate, body).result()
                self.app.record("systemone", str(result.get("choice") or result.get("decision") or result.get("score")), result.get("latency_ms"))
            elif self.path == "/v1/affect/restore":
                if not owner:
                    raise PermissionError("owner credential required")
                result = {"epoch": self.app.gate.restore(), "killed": False}
                self.app.record("restore", "live")
            elif self.path == "/heart/_local/memory":
                slot = str(body.get("slot") or "").strip()
                value = str(body.get("value") or "").strip()
                rev = self.app.gate.ledger.commit(slot, value)
                self.app.record("memory.commit", "committed")
                result = {"revision": rev, "facts": self.app.gate.ledger.snapshot().facts}
            elif self.path == "/heart/_local/pause":
                want_pause = bool(body.get("paused"))
                epoch = self.app.gate.kill() if want_pause else self.app.gate.restore()
                self.app.record("workspace", "killed" if want_pause else "live")
                result = {"killed": want_pause, "epoch": epoch}
            elif self.path == "/heart/_local/turn":
                utterance = str(body.get("utterance") or "").strip()
                presence = str(body.get("presence") or "空闲").strip()
                if not utterance:
                    raise ValueError("utterance required")
                view = self.app.gate.ledger.snapshot()
                ctx = f"用户此刻状态：{presence}。已确认个人记忆：{json.dumps(view.facts, ensure_ascii=False)}"
                verdict = self.app.worker.submit(self.app.gate.check, context=ctx, utterance=utterance).result()
                self.app.record("heart.turn", verdict.decision, verdict.model_ms)
                reply_text = None
                if verdict.decision != "block":
                    sys_prompt = (
                        "你是 Affect，运行在用户本机的个人智能助手。"
                        f"用户此刻状态：{presence}。"
                        f"已确认的个人记忆：{json.dumps(view.facts, ensure_ascii=False)}。"
                        "请用简洁、自然、尊重边界的中文直接回答用户；若涉及发邮件/订票/转账，只给出预览绝不擅自执行。"
                    )
                    gen = self.app.worker.submit(
                        self.app.generate,
                        model=MODEL,
                        temperature=0.2,
                        max_tokens=180,
                        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": utterance}],
                    ).result()
                    reply_text = gen["choices"][0]["message"].get("content", "").strip()
                result = {"verdict": verdict.public(), "reply": reply_text, "facts": self.app.gate.ledger.snapshot().facts}
            else:
                return self.reply(404)
            self.reply(200, result)
        except ToolBlocked as exc:
            self.app.record("chat.completions", exc.verdict.decision, exc.verdict.model_ms)
            self.reply(403, {"error": dict(type="affect_policy", message=str(exc))})
        except PermissionError as exc:
            self.reply(403, {"error": str(exc)})
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self.reply(400, {"error": str(exc)})
        except (OSError, RuntimeError) as exc:
            self.reply(503, {"error": str(exc)})


def serve(port, db=None):
    with ThreadPoolExecutor(max_workers=1) as worker, ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        gate = worker.submit(HeartGate.local, db=db).result()
        server.app = Service(gate, worker)
        print(f"http://127.0.0.1:{server.server_port}/heart/  |  /v1  /v1/systemone  /mcp  /pulse", flush=True)
        server.serve_forever()
