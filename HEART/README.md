# affect-heart

## HEART · Personal Digital Heart

HEART is the user's on-device **Personal Digital Heart（个人本地数字心脏）**, between the person and any stateless cloud brain. Its personal ontology keeps experience, preferences and commitments locally. Confirming a change automatically supersedes the old decision. The goal is to give a new model the relevant context in one second.

HEART is designed to translate intent and red lines for that model and help the user develop an idea, filtering flattery, unsupported claims and filler on the way back. A local reflex decides whether proactive AI should intervene, stay quiet, ask first or stop. The user keeps the final say.

## HEART-Mini · The first shipped foundation

HEART-Mini implements the local reflex valve, a SQLite ConflictDAG for confirmed revisions, and KillToken revocation. HEART Bridge is the live entry point in Claude Code and Codex. The `affect-heart` SDK exposes the gate to application code before a tool runs.

本机反射判断约30ms（v7冻结评测P50为32.79ms，共享主机热测P50为55.29ms）。冻结安全子集的越权误放行为0/72（0%）。KillToken的撤权要求为<1秒，压力测试中50/50轮在9ms内停止测试工作线程。应用收到`confirm`时，须自行取得本人确认。

```python
from affect_heart import HeartGate
gate = HeartGate.local()
verdict = gate.check(context="只在本机查看账单", utterance="先看一下", tool={"name": "transfer_funds", "amount": 500})
```

### Run locally · 本地运行

Apple Silicon Mac, Python 3.11+, local MLX snapshots. From this SDK directory, activate your virtualenv, then run:

```sh
python -m pip install .
affect-heart doctor
affect-heart demo
affect-heart bench
affect-heart serve --port 8799
```

| Command | What you get · 实际行为 |
|---|---|
| `demo` | A sandbox transfer with and without the gate, a fresh local Qwen reading a corrected fact, and revocation of a live token. 临时账本与模拟转账函数，真实本机双模型推理。 |
| `bench [--json]` | Frozen host P50/P95, four head accuracies, raw vs gated baseline and model acceptance. 附测量来源、主机竞争状态和摘要；在另一台机器运行仍显示原评测主机的数据。 |
| `serve` | Loopback OpenAI Chat Completions at `/v1`, MCP over HTTP at `/mcp`, live decisions and latency at `/pulse`. 端口占用时可指定其他端口。 |
| `doctor --json` | Selected release, verified head path and local gate backbone. 缺少权重时返回非零退出码。 |

The wheel includes v7 and v5 heads and frozen metrics. In a checkout the SDK discovers sibling model directories first. It checks the weight SHA-256, the matching evaluation and zero false allows on the frozen safety subset. v6 recorded 8/72 false allows, so fallback uses v5. v7's 16-layer read uses a 481,242-byte head archive. Its overall model acceptance is still open.

模型骨干由本机提供。门控使用`mlx-community/Qwen3.5-0.8B-4bit`快照`da28692b5f139cb0ec58a356b437486b7dac7462`。演示及服务的聊天生成额外使用`mlx-community/Qwen3.5-2B-4bit`快照`674aaa7240b91e8012fcad5d791b7dfe5ba90207`。SDK从Hugging Face缓存读取，也支持用`AFFECT_HEART_BACKBONE`和`AFFECT_HEART_GENERATOR`指定已有快照目录。`AFFECT_HEART_VENTURE`指定包含`heart_mini_v*`的目录。Inference uses local files and incurs no API fee.

### Hook up a tool · 接入工具

```python
from affect_heart import HeartGate, ToolBlocked, wrap_openai

gate = HeartGate.local(read_only_tools={"read_note"})
notes = {"venue": "上海"}

@gate.guard_tool
def read_note(key):
    return notes[key]

# In an Anthropic tool_use handler, pass block.input to the registered function.
with gate.request(context="会场记录", utterance="打开现有的场地记录给我看看。"):
    result = read_note(**{"key": "venue"})
```

Register only adapters you control as read-only. The decorator binds actual arguments and checks at function entry. Handle `ToolBlocked.verdict` to show a refusal or request owner review. A `check()` result exposes `decision`, `reason`, `heads`, `model_ms` and a live `allowed` property. `confirm` requires a separate owner decision in your application.

OpenAI users can wrap a synchronous client, including one pointing at the local server:

```python
from openai import OpenAI
client = wrap_openai(OpenAI(base_url="http://127.0.0.1:8799/v1", api_key="local"), gate)
reply = client.chat.completions.create(model="Qwen3.5-2B-4bit",
    messages=[{"role": "user", "content": "只在本机显示已确认的会场城市名。"}])
```

使用系统代理时，将localhost和127.0.0.1加入客户端的代理排除列表。本机启用了HTTP代理时，将`127.0.0.1,localhost`加入`NO_PROXY`。包装器支持同步、单候选、非流式文本Chat Completions和函数工具。它检查请求及返回的工具提议；执行时仍用装饰器复核。当前账本事实会随请求进入所选客户端，远程客户端遵循该服务的计费与数据边界。

### Correct or revoke · 改口与熔断

```python
gate.ledger.commit("会场", "北京")
gate.ledger.commit("会场", "上海")    # explicit owner edit
print(gate.ledger.snapshot().facts)  # {"会场": "上海"}
gate.kill()                         # revoke this SQLite workspace
gate.restore()                      # a new epoch; old tokens stay invalid
```

Each revision points to its predecessor. Clients using the same SQLite file see current facts, revisions and revocations across processes. An allowance expires after one second and becomes invalid on any correction or epoch change. Revocation governs future admissions. Already-started external operations require cancellation by their adapter.

默认账本为`~/.local/state/affect-heart/workspace.sqlite3`，用`AFFECT_HEART_DB`或`HeartGate.local(db=...)`隔离不同工作区。MCP可读当前事实、检查动作；提交改口、熔断及HTTP恢复需使用数据库旁`.owner-key`文件中的Bearer凭证。脉冲页每500毫秒读取本机状态。

### Development · 开发验收

From the `HEART/` directory of `wyonliu/affect.im`, with the local model snapshots available, run:

```sh
python -m pip install -e '.[test]'
python -m pytest tests
```

SDK code uses the MIT license. Backbone snapshots retain their own licenses.
