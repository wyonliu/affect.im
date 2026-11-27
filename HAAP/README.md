# HAAP

The Human–Agent Affection Protocol reference SDK provides versioned evidence, scoped interaction, outcome-based ranking, and a local approval loop.

## Run locally

From the directory containing haap/, with Python 3.9 or later:

~~~bash
python3 haap/examples/quickstart.py
~~~

The example replaces an old entrance with an owner-approved correction, echoes an open idea, protects the user's flow, routes past a reciprocal receipt ring, assigns 9,000 verified basis points, and promotes a staged change after a real subprocess Watchman test. The no-model run uses a deterministic scaffold and a seeded local bandit environment.

~~~bash
python3 -m pip install './haap[test]'
python3 -m pytest -q haap/tests
~~~

The SDK itself uses the standard library. From a standalone checkout of this directory, install with pip install . or run python3 examples/quickstart.py.

## Connect a model

HAMA accepts a synchronous generate(system: str, user: str) -> str callable. The callable is invoked for amplify. The caller supplies trusted scope, permissions and, for token budgets, the active tokenizer. Over-budget drafts raise BudgetExceeded. The application may request a shorter draft or leave the proposal pending.

~~~bash
python3 haap/examples/quickstart.py --mlx-model /path/to/cached/mlx-model
python3 haap/examples/quickstart.py --ollama-model your-installed-model
python3 haap/examples/quickstart.py --provider your_module:generate
~~~

The MLX adapter reads locally cached weights and requires mlx-lm. The Ollama adapter calls the local loopback API. An explicitly selected provider callable can use OpenAI, Anthropic, Gemini or another API using credentials supplied by the host application.

| Component | Contract |
|---|---|
| HAMA and affection_token.schema.json | Scoped exec and amplify modes, authorized slots, provenance, budget, belief reflection, and a one-second local KillToken |
| PPAI | Queue unsolicited suggestions under fatigue, insufficient bandwidth, or active flow protection |
| SelfAffection and conflict_dag.schema.json | Significance ordering, conflict graph, anti-anchor projection, pending W3 candidates and explicit promotion |
| AgentRankV2 and agentrank_receipt.schema.json | Verified outcome anchors, cross-domain walk, signed evidence, conductance discount and per-outcome conservative credit |
| Watchman | Fresh logged observations and predictable paired DR scores, process-isolated E-values, explicit family alpha spending |

The JSON Schemas are Draft 2020-12. haap.interop provides [MCP 2025-11-25 tool payloads](https://modelcontextprotocol.io/specification/2025-11-25/server/tools), [A2A 0.3 JSON-RPC message payloads](https://a2a-protocol.org/v0.3.0/specification/) and [PROV-O](https://www.w3.org/TR/prov-o/) JSON-LD. Hosts supply their own transport lifecycle, authentication and receipt verification. Verify scope and authority at ingress, since an envelope or JSON Schema validates shape only. Use the SDK to enforce referential and conservation rules. The KillToken is an invocation-local lease.

Use fresh logged outcomes and known supported logging probabilities for Watchman. Fix each candidate and prediction before using its outcome and use one Watchman family across related upgrades. New-niche noninferiority and incumbent improvement use separate margins. W3 stages proposals in memory and applies them with an accepted Watchman verdict and owner approval.

MIT license. The standalone suite consists of this directory, including its demo and tests.
