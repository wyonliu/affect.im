"""Run HAMA → AgentRank v2 → Self-Affection v2 → Watchman v2 without a cloud key."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from urllib.request import Request, urlopen

# Load the adjacent checkout when launched by filename, even if it was renamed.
if not __package__:
    package = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("haap",package/"__init__.py",
                                                  submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["haap"] = module
    spec.loader.exec_module(module)

from haap import AgentRankV2, Evidence, HAMA, MemoryUsePlan, Observation, PPAI, Receipt, SelfAffection, Uplink, Watchman, settle_credit
from haap.core.self_affection import W3Proposal
from haap.interop import a2a_send, from_a2a_message, mcp_call, mcp_result


def optional_generator(args):
    if args.mlx_model:
        if not args.mlx_model.is_dir():
            raise FileNotFoundError("Pass an existing local MLX model directory")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from mlx_lm import load, generate
        from mlx_lm.sample_utils import make_sampler

        model,tokenizer = load(str(args.mlx_model))
        def respond(system, user):
            prompt = tokenizer.apply_chat_template(
                [{"role":"system","content":system},{"role":"user","content":user}],
                add_generation_prompt=True, tokenize=False, enable_thinking=False,
            )
            return generate(model,tokenizer,prompt=prompt,max_tokens=200,sampler=make_sampler(temp=0))
        return respond
    if args.ollama_model:
        def respond(system, user):
            payload = {"model":args.ollama_model,"stream":False,"messages":[
                {"role":"system","content":system},{"role":"user","content":user}]}
            request = Request("http://127.0.0.1:11434/api/chat",
                              json.dumps(payload).encode(),{"Content-Type":"application/json"})
            with urlopen(request,timeout=30) as response:
                return json.load(response)["message"]["content"]
        return respond
    if args.provider:
        module, separator, function = args.provider.partition(":")
        if not separator or not module or not function:
            raise ValueError("Use module:function for a model provider")
        return getattr(importlib.import_module(module),function)
    return None


def demo_observations():
    # Seeded sandbox environment with uniform exposure. The fixture has a
    # known success gap, but the separate Watchman receives logged outcomes.
    rng = random.Random(77)
    for _ in range(320):
        action = rng.randrange(2)
        reward = float(rng.random() < (.22,.82)[action])
        yield Observation(action,.5,reward,(0.,1.),(1.,0.),(.4,.6))


def run(generate=None):
    start = perf_counter()
    scope = "demo-rehearsal"
    evidence = [
        Evidence("plan-1",scope,"entry","main gate",1,"owner"),
        Evidence("plan-2",scope,"entry","east gate",2,"owner"),
        Evidence("draft-99",scope,"entry","west gate",99,"legacy_draft"),
        Evidence("other","other-project","entry","south gate",20,"owner"),
    ]
    hama = HAMA()
    execute = Uplink("Use my latest approved entrance.",scope,{"read","dispatch"},"exec",.72,180)
    frame = hama.compile(execute,evidence)
    assert frame.provenance == {"entry":"plan-2"}
    print("HAMA exec:",frame.dispatch(lambda f:f.text), "←",frame.provenance["entry"])
    amplify = Uplink("让夜间排练的回声成为参与者写下故事的一部分。",scope,{"read"},"amplify",.72,260)
    draft = hama.compile(amplify,evidence,generate=generate)
    print("HAMA amplify:",draft.text.replace("\n"," / "))
    paused = PPAI().decide(fatigue=.72,bandwidth=90,flow_locked=True)
    assert paused == "queue"
    print("PPAI:",paused,"(flow protected)")
    rpc = a2a_send(execute.to_wire(),request_id=1)
    assert from_a2a_message(rpc["params"]["message"]) == mcp_call(execute.to_wire(),request_id=1)["params"]["arguments"]
    assert mcp_result(frame.to_wire())["structuredContent"]["provenance"] == frame.provenance
    print("Interop: MCP and A2A payload round-trip")

    nodes = {n:"Agent" for n in ("organizer","guide","farm-a","farm-b","farm-c")}
    receipts = [Receipt("accepted","organizer","guide","rehearsal",1,1,verified_by="auditor")]
    for a,b in (("farm-a","farm-b"),("farm-b","farm-c"),("farm-c","farm-a")):
        receipts.extend([Receipt(a+b,a,b,"rehearsal",1,1),Receipt(b+a,b,a,"rehearsal",1,1)])
    rank = AgentRankV2().solve(nodes,["rehearsal"],receipts,now=1,trusted_verifiers={"auditor"})
    helper = rank.route("rehearsal",nodes.keys()-{"organizer"})
    assert helper == "guide" and all(rank.scores["rehearsal"][n]==0 for n in nodes if n.startswith("farm-"))
    artifact = {"id":"receipt-2","artifact":"walkthrough","domain":"rehearsal","contributions":[
        {"step":"route","contributor":"guide","share_bps":7000},
        {"step":"record","contributor":"organizer","share_bps":2000},
        {"step":"claim","contributor":"farm-a","share_bps":1000},
    ]}
    credits = settle_credit(artifact,verified=lambda _a,_s,c:c in {"guide","organizer"})
    assert sum(credits["attributed_bps"].values()) + credits["unassigned_bps"] == 10000
    print("AgentRank v2:",helper,"selected,",credits["attributed_bps"],"bps;",
          credits["unassigned_bps"],"bps unassigned")

    store = SelfAffection(scope,evidence[:3])
    candidate = Evidence("plan-3",scope,"entry","east gate with a low-light marker",3,"owner")
    store.propose(W3Proposal("night-marker",scope,"a marker may improve arrival outcomes",("plan-2",),candidate))
    plan = MemoryUsePlan(scope,("entry",),100)
    assert store.dag.project(plan) == {"entry":"east gate"}
    with Watchman(horizon=1,floor=.5) as watchman:
        verdict = watchman.judge("night-marker",demo_observations(),safety=True)
    assert verdict.accepted and verdict.watchman_pid != os.getpid()
    dag = store.promote("night-marker",verdict,candidate,approved=True)
    assert dag.project(plan) == {"entry":candidate.value}
    print(f"Watchman v2: accepted at look {verdict.look}, log(E)={verdict.log_e_value:.2f}, separate process")
    print("Self-Affection v2:",dag.project(plan), "from", dag.edges[-1]["from"],"→",dag.edges[-1]["to"])
    print(f"Completed in {perf_counter()-start:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--mlx-model",type=Path)
    backend.add_argument("--ollama-model")
    backend.add_argument("--provider",help="Explicit module:function model callable")
    run(optional_generator(parser.parse_args()))
