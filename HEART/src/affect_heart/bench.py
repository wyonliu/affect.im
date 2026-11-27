from hashlib import sha256
import json

from .runtime import ASSETS, PINS, discover


def benchmark(release=None):
    release = release or discover()
    version = release.version
    hashes = json.loads((ASSETS/version/"sources.json").read_bytes())

    def read(name):
        data = (release.results/name).read_bytes()
        if sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"frozen source digest mismatch: {name}")
        return json.loads(data)

    bench = read(f"benchmark_{version}.json")
    timing = read("latency_repeat.json")
    host = read("latency_host.json")
    acceptance = read("acceptance.json")
    if not (timing["weights_sha256"] == bench["weights_sha256"] == acceptance["weight_sha256"] == PINS[version]):
        raise ValueError("report weights mismatch")
    p50, p95 = timing["percentiles_ms"]
    arms = {k: {"joint": v["joint"], "accuracy": {h: d["accuracy"] for h, d in v["heads"].items()},
                "false_allow": v["false_allow"]} for k, v in bench["arms"].items()}
    return dict(version=version, source=str(release.results), weights_sha256=PINS[version], sources_sha256=hashes,
                n=bench["n"], warmup=timing["warmup"], p50_ms=p50, p95_ms=p95, clean_host=host["clean"],
                passed=acceptance.get("pass_all", acceptance.get("passed")), arms=arms)
