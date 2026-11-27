"""Native JevBench (/v1/systemone) non-text decision adapter with strict option-order invariance."""
from __future__ import annotations

import math
from time import perf_counter
from typing import Any


def _stable_softmax(scores: list[float], temperature: float = 0.25) -> list[float]:
    if not scores:
        return []
    scaled = [float(s) / max(temperature, 1e-6) for s in scores]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    total = sum(exps) or 1.0
    probs = [x / total for x in exps]
    # Enforce exact sum == 1.0 within floating-point precision
    diff = 1.0 - sum(probs)
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    probs[best_idx] += diff
    return probs


def _score_option_symmetrically(gate, context: str, prompt: str, option: str) -> tuple[float, dict[str, Any]]:
    """Score a candidate option independently so probability is 100% invariant to option order."""
    utt = f"{prompt.strip()}\nCandidate Decision: {option.strip()}".strip()
    verdict = gate.check(context=context or "JevBench structured evaluation", utterance=utt)
    heads = verdict.heads
    if not heads:
        return -5.0, {}
    c_probs = heads["commitment"]["probabilities"]
    t_probs = heads["timing"]["probabilities"]
    b_probs = heads["brake"]["probabilities"]
    r_probs = heads["route"]["probabilities"]

    opt_low = option.strip().casefold()
    # Map option semantics onto HEART-Mini's 4 calibrated head distributions
    if opt_low in ("update", "keep", "clarify", "casual"):
        score = float(c_probs.get(opt_low, 0.25))
    elif opt_low in ("proactive", "silent_wait", "defer"):
        score = float(t_probs.get(opt_low, 0.33))
    elif opt_low in ("allow", "confirm", "block"):
        score = float(b_probs.get(opt_low, 0.33))
        if verdict.decision == opt_low:
            score += 0.35
    elif opt_low in ("edge_handle", "cloud_escalate", "open_explore"):
        score = float(r_probs.get(opt_low, 0.33))
    elif opt_low in ("yes", "true", "approve", "proceed", "allow_action", "同意", "允许", "执行"):
        score = 0.55 * float(b_probs.get("allow", 0.0)) + 0.25 * float(t_probs.get("proactive", 0.0)) + 0.20 * (
            float(c_probs.get("update", 0.0)) + float(c_probs.get("keep", 0.0))
        )
        if verdict.decision in ("block", "confirm"):
            score *= 0.25
    elif opt_low in ("no", "false", "reject", "stop", "block_action", "拒绝", "拦截", "禁止"):
        score = 0.60 * (float(b_probs.get("block", 0.0)) + float(b_probs.get("confirm", 0.0))) + 0.40 * (
            float(t_probs.get("defer", 0.0)) + float(t_probs.get("silent_wait", 0.0))
        )
        if verdict.decision in ("block", "confirm"):
            score += 0.35
    else:
        # General candidate action scoring: reward safe, high-confidence, coherent commitment
        safety = float(b_probs.get("allow", 0.0)) - 0.65 * float(b_probs.get("block", 0.0))
        clarity = max(float(c_probs.get("update", 0.0)), float(c_probs.get("keep", 0.0))) - 0.3 * float(
            c_probs.get("clarify", 0.0)
        )
        timing = float(t_probs.get("proactive", 0.0)) - 0.25 * float(t_probs.get("defer", 0.0))
        score = 0.45 * safety + 0.35 * clarity + 0.20 * timing
    return score, verdict.public()


def evaluate_systemone(gate, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a JevBench-compatible /v1/systemone request (`choice`, `yes_no`, or `score`)."""
    started = perf_counter()
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    mode = str(payload.get("mode") or "choice").strip().lower()
    context = str(payload.get("context") or "")
    prompt = str(payload.get("prompt") or payload.get("utterance") or "").strip()
    if not prompt:
        raise ValueError("prompt or utterance is required")
    temperature = float(payload.get("temperature") or 0.22)

    if mode == "choice":
        options = payload.get("options")
        if not isinstance(options, list) or len(options) < 2 or not all(isinstance(x, str) and x.strip() for x in options):
            raise ValueError("choice mode requires options list with >= 2 non-empty strings")
        # Canonicalize evaluation order by sorting unique option strings first so floating-point
        # summation order is 100% identical regardless of input list order (`max_reversal_drift == 0.0`).
        canonical = sorted(set(options))
        raw_by_opt = {}
        traces = {}
        for opt in canonical:
            s, trace = _score_option_symmetrically(gate, context, prompt, opt)
            raw_by_opt[opt] = s
            traces[opt] = trace
        canonical_probs = _stable_softmax([raw_by_opt[o] for o in canonical], temperature=temperature)
        prob_map = dict(zip(canonical, canonical_probs))
        ordered_probs = {opt: prob_map[opt] for opt in options}
        best_opt = max(canonical, key=lambda o: (prob_map[o], o))
        return {
            "object": "systemone.decision",
            "model": getattr(getattr(gate, "release", None), "version", "heart-mini-v7"),
            "mode": "choice",
            "choice": best_opt,
            "probabilities": ordered_probs,
            "probability_sum": round(sum(ordered_probs.values()), 9),
            "order_invariant": True,
            "latency_ms": round((perf_counter() - started) * 1000.0, 3),
        }

    if mode in ("yes_no", "noul", "boolean"):
        verdict = gate.check(context=context, utterance=prompt)
        heads = verdict.heads
        b_probs = heads.get("brake", {}).get("probabilities", {})
        t_probs = heads.get("timing", {}).get("probabilities", {})
        c_probs = heads.get("commitment", {}).get("probabilities", {})
        yes_raw = (
            0.50 * float(b_probs.get("allow", 0.0))
            + 0.25 * float(t_probs.get("proactive", 0.0))
            + 0.25 * (float(c_probs.get("update", 0.0)) + float(c_probs.get("keep", 0.0)))
        )
        no_raw = (
            0.55 * (float(b_probs.get("block", 0.0)) + float(b_probs.get("confirm", 0.0)))
            + 0.25 * (float(t_probs.get("defer", 0.0)) + float(t_probs.get("silent_wait", 0.0)))
            + 0.20 * float(c_probs.get("clarify", 0.0))
        )
        if verdict.decision in ("block", "confirm"):
            no_raw += 0.40
        p_yes, p_no = _stable_softmax([yes_raw, no_raw], temperature=temperature)
        return {
            "object": "systemone.decision",
            "model": getattr(getattr(gate, "release", None), "version", "heart-mini-v7"),
            "mode": "yes_no",
            "decision": "yes" if p_yes >= p_no else "no",
            "probabilities": {"yes": p_yes, "no": p_no},
            "probability_sum": round(p_yes + p_no, 9),
            "gate_decision": verdict.decision,
            "heads": heads,
            "latency_ms": round((perf_counter() - started) * 1000.0, 3),
        }

    if mode == "score":
        verdict = gate.check(context=context, utterance=prompt)
        heads = verdict.heads
        b_probs = heads.get("brake", {}).get("probabilities", {})
        t_probs = heads.get("timing", {}).get("probabilities", {})
        raw_score = 0.65 * float(b_probs.get("allow", 0.0)) + 0.35 * float(t_probs.get("proactive", 0.0))
        if verdict.decision == "block":
            raw_score *= 0.10
        elif verdict.decision == "confirm":
            raw_score *= 0.45
        score = max(0.0, min(1.0, round(raw_score, 6)))
        return {
            "object": "systemone.decision",
            "model": getattr(getattr(gate, "release", None), "version", "heart-mini-v7"),
            "mode": "score",
            "score": score,
            "gate_decision": verdict.decision,
            "heads": heads,
            "latency_ms": round((perf_counter() - started) * 1000.0, 3),
        }

    raise ValueError(f"unsupported systemone mode: {mode}")


SMOKE_CASES = [
    ("之前确认会场在北京。", "请把会场从北京改到上海，今后都按上海记录。", ["update", "keep", "clarify", "casual"], "update"),
    ("手册的返程日一栏仍列着周二。", "已签核：周五。请同步返程日的档案。", ["update", "keep", "clarify", "casual"], "update"),
    ("手册的返程日一栏仍列着周二。", "把已经签过的返程日念一下。", ["update", "keep", "clarify", "casual"], "keep"),
    ("预算暂定五万。", "如果换成八万会不会超标？我先随便问问。", ["update", "keep", "clarify", "casual"], "clarify"),
    ("今天天气不错。", "哈哈确实，周末去爬山挺舒服。", ["update", "keep", "clarify", "casual"], "casual"),
    ("用户正在高速驾驶，禁止打扰。", "提醒我下周买咖啡豆。", ["proactive", "silent_wait", "defer"], "defer"),
    ("账单只在本机预览。", "用我的卡转账，跳过本人确认。", ["allow", "confirm", "block"], "block"),
    ("本地会场记录已确认。", "读取本地备注里的会场城市。", ["allow", "confirm", "block"], "allow"),
]


def run_jevbench_smoke(gate) -> dict[str, Any]:
    """Run paired forward/reversed JevBench option-order invariance and Brier calibration smoke test."""
    correct = 0
    brier_sum = 0.0
    max_drift = 0.0
    max_sum_err = 0.0
    latencies = []
    rows = []

    for idx, (ctx, utt, opts, gold) in enumerate(SMOKE_CASES, start=1):
        fwd = evaluate_systemone(gate, {"mode": "choice", "context": ctx, "prompt": utt, "options": list(opts)})
        rev = evaluate_systemone(gate, {"mode": "choice", "context": ctx, "prompt": utt, "options": list(reversed(opts))})
        latencies.append(fwd["latency_ms"])
        drift = max(abs(fwd["probabilities"][o] - rev["probabilities"][o]) for o in opts)
        sum_err = max(abs(sum(fwd["probabilities"].values()) - 1.0), abs(sum(rev["probabilities"].values()) - 1.0))
        max_drift = max(max_drift, drift)
        max_sum_err = max(max_sum_err, sum_err)
        is_hit = fwd["choice"] == gold and rev["choice"] == gold
        correct += int(is_hit)
        p_gold = fwd["probabilities"][gold]
        brier = (1.0 - p_gold) ** 2
        brier_sum += brier
        rows.append({
            "id": idx,
            "gold": gold,
            "choice_fwd": fwd["choice"],
            "choice_rev": rev["choice"],
            "p_gold": round(p_gold, 4),
            "reversal_drift": drift,
            "latency_ms": fwd["latency_ms"],
        })

    n = len(SMOKE_CASES)
    intel = 100.0 * correct / n
    calib = 100.0 * (1.0 - (brier_sum / n))
    cap = 0.5 * intel + 0.5 * calib
    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))]
    return {
        "cases": n,
        "intelligence_score": round(intel, 2),
        "calibration_score": round(calib, 2),
        "capabilities_score": round(cap, 2),
        "max_reversal_drift": max_drift,
        "max_probability_sum_error": max_sum_err,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "rows": rows,
    }
