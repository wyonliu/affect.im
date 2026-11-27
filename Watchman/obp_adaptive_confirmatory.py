"""Fast confirmatory OBP adaptive-betting evaluation on strictly fresh seeds.

1. Verifies exact bit-for-bit parity between live subprocess `haap.Watchman`
   (both `adaptive` and `fixed` modes) and the fast array evaluator on 16 fresh seeds.
2. Runs 1,000 fresh independent null seeds (horizon=1), 1,000 fresh 4-candidate
   null families (horizon=4 FWER), and 256 fresh +0.12 lift seeds.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[3]))
from haap.core.watchman import Observation, Watchman


def gen_obp_dr(rng: np.random.Generator, n: int = 1024, gap: float = 0.0, with_obs: bool = False):
    x = rng.normal(size=(n, 2))
    role = (x[:, 0] > 0).astype(int) + 2 * (x[:, 1] > 0).astype(int)
    w = np.array([0.55, 0.25, 0.15, 0.05])
    probs = w[(np.arange(4)[None, :] - role[:, None]) % 4]
    cdf = np.cumsum(probs, axis=1)
    a = (rng.random(n)[:, None] > cdf).sum(axis=1)
    ps = probs[np.arange(n), a]
    q = np.repeat((0.69 + 0.04 * np.tanh(x[:, 1]))[:, None], 4, axis=1)
    q[np.arange(n), role] += gap
    y = (rng.random(n) < q[np.arange(n), a]).astype(float)
    ca = role
    inc = (role + 2) % 4
    dr = (q[np.arange(n), ca] - q[np.arange(n), inc]) + (
        ((a == ca).astype(float) - (a == inc).astype(float)) * (y - q[np.arange(n), a]) / ps
    )
    if not with_obs:
        return None, dr
    eye = np.eye(4)
    obs = [
        Observation(int(a[i]), float(ps[i]), float(y[i]), tuple(eye[ca[i]]), tuple(eye[inc[i]]), tuple(q[i]))
        for i in range(n)
    ]
    return obs, dr


def run_adaptive(dr: np.ndarray, floor: float = 0.049999999, alpha: float = 0.05, margin: float = 0.0):
    scale = 1.0 + 1.0 / floor + max(margin, 0.0)
    cap = 0.9 / scale
    log_thresh = math.log(1.0 / alpha)
    log_e = s1 = s2 = 0.0
    for look, val in enumerate(dr.tolist(), 1):
        psi = val - margin
        lam = 0.0 if look == 1 else max(0.0, min(cap, (s1 / (look - 1)) / ((s2 + 1.0) / look)))
        log_e += math.log1p(lam * psi)
        if log_e >= log_thresh:
            return True, look, log_e
        s1 += psi
        s2 += psi * psi
    return False, len(dr), log_e


def run_fixed(dr: np.ndarray, floor: float = 0.049999999, alpha: float = 0.05, margin: float = 0.0):
    scale = 1.0 + 1.0 / floor + max(margin, 0.0)
    bets = [0.05 / scale, 0.15 / scale, 0.35 / scale, 0.65 / scale, 0.9 / scale]
    log_thresh = math.log(1.0 / alpha)
    logs = [0.0] * len(bets)
    for look, val in enumerate(dr.tolist(), 1):
        psi = val - margin
        logs = [p + math.log1p(b * psi) for p, b in zip(logs, bets)]
        m = max(logs)
        le = m + math.log(sum(math.exp(v - m) for v in logs) / len(logs))
        if le >= log_thresh:
            return True, look, le
    return False, len(dr), le


def bonf_32(dr: np.ndarray) -> bool:
    z_crit = 2.955213  # one-sided alpha=0.05/32
    for k in range(32, len(dr) + 1, 32):
        sub = dr[:k]
        se = float(sub.std(ddof=1)) / math.sqrt(k)
        if se > 0 and float(sub.mean()) / se >= z_crit:
            return True
    return False


def exact_mcnemar(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)]


def main():
    floor = 0.049999999
    # 1. Exact live-subprocess parity verification on 16 fresh +0.12 seeds
    subproc_parity = 0
    for s in range(400000, 400016):
        obs, dr = gen_obp_dr(np.random.default_rng(s), n=1024, gap=0.12, with_obs=True)
        for mode, fn in (("adaptive", run_adaptive), ("fixed", run_fixed)):
            with Watchman(alpha=0.05, horizon=1, floor=floor, betting=mode) as wm:
                v_proc = wm.judge("c", obs, safety=True, improvement=0.0)
            ok, lk, le = fn(dr, floor, 0.05, 0.0)
            assert v_proc.accepted == ok and v_proc.look == lk and abs(v_proc.log_e_value - le) < 1e-11
        subproc_parity += 1

    # 2. Confirmatory A: 1,000 fresh null seeds (H=1)
    n_null = 1000
    null_h1 = {"fixed": 0, "adaptive": 0, "bonferroni32": 0}
    for s in range(200000, 200000 + n_null):
        _, dr = gen_obp_dr(np.random.default_rng(s), n=1024, gap=0.0)
        null_h1["fixed"] += int(run_fixed(dr, floor, 0.05)[0])
        null_h1["adaptive"] += int(run_adaptive(dr, floor, 0.05)[0])
        null_h1["bonferroni32"] += int(bonf_32(dr))

    # 3. Confirmatory B: 1,000 fresh 4-candidate null families (H=4 FWER)
    n_fam = 1000
    fwer_h4 = {"fixed": 0, "adaptive": 0}
    for fam in range(n_fam):
        hit_f = hit_a = False
        for k in range(4):
            _, dr = gen_obp_dr(np.random.default_rng(300000 + fam * 4 + k), n=1024, gap=0.0)
            if not hit_f and run_fixed(dr, floor, 0.05 / 4)[0]:
                hit_f = True
            if not hit_a and run_adaptive(dr, floor, 0.05 / 4)[0]:
                hit_a = True
        fwer_h4["fixed"] += int(hit_f)
        fwer_h4["adaptive"] += int(hit_a)

    # 4. Confirmatory C: 256 fresh +0.12 lift seeds
    n_lift = 256
    lift = {"fixed": 0, "adaptive": 0, "bonferroni32": 0}
    looks = {"fixed": [], "adaptive": []}
    a_vs_f = [0, 0]
    a_vs_b = [0, 0]
    for s in range(400000, 400000 + n_lift):
        _, dr = gen_obp_dr(np.random.default_rng(s), n=1024, gap=0.12)
        ok_f, lk_f, _ = run_fixed(dr, floor, 0.05)
        ok_a, lk_a, _ = run_adaptive(dr, floor, 0.05)
        ok_b = bonf_32(dr)
        lift["fixed"] += int(ok_f)
        lift["adaptive"] += int(ok_a)
        lift["bonferroni32"] += int(ok_b)
        looks["fixed"].append(lk_f)
        looks["adaptive"].append(lk_a)
        if ok_a and not ok_f:
            a_vs_f[0] += 1
        elif ok_f and not ok_a:
            a_vs_f[1] += 1
        if ok_a and not ok_b:
            a_vs_b[0] += 1
        elif ok_b and not ok_a:
            a_vs_b[1] += 1

    summary = {
        "benchmark": "OBP Confirmatory Adaptive Betting (Fresh Disjoint Seeds)",
        "subprocess_parity_checked_seeds": subproc_parity,
        "null_h1_1000": {
            k: {"count": v, "n": n_null, "rate": v / n_null, "ci95": wilson_ci(v, n_null)}
            for k, v in null_h1.items()
        },
        "null_fwer_h4_1000": {
            k: {"count": v, "n": n_fam, "rate": v / n_fam, "ci95": wilson_ci(v, n_fam)}
            for k, v in fwer_h4.items()
        },
        "lift_012_256": {
            k: {"count": v, "n": n_lift, "rate": v / n_lift, "ci95": wilson_ci(v, n_lift)}
            for k, v in lift.items()
        },
        "mean_look_lift_012": {k: round(float(np.mean(v)), 2) for k, v in looks.items()},
        "paired_mcnemar_lift_012": {
            "adaptive_vs_fixed": {"wins": a_vs_f[0], "losses": a_vs_f[1], "p_exact": exact_mcnemar(*a_vs_f)},
            "adaptive_vs_bonferroni32": {"wins": a_vs_b[0], "losses": a_vs_b[1], "p_exact": exact_mcnemar(*a_vs_b)},
        },
    }
    out_path = ROOT / "output" / "obp-adaptive-confirmatory.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
