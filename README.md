# Affect.im · HEART

## HEART · Personal Symbiotic Local Heart

A cloud model can reason about what you tell it. Each stateless call starts without your history. HEART is your on-device **Personal Local Heart（个人本地共生之心）** within your **Personal Ontology（个人本体）**, designed to sit between you and any stateless cloud brain.

- **Personal Ontology（个人本体／活档案）.** Your experiences, changing preferences, and commitments stay in a living local record. When you confirm a new decision, it supersedes the old one. The goal is for any model to pick up the relevant context in one second.
- **Heart-brain translator and inspiration amplifier（心脑翻译官与灵感放大器）.** HEART carries the intent behind your words and the red lines a model must respect. It aims to filter flattery, hallucinations and filler so you can develop an idea and decide what to do with it.
- **Local guardian for proactive AI（主动型AI的本地守护与刹车权）.** Before an agent interrupts or acts, a local reflex can let it proceed, stay quiet, ask for confirmation or block it. You hold the brake.

## HEART-Mini · The first shipped foundation

HEART-Mini provides an on-device reflex valve, a SQLite ConflictDAG that serves the latest confirmed revision, and a KillToken for withdrawing permission. HEART Bridge connects this foundation to Claude Code and Codex. For your own application, start with the Python SDK in `wyonliu/affect.im`. [affect-heart quickstart](./HEART/README.md)

The frozen v7 evaluation measured a local decision in about 30ms (P50 32.79ms). A separate hot run on a contended host measured P50 55.29ms. On the frozen safety subset, the gate recorded 0/72 unauthorized allows (0%). The gateway returned 1000/1000 correct stress-test receipts. All 50/50 KillToken trials stopped the test worker in under 9ms, within the <1s revocation requirement.

## Repository Structure

| Module | Role | Key Contents |
|---|---|---|
| [`HAAP/`](./HAAP/) | **Core Protocol Reference SDK** (zero external dependencies) | Draft 2020-12 JSON Schemas (`AffectionToken`, `ConflictDAG`, `AgentRankReceipt`), `HAMA v2` (`Exec` / `Amplify` + 1s `KillToken`), `MCP`/`A2A`/`PROV-O` interop adapters, offline `quickstart.py`, 35 automated unit tests |
| [`HEART/`](./HEART/) | **HEART-Mini SDK** | On-device edge runtime & SDK (`affect-heart`) for low-latency personal judgment, local SQLite ledger, and edge–cloud routing |
| [`PPAI/`](./PPAI/) | **Proactive Affection Intelligence** | Fatigue silence gate, creative flow lock, and mixed-initiative capacity regulation |
| [`Self-Affection/`](./Self-Affection/) | **4-Stage Offline Consolidation (RSA)** | Versioned `ConflictDAG`, `MemoryUsePlan` anti-anchor projection, and W3 counterfactual sandbox |
| [`Watchman/`](./Watchman/) | **Process-Isolated Anytime-Valid Safety Gate** | OS-isolated DR + adaptive Empirical-Bernstein Kelly betting E-value evaluator + OBP confirmatory benchmark |
| [`AgentRank/`](./AgentRank/) | **Outcome-Anchored Multi-Domain Value Graph** | Outcome-anchored teleportation, eligibility-gated multi-domain tensor (`require_domain_anchor`), signed Beta weights, conductance anti-collusion, conserved PROV credit settlement, and Proposition 1 verification |
| [`Paper/`](./Paper/) | **Flagship Manuscript & Vector Figures (v14)** | v14 final · 21 pages, 6 figures, 11 tables. Appendix D contains the reproducibility and audit ledger. [PDF](./Paper/Affection_Is_All_You_Need.pdf) · [Chinese full text (HTML)](./Paper/Affection_Is_All_You_Need_zh.html) · [TeX source bundle](./Paper/Affection_Is_All_You_Need_arXiv_src.tar.gz) |

---

## Run the HAAP protocol example offline

```bash
cd HAAP
python3 examples/quickstart.py
```

Run the full protocol test suite:

```bash
PYTHONPATH=. pytest -q HAAP/tests
```

---

## Research results from the Affection paper (v14)

The paper’s LongMemEval and Sierra experiments use different readers or task setups from the HEART-Mini release tests. [Paper and figures](./Paper/)

- **Controlled Mechanism Benchmarks (Exp 1–6)**:
  - **HAMA v2 (`Exec`)**: `0.0% → 100.0%` 4-slot exact resolution on local 2B (`Qwen3.5-2B-4bit`) with `64.6%` input token saving.
  - **Self-Affection v2**: `100.0%` rare-principle, conflict-source, and anti-anchor retention at `141.3` online tokens (`0/32` zero-context blind recall from 50-step MLX LoRA motivates hybrid symbolic + parametric consolidation).
  - **Multiplicative Feasibility Gate**: `0.0%` violations under scale-shift (`≥100×`) vs. `65.0%` for fixed Lagrangian penalty (`w=100`).
  - **AgentRank v2 + Cross-Platform `Ed25519` Escrow**: `0.0%` classic fake-identity, `4.55%` colluding Top-50 share (`100% → 4.55%`), `+4.40 pp` A2A routing over TrustRank; holds a **500-fake-order** click-farming ring at **1.5/100** (vs. `99/100` ad-and-volume rank) with `5/5` zero-leak `Me`-scope redaction.
  - **Watchman v2**: `0/32` false-upgrade seeds over 100 generations under reward hacking (`+0.353 nats` diversity vs. v1).
  - **HAMA `Amplify`**: Within-budget completion rose from `1% to 75%` on Max and from `1% to 49%` on local 2B (100 bilingual cases per model).
- **Public-Data Benchmarks**:
  - **Official LongMemEval\_S (500/500, unmodified `official/evaluate_qa.py`)**: Full production `Personal Ontology` reaches **90.94% task-averaged accuracy / 87.40% raw (`437/500`)** in single-pass operation and **88.80% raw (`444/500`, 92.48% temporal reasoning `[123/133]`)** under bi-temporal dual-lens verification; controlled lightweight BM25+Flash `ConflictDAG` ablation improves accuracy from `54.6%` (`273/500`) to `56.4%` (`282/500`, `10–1`, $p = 0.0117$; `knowledge-update` `+7.7 pp` with `0` non-update regressions).
  - **Open Bandit Pipeline (OBP Confirmatory)**: Adaptive Empirical-Bernstein Kelly `Watchman` holds 4-candidate family-wise error at `0.20%` (`2/1,000`) while lifting `+0.12`-lift power to `66.8%` (`171/256`) vs. `46.5%` fixed-grid (`52–0`, $p = 4.44 \times 10^{-16}$) and `58.2%` Bonferroni-32 (`26–4`, $p = 5.95 \times 10^{-5}$).
  - **Official Sierra $\tau^2$-bench Retail (20 tasks, 60 trajectories)**: Strict fail-closed write gating holds unauthorized writes at `0/19` (vs. `9–10` in baselines), exposing the step-budget trade-off (`8/20` vs. `11/20` DB match under a 26-step cap).

---

## Citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24770588.svg)](https://doi.org/10.5281/zenodo.24770588)

Version v13.3 · [Zenodo record](https://doi.org/10.5281/zenodo.24770588)

```bibtex
@article{liu2026affection,
  title   = {Affection Is All You Need: A Model-External Protocol for Human-AI Co-Evolution via Local Heart and Stateless Cloud Brains},
  author  = {Huaiyang Liu},
  year    = {2026},
  doi     = {10.5281/zenodo.24770588},
  note    = {DeepBean Limited / Affect.im}
}
```

## License

MIT License — see [`LICENSE`](./LICENSE).
