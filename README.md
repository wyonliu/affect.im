# Affect.im — *Affection Is All You Need*

> **The Human–Agent Affection Protocol (HAAP), HEART-Powered Personal Ontology, and Proactive Affection Intelligence (PPAI)**

*Attention Is All You Need* solved how neural networks route `Subword Tokens` inside silicon. **Affection** provides an open, model-external protocol for humans and AI to live, create, and evolve together outward—grounded in **Verify Rationality, Protect *Lingji***.

---

## Repository Structure

| Module | Role | Key Contents |
|---|---|---|
| [`HAAP/`](./HAAP/) | **Core Protocol Reference SDK** (zero external dependencies) | Draft 2020-12 JSON Schemas (`AffectionToken`, `ConflictDAG`, `AgentRankReceipt`), `HAMA v2` (`Exec` / `Amplify` + 1s `KillToken`), `MCP`/`A2A`/`PROV-O` interop adapters, offline `quickstart.py`, 35 automated unit tests |
| [`HEART/`](./HEART/) | **Human-Embodied Affection Runtime Transducer** | On-device edge runtime & SDK (`affect-heart`) for low-latency personal judgment, local SQLite ledger, and edge–cloud routing |
| [`PPAI/`](./PPAI/) | **Proactive Affection Intelligence** | Fatigue silence gate, creative flow lock, and mixed-initiative capacity regulation |
| [`Self-Affection/`](./Self-Affection/) | **4-Stage Offline Consolidation (RSA)** | Versioned `ConflictDAG`, `MemoryUsePlan` anti-anchor projection, and W3 counterfactual sandbox |
| [`Watchman/`](./Watchman/) | **Process-Isolated Anytime-Valid Safety Gate** | OS-isolated DR + adaptive Empirical-Bernstein Kelly betting E-value evaluator + OBP confirmatory benchmark |
| [`AgentRank/`](./AgentRank/) | **Outcome-Anchored Multi-Domain Value Graph** | Outcome-anchored teleportation, eligibility-gated multi-domain tensor (`require_domain_anchor`), signed Beta weights, conductance anti-collusion, conserved PROV credit settlement, and Proposition 1 verification |
| [`Paper/`](./Paper/) | **arXiv Manuscript & Vector Figures** | v13 final · 21 pages, 6 figures, 11 tables. Appendix D contains the reproducibility and audit ledger. [PDF](./Paper/Affection_Is_All_You_Need.pdf) · [Chinese full text (HTML)](./Paper/Affection_Is_All_You_Need_zh.html) · [TeX source bundle](./Paper/Affection_Is_All_You_Need_arXiv_src.tar.gz) |

---

## Quickstart (Zero External Dependencies, ~0.3s Offline)

```bash
cd HAAP
python3 examples/quickstart.py
```

Run the full protocol test suite:

```bash
PYTHONPATH=. pytest -q HAAP/tests
```

---

## Verified Empirical Summary

- **Controlled Mechanism Benchmarks (Exp 1–6)**:
  - **HAMA v2 (`Exec`)**: `0.0% → 100.0%` 4-slot exact resolution on local 2B (`Qwen3.5-2B-4bit`) with `64.6%` input token saving.
  - **Self-Affection v2**: `100.0%` rare-principle, conflict-source, and anti-anchor retention at `141.3` online tokens (`0/32` zero-context blind recall from 50-step MLX LoRA motivates hybrid symbolic + parametric consolidation).
  - **Multiplicative Feasibility Gate**: `0.0%` violations under scale-shift (`≥100×`) vs. `65.0%` for fixed Lagrangian penalty (`w=100`).
  - **AgentRank v2**: `0.0%` classic Sybil, `4.55%` colluding Top-50 share (`100% → 4.55%`), `+4.40 pp` A2A routing over TrustRank.
  - **Watchman v2**: `0/32` false-upgrade seeds over 100 generations under reward hacking (`+0.353 nats` diversity vs. v1).
  - **HAMA `Amplify`**: Within-budget completion rose from `1% to 75%` on Max and from `1% to 49%` on local 2B (100 bilingual cases per model).
- **Public-Data Benchmarks**:
  - **Open Bandit Pipeline (OBP Confirmatory)**: Adaptive Empirical-Bernstein Kelly `Watchman` holds 4-candidate family-wise error at `0.20%` (`2/1,000`) while lifting `+0.12`-lift power to `66.8%` (`171/256`) vs. `46.5%` fixed-grid (`52–0`, $p = 4.44 \times 10^{-16}$) and `58.2%` Bonferroni-32 (`26–4`, $p = 5.95 \times 10^{-5}$).
  - **Official LongMemEval\_S (500q, controlled BM25 + `Qwen3.7-Flash` ablation)**: Two-stage verified `ConflictDAG` improves accuracy from `54.6%` (`273/500`) to `56.4%` (`282/500`, `10–1`, $p = 0.0117$; untouched 400q `231/400` vs. `224/400`, $p = 0.0391$; `knowledge-update` `+7.7 pp` with `0` regressions across all other slices).
  - **Official Sierra $\tau^2$-bench Retail (20 tasks, 60 trajectories)**: Strict fail-closed write gating holds unauthorized writes at `0` (vs. `9–10` in baselines), exposing the step-budget trade-off (`6/20`–`8/20` vs. `11/20` DB match under a 26-step cap).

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
