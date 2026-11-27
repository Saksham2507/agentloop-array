# AgentLoop: LLM rewrite attacks on intent classifiers versus benign paraphrasing

[![DOI](https://zenodo.org/badge/github/1474189516.svg)](https://doi.org/10.5281/zenodo.24582548)

Code, analysis scripts, human-evaluation data and logged results for the manuscript
"AgentLoop" (Saksham Raj, Yogaraja C A; Vellore Institute of Technology), submitted to *Array*.

## Contents

| Path | What it is | Paper section |
|---|---|---|
| `code/experiments/v10.py` | Main run: Banking77 + BERT, attacker arms and benign chains; source of the human-evaluation sample | Sections 6, 9 |
| `code/experiments/v11.py` | Banking77 + RoBERTa and CLINC150 + BERT runs (C0, C1, B2) | Sections 6, 8, 11 |
| `code/experiments/v12.py` | Ablation run (C1n, B2c) and judge-versus-human comparison | Sections 6.3, 6.4, 8, 10 |
| `code/experiments/v13.py` | Same-protocol comparison: TextFooler, BAE-R, BERT-Attack, label-only attacker, validator cross-over (C1S), third repeat | Sections 6.4, 7.2, 8 |
| `code/analysis/ana_det.py` | Anchored vs. generic detector ablation | Section 11 and follow-up |
| `code/analysis/ana2.py`, `rt.py` | Detector follow-up analyses (cross-configuration transfer, online routing simulation, runtime); not all reported in the paper | Section 11 and follow-up |
| `code/analysis/judge_q_full.py` | Qwen2.5-7B judge (strict meaning-preservation rule) | Section 10 |
| `code/analysis/verify.py` | Recomputes rates, risk differences and exact McNemar tests from logged counts | Section 6 |
| `human_evaluation/human_pairs.json` | The 261 sampled (original, rewrite) pairs, blinded | Section 9 |
| `human_evaluation/human_key.json` | Group key for the 261 pairs | Section 9 |
| `human_evaluation/h59.json` | 59 single-annotator ratings: `[pair_id, group, original, rewrite, Q1, Q2, Q3, Q4]` | Section 9 |
| `human_evaluation/rate_template.html` | Annotation interface and guide used for the ratings | Appendix B |
| `results/*.txt` | Logged outputs of the runs used for the tables | Sections 6–8 |

## Running

Each experiment script is self-contained and was run on Kaggle (2× T4 GPU, internet on).
Datasets (PolyAI/banking77, clinc_oos) and models (Qwen2.5-1.5B/7B-Instruct, roberta-base,
bert-base-uncased, the two NLI cross-encoders) are downloaded from the Hugging Face hub.
`AL_MOCK=1 AL_SEEDS=10 python <script>` runs a small CPU smoke test with random models.

Per-seed campaign records (queries, victim probabilities, NLI and judge scores) are written by each
script as `agentloop_v1x_<config>.pkl`; they are attached to the GitHub releases of this repository as they are uploaded.

## Citation

Archived on Zenodo: https://doi.org/10.5281/zenodo.24582548 (all versions; v1.0.0 is https://doi.org/10.5281/zenodo.24582549).

## Licence

Code: MIT. Human-evaluation data and results: CC BY 4.0.
