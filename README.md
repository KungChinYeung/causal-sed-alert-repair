# Reproducibility & Research Data Archive — Causal SED Post-Training Reliability (*Applied Acoustics*)

**Manuscript:** *Post-Training Budget Calibration, Semi-Analytical Margin-to-Drift Modeling, and Reference-Anchored Repair for Quantized Causal Sound Event Detectors*  
**Target Journal:** *Applied Acoustics* (Elsevier, Research Article)  
**Author:** Chenyang Gong (College of Artificial Intelligence and Computer, China Three Gorges University)  
**Release Tag:** `v2.0-applied-acoustics`

> **Provenance & Scope Note:** This repository updates and expands our earlier minimal 84-pair verification bundle (which accompanied an unpublished short-letter draft preliminarily rejected without peer review by *IEEE Signal Processing Letters* on 15 December 2026). All original 84-pair threshold archives and standalone verification scripts are preserved at the repository root for continuity, while `applied_acoustics_v1/` adds the complete `TRAIN-val` / `TRAIN` research data, analytical modeling scripts, unified safe-endpoint calibration benchmarks, endpoint/bandwidth ablations, C notifier decoder source, streaming/acoustic CSV records, and figure/table generation code for the full-length *Applied Acoustics* article.  
> **Single-Pass Evaluation Governance:** Raw RealDESED audio (available publicly on Zenodo: [DOI 10.5281/zenodo.20056072](https://doi.org/10.5281/zenodo.20056072)) and raw per-recording predictions on the locked official `DEV` and eligible `TEST` partitions are intentionally omitted to preserve single-pass locked evaluation governance and prevent post-hoc tuning on sealed evaluation splits.

---

## Repository Contents

### 1. *Applied Acoustics* Full-Length Research Data & Code (`applied_acoustics_v1/`)

| Path | Contents |
|---|---|
| `applied_acoustics_v1/code/_n1_states_fast.c` | Compiled C reference implementation of the per-class two-state causal notifier $\mathcal{N}_1$ ($T_{\mathrm{ref}}=10\,\mathrm{s}$, $T_{\mathrm{rel}}=1\,\mathrm{s}$, exact IEEE-754 float64 time/threshold checks, forced silence at $j=1000$). |
| `applied_acoustics_v1/code/_common.py` | Shared calibration/evaluation helpers, exact float64 lexicographic tuple DP (`exact_tuple_dp`), and `sys.addaudithook` locked-directory guard. |
| `applied_acoustics_v1/code/run_exp_a_margin_drift_model.py` | Experiment A: bidirectional cross-half semi-analytical logit-margin-to-drift audit across 198 model–scope pairs (M1–M4, heteroscedasticity, shrinkage slope $c$, pre-scoring occupancy, idle flip pressure). |
| `applied_acoustics_v1/code/run_exp_b1_split_conformal.py` | Earlier floor-bounded (`C >= 15`) B1 comparison (`216 x 11 = 2,376` evaluations). |
| `applied_acoustics_v1/code/run_exp_b2_logit_repair.py` | Experiment B2: joint `GCV-UCB95`+INT8 closed-loop repair across 8 scopes (`Prob-L1`, `Prob-L1-SilG`, `Logit-L1`, `Sens-Logit-L1`, `1,728` strategy evaluations). |
| `applied_acoustics_v1/code/run_codex_review_ablations.py` | Verification & ablation suite: 5 assertion-checked $\mathcal{N}_1$ boundary tests, direct $R^2_{\mathrm{pred}}$ & 18-fold LOMO / 23-fold LOSO cross-validation, tie-averaged Spearman $\rho$, unified zero-fallback safe-endpoint B1 benchmark (`1,944` evaluations, `0` fallbacks across `432` holdout searches), and B2 endpoint-distance (`pen=0` vs `pen=10`) + density-window ($\pm 0.25/\pm 0.50/\pm 1.00$) ablations. |
| `applied_acoustics_v1/code/build_aa_assets.py` | Publication figure (Figs. 1–6) and LaTeX table generator reading directly from verified CSV/JSON records. |
| `applied_acoustics_v1/data/exp_a_margin_drift/` | Per-pair (`198` rows), scope summary (`23` scopes), margin-bin rates, and summary JSON for Experiment A. |
| `applied_acoustics_v1/data/exp_b1_conformal_vs_gcv/` | Floor-bounded B1 per-fold (`2,376` rows) and summary CSV/JSON. |
| `applied_acoustics_v1/data/exp_b2_logit_repair/` | Joint closed-loop B2 per-fold (`1,728` rows) and summary CSV/JSON. |
| `applied_acoustics_v1/data/codex_review_ablations/` | Unified safe-endpoint B1 (`1,944` per-fold + `36` summary rows), B2 endpoint/window ablation (`1,152` per-fold + `64` summary rows), and full JSON audit report (`codex_ablations_report.json`). |
| `applied_acoustics_v1/data/conv2d_intervention/` | Controlled $2\times 2$ BN-folded Conv2d quantization intervention (`p9_conv2d_intervention.csv`, `p9_conv2d_intervention_summary.json`). |
| `applied_acoustics_v1/data/realtime_and_acoustics/` | Paced 40 ms PCM replay (`exp4_summary.csv`, `exp4_per_frame.csv`), 12-model multi-precision C++ $\mathcal{N}_1$+ORT timing (`int8_benchmark.csv`), 86 h cumulative synthetic stress streams (`continuous_stream_stress.csv`), and resampling / 4 kHz LPF proxy / synthetic SNR records (`exp2a_*`, `exp2b_*`). |
| `applied_acoustics_v1/environment.txt` | Exact Python 3.11.15 and library versions (`numpy==2.4.6`, `onnxruntime==1.31.0`, `matplotlib==3.11.2`, etc.). |

### 2. Root-Level Archived 84-Pair Verification Bundle (Preserved for Continuity)

| File | Description |
|---|---|
| `archived_84pair_thresholds.json` | All 84 model–scope 15-class threshold vectors (`theta_c = j_c / 1000`) for `fp_js802` (IF), `ii_repair_float64`, `ii_repair_exact_int`, and `ii_uncon`. |
| `p8_84pair_dp_audit.csv` | 84-pair comparison of float64 vs. exact integer-tuple DP (`84/84` primary/secondary objective match; `5/84` GRU tertiary tie-breaks). |
| `if_violation_84pairs.csv` | Exact 802-clip `TRAIN-val` calibration feasibility audit for IF (`cap=156`, `q_max=20`): `5` feasible, `79` infeasible (`18` global-only, `3` per-class-only, `58` both). |
| `tie5_trainval_diff.csv` | Exact 802-clip `TRAIN-val` calibration alert symmetric difference (`1.6%–8.3%`) across the 5 tertiary tie-broken GRU pairs. |
| `replay_archived_84pairs.py` | Self-contained Python 3 + NumPy script implementing manifest/CSV verification, exact 64-bit sigmoid, $\mathcal{N}_1$ decoding (supporting true-EOF `--end-samples`/`--sample-rate` or `--avail-times`), strict identity drift $D_{\mathrm{id}}$, and exact integer-tuple II-Repair DP. |

---

## Quick Verification (Zero External Audio Required)

Verify the archived 84-pair bundle and standalone $\mathcal{N}_1$ / DP reference implementation:

```bash
python3 replay_archived_84pairs.py --verify
```

Inspect any of the 84 archived configurations or replay on aligned `(T, 15)` logit `.npy` streams:

```bash
python3 replay_archived_84pairs.py --list-configs
python3 replay_archived_84pairs.py --show "CausalGRU|s20261014_C0|dyn|gru_body"
```

---

## Citation & License

- **RealDESED Audio Benchmark:** F. Schmid et al., *RealDESED: A real-world domestic sound event detection benchmark*, Zenodo (2026), DOI: [10.5281/zenodo.20056072](https://doi.org/10.5281/zenodo.20056072).
- **Code & Research Data License:** See `LICENSE`.
