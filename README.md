# Minimal Reproducibility Bundle (IEEE SPL Submission)

**Paper**: *Budget Calibration, Alert Drift, and Reference-Anchored Repair for Quantized Causal Sound Event Detectors*
**Author**: Chenyang Gong

This lightweight bundle accompanies the initial submission. It verifies all 84 archived model–scope threshold vectors and calibration audit records (Secs. III-C, R-III; Supplement Table III), and provides a standalone reference implementation of the stateful notifier $\mathcal{N}_1$ (Eq. (1)), strict identity drift $D_{\mathrm{id}}$ (Eq. (7)), and exact integer-tuple II-Repair DP (Eq. (8)).

> **Scope note:** This bundle does **not** include RealDESED audio or DEV/TEST per-recording logits/ground-truth tables, so it does not regenerate full DEV/TEST aggregate tables (Tables I–III) standalone; full export, evaluation, and Table I–III reproduction scripts will be released upon acceptance.

## Files

| File | Description |
|---|---|
| `archived_84pair_thresholds.json` | All 84 model–scope 15-class threshold index vectors (`theta_c = j_c / 1000`) for `fp_js802` (IF), `ii_repair_float64` (exact Tables II–III archive), `ii_repair_exact_int` (default exact integer-tuple DP), and `ii_uncon`. |
| `p8_84pair_dp_audit.csv` | Full 84-pair comparison of the archived float64 solver vs. exact integer-tuple DP (`84/84` primary/secondary objective match; `5/84` GRU tertiary tie-breaks). |
| `if_violation_84pairs.csv` | Exact 802-clip TRAIN-val calibration feasibility audit for IF (`cap=156`, `q_max=20`): `5` feasible, `79` infeasible (`18` global-only, `3` per-class-only, `58` both). |
| `tie5_trainval_diff.csv` | Exact 802-clip TRAIN-val calibration alert symmetric difference (`1.6%–8.3%`) across the 5 tertiary tie-broken GRU pairs. |
| `replay_archived_84pairs.py` | Self-contained Python 3 + NumPy script implementing manifest/CSV verification, exact 64-bit sigmoid, $\mathcal{N}_1$ decoding (supporting true-EOF `--end-samples`/`--sample-rate` or `--avail-times`), strict identity drift $D_{\mathrm{id}}$, and exact integer-tuple II-Repair DP. |

## Quick Verification (Zero External Data Required)

```bash
python3 replay_archived_84pairs.py --verify
```

Inspect any of the 84 archived configurations:

```bash
python3 replay_archived_84pairs.py --list-configs
python3 replay_archived_84pairs.py --show "CausalGRU|s20261014_C0|dyn|gru_body"
```

Decode $\mathcal{N}_1$ alerts and strict drift on aligned `(T, 15)` logit `.npy` streams (pass `--end-samples` + `--sample-rate` or `--avail-times` for exact true-EOF tail timing):

```bash
python3 replay_archived_84pairs.py --replay \
  --config "CausalGRU|s20261014_C0|dyn|gru_body" \
  --strategy ii_repair_float64 \
  --logits /path/to/quant_logits.npy \
  --ref-logits /path/to/fp32_logits.npy \
  --end-samples /path/to/end_samples.npy \
  --sample-rate 48000
```
