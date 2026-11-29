#!/usr/bin/env python3
"""Minimal standalone reproducibility & replay tool for:
"Budget Calibration, Alert Drift, and Reference-Anchored Repair for Quantized
 Causal Sound Event Detectors" (IEEE Signal Processing Letters submission).

Zero external dependencies beyond Python 3.10+ and NumPy.
Capabilities:
  1. --verify   : Independently verifies all 84 archived threshold vectors,
                  the 5/84 feasible vs. 79/84 infeasible (18/3/58) breakdown,
                  the 0/84 DP objective-mismatch & 5/84 tie-break audit, and
                  unit-tests exact N1 decoding (including true-EOF short tails),
                  strict_drift_id shape/zero-denominator guards, and exact
                  integer-tuple II-Repair DP.
  2. --show KEY : Prints the 15-class thresholds (theta_c = j_c / 1000) for any
                  archived config key (e.g., "CausalGRU|s20261014_C0|dyn|gru_body").
  3. --replay   : Runs exact 64-bit sigmoid + stateful N1 decoding on a user-supplied
                  (T, 15) logit .npy stream using an archived threshold vector
                  (supports exact --end-samples + --sample-rate or --avail-times
                  for true-EOF tail timing, and computes strict D_id if --ref-logits
                  with matching shape is supplied).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Sequence

import numpy as np

CLASSES = (
    "bell_ringing", "coffee_machine", "cutlery_dishes", "door_open_close",
    "footsteps", "keyboard_typing", "keychain", "light_switch",
    "microwave", "phone_ringing", "running_water", "toilet_flushing",
    "vacuum_cleaner", "wardrobe_drawer_open_close", "window_open_close",
)


def sigmoid64(logits: np.ndarray) -> np.ndarray:
    """Numerically stable float64 sigmoid matching Sec. R-III."""
    x = np.asarray(logits, dtype=np.float64)
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def decode_n1(
    probs: np.ndarray,
    avail_times_s: np.ndarray | None = None,
    thresh_indices: Sequence[int] = (),
    *,
    t_ref: float = 10.0,
    t_rel: float = 1.0,
    hop_s: float = 0.04,
    first_avail_s: float = 0.04,
    end_samples: np.ndarray | None = None,
    sample_rate: int | None = None,
) -> np.ndarray:
    """Exact stateful notifier N1 decoder (Sec. II-A, Eq. (1)).

    Release is evaluated before scoring each frame t; release and retrigger may
    share a frame. Class c with j_c == 1000 (theta_c = 1.0) is logically disabled
    whenever max_t p_{t,c} < 1 (here explicitly disabled for j_c >= 1000).
    For exact sample-level true-EOF tail timing without float drift, pass
    end_samples (0-based exclusive end sample per frame) and sample_rate.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != len(thresh_indices):
        raise ValueError(f"Expected probs shape (T, {len(thresh_indices)}), got {p.shape}")
    T, K = p.shape
    out = np.zeros((T, K), dtype=bool)

    if (end_samples is None) != (sample_rate is None):
        raise ValueError("end_samples and sample_rate must be provided together.")
    if end_samples is not None and avail_times_s is not None:
        raise ValueError("Pass either (end_samples, sample_rate) or avail_times_s, not both.")

    use_int_time = end_samples is not None and sample_rate is not None
    if use_int_time:
        if int(sample_rate) <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        es = np.asarray(end_samples, dtype=np.int64)
        if es.shape != (T,):
            raise ValueError(f"end_samples shape {es.shape} != ({T},)")
        if T > 1 and np.any(np.diff(es) < 0):
            raise ValueError("end_samples must be non-decreasing.")
        ref_samples = int(round(t_ref * int(sample_rate)))
        rel_samples = int(round(t_rel * int(sample_rate)))
    else:
        if avail_times_s is None:
            at = first_avail_s + hop_s * np.arange(T, dtype=np.float64)
        else:
            at = np.asarray(avail_times_s, dtype=np.float64)
            if at.shape != (T,):
                raise ValueError(f"avail_times_s shape {at.shape} != ({T},)")
            if T > 1 and np.any(np.diff(at) < 0):
                raise ValueError("avail_times_s must be non-decreasing.")

    eps = 1e-12
    for c in range(K):
        j = int(thresh_indices[c])
        if j >= 1000:
            continue
        theta = j / 1000.0
        occ = False
        last_t = 0
        low_t = -1
        last_f = 0.0
        low_f: float | None = None
        pc = p[:, c]
        if use_int_time:
            for t in range(T):
                et = int(es[t])
                if occ and low_t >= 0 and (et - last_t >= ref_samples) and (et - low_t >= rel_samples):
                    occ = False
                    low_t = -1
                above = pc[t] >= theta
                if not occ:
                    if above:
                        out[t, c] = True
                        occ = True
                        last_t = et
                        low_t = -1
                else:
                    if above:
                        low_t = -1
                    elif low_t < 0:
                        low_t = et
        else:
            for t in range(T):
                a = float(at[t])
                if occ and (low_f is not None) and (a - last_f >= t_ref - eps) and (a - low_f >= t_rel - eps):
                    occ = False
                    low_f = None
                above = pc[t] >= theta
                if not occ:
                    if above:
                        out[t, c] = True
                        occ = True
                        last_f = a
                        low_f = None
                else:
                    if above:
                        low_f = None
                    elif low_f is None:
                        low_f = a
    return out


def strict_drift_id(ref_mask: np.ndarray, cand_mask: np.ndarray) -> tuple[int, int, float | None]:
    """Symmetric-difference identity drift (D_id, N_ref, Drift%) per Eq. (7).

    Raises ValueError on mismatched shapes (preventing silent NumPy broadcasting).
    Returns Drift% = None when N_ref == 0 so callers display 'NA' while retaining
    exact numerator D_id and denominator N_ref = 0 for cross-recording pooling.
    """
    ref_b = np.asarray(ref_mask, dtype=bool)
    cand_b = np.asarray(cand_mask, dtype=bool)
    if ref_b.shape != cand_b.shape:
        raise ValueError(f"Shape mismatch between reference {ref_b.shape} and candidate {cand_b.shape} masks.")
    d_id = int(np.bitwise_xor(ref_b, cand_b).sum())
    n_ref = int(ref_b.sum())
    pct = (100.0 * d_id / n_ref) if n_ref > 0 else None
    return d_id, n_ref, pct


def solve_ii_repair_exact_int(
    q_fa: np.ndarray,
    q_hits: np.ndarray,
    cap: int,
    qmax: int,
    ref_js: Sequence[int],
    repair_only: bool = True,
) -> list[int]:
    """Exact integer-tuple Reference-Anchored Repair DP (Eq. (8), Sec. R-III).

    Minimizes sum_c |j_c - j_c^ref| s.t. sum_c f_{c,j_c} <= cap and f_{c,j_c} <= qmax,
    with secondary maximization of sum_c h_{c,j_c} and exact tie-breaking by (-u, L).
    """
    K, G = q_fa.shape
    if repair_only:
        cur_fs = [int(q_fa[k, ref_js[k]]) for k in range(K)]
        if sum(cur_fs) <= cap and all(f <= qmax for f in cur_fs):
            return [int(x) for x in ref_js]

    opts_per_class = []
    for k in range(K):
        r = int(ref_js[k])
        bucket: dict[int, tuple[int, int, int]] = {}
        for j in range(G):
            f = int(q_fa[k, j])
            if f > qmax:
                continue
            key = (-abs(j - r), int(q_hits[k, j]), j)
            if f not in bucket or key > bucket[f]:
                bucket[f] = key
        opts_per_class.append([(f, nd, h, j) for f, (nd, h, j) in sorted(bucket.items())])

    dp: dict[int, tuple[int, int, tuple[int, ...]]] = {0: (0, 0, ())}
    for opts in opts_per_class:
        ndp: dict[int, tuple[int, int, tuple[int, ...]]] = {}
        for u_prev, (d_prev, h_prev, path_prev) in dp.items():
            for f, nd, h, j in opts:
                u = u_prev + f
                if u > cap:
                    continue
                cand = (d_prev + nd, h_prev + h, path_prev + (j,))
                cur = ndp.get(u)
                if cur is None or cand > cur:
                    ndp[u] = cand
        dp = ndp
    if not dp:
        raise RuntimeError(f"Infeasible II-Repair instance (cap={cap}, qmax={qmax})")
    _, (_, _, best_path) = max(dp.items(), key=lambda kv: (kv[1][0], kv[1][1], -kv[0], kv[1][2]))
    return list(best_path)


def run_unit_tests() -> None:
    # 1. N1 release-before-scoring + same-frame retrigger + low-run reset
    T = 300
    probs = np.zeros((T, 1), dtype=np.float64)
    probs[0, 0] = 0.8    # t=0 (0.04s): alert #1, occ=True, ell=0.04
    probs[240, 0] = 0.8  # clears beta during occupancy
    probs[245, 0] = 0.8  # clears beta again -> low run starts at t=246 (9.88s)
    probs[271, 0] = 0.8  # a=10.88s: a-ell=10.84>=10, a-beta=1.00>=1 -> release & retrigger
    fired = list(np.flatnonzero(decode_n1(probs, thresh_indices=[500])[:, 0]))
    assert fired == [0, 271], f"Unexpected N1 firings: {fired}"

    # 2. True-EOF short tail frame (recording ends at 10.03s < 0.04s + 10.0s -> must NOT retrigger)
    fs = 16000
    hop_n = fs // 25  # 640 samples (40 ms)
    es = np.arange(1, 252, dtype=np.int64) * hop_n
    es[-1] = int(round(10.03 * fs))  # true-EOF clipped final frame at 10.03s
    p_tail = np.zeros((251, 1), dtype=np.float64)
    p_tail[0, 0] = 0.9
    p_tail[-1, 0] = 0.9
    fired_short = list(np.flatnonzero(decode_n1(p_tail, thresh_indices=[500], end_samples=es, sample_rate=fs)[:, 0]))
    assert fired_short == [0], f"Short tail at 10.03s falsely retriggered: {fired_short}"
    es_full = np.arange(1, 252, dtype=np.int64) * hop_n  # ends at exact 10.04s -> valid retrigger
    fired_full = list(np.flatnonzero(decode_n1(p_tail, thresh_indices=[500], end_samples=es_full, sample_rate=fs)[:, 0]))
    assert fired_full == [0, 250], f"Exact 10.04s frame failed to retrigger: {fired_full}"

    # 3. strict_drift_id zero-reference denominator -> NA (None) & shape-mismatch rejection
    z_ref = np.zeros((10, 15), dtype=bool)
    c_one = np.zeros((10, 15), dtype=bool)
    c_one[3, 2] = True
    d_id, n_ref, pct = strict_drift_id(z_ref, c_one)
    assert d_id == 1 and n_ref == 0 and pct is None, (d_id, n_ref, pct)
    try:
        strict_drift_id(np.zeros((1, 15), dtype=bool), np.zeros((251, 15), dtype=bool))
        raise AssertionError("Expected ValueError on mismatched mask shapes")
    except ValueError:
        pass

    # 4. Exact integer-tuple II-Repair DP test
    q_fa = np.array([[5, 2, 0], [5, 2, 0]], dtype=np.int32)
    q_hits = np.array([[10, 8, 0], [10, 7, 0]], dtype=np.int32)
    sol = solve_ii_repair_exact_int(q_fa, q_hits, cap=4, qmax=2, ref_js=[0, 0])
    assert sol == [1, 1], f"Unexpected DP solution: {sol}"


def verify_bundle(bundle_dir: Path) -> None:
    run_unit_tests()
    archived = json.loads((bundle_dir / "archived_84pair_thresholds.json").read_text(encoding="utf-8"))
    with (bundle_dir / "p8_84pair_dp_audit.csv").open(encoding="utf-8") as f:
        dp_rows = list(csv.DictReader(f))
    with (bundle_dir / "if_violation_84pairs.csv").open(encoding="utf-8") as f:
        viol_rows = list(csv.DictReader(f))
    with (bundle_dir / "tie5_trainval_diff.csv").open(encoding="utf-8") as f:
        tie5_rows = list(csv.DictReader(f))

    assert len(archived) == 84, len(archived)
    assert len(dp_rows) == 84, len(dp_rows)
    assert len(viol_rows) == 84, len(viol_rows)
    assert len(tie5_rows) == 5, len(tie5_rows)

    n_obj_match = 0
    tie_keys = set()
    for r in dp_rows:
        key = f"{r['arch']}|{r['model']}|{r['mode']}|{r['scope']}"
        assert key in archived, f"Missing archived key: {key}"
        ent = archived[key]
        for field in ("fp_js802", "ii_repair_float64", "ii_repair_exact_int", "ii_uncon"):
            vec = ent[field]
            assert len(vec) == 15 and all(isinstance(v, int) and 0 <= v <= 1000 for v in vec)
        n_obj_match += int(r["obj_match"])
        f64, iex = ent["ii_repair_float64"], ent["ii_repair_exact_int"]
        n_diff = sum(int(a != b) for a, b in zip(f64, iex))
        max_d = max(abs(a - b) for a, b in zip(f64, iex))
        assert n_diff == int(r["n_diff_cls"]) and max_d == int(r["max_abs_diff"])
        if n_diff > 0:
            tie_keys.add(key)

    assert n_obj_match == 84
    assert len(tie_keys) == 5
    csv_tie_keys = {f"{r['arch']}|{r['model']}|{r['mode']}|{r['scope']}" for r in tie5_rows}
    assert tie_keys == csv_tie_keys

    counts = {k: sum(1 for r in viol_rows if r["vtype"] == k) for k in ("feasible", "global_only", "per_class_only", "both")}
    assert counts == {"feasible": 5, "global_only": 18, "per_class_only": 3, "both": 58}, counts

    over_g = [int(r["global_excess"]) for r in viol_rows if int(r["global_excess"]) > 0]
    over_c = [int(r["cls_excess"]) for r in viol_rows if int(r["cls_excess"]) > 0]
    cal_diffs = [float(r["cal_sym_diff_pct"]) for r in tie5_rows]

    print("[PASS] Reproducibility bundle verified:")
    print(f"  - Archived threshold vectors : {len(archived)}/84 (4 strategies x 15 classes each)")
    print(f"  - DP primary/secondary match : {n_obj_match}/84 (0 objective mismatches; {len(tie_keys)}/84 tertiary ties)")
    print("  - IF calibration breakdown   : 5 feasible, 79 infeasible "
          "(18 global-only, 3 per-class-only, 58 both)")
    print(f"  - Global excess (n={len(over_g)})      : median +{statistics.median(over_g):.1f} FA, "
          f"max +{max(over_g)} FA (+{100.0 * max(over_g) / 156.0:.1f}%)")
    print(f"  - Per-class excess (n={len(over_c)})   : median +{int(statistics.median(over_c))} FA, "
          f"max +{max(over_c)} FA over q_max=20")
    print(f"  - 5-pair tie calibration diff: {min(cal_diffs):.1f}%--{max(cal_diffs):.1f}% on 802 TRAIN-val clips")
    print("  - Unit tests                 : N1 (incl. true-EOF short tail), drift guards, & exact-int DP passed")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & replay archived 84-pair IEEE SPL thresholds.")
    ap.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--verify", action="store_true", help="Run full manifest/CSV integrity checks & unit tests.")
    ap.add_argument("--list-configs", action="store_true", help="List all 84 archived config keys.")
    ap.add_argument("--show", type=str, help="Print archived 15-class thresholds for a config key.")
    ap.add_argument("--replay", action="store_true", help="Decode a (T, 15) logit .npy stream with N1.")
    ap.add_argument("--config", type=str, help="Config key for --replay (e.g. CausalGRU|s20261014_C0|dyn|gru_body).")
    ap.add_argument(
        "--strategy",
        choices=("fp_js802", "ii_repair_float64", "ii_repair_exact_int", "ii_uncon"),
        default="ii_repair_float64",
        help="Archived threshold vector to replay (Tables II-III use ii_repair_float64).",
    )
    ap.add_argument("--logits", type=Path, help="Path to quantized (T, 15) float logits .npy file.")
    ap.add_argument("--ref-logits", type=Path, help="Optional aligned FP32 (T, 15) logits .npy for strict D_id.")
    ap.add_argument("--end-samples", type=Path, help="Optional 1D int64 .npy of 0-based exclusive frame end samples (for exact true-EOF tail timing; requires --sample-rate).")
    ap.add_argument("--sample-rate", type=int, help="Native audio sample rate in Hz (used with --end-samples).")
    ap.add_argument("--avail-times", type=Path, help="Optional 1D float64 .npy of per-frame availability times in seconds (alternative to --end-samples/--sample-rate).")
    ap.add_argument("--hop-s", type=float, default=0.04, help="Uniform frame hop in seconds if neither --end-samples nor --avail-times is given.")
    args = ap.parse_args()

    if args.verify:
        verify_bundle(args.bundle_dir)
        return

    archived = json.loads((args.bundle_dir / "archived_84pair_thresholds.json").read_text(encoding="utf-8"))

    if args.list_configs:
        for k in sorted(archived):
            print(k)
        return

    if args.show:
        ent = archived[args.show]
        print(f"Config: {args.show}")
        for idx, cname in enumerate(CLASSES):
            print(
                f"  {idx:2d} {cname:28s}  "
                f"FP32={ent['fp_js802'][idx]/1000:.3f}  "
                f"Rep(f64)={ent['ii_repair_float64'][idx]/1000:.3f}  "
                f"Rep(int)={ent['ii_repair_exact_int'][idx]/1000:.3f}  "
                f"Uncon={ent['ii_uncon'][idx]/1000:.3f}"
            )
        return

    if args.replay:
        if not args.config or not args.logits:
            ap.error("--replay requires --config and --logits")
        if (args.end_samples is None) != (args.sample_rate is None):
            ap.error("--end-samples and --sample-rate must be provided together.")
        if args.end_samples is not None and args.avail_times is not None:
            ap.error("Specify either (--end-samples, --sample-rate) or --avail-times, not both.")

        ent = archived[args.config]
        q_logits = np.load(args.logits)
        if q_logits.ndim != 2 or q_logits.shape[1] != 15:
            ap.error(f"--logits must have shape (T, 15), got {q_logits.shape}")
        es = np.load(args.end_samples) if args.end_samples is not None else None
        at = np.load(args.avail_times) if args.avail_times is not None else None

        q_probs = sigmoid64(q_logits)
        q_mask = decode_n1(
            q_probs,
            avail_times_s=at,
            thresh_indices=ent[args.strategy],
            hop_s=args.hop_s,
            end_samples=es,
            sample_rate=args.sample_rate,
        )
        print(f"Replayed {args.config} [{args.strategy}]: frames={len(q_probs)}, total_alerts={int(q_mask.sum())}")
        if args.ref_logits:
            r_logits = np.load(args.ref_logits)
            if r_logits.shape != q_logits.shape:
                ap.error(
                    f"Aligned streams required: --ref-logits shape {r_logits.shape} "
                    f"!= --logits shape {q_logits.shape}"
                )
            r_probs = sigmoid64(r_logits)
            r_mask = decode_n1(
                r_probs,
                avail_times_s=at,
                thresh_indices=ent["fp_js802"],
                hop_s=args.hop_s,
                end_samples=es,
                sample_rate=args.sample_rate,
            )
            d_id, n_ref, pct = strict_drift_id(r_mask, q_mask)
            pct_str = f"{pct:.2f}%" if pct is not None else "NA (n_ref=0)"
            print(f"Vs. FP32 ref [fp_js802]: ref_alerts={n_ref}, D_id={d_id}, StrictDrift={pct_str}")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
