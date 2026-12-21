#!/usr/bin/env python3
"""Strictly TRAIN-val (802 clips, ZERO DEV/TEST access) verification & ablation suite
addressing every scientific finding from the adversarial Codex review:
  1. Exact N1 boundary unit tests (exact T_ref=10.0, T_rel=1.0, IEEE-754 16.08-6.08,
     same-frame release+retrigger, j=1000, EOF tail, pre-scoring state).
  2. Experiment A: direct R^2_pred, LOMO (18-fold) & LOSO (23-fold) OOF regression of
     Idle Flip Pressure -> Excl.+-1 drift, exact single-pair vs scope-mean ranges.
  3. Experiment B1 Clean Audit: unified DP-P (2q) policy including Fixed 0.75B/0.65B/0.55B
     AND safe-endpoint (lambda down to 0.0, C down to 0) CRC-inspired screening &
     Split-Holdout UCB95 with explicit screening-success & fallback tracking.
  4. Experiment B2 Ablations: Logit-L1 & Sens-Logit-L1 with endpoint penalty pen in {0, 10}
     and density window bw in {0.25, 0.50, 1.00}, plus paired fold W/T/L & LOMO sensitivity.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as COM

import numpy as np

ROOT = COM.ROOT
OUT = COM.OUT / "codex_review_ablations"
OUT.mkdir(parents=True, exist_ok=True)
EXP_V2 = ROOT / "experiments/spl_upgrade_v2"

BUDGETS = (10, 15, 20, 30, 45, 60)
SAFE_LAMBDAS = tuple(round(1.0 - 0.05 * i, 2) for i in range(21))  # 1.00 down to 0.00!

GRU_SCOPES = (("dyn", "gru_body"), ("dyn", "full"), ("s64_pct", "gru_body"), ("s64_pct", "full"))
CRNN_SCOPES = (("dyn_step", "gru_only"), ("dyn_step", "full"), ("s64_pct", "no_head"), ("s64_pct", "full"))


# ==============================================================================
# PART 1: EXACT N1 BOUNDARY UNIT TESTS
# ==============================================================================
def run_n1_boundary_unit_tests() -> dict:
    COM.get_n1_clib()
    results = {}

    def py_n1_exact(scores_1d, t_avail, j_thr, t_ref=10.0, t_rel=1.0, eps=0.0):
        occ = 0
        ell = -1e9
        has_beta = 0
        beta = 0.0
        alerts = np.zeros(len(scores_1d), dtype=np.uint8)
        states = np.zeros(len(scores_1d), dtype=np.uint8)
        if j_thr >= 1000:
            return alerts, states
        th = j_thr / 1000.0
        for t in range(len(scores_1d)):
            at = float(t_avail[t])
            if occ and has_beta and (at - ell) >= (t_ref - eps) and (at - beta) >= (t_rel - eps):
                occ = 0
                has_beta = 0
            p = float(scores_1d[t])
            if not occ:
                states[t] = 0
                if p >= th:
                    alerts[t] = 1
                    occ = 1
                    ell = at
                    has_beta = 0
            else:
                states[t] = 2 if (at - ell) >= 9.0 else 1
                if p >= th:
                    has_beta = 0
                elif not has_beta:
                    has_beta = 1
                    beta = at
        return alerts, states

    # Test A: exact 10.0 s boundary (1.00 -> 11.00) + same-frame release & retrigger
    t_a = np.arange(1, 351, dtype=np.float64) * 0.04
    p_a = np.full((len(t_a), 15), 0.1, dtype=np.float64)
    p_a[24, 0] = 0.8   # at = 25*0.04 = 1.00 s -> alert, ell=1.00
    p_a[274, 0] = 0.8  # at = 275*0.04 = 11.00 s -> exact 11.00 - 1.00 == 10.00 -> release & same-frame retrigger
    js_a = [500] + [1000] * 14
    m_c_a, s_c_a = COM.decode_n1_states_fast(p_a, {"t_avail": t_a}, js_a)
    m_p_a, s_p_a = py_n1_exact(p_a[:, 0], t_a, 500, eps=0.0)
    assert np.array_equal(m_c_a[:, 0], m_p_a)
    assert np.array_equal((s_c_a[:, 0] > 0), (s_p_a > 0))
    assert np.array_equal(s_c_a[:, 0], s_p_a)
    assert m_c_a[274, 0] == 1
    results["exact_10s_same_frame_retrigger"] = dict(
        raw_diff=float(t_a[274] - t_a[24]),
        c_alerts=int(m_c_a[:, 0].sum()),
        py_alerts=int(m_p_a.sum()),
        mask_equal=True,
        binary_occ_equal=True,
        state_code_3val_equal=True,
        retrigger_at_11s=True,
    )

    # Test B/C/D/E on regular 0.04..18.00 s frames PLUS a true <40ms partial EOF tail frame 18.017 s
    t_reg = np.arange(1, 451, dtype=np.float64) * 0.04   # t_reg[i] = (i+1)*0.04; t_reg[449] = 18.00
    t_b = np.append(t_reg, 18.017)                       # t_b[450] = 18.017 (dt = 17 ms < 40 ms)
    p_b = np.full((len(t_b), 15), 0.1, dtype=np.float64)
    # Channel 0 (Test B): strict <10.0 s IEEE-754 ULP boundary: 410*0.04 - 160*0.04 = 9.999999999999998
    p_b[159, 0] = 0.8  # 160*0.04 = 6.40 s -> alert
    p_b[409, 0] = 0.8  # 410*0.04 = 16.40 s -> raw_diff = 9.999999999999998 < 10.0 (exact delays, eps=1e-12 retriggers!)
    # Channel 1 (Test C): strict <1.0 s release ULP boundary: 401*0.04 - 376*0.04 = 0.9999999999999982
    p_b[24:375, 1] = 0.8  # alert at 1.00 s, stays high until 375*0.04=15.00 s; drops low at idx 375 (376*0.04=15.04 s)
    p_b[400, 1] = 0.8     # idx 400 (401*0.04=16.04 s): 16.04 - 15.04 = 0.9999999999999982 < 1.0!
    # Channel 2 (Test D): j=1000 forced silence even at p=1.0
    p_b[:, 2] = 1.0
    # Channel 3 (Test E): partial EOF tail frame trigger at 18.017 s (after regular 18.00 s frame)
    p_b[-1, 3] = 0.9

    js_b = [500, 500, 1000, 500] + [1000] * 11
    m_c_b, s_c_b = COM.decode_n1_states_fast(p_b, {"t_avail": t_b}, js_b)

    m_p_b0, s_p_b0 = py_n1_exact(p_b[:, 0], t_b, 500, eps=0.0)
    m_p_be, _ = py_n1_exact(p_b[:, 0], t_b, 500, eps=1e-12)
    diff_10 = float(t_b[409] - t_b[159])
    assert diff_10 < 10.0 and abs(diff_10 - 10.0) < 1e-14
    assert m_c_b[409, 0] == 0 and m_p_b0[409] == 0 and m_p_be[409] == 1
    assert np.array_equal(m_c_b[:, 0], m_p_b0)
    assert np.array_equal((s_c_b[:, 0] > 0), (s_p_b0 > 0))
    assert np.array_equal(s_c_b[:, 0], s_p_b0)
    results["ieee754_sub10s_ulp_boundary"] = dict(
        raw_diff=diff_10,
        c_retrigger_at_16_40=False,
        py_exact_retrigger_at_16_40=False,
        py_eps1e12_retrigger_at_16_40=True,
        mask_equal=True,
        binary_occ_equal=True,
        state_code_3val_equal=True,
    )

    m_p_c0, s_p_c0 = py_n1_exact(p_b[:, 1], t_b, 500, eps=0.0)
    m_p_ce, _ = py_n1_exact(p_b[:, 1], t_b, 500, eps=1e-12)
    diff_1 = float(t_b[400] - t_b[375])
    assert diff_1 < 1.0 and abs(diff_1 - 1.0) < 1e-14
    assert m_c_b[400, 1] == 0 and m_p_c0[400] == 0 and m_p_ce[400] == 1
    assert np.array_equal(m_c_b[:, 1], m_p_c0)
    assert np.array_equal((s_c_b[:, 1] > 0), (s_p_c0 > 0))
    assert np.array_equal(s_c_b[:, 1], s_p_c0)
    results["ieee754_sub1s_release_ulp_boundary"] = dict(
        raw_diff=diff_1,
        c_retrigger_at_16_04=False,
        py_exact_retrigger_at_16_04=False,
        py_eps1e12_retrigger_at_16_04=True,
        mask_equal=True,
        binary_occ_equal=True,
        state_code_3val_equal=True,
    )

    assert int(m_c_b[:, 2].sum()) == 0 and int(s_c_b[:, 2].sum()) == 0
    results["j1000_forced_silence_at_p1"] = dict(c_alerts=0, all_states_zero=True, passed=True)

    m_p_e0, s_p_e0 = py_n1_exact(p_b[:, 3], t_b, 500, eps=0.0)
    assert m_c_b[-1, 3] == 1 and abs((t_b[-1] - t_b[-2]) - 0.017) < 1e-12
    assert np.array_equal(m_c_b[:, 3], m_p_e0) and np.array_equal(s_c_b[:, 3], s_p_e0)
    results["partial_eof_tail_trigger"] = dict(
        prev_frame_s=float(t_b[-2]),
        tail_frame_s=float(t_b[-1]),
        tail_dt_ms=round(1000.0 * float(t_b[-1] - t_b[-2]), 3),
        c_alert_tail=True,
        mask_equal=True,
        binary_occ_equal=True,
        state_code_3val_equal=True,
    )
    return results


# ==============================================================================
# PART 2: EXP A DIRECT R^2_PRED + LOMO/LOSO OOF REGRESSION + EXACT RANGES
# ==============================================================================
def run_exp_a_oof_audit() -> dict:
    with (COM.OUT / "exp_a_margin_drift/exp_a_per_pair.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (COM.OUT / "exp_a_margin_drift/exp_a_scope_summary.csv").open("r", encoding="utf-8") as f:
        srows = list(csv.DictReader(f))

    def r2_pred(y, yhat):
        y = np.asarray(y, float)
        yhat = np.asarray(yhat, float)
        return float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2))

    def r2_pearson(y, yhat):
        c = float(np.corrcoef(y, yhat)[0, 1])
        return c * c

    emp = np.array([float(r["emp_flips"]) for r in rows])
    m1 = np.array([float(r["pred_m1_iso"]) for r in rows])
    m3 = np.array([float(r["pred_m3_local"]) for r in rows])
    m4 = np.array([float(r["pred_m4_dens"]) for r in rows])
    idle_p = np.array([100.0 * float(r["pred_m3_idle"]) / max(float(r["N_FF"]), 1.0) for r in rows])
    excl1 = np.array([float(r["excl1_pct"]) for r in rows])
    strict = np.array([float(r["strict_pct"]) for r in rows])

    # LOMO (18 models) and LOSO (23 scopes) OOF linear calibration: idle_p -> excl1
    models = sorted({r["model"] for r in rows})
    scopes = sorted({(r["arch"], r["mode"], r["scope"]) for r in rows})

    oof_lomo = np.zeros(len(rows))
    for m in models:
        te = np.array([r["model"] == m for r in rows])
        tr = ~te
        coef = np.polyfit(idle_p[tr], excl1[tr], 1)
        oof_lomo[te] = coef[0] * idle_p[te] + coef[1]

    oof_loso = np.zeros(len(rows))
    for sc in scopes:
        te = np.array([(r["arch"], r["mode"], r["scope"]) == sc for r in rows])
        tr = ~te
        coef = np.polyfit(idle_p[tr], excl1[tr], 1)
        oof_loso[te] = coef[0] * idle_p[te] + coef[1]

    # Also log-linear OOF for Strict drift
    log_x = np.log(np.maximum(idle_p, 1e-3))
    log_s = np.log(np.maximum(strict, 1e-3))
    oof_lomo_s = np.zeros(len(rows))
    for m in models:
        te = np.array([r["model"] == m for r in rows])
        tr = ~te
        coef = np.polyfit(log_x[tr], log_s[tr], 1)
        oof_lomo_s[te] = np.exp(coef[0] * log_x[te] + coef[1])

    def spearman_avg_rank(x, y):
        def avg_ranks(v):
            v = np.asarray(v, float)
            order = np.argsort(v, kind="mergesort")
            ranks = np.empty(len(v), dtype=float)
            sv = v[order]
            i = 0
            while i < len(v):
                j = i + 1
                while j < len(v) and sv[j] == sv[i]:
                    j += 1
                avg_r = 0.5 * (i + j - 1) + 1.0
                ranks[order[i:j]] = avg_r
                i = j
            return ranks
        return float(np.corrcoef(avg_ranks(x), avg_ranks(y))[0, 1])

    occ_emp_arr = np.array([float(r["occ_flip_share_emp"]) for r in rows])
    occ_m3_arr = np.array([float(r["occ_flip_share_m3"]) for r in rows])

    het_pair = [float(r["hetero_ratio"]) for r in rows]
    c_pair = [float(r["shrink_c"]) for r in rows]
    occ_pair = [float(r["occ_flip_share_emp"]) for r in rows]
    het_crnn_sc = [float(r["hetero_ratio"]) for r in srows if r["arch"] == "CausalCRNN"]
    het_gru_sc = [float(r["hetero_ratio"]) for r in srows if r["arch"] == "CausalGRU"]
    c_sc = [float(r["shrink_c"]) for r in srows]
    occ_sc = [float(r["occ_share_emp"]) for r in srows]

    return dict(
        n_pairs=len(rows),
        spearman_avg_rank=dict(
            M3_flips=round(spearman_avg_rank(emp, m3), 4),
            M4_flips=round(spearman_avg_rank(emp, m4), 4),
            idle_pressure_to_excl1=round(spearman_avg_rank(excl1, idle_p), 4),
            occ_share_emp_vs_m3=round(spearman_avg_rank(occ_emp_arr, occ_m3_arr), 4),
        ),
        frame_flips=dict(
            M1=dict(r2_pearson=round(r2_pearson(emp, m1), 4), R2_pred=round(r2_pred(emp, m1), 4),
                    med_ape_pct=round(float(np.median(100 * np.abs(m1 - emp) / emp)), 2),
                    over_count=int(np.sum(m1 > emp))),
            M3=dict(r2_pearson=round(r2_pearson(emp, m3), 4), R2_pred=round(r2_pred(emp, m3), 4),
                    med_ape_pct=round(float(np.median(100 * np.abs(m3 - emp) / emp)), 2),
                    over_count=int(np.sum(m3 > emp))),
            M4=dict(r2_pearson=round(r2_pearson(emp, m4), 4), R2_pred=round(r2_pred(emp, m4), 4),
                    med_ape_pct=round(float(np.median(100 * np.abs(m4 - emp) / emp)), 2),
                    over_count=int(np.sum(m4 > emp))),
        ),
        idle_pressure_to_excl1=dict(
            raw_r2_pearson=round(r2_pearson(excl1, idle_p), 4),
            raw_R2_pred_identity=round(r2_pred(excl1, idle_p), 4),
            lomo_18fold_R2_pred=round(r2_pred(excl1, oof_lomo), 4),
            lomo_18fold_mae_pp=round(float(np.mean(np.abs(oof_lomo - excl1))), 2),
            lomo_18fold_med_ae_pp=round(float(np.median(np.abs(oof_lomo - excl1))), 2),
            loso_23fold_R2_pred=round(r2_pred(excl1, oof_loso), 4),
            loso_23fold_mae_pp=round(float(np.mean(np.abs(oof_loso - excl1))), 2),
            loso_23fold_med_ae_pp=round(float(np.median(np.abs(oof_loso - excl1))), 2),
        ),
        idle_pressure_to_strict_loglin_lomo=dict(
            R2_pred=round(r2_pred(strict, oof_lomo_s), 4),
            mae_pp=round(float(np.mean(np.abs(oof_lomo_s - strict))), 2),
        ),
        exact_ranges=dict(
            emp_flips_min=int(np.min(emp)), emp_flips_max=int(np.max(emp)),
            emp_flips_span_x=round(float(np.max(emp) / np.min(emp)), 1),
            het_crnn_scope_mean=[round(min(het_crnn_sc), 2), round(max(het_crnn_sc), 2)],
            het_gru_scope_mean=[round(min(het_gru_sc), 2), round(max(het_gru_sc), 2)],
            het_single_pair=[round(min(het_pair), 3), round(max(het_pair), 3)],
            het_single_pair_gt1=int(sum(x > 1.0 for x in het_pair)),
            shrink_c_scope_mean=[round(min(c_sc), 3), round(max(c_sc), 3)],
            shrink_c_single_pair=[round(min(c_pair), 4), round(max(c_pair), 4)],
            occ_scope_mean=[round(min(occ_sc), 1), round(max(occ_sc), 1)],
            occ_single_pair=[round(min(occ_pair), 2), round(max(occ_pair), 2)],
        ),
    )


# ==============================================================================
# WORKER INIT FOR PARTS 3 & 4
# ==============================================================================
_W = {}


def _init_worker():
    COM.install_guard()
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    E = COM.load_module("experiments/E5_DEADLINE_DISTILL_20261021/eval_common.py", "_ev")
    C = COM.load_module("artifacts/spl_rebuttal_20261118/full_net_quant/common.py", "_fnq_common")
    _, _, recs, _ = E.load_base()
    off_all = C.rec_offsets(recs)
    idx_a = [i for i, r in enumerate(recs) if r["half"] == "A"]
    idx_b = [i for i, r in enumerate(recs) if r["half"] == "B"]
    pk_a = C.pack_subset(recs, idx_a, off_all)
    pk_b = C.pack_subset(recs, idx_b, off_all)
    grp_a, grp_b = defaultdict(list), defaultdict(list)
    for i in idx_a:
        grp_a[recs[i]["source_group"]].append(i)
    for i in idx_b:
        grp_b[recs[i]["source_group"]].append(i)
    grp_a = {k: sorted(v) for k, v in sorted(grp_a.items())}
    grp_b = {k: sorted(v) for k, v in sorted(grp_b.items())}

    split_plans = {}
    for hname, cal_pk, cal_grp in (("A", pk_a, grp_a), ("B", pk_b, grp_b)):
        g_ord = sorted(cal_grp.keys(), key=lambda g: (-len(cal_grp[g]), g))
        folds_5 = []
        for v in range(5):
            vg = set(g_ord[v::5])
            tr_i = [i for g in g_ord if g not in vg for i in cal_grp[g]]
            va_i = [i for g in g_ord if g in vg for i in cal_grp[g]]
            folds_5.append((C.pack_subset(recs, tr_i, off_all), C.pack_subset(recs, va_i, off_all)))
        # 70/30 balanced holdout
        hold_set = {g for i, g in enumerate(g_ord) if (i % 10) in (1, 5, 8)}
        fg = {g: cal_grp[g] for g in g_ord if g not in hold_set}
        hg = {g: cal_grp[g] for g in g_ord if g in hold_set}
        fit_i = [i for g in fg for i in fg[g]]
        hold_i = [i for g in hg for i in hg[g]]
        split_plans[hname] = dict(
            folds_5=folds_5,
            fit_pk=C.pack_subset(recs, fit_i, off_all),
            hold_pk=C.pack_subset(recs, hold_i, off_all),
            hold_grp=hg,
        )
    COM.get_n1_clib()
    _W.update(C=C, recs=recs, off_all=off_all, pk_a=pk_a, pk_b=pk_b, grp_a=grp_a, grp_b=grp_b, split_plans=split_plans)


def dp_solve_safe(curves, cap: int) -> list[int]:
    """Allow cap down to 0 (safe all-silence endpoint when cap==0; qmax=max(1, 2*(cap//15)) for 1<=cap<15)."""
    if cap <= 0:
        return [1000] * 15
    qmax = 2 * (cap // 15) if cap >= 15 else 1
    return COM.dp_solve_curves(curves, cap, qmax)


def eval_subset(scores, ev_pk, recs, off_all, js, C):
    cc = np.zeros((15, 6), np.int64)
    for idx in ev_pk["indices"]:
        a, b = int(off_all[idx]), int(off_all[idx + 1])
        m, _ = COM.decode_n1_states_fast(scores[a:b], recs[idx], js)
        cc += C.per_class_counts(recs[idx], m)
    hrs = float(ev_pk["hours"])
    fa = int(cc[:, 1].sum())
    h1 = int(cc[:, 5].sum())
    cov = sum(1 for j in js if j < 1000) / 15.0
    return dict(hits1=h1, fa=fa, fah=fa / hrs, hrs=hrs, cov=cov)


def eval_groups(scores, recs, off_all, grp_map, js, C):
    fa_l, hr_l = [], []
    for g, idxs in grp_map.items():
        g_fa = 0
        g_hr = 0.0
        for idx in idxs:
            a, b = int(off_all[idx]), int(off_all[idx + 1])
            m, _ = COM.decode_n1_states_fast(scores[a:b], recs[idx], js)
            cc = C.per_class_counts(recs[idx], m)
            g_fa += int(cc[:, 1].sum())
            g_hr += float(recs[idx].get("duration_s", recs[idx]["t_avail"][-1])) / 3600.0
        fa_l.append(float(g_fa))
        hr_l.append(max(g_hr, 1e-9))
    return fa_l, hr_l


# ==============================================================================
# PART 3: B1 CLEAN SAFE-ENDPOINT + UNIFIED FIXED DISCOUNTS
# ==============================================================================
def _b1_clean_one(task: tuple[str, str]) -> list[dict]:
    arch, model = task
    C, recs, off_all = _W["C"], _W["recs"], _W["off_all"]
    pk_a, pk_b, sp = _W["pk_a"], _W["pk_b"], _W["split_plans"]

    if arch == "CausalGRU":
        fp_logits = np.load(ROOT / f"artifacts/spl_enhancement_20261114/models/{model}/FP32/logits.npy")
    else:
        fp_logits = np.load(COM.CACHE_CRNN_FP32 / f"{model}_fp32.npy")
    fp_scores = COM.sigmoid64(fp_logits)

    cur_full = {
        "A": C.build_curves_n1(C.gather_subset_scores(fp_scores, pk_a), pk_a),
        "B": C.build_curves_n1(C.gather_subset_scores(fp_scores, pk_b), pk_b),
    }
    cur_cv5 = {
        h: [C.build_curves_n1(C.gather_subset_scores(fp_scores, tr_pk), tr_pk) for tr_pk, _ in sp[h]["folds_5"]]
        for h in ("A", "B")
    }
    cur_fit = {
        h: C.build_curves_n1(C.gather_subset_scores(fp_scores, sp[h]["fit_pk"]), sp[h]["fit_pk"])
        for h in ("A", "B")
    }

    rows = []
    for dname, cal_h, cal_pk, ev_pk in (("A->B", "A", pk_a, pk_b), ("B->A", "B", pk_b, pk_a)):
        H_cal = float(cal_pk["hours"])
        H_fit = float(sp[cal_h]["fit_pk"]["hours"])
        hold_grp = sp[cal_h]["hold_grp"]
        ng = len(hold_grp)
        t_hold = 1.724718 if ng == 21 else 1.729133  # df = ng - 1 (19 or 20)

        for B in BUDGETS:
            # Unified safe DP-P (2q) policy (allowing cap < 15 with qmax=1, cap=0 silence)
            cap_nom = int(math.floor(B * H_cal))
            # Nominal & Fixed discounts under EXACT SAME unified policy
            for mname, fac in (("Nominal", 1.00), ("Fixed_0.75B", 0.75), ("Fixed_0.65B", 0.65), ("Fixed_0.55B", 0.55)):
                cap_d = int(math.floor(fac * B * H_cal))
                js = dp_solve_safe(cur_full[cal_h], cap_d)
                ev = eval_subset(fp_scores, ev_pk, recs, off_all, js, C)
                rows.append(dict(
                    arch=arch, model=model, dir=dname, B=B, method=mname,
                    screen_passed=1, fallback=0, actual_B_fit=round(cap_d / H_cal, 3),
                    hits1=ev["hits1"], fa=ev["fa"], fah=round(ev["fah"], 4),
                    over=int(ev["fah"] > B), cov=round(100.0 * ev["cov"], 2), hrs=ev["hrs"],
                ))

            # GCV-UCB90 / GCV-UCB95 under EXACT SAME unified policy
            fold_ratios = []
            for v, (tr_pk, va_pk) in enumerate(sp[cal_h]["folds_5"]):
                tr_cap = int(math.floor(B * float(tr_pk["hours"])))
                tr_js = dp_solve_safe(cur_cv5[cal_h][v], tr_cap)
                va_ev = eval_subset(fp_scores, va_pk, recs, off_all, tr_js, C)
                fold_ratios.append(va_ev["fah"] / B)
            r_mean = float(np.mean(fold_ratios))
            r_sd = float(np.std(fold_ratios, ddof=1))
            for mname, tval in (("GCV-UCB90", 1.533206), ("GCV-UCB95", 2.131847)):
                m_fac = max(1.0, r_mean + tval * r_sd / math.sqrt(5.0))
                cap_u = min(cap_nom, int(math.floor((B / m_fac) * H_cal)))
                js = dp_solve_safe(cur_full[cal_h], cap_u)
                ev = eval_subset(fp_scores, ev_pk, recs, off_all, js, C)
                rows.append(dict(
                    arch=arch, model=model, dir=dname, B=B, method=mname,
                    screen_passed=1, fallback=0, actual_B_fit=round(cap_u / H_cal, 3),
                    hits1=ev["hits1"], fa=ev["fa"], fah=round(ev["fah"], 4),
                    over=int(ev["fah"] > B), cov=round(100.0 * ev["cov"], 2), hrs=ev["hrs"],
                ))

            # Safe-endpoint (lambda 1.00 -> 0.00, C down to 0) CRC-inspired screening & Holdout UCB95 (70/30)
            chosen_crc3 = chosen_hucb = None
            for lam in SAFE_LAMBDAS:
                fit_cap = int(math.floor(lam * B * H_fit))
                js_c = dp_solve_safe(cur_fit[cal_h], fit_cap)
                fa_l, hr_l = eval_groups(fp_scores, recs, off_all, hold_grp, js_c, C)
                H_hold = sum(hr_l)
                mean_hr = H_hold / ng
                # CRC-inspired clipped group risk (3B ceiling) with safe zero endpoint
                clip3 = [min(fa / hr, 3.0 * B) for fa, hr in zip(fa_l, hr_l)]
                crc3_risk = (sum(hr * r for hr, r in zip(hr_l, clip3)) + mean_hr * 3.0 * B) / (H_hold + mean_hr)
                if chosen_crc3 is None and crc3_risk <= B:
                    chosen_crc3 = (lam, fit_cap, js_c, 1)
                # Holdout empirical UCB95 on group FA/h
                g_rates = np.array([fa / hr for fa, hr in zip(fa_l, hr_l)], float)
                w = np.array(hr_l, float) / H_hold
                mu_h = float(np.sum(w * g_rates))
                sd_h = float(math.sqrt(max(np.sum(w * (g_rates - mu_h) ** 2), 0.0) * ng / max(ng - 1, 1)))
                ucb_h = mu_h + t_hold * sd_h / math.sqrt(ng)
                if chosen_hucb is None and ucb_h <= B:
                    chosen_hucb = (lam, fit_cap, js_c, 1)
                if chosen_crc3 is not None and chosen_hucb is not None:
                    break

            for mname, ch, do_refit in (
                ("SafeCRC-3B_70_30", chosen_crc3, False),
                ("SafeHoldout-UCB95_70_30", chosen_hucb, False),
                ("SafeHoldout-UCB95-Refit_70_30", chosen_hucb, True),
            ):
                if ch is None:
                    lam_s, fit_cap_s, js_s, passed = 0.0, 0, [1000] * 15, 0
                else:
                    lam_s, fit_cap_s, js_s, passed = ch
                if do_refit:
                    ref_cap = int(math.floor(lam_s * B * H_cal))
                    js_eval = dp_solve_safe(cur_full[cal_h], ref_cap)
                    act_b = ref_cap / H_cal
                else:
                    js_eval = js_s
                    act_b = fit_cap_s / H_fit
                ev = eval_subset(fp_scores, ev_pk, recs, off_all, js_eval, C)
                rows.append(dict(
                    arch=arch, model=model, dir=dname, B=B, method=mname,
                    screen_passed=passed, fallback=int(passed == 0),
                    actual_B_fit=round(act_b, 3),
                    hits1=ev["hits1"], fa=ev["fa"], fah=round(ev["fah"], 4),
                    over=int(ev["fah"] > B), cov=round(100.0 * ev["cov"], 2), hrs=ev["hrs"],
                ))
    return rows


# ==============================================================================
# PART 4: B2 ENDPOINT-PENALTY & DENSITY-WINDOW ABLATIONS + PAIRED W/T/L
# ==============================================================================
def compute_idle_mask(scores, recs, off_all, cal_pk, js):
    out = []
    for idx in cal_pk["indices"]:
        a, b = int(off_all[idx]), int(off_all[idx + 1])
        _, st = COM.decode_n1_states_fast(scores[a:b], recs[idx], js)
        out.append(st == 0)
    return np.vstack(out)


def build_ablation_costs(ref_js, fp_cal_z, fp_cal_idle):
    j_grid = np.arange(1001, dtype=np.float64)
    p_grid = np.clip(j_grid / 1000.0, 0.0005, 0.9995)
    tau_grid = np.log(p_grid / (1.0 - p_grid))

    def make_logit_mat(pen: float, weights=None):
        mat = np.zeros((15, 1001), dtype=np.float64)
        for k in range(15):
            jref = int(ref_js[k])
            d_tau = np.abs(tau_grid - tau_grid[jref])
            if pen > 0.0:
                if jref < 1000:
                    d_tau[1000] = max(float(d_tau[999]), 0.0) + pen
                else:
                    d_tau[1000] = 0.0
                    d_tau[:1000] = d_tau[:1000] + pen
            w = 1.0 if weights is None else float(weights[k])
            mat[k] = w * d_tau
        return mat

    def make_weights(bw: float):
        raw_w = np.ones(15, dtype=np.float64)
        for k in range(15):
            jref = int(ref_js[k])
            if 0 < jref < 1000:
                tau = tau_grid[jref]
                near_cnt = float(np.sum(fp_cal_idle[:, k] & (np.abs(fp_cal_z[:, k] - tau) <= bw)))
                raw_w[k] = max(1.0, near_cnt)
        act = [raw_w[k] for k in range(15) if 0 < int(ref_js[k]) < 1000]
        med_w = float(np.median(act)) if act else 1.0
        return raw_w / max(med_w, 1.0)

    mats = {
        "LogitL1_pen0": make_logit_mat(0.0, None),
        "LogitL1_pen10": make_logit_mat(10.0, None),
    }
    for bw in (0.25, 0.50, 1.00):
        w = make_weights(bw)
        tag = f"{int(round(bw * 100)):03d}"
        mats[f"Sens_bw{tag}_pen0"] = make_logit_mat(0.0, w)
        mats[f"Sens_bw{tag}_pen10"] = make_logit_mat(10.0, w)
    return mats


def is_feasible(cur, js, cap, qmax):
    tot = 0
    for k, j in enumerate(js):
        fa = int(cur[k, j, 1])
        if fa > qmax:
            return False
        tot += fa
    return tot <= cap


def solve_general_anchored_dp(q_curves, cap, qmax, ref_js, cost_matrix, repair_only=True):
    if repair_only and is_feasible(q_curves, ref_js, cap, qmax):
        return list(ref_js)
    opts = []
    for k in range(15):
        cc = q_curves[k]
        cm = cost_matrix[k]
        bucket = {}
        for j in range(1001):
            f = int(cc[j, 1])
            if f > qmax:
                continue
            h = float(cc[j, 6])
            key_val = (-float(cm[j]), h)
            if f not in bucket or (key_val, j) > bucket[f]:
                bucket[f] = (key_val, j)
        opts.append([(f, kv, j) for f, (kv, j) in sorted(bucket.items())])
    return COM.exact_tuple_dp(opts, cap)


def _b2_ablation_one(task: tuple[str, str]) -> list[dict]:
    arch, model = task
    C, recs, off_all = _W["C"], _W["recs"], _W["off_all"]
    pk_a, pk_b, sp = _W["pk_a"], _W["pk_b"], _W["split_plans"]
    scopes = GRU_SCOPES if arch == "CausalGRU" else CRNN_SCOPES

    if arch == "CausalGRU":
        fp_logits = np.load(ROOT / f"artifacts/spl_enhancement_20261114/models/{model}/FP32/logits.npy").astype(np.float64)
    else:
        fp_logits = np.load(COM.CACHE_CRNN_FP32 / f"{model}_fp32.npy").astype(np.float64)
    fp_scores = COM.sigmoid64(fp_logits)
    fp_cur = {
        "A": C.build_curves_n1(C.gather_subset_scores(fp_scores, pk_a), pk_a),
        "B": C.build_curves_n1(C.gather_subset_scores(fp_scores, pk_b), pk_b),
    }

    # Precompute UCB95_B30 anchors
    anchors = {}
    for dname, cal_h, cal_pk, ev_pk in (("A->B", "A", pk_a, pk_b), ("B->A", "B", pk_b, pk_a)):
        H_cal = float(cal_pk["hours"])
        cap_nom = max(15, int(math.floor(30.0 * H_cal)))
        fr = []
        for tr_pk, va_pk in sp[cal_h]["folds_5"]:
            tr_c = max(15, int(math.floor(30.0 * float(tr_pk["hours"]))))
            tr_cur = C.build_curves_n1(C.gather_subset_scores(fp_scores, tr_pk), tr_pk)
            tr_js = COM.dp_solve_curves(tr_cur, tr_c, 2 * (tr_c // 15))
            va_ev = eval_subset(fp_scores, va_pk, recs, off_all, tr_js, C)
            fr.append(va_ev["fah"] / 30.0)
        m_fac = max(1.0, float(np.mean(fr)) + 2.131847 * float(np.std(fr, ddof=1)) / math.sqrt(5.0))
        cap = min(cap_nom, max(15, int(math.floor((30.0 / m_fac) * H_cal))))
        qmax = 2 * (cap // 15)
        ref_js = COM.dp_solve_curves(fp_cur[cal_h], cap, qmax)

        rm, rt = {}, {}
        n_ff = ff_h1 = 0
        for idx in ev_pk["indices"]:
            a, b = int(off_all[idx]), int(off_all[idx + 1])
            m, _ = COM.decode_n1_states_fast(fp_scores[a:b], recs[idx], ref_js)
            rm[idx] = m
            _, teps = COM.classify_alerts(recs[idx], m)
            rt[idx] = teps
            n_ff += int(m.sum())
            ff_h1 += len(teps)
        fp_cal_z = np.vstack([fp_logits[a:b] for a, b in cal_pk["slices"]])
        fp_cal_idle = compute_idle_mask(fp_scores, recs, off_all, cal_pk, ref_js)
        mats = build_ablation_costs(ref_js, fp_cal_z, fp_cal_idle)
        anchors[dname] = dict(cap=cap, qmax=qmax, ref_js=ref_js, rm=rm, rt=rt, n_ff=n_ff, ff_h1=ff_h1, mats=mats, ev_pk=ev_pk)

    rows = []
    for mode, scope in scopes:
        qp = EXP_V2 / ("cache_gru_logits" if arch == "CausalGRU" else "cache_crnn_logits") / model / f"{mode}_{scope}.npy"
        q_scores = COM.sigmoid64(np.load(qp).astype(np.float64))
        q_cur = {
            "A->B": C.build_curves_n1(C.gather_subset_scores(q_scores, pk_a), pk_a),
            "B->A": C.build_curves_n1(C.gather_subset_scores(q_scores, pk_b), pk_b),
        }
        for dname in ("A->B", "B->A"):
            an = anchors[dname]
            cap, qmax, ref_js = an["cap"], an["qmax"], an["ref_js"]
            qc = q_cur[dname]
            if_feas = is_feasible(qc, ref_js, cap, qmax)
            for cname, cmat in an["mats"].items():
                js = solve_general_anchored_dp(qc, cap, qmax, ref_js, cmat, repair_only=True)
                newly_sil = sum(1 for a, b in zip(ref_js, js) if a < 1000 and b == 1000)
                tot_d = tot_1 = tot_unp = ep_l = ep_g = tot_h1 = tot_fa = 0
                for idx in an["ev_pk"]["indices"]:
                    a, b = int(off_all[idx]), int(off_all[idx + 1])
                    r = recs[idx]
                    m_q, _ = COM.decode_n1_states_fast(q_scores[a:b], r, js)
                    cc = C.per_class_counts(r, m_q)
                    tot_h1 += int(cc[:, 5].sum())
                    tot_fa += int(cc[:, 1].sum())
                    pc = C.pair_changes_recording(an["rm"][idx], m_q)
                    tot_d += pc["D_id"]
                    tot_1 += pc["one_hop_pairs"]
                    tot_unp += pc["unpaired_added"] + pc["unpaired_missing"]
                    _, q_teps = COM.classify_alerts(r, m_q)
                    ep_l += len(an["rt"][idx] - q_teps)
                    ep_g += len(q_teps - an["rt"][idx])
                rows.append(dict(
                    arch=arch, model=model, mode=mode, scope=scope, dir=dname, variant=cname,
                    newly_sil=newly_sil, hits1=tot_h1, fa=tot_fa, hrs=float(an["ev_pk"]["hours"]),
                    over30=int((tot_fa / float(an["ev_pk"]["hours"])) > 30.0),
                    N_FF=an["n_ff"], D_id=tot_d, one_hop=tot_1, unp=tot_unp,
                    ff_h1=an["ff_h1"], ep_lost=ep_l, ep_gained=ep_g,
                ))
    return rows


def main():
    t0 = time.time()
    print("[1/4] Running exact N1 boundary unit tests...", flush=True)
    n1_tests = run_n1_boundary_unit_tests()

    print("[2/4] Running Exp A OOF LOMO/LOSO & direct R2_pred audit...", flush=True)
    exp_a_audit = run_exp_a_oof_audit()

    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    E = COM.load_module("experiments/E5_DEADLINE_DISTILL_20261021/eval_common.py", "_ev")
    C = COM.load_module("artifacts/spl_rebuttal_20261118/full_net_quant/common.py", "_fnq_common")
    _, _, recs, eps = E.load_base()
    eligible_total = sum(not e.censored for e in eps.rows)
    COM.ensure_crnn_fp32_cache(C.rec_offsets(recs))
    COM.get_n1_clib()
    tasks = [("CausalGRU", m) for m in COM.GRU_MODELS] + [("CausalCRNN", m) for m in COM.CRNN_MODELS]

    b1_pf_path = OUT / "b1_clean_per_fold.csv"
    b1_sum_path = OUT / "b1_clean_summary.csv"
    b1_cache_ok = False
    if b1_pf_path.exists() and b1_sum_path.exists():
        with b1_pf_path.open("r", encoding="utf-8") as f:
            b1_pf_cached = list(csv.DictReader(f))
        with b1_sum_path.open("r", encoding="utf-8") as f:
            b1_sum_cached = list(csv.DictReader(f))
        if len(b1_pf_cached) == 1944 and len(b1_sum_cached) == 36:
            b1_cache_ok = True
            b1_sum = b1_sum_cached
    if b1_cache_ok:
        print("[3/4] Verified & reusing cached b1_clean_per_fold.csv (1944 rows) + b1_clean_summary.csv (36 rows)...", flush=True)
    else:
        print("[3/4] Running B1 clean safe-endpoint + unified fixed discounts (12 workers)...", flush=True)
        b1_rows = []
        with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
            for part in ex.map(_b1_clean_one, tasks):
                b1_rows.extend(part)
        with (OUT / "b1_clean_per_fold.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(b1_rows[0].keys()))
            w.writeheader()
            w.writerows(b1_rows)

        b1_sum = []
        for subset_name, b_set in (("All_B10_60", set(BUDGETS)), ("B30", {30})):
            grp = defaultdict(list)
            for r in b1_rows:
                if r["B"] in b_set:
                    grp[(r["arch"], r["method"])].append(r)
            for (arch, meth), g in sorted(grp.items()):
                n_f = len(g)
                n_m = n_f // (2 * len(b_set))
                b1_sum.append(dict(
                    subset=subset_name, arch=arch, method=meth, n_folds=n_f,
                    screen_passed=sum(x["screen_passed"] for x in g),
                    fallback=sum(x["fallback"] for x in g),
                    over_pct=round(100.0 * sum(x["over"] for x in g) / n_f, 1),
                    R1_pct=round(100.0 * sum(x["hits1"] for x in g) / (n_m * len(b_set) * eligible_total), 2),
                    FAh=round(sum(x["fa"] for x in g) / sum(x["hrs"] for x in g), 2),
                    Cov_pct=round(float(np.mean([x["cov"] for x in g])), 1),
                ))
        with (OUT / "b1_clean_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(b1_sum[0].keys()))
            w.writeheader()
            w.writerows(b1_sum)

    b2_pf_path = OUT / "b2_ablation_per_fold.csv"
    b2_sum_path = OUT / "b2_ablation_summary.csv"
    b2_cache_ok = False
    if b2_pf_path.exists() and b2_sum_path.exists():
        with b2_pf_path.open("r", encoding="utf-8") as f:
            b2_pf_cached = list(csv.DictReader(f))
        with b2_sum_path.open("r", encoding="utf-8") as f:
            b2_sum_cached = list(csv.DictReader(f))
        if len(b2_pf_cached) == 1152 and len(b2_sum_cached) == 64:
            b2_cache_ok = True
    if b2_cache_ok:
        print("[4/4] Verified & reusing cached b2_ablation_per_fold.csv (1152 rows) + b2_ablation_summary.csv (64 rows)...", flush=True)
    else:
        print("[4/4] Running B2 endpoint-penalty & density-window ablations (12 workers)...", flush=True)
        b2_rows = []
        with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
            for part in ex.map(_b2_ablation_one, tasks):
                b2_rows.extend(part)
        with b2_pf_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(b2_rows[0].keys()))
            w.writeheader()
            w.writerows(b2_rows)

        b2_sum = []
        grp2 = defaultdict(list)
        for r in b2_rows:
            grp2[(r["arch"], r["mode"], r["scope"], r["variant"])].append(r)
        for (arch, mode, scope, var), g in sorted(grp2.items()):
            n_f = len(g)
            n_m = n_f // 2
            b2_sum.append(dict(
                arch=arch, mode=mode, scope=scope, variant=var, n_folds=n_f,
                newly_sil=sum(x["newly_sil"] for x in g),
                over30=f"{sum(x['over30'] for x in g)}/{n_f}",
                R1_pct=round(100.0 * sum(x["hits1"] for x in g) / (n_m * eligible_total), 2),
                FAh=round(sum(x["fa"] for x in g) / sum(x["hrs"] for x in g), 2),
                Strict_pct=round(100.0 * sum(x["D_id"] for x in g) / max(sum(x["N_FF"] for x in g), 1), 2),
                Excl1_pct=round(100.0 * sum(x["D_id"] - 2 * x["one_hop"] for x in g) / max(sum(x["N_FF"] for x in g), 1), 2),
                Unp_pct=round(100.0 * sum(x["unp"] for x in g) / max(sum(x["N_FF"] for x in g), 1), 2),
                EpFlip_pct=round(100.0 * sum(x["ep_lost"] + x["ep_gained"] for x in g) / max(sum(x["ff_h1"] for x in g), 1), 2),
            ))
        with b2_sum_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(b2_sum[0].keys()))
            w.writeheader()
            w.writerows(b2_sum)

    # Paired fold W/T/L from original exp_b2_per_fold.csv for CRNN scopes
    with (COM.OUT / "exp_b2_logit_repair/exp_b2_per_fold.csv").open("r", encoding="utf-8") as f:
        orig_b2 = list(csv.DictReader(f))
    paired_wtl = {}
    for arch, mode, scope in (
        ("CausalCRNN", "dyn_step", "gru_only"),
        ("CausalCRNN", "dyn_step", "full"),
        ("CausalCRNN", "s64_pct", "no_head"),
        ("CausalCRNN", "s64_pct", "full"),
    ):
        sub = [r for r in orig_b2 if r["regime"] == "UCB95_B30" and r["arch"] == arch and r["mode"] == mode and r["scope"] == scope]
        by_key = {(r["model"], r["dir"], r["strategy"]): int(r["D_id"]) for r in sub}
        pairs_k = sorted({(r["model"], r["dir"]) for r in sub})
        w_s = t_s = l_s = 0
        diffs = []
        for mk, dk in pairs_k:
            d_prob = by_key[(mk, dk, "II_Repair_ProbL1")]
            d_sens = by_key[(mk, dk, "II_Repair_SensLogitL1")]
            diffs.append((mk, dk, d_prob - d_sens))
            if d_sens < d_prob:
                w_s += 1
            elif d_sens == d_prob:
                t_s += 1
            else:
                l_s += 1
        paired_wtl[f"{arch}|{mode}|{scope}"] = dict(
            wins=w_s, ties=t_s, losses=l_s, total_d_saved=sum(x[2] for x in diffs),
            max_single_fold_saved=max(diffs, key=lambda x: x[2]),
        )

    report = dict(
        elapsed_s=round(time.time() - t0, 2),
        n1_boundary_tests=n1_tests,
        exp_a_oof_audit=exp_a_audit,
        b1_clean_summary=b1_sum,
        b2_paired_wtl=paired_wtl,
    )
    (OUT / "codex_ablations_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Codex ablations finished in {report['elapsed_s']}s")
    print(json.dumps(dict(n1=n1_tests, exp_a=exp_a_audit, wtl=paired_wtl), indent=2))


if __name__ == "__main__":
    main()
