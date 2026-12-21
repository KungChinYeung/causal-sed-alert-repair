#!/usr/bin/env python3
"""Experiment A (Strictly TRAIN-val 802 clips, ZERO DEV/TEST access, 12-worker parallel):
Semi-Analytical Logit-Margin-to-Drift Propagation Model across all 18 frozen models
(12 CausalGRU x 10 scopes + 6 CausalCRNN x (8 ORT scopes + 5 Step-9 Conv2d interventions)
= 198 model-scope pairs).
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

ROOT = COM.ROOT
EXP_V2 = COM.EXP_V2
OUT = COM.OUT
EXP_A_OUT = OUT / "exp_a_margin_drift"
CACHE_CRNN_FP32 = COM.CACHE_CRNN_FP32
EXP_A_OUT.mkdir(parents=True, exist_ok=True)

import numpy as np

GRU_SCOPES = [
    ("dyn", "proj_head"), ("dyn", "gru_body"), ("dyn", "no_head"), ("dyn", "full"),
    ("s64_pct", "proj_head"), ("s64_pct", "gru_body"), ("s64_pct", "no_head"), ("s64_pct", "full"),
    ("s64_mm", "proj_head"), ("s64_mm", "full"),
]
CRNN_SCOPES = [
    ("dyn_step", "head_only"), ("dyn_step", "gru_only"), ("dyn_step", "no_head"), ("dyn_step", "full"),
    ("s64_pct", "head_only"), ("s64_pct", "conv_only"), ("s64_pct", "no_head"), ("s64_pct", "full"),
    ("step9", "w_fp32_a_dyn"), ("step9", "w_channel_a_fp32"), ("step9", "w_channel_a_dyn"),
    ("step9", "w_tensor_a_fp32"), ("step9", "w_tensor_a_dyn"),
]
LOGIT_BINS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 1e9]


def norm_sf_vec(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) / math.sqrt(2.0)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.5 * az)
    poly = t * np.exp(
        -az * az
        - 1.26551223
        + t * (
            1.00002368
            + t * (
                0.37409196
                + t * (
                    0.09678418
                    + t * (
                        -0.18628806
                        + t * (
                            0.27886807
                            + t * (
                                -1.13520398
                                + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))
                            )
                        )
                    )
                )
            )
        )
    )
    erfc_val = np.where(z >= 0.0, poly, 2.0 - poly)
    return 0.5 * erfc_val


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return float("nan"), float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    return r, r * r


_W = {}


def _init_worker():
    COM.install_guard()
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    E = COM.load_module("experiments/E5_DEADLINE_DISTILL_20261021/eval_common.py", "_ev")
    F = COM.load_module("papers/ieee_spl_streaming_alert/scripts/bounded_slack_revision.py", "_dp")
    C = COM.load_module("artifacts/spl_rebuttal_20261118/full_net_quant/common.py", "_fnq_common")
    _, _, recs, _ = E.load_base()
    off_all = C.rec_offsets(recs)
    idx_a = [i for i, r in enumerate(recs) if r["half"] == "A"]
    idx_b = [i for i, r in enumerate(recs) if r["half"] == "B"]
    pk_a = C.pack_subset(recs, idx_a, off_all)
    pk_b = C.pack_subset(recs, idx_b, off_all)
    COM.get_n1_clib()
    _W.update(F=F, C=C, recs=recs, off_all=off_all, pk_a=pk_a, pk_b=pk_b)


def _process_one(task: tuple[str, str]) -> tuple[list[dict], dict]:
    arch, model = task
    F, C, recs, off_all = _W["F"], _W["C"], _W["recs"], _W["off_all"]
    pk_a, pk_b = _W["pk_a"], _W["pk_b"]
    scopes = GRU_SCOPES if arch == "CausalGRU" else CRNN_SCOPES

    if arch == "CausalGRU":
        fp_logits = np.load(ROOT / f"artifacts/spl_enhancement_20261114/models/{model}/FP32/logits.npy").astype(np.float64)
    else:
        fp_logits = np.load(CACHE_CRNN_FP32 / f"{model}_fp32.npy").astype(np.float64)
    fp_scores = COM.sigmoid64(fp_logits)

    fp_cur_a = C.build_curves_n1(C.gather_subset_scores(fp_scores, pk_a), pk_a)
    fp_cur_b = C.build_curves_n1(C.gather_subset_scores(fp_scores, pk_b), pk_b)
    js_a = C.dp_calibrate(fp_cur_a, pk_a["hours"], F, budget=30)["indices"]
    js_b = C.dp_calibrate(fp_cur_b, pk_b["hours"], F, budget=30)["indices"]

    fp_eval = {}
    for dname, cal_js, cal_pk, ev_pk in (("A->B", js_a, pk_a, pk_b), ("B->A", js_b, pk_b, pk_a)):
        ev_masks, ev_teps, ev_states = {}, {}, []
        n_ff = ff_h1 = 0
        for idx in ev_pk["indices"]:
            a, b = int(off_all[idx]), int(off_all[idx + 1])
            m, sc = COM.decode_n1_states_fast(fp_scores[a:b], recs[idx], cal_js)
            ev_masks[idx] = m
            ev_states.append(sc)
            _, teps = COM.classify_alerts(recs[idx], m)
            ev_teps[idx] = teps
            n_ff += int(m.sum())
            ff_h1 += len(teps)
        fp_eval[dname] = dict(
            js=cal_js, cal_pk=cal_pk, ev_pk=ev_pk,
            masks=ev_masks, teps=ev_teps, state=np.vstack(ev_states),
            n_ff=n_ff, ff_h1=ff_h1,
            fp_cal_z=np.vstack([fp_logits[a:b] for a, b in cal_pk["slices"]]),
            fp_ev_z=np.vstack([fp_logits[a:b] for a, b in ev_pk["slices"]]),
            fp_ev_p=np.vstack([fp_scores[a:b] for a, b in ev_pk["slices"]]),
        )

    out_rows = []
    local_bins = defaultdict(lambda: np.zeros((len(LOGIT_BINS) - 1, 4), dtype=np.float64))

    for mode, scope in scopes:
        if arch == "CausalGRU":
            qp = EXP_V2 / "cache_gru_logits" / model / f"{mode}_{scope}.npy"
        elif mode == "step9":
            qp = EXP_V2 / "step9_conv_intervention/logits" / model / f"{scope}.npy"
        else:
            qp = EXP_V2 / "cache_crnn_logits" / model / f"{mode}_{scope}.npy"
        if not qp.exists():
            continue
        q_logits = np.load(qp).astype(np.float64)
        q_scores = COM.sigmoid64(q_logits)

        dz_all = q_logits - fp_logits
        sqnr_db = 10.0 * math.log10(float(np.sum(fp_logits ** 2)) / max(float(np.sum(dz_all ** 2)), 1e-30))
        rms_z = float(np.sqrt(np.mean(dz_all ** 2)))
        mae_z = float(np.mean(np.abs(dz_all)))

        emp_flips = emp_flips_idle = emp_flips_occ_hard = emp_flips_occ_rel = 0
        emp_flips_up_idle = emp_flips_dn_idle = 0
        pred_m1 = pred_m2 = pred_m3 = pred_m4_dens = 0.0
        pred_m3_idle = pred_m3_occ = 0.0
        n_ff_tot = ff_h1_tot = tot_d = tot_1 = tot_unp = ep_lost = ep_gained = 0
        alert_preserving_flips = 0
        shrink_c_list, shrink_b_list = [], []
        near_sigma_list, global_sigma_list = [], []
        tot_active_frames = tot_occ_frames = 0

        for dname in ("A->B", "B->A"):
            fe = fp_eval[dname]
            cal_js = fe["js"]
            cal_pk, ev_pk = fe["cal_pk"], fe["ev_pk"]
            fp_cal_z, fp_ev_z, fp_ev_p = fe["fp_cal_z"], fe["fp_ev_z"], fe["fp_ev_p"]
            q_cal_z = np.vstack([q_logits[a:b] for a, b in cal_pk["slices"]])
            q_ev_z = np.vstack([q_logits[a:b] for a, b in ev_pk["slices"]])
            q_ev_p = np.vstack([q_scores[a:b] for a, b in ev_pk["slices"]])
            dz_cal = q_cal_z - fp_cal_z
            sig_iso = max(float(np.sqrt(np.mean(dz_cal ** 2))), 1e-9)
            st = fe["state"]

            for k in range(15):
                j = cal_js[k]
                if j <= 0 or j >= 1000:
                    continue
                th = j / 1000.0
                tau = math.log(th / (1.0 - th))
                m_cal = fp_cal_z[:, k] - tau
                m_ev = fp_ev_z[:, k] - tau
                m_ev_q = q_ev_z[:, k] - tau
                e_cal = dz_cal[:, k]

                mu_c = float(np.mean(e_cal))
                sig_c = max(float(np.std(e_cal)), 1e-9)
                global_sigma_list.append(sig_c)

                near_cal = np.abs(m_cal) <= 1.0
                if int(near_cal.sum()) >= 30:
                    mu_loc = float(np.mean(e_cal[near_cal]))
                    sig_loc = max(float(np.std(e_cal[near_cal])), 1e-9)
                else:
                    mu_loc, sig_loc = mu_c, sig_c
                near_sigma_list.append(sig_loc)

                near_fit = np.abs(m_ev) <= 2.0
                if int(near_fit.sum()) >= 50:
                    mx = m_ev[near_fit]
                    my = m_ev_q[near_fit]
                    var_x = float(np.var(mx))
                    if var_x > 1e-9:
                        c_hat = float(np.cov(mx, my, bias=True)[0, 1] / var_x)
                        b_hat = float(np.mean(my) - c_hat * np.mean(mx))
                        shrink_c_list.append(c_hat)
                        shrink_b_list.append(b_hat)

                fp_abv = fp_ev_p[:, k] >= th
                q_abv = q_ev_p[:, k] >= th
                flipped = fp_abv != q_abv
                sk = st[:, k]
                is_idle = sk == 0

                tot_active_frames += len(m_ev)
                tot_occ_frames += int((sk > 0).sum())

                emp_flips += int(flipped.sum())
                emp_flips_idle += int((flipped & is_idle).sum())
                emp_flips_occ_hard += int((flipped & (sk == 1)).sum())
                emp_flips_occ_rel += int((flipped & (sk == 2)).sum())
                emp_flips_up_idle += int(((~fp_abv) & q_abv & is_idle).sum())
                emp_flips_dn_idle += int((fp_abv & (~q_abv) & is_idle).sum())

                abs_m = np.abs(m_ev)
                sgn_m = np.where(m_ev >= 0.0, 1.0, -1.0)
                p_m1 = norm_sf_vec(abs_m / sig_iso)
                p_m2 = norm_sf_vec((abs_m + sgn_m * mu_c) / sig_c)
                p_m3 = norm_sf_vec((abs_m + sgn_m * mu_loc) / sig_loc)

                pred_m1 += float(p_m1.sum())
                pred_m2 += float(p_m2.sum())
                pred_m3 += float(p_m3.sum())
                pred_m3_idle += float(p_m3[is_idle].sum())
                pred_m3_occ += float(p_m3[~is_idle].sum())

                bw = 0.25
                rho_tilde = float((abs_m <= bw).sum()) / (2.0 * bw)
                pred_m4_dens += math.sqrt(2.0 / math.pi) * rho_tilde * sig_loc

                if (arch, mode, scope) in (
                    ("CausalGRU", "dyn", "gru_body"),
                    ("CausalGRU", "s64_pct", "full"),
                    ("CausalCRNN", "dyn_step", "gru_only"),
                    ("CausalCRNN", "step9", "w_channel_a_dyn"),
                    ("CausalCRNN", "dyn_step", "full"),
                    ("CausalCRNN", "s64_pct", "full"),
                ):
                    bkey = f"{arch}|{mode}|{scope}"
                    bidx = np.clip(np.digitize(abs_m, LOGIT_BINS) - 1, 0, len(LOGIT_BINS) - 2)
                    for bi in range(len(LOGIT_BINS) - 1):
                        sel = bidx == bi
                        cnt = int(sel.sum())
                        if cnt > 0:
                            local_bins[bkey][bi, 0] += cnt
                            local_bins[bkey][bi, 1] += int(flipped[sel].sum())
                            local_bins[bkey][bi, 2] += float(p_m2[sel].sum())
                            local_bins[bkey][bi, 3] += float(p_m3[sel].sum())

            n_ff_tot += fe["n_ff"]
            ff_h1_tot += fe["ff_h1"]
            for idx in ev_pk["indices"]:
                a, b = int(off_all[idx]), int(off_all[idx + 1])
                r = recs[idx]
                m_ref = fe["masks"][idx]
                m_q, _ = COM.decode_n1_states_fast(q_scores[a:b], r, cal_js)
                pc = C.pair_changes_recording(m_ref, m_q)
                tot_d += pc["D_id"]
                tot_1 += pc["one_hop_pairs"]
                tot_unp += pc["unpaired_added"] + pc["unpaired_missing"]
                _, q_teps = COM.classify_alerts(r, m_q)
                ep_lost += len(fe["teps"][idx] - q_teps)
                ep_gained += len(q_teps - fe["teps"][idx])
                fp_s = fp_scores[a:b]
                q_s = q_scores[a:b]
                for k in range(15):
                    j = cal_js[k]
                    if j <= 0 or j >= 1000:
                        continue
                    th = j / 1000.0
                    fl = (fp_s[:, k] >= th) != (q_s[:, k] >= th)
                    if np.any(fl):
                        alert_preserving_flips += int((fl & (m_ref[:, k] == m_q[:, k])).sum())

        strict_pct = 100.0 * tot_d / max(n_ff_tot, 1)
        excl1_pct = 100.0 * (tot_d - 2 * tot_1) / max(n_ff_tot, 1)
        unp_pct = 100.0 * tot_unp / max(n_ff_tot, 1)
        epflip_pct = 100.0 * (ep_lost + ep_gained) / max(ff_h1_tot, 1)
        abs_emp_pct = 100.0 * alert_preserving_flips / max(emp_flips, 1)
        occ_flip_share_emp = 100.0 * (emp_flips_occ_hard + emp_flips_occ_rel) / max(emp_flips, 1)
        occ_flip_share_m3 = 100.0 * pred_m3_occ / max(pred_m3, 1e-9)

        out_rows.append(dict(
            arch=arch, model=model, mode=mode, scope=scope,
            sqnr_db=round(sqnr_db, 3), rms_z=round(rms_z, 5), mae_z=round(mae_z, 5),
            mean_global_sig=round(float(np.mean(global_sigma_list)), 5),
            mean_near_sig=round(float(np.mean(near_sigma_list)), 5),
            hetero_ratio=round(float(np.mean(near_sigma_list)) / max(float(np.mean(global_sigma_list)), 1e-9), 3),
            shrink_c=round(float(np.mean(shrink_c_list)), 4) if shrink_c_list else float("nan"),
            shrink_b=round(float(np.mean(shrink_b_list)), 5) if shrink_b_list else float("nan"),
            occ_frame_pct=round(100.0 * tot_occ_frames / max(tot_active_frames, 1), 3),
            emp_flips=emp_flips, emp_flips_idle=emp_flips_idle,
            emp_flips_occ_hard=emp_flips_occ_hard, emp_flips_occ_rel=emp_flips_occ_rel,
            emp_flips_up_idle=emp_flips_up_idle, emp_flips_dn_idle=emp_flips_dn_idle,
            pred_m1_iso=round(pred_m1, 2), pred_m2_bias=round(pred_m2, 2),
            pred_m3_local=round(pred_m3, 2), pred_m4_dens=round(pred_m4_dens, 2),
            pred_m3_idle=round(pred_m3_idle, 2), pred_m3_occ=round(pred_m3_occ, 2),
            ratio_m1=round(pred_m1 / max(emp_flips, 1), 3),
            ratio_m2=round(pred_m2 / max(emp_flips, 1), 3),
            ratio_m3=round(pred_m3 / max(emp_flips, 1), 3),
            ratio_m4=round(pred_m4_dens / max(emp_flips, 1), 3),
            N_FF=n_ff_tot, D_id=tot_d,
            strict_pct=round(strict_pct, 3), excl1_pct=round(excl1_pct, 3),
            unp_pct=round(unp_pct, 3), epflip_pct=round(epflip_pct, 3),
            abs_emp_pct=round(abs_emp_pct, 2),
            occ_flip_share_emp=round(occ_flip_share_emp, 2),
            occ_flip_share_m3=round(occ_flip_share_m3, 2),
            idle_to_did_ratio=round(tot_d / max(emp_flips_idle, 1), 3),
        ))
    return out_rows, dict(local_bins)


def main():
    t0 = time.time()
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    E = COM.load_module("experiments/E5_DEADLINE_DISTILL_20261021/eval_common.py", "_ev")
    C = COM.load_module("artifacts/spl_rebuttal_20261118/full_net_quant/common.py", "_fnq_common")
    _, _, recs, _ = E.load_base()
    off_all = C.rec_offsets(recs)
    COM.ensure_crnn_fp32_cache(off_all)
    COM.get_n1_clib()

    # Exact bit-for-bit parity check of C N1 decoder vs reference Python C.decode_n1
    test_logits = np.load(ROOT / f"artifacts/spl_enhancement_20261114/models/{COM.GRU_MODELS[0]}/FP32/logits.npy")
    test_scores = COM.sigmoid64(test_logits)
    test_js = [500] * 14 + [1000]
    for i in range(25):
        a, b = int(off_all[i]), int(off_all[i + 1])
        m_ref = C.decode_n1(test_scores[a:b], recs[i], test_js).astype(np.uint8)
        m_c, _ = COM.decode_n1_states_fast(test_scores[a:b], recs[i], test_js)
        assert np.array_equal(m_ref, m_c), f"Parity mismatch at rec {i}"
    print("[PASS] C N1 state decoder bit-for-bit parity verified.", flush=True)

    sr_counts = defaultdict(int)
    sr_hours = defaultdict(float)
    for r in recs:
        sr = int(round(r.get("sr", r.get("sample_rate", 0))))
        sr_counts[sr] += 1
        sr_hours[sr] += float(r.get("duration_s", r["t_avail"][-1])) / 3600.0

    tasks = [("CausalGRU", m) for m in COM.GRU_MODELS] + [("CausalCRNN", m) for m in COM.CRNN_MODELS]
    rows = []
    bin_stats = defaultdict(lambda: np.zeros((len(LOGIT_BINS) - 1, 4), dtype=np.float64))
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for done_i, (r_part, b_part) in enumerate(ex.map(_process_one, tasks), 1):
            rows.extend(r_part)
            for k, arr in b_part.items():
                bin_stats[k] += arr
            print(f"  [Exp A] {done_i}/{len(tasks)} models done ({time.time() - t0:.1f}s)", flush=True)

    with (EXP_A_OUT / "exp_a_per_pair.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    bin_rows = []
    for bkey, arr in sorted(bin_stats.items()):
        for bi in range(len(LOGIT_BINS) - 1):
            cnt = arr[bi, 0]
            if cnt > 0:
                bin_rows.append(dict(
                    scope_key=bkey, bin_lo=LOGIT_BINS[bi],
                    bin_hi=LOGIT_BINS[bi + 1] if bi < len(LOGIT_BINS) - 2 else "inf",
                    count=int(cnt),
                    emp_rate_pct=round(100.0 * arr[bi, 1] / cnt, 4),
                    pred_m2_rate_pct=round(100.0 * arr[bi, 2] / cnt, 4),
                    pred_m3_rate_pct=round(100.0 * arr[bi, 3] / cnt, 4),
                ))
    with (EXP_A_OUT / "exp_a_margin_bins.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bin_rows[0].keys()))
        w.writeheader()
        w.writerows(bin_rows)

    emp = np.array([r["emp_flips"] for r in rows], dtype=np.float64)
    p1 = np.array([r["pred_m1_iso"] for r in rows], dtype=np.float64)
    p2 = np.array([r["pred_m2_bias"] for r in rows], dtype=np.float64)
    p3 = np.array([r["pred_m3_local"] for r in rows], dtype=np.float64)
    p4 = np.array([r["pred_m4_dens"] for r in rows], dtype=np.float64)
    p3_idle = np.array([r["pred_m3_idle"] for r in rows], dtype=np.float64)
    n_ff = np.array([r["N_FF"] for r in rows], dtype=np.float64)
    strict = np.array([r["strict_pct"] for r in rows], dtype=np.float64)
    excl1 = np.array([r["excl1_pct"] for r in rows], dtype=np.float64)
    unp = np.array([r["unp_pct"] for r in rows], dtype=np.float64)
    epf = np.array([r["epflip_pct"] for r in rows], dtype=np.float64)
    abs_emp = np.array([r["abs_emp_pct"] for r in rows], dtype=np.float64)
    occ_m3 = np.array([r["occ_flip_share_m3"] for r in rows], dtype=np.float64)
    occ_emp = np.array([r["occ_flip_share_emp"] for r in rows], dtype=np.float64)
    idle_pressure = 100.0 * p3_idle / np.maximum(n_ff, 1.0)

    def fit_stats(pred, target):
        r, r2 = pearson_r2(pred, target)
        _, lr2 = pearson_r2(np.log10(np.maximum(pred, 1.0)), np.log10(np.maximum(target, 1.0)))
        rho = spearman_corr(pred, target)
        med_ratio = float(np.median(pred / np.maximum(target, 1.0)))
        mape = float(np.median(np.abs(pred - target) / np.maximum(target, 1.0)) * 100.0)
        return dict(r=round(r, 4), R2=round(r2, 4), log_R2=round(lr2, 4),
                    spearman=round(rho, 4), median_ratio=round(med_ratio, 3), median_ape_pct=round(mape, 2))

    by_scope = defaultdict(list)
    for r in rows:
        by_scope[(r["arch"], r["mode"], r["scope"])].append(r)
    scope_summary = []
    for (arch, mode, scope), g in sorted(by_scope.items()):
        scope_summary.append(dict(
            arch=arch, mode=mode, scope=scope, n=len(g),
            sqnr_db=round(float(np.mean([x["sqnr_db"] for x in g])), 2),
            hetero_ratio=round(float(np.mean([x["hetero_ratio"] for x in g])), 2),
            shrink_c=round(float(np.nanmean([x["shrink_c"] for x in g])), 3),
            emp_flips=round(float(np.mean([x["emp_flips"] for x in g])), 1),
            pred_m1=round(float(np.mean([x["pred_m1_iso"] for x in g])), 1),
            pred_m2=round(float(np.mean([x["pred_m2_bias"] for x in g])), 1),
            pred_m3=round(float(np.mean([x["pred_m3_local"] for x in g])), 1),
            pred_m4=round(float(np.mean([x["pred_m4_dens"] for x in g])), 1),
            strict_pct=round(float(np.mean([x["strict_pct"] for x in g])), 2),
            excl1_pct=round(float(np.mean([x["excl1_pct"] for x in g])), 2),
            unp_pct=round(float(np.mean([x["unp_pct"] for x in g])), 2),
            epflip_pct=round(float(np.mean([x["epflip_pct"] for x in g])), 2),
            abs_emp_pct=round(float(np.mean([x["abs_emp_pct"] for x in g])), 1),
            occ_share_emp=round(float(np.mean([x["occ_flip_share_emp"] for x in g])), 1),
            occ_share_m3=round(float(np.mean([x["occ_flip_share_m3"] for x in g])), 1),
            idle_pressure=round(float(np.mean([100.0 * x["pred_m3_idle"] / max(x["N_FF"], 1) for x in g])), 1),
        ))

    with (EXP_A_OUT / "exp_a_scope_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scope_summary[0].keys()))
        w.writeheader()
        w.writerows(scope_summary)

    summary = dict(
        n_pairs=len(rows),
        elapsed_s=round(time.time() - t0, 2),
        trainval_sr_counts=dict(sr_counts),
        trainval_sr_hours={k: round(v, 4) for k, v in sr_hours.items()},
        frame_flip_prediction=dict(
            M1_isotropic_rms=fit_stats(p1, emp),
            M2_class_bias_global=fit_stats(p2, emp),
            M3_class_bias_near_threshold=fit_stats(p3, emp),
            M4_small_noise_density_identity=fit_stats(p4, emp),
        ),
        absorption_and_drift_links=dict(
            occ_share_m3_vs_occ_share_emp=dict(
                r=round(pearson_r2(occ_m3, occ_emp)[0], 4),
                R2=round(pearson_r2(occ_m3, occ_emp)[1], 4),
                spearman=round(spearman_corr(occ_m3, occ_emp), 4),
            ),
            occ_share_m3_vs_abs_emp=dict(
                r=round(pearson_r2(occ_m3, abs_emp)[0], 4),
                R2=round(pearson_r2(occ_m3, abs_emp)[1], 4),
                spearman=round(spearman_corr(occ_m3, abs_emp), 4),
            ),
            idle_pressure_vs_strict_drift=dict(
                r=round(pearson_r2(idle_pressure, strict)[0], 4),
                R2=round(pearson_r2(idle_pressure, strict)[1], 4),
                log_R2=round(pearson_r2(np.log10(np.maximum(idle_pressure, 0.1)), np.log10(np.maximum(strict, 0.1)))[1], 4),
                spearman=round(spearman_corr(idle_pressure, strict), 4),
            ),
            idle_pressure_vs_excl1_drift=dict(
                r=round(pearson_r2(idle_pressure, excl1)[0], 4),
                R2=round(pearson_r2(idle_pressure, excl1)[1], 4),
                spearman=round(spearman_corr(idle_pressure, excl1), 4),
            ),
            idle_pressure_vs_unpaired=dict(
                r=round(pearson_r2(idle_pressure, unp)[0], 4),
                R2=round(pearson_r2(idle_pressure, unp)[1], 4),
                spearman=round(spearman_corr(idle_pressure, unp), 4),
            ),
            idle_pressure_vs_epflip=dict(
                r=round(pearson_r2(idle_pressure, epf)[0], 4),
                R2=round(pearson_r2(idle_pressure, epf)[1], 4),
                spearman=round(spearman_corr(idle_pressure, epf), 4),
            ),
        ),
    )
    (EXP_A_OUT / "exp_a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\n=== PER-SCOPE SUMMARY ===")
    for s in scope_summary:
        print(
            f"{s['arch']:10s} {s['mode']:8s} {s['scope']:16s} | SQNR={s['sqnr_db']:5.2f} het={s['hetero_ratio']:4.2f} c={s['shrink_c']:5.3f} | "
            f"Flips emp={s['emp_flips']:7.1f} M1={s['pred_m1']:7.1f} M2={s['pred_m2']:7.1f} M3={s['pred_m3']:7.1f} M4={s['pred_m4']:7.1f} | "
            f"Str={s['strict_pct']:5.2f} Ex1={s['excl1_pct']:5.2f} Unp={s['unp_pct']:5.2f} EpF={s['epflip_pct']:4.2f} | "
            f"Abs={s['abs_emp_pct']:4.1f} OccEmp={s['occ_share_emp']:4.1f} OccM3={s['occ_share_m3']:4.1f}"
        )


if __name__ == "__main__":
    main()
