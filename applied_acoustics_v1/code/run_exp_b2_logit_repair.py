#!/usr/bin/env python3
"""Experiment B2 (Strictly TRAIN-val 802 clips, ZERO DEV/TEST access, 12-worker parallel):
Systematic comparison of reference-anchored repair geometries & analytical sensitivity weighting:
  IF, II-Uncon, II-Repair (Prob-L1), Prob-L1+SilG, Logit-L1, and Sens-Logit-L1
under Nominal B=30 and Joint GCV-UCB95 B=30 (DP-P 2q).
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
EXP_B2_OUT = OUT / "exp_b2_logit_repair"
EXP_B2_OUT.mkdir(parents=True, exist_ok=True)

import numpy as np

LOGIT_GRID = np.array([COM.logit_from_j(j) for j in range(1001)], dtype=np.float64)
GRU_SCOPES = [("dyn", "gru_body"), ("dyn", "full"), ("s64_pct", "gru_body"), ("s64_pct", "full")]
CRNN_SCOPES = [("dyn_step", "gru_only"), ("dyn_step", "full"), ("s64_pct", "no_head"), ("s64_pct", "full")]


def is_feasible(q_curves: np.ndarray, js: list[int], cap: int, qmax: int) -> bool:
    fs = [int(q_curves[k, js[k], 1]) for k in range(15)]
    return sum(fs) <= cap and all(f <= qmax for f in fs)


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


def build_cost_matrices(ref_js, fp_cal_z, fp_cal_idle):
    j_arr = np.arange(1001, dtype=np.float64)
    c_prob = np.zeros((15, 1001), dtype=np.float64)
    c_prob_sg = np.zeros((15, 1001), dtype=np.float64)
    c_logit = np.zeros((15, 1001), dtype=np.float64)
    c_sens = np.zeros((15, 1001), dtype=np.float64)

    raw_w = np.ones(15, dtype=np.float64)
    active_w = []
    for k in range(15):
        jref = ref_js[k]
        if 0 < jref < 1000:
            tau = LOGIT_GRID[jref]
            near_cnt = float(np.sum(fp_cal_idle[:, k] & (np.abs(fp_cal_z[:, k] - tau) <= 0.5)))
            raw_w[k] = max(1.0, near_cnt)
            active_w.append(raw_w[k])
    med_w = float(np.median(active_w)) if active_w else 1.0
    norm_w = raw_w / max(med_w, 1.0)

    for k in range(15):
        jref = ref_js[k]
        c_prob[k] = np.abs(j_arr - float(jref))
        c_prob_sg[k] = c_prob[k].copy()
        if jref < 1000:
            c_prob_sg[k, 1000] += 1000.0
        tau_ref = LOGIT_GRID[jref]
        d_tau = np.abs(LOGIT_GRID - tau_ref)
        if jref < 1000:
            d_tau[1000] = max(d_tau[999], 0.0) + 10.0
        else:
            d_tau[1000] = 0.0
            d_tau[:1000] += 10.0
        c_logit[k] = d_tau
        c_sens[k] = norm_w[k] * d_tau

    return {
        "II_Repair_ProbL1": c_prob,
        "II_Repair_ProbL1_SilG": c_prob_sg,
        "II_Repair_LogitL1": c_logit,
        "II_Repair_SensLogitL1": c_sens,
    }


def compute_idle_mask_fast(fp_scores, recs, off_all, pk, js):
    parts = []
    for idx in pk["indices"]:
        a, b = int(off_all[idx]), int(off_all[idx + 1])
        _, sc = COM.decode_n1_states_fast(fp_scores[a:b], recs[idx], js)
        parts.append(sc == 0)
    return np.vstack(parts)


def compute_gcv_ucb95_cap(fp_scores, cal_pk, cal_grp, recs, off_all, B, C):
    H_cal = float(cal_pk["hours"])
    cap_nom = max(15, int(math.floor(B * H_cal)))
    g_ord = sorted(cal_grp.keys(), key=lambda g: (-len(cal_grp[g]), g))
    fold_ratios = []
    for v in range(5):
        vg = set(g_ord[v::5])
        tr_i = [i for g in g_ord if g not in vg for i in cal_grp[g]]
        va_i = [i for g in g_ord if g in vg for i in cal_grp[g]]
        tr_pk = C.pack_subset(recs, tr_i, off_all)
        va_pk = C.pack_subset(recs, va_i, off_all)
        tr_cur = C.build_curves_n1(C.gather_subset_scores(fp_scores, tr_pk), tr_pk)
        tr_cap = max(15, int(math.floor(B * float(tr_pk["hours"]))))
        tr_js = COM.dp_solve_curves(tr_cur, tr_cap, 2 * (tr_cap // 15))
        va_fa = 0
        for idx in va_pk["indices"]:
            a, b = int(off_all[idx]), int(off_all[idx + 1])
            m, _ = COM.decode_n1_states_fast(fp_scores[a:b], recs[idx], tr_js)
            va_fa += int(C.per_class_counts(recs[idx], m)[:, 1].sum())
        fold_ratios.append((va_fa / float(va_pk["hours"])) / B)
    r_mean = float(np.mean(fold_ratios))
    r_sd = float(np.std(fold_ratios, ddof=1))
    m95 = max(1.0, r_mean + 2.131847 * r_sd / math.sqrt(5.0))
    return min(cap_nom, max(15, int(math.floor((B / m95) * H_cal))))


def eval_half(q_scores, ev_pk, recs, off_all, ref_masks, ref_teps, js, C):
    tot_h1 = tot_fa = tot_d = tot_1 = tot_unp = ep_lost = ep_gained = 0
    for idx in ev_pk["indices"]:
        a, b = int(off_all[idx]), int(off_all[idx + 1])
        r = recs[idx]
        m_q, _ = COM.decode_n1_states_fast(q_scores[a:b], r, js)
        cc = C.per_class_counts(r, m_q)
        tot_h1 += int(cc[:, 5].sum())
        tot_fa += int(cc[:, 1].sum())
        pc = C.pair_changes_recording(ref_masks[idx], m_q)
        tot_d += pc["D_id"]
        tot_1 += pc["one_hop_pairs"]
        tot_unp += pc["unpaired_added"] + pc["unpaired_missing"]
        _, q_teps = COM.classify_alerts(r, m_q)
        ep_lost += len(ref_teps[idx] - q_teps)
        ep_gained += len(q_teps - ref_teps[idx])
    hrs = float(ev_pk["hours"])
    return dict(hits1=tot_h1, fa=tot_fa, fah=tot_fa / hrs, hrs=hrs,
                D_id=tot_d, one_hop=tot_1, unp=tot_unp, ep_lost=ep_lost, ep_gained=ep_gained)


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
    COM.get_n1_clib()
    _W.update(
        C=C, recs=recs, off_all=off_all, pk_a=pk_a, pk_b=pk_b,
        grp_a={k: sorted(v) for k, v in sorted(grp_a.items())},
        grp_b={k: sorted(v) for k, v in sorted(grp_b.items())},
    )


def _process_one(task: tuple[str, str]) -> list[dict]:
    arch, model = task
    C, recs, off_all = _W["C"], _W["recs"], _W["off_all"]
    pk_a, pk_b, grp_a, grp_b = _W["pk_a"], _W["pk_b"], _W["grp_a"], _W["grp_b"]
    scopes = GRU_SCOPES if arch == "CausalGRU" else CRNN_SCOPES

    if arch == "CausalGRU":
        fp_logits = np.load(ROOT / f"artifacts/spl_enhancement_20261114/models/{model}/FP32/logits.npy").astype(np.float64)
    else:
        fp_logits = np.load(COM.CACHE_CRNN_FP32 / f"{model}_fp32.npy").astype(np.float64)
    fp_scores = COM.sigmoid64(fp_logits)
    fp_cur_a = C.build_curves_n1(C.gather_subset_scores(fp_scores, pk_a), pk_a)
    fp_cur_b = C.build_curves_n1(C.gather_subset_scores(fp_scores, pk_b), pk_b)

    regimes = {}
    for rname in ("Nom_B30", "UCB95_B30"):
        regimes[rname] = {}
        for dname, fp_cur, cal_pk, cal_grp, ev_pk in (
            ("A->B", fp_cur_a, pk_a, grp_a, pk_b),
            ("B->A", fp_cur_b, pk_b, grp_b, pk_a),
        ):
            cap = (
                max(15, int(math.floor(30.0 * float(cal_pk["hours"]))))
                if rname == "Nom_B30"
                else compute_gcv_ucb95_cap(fp_scores, cal_pk, cal_grp, recs, off_all, 30, C)
            )
            qmax = 2 * (cap // 15)
            ref_js = COM.dp_solve_curves(fp_cur, cap, qmax)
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
            fp_cal_idle = compute_idle_mask_fast(fp_scores, recs, off_all, cal_pk, ref_js)
            cost_mats = build_cost_matrices(ref_js, fp_cal_z, fp_cal_idle)
            regimes[rname][dname] = dict(
                cap=cap, qmax=qmax, ref_js=ref_js, rm=rm, rt=rt,
                n_ff=n_ff, ff_h1=ff_h1, cost_mats=cost_mats, ev_pk=ev_pk,
            )

    rows = []
    for mode, scope in scopes:
        qp = (EXP_V2 / ("cache_gru_logits" if arch == "CausalGRU" else "cache_crnn_logits") / model / f"{mode}_{scope}.npy")
        q_scores = COM.sigmoid64(np.load(qp).astype(np.float64))
        q_curs = {
            "A->B": C.build_curves_n1(C.gather_subset_scores(q_scores, pk_a), pk_a),
            "B->A": C.build_curves_n1(C.gather_subset_scores(q_scores, pk_b), pk_b),
        }
        for rname in ("Nom_B30", "UCB95_B30"):
            for dname in ("A->B", "B->A"):
                rg = regimes[rname][dname]
                cap, qmax, ref_js = rg["cap"], rg["qmax"], rg["ref_js"]
                q_cur = q_curs[dname]
                cand_js = {
                    "IF": list(ref_js),
                    "II_Uncon": COM.dp_solve_curves(q_cur, cap, qmax),
                }
                for cname, cmat in rg["cost_mats"].items():
                    cand_js[cname] = solve_general_anchored_dp(q_cur, cap, qmax, ref_js, cmat, repair_only=True)
                for sname, js in cand_js.items():
                    feas = int(is_feasible(q_cur, js, cap, qmax))
                    newly_sil = sum(1 for a, b in zip(ref_js, js) if a < 1000 and b == 1000)
                    cov = sum(1 for j in js if j < 1000) / 15.0
                    ev = eval_half(q_scores, rg["ev_pk"], recs, off_all, rg["rm"], rg["rt"], js, C)
                    rows.append(dict(
                        regime=rname, arch=arch, model=model, mode=mode, scope=scope,
                        dir=dname, strategy=sname, feas=feas, newly_sil=newly_sil,
                        cov=round(100.0 * cov, 2),
                        hits1=ev["hits1"], fa=ev["fa"], fah=round(ev["fah"], 4),
                        over30=int(ev["fah"] > 30.0), hrs=ev["hrs"],
                        N_FF=rg["n_ff"], D_id=ev["D_id"], one_hop=ev["one_hop"],
                        unp=ev["unp"], ff_h1=rg["ff_h1"],
                        ep_lost=ev["ep_lost"], ep_gained=ev["ep_gained"],
                    ))
    return rows


def main():
    t0 = time.time()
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
    rows = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for done_i, r_part in enumerate(ex.map(_process_one, tasks), 1):
            rows.extend(r_part)
            print(f"  [Exp B2] {done_i}/{len(tasks)} models done ({time.time() - t0:.1f}s)", flush=True)

    with (EXP_B2_OUT / "exp_b2_per_fold.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["regime"], r["arch"], r["mode"], r["scope"], r["strategy"])].append(r)

    strat_order = ["IF", "II_Uncon", "II_Repair_ProbL1", "II_Repair_ProbL1_SilG", "II_Repair_LogitL1", "II_Repair_SensLogitL1"]
    summary = []
    for (regime, arch, mode, scope, strat), g in sorted(
        grouped.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], strat_order.index(kv[0][4]))
    ):
        n_f = len(g)
        n_models = n_f // 2
        summary.append(dict(
            regime=regime, arch=arch, mode=mode, scope=scope, strategy=strat,
            n_folds=n_f, feas=f"{sum(x['feas'] for x in g)}/{n_f}",
            over30=f"{sum(x['over30'] for x in g)}/{n_f}",
            newly_sil=sum(x["newly_sil"] for x in g),
            R1_pct=round(100.0 * sum(x["hits1"] for x in g) / (n_models * eligible_total), 2),
            FAh=round(sum(x["fa"] for x in g) / sum(x["hrs"] for x in g), 2),
            Cov_pct=round(float(np.mean([x["cov"] for x in g])), 1),
            Strict_pct=round(100.0 * sum(x["D_id"] for x in g) / max(sum(x["N_FF"] for x in g), 1), 2),
            Excl1_pct=round(100.0 * sum(x["D_id"] - 2 * x["one_hop"] for x in g) / max(sum(x["N_FF"] for x in g), 1), 2),
            Unp_pct=round(100.0 * sum(x["unp"] for x in g) / max(sum(x["N_FF"] for x in g), 1), 2),
            EpFlip_pct=round(100.0 * sum(x["ep_lost"] + x["ep_gained"] for x in g) / max(sum(x["ff_h1"] for x in g), 1), 2),
        ))

    with (EXP_B2_OUT / "exp_b2_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    (EXP_B2_OUT / "exp_b2_summary.json").write_text(
        json.dumps(dict(elapsed_s=round(time.time() - t0, 2), summary=summary), indent=2),
        encoding="utf-8",
    )

    print(f"\nDone in {time.time() - t0:.1f}s ({len(rows)} rows)")
    for reg in ("Nom_B30", "UCB95_B30"):
        print(f"\n================ {reg} ================")
        cur_scope = None
        for s in summary:
            if s["regime"] != reg:
                continue
            sc = (s["arch"], s["mode"], s["scope"])
            if sc != cur_scope:
                print(f"\n--- {sc[0]} | {sc[1]} {sc[2]} ---")
                cur_scope = sc
            print(
                f"  {s['strategy']:22s} | Feas={s['feas']:5s} >30={s['over30']:5s} Sil={s['newly_sil']:2d} | "
                f"R@1s={s['R1_pct']:5.2f} FA/h={s['FAh']:5.2f} Cov={s['Cov_pct']:4.1f} | "
                f"Str={s['Strict_pct']:5.2f} Ex1={s['Excl1_pct']:5.2f} Unp={s['Unp_pct']:5.2f} EpF={s['EpFlip_pct']:4.2f}"
            )


if __name__ == "__main__":
    main()
