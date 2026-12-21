#!/usr/bin/env python3
"""Experiment B1 (Strictly TRAIN-val 802 clips, ZERO DEV/TEST access, 12-worker parallel):
Head-to-head comparison of GCV-UCB90 / GCV-UCB95 vs. Disjoint-Holdout Split Conformal
Risk Control (Angelopoulos et al., ICLR 2024) and Split-Holdout Empirical UCB across
all 18 frozen models (12 CausalGRU + 6 CausalCRNN), Split-A/B, B in {10, 15, 20, 30, 45, 60}.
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
OUT = COM.OUT
EXP_B1_OUT = OUT / "exp_b1_conformal_vs_gcv"
EXP_B1_OUT.mkdir(parents=True, exist_ok=True)

import numpy as np

BUDGETS = (10, 15, 20, 30, 45, 60)
LAMBDA_GRID = (1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30)

T95_TABLE = {
    4: 2.131847, 10: 1.812461, 15: 1.753050, 18: 1.734064, 19: 1.729133,
    20: 1.724718, 21: 1.720743, 25: 1.708141, 30: 1.697261, 32: 1.693889,
    33: 1.692360, 34: 1.690924, 35: 1.689572, 40: 1.683851,
}


def t_crit_95(df: int) -> float:
    if df in T95_TABLE:
        return T95_TABLE[df]
    z = 1.6448536
    return z + (z ** 3 + z) / (4.0 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96.0 * df * df)


def split_groups_balanced(cal_grp: dict[str, list[int]], hold_frac: float):
    g_ordered = sorted(cal_grp.keys(), key=lambda g: (-len(cal_grp[g]), g))
    if abs(hold_frac - 0.5) < 1e-6:
        hold_set = set(g_ordered[1::2])
    else:
        hold_set = {g for i, g in enumerate(g_ordered) if (i % 10) in (1, 5, 8)}
    return (
        {g: cal_grp[g] for g in g_ordered if g not in hold_set},
        {g: cal_grp[g] for g in g_ordered if g in hold_set},
    )


def eval_group_counts(scores, recs, off_all, grp_map, js, C):
    fa_list, hrs_list = [], []
    tot_h1 = tot_fa = 0
    for g, idxs in grp_map.items():
        g_fa = 0
        g_hrs = 0.0
        for idx in idxs:
            a, b = int(off_all[idx]), int(off_all[idx + 1])
            m, _ = COM.decode_n1_states_fast(scores[a:b], recs[idx], js)
            cc = C.per_class_counts(recs[idx], m)
            tot_h1 += int(cc[:, 5].sum())
            fa = int(cc[:, 1].sum())
            tot_fa += fa
            g_fa += fa
            g_hrs += float(recs[idx].get("duration_s", recs[idx]["t_avail"][-1])) / 3600.0
        fa_list.append(float(g_fa))
        hrs_list.append(max(g_hrs, 1e-9))
    return fa_list, hrs_list, tot_h1, tot_fa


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
        hold_splits = {}
        for sname, hfrac in (("70_30", 0.30), ("50_50", 0.50)):
            fg, hg = split_groups_balanced(cal_grp, hfrac)
            fit_i = [i for g in fg for i in fg[g]]
            hold_i = [i for g in hg for i in hg[g]]
            hold_splits[sname] = dict(
                fit_pk=C.pack_subset(recs, fit_i, off_all),
                hold_pk=C.pack_subset(recs, hold_i, off_all),
                hold_grp=hg,
                n_hold_grp=len(hg),
            )
        split_plans[hname] = dict(folds_5=folds_5, hold_splits=hold_splits)
    COM.get_n1_clib()
    _W.update(C=C, recs=recs, off_all=off_all, pk_a=pk_a, pk_b=pk_b, split_plans=split_plans)


def _process_one(task: tuple[str, str]) -> list[dict]:
    arch, model = task
    C, recs, off_all = _W["C"], _W["recs"], _W["off_all"]
    pk_a, pk_b, split_plans = _W["pk_a"], _W["pk_b"], _W["split_plans"]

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
        h: [C.build_curves_n1(C.gather_subset_scores(fp_scores, tr_pk), tr_pk) for tr_pk, _ in split_plans[h]["folds_5"]]
        for h in ("A", "B")
    }
    cur_fit = {
        h: {
            sn: C.build_curves_n1(C.gather_subset_scores(fp_scores, sp["fit_pk"]), sp["fit_pk"])
            for sn, sp in split_plans[h]["hold_splits"].items()
        }
        for h in ("A", "B")
    }

    rows = []
    for dname, cal_h, cal_pk, ev_pk in (("A->B", "A", pk_a, pk_b), ("B->A", "B", pk_b, pk_a)):
        H_cal = float(cal_pk["hours"])
        fp_cur = cur_full[cal_h]

        for B in BUDGETS:
            cap_nom = max(15, int(math.floor(B * H_cal)))
            qmax_nom = 2 * (cap_nom // 15)

            js_nom = COM.dp_solve_curves(fp_cur, cap_nom, qmax_nom)
            ev = eval_subset(fp_scores, ev_pk, recs, off_all, js_nom, C)
            rows.append(dict(
                arch=arch, model=model, dir=dname, B=B, method="Nominal",
                Beff=round(cap_nom / H_cal, 3), hits1=ev["hits1"], fa=ev["fa"],
                fah=round(ev["fah"], 4), over=int(ev["fah"] > B), cov=round(100.0 * ev["cov"], 2), hrs=ev["hrs"],
            ))

            fold_ratios = []
            for v, (tr_pk, va_pk) in enumerate(split_plans[cal_h]["folds_5"]):
                tr_cap = max(15, int(math.floor(B * float(tr_pk["hours"]))))
                tr_js = COM.dp_solve_curves(cur_cv5[cal_h][v], tr_cap, 2 * (tr_cap // 15))
                va_ev = eval_subset(fp_scores, va_pk, recs, off_all, tr_js, C)
                fold_ratios.append(va_ev["fah"] / B)
            r_mean = float(np.mean(fold_ratios))
            r_sd = float(np.std(fold_ratios, ddof=1))
            for mname, tval in (("GCV-UCB90", 1.533206), ("GCV-UCB95", 2.131847)):
                m_fac = max(1.0, r_mean + tval * r_sd / math.sqrt(5.0))
                cap_eff = min(cap_nom, max(15, int(math.floor((B / m_fac) * H_cal))))
                js_u = COM.dp_solve_curves(fp_cur, cap_eff, 2 * (cap_eff // 15))
                ev = eval_subset(fp_scores, ev_pk, recs, off_all, js_u, C)
                rows.append(dict(
                    arch=arch, model=model, dir=dname, B=B, method=mname,
                    Beff=round(cap_eff / H_cal, 3), hits1=ev["hits1"], fa=ev["fa"],
                    fah=round(ev["fah"], 4), over=int(ev["fah"] > B), cov=round(100.0 * ev["cov"], 2), hrs=ev["hrs"],
                ))

            for sname in ("70_30", "50_50"):
                sp = split_plans[cal_h]["hold_splits"][sname]
                H_fit = float(sp["fit_pk"]["hours"])
                hold_grp = sp["hold_grp"]
                n_hold = sp["n_hold_grp"]
                t95 = t_crit_95(n_hold - 1)
                fcur = cur_fit[cal_h][sname]

                chosen_crc3 = chosen_crc2 = chosen_hucb = None
                chosen_hucb_lam = LAMBDA_GRID[-1]
                last_js = None

                for lam in LAMBDA_GRID:
                    fcap = max(15, int(math.floor(lam * B * H_fit)))
                    js_lam = COM.dp_solve_curves(fcur, fcap, 2 * (fcap // 15))
                    last_js = js_lam
                    fa_g, hrs_g, _, _ = eval_group_counts(fp_scores, recs, off_all, hold_grp, js_lam, C)
                    fa_arr = np.array(fa_g, dtype=np.float64)
                    hrs_arr = np.array(hrs_g, dtype=np.float64)
                    rates_g = fa_arr / hrs_arr
                    H_hold = float(np.sum(hrs_arr))
                    H_bar = H_hold / n_hold

                    if chosen_crc3 is None:
                        lmax3 = 3.0 * B
                        r_crc3 = (float(np.sum(hrs_arr * np.minimum(lmax3, rates_g))) + H_bar * lmax3) / (H_hold + H_bar)
                        if r_crc3 <= B:
                            chosen_crc3 = (lam, js_lam)
                    if chosen_crc2 is None:
                        lmax2 = 2.0 * B
                        r_crc2 = (float(np.sum(hrs_arr * np.minimum(lmax2, rates_g))) + H_bar * lmax2) / (H_hold + H_bar)
                        if r_crc2 <= B:
                            chosen_crc2 = (lam, js_lam)
                    if chosen_hucb is None:
                        exc = fa_arr - B * hrs_arr
                        if float(np.mean(exc)) + t95 * float(np.std(exc, ddof=1)) / math.sqrt(n_hold) <= 0.0:
                            chosen_hucb = (lam, js_lam)
                            chosen_hucb_lam = lam
                    if chosen_crc3 and chosen_crc2 and chosen_hucb:
                        break

                chosen_crc3 = chosen_crc3 or (LAMBDA_GRID[-1], last_js)
                chosen_crc2 = chosen_crc2 or (LAMBDA_GRID[-1], last_js)
                chosen_hucb = chosen_hucb or (LAMBDA_GRID[-1], last_js)

                for tag, (lam_sel, js_sel) in (
                    (f"SplitCRC-3B-{sname}", chosen_crc3),
                    (f"SplitCRC-2B-{sname}", chosen_crc2),
                    (f"SplitHoldout-UCB95-{sname}", chosen_hucb),
                ):
                    ev = eval_subset(fp_scores, ev_pk, recs, off_all, js_sel, C)
                    rows.append(dict(
                        arch=arch, model=model, dir=dname, B=B, method=tag,
                        Beff=round(lam_sel * B, 3), hits1=ev["hits1"], fa=ev["fa"],
                        fah=round(ev["fah"], 4), over=int(ev["fah"] > B), cov=round(100.0 * ev["cov"], 2), hrs=ev["hrs"],
                    ))

                cap_rf = min(cap_nom, max(15, int(math.floor(chosen_hucb_lam * B * H_cal))))
                js_rf = COM.dp_solve_curves(fp_cur, cap_rf, 2 * (cap_rf // 15))
                ev = eval_subset(fp_scores, ev_pk, recs, off_all, js_rf, C)
                rows.append(dict(
                    arch=arch, model=model, dir=dname, B=B, method=f"SplitHoldout-UCB95-Refit-{sname}",
                    Beff=round(cap_rf / H_cal, 3), hits1=ev["hits1"], fa=ev["fa"],
                    fah=round(ev["fah"], 4), over=int(ev["fah"] > B), cov=round(100.0 * ev["cov"], 2), hrs=ev["hrs"],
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
            print(f"  [Exp B1] {done_i}/{len(tasks)} models done ({time.time() - t0:.1f}s)", flush=True)

    with (EXP_B1_OUT / "exp_b1_per_fold.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary_rows = []
    for subset_name, b_set in (("All_B10_60", set(BUDGETS)), ("B20_30", {20, 30}), ("B30", {30})):
        grouped = defaultdict(list)
        for r in rows:
            if r["B"] in b_set:
                grouped[(r["arch"], r["method"])].append(r)
        for (arch, method), g in sorted(grouped.items()):
            n_folds = len(g)
            over_pct = 100.0 * sum(x["over"] for x in g) / n_folds
            by_mb = defaultdict(lambda: [0, 0, 0.0, 0.0])
            for x in g:
                k = (x["model"], x["B"])
                by_mb[k][0] += x["hits1"]
                by_mb[k][1] += x["fa"]
                by_mb[k][2] += x["hrs"]
                by_mb[k][3] += x["cov"] / 2.0
            summary_rows.append(dict(
                subset=subset_name, arch=arch, method=method, n_folds=n_folds,
                over_pct=round(over_pct, 2),
                R1_pct=round(float(np.mean([100.0 * v[0] / eligible_total for v in by_mb.values()])), 2),
                FAh=round(float(np.mean([v[1] / v[2] for v in by_mb.values()])), 2),
                Cov_pct=round(float(np.mean([v[3] for v in by_mb.values()])), 2),
                Beff=round(float(np.mean([x["Beff"] for x in g])), 2),
            ))

    with (EXP_B1_OUT / "exp_b1_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    (EXP_B1_OUT / "exp_b1_summary.json").write_text(
        json.dumps(dict(elapsed_s=round(time.time() - t0, 2), n_rows=len(rows), summary=summary_rows), indent=2),
        encoding="utf-8",
    )
    print(f"\nDone in {time.time() - t0:.1f}s ({len(rows)} rows)")
    for sub in ("All_B10_60", "B30"):
        print(f"\n=== {sub} ===")
        for s in summary_rows:
            if s["subset"] == sub:
                print(
                    f"{s['arch']:10s} {s['method']:30s} | Over={s['over_pct']:5.1f}% | "
                    f"R@1s={s['R1_pct']:5.2f}% | FA/h={s['FAh']:5.2f} | Cov={s['Cov_pct']:4.1f}% | Beff={s['Beff']:5.2f}"
                )


if __name__ == "__main__":
    main()
