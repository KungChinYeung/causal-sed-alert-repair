#!/usr/bin/env python3
"""Shared pure-CPU TRAIN-val utilities and strict audit guard for experiments/aa_deployment_v1/."""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path("/home/kungchinyeung/research/sed-alert-lab").resolve()
EXP_V2 = ROOT / "experiments/spl_upgrade_v2"
OUT = ROOT / "experiments/aa_deployment_v1"
CACHE_CRNN_FP32 = OUT / "cache_crnn_fp32"
for d in (OUT, CACHE_CRNN_FP32):
    d.mkdir(parents=True, exist_ok=True)

os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="",
)
sys.dont_write_bytecode = True

_GUARD_INSTALLED = False


def install_guard() -> None:
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return
    banned = [
        (ROOT / p).resolve()
        for p in (
            "E2_FORMAL",
            "E2_SETUP",
            "data/E2_realdesed_DEV",
            "data/realdesed/validation",
            "data/realdesed/test",
            "experiments/spl_upgrade_v2/step5_dev_locked",
            "experiments/spl_upgrade_v2/step6_test_locked",
        )
    ]
    allowed_out = OUT.resolve()

    def _audit(event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if not p.is_relative_to(ROOT) or "site-packages" in p.parts:
            return
        pl = [x.lower() for x in p.parts]
        if any(p.is_relative_to(b) for b in banned) or (
            not p.is_relative_to(allowed_out)
            and any(x in ("e2_formal", "step5_dev_locked", "step6_test_locked", "test", "validation") for x in pl)
        ):
            raise PermissionError(f"Blocked forbidden TEST/DEV access: {p}")
        mode = args[1] if len(args) > 1 else "r"
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        )
        if writing and not p.is_relative_to(allowed_out):
            raise PermissionError(f"Blocked write outside {allowed_out}: {p}")

    sys.addaudithook(_audit)
    _GUARD_INSTALLED = True


install_guard()

import numpy as np

GRU_GROUPS = ("C0", "D4", "EBCE1", "C1_CONT")
SEEDS = (20261014, 20261015, 20261016)
GRU_MODELS = tuple(f"s{s}_{g}" for g in GRU_GROUPS for s in SEEDS)
CRNN_MODELS = tuple(f"crnn_s{s}_{arm}" for arm in ("BCE", "EBCE1") for s in SEEDS)


def load_module(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sigmoid64(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z64)
    pos = z64 >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z64[pos]))
    ez = np.exp(z64[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def classify_alerts(r: dict, mask: np.ndarray) -> tuple[dict[tuple[int, int], str], set[int]]:
    """Exact copy of run_step2a_layerwise_quant.classify_alerts."""
    cats = {}
    seen = set()
    timely_eps = set()
    for t, k in zip(*np.nonzero(mask)):
        t_i, k_i = int(t), int(k)
        ep = int(r["episode_at"][t_i, k_i])
        if ep < 0:
            cats[(t_i, k_i)] = "fa"
        elif r["censored_at"][t_i, k_i]:
            cats[(t_i, k_i)] = "censored"
        elif ep in seen:
            cats[(t_i, k_i)] = "duplicate"
        else:
            seen.add(ep)
            if bool(int(r["timely_at"][t_i, k_i]) & 2):
                cats[(t_i, k_i)] = "timely_hit"
                timely_eps.add(ep)
            else:
                cats[(t_i, k_i)] = "late_hit"
    return cats, timely_eps


def infer_split_crnn(conv_onnx: Path, gru_onnx: Path, features: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact copy of run_step4_crnn_audit.infer_split_crnn (CPU single-thread ORT)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s_conv = ort.InferenceSession(str(conv_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    s_gru = ort.InferenceSession(str(gru_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    t0 = time.perf_counter()
    out = np.empty((len(features), 15), np.float32)
    zero_h = np.zeros((1, 1, 128), np.float32)
    ov_g = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 1, 160), np.float32), "cpu", 0)
    ov_h0 = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 1, 128), np.float32), "cpu", 0)
    ov_h1 = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 1, 128), np.float32), "cpu", 0)
    ov_y = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 1, 15), np.float32), "cpu", 0)

    iob0 = s_gru.io_binding()
    iob0.bind_ortvalue_input("g_in", ov_g)
    iob0.bind_ortvalue_input("hidden", ov_h0)
    iob0.bind_ortvalue_output("logits", ov_y)
    iob0.bind_ortvalue_output("hidden_out", ov_h1)

    iob1 = s_gru.io_binding()
    iob1.bind_ortvalue_input("g_in", ov_g)
    iob1.bind_ortvalue_input("hidden", ov_h1)
    iob1.bind_ortvalue_output("logits", ov_y)
    iob1.bind_ortvalue_output("hidden_out", ov_h0)

    y_view = ov_y.numpy()
    for a, b in zip(offsets[:-1], offsets[1:]):
        a_i, b_i = int(a), int(b)
        x_clip = np.ascontiguousarray(features[a_i:b_i], np.float32).reshape(1, 1, b_i - a_i, 40)
        g_seq = s_conv.run(None, {"x": x_clip})[0][0]
        g_view = np.ascontiguousarray(g_seq, np.float32).reshape(-1, 1, 1, 160)
        ov_h0.update_inplace(zero_h)
        parity = 0
        for t in range(b_i - a_i):
            ov_g.update_inplace(g_view[t])
            s_gru.run_with_iobinding(iob0 if parity == 0 else iob1)
            out[a_i + t] = y_view[0, 0]
            parity ^= 1
    return out, time.perf_counter() - t0


def ensure_crnn_fp32_cache(off_all: np.ndarray) -> None:
    onnx_dir = EXP_V2 / "step4_crnn_audit/onnx_fp32"
    missing = [m for m in CRNN_MODELS if not (CACHE_CRNN_FP32 / f"{m}_fp32.npy").exists()]
    if not missing:
        return
    tv_features = np.ascontiguousarray(
        np.load(ROOT / "runs/D1E1_PRACTICAL_V1/trainval_inputs.npz")["features"], np.float32
    )
    for m in missing:
        cp = CACHE_CRNN_FP32 / f"{m}_fp32.npy"
        fp_logits, dt = infer_split_crnn(
            onnx_dir / f"{m}_conv_fp32.onnx",
            onnx_dir / f"{m}_gru_fp32.onnx",
            tv_features,
            off_all,
        )
        np.save(cp, fp_logits.astype(np.float32))
        print(f"[cached] {cp.name} shape={fp_logits.shape} ({dt:.2f}s)", flush=True)


def exact_weighted_dp(opts_per_class: list[list[tuple[int, float, int]]], cap: int) -> list[int]:
    """Exact MCKP DP maximizing (sum val, -sum f, tuple(j))."""
    dp: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for opts in opts_per_class:
        ndp: dict[int, tuple[float, tuple[int, ...]]] = {}
        for u_prev, (v_prev, path_prev) in dp.items():
            for f, v, j in opts:
                u = u_prev + f
                if u > cap:
                    continue
                cand = (v_prev + v, path_prev + (j,))
                cur = ndp.get(u)
                if cur is None or cand > cur:
                    ndp[u] = cand
        dp = ndp
    assert dp, "Infeasible DP!"
    _, (_, best_path) = max(dp.items(), key=lambda kv: (kv[1][0], -kv[0], kv[1][1]))
    return list(best_path)


def exact_tuple_dp(opts_per_class: list[list[tuple[int, tuple, int]]], cap: int) -> list[int]:
    """Exact MCKP DP maximizing lexicographic numeric tuple (primary, secondary), then (-u, tuple(j))."""
    dp: dict[int, tuple[tuple[float, float], tuple[int, ...]]] = {0: ((0.0, 0.0), ())}
    for opts in opts_per_class:
        ndp: dict[int, tuple[tuple[float, float], tuple[int, ...]]] = {}
        for u_prev, ((p_prev, s_prev), path_prev) in dp.items():
            for f, (p_v, s_v), j in opts:
                u = u_prev + f
                if u > cap:
                    continue
                cand = ((p_prev + p_v, s_prev + s_v), path_prev + (j,))
                cur = ndp.get(u)
                if cur is None or cand > cur:
                    ndp[u] = cand
        dp = ndp
    assert dp, "Infeasible DP!"
    _, (_, best_path) = max(dp.items(), key=lambda kv: (kv[1][0], -kv[0], kv[1][1]))
    return list(best_path)


def dp_solve_curves(curves: np.ndarray, cap: int, qmax: int) -> list[int]:
    """Exact DP-P solver matching step2b.dp_solve_curves (k2=False)."""
    opts = []
    for k in range(15):
        cc = curves[k]
        bucket: dict[int, tuple[int, int]] = {}
        for j in range(1001):
            f = int(cc[j, 1])
            if f > qmax:
                continue
            h = int(cc[j, 6])
            if f not in bucket or (h, j) > bucket[f]:
                bucket[f] = (h, j)
        opts.append([(f, float(h), j) for f, (h, j) in sorted(bucket.items())])
    return exact_weighted_dp(opts, cap)


def logit_from_j(j: int) -> float:
    """Map grid index j in {1..999} to logit(j/1000); j=0 mapped to logit(0.0005)."""
    if j <= 0:
        p = 0.0005
    elif j >= 1000:
        p = 0.9995
    else:
        p = j / 1000.0
    return math.log(p / (1.0 - p))


_N1_C_SRC = r"""
#include <stdint.h>
void decode_n1_states_c(
    int T,
    const double *scores,
    const double *t_avail,
    const int32_t *js,
    uint8_t *emitted,
    uint8_t *state_code
) {
    for (int k = 0; k < 15; ++k) {
        int j = js[k];
        if (j >= 1000) {
            for (int t = 0; t < T; ++t) {
                emitted[t * 15 + k] = 0;
                state_code[t * 15 + k] = 0;
            }
            continue;
        }
        double th = (double)j / 1000.0;
        int occ = 0;
        double ell = -1e9;
        int has_beta = 0;
        double beta = 0.0;
        for (int t = 0; t < T; ++t) {
            double at = t_avail[t];
            if (occ && has_beta && (at - ell >= 10.0) && (at - beta >= 1.0)) {
                occ = 0;
                has_beta = 0;
            }
            double s = scores[t * 15 + k];
            int idx = t * 15 + k;
            if (!occ) {
                state_code[idx] = 0;
                if (s >= th) {
                    emitted[idx] = 1;
                    occ = 1;
                    ell = at;
                    has_beta = 0;
                } else {
                    emitted[idx] = 0;
                }
            } else {
                emitted[idx] = 0;
                state_code[idx] = (at - ell >= 9.0) ? 2 : 1;
                if (s >= th) {
                    has_beta = 0;
                } else if (!has_beta) {
                    has_beta = 1;
                    beta = at;
                }
            }
        }
    }
}
"""

_N1_LIB = None


def get_n1_clib():
    global _N1_LIB
    if _N1_LIB is not None:
        return _N1_LIB
    import ctypes
    import subprocess

    c_path = OUT / "_n1_states_fast.c"
    so_path = OUT / "_n1_states_fast.so"
    if not so_path.exists():
        c_path.write_text(_N1_C_SRC, encoding="utf-8")
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.decode_n1_states_c.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.decode_n1_states_c.restype = None
    _N1_LIB = lib
    return lib


def decode_n1_states_fast(scores_rec: np.ndarray, rec: dict, js: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """500x faster exact C implementation of N1 trace returning (emitted[T,15], state_code[T,15])."""
    lib = get_n1_clib()
    T = scores_rec.shape[0]
    sc = np.ascontiguousarray(scores_rec, dtype=np.float64)
    ta = np.ascontiguousarray(rec["t_avail"], dtype=np.float64)
    ja = np.ascontiguousarray(js, dtype=np.int32)
    em = np.empty((T, 15), dtype=np.uint8)
    st = np.empty((T, 15), dtype=np.uint8)
    lib.decode_n1_states_c(T, sc.ctypes.data, ta.ctypes.data, ja.ctypes.data, em.ctypes.data, st.ctypes.data)
    return em, st

