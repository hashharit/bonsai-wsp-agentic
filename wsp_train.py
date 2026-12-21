"""Multi-layer Hadamard SwiGLU + Norm Adam Weight-Space Trainer (Zero benchmark leakage, anchor-regularized)."""
import json
import math
import struct
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
CANDS = ROOT / "candidates"
PROBES = ROOT / "probes"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
from runner import ATOMIC_GGUF, LOCAL_AI, run_guarded_native, snapshot
from wsp_tools import (
    PTQ_BLOCK_BYTES,
    PTQ_GROUP,
    PTQ_SCALE_OFFSET,
    SCALAR_FORMATS,
    _scalar,
    _string,
    build_cow_patch,
    dequantize_ptq1_0,
    read_gguf_layout,
)
from agentic_bench import FRONTIER_GGUF


def read_hadamard_signs(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF" and _scalar(f, "I") == 3
        nt, nk = _scalar(f, "Q"), _scalar(f, "Q")
        for _ in range(nk):
            k = _string(f).decode()
            kind = _scalar(f, "I")
            if kind == 8:
                _string(f)
            elif kind != 9:
                _scalar(f, SCALAR_FORMATS[kind])
            else:
                it, cnt = _scalar(f, "I"), _scalar(f, "Q")
                if k == "prism.hadamard.sign_values":
                    return np.array([_scalar(f, SCALAR_FORMATS[it]) for _ in range(cnt)], dtype=np.float32)
                elif it == 8:
                    for _ in range(cnt):
                        _string(f)
                else:
                    f.seek(cnt * struct.calcsize("<" + SCALAR_FORMATS[it]), 1)
    raise RuntimeError("prism.hadamard.sign_values missing")


def fwht_1024(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    h = 1
    while h < 1024:
        y = y.reshape(*x.shape[:-1], -1, 2, h)
        y = np.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], axis=-2).reshape(*x.shape)
        h *= 2
    return y / np.sqrt(1024.0)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * w


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def load_ptq(fp, tinfo: dict, rows: int, cols: int) -> np.ndarray:
    bpr = (cols // PTQ_GROUP) * PTQ_BLOCK_BYTES
    fp.seek(tinfo["offset"])
    return dequantize_ptq1_0(fp.read(rows * bpr), rows * cols).reshape(rows, cols)


def run_probe_extract(model_path: Path, tag: str, layers: list[int]):
    pref = PROBES / f"wsp_{tag}"
    layer_names = [f"l_out-{L}" for L in layers] + [f"ffn_out-{L}" for L in layers] + ["result_norm"]
    if not pref.with_suffix(".f32").exists():
        run_guarded_native(
            [str(ROOT / "multi_probe"), str(model_path), str(CORPUS / "wsp_corpus.tsv"),
             ",".join(layer_names), str(CORPUS / "wsp_vocab.txt"), str(pref)],
            model_path, ROOT / "logs" / f"probe_{tag}.log", timeout=420,
        )
    return pref


def load_probe_data(pref: Path):
    meta_corpus = json.loads((CORPUS / "wsp_meta.json").read_text())
    row_meta = {r["id"]: r for r in meta_corpus["rows"]}
    cand_ids = meta_corpus["cand_ids"]

    tnames = pref.with_suffix(".tensors.tsv").read_text().splitlines()
    tidx = {n: j for j, n in enumerate(tnames)}
    pos_lines = [l.split("\t") for l in pref.with_suffix(".positions.tsv").read_text().splitlines()]
    N = len(pos_lines)
    T = len(tnames)
    feats = np.memmap(pref.with_suffix(".f32"), mode="r", dtype="<f4", shape=(N, T, 5120))
    cand_logits = np.fromfile(pref.with_suffix(".logits.f32"), dtype="<f4").reshape(N, len(cand_ids))

    pids = [p[0] for p in pos_lines]
    pos_in_ep = np.array([int(p[1]) for p in pos_lines], dtype=np.int32)
    target_tok = np.array([int(p[2]) for p in pos_lines], dtype=np.int32)
    target_logit = np.array([float(p[3]) for p in pos_lines], dtype=np.float32)
    lse = np.array([float(p[4]) for p in pos_lines], dtype=np.float32)

    split = np.array([row_meta[p]["split"] for p in pids])
    kind = np.array([row_meta[p]["kind"] for p in pids])
    neg_id = np.array([row_meta[p]["neg_id"] for p in pids], dtype=np.int32)
    return tidx, feats, cand_ids, cand_logits, pos_in_ep, target_tok, target_logit, lse, split, kind, neg_id


def train_outer_epoch(base_model: Path, tag: str, out_model: Path, *,
                      train_layers=(48, 50, 52, 54, 56, 58, 59, 60, 61, 62, 63),
                      steps=180, lr=0.015, l2_reg=2e-3, max_scale_log=0.22):
    t0 = time.monotonic()
    # Capture L_prev through 63 (need L_min-1..63 or L_out-L - ffn_out-L already avoids needing L-1!)
    pref = run_probe_extract(base_model, tag, list(train_layers))
    tidx, feats, cand_ids, cand_logits, pos_in_ep, target_tok, target_logit, lse, split, kind, neg_id = load_probe_data(pref)
    N = len(target_tok)
    print(f"[{tag}] Loaded {N} positions ({(split=='train').sum()} train, {(split=='val').sum()} val)", flush=True)

    lay = read_gguf_layout(base_model)
    signs = read_hadamard_signs(base_model)
    s5120 = signs[:5120]
    s17408 = signs[11264:28672]

    # Precompute unique target + negative vocab residual vectors W_out_std[tok]
    uniq_toks = sorted(set(target_tok.tolist()) | set(x for x in neg_id.tolist() if x >= 0))
    tok_to_u = {t: i for i, t in enumerate(uniq_toks)}
    bpr_out = (5120 // PTQ_GROUP) * PTQ_BLOCK_BYTES
    out_t = lay["tensors"]["output.weight"]

    with base_model.open("rb") as fp:
        onorm_t = lay["tensors"]["output_norm.weight"]
        fp.seek(onorm_t["offset"])
        onorm = np.frombuffer(fp.read(onorm_t["size"]), dtype="<f4").copy()

        W_u = np.zeros((len(uniq_toks), 5120), dtype=np.float32)
        for idx_u, tid in enumerate(uniq_toks):
            fp.seek(out_t["offset"] + tid * bpr_out)
            wh = dequantize_ptq1_0(fp.read(bpr_out), 5120)
            W_u[idx_u] = fwht_1024(wh.reshape(5, 1024)).reshape(5120) * s5120

    u_tgt = np.array([tok_to_u[t] for t in target_tok], dtype=np.int32)
    cand_map = {t: j for j, t in enumerate(cand_ids)}
    has_neg = (neg_id >= 0) & (pos_in_ep == 0)
    u_neg = np.array([tok_to_u[t] if t >= 0 else 0 for t in neg_id], dtype=np.int32)
    base_neg_logit = np.array([cand_logits[i, cand_map[neg_id[i]]] if has_neg[i] else 0.0 for i in range(N)], dtype=np.float32)

    # Precompute output_norm sensitivity vectors and base l_out-63 RMS
    l63 = np.array(feats[:, tidx["l_out-63"], :], dtype=np.float32)
    rn_base = np.array(feats[:, tidx["result_norm"], :], dtype=np.float32)
    rms63 = np.sqrt(np.mean(l63 * l63, axis=-1, keepdims=True) + 1e-6).astype(np.float32)

    # Verify exact logit formula at pos 0: dot(rn_base[i], W_u[u_tgt[i]]) == target_logit[i]
    chk = (rn_base[:20] * W_u[u_tgt[:20]]).sum(-1)
    assert np.max(np.abs(chk - target_logit[:20])) < 0.05, f"Logit check err={np.max(np.abs(chk - target_logit[:20]))}"

    # Precompute layer H_mid (N, 17408) AND W_down_std for each layer in train_layers, one layer at a time!
    # Also project W_down_std directly to residual/target subspace OR store exact float16 H_mid & float32 W_down_std?
    # Note 11 layers * N(1500) * 17408 * 2 bytes = ~570 MB in float16 -> easily fits in 36 GiB!
    # Even better: keep H_mid as float16, W_down_std as float32 (~350MB * 11 = 3.8GB? Better: precompute BOTH
    # gradient projection onto unique vocab? No, W_u is N-indexed per step -> compute dl63 in 5120 dim!).
    # 11 layers * 5120 * 17408 * 2 bytes (f16) = 1.96 GB total, fast numpy BLAS on M3!
    layer_h = {}
    layer_wd = {}
    with base_model.open("rb") as fp:
        for L in train_layers:
            pn_t = lay["tensors"][f"blk.{L}.post_attention_norm.weight"]
            fp.seek(pn_t["offset"])
            pnorm = np.frombuffer(fp.read(pn_t["size"]), dtype="<f4").copy()
            x_in = np.array(feats[:, tidx[f"l_out-{L}"], :], dtype=np.float32) - np.array(feats[:, tidx[f"ffn_out-{L}"], :], dtype=np.float32)
            x_norm = rmsnorm(x_in, pnorm)
            x_had = fwht_1024((x_norm * s5120[None, :]).reshape(N, 5, 1024)).reshape(N, 5120)

            Wg = load_ptq(fp, lay["tensors"][f"blk.{L}.ffn_gate.weight"], 17408, 5120)
            Wu = load_ptq(fp, lay["tensors"][f"blk.{L}.ffn_up.weight"], 17408, 5120)
            Wd = load_ptq(fp, lay["tensors"][f"blk.{L}.ffn_down.weight"], 5120, 17408)

            g = x_had @ Wg.T
            u = x_had @ Wu.T
            hm = (g * sigmoid(g)) * u
            # Verify reconstruction on sample 0
            hm0_h = fwht_1024((hm[0] * s17408).reshape(17, 1024)).reshape(17408)
            f0 = Wd @ hm0_h
            f0_true = feats[0, tidx[f"ffn_out-{L}"], :]
            cos0 = float(np.dot(f0, f0_true) / (np.linalg.norm(f0) * np.linalg.norm(f0_true) + 1e-8))
            assert cos0 > 0.999, f"L{L} rec_cos={cos0}"

            Wd_std = (fwht_1024(Wd.reshape(5120, 17, 1024)).reshape(5120, 17408) * s17408[None, :]).astype(np.float32)
            layer_h[L] = hm.astype(np.float32)
            layer_wd[L] = Wd_std
            print(f"  Precomputed L{L}: cos={cos0:.5f}", flush=True)

    # Train/Val sample masks & weights
    is_tr = (split == "train")
    is_va = (split == "val")
    is_anchor = (kind == "anchor")
    # Per-token weight: higher weight on first decision tokens (pos==0) and agentic non-duplication, steady anchor weight
    sample_w = np.ones(N, dtype=np.float32)
    sample_w[pos_in_ep == 0] = 3.0
    sample_w[is_anchor] = 1.5  # strong anchor preservation!

    tr_idx = np.where(is_tr)[0]
    va_idx = np.where(is_va)[0]

    # Trainable continuous parameters (exact linearized residual around operating point):
    # theta_onorm: (5120,) log scale of output_norm
    # theta_ffn[L]: (17408,) log scale of row scales in blk.L.ffn_up.weight
    theta_onorm = np.zeros(5120, dtype=np.float32)
    theta_ffn = {L: np.zeros(17408, dtype=np.float32) for L in train_layers}

    # Adam states
    m_o, v_o = np.zeros_like(theta_onorm), np.zeros_like(theta_onorm)
    m_f = {L: np.zeros(17408, dtype=np.float32) for L in train_layers}
    v_f = {L: np.zeros(17408, dtype=np.float32) for L in train_layers}

    W_tgt = W_u[u_tgt]   # (N, 5120)
    W_neg = W_u[u_neg]   # (N, 5120)

    def eval_split(idxs, th_o, th_f):
        # Compute new delta_rn for idxs
        dl63 = np.zeros((len(idxs), 5120), dtype=np.float32)
        for L in train_layers:
            dm = ((np.exp(th_f[L]) - 1.0)[None, :] * layer_h[L][idxs])
            dl63 += dm @ layer_wd[L].T
        l63_new = l63[idxs] + dl63
        rms_new = np.sqrt(np.mean(l63_new * l63_new, axis=-1, keepdims=True) + 1e-6)
        rn_new = (l63_new / rms_new) * (onorm[None, :] * np.exp(th_o)[None, :])
        drn = rn_new - rn_base[idxs]

        dtgt = (drn * W_tgt[idxs]).sum(-1)
        new_tgt = target_logit[idxs] + dtgt
        m_neg = has_neg[idxs]
        margin_loss = 0.0
        if m_neg.any():
            dneg = (drn[m_neg] * W_neg[idxs][m_neg]).sum(-1)
            new_neg = base_neg_logit[idxs][m_neg] + dneg
            gap = new_tgt[m_neg] - new_neg
            margin_loss = float(np.maximum(0.0, 2.5 - gap).mean())

        anch = is_anchor[idxs]
        anch_drift = float(np.mean((drn[anch]) ** 2)) if anch.any() else 0.0
        non_anch = ~anch
        nll_gain = float(((new_tgt[non_anch] - lse[idxs][non_anch]) * sample_w[idxs][non_anch]).mean() / sample_w[idxs][non_anch].mean())
        return {
            "non_anch_score": round(nll_gain, 4),
            "margin_loss": round(margin_loss, 4),
            "anch_drift": round(anch_drift, 4),
            "anch_tgt_gain": round(float(dtgt[anch].mean()) if anch.any() else 0.0, 4),
        }

    base_va = eval_split(va_idx, theta_onorm, theta_ffn)
    print(f"Baseline VAL: {base_va}", flush=True)

    best_obj = -1e9
    best_params = None
    best_step = 0
    rng = np.random.default_rng(42)

    for step in range(1, steps + 1):
        # Minibatch 256 (always include contrastive pos==0 rows + anchors + random trajectories)
        b = rng.choice(tr_idx, size=min(256, len(tr_idx)), replace=False)
        dl63 = np.zeros((len(b), 5120), dtype=np.float32)
        for L in train_layers:
            dm = (np.exp(theta_ffn[L]) - 1.0)[None, :] * layer_h[L][b]
            dl63 += dm @ layer_wd[L].T

        l63_new = l63[b] + dl63
        rms_new = np.sqrt(np.mean(l63_new * l63_new, axis=-1, keepdims=True) + 1e-6)
        onorm_eff = onorm * np.exp(theta_onorm)
        rn_new = (l63_new / rms_new) * onorm_eff[None, :]
        drn = rn_new - rn_base[b]

        # Gradient on rn_new:
        # 1) Maximize target logit relative to lse (with saturation via sigmoid((lse - new_tgt)) so already-confident tokens don't over-blow!)
        dtgt = (drn * W_tgt[b]).sum(-1)
        new_tgt = target_logit[b] + dtgt
        prob_err = sigmoid(lse[b] - new_tgt)  # ~1 when target is unlikely, ~0 when top1!
        eff_w = sample_w[b].copy()
        anch_m = is_anchor[b]
        if anch_m.any():
            eff_w[anch_m] *= 4.0
        w_nll = (prob_err * eff_w) / len(b)
        g_rn = -w_nll[:, None] * W_tgt[b]

        # 2) Margin hinge loss on contrastive neg tokens at pos==0
        m_neg = has_neg[b]
        if m_neg.any():
            dneg = (drn[m_neg] * W_neg[b][m_neg]).sum(-1)
            new_neg = base_neg_logit[b][m_neg] + dneg
            viol = (2.5 - (new_tgt[m_neg] - new_neg)) > 0
            if viol.any():
                # Push up W_tgt, push down W_neg
                idx_m = np.where(m_neg)[0][viol]
                scale_m = 4.0 / len(b)
                g_rn[idx_m] += scale_m * (W_neg[b][idx_m] - W_tgt[b][idx_m])

        # 3) Strong KL/MSE + anti-drop preservation on general STEM anchors!
        if anch_m.any():
            g_rn[anch_m] += (0.80 / anch_m.sum()) * drn[anch_m]
            drop = dtgt[anch_m] < 0.0
            if drop.any():
                idx_a = np.where(anch_m)[0][drop]
                g_rn[idx_a] -= (3.0 / anch_m.sum()) * W_tgt[b][idx_a]

        # Backprop g_rn -> theta_onorm & dl63 (ignoring d(rms) minor cross-term OR exact RMS Jacobian!):
        g_onorm = (g_rn * rn_new).sum(0) + l2_reg * theta_onorm
        g_xnorm = g_rn * (onorm_eff[None, :] / rms_new)
        # Exact RMSNorm input gradient: g_x = g_xnorm - rn_unscaled * mean(g_xnorm * rn_unscaled)
        rn_un = l63_new / rms_new
        g_l63 = g_xnorm - rn_un * np.mean(g_xnorm * rn_un, axis=-1, keepdims=True)

        # Update theta_onorm via Adam
        lr_s = lr * 0.5 * (1.0 + math.cos(math.pi * step / steps))
        m_o = 0.9 * m_o + 0.1 * g_onorm
        v_o = 0.999 * v_o + 0.001 * (g_onorm ** 2)
        m_o_hat = m_o / (1.0 - 0.9 ** step)
        v_o_hat = v_o / (1.0 - 0.999 ** step)
        theta_onorm = np.clip(theta_onorm - (lr_s * 0.6) * m_o_hat / (np.sqrt(v_o_hat) + 1e-8), -0.15, 0.15)

        # Backprop g_l63 -> each layer theta_ffn[L]
        for L in train_layers:
            g_dm = g_l63 @ layer_wd[L]  # (len(b), 17408)
            exp_th = np.exp(theta_ffn[L])
            g_th = (g_dm * layer_h[L][b]).sum(0) * exp_th + l2_reg * theta_ffn[L]
            m_f[L] = 0.9 * m_f[L] + 0.1 * g_th
            v_f[L] = 0.999 * v_f[L] + 0.001 * (g_th ** 2)
            mh = m_f[L] / (1.0 - 0.9 ** step)
            vh = v_f[L] / (1.0 - 0.999 ** step)
            theta_ffn[L] = np.clip(theta_ffn[L] - lr_s * mh / (np.sqrt(vh) + 1e-8), -max_scale_log, max_scale_log)

        if step % 20 == 0 or step == steps:
            va = eval_split(va_idx, theta_onorm, theta_ffn)
            obj = va["non_anch_score"] - 2.0 * va["margin_loss"] - 0.25 * va["anch_drift"] + 0.5 * va["anch_tgt_gain"]
            print(f"  step={step:3d} VAL={va} obj={obj:+.4f}", flush=True)
            if obj > best_obj:
                best_obj = obj
                best_step = step
                best_params = (theta_onorm.copy(), {L: theta_ffn[L].copy() for L in train_layers})

    del layer_h, layer_wd, feats
    import gc
    gc.collect()
    assert best_params is not None
    th_o_best, th_f_best = best_params
    print(f"Selected best VAL at step {best_step} (obj={best_obj:+.4f}) in {time.monotonic()-t0:.1f}s", flush=True)

    # Apply ONLY meaningful changes (|theta| > 0.015) cleanly into APFS CoW GGUF
    def patch_fn(fp, layout):
        meta = {"best_step": best_step, "val_obj": round(best_obj, 4), "layers": {}}
        # 1) output_norm.weight
        on_t = layout["tensors"]["output_norm.weight"]
        fp.seek(on_t["offset"])
        arr_o = np.frombuffer(fp.read(on_t["size"]), dtype="<f4").copy()
        mult_o = np.exp(th_o_best)
        arr_o *= mult_o
        fp.seek(on_t["offset"])
        fp.write(arr_o.astype("<f4").tobytes())
        meta["output_norm_max_pct"] = round(float(np.max(np.abs(mult_o - 1.0)) * 100), 2)

        # 2) FP16 block scales in blk.L.ffn_up.weight (vectorized, zero trit flips!)
        n_blk = 5120 // PTQ_GROUP  # 40
        for L in train_layers:
            mults = np.exp(th_f_best[L]).astype(np.float32)
            active = np.where(np.abs(mults - 1.0) > 0.015)[0]
            if len(active) == 0:
                continue
            t = layout["tensors"][f"blk.{L}.ffn_up.weight"]
            fp.seek(t["offset"])
            raw = bytearray(fp.read(t["size"]))
            view = np.frombuffer(raw, dtype=np.uint8).reshape(17408, n_blk, PTQ_BLOCK_BYTES)
            sc = view[active, :, PTQ_SCALE_OFFSET:PTQ_SCALE_OFFSET + 2].copy().view("<f2").reshape(len(active), n_blk).astype(np.float32)
            sc_new = (sc * mults[active, None]).astype("<f2")
            view[active, :, PTQ_SCALE_OFFSET:PTQ_SCALE_OFFSET + 2] = sc_new.view(np.uint8).reshape(len(active), n_blk, 2)
            fp.seek(t["offset"])
            fp.write(raw)
            meta["layers"][f"blk.{L}.ffn_up"] = {"edited_neurons": int(len(active)), "max_mult": round(float(mults.max()), 3), "min_mult": round(float(mults.min()), 3)}
        return meta

    info = build_cow_patch(base_model, out_model, patch_fn, f"WSP-Train SwiGLU+Norm ({tag} -> step {best_step})")
    print(f"Patched {out_model.name}: {info['changed_bytes']:,} bytes changed across {len(info['changed_tensors'])} tensors.", flush=True)
    return out_model


if __name__ == "__main__":
    import gc, subprocess
    from runner import RELEASE_CACHE, release_other_caches
    mode = sys.argv[1] if len(sys.argv) > 1 else "ep1"
    v2a = CANDS / "wsp_tr_v2a.gguf"
    v2b = CANDS / "wsp_tr_v2b.gguf"
    if mode in ("ep1", "both"):
        train_outer_epoch(FRONTIER_GGUF, "ep0", v2a, steps=100, lr=0.010, l2_reg=0.025, max_scale_log=0.14)
        gc.collect()
        release_other_caches(Path("/nonexistent_release_all"))
    if mode in ("ep2", "both"):
        release_other_caches(v2a)
        train_outer_epoch(v2a, "v2a", v2b, steps=100, lr=0.007, l2_reg=0.030, max_scale_log=0.10)
