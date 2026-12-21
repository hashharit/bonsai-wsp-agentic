"""Hypothesis B: Rank-k Anchor-Orthogonal Ternary PTQ1_0 Matrix Update (trit flips + block scales) on ffn_down."""
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from runner import release_other_caches, run_guarded_native
from wsp_tools import (
    PTQ_BLOCK_BYTES,
    PTQ_GROUP,
    PTQ_SCALE_OFFSET,
    build_cow_patch,
    dequantize_ptq1_0,
    quantize_ptq1_0,
    read_gguf_layout,
)
from wsp_train import (
    CANDS,
    CORPUS,
    PROBES,
    RESULTS,
    fwht_1024,
    load_probe_data,
    load_ptq,
    read_hadamard_signs,
    rmsnorm,
    sigmoid,
)

# Apply on top of winning hyp_a checkpoint if selected, else v2b_ffn
BASE_DEFAULT = CANDS / "hyp_a_a2_ssm_mem_norm.gguf"


def compute_anchor_orthogonal_ternary_updates(base_gguf: Path, probe_pref: Path, layers=(60, 61, 62, 63),
                                              top_blocks_per_layer=800, flips_per_block=4, min_cos=0.38):
    """Compute anchor-orthogonal gradients for ffn_down and re-quantize top PTQ1_0 blocks cleanly."""
    t0 = time.monotonic()
    tidx, feats, cand_ids, cand_logits, p0, tgt_tok, tgt_logit, lse, sp, kd, ng = load_probe_data(probe_pref)
    N = len(tgt_tok)
    lay = read_gguf_layout(base_gguf)
    signs = read_hadamard_signs(base_gguf)
    s5120 = signs[:5120]
    s17408 = signs[11264:28672]

    uniq_toks = sorted(set(tgt_tok.tolist()) | set(x for x in ng.tolist() if x >= 0))
    tok_to_u = {t: i for i, t in enumerate(uniq_toks)}
    cand_map = {t: j for j, t in enumerate(cand_ids)}
    bpr_out = (5120 // PTQ_GROUP) * PTQ_BLOCK_BYTES
    out_t = lay["tensors"]["output.weight"]

    with base_gguf.open("rb") as fp:
        onorm_t = lay["tensors"]["output_norm.weight"]
        fp.seek(onorm_t["offset"])
        onorm = np.frombuffer(fp.read(onorm_t["size"]), dtype="<f4").copy()
        W_u = np.zeros((len(uniq_toks), 5120), dtype=np.float32)
        for iu, tid in enumerate(uniq_toks):
            fp.seek(out_t["offset"] + tid * bpr_out)
            wh = dequantize_ptq1_0(fp.read(bpr_out), 5120)
            W_u[iu] = fwht_1024(wh.reshape(5, 1024)).reshape(5120) * s5120

    u_tgt = np.array([tok_to_u[t] for t in tgt_tok], dtype=np.int32)
    has_neg = (ng >= 0) & (p0 == 0)
    u_neg = np.array([tok_to_u[t] if t >= 0 else 0 for t in ng], dtype=np.int32)

    l63 = np.array(feats[:, tidx["l_out-63"], :], dtype=np.float32)
    rn_base = np.array(feats[:, tidx["result_norm"], :], dtype=np.float32)
    rms63 = np.sqrt(np.mean(l63 * l63, axis=-1, keepdims=True) + 1e-6).astype(np.float32)

    # Exact gradient of agent+margin loss wrt result_norm on TRAIN rows (agent + contrastive)
    tr_agent = (sp == "train") & (kd != "anchor")
    tr_anch = (sp == "train") & (kd == "anchor")
    idx_ag = np.where(tr_agent)[0]
    idx_an = np.where(tr_anch)[0]

    W_t_ag = W_u[u_tgt[idx_ag]]
    prob_err = sigmoid(lse[idx_ag] - tgt_logit[idx_ag])
    w_tok = prob_err.copy()
    w_tok[kd[idx_ag] == "agent_tool"] *= 2.0
    w_tok[kd[idx_ag] == "agent_json"] *= 1.5
    g_rn = (-w_tok[:, None] / len(idx_ag)) * W_t_ag

    # Contrastive hinge boost for near/violated pairs
    m_neg = has_neg[idx_ag]
    if m_neg.any():
        neg_lg = np.array([cand_logits[idx_ag[j], cand_map[ng[idx_ag[j]]]] for j in np.where(m_neg)[0]])
        gap = tgt_logit[idx_ag[m_neg]] - neg_lg
        viol = gap < 3.0
        if viol.any():
            jj = np.where(m_neg)[0][viol]
            g_rn[jj] += (4.0 / len(idx_ag)) * (W_u[u_neg[idx_ag[jj]]] - W_t_ag[jj])

    # Backprop g_rn through final RMSNorm onto l_out-63 -> g_l63
    scaled = g_rn * onorm[None, :]
    dot_xl = (scaled * l63[idx_ag]).sum(axis=-1, keepdims=True)
    sum_l2 = (l63[idx_ag] * l63[idx_ag]).sum(axis=-1, keepdims=True) + 1e-6
    g_l63 = (scaled - l63[idx_ag] * (dot_xl / sum_l2)) / rms63[idx_ag]

    val_agent = (sp == "val") & (kd != "anchor")
    val_anch = (sp == "val") & (kd == "anchor")
    W_u_val_t = W_u[u_tgt]

    planned_patches = {}  # tname -> (bytes, meta)
    with base_gguf.open("rb") as fp:
        for L in layers:
            pn_t = lay["tensors"][f"blk.{L}.post_attention_norm.weight"]
            fp.seek(pn_t["offset"])
            pnorm = np.frombuffer(fp.read(pn_t["size"]), dtype="<f4").copy()
            Wu = load_ptq(fp, lay["tensors"][f"blk.{L}.ffn_up.weight"], 17408, 5120)
            Wg = load_ptq(fp, lay["tensors"][f"blk.{L}.ffn_gate.weight"], 17408, 5120)

            lL = np.array(feats[:, tidx[f"l_out-{L}"], :], dtype=np.float32)
            fL = np.array(feats[:, tidx[f"ffn_out-{L}"], :], dtype=np.float32)
            pre = lL - fL
            xu = rmsnorm(pre, pnorm)
            xu_h = fwht_1024((xu * s5120).reshape(-1, 5, 1024)).reshape(-1, 5120)
            gu = xu_h @ Wg.T
            uu = xu_h @ Wu.T
            h_mid = (gu * sigmoid(gu)) * uu
            hm_h = fwht_1024((h_mid * s17408).reshape(-1, 17, 1024)).reshape(-1, 17408)

            # Desired step in residual coordinates: -sum_i g_l63[i, :] * hm_h[i, :]
            # Wait: desired direction is +grad(-loss) = -g_l63!
            grad_w = (-g_l63).T @ hm_h[idx_ag]  # (5120, 17408)

            # Anchor orthogonality projection against top-32 right singular subspace of STEM anchors
            H_an = hm_h[idx_an]
            _, _, Vt = np.linalg.svd(H_an, full_matrices=False)
            Vk = Vt[:min(32, Vt.shape[0])]  # (K, 17408)
            grad_orth = grad_w - (grad_w @ Vk.T) @ Vk

            # Normalize step by 99.9th percentile block gradient norm -> relative to raw weight RMS
            blocks_per_row = 17408 // PTQ_GROUP  # 136
            grad_blk = grad_orth.reshape(5120, blocks_per_row, PTQ_GROUP)
            blk_norms = np.linalg.norm(grad_blk, axis=-1)  # (5120, 136)
            flat_idx = np.argpartition(blk_norms.ravel(), -top_blocks_per_layer)[-top_blocks_per_layer:]

            td = lay["tensors"][f"blk.{L}.ffn_down.weight"]
            fp.seek(td["offset"])
            raw_bytes = bytearray(fp.read(td["size"]))
            bpr = blocks_per_row * PTQ_BLOCK_BYTES

            accepted, trit_flips, tot_dw_norm2 = 0, 0, 0.0
            d_fL_val = np.zeros_like(fL[val_agent])
            d_fL_anch = np.zeros_like(fL[val_anch])

            for kidx in flat_idx:
                r = int(kidx // blocks_per_row)
                b = int(kidx % blocks_per_row)
                off = r * bpr + b * PTQ_BLOCK_BYTES
                old_blk = bytes(raw_bytes[off:off + PTQ_BLOCK_BYTES])
                sc_val = float(np.frombuffer(old_blk[PTQ_SCALE_OFFSET:PTQ_SCALE_OFFSET + 2], dtype="<f2")[0])
                if sc_val <= 1e-6:
                    continue
                w_old = dequantize_ptq1_0(old_blk, PTQ_GROUP)
                q_old = np.round(w_old / sc_val).astype(np.int32)
                g_dir = grad_blk[r, b]
                sg = np.sign(g_dir).astype(np.int32)
                valid = (sg != 0) & (np.abs(q_old + sg) <= 1)
                if not valid.any():
                    continue
                cand_k = np.where(valid)[0]
                pick = cand_k[np.argsort(np.abs(g_dir[cand_k]))[-flips_per_block:]]
                q_new = q_old.copy()
                q_new[pick] += sg[pick]
                new_blk = quantize_ptq1_0(q_new.astype(np.float32) * sc_val)
                if new_blk == old_blk:
                    continue
                new_sc = float(np.frombuffer(new_blk[PTQ_SCALE_OFFSET:PTQ_SCALE_OFFSET + 2], dtype="<f2")[0])
                if not (0.75 <= new_sc / sc_val <= 1.35):
                    continue
                w_new = dequantize_ptq1_0(new_blk, PTQ_GROUP)
                dw = w_new - w_old
                dw_norm = float(np.linalg.norm(dw))
                g_norm = float(np.linalg.norm(g_dir))
                cos = float(np.dot(dw, g_dir) / (dw_norm * g_norm + 1e-12))
                if cos < min_cos:
                    continue
                raw_bytes[off:off + PTQ_BLOCK_BYTES] = new_blk
                accepted += 1
                if new_blk[:PTQ_SCALE_OFFSET] != old_blk[:PTQ_SCALE_OFFSET]:
                    trit_flips += 1
                tot_dw_norm2 += dw_norm * dw_norm
                c0, c1 = b * PTQ_GROUP, (b + 1) * PTQ_GROUP
                d_fL_val[:, r] += hm_h[val_agent, c0:c1] @ dw
                d_fL_anch[:, r] += hm_h[val_anch, c0:c1] @ dw

            # First-order val projection check before keeping layer
            j_val = (d_fL_val * onorm[None, :]) / rms63[val_agent]
            dlgt_val = (j_val * W_u_val_t[val_agent]).sum(-1).mean()
            j_anc = (d_fL_anch * onorm[None, :]) / rms63[val_anch]
            anch_rms = float(np.sqrt(np.mean(j_anc * j_anc)))
            print(f"  L{L}: accepted_blks={accepted}/{top_blocks_per_layer} (trit_flips={trit_flips}) "
                  f"pred_val_tgt_gain={dlgt_val:+.5f} anch_res_rms={anch_rms:.5f}", flush=True)
            if accepted > 0 and dlgt_val > 0.0 and anch_rms < 0.05:
                planned_patches[f"blk.{L}.ffn_down.weight"] = (bytes(raw_bytes), {
                    "accepted_blocks": accepted,
                    "trit_flips": trit_flips,
                    "pred_val_tgt_gain": round(float(dlgt_val), 5),
                    "anch_res_rms": round(anch_rms, 5),
                })

    print(f"Computed Hypothesis B ternary plan in {time.monotonic()-t0:.1f}s across {len(planned_patches)} layers", flush=True)
    return planned_patches


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE_DEFAULT
    probe_tag = sys.argv[2] if len(sys.argv) > 2 else "v2b_ffn"
    out = CANDS / "hyp_b_ternary.gguf"
    if out.exists():
        out.unlink()
    pref = PROBES / f"wsp_{probe_tag}"
    patches = compute_anchor_orthogonal_ternary_updates(base, pref)
    if not patches:
        raise RuntimeError("No beneficial ternary patches found")

    def write_fn(fp, lay):
        meta = {}
        for tname, (raw, info) in patches.items():
            t = lay["tensors"][tname]
            assert len(raw) == t["size"]
            fp.seek(t["offset"])
            fp.write(raw)
            meta[tname] = info
        return meta

    man = build_cow_patch(base, out, write_fn, f"Hypothesis B anchor-orthogonal ternary ffn_down updates on {base.name}")
    print("Patched:", man["output_path"], "changed_bytes=", man["changed_bytes"], "tensors=", len(man["changed_tensors"]), flush=True)
