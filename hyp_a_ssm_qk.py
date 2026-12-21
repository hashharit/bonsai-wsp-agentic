"""Hypothesis A: Mechanistic GatedDeltaNet SSM decay/norm & Full-Attention QK-Norm tuning."""
import json
import subprocess
import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from runner import RELEASE_CACHE, release_other_caches, run_guarded_native, snapshot
from wsp_tools import build_cow_patch, read_gguf_layout
from wsp_train import CANDS, CORPUS, PROBES, RESULTS

BASE = CANDS / "wsp_tr_v2b_ffn.gguf"


def score_logits_only(ckpt: Path, tag: str):
    """Run multi_probe with layers='NONE' (logits + exact LSE only, ~40s) and compute train/val metrics."""
    release_other_caches(ckpt)
    pref = PROBES / f"hypa_{tag}"
    if not pref.with_suffix(".positions.tsv").exists():
        run_guarded_native(
            [str(ROOT / "multi_probe"), str(ckpt), str(CORPUS / "wsp_corpus.tsv"),
             "NONE", str(CORPUS / "wsp_vocab.txt"), str(pref)],
            ckpt, ROOT / "logs" / f"hypa_{tag}.log", timeout=300,
        )
    meta_corpus = json.loads((CORPUS / "wsp_meta.json").read_text())
    row_meta = {r["id"]: r for r in meta_corpus["rows"]}
    cand_ids = meta_corpus["cand_ids"]
    cmap = {t: j for j, t in enumerate(cand_ids)}

    pos_lines = [l.split("\t") for l in pref.with_suffix(".positions.tsv").read_text().splitlines()]
    N = len(pos_lines)
    cl = np.fromfile(pref.with_suffix(".logits.f32"), dtype="<f4").reshape(N, len(cand_ids))
    pids = [p[0] for p in pos_lines]
    p0 = np.array([int(p[1]) for p in pos_lines], dtype=np.int32)
    tl = np.array([float(p[3]) for p in pos_lines], dtype=np.float32)
    lse = np.array([float(p[4]) for p in pos_lines], dtype=np.float32)
    sp = np.array([row_meta[p]["split"] for p in pids])
    kd = np.array([row_meta[p]["kind"] for p in pids])
    ng = np.array([row_meta[p]["neg_id"] for p in pids], dtype=np.int32)

    nll = lse - tl
    out = {}
    for split_name in ("train", "val"):
        m = (sp == split_name)
        anch = m & (kd == "anchor")
        agent = m & (~(kd == "anchor"))
        tool = m & (kd == "agent_tool")
        has_neg = m & (ng >= 0) & (p0 == 0)
        gaps = np.array([tl[i] - cl[i, cmap[ng[i]]] for i in np.where(has_neg)[0]])
        out[split_name] = {
            "agent_nll": float(nll[agent].mean()),
            "tool_nll": float(nll[tool].mean()),
            "anch_nll": float(nll[anch].mean()),
            "margin": float(gaps.mean()),
            "win": float((gaps > 0).mean()),
        }
    return out


def make_candidate(name: str, desc: str, patch_fn):
    out_path = CANDS / f"hyp_a_{name}.gguf"
    if not out_path.exists():
        def write_fn(fp, lay):
            stats = patch_fn(fp, lay)
            return stats
        build_cow_patch(BASE, out_path, write_fn, desc)
    return out_path


def patch_ssm(fp, lay, blocks, a_scale=1.0, norm_scale=1.0, slow_head_thresh=-1.5):
    touched = 0
    for b in blocks:
        if f"blk.{b}.ssm_a" not in lay["tensors"]:
            continue
        if a_scale != 1.0:
            t = lay["tensors"][f"blk.{b}.ssm_a"]
            assert t["kind"] == 0
            fp.seek(t["offset"])
            arr = np.frombuffer(fp.read(t["size"]), dtype="<f4").copy()
            # Selective slow-decay: only slow heads above threshold (preserve fast syntax heads)
            mask = arr >= slow_head_thresh
            arr[mask] *= a_scale
            fp.seek(t["offset"])
            fp.write(arr.astype("<f4").tobytes())
            touched += 1
        if norm_scale != 1.0:
            t = lay["tensors"][f"blk.{b}.ssm_norm.weight"]
            assert t["kind"] == 0
            fp.seek(t["offset"])
            arr = np.frombuffer(fp.read(t["size"]), dtype="<f4").copy() * norm_scale
            fp.seek(t["offset"])
            fp.write(arr.astype("<f4").tobytes())
            touched += 1
    return {"touched_ssm_tensors": touched}


def patch_qk(fp, lay, blocks, q_scale=1.0, k_scale=1.0):
    touched = 0
    for b in blocks:
        for tname, sc in ((f"blk.{b}.attn_q_norm.weight", q_scale), (f"blk.{b}.attn_k_norm.weight", k_scale)):
            if tname not in lay["tensors"] or sc == 1.0:
                continue
            t = lay["tensors"][tname]
            assert t["kind"] == 0
            fp.seek(t["offset"])
            arr = np.frombuffer(fp.read(t["size"]), dtype="<f4").copy() * sc
            fp.seek(t["offset"])
            fp.write(arr.astype("<f4").tobytes())
            touched += 1
    return {"touched_qk_tensors": touched}


if __name__ == "__main__":
    # Compare against v2b_ffn baseline logits
    base_res = score_logits_only(BASE, "base_v2b_ffn")
    print("[BASE v2b_ffn]", json.dumps(base_res), flush=True)

    cands = [
        ("a1_ssm_slow85", "Slow working-memory SSM decay *0.85 in blk.24..62",
         lambda fp, lay: patch_ssm(fp, lay, range(24, 63), a_scale=0.85, norm_scale=1.0)),
        ("a2_ssm_mem_norm", "SSM decay *0.90 + ssm_norm *1.03 in blk.32..62",
         lambda fp, lay: patch_ssm(fp, lay, range(32, 63), a_scale=0.90, norm_scale=1.03)),
        ("a3_qk_sharp104", "Sharpen global full-attn QK-norms *1.04 in blk.35..63",
         lambda fp, lay: patch_qk(fp, lay, [35, 39, 43, 47, 51, 55, 59, 63], q_scale=1.04, k_scale=1.04)),
        ("a4_qk_mid_all103", "Sharpen global full-attn QK-norms *1.03 in blk.15..63",
         lambda fp, lay: patch_qk(fp, lay, [15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63], q_scale=1.03, k_scale=1.03)),
    ]

    summary = {"base": base_res}
    for name, desc, fn in cands:
        p = make_candidate(name, desc, fn)
        r = score_logits_only(p, name)
        summary[name] = r
        print(f"[{name}] TRAIN={r['train']} VAL={r['val']}", flush=True)
    (RESULTS / "hyp_a_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
