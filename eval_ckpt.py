"""Evaluate any GGUF checkpoint on actual forward corpus metrics + MMLU-96 without leakage."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
LOCAL_AI = ROOT.parent
sys.path.insert(0, str(ROOT))
from runner import RELEASE_CACHE, run_guarded_native, snapshot
from wsp_train import PROBES, RESULTS, load_probe_data, run_probe_extract

RESTORE_DIR = Path(os.environ.get("BONSAI_RESTORE_DIR", LOCAL_AI / "bonsai-wsp-restore"))
MMLU_TSV = RESTORE_DIR / "results" / "holdout.tsv"
MMLU_KEYS = RESTORE_DIR / "results" / "holdout-keys.json"
CHOICES_BIN = RESTORE_DIR / "choices"
LAYERS = [48, 50, 52, 54, 56, 58, 59, 60, 61, 62, 63]


def eval_checkpoint(ckpt: Path, tag: str, *, probe_layers=LAYERS):
    """Run guarded multi_probe + MMLU-96 choices binary and print comparison vs ep0."""
    if RELEASE_CACHE.exists():
        subprocess.run([str(RELEASE_CACHE), str(ckpt)], check=False)
    print(f"[{tag}] Pre-run snapshot:", snapshot(), flush=True)

    pref = run_probe_extract(ckpt, tag, probe_layers)
    _, _, cand0, cl0, p0, _, tl0, lse0, sp0, kd0, ng0 = load_probe_data(PROBES / "wsp_ep0")
    _, _, _, cl1, _, _, tl1, lse1, _, _, _ = load_probe_data(pref)

    nll0 = lse0 - tl0
    nll1 = lse1 - tl1
    cmap = {t: j for j, t in enumerate(cand0)}

    for split_name in ["train", "val"]:
        m = (sp0 == split_name)
        anch = m & (kd0 == "anchor")
        agent = m & (~(kd0 == "anchor"))
        has_neg = m & (ng0 >= 0) & (p0 == 0)
        gap0 = np.array([tl0[i] - cl0[i, cmap[ng0[i]]] for i in np.where(has_neg)[0]])
        gap1 = np.array([tl1[i] - cl1[i, cmap[ng0[i]]] for i in np.where(has_neg)[0]])
        print(f"\n=== ACTUAL FORWARD METRICS [{split_name.upper()}] (ep0 -> {tag}) ===")
        print(f"  Agentic/Reason NLL : {nll0[agent].mean():.4f} -> {nll1[agent].mean():.4f} (delta={nll1[agent].mean()-nll0[agent].mean():+.4f})")
        print(f"  STEM Anchor NLL    : {nll0[anch].mean():.4f} -> {nll1[anch].mean():.4f} (delta={nll1[anch].mean()-nll0[anch].mean():+.4f})")
        print(f"  Contrast Margin    : {gap0.mean():+.3f} -> {gap1.mean():+.3f} (win% {(gap0>0).mean()*100:.1f}% -> {(gap1>0).mean()*100:.1f}%)")

    subprocess.run([str(RELEASE_CACHE), str(ckpt)], check=False)
    out_tsv = RESULTS / f"{tag}-mmlu-96.tsv"
    run_guarded_native([str(CHOICES_BIN), str(ckpt), str(MMLU_TSV), str(out_tsv)], ckpt, ROOT / "logs" / f"{tag}-mmlu.log", timeout=300)
    mkeys = json.loads(MMLU_KEYS.read_text())
    ok, nll = 0, []
    for line in out_tsv.read_text().splitlines():
        mid, *vals = line.split("\t")
        logits = list(map(float, vals[:4]))
        k = mkeys[mid]["key"]
        mx = max(logits)
        nll.append(mx + math.log(sum(math.exp(x - mx) for x in logits)) - logits[k])
        ok += int(max(range(4), key=logits.__getitem__) == k)
    print(f"\n{tag} MMLU-96: {ok}/96 nll={sum(nll)/len(nll):.4f} (vs Frontier baseline 66/96 nll=0.8568)", flush=True)


if __name__ == "__main__":
    eval_checkpoint(Path(sys.argv[1]), sys.argv[2])
