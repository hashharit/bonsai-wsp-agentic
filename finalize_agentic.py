"""Promote winning checkpoint, verify SHA-256 + byte diffs vs AtomicChat and Frontier, clean intermediates, and record final forward metrics."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
LOCAL_AI = ROOT.parent
sys.path.insert(0, str(ROOT))
from agentic_bench import FRONTIER_GGUF, RESULTS
from hyp_a_ssm_qk import score_logits_only
from runner import ATOMIC_GGUF, OFFICIAL_GGUF, assert_no_busy_models, release_other_caches, snapshot
from wsp_tools import clonefile_cow, read_gguf_layout, sha256_file

SRC = ROOT / "candidates" / "hyp_d_ssm_no_normboost.gguf"
FINAL = ROOT / "Bonsai-2.5-27B-Uncensored-WSP-Agentic.gguf"


def tensor_diff(base_path: Path, target_path: Path):
    lay_a = read_gguf_layout(base_path)
    lay_w = read_gguf_layout(target_path)
    assert lay_a["file_size"] == lay_w["file_size"]
    assert lay_a["data_start"] == lay_w["data_start"]
    changed = {}
    tot_bytes = 0
    with base_path.open("rb") as fa, target_path.open("rb") as fw:
        assert fa.read(lay_a["data_start"]) == fw.read(lay_w["data_start"]), "GGUF header changed!"
        for name, ta in lay_a["tensors"].items():
            tw = lay_w["tensors"][name]
            assert ta["offset"] == tw["offset"] and ta["size"] == tw["size"]
            fa.seek(ta["offset"])
            fw.seek(tw["offset"])
            ba = np.frombuffer(fa.read(ta["size"]), dtype=np.uint8)
            bb = np.frombuffer(fw.read(tw["size"]), dtype=np.uint8)
            nd = int(np.count_nonzero(ba != bb))
            if nd:
                changed[name] = {
                    "kind": ta["kind"],
                    "dims": ta["dims"],
                    "total_bytes": ta["size"],
                    "changed_bytes": nd,
                }
                tot_bytes += nd
    return tot_bytes, changed


def main():
    if FINAL.exists():
        FINAL.unlink()
    clonefile_cow(SRC, FINAL)

    print("Computing SHA-256 digests...", flush=True)
    sha_atom = sha256_file(ATOMIC_GGUF)
    sha_off = sha256_file(OFFICIAL_GGUF)
    sha_front = sha256_file(FRONTIER_GGUF)
    sha_final = sha256_file(FINAL)
    assert sha_final != sha_front != sha_atom

    print("Computing byte/tensor diff vs Frontier...", flush=True)
    bytes_vs_front, tens_vs_front = tensor_diff(FRONTIER_GGUF, FINAL)
    print("Computing cumulative byte/tensor diff vs untouched AtomicChat...", flush=True)
    bytes_vs_atom, tens_vs_atom = tensor_diff(ATOMIC_GGUF, FINAL)

    manifest = {
        "final_gguf": FINAL.name,
        "final_sha256": sha_final,
        "file_bytes": FINAL.stat().st_size,
        "baselines": {
            "atomic_path": ATOMIC_GGUF.name,
            "atomic_sha256": sha_atom,
            "official_path": OFFICIAL_GGUF.name,
            "official_sha256": sha_off,
            "frontier_path": FRONTIER_GGUF.name,
            "frontier_sha256": sha_front,
        },
        "diff_vs_frontier": {
            "changed_tensors_count": len(tens_vs_front),
            "changed_bytes": bytes_vs_front,
            "tensors": tens_vs_front,
        },
        "cumulative_diff_vs_atomic": {
            "changed_tensors_count": len(tens_vs_atom),
            "changed_bytes": bytes_vs_atom,
            "tensors": tens_vs_atom,
        },
    }

    # Copy Holdout summary artifacts into bonsai-wsp-agentic/results/
    fres = LOCAL_AI / "bonsai-wsp-frontier" / "results"
    for suffix in ("holdout-summary.json", "holdout.jsonl", "mmlu-holdout.tsv"):
        src_f = fres / f"agentic-hypd-xhigh-{suffix}"
        if src_f.exists():
            shutil.copy2(src_f, RESULTS / f"agentic-hypd-xhigh-{suffix}")

    # Clean intermediate GGUF clones (keeping .manifest.json records)
    removed = []
    for p in sorted((ROOT / "candidates").glob("*.gguf")):
        p.unlink()
        removed.append(p.name)
    print("Removed intermediate GGUFs:", removed, flush=True)

    # Measure forward Train/Val NLL & margin on final promoted GGUF
    fwd = score_logits_only(FINAL, "final")
    manifest["forward_corpus_metrics"] = fwd
    (ROOT / "manifest_agentic.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Saved manifest_agentic.json", flush=True)
    print("FWD:", json.dumps(fwd, indent=2), flush=True)
    print("DIFF vs FRONTIER:", len(tens_vs_front), "tensors,", bytes_vs_front, "bytes", flush=True)
    print("CUMULATIVE DIFF vs ATOMIC:", len(tens_vs_atom), "tensors,", bytes_vs_atom, "bytes", flush=True)

    release_other_caches(Path("/nonexistent_release_all"))
    assert_no_busy_models()
    print("CLEAN_STATE:", snapshot(), flush=True)


if __name__ == "__main__":
    main()
