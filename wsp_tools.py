"""GGUF parsing, APFS clonefile(2), PTQ1_0 dequant/quant, scale editing, and SHA-256 verification."""
import ctypes
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
import numpy as np

from runner import LLAMA_DIR, ATOMIC_GGUF, OFFICIAL_GGUF

SCALAR_FORMATS = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
    6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
}
PTQ1_0_TYPE = 143
PTQ_GROUP = 128
PTQ_BLOCK_BYTES = 28
PTQ_SCALE_OFFSET = 26

_LIB_LOADED = False
_DEQUANT_FN = None
_QUANT_FN = None


def _ensure_ggml():
    global _LIB_LOADED, _DEQUANT_FN, _QUANT_FN
    if _LIB_LOADED:
        return
    ctypes.CDLL(str(LLAMA_DIR / "libggml-base.dylib"), mode=ctypes.RTLD_GLOBAL)
    libcpu = ctypes.CDLL(str(LLAMA_DIR / "libggml-cpu.dylib"), mode=ctypes.RTLD_GLOBAL)
    _DEQUANT_FN = libcpu.dequantize_row_ptq1_0
    _DEQUANT_FN.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    _DEQUANT_FN.restype = None
    _QUANT_FN = libcpu.quantize_row_ptq1_0_ref
    _QUANT_FN.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64]
    _QUANT_FN.restype = None
    _LIB_LOADED = True


def dequantize_ptq1_0(raw_bytes: bytes, n_elements: int) -> np.ndarray:
    _ensure_ggml()
    out = np.empty(n_elements, dtype=np.float32)
    _DEQUANT_FN(ctypes.c_char_p(raw_bytes), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_elements)
    return out


def quantize_ptq1_0(arr: np.ndarray) -> bytes:
    _ensure_ggml()
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n_elements = arr.size
    assert n_elements % PTQ_GROUP == 0
    out_bytes = (n_elements // PTQ_GROUP) * PTQ_BLOCK_BYTES
    buf = ctypes.create_string_buffer(out_bytes)
    _QUANT_FN(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), buf, n_elements)
    return buf.raw


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clonefile_cow(src: Path, dst: Path):
    libc = ctypes.CDLL(None, use_errno=True)
    fn = libc.clonefile
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    if fn(os.fsencode(src), os.fsencode(dst), 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def _scalar(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def _string(f):
    return f.read(_scalar(f, "Q"))


def _skip_or_read_meta(f, kind, key):
    if kind == 8:
        return _string(f)
    if kind != 9:
        return _scalar(f, SCALAR_FORMATS[kind])
    item, count = _scalar(f, "I"), _scalar(f, "Q")
    if item != 8:
        f.seek(count * struct.calcsize("<" + SCALAR_FORMATS[item]), 1)
    elif key == "tokenizer.ggml.tokens":
        return [_string(f) for _ in range(count)]
    else:
        for _ in range(count):
            f.seek(_scalar(f, "Q"), 1)
    return None


def read_gguf_layout(path: Path):
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF" and _scalar(f, "I") == 3
        nt, nk = _scalar(f, "Q"), _scalar(f, "Q")
        alignment = 32
        tokens = None
        for _ in range(nk):
            key = _string(f).decode()
            val = _skip_or_read_meta(f, _scalar(f, "I"), key)
            if key == "general.alignment":
                alignment = val
            elif key == "tokenizer.ggml.tokens":
                tokens = val
        raw_entries = []
        for _ in range(nt):
            name = _string(f).decode()
            nd = _scalar(f, "I")
            dims = [_scalar(f, "Q") for _ in range(nd)]
            kind = _scalar(f, "I")
            rel_off = _scalar(f, "Q")
            raw_entries.append((name, dims, kind, rel_off))
        data_start = (f.tell() + alignment - 1) // alignment * alignment
    total_size = path.stat().st_size
    ordered = sorted(raw_entries, key=lambda r: r[3])
    tensors = {}
    for j, (name, dims, kind, rel_off) in enumerate(ordered):
        next_off = ordered[j + 1][3] if j + 1 < len(ordered) else (total_size - data_start)
        tensors[name] = {
            "name": name,
            "dims": dims,
            "kind": kind,
            "offset": data_start + rel_off,
            "size": next_off - rel_off,
        }
    return {"data_start": data_start, "file_size": total_size, "tensors": tensors, "tokens": tokens}


def build_cow_patch(base_path: Path, out_path: Path, write_fn, description: str):
    """Create a CoW GGUF clone, apply write_fn(fp, layout), verify byte diff & write manifest."""
    if out_path.exists():
        raise FileExistsError(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layout = read_gguf_layout(base_path)
    base_sha = sha256_file(base_path)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        tmp_gguf = Path(tmp) / "candidate.gguf"
        clonefile_cow(base_path, tmp_gguf)
        with tmp_gguf.open("r+b") as fp:
            edit_meta = write_fn(fp, layout)
            fp.flush()
            os.fsync(fp.fileno())
        out_sha = sha256_file(tmp_gguf)
        # Compute exact tensor-level byte diff stats
        changed_bytes = 0
        changed_tensors = {}
        tensor_ranges = sorted((t["offset"], t["offset"] + t["size"], name) for name, t in layout["tensors"].items())
        with base_path.open("rb") as fa, tmp_gguf.open("rb") as fb:
            # Verify header untouched
            hdr_a = fa.read(layout["data_start"])
            hdr_b = fb.read(layout["data_start"])
            assert hdr_a == hdr_b, "Header bytes changed unexpectedly!"
            for off0, off1, tname in tensor_ranges:
                assert fa.tell() == off0 and fb.tell() == off0
                size = off1 - off0
                tdiff = 0
                for j in range(0, size, 4 << 20):
                    n = min(4 << 20, size - j)
                    ba = np.frombuffer(fa.read(n), dtype=np.uint8)
                    bb = np.frombuffer(fb.read(n), dtype=np.uint8)
                    tdiff += int(np.count_nonzero(ba != bb))
                if tdiff:
                    changed_tensors[tname] = tdiff
                    changed_bytes += tdiff
        os.link(tmp_gguf, out_path)
    manifest = {
        "description": description,
        "base_path": str(base_path),
        "base_sha256": base_sha,
        "output_path": str(out_path),
        "output_sha256": out_sha,
        "file_bytes": layout["file_size"],
        "changed_bytes": changed_bytes,
        "changed_tensors": changed_tensors,
        "edit_meta": edit_meta,
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
