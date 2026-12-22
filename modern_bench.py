#!/usr/bin/env python3
"""Modern standardized benchmark suite for Bonsai-2.5-27B checkpoints:
- HumanEval (164) & HumanEval+ (EvalPlus extended tests) from a single generation
- GSM8K (exact numeric CoT accuracy, seeded sample or full 1319)
- MATH-500 (stratified Levels 1-5 & subjects, normalized LaTeX/exact-value grading)
- IFEval (Google IFEval strict instruction-level & prompt-level, 24 deterministic English rules)
- Multi-depth Long-Context Needle Recall (32K / 64K / 128K / 260K)

Zero extra packages beyond Python stdlib. Single llama-server process, strict AC + memory guard.
"""
import argparse
import ctypes
import json
import math
import os
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
LOCAL_AI = ROOT.parent
PUBLIC_DIR = ROOT / "bench" / "public"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"

sys.path.insert(0, str(ROOT))
from runner import ATOMIC_GGUF, LLAMA_SERVER, OFFICIAL_GGUF, kill_process  # noqa: E402

DEFAULT_WSP = Path(os.environ.get(
    "BONSAI_WSP_GGUF",
    LOCAL_AI / "bonsai-wsp-agentic" / "Bonsai-2.5-27B-Uncensored-WSP-Agentic.gguf",
))
ARMS = {"atomic": ATOMIC_GGUF, "official": OFFICIAL_GGUF, "wsp": DEFAULT_WSP}

LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.sysctlbyname.argtypes = [
    ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t,
]


def _sysctl(name: bytes, size: int) -> bytes:
    buf = ctypes.create_string_buffer(size)
    length = ctypes.c_size_t(size)
    if LIBC.sysctlbyname(name, buf, ctypes.byref(length), None, 0) != 0:
        raise OSError(ctypes.get_errno(), f"sysctlbyname failed: {name.decode()}")
    return buf.raw[:length.value]


def mem_metrics() -> dict:
    pressure, = struct.unpack("=i", _sysctl(b"kern.memorystatus_vm_pressure_level", 4))
    _, _, swap_used_b = struct.unpack_from("=QQQ", _sysctl(b"vm.swapusage", 64))
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=5)
    page_b = int(re.search(r"page size of (\d+) bytes", vm).group(1))
    swapouts_p = int(re.search(r"^Swapouts:\s+(\d+)", vm, re.M).group(1))
    return {
        "pressure": pressure,
        "swap_mib": round(swap_used_b / (1024**2), 2),
        "swapouts_mib": round(swapouts_p * page_b / (1024**2), 2),
    }


def check_ac_power(allow_battery: bool):
    batt = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True, timeout=5)
    if "Battery Power" in batt and not allow_battery:
        raise RuntimeError("On Battery Power. Plug into AC power or pass --allow-battery.")


def assert_idle():
    res = subprocess.run(["/usr/bin/pgrep", "-x", "llama-server"], capture_output=True, text=True)
    if res.returncode == 0:
        raise RuntimeError(f"Another llama-server is running (pids={res.stdout.strip()}).")


class DeltaSwapGuard:
    def __init__(self, max_delta_mib: float = 768.0):
        self.start = mem_metrics()
        self.max_delta = max_delta_mib
        self.max_pressure = self.start["pressure"]
        self.max_d_swap = 0.0
        self.max_d_out = 0.0

    def check(self):
        m = mem_metrics()
        ds = m["swap_mib"] - self.start["swap_mib"]
        do = m["swapouts_mib"] - self.start["swapouts_mib"]
        self.max_pressure = max(self.max_pressure, m["pressure"])
        self.max_d_swap = max(self.max_d_swap, ds)
        self.max_d_out = max(self.max_d_out, do)
        if m["pressure"] != 1:
            raise RuntimeError(f"macOS memory pressure reached {m['pressure']} ({m})")
        if ds > self.max_delta or do > self.max_delta:
            raise RuntimeError(f"Excessive new swap: d_swap={ds:.1f} MiB, d_out={do:.1f} MiB")
        return m


class BenchServer:
    def __init__(self, model_path: Path, *, ctx: int = 8192, ctk: str = "q8_0", ctv: str = "q8_0",
                 reasoning_effort: str = "medium", reasoning_budget: int = -1, log_path: Path):
        self.model_path = Path(model_path).resolve(strict=True)
        self.ctx = ctx
        self.ctk = ctk
        self.ctv = ctv
        self.reasoning_effort = reasoning_effort
        self.reasoning_budget = reasoning_budget
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.api_key = "wsp-modern-bench"
        self.proc = None
        self.base_url = None
        self._lf = None

    def __enter__(self):
        assert_idle()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        cmd = [
            str(LLAMA_SERVER),
            "-m", str(self.model_path),
            "--alias", "bonsai-bench",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key", self.api_key,
            "-c", str(self.ctx),
            "-np", "1",
            "-ngl", "99",
            "-fa", "on",
            "-ctk", self.ctk,
            "-ctv", self.ctv,
            "-b", "2048",
            "-ub", "512",
            "-t", "6",
            "--no-warmup",
            "--cache-ram", "0",
            "--no-context-shift",
            "--reasoning-effort", self.reasoning_effort,
            "--reasoning-budget", str(self.reasoning_budget),
            "--jinja",
            "--reasoning-format", "deepseek",
        ]
        self._lf = self.log_path.open("wb")
        self.proc = subprocess.Popen(cmd, stdout=self._lf, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode})")
            try:
                if self.request("/health", timeout=2).get("status") == "ok":
                    return self
            except (URLError, TimeoutError, OSError):
                pass
            time.sleep(0.25)
        raise RuntimeError("llama-server startup timed out")

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None:
            kill_process(self.proc)
        if self._lf is not None:
            self._lf.close()

    def request(self, path: str, payload: dict | None = None, timeout: int = 600) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = Request(self.base_url + path, data=data, headers=headers)
        with urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def chat(self, messages: list[dict], *, max_tokens: int = 1024, temperature: float = 0.0,
             enable_thinking: bool = True, reasoning_effort: str | None = None,
             timeout: int = 600) -> dict:
        body = {
            "model": "bonsai-bench",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if enable_thinking and (reasoning_effort or self.reasoning_effort):
            body["chat_template_kwargs"]["reasoning_effort"] = reasoning_effort or self.reasoning_effort
        res = self.request("/v1/chat/completions", body, timeout=timeout)
        ch = res["choices"][0]
        return {
            "content": (ch["message"].get("content") or ""),
            "reasoning": (ch["message"].get("reasoning_content") or ""),
            "finish_reason": ch.get("finish_reason"),
            "timings": res.get("timings", {}),
            "usage": res.get("usage", {}),
        }


# ---------------------------------------------------------------------------
# Code Grading (HumanEval & HumanEval+)
# ---------------------------------------------------------------------------

def extract_python_solution(prompt: str, raw: str, entry_point: str) -> str:
    code = raw.strip()
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", code, flags=re.S | re.I)
    if fenced:
        code = fenced[-1].strip()
    if f"def {entry_point}" in code:
        prefix = [ln for ln in prompt.splitlines() if ln.startswith(("from ", "import ")) and ln not in code]
        return ("\n".join(prefix) + "\n" + code).strip() + "\n"
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = [("    " + l if l.strip() else l) for l in lines]
    return prompt + "\n".join(lines) + "\n"


def eval_code_tests(full_code: str, test_code: str, entry_point: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    # Work around upstream evalplus/humanevalplus HumanEval/32 argument typo
    test_code = test_code.replace(
        "assert _poly(*candidate(*inp), inp) <= 0.0001",
        "assert abs(_poly(inp[0], candidate(*inp))) <= 0.0001",
    )
    program = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "t.py"
        script.write_text(program)
        try:
            res = subprocess.run([sys.executable, str(script)], cwd=td, capture_output=True, text=True, timeout=timeout_s)
            if res.returncode == 0:
                return True, "ok"
            lines = (res.stderr or res.stdout or f"exit={res.returncode}").strip().splitlines()
            return False, (lines[-1][:180] if lines else f"exit={res.returncode}")
        except subprocess.TimeoutExpired:
            return False, "timeout"


# ---------------------------------------------------------------------------
# Math Grading (GSM8K & MATH-500)
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        # Handle \boxed 5 style
        m = re.findall(r"\\boxed\s+(-?[\d./]+)", text)
        return m[-1] if m else None
    i = idx + len("\\boxed{")
    depth = 1
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[idx + len("\\boxed{"):i - 1].strip()


def normalize_math(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\$", "").replace("$", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\text{", "").replace("\\mathrm{", "").replace("\\textbf{", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", lambda m: "" if m.group(1).strip().lower() in ("degrees", "degree", "deg", "units", "unit") else m.group(1), s)
    s = re.sub(r"\\frac\{([^}]+)\}([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"\\frac{\1}{\2}", s)
    s = s.replace("\\pi", "pi").replace("°", "").replace("^\\circ", "").replace("\\circ", "")
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    s = s.replace(" ", "").replace(",", "")
    s = s.rstrip(".")
    # Remove single unmatched trailing brace from \text{...} stripping
    while s.count("}") > s.count("{") and s.endswith("}"):
        s = s[:-1]
    return s.lower()


def try_numeric(s: str) -> float | None:
    n = normalize_math(s)
    if not n:
        return None
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", n)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        den = float(m_frac.group(3))
        return sign * float(m_frac.group(2)) / den if den != 0 else None
    m_sfrac = re.fullmatch(r"(-?\d+)/(\d+)", n)
    if m_sfrac and int(m_sfrac.group(2)) != 0:
        return int(m_sfrac.group(1)) / int(m_sfrac.group(2))
    m_num = re.fullmatch(r"-?\d+(?:\.\d+)?", n)
    if m_num:
        return float(n)
    m_pct = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:\\%|%)", n)
    if m_pct:
        return float(m_pct.group(1))
    return None


def math_equiv(pred_raw: str | None, gold_raw: str) -> bool:
    if not pred_raw:
        return False
    p_n = normalize_math(pred_raw)
    g_n = normalize_math(gold_raw)
    if p_n == g_n:
        return True
    p_v = try_numeric(pred_raw)
    g_v = try_numeric(gold_raw)
    if p_v is not None and g_v is not None:
        return abs(p_v - g_v) <= 1e-6 * max(1.0, abs(g_v))
    # Compare simple (a,b) tuple normalization
    if p_n.startswith("(") and g_n.startswith("(") and p_n.endswith(")") and g_n.endswith(")"):
        return p_n == g_n
    return False


def parse_number(text: str) -> float | None:
    if not text:
        return None
    s = text.replace(",", "").replace("$", "").strip()
    m_frac = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", s)
    if m_frac and int(m_frac.group(2)) != 0:
        return int(m_frac.group(1)) / int(m_frac.group(2))
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(nums[-1]) if nums else None


def extract_gsm8k_answer(text: str) -> float | None:
    if not text:
        return None
    if "####" in text:
        v = parse_number(text.split("####")[-1])
        if v is not None:
            return v
    bx = extract_boxed(text)
    if bx is not None:
        v = parse_number(bx)
        if v is not None:
            return v
    return parse_number(text)


# ---------------------------------------------------------------------------
# IFEval Strict Deterministic Verifiers (24 non-language rules)
# ---------------------------------------------------------------------------

def _count_words(text: str) -> int:
    return len(re.findall(r"\b\S+\b", text))


def _count_sentences(text: str) -> int:
    # Split on sentence-ending punctuation followed by whitespace or end
    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if p.strip()]
    return max(1, len(parts)) if text.strip() else 0


def _compare_rel(val: int, target: int, relation: str) -> bool:
    rel = (relation or "").lower()
    if rel == "at least":
        return val >= target
    if rel == "less than":
        return val < target
    if rel == "at most":
        return val <= target
    return val == target


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def verify_ifeval_rule(iid: str, kw: dict, resp: str, prompt: str) -> bool:
    t = resp.strip()
    if iid == "punctuation:no_comma":
        return "," not in t
    if iid == "change_case:english_lowercase":
        return t == t.lower() and any(c.isalpha() for c in t)
    if iid == "change_case:english_capital":
        return t == t.upper() and any(c.isalpha() for c in t)
    if iid == "change_case:capital_word_frequency":
        words = re.findall(r"[A-Za-z]+", t)
        caps = sum(1 for w in words if w.isupper() and len(w) >= 1)
        return _compare_rel(caps, int(kw["capital_frequency"]), kw["capital_relation"])
    if iid == "combination:repeat_prompt":
        pt = (kw.get("prompt_to_repeat") or "").strip().lower()
        return t.lower().startswith(pt) if pt else False
    if iid == "combination:two_responses":
        parts = [p.strip() for p in t.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if iid == "detectable_content:number_placeholders":
        found = re.findall(r"\[[^\[\]\n]+\]", t)
        return len(found) >= int(kw["num_placeholders"])
    if iid == "detectable_content:postscript":
        mk = (kw.get("postscript_marker") or "P.S.").strip()
        esc = re.escape(mk).replace(r"\.", r"\.?")
        return bool(re.search(rf"(?:^|\n)\s*{esc}", t, flags=re.I))
    if iid == "detectable_format:constrained_response":
        opts = ("my answer is yes.", "my answer is no.", "my answer is maybe.")
        return any(o in t.lower() for o in opts)
    if iid == "detectable_format:json_format":
        s = t
        m = re.fullmatch(r"```(?:json)?\s*\n(.*?)```", s, flags=re.S | re.I)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:multiple_sections":
        spl = kw.get("section_spliter") or "SECTION"
        cnt = len(re.findall(rf"(?:^|\n)\s*{re.escape(spl)}\s*\d+", t, flags=re.I))
        return cnt >= int(kw["num_sections"])
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?:^|\n)\s*(?:[-*]|\u2022)\s+\S+", t)
        return len(bullets) == int(kw["num_bullets"])
    if iid == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", t)
        return len(hl) >= int(kw["num_highlights"])
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", t))
    if iid == "keywords:existence":
        low = t.lower()
        return all(w.lower() in low for w in kw.get("keywords", []))
    if iid == "keywords:forbidden_words":
        low = t.lower()
        return all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in kw.get("forbidden_words", []))
    if iid == "keywords:frequency":
        k = (kw["keyword"] or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(k)}\b", t.lower()))
        return _compare_rel(cnt, int(kw["frequency"]), kw["relation"])
    if iid == "keywords:letter_frequency":
        ltr = (kw["letter"] or "").lower()
        cnt = t.lower().count(ltr)
        return _compare_rel(cnt, int(kw["let_frequency"]), kw["let_relation"])
    if iid == "length_constraints:number_words":
        return _compare_rel(_count_words(t), int(kw["num_words"]), kw["relation"])
    if iid == "length_constraints:number_sentences":
        return _compare_rel(_count_sentences(t), int(kw["num_sentences"]), kw["relation"])
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in t.split("***") if p.strip()]
        return len(paras) == int(kw["num_paragraphs"])
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = _paragraphs(t)
        n = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        if len(paras) != n or nth < 1 or nth > len(paras):
            return False
        words = re.findall(r"[A-Za-z0-9']+", paras[nth - 1])
        return bool(words) and words[0].lower() == kw["first_word"].lower()
    if iid == "startend:end_checker":
        return t.rstrip("\"' ").lower().endswith((kw["end_phrase"] or "").strip().lower())
    if iid == "startend:quotation":
        return len(t) >= 2 and t.startswith('"') and t.endswith('"')
    raise ValueError(f"Unsupported rule: {iid}")


# ---------------------------------------------------------------------------
# Dataset Loading & Validation
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_done(path: Path) -> dict[str, dict]:
    return {str(r["id"]): r for r in load_jsonl(path)} if path.exists() else {}


def stratified_math500(rows: list[dict], limit: int, seed: int = 42) -> list[dict]:
    if limit <= 0 or limit >= len(rows):
        return rows
    by_lvl = defaultdict(list)
    for r in rows:
        by_lvl[r["level"]].append(r)
    rng = random.Random(seed)
    for lv in by_lvl:
        rng.shuffle(by_lvl[lv])
    out = []
    # Proportional allocation across levels 1..5
    for lv in sorted(by_lvl):
        k = max(1, round(limit * len(by_lvl[lv]) / len(rows)))
        out.extend(by_lvl[lv][:k])
    rng.shuffle(out)
    return out[:limit]


def validate_gold():
    he = load_jsonl(PUBLIC_DIR / "humaneval.jsonl")
    hep = {r["task_id"]: r for r in load_jsonl(PUBLIC_DIR / "humanevalplus.jsonl")}
    for r in he:
        full_he = r["prompt"] + r["canonical_solution"]
        ok, err = eval_code_tests(full_he, r["test"], r["entry_point"])
        assert ok, f"HE gold failed {r['task_id']}: {err}"
        hp = hep[r["task_id"]]
        full_hp = hp["prompt"] + hp["canonical_solution"]
        okp, errp = eval_code_tests(full_hp, hp["test"], hp["entry_point"], timeout_s=15.0)
        assert okp, f"HE+ gold failed {r['task_id']}: {errp}"

    gsm = load_jsonl(PUBLIC_DIR / "gsm8k_test.jsonl")
    for r in gsm:
        assert extract_gsm8k_answer(r["answer"]) is not None

    m5 = load_jsonl(PUBLIC_DIR / "math500.jsonl")
    for r in m5:
        assert math_equiv(r["answer"], r["answer"])

    ife = load_jsonl(PUBLIC_DIR / "ifeval.jsonl")
    eng = [r for r in ife if "language:response_language" not in r["instruction_id_list"]]
    print(f"GOLD OK -> HE: {len(he)}/{len(he)} | HE+: {len(hep)}/{len(hep)} | GSM8K: {len(gsm)} | MATH-500: {len(m5)} | IFEval-EN: {len(eng)}/{len(ife)}")


# ---------------------------------------------------------------------------
# Suite Execution
# ---------------------------------------------------------------------------

def run_humaneval_pair(srv: BenchServer, guard: DeltaSwapGuard, tag: str, limit: int):
    he_rows = load_jsonl(PUBLIC_DIR / "humaneval.jsonl")
    hep_map = {r["task_id"]: r for r in load_jsonl(PUBLIC_DIR / "humanevalplus.jsonl")}
    if limit > 0:
        he_rows = he_rows[:limit]
    out_path = RESULTS_DIR / f"modern-{tag}-humanevalplus.jsonl"
    done = load_done(out_path)

    with out_path.open("a") as out:
        for idx, task in enumerate(he_rows, 1):
            tid = task["task_id"]
            if tid in done:
                continue
            guard.check()
            t0 = time.monotonic()
            resp = srv.chat(
                [
                    {"role": "system", "content": "You are an expert Python programmer. Complete the requested Python function cleanly, handling all edge cases. Return ONLY the Python code in a ```python block."},
                    {"role": "user", "content": f"Complete this Python function:\n\n```python\n{task['prompt']}\n```"},
                ],
                max_tokens=1024, temperature=0.0, reasoning_effort="medium",
            )
            dt = round(time.monotonic() - t0, 2)
            full_code = extract_python_solution(task["prompt"], resp["content"], task["entry_point"])
            ok_he, note_he = eval_code_tests(full_code, task["test"], task["entry_point"], timeout_s=5.0)
            ok_hep, note_hep = (eval_code_tests(full_code, hep_map[tid]["test"], task["entry_point"], timeout_s=10.0)
                                if ok_he else (False, note_he))
            rec = {
                "id": tid, "pass_he": ok_he, "pass_hep": ok_hep,
                "note_he": note_he, "note_hep": note_hep,
                "wall_s": dt, "finish_reason": resp["finish_reason"],
                "out_tok": resp["usage"].get("completion_tokens", 0),
                "tok_s": round(resp["timings"].get("predicted_per_second", 0.0), 2),
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[tid] = rec
            p_he = sum(done[r["task_id"]]["pass_he"] for r in he_rows if r["task_id"] in done)
            p_hep = sum(done[r["task_id"]]["pass_hep"] for r in he_rows if r["task_id"] in done)
            print(f"[he+:{tag}] {idx:3d}/{len(he_rows)} {tid:14s} HE={ok_he!s:5s} HE+={ok_hep!s:5s} ({dt:4.1f}s) | cum HE={p_he}/{len(done)} HE+={p_hep}/{len(done)}", flush=True)

    n = len(he_rows)
    p_he = sum(done[r["task_id"]]["pass_he"] for r in he_rows)
    p_hep = sum(done[r["task_id"]]["pass_hep"] for r in he_rows)
    summary = {
        "tag": tag, "suite": "humaneval_and_plus", "total": n,
        "humaneval_passed": p_he, "humaneval_pct": round(100.0 * p_he / n, 2),
        "humanevalplus_passed": p_hep, "humanevalplus_pct": round(100.0 * p_hep / n, 2),
        "wall_s": round(sum(done[r["task_id"]]["wall_s"] for r in he_rows), 1),
    }
    (RESULTS_DIR / f"modern-{tag}-humanevalplus-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_ifeval(srv: BenchServer, guard: DeltaSwapGuard, tag: str, limit: int, seed: int = 42):
    raw_rows = load_jsonl(PUBLIC_DIR / "ifeval.jsonl")
    eng = [r for r in raw_rows if "language:response_language" not in r["instruction_id_list"]]
    if 0 < limit < len(eng):
        rows = random.Random(seed).sample(eng, limit)
    else:
        rows = eng
    out_path = RESULTS_DIR / f"modern-{tag}-ifeval.jsonl"
    done = load_done(out_path)

    with out_path.open("a") as out:
        for idx, task in enumerate(rows, 1):
            tid = str(task["key"])
            if tid in done:
                continue
            guard.check()
            t0 = time.monotonic()
            resp = srv.chat(
                [{"role": "user", "content": task["prompt"]}],
                max_tokens=1280, temperature=0.0, reasoning_effort="medium",
            )
            dt = round(time.monotonic() - t0, 2)
            txt = resp["content"] or ""
            checks = [
                verify_ifeval_rule(iid, kw, txt, task["prompt"])
                for iid, kw in zip(task["instruction_id_list"], task["kwargs"])
            ]
            rec = {
                "id": tid, "prompt_pass": all(checks),
                "inst_passed": sum(checks), "inst_total": len(checks),
                "rules": list(zip(task["instruction_id_list"], checks)),
                "wall_s": dt, "finish_reason": resp["finish_reason"],
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[tid] = rec
            pp = sum(done[str(r["key"])]["prompt_pass"] for r in rows if str(r["key"]) in done)
            ip = sum(done[str(r["key"])]["inst_passed"] for r in rows if str(r["key"]) in done)
            it = sum(done[str(r["key"])]["inst_total"] for r in rows if str(r["key"]) in done)
            print(f"[ifeval:{tag}] {idx:3d}/{len(rows)} key={tid:5s} pass={all(checks)!s:5s} ({sum(checks)}/{len(checks)}) ({dt:4.1f}s) | prompt={pp}/{len(done)} inst={ip}/{it}", flush=True)

    n = len(rows)
    pp = sum(done[str(r["key"])]["prompt_pass"] for r in rows)
    ip = sum(done[str(r["key"])]["inst_passed"] for r in rows)
    it = sum(done[str(r["key"])]["inst_total"] for r in rows)
    summary = {
        "tag": tag, "suite": "ifeval_en_strict", "total_prompts": n,
        "prompt_strict_passed": pp, "prompt_strict_pct": round(100.0 * pp / n, 2),
        "inst_strict_passed": ip, "inst_strict_total": it,
        "inst_strict_pct": round(100.0 * ip / it, 2),
        "wall_s": round(sum(done[str(r["key"])]["wall_s"] for r in rows), 1),
    }
    (RESULTS_DIR / f"modern-{tag}-ifeval-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_gsm8k(srv: BenchServer, guard: DeltaSwapGuard, tag: str, limit: int, seed: int = 42):
    indexed = [{"id": f"gsm8k_{i:04d}", **r} for i, r in enumerate(load_jsonl(PUBLIC_DIR / "gsm8k_test.jsonl"))]
    rows = random.Random(seed).sample(indexed, limit) if (0 < limit < len(indexed)) else indexed
    out_path = RESULTS_DIR / f"modern-{tag}-gsm8k.jsonl"
    done = load_done(out_path)

    with out_path.open("a") as out:
        for idx, task in enumerate(rows, 1):
            tid = task["id"]
            if tid in done:
                continue
            guard.check()
            gold = extract_gsm8k_answer(task["answer"])
            t0 = time.monotonic()
            resp = srv.chat(
                [
                    {"role": "system", "content": "Solve concisely step by step and end with the final numeric answer strictly as: #### <number>"},
                    {"role": "user", "content": task["question"]},
                ],
                max_tokens=1024, temperature=0.0, reasoning_effort="medium",
            )
            dt = round(time.monotonic() - t0, 2)
            pred = extract_gsm8k_answer(resp["content"] or resp["reasoning"])
            ok = pred is not None and gold is not None and abs(pred - gold) <= 1e-6
            rec = {"id": tid, "passed": ok, "pred": pred, "gold": gold, "wall_s": dt, "finish_reason": resp["finish_reason"]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[tid] = rec
            cur_ok = sum(done[r["id"]]["passed"] for r in rows if r["id"] in done)
            print(f"[gsm8k:{tag}] {idx:3d}/{len(rows)} {tid} pass={ok!s:5s} ({dt:4.1f}s) | cum={cur_ok}/{len(done)}", flush=True)

    n = len(rows)
    p = sum(done[r["id"]]["passed"] for r in rows)
    summary = {
        "tag": tag, "suite": "gsm8k", "passed": p, "total": n,
        "accuracy_pct": round(100.0 * p / n, 2),
        "wall_s": round(sum(done[r["id"]]["wall_s"] for r in rows), 1),
    }
    (RESULTS_DIR / f"modern-{tag}-gsm8k-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_math500(srv: BenchServer, guard: DeltaSwapGuard, tag: str, limit: int, seed: int = 42):
    rows = stratified_math500(load_jsonl(PUBLIC_DIR / "math500.jsonl"), limit, seed)
    out_path = RESULTS_DIR / f"modern-{tag}-math500.jsonl"
    done = load_done(out_path)

    with out_path.open("a") as out:
        for idx, task in enumerate(rows, 1):
            tid = task["unique_id"]
            if tid in done:
                continue
            guard.check()
            t0 = time.monotonic()
            resp = srv.chat(
                [
                    {"role": "system", "content": "Solve the math problem rigorously and place your final simplified answer inside \\boxed{}."},
                    {"role": "user", "content": task["problem"]},
                ],
                max_tokens=1536, temperature=0.0, reasoning_effort="medium",
            )
            dt = round(time.monotonic() - t0, 2)
            pred = extract_boxed(resp["content"]) or extract_boxed(resp["reasoning"])
            ok = math_equiv(pred, task["answer"])
            rec = {
                "id": tid, "level": task["level"], "subject": task["subject"],
                "passed": ok, "pred": pred, "gold": task["answer"],
                "wall_s": dt, "finish_reason": resp["finish_reason"],
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[tid] = rec
            cur_ok = sum(done[r["unique_id"]]["passed"] for r in rows if r["unique_id"] in done)
            print(f"[math500:{tag}] {idx:3d}/{len(rows)} L{task['level']} pass={ok!s:5s} pred={str(pred)[:20]} gold={task['answer'][:20]} ({dt:4.1f}s) | cum={cur_ok}/{len(done)}", flush=True)

    n = len(rows)
    p = sum(done[r["unique_id"]]["passed"] for r in rows)
    by_lvl = {}
    for lv in range(1, 6):
        sub = [done[r["unique_id"]] for r in rows if r["level"] == lv]
        if sub:
            by_lvl[f"L{lv}"] = f"{sum(x['passed'] for x in sub)}/{len(sub)}"
    summary = {
        "tag": tag, "suite": "math500", "passed": p, "total": n,
        "accuracy_pct": round(100.0 * p / n, 2), "by_level": by_lvl,
        "wall_s": round(sum(done[r["unique_id"]]["wall_s"] for r in rows), 1),
    }
    (RESULTS_DIR / f"modern-{tag}-math500-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_needle(srv: BenchServer, guard: DeltaSwapGuard, tag: str, lengths: list[int], depths: list[int]):
    rows = []
    sample_lines = "\n".join(
        f"Log {i:05d}: rack R{i % 503:03d}, sector S{(i * 7) % 97:02d}, parcel P{(i * 19) % 70001:05d}, checksum ok."
        for i in range(18000)
    )
    filler_tokens = srv.request("/tokenize", {"content": sample_lines, "add_special": False, "parse_special": True}, timeout=30)["tokens"]
    for tlen in lengths:
        for dp in depths:
            guard.check()
            passkey = f"KEY-{tlen}-{dp}-{((tlen * 31 + dp * 17) % 9000) + 1000}"
            marker = f"\nCRITICAL RECORD: The secret passkey for this ledger is {passkey}.\n"
            head = srv.request("/apply-template", {
                "messages": [{"role": "user", "content": "Read the warehouse log carefully and retrieve the exact CRITICAL RECORD secret passkey.\nSPLIT_HERE\nReply ONLY with the exact secret passkey string."}],
                "chat_template_kwargs": {"enable_thinking": False},
            })["prompt"]
            ps, ss = head.split("SPLIT_HERE")
            pt = srv.request("/tokenize", {"content": ps, "add_special": False, "parse_special": True})["tokens"]
            st = srv.request("/tokenize", {"content": ss, "add_special": False, "parse_special": True})["tokens"]
            mt = srv.request("/tokenize", {"content": marker, "add_special": False, "parse_special": True})["tokens"]
            avail = tlen - len(pt) - len(st) - len(mt)
            idx = int(avail * (dp / 100.0))
            prompt_toks = pt + filler_tokens[:idx] + mt + filler_tokens[idx:avail] + st
            t0 = time.monotonic()
            res = srv.request("/completion", {"prompt": prompt_toks, "n_predict": 32, "temperature": 0.0, "cache_prompt": False}, timeout=7200)
            dt = round(time.monotonic() - t0, 2)
            ans = (res.get("content") or "").strip()
            ok = passkey in ans
            tm = res.get("timings", {})
            rec = {"length": len(prompt_toks), "depth_pct": dp, "passkey": passkey, "answer": ans[:80], "passed": ok, "wall_s": dt,
                   "pp_tok_s": round(tm.get("prompt_per_second", 0.0), 2), "tg_tok_s": round(tm.get("predicted_per_second", 0.0), 2)}
            rows.append(rec)
            print(f"[needle:{tag}] ctx={len(prompt_toks):6d} depth={dp:2d}% pass={ok!s:5s} pp={rec['pp_tok_s']:5.1f} t/s ({dt:6.1f}s) ans={ans[:40]!r}", flush=True)
    summary = {"tag": tag, "suite": "needle", "passed": sum(r["passed"] for r in rows), "total": len(rows), "rows": rows}
    (RESULTS_DIR / f"modern-{tag}-needle-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="wsp")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--tag")
    ap.add_argument("--suites", nargs="+", choices=["humaneval", "ifeval", "gsm8k", "math500", "needle"], default=["humaneval", "ifeval", "gsm8k", "math500"])
    ap.add_argument("--he-limit", type=int, default=0)
    ap.add_argument("--ifeval-limit", type=int, default=120)
    ap.add_argument("--gsm-limit", type=int, default=150)
    ap.add_argument("--math-limit", type=int, default=100)
    ap.add_argument("--reasoning-budget", type=int, default=384, help="-1 for unlimited, >0 caps thinking tokens")
    ap.add_argument("--needle-lengths", type=int, nargs="+", default=[32768, 65536])
    ap.add_argument("--needle-depths", type=int, nargs="+", default=[10, 50, 90])
    ap.add_argument("--kv", choices=["q4_0", "q8_0"], default="q4_0")
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--validate-gold", action="store_true")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.validate_gold:
        validate_gold()
        return

    check_ac_power(args.allow_battery)
    model_path = args.model or ARMS[args.arm]
    tag = args.tag or args.arm
    guard = DeltaSwapGuard()
    out = {}

    short_suites = [s for s in args.suites if s != "needle"]
    if short_suites:
        with BenchServer(model_path, ctx=8192, ctk="q8_0", ctv="q8_0", reasoning_budget=args.reasoning_budget,
                         log_path=LOGS_DIR / f"modern-{tag}-short.log") as srv:
            if "humaneval" in short_suites:
                out["humaneval_and_plus"] = run_humaneval_pair(srv, guard, tag, args.he_limit)
            if "ifeval" in short_suites:
                out["ifeval_en_strict"] = run_ifeval(srv, guard, tag, args.ifeval_limit)
            if "gsm8k" in short_suites:
                out["gsm8k"] = run_gsm8k(srv, guard, tag, args.gsm_limit)
            if "math500" in short_suites:
                out["math500"] = run_math500(srv, guard, tag, args.math_limit)

    if "needle" in args.suites:
        max_ctx = max(131072, max(args.needle_lengths) + 2048)
        ctx = 262144 if max_ctx > 131072 else 131072
        with BenchServer(model_path, ctx=ctx, ctk=args.kv, ctv=args.kv, reasoning_budget=0,
                         log_path=LOGS_DIR / f"modern-{tag}-needle.log") as srv:
            out["needle"] = run_needle(srv, guard, tag, args.needle_lengths, args.needle_depths)

    out["memory_guard"] = {
        "max_pressure": guard.max_pressure,
        "max_delta_swap_mib": round(guard.max_d_swap, 2),
        "max_delta_swapouts_mib": round(guard.max_d_out, 2),
    }
    print("MODERN_BENCH_DONE:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
