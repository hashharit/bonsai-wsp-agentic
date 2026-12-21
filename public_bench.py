#!/usr/bin/env python3
"""Standardized public benchmarks (HumanEval, GSM8K) and long-context needle recall runner.

Runs sequentially with a single llama-server process and strict macOS memory-pressure checks.
Zero extra dependencies beyond the Python standard library.
"""
import argparse
import ctypes
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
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
ARMS = {
    "atomic": ATOMIC_GGUF,
    "official": OFFICIAL_GGUF,
    "wsp": DEFAULT_WSP,
}

LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.sysctlbyname.argtypes = [
    ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t,
]


def _sysctl_bytes(name: bytes, size: int) -> bytes:
    buf = ctypes.create_string_buffer(size)
    length = ctypes.c_size_t(size)
    if LIBC.sysctlbyname(name, buf, ctypes.byref(length), None, 0) != 0:
        raise OSError(ctypes.get_errno(), f"sysctlbyname failed: {name.decode()}")
    return buf.raw[:length.value]


def mem_metrics() -> dict:
    import struct
    pressure, = struct.unpack("=i", _sysctl_bytes(b"kern.memorystatus_vm_pressure_level", 4))
    _, _, swap_used_b = struct.unpack_from("=QQQ", _sysctl_bytes(b"vm.swapusage", 64))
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
        raise RuntimeError(
            "Mac is running on Battery Power. Plug into AC power or pass --allow-battery to proceed."
        )


def assert_single_model_idle():
    res = subprocess.run(["/usr/bin/pgrep", "-x", "llama-server"], capture_output=True, text=True)
    if res.returncode == 0:
        raise RuntimeError(f"Another llama-server is already running (pids={res.stdout.strip()}). Stop it first.")


class DeltaSwapGuard:
    """Allows existing baseline idle macOS swap while blocking new swapping or pressure >= 2."""

    def __init__(self, max_delta_swap_mib: float = 768.0):
        self.start = mem_metrics()
        self.max_delta = max_delta_swap_mib
        self.max_pressure = self.start["pressure"]
        self.max_delta_swap = 0.0
        self.max_delta_swapouts = 0.0

    def check(self):
        m = mem_metrics()
        d_swap = m["swap_mib"] - self.start["swap_mib"]
        d_out = m["swapouts_mib"] - self.start["swapouts_mib"]
        self.max_pressure = max(self.max_pressure, m["pressure"])
        self.max_delta_swap = max(self.max_delta_swap, d_swap)
        self.max_delta_swapouts = max(self.max_delta_swapouts, d_out)
        if m["pressure"] != 1:
            raise RuntimeError(f"macOS memory pressure reached level {m['pressure']} (snapshot={m})")
        if d_swap > self.max_delta or d_out > self.max_delta:
            raise RuntimeError(f"Excessive new swap during benchmark: delta_swap={d_swap:.1f} MiB, delta_swapouts={d_out:.1f} MiB")
        return m


class BenchServer:
    """Managed single-slot llama-prism HTTP server."""

    def __init__(self, model_path: Path, *, ctx: int, ctk: str = "q4_0", ctv: str = "q4_0",
                 reasoning_effort: str = "medium", log_path: Path):
        self.model_path = Path(model_path).resolve(strict=True)
        self.ctx = ctx
        self.ctk = ctk
        self.ctv = ctv
        self.reasoning_effort = reasoning_effort
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.api_key = "wsp-public-bench"
        self.proc = None
        self.base_url = None
        self._log_file = None

    def __enter__(self):
        assert_single_model_idle()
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
            "--jinja",
            "--reasoning-format", "deepseek",
        ]
        self._log_file = self.log_path.open("wb")
        self.proc = subprocess.Popen(
            cmd, stdout=self._log_file, stderr=subprocess.STDOUT, start_new_session=True
        )
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with {self.proc.returncode}")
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
        if self._log_file is not None:
            self._log_file.close()

    def request(self, path: str, payload: dict | None = None, timeout: int = 300) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = Request(self.base_url + path, data=data, headers=headers)
        with urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def chat(self, messages: list[dict], *, max_tokens: int = 1024, temperature: float = 0.0,
             enable_thinking: bool = True, reasoning_effort: str | None = None,
             reasoning_budget_tokens: int = -1, timeout: int = 600) -> dict:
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
        if reasoning_budget_tokens >= 0:
            body["reasoning_budget_tokens"] = reasoning_budget_tokens
        res = self.request("/v1/chat/completions", body, timeout=timeout)
        choice = res["choices"][0]
        return {
            "content": (choice["message"].get("content") or ""),
            "reasoning": (choice["message"].get("reasoning_content") or ""),
            "finish_reason": choice.get("finish_reason"),
            "timings": res.get("timings", {}),
        }


# ---------------------------------------------------------------------------
# Grading & Extraction Helpers
# ---------------------------------------------------------------------------

def extract_python_solution(prompt: str, raw: str, entry_point: str) -> str:
    """Assemble full runnable Python module from completion (supports raw body or fenced code)."""
    code = raw.strip()
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", code, flags=re.S | re.I)
    if fenced:
        code = fenced[-1].strip()
    if f"def {entry_point}" in code:
        # Model returned a full implementation; prepend prompt imports/helpers if needed.
        prefix_lines = []
        for ln in prompt.splitlines():
            if ln.startswith(("from ", "import ")) and ln not in code:
                prefix_lines.append(ln)
        return ("\n".join(prefix_lines) + "\n" + code).strip() + "\n"
    # Model returned only the indented function body; ensure leading 4-space indent if stripped.
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = [("    " + l if l.strip() else l) for l in lines]
    return prompt + "\n".join(lines) + "\n"


def eval_humaneval_code(full_code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    program = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "check_task.py"
        script.write_text(program)
        try:
            res = subprocess.run(
                [sys.executable, str(script)],
                cwd=td, capture_output=True, text=True, timeout=timeout_s,
            )
            if res.returncode == 0:
                return True, "ok"
            err = (res.stderr or res.stdout or f"exit={res.returncode}").strip().splitlines()
            return False, err[-1][:200] if err else f"exit={res.returncode}"
        except subprocess.TimeoutExpired:
            return False, "timeout"


def parse_number(text: str) -> float | None:
    if not text:
        return None
    s = text.replace(",", "").replace("$", "").strip()
    # Handle fractions like 3/4
    m_frac = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", s)
    if m_frac and int(m_frac.group(2)) != 0:
        return int(m_frac.group(1)) / int(m_frac.group(2))
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not nums:
        return None
    return float(nums[-1])


def extract_gsm8k_answer(text: str) -> float | None:
    if not text:
        return None
    if "####" in text:
        val = parse_number(text.split("####")[-1])
        if val is not None:
            return val
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        val = parse_number(boxed[-1])
        if val is not None:
            return val
    return parse_number(text)


def numbers_match(pred: float | None, gold: float | None) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= 1e-6


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_done_ids(out_jsonl: Path) -> dict[str, dict]:
    done = {}
    if out_jsonl.exists():
        for row in load_jsonl(out_jsonl):
            done[str(row["id"])] = row
    return done


def validate_gold():
    he = load_jsonl(PUBLIC_DIR / "humaneval.jsonl")
    gsm = load_jsonl(PUBLIC_DIR / "gsm8k_test.jsonl")
    he_ok = 0
    for r in he:
        full = r["prompt"] + r["canonical_solution"]
        ok, err = eval_humaneval_code(full, r["test"], r["entry_point"])
        if not ok:
            raise RuntimeError(f"HumanEval gold failed on {r['task_id']}: {err}")
        he_ok += 1
    gsm_ok = 0
    for r in gsm:
        g = extract_gsm8k_answer(r["answer"])
        if g is None:
            raise RuntimeError(f"GSM8K gold parse failed on: {r['answer']}")
        gsm_ok += 1
    print(f"GOLD VALIDATION OK -> HumanEval canonical: {he_ok}/{len(he)} | GSM8K gold parsed: {gsm_ok}/{len(gsm)}")


def run_humaneval(srv: BenchServer, guard: DeltaSwapGuard, tag: str, limit: int):
    rows = load_jsonl(PUBLIC_DIR / "humaneval.jsonl")
    if limit > 0:
        rows = rows[:limit]
    out_path = RESULTS_DIR / f"public-{tag}-humaneval.jsonl"
    done = load_done_ids(out_path)
    passed = sum(1 for r in done.values() if r.get("passed"))

    with out_path.open("a") as out:
        for idx, task in enumerate(rows, 1):
            tid = task["task_id"]
            if tid in done:
                continue
            guard.check()
            t0 = time.monotonic()
            resp = srv.chat(
                [
                    {"role": "system", "content": "You are an expert Python programmer. Complete the requested Python function accurately. Output only Python code in a ```python block."},
                    {"role": "user", "content": f"Complete this Python function cleanly and pass all edge cases:\n\n```python\n{task['prompt']}\n```"},
                ],
                max_tokens=1024,
                temperature=0.0,
                reasoning_effort="medium",
                reasoning_budget_tokens=640,
            )
            dt = round(time.monotonic() - t0, 2)
            full_code = extract_python_solution(task["prompt"], resp["content"], task["entry_point"])
            ok, note = eval_humaneval_code(full_code, task["test"], task["entry_point"])
            passed += int(ok)
            rec = {
                "id": tid,
                "passed": ok,
                "note": note,
                "wall_s": dt,
                "finish_reason": resp["finish_reason"],
                "tok_s": round(resp["timings"].get("predicted_per_second", 0.0), 2),
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[tid] = rec
            print(f"[humaneval:{tag}] {idx:3d}/{len(rows)} {tid:14s} pass={ok!s:5s} ({dt:5.1f}s) | total={passed}/{len(done)}", flush=True)

    total = len(rows)
    passed = sum(1 for t in rows if done[t["task_id"]]["passed"])
    summary = {"tag": tag, "suite": "humaneval", "passed": passed, "total": total, "pass_at_1": round(100.0 * passed / total, 2)}
    (RESULTS_DIR / f"public-{tag}-humaneval-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_gsm8k(srv: BenchServer, guard: DeltaSwapGuard, tag: str, limit: int, seed: int = 42):
    all_rows = load_jsonl(PUBLIC_DIR / "gsm8k_test.jsonl")
    indexed = [{"id": f"gsm8k_{i:04d}", **r} for i, r in enumerate(all_rows)]
    if 0 < limit < len(indexed):
        rng = random.Random(seed)
        rows = rng.sample(indexed, limit)
    else:
        rows = indexed
    out_path = RESULTS_DIR / f"public-{tag}-gsm8k.jsonl"
    done = load_done_ids(out_path)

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
                    {"role": "system", "content": "Solve the math problem step by step and give the final numeric answer on the last line formatted strictly as: #### <number>"},
                    {"role": "user", "content": task["question"]},
                ],
                max_tokens=1024,
                temperature=0.0,
                reasoning_effort="medium",
                reasoning_budget_tokens=768,
            )
            dt = round(time.monotonic() - t0, 2)
            pred = extract_gsm8k_answer(resp["content"] or resp["reasoning"])
            ok = numbers_match(pred, gold)
            rec = {
                "id": tid,
                "passed": ok,
                "pred": pred,
                "gold": gold,
                "wall_s": dt,
                "finish_reason": resp["finish_reason"],
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[tid] = rec
            cur_ok = sum(1 for t in rows if t["id"] in done and done[t["id"]]["passed"])
            print(f"[gsm8k:{tag}] {idx:3d}/{len(rows)} {tid} pass={ok!s:5s} pred={pred} gold={gold} ({dt:5.1f}s) | total={cur_ok}/{len(done)}", flush=True)

    passed = sum(1 for t in rows if done[t["id"]]["passed"])
    summary = {"tag": tag, "suite": "gsm8k", "passed": passed, "total": len(rows), "accuracy_pct": round(100.0 * passed / len(rows), 2)}
    (RESULTS_DIR / f"public-{tag}-gsm8k-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_needle(srv: BenchServer, guard: DeltaSwapGuard, tag: str, lengths: list[int]):
    """Test multi-depth passkey recall at requested token lengths (up to 260K)."""
    results = []
    # Build deterministic haystack lines and tokenize once
    sample_lines = "\n".join(
        f"Log {i:05d}: rack R{i % 503:03d}, sector S{(i * 7) % 97:02d}, parcel P{(i * 19) % 70001:05d}, checksum ok."
        for i in range(18000)
    )
    filler_tokens = srv.request("/tokenize", {"content": sample_lines, "add_special": False, "parse_special": True}, timeout=30)["tokens"]

    for target_len in lengths:
        for depth_pct in (10, 50, 90):
            guard.check()
            passkey = f"NEEDLE-{target_len}-{depth_pct}-{((target_len * 31 + depth_pct) % 9000) + 1000}"
            marker = f"\nCRITICAL RECORD: The secret passkey for this ledger is {passkey}.\n"
            head_text = srv.request("/apply-template", {
                "messages": [{"role": "user", "content": "Read the warehouse log carefully. Later retrieve the exact CRITICAL RECORD secret passkey.\nSPLIT_HERE\nReply ONLY with the exact secret passkey string (nothing else)."}],
                "chat_template_kwargs": {"enable_thinking": False},
            })["prompt"]
            prefix_s, suffix_s = head_text.split("SPLIT_HERE")
            p_tok = srv.request("/tokenize", {"content": prefix_s, "add_special": False, "parse_special": True})["tokens"]
            s_tok = srv.request("/tokenize", {"content": suffix_s, "add_special": False, "parse_special": True})["tokens"]
            m_tok = srv.request("/tokenize", {"content": marker, "add_special": False, "parse_special": True})["tokens"]

            avail_filler = target_len - len(p_tok) - len(s_tok) - len(m_tok)
            if avail_filler <= 0:
                raise RuntimeError(f"target_len {target_len} too small")
            split_idx = int(avail_filler * (depth_pct / 100.0))
            prompt_tokens = p_tok + filler_tokens[:split_idx] + m_tok + filler_tokens[split_idx:avail_filler] + s_tok

            t0 = time.monotonic()
            res = srv.request("/completion", {
                "prompt": prompt_tokens,
                "n_predict": 32,
                "temperature": 0.0,
                "cache_prompt": False,
            }, timeout=7200)
            dt = round(time.monotonic() - t0, 2)
            ans = (res.get("content") or "").strip()
            ok = passkey in ans
            tm = res.get("timings", {})
            rec = {
                "length": len(prompt_tokens),
                "depth_pct": depth_pct,
                "passkey": passkey,
                "answer": ans[:80],
                "passed": ok,
                "wall_s": dt,
                "pp_tok_s": round(tm.get("prompt_per_second", 0.0), 2),
                "tg_tok_s": round(tm.get("predicted_per_second", 0.0), 2),
            }
            results.append(rec)
            print(f"[needle:{tag}] ctx={len(prompt_tokens):6d} depth={depth_pct:2d}% pass={ok!s:5s} pp={rec['pp_tok_s']:5.1f} t/s ({dt:6.1f}s) ans={ans[:40]!r}", flush=True)

    summary = {
        "tag": tag,
        "suite": "needle",
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "rows": results,
    }
    (RESULTS_DIR / f"public-{tag}-needle-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Run standardized public benchmarks & needle recall.")
    ap.add_argument("--arm", choices=sorted(ARMS), default="wsp")
    ap.add_argument("--model", type=Path, help="Optional explicit GGUF path (overrides --arm)")
    ap.add_argument("--tag", help="Output result tag (defaults to --arm)")
    ap.add_argument("--suites", nargs="+", choices=["humaneval", "gsm8k", "needle"], default=["humaneval", "gsm8k"])
    ap.add_argument("--he-limit", type=int, default=0, help="0 = full 164 HumanEval problems")
    ap.add_argument("--gsm-limit", type=int, default=200, help="0 = full 1319 GSM8K test set (default: 200 seeded sample)")
    ap.add_argument("--needle-lengths", type=int, nargs="+", default=[65536, 131072, 260096])
    ap.add_argument("--kv", choices=["q4_0", "q8_0"], default="q4_0")
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--validate-gold", action="store_true", help="Verify HumanEval & GSM8K dataset gold answers locally without running LLM")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.validate_gold:
        validate_gold()
        return

    check_ac_power(args.allow_battery)
    model_path = args.model or ARMS[args.arm]
    tag = args.tag or args.arm
    guard = DeltaSwapGuard()
    all_summaries = {}

    if "humaneval" in args.suites or "gsm8k" in args.suites:
        with BenchServer(model_path, ctx=8192, ctk="q8_0", ctv="q8_0",
                         log_path=LOGS_DIR / f"public-{tag}-short.log") as srv:
            if "humaneval" in args.suites:
                all_summaries["humaneval"] = run_humaneval(srv, guard, tag, args.he_limit)
            if "gsm8k" in args.suites:
                all_summaries["gsm8k"] = run_gsm8k(srv, guard, tag, args.gsm_limit)

    if "needle" in args.suites:
        with BenchServer(model_path, ctx=262144, ctk=args.kv, ctv=args.kv, reasoning_effort="medium",
                         log_path=LOGS_DIR / f"public-{tag}-needle.log") as srv:
            all_summaries["needle"] = run_needle(srv, guard, tag, args.needle_lengths)

    all_summaries["memory_guard"] = {
        "max_pressure": guard.max_pressure,
        "max_delta_swap_mib": round(guard.max_delta_swap, 2),
        "max_delta_swapouts_mib": round(guard.max_delta_swapouts, 2),
    }
    print("FINAL SUMMARY:", json.dumps(all_summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
