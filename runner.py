"""Strict single-worker, zero-swap resource-locked runner for Apple M3 Pro (36 GiB)."""
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib import request

ROOT = Path(__file__).resolve().parent
LOCAL_AI = ROOT.parent
ASSETS = Path(os.environ.get("BONSAI_ASSETS_DIR", LOCAL_AI / ".bonsai-262k-benchmark"))
LLAMA_DIR = Path(os.environ.get("BONSAI_LLAMA_DIR", ASSETS / "llama-prism-b12232-f702476"))
LLAMA_SERVER = LLAMA_DIR / "llama-server"
RELEASE_CACHE = Path(os.environ.get("BONSAI_RELEASE_CACHE", LOCAL_AI / "bonsai-wsp-internal" / "release_cache"))
ATOMIC_GGUF = Path(os.environ.get("BONSAI_ATOMIC_GGUF", ASSETS / "Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf"))
OFFICIAL_GGUF = Path(os.environ.get("BONSAI_OFFICIAL_GGUF", ASSETS / "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
LOCK_FILE = Path("/tmp/bonsai_wsp_frontier_model.lock")
MODEL_PROCS = ("llama-server", "llama-cli", "choices", "math_worker", "probe", "wsp_probe")
OPENER = request.build_opener(request.ProxyHandler({}))


def snapshot():
    sysctl = lambda name: subprocess.check_output(["/usr/sbin/sysctl", "-n", name], text=True).strip()
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page_bytes = int(re.search(r"page size of (\d+) bytes", vm).group(1))
    def gib(prefix):
        m = re.search(r"^" + prefix + r":\s+(\d+)\.", vm, re.M)
        return round(int(m.group(1)) * page_bytes / 2**30, 3) if m else 0.0
    swap = float(re.search(r"used =\s*([\d.]+)M", sysctl("vm.swapusage")).group(1))
    return {
        "pressure": int(sysctl("kern.memorystatus_vm_pressure_level")),
        "free_gib": gib("Pages free"),
        "inactive_gib": gib("Pages inactive"),
        "wired_gib": gib("Pages wired down"),
        "swap_used_mib": swap,
    }


def assert_no_busy_models():
    for name in MODEL_PROCS:
        res = subprocess.run(["/usr/bin/pgrep", "-x", name], capture_output=True, text=True)
        if res.returncode == 0:
            raise RuntimeError(f"Busy model process {name}: pids={res.stdout.strip()}")


def release_other_caches(active_path: Path):
    if not RELEASE_CACHE.exists():
        return
    active_resolved = active_path.resolve()
    candidates = [ATOMIC_GGUF, OFFICIAL_GGUF]
    for p in LOCAL_AI.rglob("*.gguf"):
        candidates.append(p)
    seen = set()
    for p in candidates:
        if not p.exists():
            continue
        rp = p.resolve()
        if rp in seen or rp == active_resolved:
            continue
        seen.add(rp)
        subprocess.run([str(RELEASE_CACHE), str(rp)], check=False)


class ExclusiveModelLock:
    def __init__(self, active_model: Path):
        self.active_model = active_model
        self.fd = None

    def __enter__(self):
        self.fd = os.open(LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        assert_no_busy_models()
        release_other_caches(self.active_model)
        snap = snapshot()
        avail = snap["free_gib"] + 0.5 * snap["inactive_gib"]
        if snap["pressure"] != 1 or snap["swap_used_mib"] > 0.0 or avail < 7.5:
            raise RuntimeError(f"Memory preflight failed (require pressure==1, swap==0, avail>=7.5GiB): {snap}")
        return snap

    def __exit__(self, exc_type, exc, tb):
        try:
            release_other_caches(Path("/nonexistent_release_all"))
        finally:
            if self.fd is not None:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
                os.close(self.fd)
                self.fd = None


def kill_process(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


class GuardedServer:
    """Context manager running one guarded llama-server on an ephemeral loopback port."""
    def __init__(self, model_path: Path, *, ctx=8192, batch=512, ubatch=256,
                 threads=6, ctk="q8_0", ctv="q8_0", cache_prompt=True,
                 extra_args=None, log_path: Path = None):
        self.model_path = Path(model_path).resolve(strict=True)
        self.ctx = ctx
        self.batch = batch
        self.ubatch = ubatch
        self.threads = threads
        self.ctk = ctk
        self.ctv = ctv
        self.cache_prompt = cache_prompt
        self.extra_args = list(extra_args or [])
        self.log_path = log_path or (ROOT / "logs" / "last-server.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.api_key = "wsp-frontier-local"
        self.lock = None
        self.proc = None
        self.base_url = None
        self._stop_evt = threading.Event()
        self._guard_err = []
        self._guard_thread = None
        self.max_swap_mib = 0.0
        self.max_pressure = 1

    def __enter__(self):
        self.lock = ExclusiveModelLock(self.model_path)
        pre = self.lock.__enter__()
        self.max_swap_mib = pre["swap_used_mib"]
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        args = [
            str(LLAMA_SERVER),
            "-m", str(self.model_path),
            "--alias", "bonsai-eval",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key", self.api_key,
            "-c", str(self.ctx),
            "-np", "1",
            "-b", str(self.batch),
            "-ub", str(self.ubatch),
            "-t", str(self.threads),
            "-ngl", "99",
            "-fa", "on",
            "-ctk", self.ctk,
            "-ctv", self.ctv,
            "--fit", "off",
            "--no-ui",
            "--jinja",
            "--no-warmup",
            "--cache-ram", "0",
            "--cache-prompt" if self.cache_prompt else "--no-cache-prompt",
            "--no-context-shift",
            "--reasoning-format", "deepseek",
        ] + self.extra_args
        env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(self.log_path.parent), "TMPDIR": "/tmp"}
        self._log_fp = self.log_path.open("w")
        self.proc = subprocess.Popen(
            args, stdout=self._log_fp, stderr=self._log_fp,
            env=env, start_new_session=True
        )
        self._stop_evt.clear()
        self._guard_thread = threading.Thread(target=self._monitor, daemon=True)
        self._guard_thread.start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            if self._guard_err:
                raise RuntimeError(f"Memory guard aborted startup: {self._guard_err[0]}")
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with {self.proc.returncode}; check {self.log_path}")
            try:
                req = request.Request(self.base_url + "/health", headers={"Authorization": "Bearer " + self.api_key})
                with OPENER.open(req, timeout=1) as resp:
                    if json.load(resp).get("status") == "ok":
                        return self
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError("llama-server startup timeout")

    def _monitor(self):
        while not self._stop_evt.is_set() and self.proc.poll() is None:
            try:
                s = snapshot()
                self.max_pressure = max(self.max_pressure, s["pressure"])
                self.max_swap_mib = max(self.max_swap_mib, s["swap_used_mib"])
                if s["pressure"] != 1 or s["swap_used_mib"] > 0.0:
                    self._guard_err.append(s)
                    kill_process(self.proc)
                    return
            except Exception as e:
                self._guard_err.append(str(e))
                return
            self._stop_evt.wait(1.0)

    def chat(self, messages, *, max_tokens=1536, temperature=0.0, seed=43,
             enable_thinking=True, reasoning_effort="medium",
             reasoning_budget_tokens=-1, tools=None, tool_choice=None,
             cache_prompt=False, timeout=180, extra=None):
        if self._guard_err:
            raise RuntimeError(f"Memory guard triggered: {self._guard_err[0]}")
        body = {
            "model": "bonsai-eval",
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "cache_prompt": cache_prompt,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if enable_thinking and reasoning_effort:
            body["chat_template_kwargs"]["reasoning_effort"] = reasoning_effort
        if reasoning_budget_tokens is not None and reasoning_budget_tokens >= 0:
            body["reasoning_budget_tokens"] = reasoning_budget_tokens
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if extra:
            body.update(extra)
        req = request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key},
        )
        t0 = time.monotonic()
        with OPENER.open(req, timeout=timeout) as resp:
            obj = json.load(resp)
        dt = time.monotonic() - t0
        if self._guard_err:
            raise RuntimeError(f"Memory guard triggered during request: {self._guard_err[0]}")
        choice = obj["choices"][0]
        msg = choice["message"]
        return {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"),
            "usage": obj.get("usage") or {},
            "timings": obj.get("timings") or {},
            "elapsed_s": round(dt, 3),
        }

    def __exit__(self, exc_type, exc, tb):
        self._stop_evt.set()
        if self.proc is not None:
            kill_process(self.proc)
        if self._guard_thread is not None:
            self._guard_thread.join(timeout=2)
        if hasattr(self, "_log_fp"):
            self._log_fp.close()
        if self.lock is not None:
            self.lock.__exit__(exc_type, exc, tb)


def run_guarded_native(cmd, model_path: Path, log_path: Path, timeout=900):
    with ExclusiveModelLock(Path(model_path)):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
            t0 = time.monotonic()
            try:
                while proc.poll() is None:
                    s = snapshot()
                    if s["pressure"] != 1 or s["swap_used_mib"] > 0.0:
                        raise RuntimeError(f"Memory guard stopped native worker: {s}")
                    if time.monotonic() - t0 > timeout:
                        raise TimeoutError("Native worker timeout")
                    time.sleep(1.0)
                if proc.returncode != 0:
                    raise RuntimeError(f"Native worker exited {proc.returncode}; see {log_path}")
            finally:
                kill_process(proc)
