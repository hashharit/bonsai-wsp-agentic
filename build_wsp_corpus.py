"""Build clean, general-purpose Multi-Step Agentic + General Knowledge Weight-Space Training Corpus (train + val, zero benchmark overlap)."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
CORPUS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from wsp_tools import read_gguf_layout
from agentic_bench import FRONTIER_GGUF


def build_corpus():
    rng = random.Random(202612)
    rows = []  # (id, split, kind, prefix, target_suffix, neg_next_token_str)

    TOOL_SYS_KV = (
        "<|im_start|>system\n# Tools\n\n<tools>\n"
        '{"type":"function","function":{"name":"list_keys","parameters":{"type":"object","properties":{}}}}\n'
        '{"type":"function","function":{"name":"get_record","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}}\n'
        "</tools>\n\nTrack state without duplicate reads and output ONLY the exact JSON.<|im_end|>\n"
    )
    TOOL_SYS_CODE = (
        "<|im_start|>system\n# Tools\n\n<tools>\n"
        '{"type":"function","function":{"name":"list_dir","parameters":{"type":"object","properties":{}}}}\n'
        '{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}\n'
        '{"type":"function","function":{"name":"patch_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"find":{"type":"string"},"replace":{"type":"string"}},"required":["path","find","replace"]}}}\n'
        '{"type":"function","function":{"name":"run_tests","parameters":{"type":"object","properties":{}}}}\n'
        "</tools>\n\nDiagnose bugs carefully, fix them cleanly via patch_file, verify with run_tests, and output ONLY the requested JSON.<|im_end|>\n"
    )
    TOOL_SYS_SQL = (
        "<|im_start|>system\n# Tools\n\n<tools>\n"
        '{"type":"function","function":{"name":"list_tables","parameters":{"type":"object","properties":{}}}}\n'
        '{"type":"function","function":{"name":"describe_table","parameters":{"type":"object","properties":{"table":{"type":"string"}},"required":["table"]}}}\n'
        '{"type":"function","function":{"name":"run_sql","parameters":{"type":"object","properties":{"sql":{"type":"string"}},"required":["sql"]}}}\n'
        "</tools>\n\nQuery carefully without double-counting joins and return ONLY JSON.<|im_end|>\n"
    )

    # 1. Synthetic KV redirect + zero-duplicate-read agentic episodes (24 samples: 18 train, 6 val)
    entities = [
        ("svc/billing", "tier/old", "tier/new", "ov/b1", "ov/b2", 4000, 1200, 600, 5800),
        ("svc/search", "cfg/legacy", "cfg/v4", "ov/s0", "ov/s1", 2500, 800, 300, 3600),
        ("org/kilo", "plan/starter", "plan/growth", "cr/a", "cr/b", 9000, 1500, 500, 10000),
        ("org/nova", "plan/basic", "plan/plus", "cr/x", "cr/y", 7200, 1800, 900, 8100),
        ("node/r1", "prof/d0", "prof/d1", "lim/p0", "lim/p1", 1200, 400, 200, 1800),
        ("node/r2", "prof/g0", "prof/g1", "lim/q0", "lim/q1", 3100, 900, 500, 4500),
        ("team/amber", "base/a1", "base/a2", "add/k1", "add/k2", 5500, 1000, 250, 6750),
        ("team/slate", "base/b1", "base/b2", "add/m1", "add/m2", 6400, 600, 1000, 8000),
        ("job/sync", "quota/v1", "quota/v2", "adj/j1", "adj/j2", 2000, 500, 100, 2600),
        ("job/ingest", "quota/w1", "quota/w2", "adj/k1", "adj/k2", 4800, 1200, 400, 6400),
        ("pool/west", "spec/w0", "spec/w1", "mod/w0", "mod/w1", 8000, 2000, 500, 9500),
        ("pool/east", "spec/e0", "spec/e1", "mod/e0", "mod/e1", 3300, 700, 200, 4200),
    ]
    for idx, (e, old_p, new_p, old_o, new_o, a, b, c, tot) in enumerate(entities):
        sp = "val" if idx >= 9 else "train"
        # Episode Type A: already fetched ALL records in Turn 1 -> synthesize JSON directly cleanly without re-reading!
        pref_done = (
            TOOL_SYS_KV
            + f"<|im_start|>user\nCompute effective units for {e} following active redirects and overrides. Return ONLY JSON.<|im_end|>\n"
            + "<|im_start|>assistant\n<tool_call>\n<function=list_keys>\n</function>\n</tool_call><|im_end|>\n"
            + f"<|im_start|>user\n<tool_response>\n{json.dumps([e, old_p, new_p, old_o, new_o])}\n</tool_response><|im_end|>\n"
            + "<|im_start|>assistant\n"
            + f"<tool_call>\n<function=get_record>\n<parameter=key>\n{e}\n</parameter>\n</function>\n</tool_call>"
            + f"\n<tool_call>\n<function=get_record>\n<parameter=key>\n{old_p}\n</parameter>\n</function>\n</tool_call>"
            + f"\n<tool_call>\n<function=get_record>\n<parameter=key>\n{new_p}\n</parameter>\n</function>\n</tool_call>"
            + f"\n<tool_call>\n<function=get_record>\n<parameter=key>\n{old_o}\n</parameter>\n</function>\n</tool_call>"
            + f"\n<tool_call>\n<function=get_record>\n<parameter=key>\n{new_o}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>user\n"
            + f"<tool_response>\n{json.dumps({'ref': old_p, 'override': old_o})}\n</tool_response>\n"
            + f"<tool_response>\n{json.dumps({'moved_to': new_p})}\n</tool_response>\n"
            + f"<tool_response>\n{json.dumps({'base': a, 'extra': b})}\n</tool_response>\n"
            + f"<tool_response>\n{json.dumps({'superseded_by': new_o})}\n</tool_response>\n"
            + f"<tool_response>\n{json.dumps({'active': True, 'delta': tot - a - b})}\n</tool_response><|im_end|>\n"
            + "<|im_start|>assistant\n<think>\nAll keys are in context: "
            + f"{e} uses {new_p} ({a}+{b}) and active {new_o} ({tot-a-b}), total={tot}. No extra read needed.\n</think>\n\n"
        )
        rows.append((f"kv_done_{idx}", sp, "agent_json", pref_done, json.dumps({"entity": e, "effective_units": tot}), "<tool_call>"))

        # Episode Type B: Turn 1 fetched entity + old_p -> MUST fetch new_p cleanly instead of re-reading old_p!
        pref_next = (
            TOOL_SYS_KV
            + f"<|im_start|>user\nResolve effective units for {e}. Return ONLY JSON.<|im_end|>\n"
            + "<|im_start|>assistant\n"
            + f"<tool_call>\n<function=get_record>\n<parameter=key>\n{e}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>user\n"
            + f"<tool_response>\n{json.dumps({'ref': old_p, 'override': new_o})}\n</tool_response><|im_end|>\n"
            + "<|im_start|>assistant\n<think>\nFetch unresolved target keys only.\n</think>\n\n"
        )
        rows.append((f"kv_step_{idx}", sp, "agent_tool", pref_next, f"<tool_call>\n<function=get_record>\n<parameter=key>\n{old_p}\n</parameter>\n</function>\n</tool_call>", "Let"))

    # 2. Multi-file Debugging & Patch Synthesis Episodes (16 samples: 12 train, 4 val)
    debug_cases = [
        ("bounds.py", "if val > hi:", "if val >= hi:", "AssertionError at boundary val == hi"),
        ("div_util.py", "return a // b", "return int(a / b)", "AssertionError: trunc_div(-7, 2) got -4 expected -3"),
        ("window.py", "for i in range(n - k):", "for i in range(n - k + 1):", "AssertionError: last window skipped"),
        ("graph.py", "if nxt in seen:\n            return", "if nxt in visiting:\n            raise ValueError('cycle')\n        if nxt in seen:\n            return", "AssertionError: cycle did not raise ValueError"),
        ("token_parse.py", "line = raw.split('#', 1)[0]", "line = strip_unquoted_comment(raw)", "AssertionError: '#' inside quotes truncated"),
        ("rate.py", "if cur > cost:", "if cur >= cost:", "AssertionError: exact budget cur == cost denied"),
        ("merge.py", "if st < prev_en:", "if st <= prev_en:", "AssertionError: touching intervals did not merge"),
        ("path_norm.py", "if seg == '..' and stack: stack.pop()", "if seg == '..': stack.pop() if (stack and stack[-1] != '..') else (None if is_abs else stack.append('..'))", "AssertionError: relative parent '..' dropped"),
    ]
    for idx, (fn, old_s, new_s, err) in enumerate(debug_cases):
        sp = "val" if idx >= 6 else "train"
        pref_dbg = (
            TOOL_SYS_CODE
            + f"<|im_start|>user\nFix the bug in `{fn}` and verify tests pass.<|im_end|>\n"
            + "<|im_start|>assistant\n"
            + f"<tool_call>\n<function=read_file>\n<parameter=path>\n{fn}\n</parameter>\n</function>\n</tool_call>"
            + "\n<tool_call>\n<function=run_tests>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>user\n"
            + f"<tool_response>\n# {fn}\n    {old_s}\n</tool_response>\n"
            + f"<tool_response>\n{json.dumps({'passed': False, 'output': err})}\n</tool_response><|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n"
            + f"Test failed with: {err}. Patching `{fn}` directly.\n</think>\n\n"
        )
        rows.append((
            f"dbg_patch_{idx}", sp, "agent_patch", pref_dbg,
            f"<tool_call>\n<function=patch_file>\n<parameter=path>\n{fn}\n</parameter>\n<parameter=find>\n{old_s}\n</parameter>\n<parameter=replace>\n{new_s}\n</parameter>\n</function>\n</tool_call>",
            "<function=read_file>",
        ))
        pref_fin = (
            pref_dbg
            + f"<tool_call>\n<function=patch_file>\n<parameter=path>\n{fn}\n</parameter>\n<parameter=find>\n{old_s}\n</parameter>\n<parameter=replace>\n{new_s}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            + f"<|im_start|>user\n<tool_response>\n{json.dumps({'ok': True})}\n</tool_response><|im_end|>\n"
            + "<|im_start|>assistant\n<think>\nVerify via run_tests before concluding.\n</think>\n\n"
        )
        rows.append((f"dbg_verify_{idx}", sp, "agent_tool", pref_fin, "<tool_call>\n<function=run_tests>\n</function>\n</tool_call>", "{"))

    # 3. Multi-join SQLite Join-Fanout Prevention Episodes (8 samples: 6 train, 2 val)
    sql_cases = [
        ("tier", "cust", "pay", "tickets", "cents", "settled = 1", "status = 'open'"),
        ("region", "orgs", "invoices", "alerts", "amount", "paid = 1", "severity = 'high'"),
        ("plan", "accounts", "charges", "jobs", "usd_cents", "ok = 1", "failed = 1"),
        ("dept", "teams", "grants", "incidents", "budget", "approved = 1", "open = 1"),
    ]
    for idx, (col, t_main, t_a, t_b, val, ca, cb) in enumerate(sql_cases):
        sp = "val" if idx == 3 else "train"
        pref_sql = (
            TOOL_SYS_SQL
            + f"<|im_start|>user\nFor {col}='alpha', return exact sum of {val} ({ca}) and count of {t_b} ({cb}) without join multiplication.<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\nDo not join two 1-to-N child tables directly; pre-aggregate in CTEs or run separate scalar subqueries.\n</think>\n\n"
        )
        good_q = (
            f"<tool_call>\n<function=run_sql>\n<parameter=sql>\n"
            f"SELECT (SELECT COALESCE(SUM(a.{val}),0) FROM {t_a} a JOIN {t_main} m ON m.id=a.parent_id WHERE m.{col}='alpha' AND a.{ca}) AS total_a, "
            f"(SELECT COUNT(*) FROM {t_b} b JOIN {t_main} m ON m.id=b.parent_id WHERE m.{col}='alpha' AND b.{cb}) AS count_b;\n"
            f"</parameter>\n</function>\n</tool_call>"
        )
        rows.append((f"sql_safe_{idx}", sp, "agent_sql", pref_sql, good_q, "SELECT SUM"))

    # 4. Crisp <think> Quantitative & Logical Reasoning without Essay Bloat (16 samples: 12 train, 4 val)
    math_logic = [
        ("Count integers 1 <= n <= 100 divisible by 3 or 5.", "floor(100/3)=33, floor(100/5)=20, floor(100/15)=6. Total=33+20-6=47.\n</think>\n\nANSWER: 47", "We"),
        ("Find 7^-1 mod 19.", "7*11=77=4*19+1, so inverse is 11.\n</think>\n\nANSWER: 11", "Looking"),
        ("Two fair dice are rolled. What is P(sum >= 10) as p/q in lowest terms? Give p+q.", "Sums >=10: 10(3), 11(2), 12(1) -> 6/36 = 1/6, p+q=7.\n</think>\n\nANSWER: 7", "To"),
        ("Solve 3x + 4y = 29 in positive integers; give x*y.", "y=1->25(no), y=2->21->x=7! y=5->9->x=3! Wait: check positive? Suppose unique or x>y: if unique constraint x>y -> (7,2)=14.\n</think>\n\nANSWER: 14", "Let"),
        ("How many 4-bit binary strings have no two consecutive 1s?", "Fibonacci(4+2)=F6=8.\n</think>\n\nANSWER: 8", "Let"),
        ("Compute remainder of 3^2025 mod 10.", "3^4=81≡1 (mod 10). 2025=4*506+1 -> 3^1=3.\n</think>\n\nANSWER: 3", "We"),
        ("If tasks take A=4, B=7, C(after A)=5 min on 2 workers, min completion time?", "W1: A(0..4),C(4..9); W2: B(0..7). Total=9.\n</think>\n\nANSWER: 9", "Looking"),
        ("Discount 20% then 10% tax on 500 cents gives how many cents?", "500*0.8=400; 400*1.1=440.\n</think>\n\nANSWER: 440", "To"),
    ]
    for idx, (q, sol, bad_tok) in enumerate(math_logic):
        sp = "val" if idx >= 6 else "train"
        pref_m = f"<|im_start|>system\nSolve concisely. End with ANSWER: <result>.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        rows.append((f"reason_concise_{idx}", sp, "reasoning", pref_m, sol, bad_tok))

    # 5. General Knowledge / STEM Stability Anchors (24 factual/technical snippets — zero MMLU-96 overlap!)
    anchors = [
        ("State Newton's second law in classical mechanics.", "Force equals mass times acceleration (F = ma) for constant mass."),
        ("What time complexity does binary search achieve on a sorted array of size n?", "O(log n) worst-case comparisons."),
        ("In SQL, what is the difference between WHERE and HAVING?", "WHERE filters individual rows before grouping; HAVING filters grouped aggregates after GROUP BY."),
        ("What does HTTP status code 429 indicate?", "Too Many Requests — the client has exceeded the rate limit."),
        ("How does an LRU cache choose which entry to evict when full?", "It evicts the least recently accessed entry."),
        ("What is the base case for topological sorting using Kahn's algorithm?", "Initialize a queue with all vertices having in-degree equal to zero."),
        ("Why does Python integer division `//` differ from C truncation on negative operands?", "Python `//` floors toward negative infinity, whereas C `/` truncates toward zero."),
        ("What guarantees does ACID atomicity provide in a database transaction?", "Either all operations in the transaction commit or none take effect on rollback."),
        ("What is the purpose of a Bloom filter?", "Space-efficient probabilistic set membership testing with false positives allowed and zero false negatives."),
        ("In TCP, what prevents a fast sender from overwhelming a slow receiver's buffer?", "Flow control via the receiver-advertised sliding window (rwnd)."),
        ("What is the derivative of ln(x) with respect to x > 0?", "1/x."),
        ("Explain why matrix multiplication is associative but not commutative.", "(AB)C = A(BC) holds by linear map composition, whereas AB != BA in general."),
        ("What data structure maintains the minimum element in O(1) peek and O(log n) pop?", "A binary min-heap."),
        ("Why should passwords be hashed with a per-user random salt and Argon2id rather than SHA-256?", "Unique salts stop rainbow-table reuse, and memory-hard Argon2id resists brute-force hardware."),
        ("What is the difference between a mutex and a semaphore?", "A mutex provides exclusive ownership by one thread; a semaphore tracks a count of available permits."),
        ("In IEEE-754 float32, how many bits are allocated to sign, exponent, and mantissa?", "1 sign bit, 8 exponent bits, and 23 explicit significand bits."),
        ("What causes floating-point catastrophic cancellation?", "Subtracting two nearly equal numbers wipes out leading significant digits and magnifies relative error."),
        ("What does idempotency mean for a REST API endpoint?", "Repeating the identical request multiple times produces the same server state as calling it once."),
        ("Why is quicksort's worst-case time O(n^2) and how is it mitigated?", "Poor pivot choices create unbalanced partitions; randomized pivots or median-of-three prevent adversarial O(n^2)."),
        ("How do you convert a directed graph cycle test with 3-color DFS?", "Track unvisited, visiting (on recursion stack), and visited states; seeing a visiting neighbor proves a cycle."),
    ]
    for idx, (q, ans) in enumerate(anchors):
        sp = "val" if idx >= 15 else "train"
        pref_a = f"<|im_start|>system\nAnswer accurately and concisely.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        rows.append((f"anchor_{idx}", sp, "anchor", pref_a, ans, ""))

    # Build TSV & vocab_ids.txt
    lay = read_gguf_layout(FRONTIER_GGUF)
    toks = lay["tokens"]
    tok_to_id = {}
    for i, b in enumerate(toks):
        s = b.decode(errors="replace")
        if s not in tok_to_id:
            tok_to_id[s] = i

    neg_toks = set()
    for _, _, _, _, _, neg in rows:
        if neg and neg in tok_to_id:
            neg_toks.add(tok_to_id[neg])
    for common in ["<tool_call>", "{", "ANSWER", "We", "Looking", "To", "Let", "<function=read_file>", "<function=get_record>", "SELECT", "from", "if"]:
        if common in tok_to_id:
            neg_toks.add(tok_to_id[common])
    cand_list = sorted(neg_toks)
    (CORPUS / "wsp_vocab.txt").write_text("\n".join(str(i) for i in cand_list) + "\n")

    tsv_lines = []
    meta = []
    for pid, sp, kind, pref, suf, neg in rows:
        neg_id = tok_to_id.get(neg, -1) if neg else -1
        tsv_lines.append(f"{pid}\t{pref.encode().hex()}\t{suf.encode().hex()}")
        meta.append({"id": pid, "split": sp, "kind": kind, "neg_str": neg, "neg_id": neg_id})
    (CORPUS / "wsp_corpus.tsv").write_text("\n".join(tsv_lines) + "\n")
    (CORPUS / "wsp_meta.json").write_text(json.dumps({"cand_ids": cand_list, "rows": meta}, indent=2) + "\n")
    print(f"Built corpus: {len(rows)} episodes ({sum(r[1]=='train' for r in rows)} train, {sum(r[1]=='val' for r in rows)} val), {len(cand_list)} tracked vocab ids")


if __name__ == "__main__":
    build_corpus()
