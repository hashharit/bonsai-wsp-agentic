"""Build frontier-difficulty multi-step agentic training tasks (agentic_hard_train.json) — 100% independent of all eval suites."""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from agentic_bench import CORPUS, RESULTS, FRONTIER_GGUF, run_agentic_task, run_code_tests, GuardedServer


def build_hard_train():
    tasks = []

    # 1. Cross-file dual-bug: lexer.py + parser.py (fixing lexer unary '-' exposes precedence/paren or division bug in parser)
    tasks.append({
        "id": "hard_tr_patch_1",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 12,
        "prompt": (
            "Explore all project files (`list_dir`, `read_file`), run `run_tests`, fix ALL bugs across the codebase using `patch_file`, "
            "confirm every assertion passes with `run_tests`, and return ONLY JSON: {\"fixed_files\": [<sorted filenames>], \"passed_tests\": <int>}."
        ),
        "files": {
            "lexer.py": (
                "def tokenize(s):\n"
                "    out, i = [], 0\n"
                "    while i < len(s):\n"
                "        if s[i].isspace():\n"
                "            i += 1\n"
                "        elif s[i].isdigit():\n"
                "            j = i\n"
                "            while j < len(s) and s[j].isdigit(): j += 1\n"
                "            out.append(('NUM', int(s[i:j])))\n"
                "            i = j\n"
                "        elif s[i] in '+*()-':\n" # BUG 1: '/' missing!
                "            out.append(('OP', s[i]))\n"
                "            i += 1\n"
                "        else:\n"
                "            raise ValueError(s[i])\n"
                "    return out\n"
            ),
            "calc_engine.py": (
                "from lexer import tokenize\n"
                "def eval_rpn_tokens(tokens):\n"
                "    st = []\n"
                "    for k, v in tokens:\n"
                "        if k == 'NUM':\n"
                "            st.append(v)\n"
                "        elif k == 'OP':\n"
                "            b, a = st.pop(), st.pop()\n"
                "            if v == '+': st.append(a + b)\n"
                "            elif v == '-': st.append(a - b)\n"
                "            elif v == '*': st.append(a * b)\n"
                "            elif v == '/': st.append(a // b)\n"  # BUG 2: Python // floors negatives toward -inf; spec wants trunc-toward-zero int(a/b)!
                "    return st[0]\n"
            ),
            "test_calc_engine.py": (
                "from lexer import tokenize\n"
                "from calc_engine import eval_rpn_tokens\n"
                "assert eval_rpn_tokens(tokenize('3 4 + 2 *')) == 14\n"
                "assert eval_rpn_tokens(tokenize('10 3 /')) == 3\n"
                "assert eval_rpn_tokens(tokenize('0 7 - 2 /')) == -3\n"
                "assert eval_rpn_tokens(tokenize('9 2 - 3 *')) == 21\n"
            ),
        },
        "expected": {"fixed_files": ["calc_engine.py", "lexer.py"], "passed_tests": 4},
    })

    # 2. Cross-file route matcher + middleware precedence
    tasks.append({
        "id": "hard_tr_patch_2",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 12,
        "prompt": (
            "Explore all project files, run `run_tests`, fix ALL bugs across `matcher.py` and `router.py`, "
            "re-run `run_tests` until passing, and reply ONLY with JSON: {\"fixed_files\": [<sorted filenames>], \"passed_tests\": <int>}."
        ),
        "files": {
            "matcher.py": (
                "def match_pattern(pattern, path):\n"
                "    # Exact segments match literally; `:name` matches 1 non-empty segment.\n"
                "    # Spec: trailing slashes on pattern/path should be ignored consistently.\n"
                "    p_segs = pattern.strip('/').split('/') if pattern.strip('/') else []\n"
                "    r_segs = path.strip('/').split('/') if path.strip('/') else []\n"
                "    if len(p_segs) != len(r_segs):\n"
                "        return None\n"
                "    params, score = {}, 0\n"
                "    for ps, rs in zip(p_segs, r_segs):\n"
                "        if ps.startswith(':'):\n"
                "            params[ps[1:]] = rs\n"
                "            score += 1\n"  # parameterized seg scores 1, literal scores 10 -> wait BUG: literal scores 0 instead of 10!
                "        elif ps == rs:\n"
                "            score += 0\n"
                "        else:\n"
                "            return None\n"
                "    return (score, params)\n"
            ),
            "router.py": (
                "from matcher import match_pattern\n"
                "def dispatch(routes, path):\n"
                "    # routes: list of (pattern, handler). Pick match with HIGHEST specificity score.\n"
                "    best = None\n"
                "    for pat, handler in routes:\n"
                "        m = match_pattern(pat, path)\n"
                "        if m is not None:\n"
                "            return (handler, m[1])\n"  # BUG 2: returns first match instead of highest specificity score!
                "    return None\n"
            ),
            "test_router.py": (
                "from router import dispatch\n"
                "routes = [('/users/:id', 'user_dyn'), ('/users/me', 'user_me'), ('/v1/:org/:repo', 'repo_dyn'), ('/v1/core/:repo', 'core_repo')]\n"
                "assert dispatch(routes, '/users/me/') == ('user_me', {})\n"
                "assert dispatch(routes, '/users/42') == ('user_dyn', {'id': '42'})\n"
                "assert dispatch(routes, '/v1/core/bonsai') == ('core_repo', {'repo': 'bonsai'})\n"
                "assert dispatch(routes, '/unknown') is None\n"
            ),
        },
        "expected": {"fixed_files": ["matcher.py", "router.py"], "passed_tests": 4},
    })

    # 3. Token-bucket + burst window rate limiter (two subtle bugs: refill float rounding & stale burst cap)
    tasks.append({
        "id": "hard_tr_patch_3",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 12,
        "prompt": (
            "Inspect the project, run `run_tests`, fix the bugs in `limiter.py` so every assertion passes, "
            "verify via `run_tests`, and return ONLY JSON: {\"fixed_files\": [\"limiter.py\"], \"passed_tests\": <int>}."
        ),
        "files": {
            "limiter.py": (
                "class TokenBucket:\n"
                "    def __init__(self, cap, rate_per_sec):\n"
                "        self.cap = cap\n"
                "        self.rate = rate_per_sec\n"
                "        self.tokens = cap\n"
                "        self.last_t = 0\n"
                "    def allow(self, now, cost=1):\n"
                "        dt = now - self.last_t\n"  # BUG: if now goes backward or first call is at now>0, fine if monotonic, wait: self.last_t updated EVEN WHEN denied? Actually tokens refill regardless of allow! Look: self.tokens += dt * self.rate (forgot min(self.cap, ...))! AND self.last_t should update! What about cost > tokens?
                "        self.tokens = self.tokens + dt * self.rate\n"
                "        self.last_t = now\n"
                "        if self.tokens > cost:\n" # BUG 2: strictly > instead of >=!
                "            self.tokens -= cost\n"
                "            return True\n"
                "        return False\n"
            ),
            "test_limiter.py": (
                "from limiter import TokenBucket\n"
                "tb = TokenBucket(cap=4, rate_per_sec=1)\n"
                "assert tb.allow(100, 4) is True\n"     # initial tokens capped at 4 even at now=100! Wait: 4 + 100*1 = 104 if not capped! And >=4 needed!
                "assert tb.allow(100, 1) is False\n"    # if uncapped, this would wrongly return True!
                "assert tb.allow(102, 2) is True\n"     # refilled 2 tokens -> == 2 needed!
                "assert tb.allow(102, 1) is False\n"
            ),
        },
        "expected": {"fixed_files": ["limiter.py"], "passed_tests": 4},
    })

    # 4. Multi-hop KV ops with nested redirects, percentage + surcharge precedence & multi-record join
    tasks.append({
        "id": "hard_tr_ops_1",
        "family": "ops_recovery",
        "kind": "kv_loop",
        "max_turns": 12,
        "prompt": (
            "Compute the final monthly invoice in cents for workspace `ws/mercury` using `list_keys` and `get_record`. "
            "Resolve plan redirects, active overrides (ignore disabled/superseded), seat/storage tiers, and region tax rules cleanly. "
            "Do NOT re-read records you already fetched. "
            "Return ONLY JSON: {\"workspace\": \"ws/mercury\", \"final_cents\": <int>, \"applied_override\": <string or null>}."
        ),
        "records": {
            "ws/mercury": {"region": "reg/eu_de", "plan": "plan/team_legacy", "seats": 12, "storage_gb": 250, "override": "ov/merc_1"},
            "plan/team_legacy": {"deprecated": True, "replacement": "plan/team_v3"},
            "plan/team_v3": {"base_cents": 5000, "seat_cents": 800, "free_seats": 5, "storage_gb_included": 100, "extra_gb_cents": 15},
            # seat cost: (12-5)*800 = 5600; storage: (250-100)*15 = 2250; subtotal = 5000 + 5600 + 2250 = 12850
            "ov/merc_1": {"status": "superseded", "next": "ov/merc_2"},
            "ov/merc_2": {"status": "active", "discount_pct_before_tax": 20},
            # after 20% discount: 12850 * 0.8 = 10280
            "reg/eu_de": {"tax_pct": 10, "round": "floor"},
            # tax 10% on 10280 = +1028 -> 11308!
        },
        "expected": {"workspace": "ws/mercury", "final_cents": 11308, "applied_override": "ov/merc_2"},
    })

    # 5. Deep redirect chain + partial fallback + conflicting weights
    tasks.append({
        "id": "hard_tr_ops_2",
        "family": "ops_recovery",
        "kind": "kv_loop",
        "max_turns": 12,
        "prompt": (
            "Find the total cost in cents to fulfill order `ord/88` using `list_keys` and `get_record` WITHOUT duplicate key reads. "
            "Resolve SKU aliases, apply valid coupon rules (stacking prohibited: take whichever yields the LOWER final total), and add shipping. "
            "Return ONLY JSON: {\"order\": \"ord/88\", \"best_coupon\": <string>, \"final_cents\": <int>}."
        ),
        "records": {
            "ord/88": {"items": [{"sku": "s/widget", "qty": 4}, {"sku": "s/gizmo_old", "qty": 3}], "coupons": ["cp/flat", "cp/pct"], "ship_tier": "ship/express"},
            "s/widget": {"unit_cents": 900, "category": "hw"},
            "s/gizmo_old": {"moved_to": "s/gizmo_v2"},
            "s/gizmo_v2": {"unit_cents": 1400, "category": "hw"},
            # items subtotal: 4*900 + 3*1400 = 3600 + 4200 = 7800
            "cp/flat": {"discount_cents": 1200, "free_shipping": False},
            # flat => 7800 - 1200 = 6600 + 950 ship = 7550
            "cp/pct": {"discount_pct": 10, "free_shipping": True, "min_subtotal_cents": 7000},
            # pct => 7800 * 0.90 = 7020 + 0 ship = 7020 (LOWER than 7550!)
            "ship/express": {"cents": 950},
        },
        "expected": {"order": "ord/88", "best_coupon": "cp/pct", "final_cents": 7020},
    })

    # 6. Multi-join SQLite WITH join-fanout trap! (Joining orders AND tickets directly multiplies sums!)
    tasks.append({
        "id": "hard_tr_sql_1",
        "family": "sql_investigate",
        "kind": "sql_loop",
        "max_turns": 12,
        "prompt": (
            "Use `list_tables`, `describe_table`, and `run_sql`. "
            "For customer tier `'enterprise'`, compute BOTH total settled payment cents AND total open support tickets across all customers in that tier. "
            "(Be careful not to double-count payments or tickets across 1-to-N joins!). "
            "Return ONLY JSON: {\"tier\": \"enterprise\", \"settled_cents\": <int>, \"open_tickets\": <int>}."
        ),
        "sql_init": (
            "CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, tier TEXT);"
            "CREATE TABLE payments(id INTEGER PRIMARY KEY, cust_id INTEGER, cents INTEGER, settled INTEGER);"
            "CREATE TABLE tickets(id INTEGER PRIMARY KEY, cust_id INTEGER, status TEXT);"
            "INSERT INTO customers VALUES (1,'Apex','enterprise'),(2,'Bolt','enterprise'),(3,'Crate','starter');"
            "INSERT INTO payments VALUES (1,1,5000,1),(2,1,3000,1),(3,2,4000,1),(4,2,9999,0),(5,3,8000,1);"
            "INSERT INTO tickets VALUES (1,1,'open'),(2,1,'open'),(3,1,'closed'),(4,2,'open'),(5,3,'open');"
            # Apex(1): 8000 settled, 2 open tickets. Bolt(2): 4000 settled, 1 open ticket. Total: 12000 cents, 3 open tickets!
        ),
        "expected": {"tier": "enterprise", "settled_cents": 12000, "open_tickets": 3},
    })

    # 7. SQLite NULL + COALESCE + ranking tie-break + excluding voided events
    tasks.append({
        "id": "hard_tr_sql_2",
        "family": "sql_investigate",
        "kind": "sql_loop",
        "max_turns": 12,
        "prompt": (
            "Inspect SQLite via `list_tables`, `describe_table`, `run_sql`. "
            "Find which region had the highest NET growth (sum of `delta` where `kind != 'void'`, treating NULL region overrides carefully if any), "
            "among regions with at least 2 active sensors (`sensors.active = 1`). "
            "Return ONLY JSON: {\"region\": <string>, \"net_delta\": <int>}."
        ),
        "sql_init": (
            "CREATE TABLE sensors(id INTEGER PRIMARY KEY, region TEXT, active INTEGER);"
            "CREATE TABLE readings(id INTEGER PRIMARY KEY, sensor_id INTEGER, delta INTEGER, kind TEXT);"
            "INSERT INTO sensors VALUES (1,'north',1),(2,'north',1),(3,'south',1),(4,'south',0),(5,'west',1),(6,'west',1);"
            "INSERT INTO readings VALUES "
            "(1,1,40,'ok'),(2,2,-10,'ok'),(3,2,99,'void'),"   # north: 2 active, net=30
            "(4,3,80,'ok'),(5,4,50,'ok'),"                    # south: only 1 active (<2)!
            "(6,5,25,'ok'),(7,6,15,'ok'),(8,6,-5,'ok');"      # west: 2 active, net=35!
        ),
        "expected": {"region": "west", "net_delta": 35},
    })

    # 8. Hard stateful planner with precedence + resource conflict + conditional cost
    tasks.append({
        "id": "hard_tr_plan_1",
        "family": "planner_loop",
        "kind": "file_loop",
        "max_turns": 12,
        "prompt": (
            "Read all configuration and scheduling files (`list_dir`, `read_file`). "
            "Determine the minimum total penalty across 3 jobs (J1, J2, J3) run sequentially on a single machine (no overlap, zero idle needed). "
            "A job finishing AFTER its deadline pays `delay_min * penalty_per_min`; obey prerequisite constraints in `order.txt`. "
            "Return ONLY JSON: {\"order\": [<job ids>], \"total_penalty\": <int>}."
        ),
        "files": {
            "jobs.json": json.dumps([
                {"id": "J1", "dur": 4, "deadline": 6, "pen": 10},
                {"id": "J2", "dur": 3, "deadline": 4, "pen": 8},
                {"id": "J3", "dur": 5, "deadline": 10, "pen": 6},
            ]),
            "order.txt": "J1 must finish before J3 starts.",
        },
        # Valid perms (J1 before J3):
        # 1) J1, J2, J3: J1@4 (lat 0), J2@7 (lat 3 * 8 = 24), J3@12 (lat 2 * 6 = 12) => 36
        # 2) J1, J3, J2: J1@4 (0), J3@9 (0), J2@12 (lat 8 * 8 = 64) => 64
        # 3) J2, J1, J3: J2@3 (0), J1@7 (lat 1 * 10 = 10), J3@12 (lat 2 * 6 = 12) => 22! (OPTIMAL)
        "expected": {"order": ["J2", "J1", "J3"], "total_penalty": 22},
    })

    return tasks


def main():
    tasks = build_hard_train()
    # Self-verify bugs fail pre-patch
    for t in tasks:
        if t["kind"] == "code_loop":
            ok, _, _ = run_code_tests(t["files"])
            assert not ok, f"Buggy hard task {t['id']} passed!"
    p = CORPUS / "agentic_hard_train.json"
    p.write_text(json.dumps(tasks, indent=2) + "\n")
    print(f"Saved {len(tasks)} hard agentic train tasks -> {p}", flush=True)

    rows = []
    with GuardedServer(FRONTIER_GGUF, ctx=8192, extra_args=["--no-reasoning-preserve"], log_path=ROOT / "logs" / "frontier-hard-train.log") as srv:
        for t in tasks:
            r = run_agentic_task(srv, t, reasoning_effort="medium")
            rows.append(r)
            print(f"[frontier-hard:train] {r['id']:15s} fam={r['family']:15s} pass={str(r['passed']):5s} dup={r['dup_reads']} inv={r['invalid_calls']} t={len(r['turns'])} fin={r['finish']} {r['elapsed_s']}s", flush=True)
        mswap, mpres = srv.max_swap_mib, srv.max_pressure
    (RESULTS / "frontier-hard-train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    summary = {
        "total_pass": sum(r["passed"] for r in rows), "total_n": len(rows),
        "dup_reads": sum(r["dup_reads"] for r in rows),
        "invalid_calls": sum(r["invalid_calls"] for r in rows),
        "max_swap_mib": mswap, "max_pressure": mpres,
    }
    (RESULTS / "frontier-hard-train-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
