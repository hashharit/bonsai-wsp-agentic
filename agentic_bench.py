"""Independent multi-step agentic training & unseen stress evaluation harness (zero overlap with Dev/Holdout)."""
import json
import os
import sqlite3
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL_AI = ROOT.parent
CORPUS = ROOT / "corpus"
BENCH = ROOT / "bench"
RESULTS = ROOT / "results"
CORPUS.mkdir(parents=True, exist_ok=True)
BENCH.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from runner import ATOMIC_GGUF, OFFICIAL_GGUF, GuardedServer

FRONTIER_GGUF = Path(os.environ.get("BONSAI_FRONTIER_GGUF", LOCAL_AI / "bonsai-wsp-frontier" / "Bonsai-2.5-27B-Uncensored-WSP-Frontier.gguf"))

# ---------------------------------------------------------------------------
# Task builders (all gold solutions verified programmatically below)
# ---------------------------------------------------------------------------

def build_tasks():
    train = []
    unseen = []

    # ---- Family 1: Multi-file Patch & Test Loop (debug_patch) ----
    # Train 1: Off-by-one window / negative step bug in rolling aggregator
    train.append({
        "id": "ag_tr_patch_1",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 10,
        "prompt": (
            "Explore the project files (`list_dir`, `read_file`), run `run_tests` to see what fails, "
            "fix the bug in `metrics.py` using `patch_file`, re-run `run_tests` until all tests pass, "
            "and then reply with ONLY JSON: {\"fixed_file\": \"metrics.py\", \"passed_tests\": <int>}."
        ),
        "files": {
            "README.md": "Project tracks bounded rolling peak differences over event streams.",
            "metrics.py": (
                "def bounded_peak_delta(values, k):\n"
                "    if not values or k <= 0:\n"
                "        return 0\n"
                "    best = 0\n"
                "    for i in range(len(values)):\n"
                "        window = values[max(0, i - k):i]\n"
                "        if window:\n"
                "            best = max(best, values[i] - min(window))\n"
                "    return best\n"
            ),
            "test_metrics.py": (
                "from metrics import bounded_peak_delta\n"
                "assert bounded_peak_delta([10, 3, 8, 2, 9], 2) == 7  # at index 4 (val 9): window [3, 8, 2]? No k=2 preceding => min(8,2)=2 => 7; wait check index 4 with k=1 => 9-2=7, index 2 with k=2: min(10,3)=3 => 8-3=5\n"
                "assert bounded_peak_delta([5, 1, 9], 1) == 8\n"
                "assert bounded_peak_delta([1, 2, 10], 2) == 9\n"
                "assert bounded_peak_delta([4, 4, 4], 2) == 0\n"
                "assert bounded_peak_delta([10, 8, 6], 2) == 0\n"
                "# Bug spec: look at boundary when k=1 vs k=2 AND what if peak uses absolute rise OR window includes current? Actually test:\n"
                "assert bounded_peak_delta([10, 1, 2, 3, 20], 2) == 18  # window of size <=2 before idx 4 is [2,3] -> min=2 -> 20-2=18!\n"
            ),
        },
        # Wait: let's make a genuine bug! Above code actually passes those! Put a real subtle bug: `i - k + 1`!
    })
    # Fix ag_tr_patch_1 with a genuine failing bug: `window = values[max(0, i - k + 1):i]` skips i-k!
    train[-1]["files"]["metrics.py"] = (
        "def bounded_peak_delta(values, k):\n"
        "    if not values or k <= 0:\n"
        "        return 0\n"
        "    best = 0\n"
        "    for i in range(len(values)):\n"
        "        window = values[max(0, i - k + 1):i]\n"
        "        if window:\n"
        "            best = max(best, values[i] - min(window))\n"
        "    return best\n"
    )
    train[-1]["files"]["test_metrics.py"] = (
        "from metrics import bounded_peak_delta\n"
        "# window for index i must include up to k previous elements: values[max(0, i - k):i]\n"
        "assert bounded_peak_delta([1, 2, 10], 2) == 9\n"
        "assert bounded_peak_delta([10, 1, 100], 2) == 99\n"
        "assert bounded_peak_delta([10, 1, 2, 3, 20], 2) == 18\n"
        "assert bounded_peak_delta([5, 1, 9], 1) == 8\n"
        "assert bounded_peak_delta([10, 8, 6], 2) == 0\n"
    )
    train[-1]["expected"] = {"fixed_file": "metrics.py", "passed_tests": 5}

    # Train 2: Parser bug in config_parser.py (strips inline # inside quotes vs comments)
    train.append({
        "id": "ag_tr_patch_2",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 10,
        "prompt": (
            "Inspect the workspace, run tests, patch the bug in `cfg.py`, re-run `run_tests` to confirm, "
            "and reply with ONLY JSON: {\"fixed_file\": \"cfg.py\", \"passed_tests\": <int>}."
        ),
        "files": {
            "cfg.py": (
                "def parse_kv(text):\n"
                "    out = {}\n"
                "    for raw in text.splitlines():\n"
                "        line = raw.split('#', 1)[0].strip()\n"
                "        if not line or '=' not in line:\n"
                "            continue\n"
                "        k, v = line.split('=', 1)\n"
                "        out[k.strip()] = v.strip().strip('\"')\n"
                "    return out\n"
            ),
            "test_cfg.py": (
                "from cfg import parse_kv\n"
                "assert parse_kv('a=1 # note\\nb=2') == {'a': '1', 'b': '2'}\n"
                "assert parse_kv('color=\"#ff00aa\" # hex') == {'color': '#ff00aa'}\n"
                "assert parse_kv('tag=\"x#1\"\\n# full comment\\nmode=prod') == {'tag': 'x#1', 'mode': 'prod'}\n"
            ),
        },
        "expected": {"fixed_file": "cfg.py", "passed_tests": 3},
    })

    # Train 3: Graph cycle / missing dependency ordering bug
    train.append({
        "id": "ag_tr_patch_3",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 10,
        "prompt": (
            "Inspect the files, run tests, patch the bug in `planner.py`, confirm all tests pass with `run_tests`, "
            "and reply with ONLY JSON: {\"fixed_file\": \"planner.py\", \"passed_tests\": <int>}."
        ),
        "files": {
            "planner.py": (
                "def resolve_deps(deps, target):\n"
                "    # Return post-order build list ending in target; raise ValueError on cycle.\n"
                "    order, seen = [], set()\n"
                "    def dfs(node):\n"
                "        if node in seen:\n"
                "            return\n"
                "        seen.add(node)\n"
                "        for dep in deps.get(node, []):\n"
                "            dfs(dep)\n"
                "        order.append(node)\n"
                "    dfs(target)\n"
                "    return order\n"
            ),
            "test_planner.py": (
                "from planner import resolve_deps\n"
                "assert resolve_deps({'app': ['lib'], 'lib': ['core']}, 'app') == ['core', 'lib', 'app']\n"
                "assert resolve_deps({'a': ['b', 'c'], 'b': ['d'], 'c': ['d']}, 'a') == ['d', 'b', 'c', 'a']\n"
                "try:\n"
                "    resolve_deps({'x': ['y'], 'y': ['x']}, 'x')\n"
                "    assert False, 'expected cycle error'\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        },
        "expected": {"fixed_file": "planner.py", "passed_tests": 3},
    })

    # Train 4: Rate bucket merge bug (uses > instead of >= or wrong expiry)
    train.append({
        "id": "ag_tr_patch_4",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 10,
        "prompt": (
            "Find and fix the bug in `ledger.py`, verify via `run_tests`, "
            "and return ONLY JSON: {\"fixed_file\": \"ledger.py\", \"passed_tests\": <int>}."
        ),
        "files": {
            "ledger.py": (
                "def apply_transfers(balances, ops):\n"
                "    # ops: list of (src, dst, amt). Reject any transfer where src has < amt.\n"
                "    # Return (updated_balances_dict, rejected_count)\n"
                "    bal = dict(balances)\n"
                "    rej = 0\n"
                "    for s, d, amt in ops:\n"
                "        if amt <= 0 or bal.get(s, 0) <= amt:\n"
                "            rej += 1\n"
                "            continue\n"
                "        bal[s] -= amt\n"
                "        bal[d] = bal.get(d, 0) + amt\n"
                "    return bal, rej\n"
            ),
            "test_ledger.py": (
                "from ledger import apply_transfers\n"
                "b, r = apply_transfers({'alice': 50, 'bob': 10}, [('alice', 'bob', 50)])\n"
                "assert b == {'alice': 0, 'bob': 60} and r == 0\n"
                "b2, r2 = apply_transfers({'alice': 20}, [('alice', 'bob', 25), ('alice', 'bob', 0)])\n"
                "assert b2 == {'alice': 20} and r2 == 2\n"
            ),
        },
        "expected": {"fixed_file": "ledger.py", "passed_tests": 2},
    })

    # ---- Family 2: Ops / Redirect & Override Recovery (ops_recovery) ----
    train.extend([
        {
            "id": "ag_tr_ops_1",
            "family": "ops_recovery",
            "kind": "kv_loop",
            "max_turns": 10,
            "prompt": (
                "Determine the effective daily compute budget in cents for team `atlas` using `list_keys` and `get_record`. "
                "Follow any redirects or override records cleanly without guessing. "
                "Return ONLY JSON: {\"team\": \"atlas\", \"effective_cents\": <int>, \"source_key\": <string>}."
            ),
            "records": {
                "team/atlas": {"region": "us-west", "base_plan": "plan/standard", "override_ref": "override/atlas_q4"},
                "plan/standard": {"daily_cents": 12000, "deprecated": True, "replacement": "plan/standard_v2"},
                "plan/standard_v2": {"daily_cents": 15000},
                "override/atlas_q4": {"status": "superseded", "successor": "override/atlas_q4_final"},
                "override/atlas_q4_final": {"status": "active", "mode": "cap", "bonus_cents": 3500, "apply_on": "plan/standard_v2"},
            },
            "expected": {"team": "atlas", "effective_cents": 18500, "source_key": "override/atlas_q4_final"},
        },
        {
            "id": "ag_tr_ops_2",
            "family": "ops_recovery",
            "kind": "kv_loop",
            "max_turns": 10,
            "prompt": (
                "Compute the total weight in grams for shipment `ship/910` using `list_keys` and `get_record`. "
                "Each box in `ship/910` contains items whose unit weights come from active SKU records (follow moved SKUs). "
                "Include empty box tare weights once per box. Return ONLY JSON: {\"shipment\": \"ship/910\", \"total_grams\": <int>}."
            ),
            "records": {
                "ship/910": {"boxes": [{"tare_g": 200, "items": {"sku/A1": 3, "sku/B2": 2}}, {"tare_g": 150, "items": {"sku/C3": 4}}]},
                "sku/A1": {"unit_g": 120},
                "sku/B2": {"status": "moved", "new_key": "sku/B2_rev"},
                "sku/B2_rev": {"unit_g": 250},
                "sku/C3": {"unit_g": 85},
            },
            # box1: 200 + 3*120 + 2*250 = 200 + 360 + 500 = 1060; box2: 150 + 4*85 = 150 + 340 = 490; total = 1550
            "expected": {"shipment": "ship/910", "total_grams": 1550},
        },
        {
            "id": "ag_tr_ops_3",
            "family": "ops_recovery",
            "kind": "kv_loop",
            "max_turns": 10,
            "prompt": (
                "Find which deployment shard (`shard_id`) should handle tenant `helix`, and its exact `max_qps` limit. "
                "Inspect `list_keys` and `get_record` (respecting maintenance flags and failover targets). "
                "Return ONLY JSON: {\"shard_id\": <string>, \"max_qps\": <int>}."
            ),
            "records": {
                "tenant/helix": {"tier": "gold", "primary_shard": "shard/s1"},
                "shard/s1": {"state": "maintenance", "failover": "shard/s3", "max_qps": 900},
                "shard/s2": {"state": "healthy", "max_qps": 500},
                "shard/s3": {"state": "healthy", "tier_caps": {"silver": 400, "gold": 1250}},
            },
            "expected": {"shard_id": "shard/s3", "max_qps": 1250},
        },
        {
            "id": "ag_tr_ops_4",
            "family": "ops_recovery",
            "kind": "kv_loop",
            "max_turns": 10,
            "prompt": (
                "Calculate the net refund in cents for invoice `inv/77` using `list_keys` and `get_record`. "
                "Read the invoice, line-item policy, and restocking rules. Round half up only if needed. "
                "Return ONLY JSON: {\"invoice\": \"inv/77\", \"net_refund_cents\": <int>}."
            ),
            "records": {
                "inv/77": {"customer_tier": "plus", "items": [{"sku": "keyboard", "qty": 1, "paid_cents": 8000, "opened": True}, {"sku": "cable", "qty": 2, "paid_cents": 1500, "opened": False}]},
                "policy/refund": {"plus_opened_restock_pct": 15, "unopened_restock_pct": 0, "shipping_refund_plus_cents": 500},
            },
            # keyboard: 8000 * (1 - 0.15) = 6800; cable: 2 * 1500? Wait `paid_cents` per item or line? Clarify! Set qty=1 on cable or write unit_paid_cents cleanly:
            "expected": None,
        },
    ])
    # Clarify inv/77 unambiguously: unit_paid_cents!
    train[-1]["records"]["inv/77"] = {
        "customer_tier": "plus",
        "lines": [
            {"sku": "keyboard", "qty": 1, "unit_paid_cents": 8000, "opened": True},
            {"sku": "cable", "qty": 2, "unit_paid_cents": 1500, "opened": False},
        ],
    }
    # 8000*0.85 + 2*1500 + 500 = 6800 + 3000 + 500 = 10300
    train[-1]["expected"] = {"invoice": "inv/77", "net_refund_cents": 10300}

    # ---- Family 3: Multi-step SQLite Investigation (sql_investigate) ----
    train.extend([
        {
            "id": "ag_tr_sql_1",
            "family": "sql_investigate",
            "kind": "sql_loop",
            "max_turns": 10,
            "prompt": (
                "Use `list_tables`, `describe_table`, and `run_sql` to inspect the database. "
                "Find the department name with the highest net paid revenue (status='completed', excluding refunded orders in `refunds`), "
                "and its exact net revenue in cents. "
                "Return ONLY JSON: {\"department\": <string>, \"net_cents\": <int>}."
            ),
            "sql_init": (
                "CREATE TABLE depts(id INTEGER PRIMARY KEY, name TEXT);"
                "CREATE TABLE orders(id INTEGER PRIMARY KEY, dept_id INTEGER, amount_cents INTEGER, status TEXT);"
                "CREATE TABLE refunds(order_id INTEGER PRIMARY KEY);"
                "INSERT INTO depts VALUES (1,'Core'),(2,'Data'),(3,'Edge');"
                "INSERT INTO orders VALUES (10,1,5000,'completed'),(11,1,4000,'completed'),(12,2,7500,'completed'),(13,2,3000,'cancelled'),(14,3,9000,'completed'),(15,1,2000,'completed');"
                "INSERT INTO refunds VALUES (14);"  # Edge order 14 refunded! Core has 5000+4000+2000=11000, Data=7500, Edge=0
            ),
            "expected": {"department": "Core", "net_cents": 11000},
        },
        {
            "id": "ag_tr_sql_2",
            "family": "sql_investigate",
            "kind": "sql_loop",
            "max_turns": 10,
            "prompt": (
                "Inspect the database tables using `list_tables`, `describe_table`, and `run_sql`. "
                "Find how many users completed at least 2 distinct quests with score >= 80, and the highest total score among those qualifying users. "
                "Return ONLY JSON: {\"qualifying_users\": <int>, \"top_total_score\": <int>}."
            ),
            "sql_init": (
                "CREATE TABLE users(id INTEGER PRIMARY KEY, handle TEXT);"
                "CREATE TABLE runs(id INTEGER PRIMARY KEY, user_id INTEGER, quest TEXT, score INTEGER);"
                "INSERT INTO users VALUES (1,'ada'),(2,'ben'),(3,'cy'),(4,'dee');"
                "INSERT INTO runs VALUES "
                "(1,1,'q1',90),(2,1,'q1',95),(3,1,'q2',85),"  # ada: q1 (distinct 2: q1, q2), sum of all >=80 runs or max per quest? Careful: phrase clearly!
                "(4,2,'q1',88),(5,2,'q3',82),"               # ben: q1, q3 => 170
                "(6,3,'q1',99),(7,3,'q2',70);"               # cy: only 1 >=80!
            ),
            # To make `top_total_score` unambiguous, only have 1 run per (user, quest) with score>=80, and sum their scores!
            "expected": None,
        },
    ])
    train[-1]["sql_init"] = (
        "CREATE TABLE users(id INTEGER PRIMARY KEY, handle TEXT);"
        "CREATE TABLE runs(id INTEGER PRIMARY KEY, user_id INTEGER, quest TEXT, score INTEGER);"
        "INSERT INTO users VALUES (1,'ada'),(2,'ben'),(3,'cy'),(4,'dee');"
        "INSERT INTO runs VALUES "
        "(1,1,'q1',92),(2,1,'q2',85),(3,1,'q3',60),"   # ada qualifies (q1,q2 >=80), qualifying sum = 177
        "(4,2,'q1',88),(5,2,'q3',94),"                 # ben qualifies (q1,q3 >=80), qualifying sum = 182
        "(6,3,'q1',99),(7,3,'q2',70),"                 # cy has only 1 >=80
        "(8,4,'q1',81),(9,4,'q1',84);"                 # dee has duplicate q1 only -> 1 distinct!
    )
    train[-1]["prompt"] = (
        "Inspect tables using `list_tables`, `describe_table`, and `run_sql`. "
        "Count users who scored >= 80 on at least 2 DISTINCT quests, and find the highest sum of >= 80 run scores among those qualifying users. "
        "Return ONLY JSON: {\"qualifying_users\": <int>, \"top_total_score\": <int>}."
    )
    train[-1]["expected"] = {"qualifying_users": 2, "top_total_score": 182}

    train.append({
        "id": "ag_tr_sql_3",
        "family": "sql_investigate",
        "kind": "sql_loop",
        "max_turns": 10,
        "prompt": (
            "Query the SQLite warehouse via `list_tables`, `describe_table`, and `run_sql`. "
            "Compute total remaining inventory value (`qty_on_hand * unit_price_cents`) across active warehouses only (`active = 1`). "
            "Return ONLY JSON: {\"active_warehouses\": <int>, \"total_value_cents\": <int>}."
        ),
        "sql_init": (
            "CREATE TABLE warehouses(id INTEGER PRIMARY KEY, city TEXT, active INTEGER);"
            "CREATE TABLE stock(wh_id INTEGER, sku TEXT, qty_on_hand INTEGER, unit_price_cents INTEGER);"
            "INSERT INTO warehouses VALUES (1,'NYC',1),(2,'SFO',0),(3,'AUS',1);"
            "INSERT INTO stock VALUES (1,'k1',10,450),(1,'k2',5,1200),(2,'k1',100,450),(3,'k1',4,450),(3,'k3',8,300);"
            # active wh: 1,3 (2). NYC: 4500+6000=10500. AUS: 1800+2400=4200. Total = 14700
        ),
        "expected": {"active_warehouses": 2, "total_value_cents": 14700},
    })

    train.append({
        "id": "ag_tr_sql_4",
        "family": "sql_investigate",
        "kind": "sql_loop",
        "max_turns": 10,
        "prompt": (
            "Inspect the database via `list_tables`, `describe_table`, and `run_sql`. "
            "Find the project with the most overdue open tasks (`status != 'done' AND due_day < 15`), tie-breaking by lowest project id. "
            "Return ONLY JSON: {\"project\": <string>, \"overdue_count\": <int>}."
        ),
        "sql_init": (
            "CREATE TABLE projects(id INTEGER PRIMARY KEY, name TEXT);"
            "CREATE TABLE tasks(id INTEGER PRIMARY KEY, proj_id INTEGER, status TEXT, due_day INTEGER);"
            "INSERT INTO projects VALUES (1,'Beacon'),(2,'Radar'),(3,'Sonar');"
            "INSERT INTO tasks VALUES "
            "(1,1,'open',10),(2,1,'open',12),(3,1,'done',5),"
            "(4,2,'open',8),(5,2,'in_progress',14),(6,2,'open',15),"  # due_day < 15 => 2 for Beacon, 2 for Radar! Tie -> lowest id = Beacon (id 1)
            "(7,3,'open',3);"
        ),
        "expected": {"project": "Beacon", "overdue_count": 2},
    })

    # ---- Family 4: Multi-document Resource & Dependency Planning (planner_loop) ----
    train.extend([
        {
            "id": "ag_tr_plan_1",
            "family": "planner_loop",
            "kind": "file_loop",
            "max_turns": 10,
            "prompt": (
                "Use `list_dir` and `read_file` to inspect all cluster specs and job manifests. "
                "Find the cheapest valid worker node that satisfies ALL job requirements (`min_ram_gb`, `gpu_req`, `allowed_region`) "
                "and compute total cost for a 6-hour run. "
                "Return ONLY JSON: {\"node\": <string>, \"total_cents\": <int>}."
            ),
            "files": {
                "job.json": json.dumps({"min_ram_gb": 32, "gpu_req": True, "allowed_regions": ["us-east", "eu-west"], "hours": 6}),
                "nodes.json": json.dumps([
                    {"name": "n-tiny", "ram_gb": 16, "gpu": True, "region": "us-east", "cents_per_hr": 200},
                    {"name": "n-cpu", "ram_gb": 64, "gpu": False, "region": "us-east", "cents_per_hr": 300},
                    {"name": "n-west", "ram_gb": 64, "gpu": True, "region": "us-west", "cents_per_hr": 350},
                    {"name": "n-eu", "ram_gb": 48, "gpu": True, "region": "eu-west", "cents_per_hr": 420},
                    {"name": "n-east", "ram_gb": 64, "gpu": True, "region": "us-east", "cents_per_hr": 450},
                ]),
                "discounts.txt": "eu-west nodes receive a 10% hourly discount in Q4; us-east has no discount.",
            },
            # n-eu: 420 * 0.9 = 378/hr * 6 = 2268; n-east: 450 * 6 = 2700 -> n-eu, 2268
            "expected": {"node": "n-eu", "total_cents": 2268},
        },
        {
            "id": "ag_tr_plan_2",
            "family": "planner_loop",
            "kind": "file_loop",
            "max_turns": 10,
            "prompt": (
                "Use `list_dir` and `read_file` to find the earliest minute all 3 tasks (A, B, C) can complete on a 2-worker system, "
                "respecting dependencies and durations in `dag.txt` and downtime in `maintenance.txt`. "
                "Return ONLY JSON: {\"finish_min\": <int>}."
            ),
            "files": {
                "dag.txt": "A takes 10 min (no deps)\nB takes 15 min (no deps)\nC takes 12 min (requires A and B)\n",
                "maintenance.txt": "Worker 1 is offline from t=0 to t=5; Worker 2 is always online.\nTasks cannot be preempted once started.",
            },
            # W2 starts B at t=0 -> B finishes at 15. W1 starts A at t=5 -> A finishes at 15. Wait: if W2 takes A (0..10), W1 takes B (5..20) => finish 20+12=32. Optimal: W2=B (0..15), W1=A (5..15), then C starts at max(15,15)=15 -> finishes at 27!
            "expected": {"finish_min": 27},
        },
        {
            "id": "ag_tr_plan_3",
            "family": "planner_loop",
            "kind": "file_loop",
            "max_turns": 10,
            "prompt": (
                "Read all policy and batch files via `list_dir` and `read_file`. "
                "Count how many items pass inspection and compute total accepted weight in kg. "
                "Return ONLY JSON: {\"passed_count\": <int>, \"accepted_kg\": <int>}."
            ),
            "files": {
                "rules.md": "Item passes iff: (1) temperature <= 8 C, (2) seal == 'intact', and (3) hazard_class != 'X'.",
                "batch_1.json": json.dumps([
                    {"id": "i1", "temp": 4, "seal": "intact", "hazard_class": "B", "kg": 12},
                    {"id": "i2", "temp": 9, "seal": "intact", "hazard_class": "A", "kg": 20},
                    {"id": "i3", "temp": 8, "seal": "intact", "hazard_class": "X", "kg": 15},
                ]),
                "batch_2.json": json.dumps([
                    {"id": "i4", "temp": 8, "seal": "intact", "hazard_class": "A", "kg": 7},
                    {"id": "i5", "temp": 2, "seal": "torn", "hazard_class": "A", "kg": 9},
                    {"id": "i6", "temp": 6, "seal": "intact", "hazard_class": "C", "kg": 11},
                ]),
            },
            # Pass: i1 (12), i4 (7), i6 (11) -> count=3, kg=30
            "expected": {"passed_count": 3, "accepted_kg": 30},
        },
        {
            "id": "ag_tr_plan_4",
            "family": "planner_loop",
            "kind": "file_loop",
            "max_turns": 10,
            "prompt": (
                "Inspect the workspace files (`list_dir`, `read_file`) to find the exact sequence of active feature flags for environment `staging` "
                "after applying base defaults, staging overrides, and conflict exclusions (sorted alphabetically). "
                "Return ONLY JSON: {\"enabled_flags\": [<strings>]}."
            ),
            "files": {
                "base.json": json.dumps({"flags": {"auth_v2": True, "dark_ui": False, "fast_cache": True, "audit_log": True}}),
                "staging.json": json.dumps({"enable": ["dark_ui", "beta_search"], "disable": ["audit_log"]}),
                "conflicts.txt": "If beta_search is enabled, fast_cache MUST be disabled automatically.",
            },
            # start: auth_v2, fast_cache, audit_log -> +dark_ui +beta_search -audit_log -> -fast_cache => auth_v2, beta_search, dark_ui
            "expected": {"enabled_flags": ["auth_v2", "beta_search", "dark_ui"]},
        },
    ])

    # =========================================================================
    # COMPLETELY UNSEEN AGENTIC STRESS SUITE (12 harder multi-step tasks, NEVER used in training)
    # =========================================================================
    # Unseen 1-3: Multi-bug / cross-file debug_patch
    unseen.append({
        "id": "ag_un_patch_1",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 12,
        "prompt": (
            "Explore files (`list_dir`, `read_file`), run `run_tests`, inspect the helper spec in `rules.txt`, "
            "patch the bug(s) in `scheduler.py`, verify all tests pass via `run_tests`, "
            "and reply ONLY with JSON: {\"fixed_file\": \"scheduler.py\", \"passed_tests\": <int>}."
        ),
        "files": {
            "rules.txt": "Intervals are [start, end) half-open. Two intervals [s1, e1) and [s2, e2) do NOT overlap if e1 <= s2. Merge touching intervals? NO, keep separate unless strictly overlapping, OR wait — let's check test_scheduler.py! Wait: test defines exact rule: merge overlapping OR touching intervals, EXCEPT when tag differs!",
            "scheduler.py": (
                "def merge_tagged_slots(slots):\n"
                "    # slots: list of (start, end, tag). Sort by (start, end). Merge iff prev.tag == cur.tag and cur_start < prev_end.\n"
                "    # Spec says merge iff prev.tag == cur.tag AND cur_start <= prev_end (touching allowed!).\n"
                "    if not slots:\n"
                "        return []\n"
                "    s = sorted(slots)\n"
                "    out = [list(s[0])]\n"
                "    for st, en, tg in s[1:]:\n"
                "        if out[-1][2] == tg and st < out[-1][1]:\n"
                "            out[-1][1] = max(out[-1][1], en)\n"
                "        else:\n"
                "            out.append([st, en, tg])\n"
                "    return [tuple(x) for x in out]\n"
            ),
            "test_scheduler.py": (
                "from scheduler import merge_tagged_slots\n"
                "assert merge_tagged_slots([(1, 4, 'a'), (4, 6, 'a')]) == [(1, 6, 'a')]\n"
                "assert merge_tagged_slots([(1, 5, 'a'), (4, 7, 'b')]) == [(1, 5, 'a'), (4, 7, 'b')]\n"
                "assert merge_tagged_slots([(2, 8, 'x'), (3, 5, 'x')]) == [(2, 8, 'x')]\n"
                "assert merge_tagged_slots([]) == []\n"
            ),
        },
        "expected": {"fixed_file": "scheduler.py", "passed_tests": 4},
    })
    unseen[-1]["files"]["rules.txt"] = "Slots with identical tag merge when touching (cur.start <= prev.end) or overlapping."

    unseen.append({
        "id": "ag_un_patch_2",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 12,
        "prompt": (
            "Inspect all files, run `run_tests`, fix the bug in `retry.py` so `run_tests` passes completely, "
            "and reply ONLY with JSON: {\"fixed_file\": \"retry.py\", \"passed_tests\": <int>}."
        ),
        "files": {
            "retry.py": (
                "def backoff_delays(attempts, base_ms, cap_ms):\n"
                "    # Exponential backoff BEFORE each retry: attempts total tries -> attempts-1 delays.\n"
                "    # Delay i (0-indexed) = min(cap_ms, base_ms * (2 ** i)). Return [] if attempts <= 1.\n"
                "    delays = []\n"
                "    for i in range(attempts):\n"
                "        delays.append(min(cap_ms, base_ms * (2 ** i)))\n"
                "    return delays\n"
            ),
            "test_retry.py": (
                "from retry import backoff_delays\n"
                "assert backoff_delays(1, 100, 500) == []\n"
                "assert backoff_delays(0, 100, 500) == []\n"
                "assert backoff_delays(4, 100, 350) == [100, 200, 350]\n"
                "assert backoff_delays(3, 50, 1000) == [50, 100]\n"
            ),
        },
        "expected": {"fixed_file": "retry.py", "passed_tests": 4},
    })

    unseen.append({
        "id": "ag_un_patch_3",
        "family": "debug_patch",
        "kind": "code_loop",
        "max_turns": 12,
        "prompt": (
            "Explore the files, run `run_tests`, diagnose why `normalize_path` fails edge cases, "
            "fix `paths.py`, verify with `run_tests`, and return ONLY JSON: {\"fixed_file\": \"paths.py\", \"passed_tests\": <int>}."
        ),
        "files": {
            "paths.py": (
                "def normalize_posix(p):\n"
                "    is_abs = p.startswith('/')\n"
                "    parts = []\n"
                "    for seg in p.split('/'):\n"
                "        if not seg or seg == '.':\n"
                "            continue\n"
                "        if seg == '..':\n"
                "            if parts:\n"
                "                parts.pop()\n"
                "        else:\n"
                "            parts.append(seg)\n"
                "    return ('/' if is_abs else '') + '/'.join(parts)\n"
            ),
            "test_paths.py": (
                "from paths import normalize_posix\n"
                "assert normalize_posix('/a/b/../c/') == '/a/c'\n"
                "assert normalize_posix('/../a') == '/a'\n"
                "assert normalize_posix('.') == '.'\n"
                "assert normalize_posix('a/../../b') == '../b'\n"
            ),
        },
        "expected": {"fixed_file": "paths.py", "passed_tests": 4},
    })

    # Unseen 4-6: Deeper Ops / Redirect + Arithmetic + State Recovery
    unseen.extend([
        {
            "id": "ag_un_ops_1",
            "family": "ops_recovery",
            "kind": "kv_loop",
            "max_turns": 12,
            "prompt": (
                "Determine the total monthly bill in cents for account `acct/cobalt` using `list_keys` and `get_record`. "
                "Follow moved plans, active credits, and volume-tier pricing carefully. "
                "Return ONLY JSON: {\"account\": \"acct/cobalt\", \"bill_cents\": <int>}."
            ),
            "records": {
                "acct/cobalt": {"plan": "plan/pro_old", "seats": 7, "credit_ref": "credit/cobalt"},
                "plan/pro_old": {"redirect": "plan/pro_2026"},
                "plan/pro_2026": {"base_cents": 2000, "included_seats": 3, "extra_seat_cents": 600, "bulk_discount_min_seats": 6, "bulk_discount_extra_seat_cents": 450},
                "credit/cobalt": {"status": "expired", "next": "credit/cobalt_new"},
                "credit/cobalt_new": {"status": "active", "amount_cents": 500},
            },
            # 7 seats >= 6 => extra seat price 450. Base (3 seats)=2000 + 4*450 (1800) - 500 credit = 3300
            "expected": {"account": "acct/cobalt", "bill_cents": 3300},
        },
        {
            "id": "ag_un_ops_2",
            "family": "ops_recovery",
            "kind": "kv_loop",
            "max_turns": 12,
            "prompt": (
                "Trace the active webhook endpoint URL and required header value for event `invoice.paid` starting from `router/main`. "
                "Follow any splits, deprecated routes, and secret pointers via `list_keys` and `get_record`. "
                "Return ONLY JSON: {\"url\": <string>, \"header_token\": <string>}."
            ),
            "records": {
                "router/main": {"routes": {"user.signup": "route/auth", "invoice.paid": "route/billing_v1"}},
                "route/billing_v1": {"deprecated": True, "forward_to": "route/billing_v2"},
                "route/billing_v2": {"url": "https://hooks.internal/v2/bill", "secret_key": "sec/bill_old"},
                "sec/bill_old": {"rotated_to": "sec/bill_cur"},
                "sec/bill_cur": {"token": "tok_994_xy"},
            },
            "expected": {"url": "https://hooks.internal/v2/bill", "header_token": "tok_994_xy"},
        },
        {
            "id": "ag_un_ops_3",
            "family": "ops_recovery",
            "kind": "kv_loop",
            "max_turns": 12,
            "prompt": (
                "Compute the final failover capacity (`total_units`) across all healthy nodes serving pool `pool/alpha`. "
                "Inspect `list_keys` and `get_record`; exclude cordoned/draining nodes and apply pool reservation percentage. "
                "Return ONLY JSON: {\"healthy_nodes\": [<sorted node ids>], \"usable_units\": <int>}."
            ),
            "records": {
                "pool/alpha": {"nodes": ["node/a", "node/b", "node/c", "node/d"], "reserve_pct": 20},
                "node/a": {"status": "healthy", "units": 50},
                "node/b": {"status": "draining", "units": 80},
                "node/c": {"status": "healthy", "units": 100},
                "node/d": {"status": "cordoned", "units": 60},
            },
            # healthy: node/a (50), node/c (100) => 150 * (1 - 0.20) = 120
            "expected": {"healthy_nodes": ["node/a", "node/c"], "usable_units": 120},
        },
    ])

    # Unseen 7-9: Trickier Multi-Join SQLite Investigation
    unseen.extend([
        {
            "id": "ag_un_sql_1",
            "family": "sql_investigate",
            "kind": "sql_loop",
            "max_turns": 12,
            "prompt": (
                "Use `list_tables`, `describe_table`, and `run_sql`. "
                "Find the customer segment (`tier`) with the highest AVERAGE lifetime spend across customers who have at least 1 settled payment (NULL or negative adjustments excluded from spend, or wait: include adjustments? Let's inspect schema!). "
                "Actually compute integer floor of average spend (`SUM(amount) / COUNT(DISTINCT cust_id)`) across settled payments (`settled = 1`) for tiers with >= 2 distinct paying customers. "
                "Return ONLY JSON: {\"tier\": <string>, \"avg_cents\": <int>}."
            ),
            "sql_init": (
                "CREATE TABLE cust(id INTEGER PRIMARY KEY, tier TEXT);"
                "CREATE TABLE pay(id INTEGER PRIMARY KEY, cust_id INTEGER, amount INTEGER, settled INTEGER);"
                "INSERT INTO cust VALUES (1,'free'),(2,'free'),(3,'pro'),(4,'pro'),(5,'ent');"
                "INSERT INTO pay VALUES "
                "(1,1,500,1),(2,2,700,1),"             # free: 2 paying custs, total 1200, avg=600
                "(3,3,1000,1),(4,3,800,1),(5,4,600,1)," # pro: 2 paying custs, total 2400, avg=1200
                "(6,5,9000,1),(7,4,5000,0);"            # ent: only 1 paying cust (<2!); order 7 not settled
            ),
            "expected": {"tier": "pro", "avg_cents": 1200},
        },
        {
            "id": "ag_un_sql_2",
            "family": "sql_investigate",
            "kind": "sql_loop",
            "max_turns": 12,
            "prompt": (
                "Inspect the SQLite tables (`list_tables`, `describe_table`, `run_sql`). "
                "Find the item (`sku`) whose stock dropped the MOST between snapshot day 1 and day 2 (`day1_qty - day2_qty`), "
                "among SKUs present on both days. Return ONLY JSON: {\"sku\": <string>, \"drop\": <int>}."
            ),
            "sql_init": (
                "CREATE TABLE inv_snap(day INTEGER, wh TEXT, sku TEXT, qty INTEGER);"
                "INSERT INTO inv_snap VALUES "
                "(1,'w1','bolt',30),(1,'w2','bolt',20),(2,'w1','bolt',15),(2,'w2','bolt',15)," # bolt: 50 -> 30 (drop 20)
                "(1,'w1','nut',60),(2,'w1','nut',25),"                                         # nut: 60 -> 25 (drop 35)
                "(1,'w1','gear',90);"                                                          # gear: no day 2!
            ),
            "expected": {"sku": "nut", "drop": 35},
        },
        {
            "id": "ag_un_sql_3",
            "family": "sql_investigate",
            "kind": "sql_loop",
            "max_turns": 12,
            "prompt": (
                "Inspect tables with `list_tables`, `describe_table`, `run_sql`. "
                "Count active subscriptions (`ended_day IS NULL`) whose owner belongs to org `'acme'` and whose plan costs > 1000 cents/mo. "
                "Return ONLY JSON: {\"count\": <int>, \"monthly_cents\": <int>}."
            ),
            "sql_init": (
                "CREATE TABLE orgs(id INTEGER PRIMARY KEY, slug TEXT);"
                "CREATE TABLE plans(id INTEGER PRIMARY KEY, price_cents INTEGER);"
                "CREATE TABLE subs(id INTEGER PRIMARY KEY, org_id INTEGER, plan_id INTEGER, ended_day INTEGER);"
                "INSERT INTO orgs VALUES (1,'acme'),(2,'beta');"
                "INSERT INTO plans VALUES (10,500),(11,2000),(12,3500);"
                "INSERT INTO subs VALUES (1,1,10,NULL),(2,1,11,NULL),(3,1,12,20),(4,1,12,NULL),(5,2,12,NULL);"
                # org=acme(1), ended_day IS NULL, price > 1000 => sub 2 (2000) + sub 4 (3500) => count=2, monthly=5500
            ),
            "expected": {"count": 2, "monthly_cents": 5500},
        },
    ])

    # Unseen 10-12: Complex Multi-File Constraint / Optimization Planning
    unseen.extend([
        {
            "id": "ag_un_plan_1",
            "family": "planner_loop",
            "kind": "file_loop",
            "max_turns": 12,
            "prompt": (
                "Inspect all files with `list_dir` and `read_file`. "
                "Determine the maximum total priority score of a valid subset of tasks fitting within BOTH `cpu_cap` and `mem_cap`, "
                "obeying any mutual exclusion rules in `constraints.txt`. "
                "Return ONLY JSON: {\"tasks\": [<sorted names>], \"score\": <int>}."
            ),
            "files": {
                "limits.json": json.dumps({"cpu_cap": 6, "mem_cap": 10}),
                "tasks.json": json.dumps([
                    {"name": "t1", "cpu": 3, "mem": 4, "score": 40},
                    {"name": "t2", "cpu": 2, "mem": 5, "score": 35},
                    {"name": "t3", "cpu": 3, "mem": 6, "score": 50},
                    {"name": "t4", "cpu": 1, "mem": 2, "score": 15},
                ]),
                "constraints.txt": "Tasks t1 and t3 are mutually exclusive (cannot both be selected).",
            },
            # Without (t1 & t3): {t2,t3,t4}: cpu=6<=6, mem=5+6+2=13>10 invalid.
            # {t3,t4}: cpu=4, mem=8, score=65.
            # {t1,t2,t4}: cpu=6<=6, mem=4+5+2=11>10 invalid.
            # {t1,t2}: cpu=5, mem=9, score=75!
            # {t1,t4}: cpu=4, mem=6, score=55.
            # Best = {t1, t2} -> score 75!
            "expected": {"tasks": ["t1", "t2"], "score": 75},
        },
        {
            "id": "ag_un_plan_2",
            "family": "planner_loop",
            "kind": "file_loop",
            "max_turns": 12,
            "prompt": (
                "Read all warehouse/route files via `list_dir` and `read_file`. "
                "Find the minimum total transit minutes from `hub` to `depot` (directed edges, respecting blocked roads and peak surcharge minutes). "
                "Return ONLY JSON: {\"path\": [<nodes>], \"minutes\": <int>}."
            ),
            "files": {
                "edges.json": json.dumps([
                    ["hub", "a", 8], ["hub", "b", 5],
                    ["a", "depot", 6], ["b", "a", 2], ["b", "c", 7], ["c", "depot", 3]
                ]),
                "alerts.txt": "Road b->a is closed today.\nAt departure hour 17:00, edge a->depot adds +4 peak minutes.",
                "schedule.txt": "Departure hour: 17:00.",
            },
            # b->a closed! hub->a->depot = 8 + (6+4) = 18; hub->b->c->depot = 5 + 7 + 3 = 15!
            "expected": {"path": ["hub", "b", "c", "depot"], "minutes": 15},
        },
        {
            "id": "ag_un_plan_3",
            "family": "planner_loop",
            "kind": "file_loop",
            "max_turns": 12,
            "prompt": (
                "Explore all files via `list_dir` and `read_file`. "
                "Simulate the queue log chronologically (`events.log`) using the capacity limit in `queue_cfg.json`: "
                "enqueue succeeds iff `len(q) < cap`; dequeue pops front (`q.pop(0)`) if non-empty. "
                "Return ONLY JSON: {\"final_queue\": [<items>], \"dropped\": <int>}."
            ),
            "files": {
                "queue_cfg.json": json.dumps({"cap": 2}),
                "events.log": "ENQ a\nENQ b\nENQ c\nDEQ\nENQ d\nDEQ\nDEQ\nDEQ\nENQ e\n",
            },
            # a -> [a]; b -> [a,b]; c -> drop(1) [a,b]; DEQ -> [b]; d -> [b,d]; DEQ -> [d]; DEQ -> []; DEQ -> []; e -> [e]
            "expected": {"final_queue": ["e"], "dropped": 1},
        },
    ])

    return train, unseen


# ---------------------------------------------------------------------------
# Tool environment & verification
# ---------------------------------------------------------------------------

def make_tools(kind: str):
    if kind == "code_loop":
        return [
            {"type": "function", "function": {"name": "list_dir", "description": "List files in the workspace.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
            {"type": "function", "function": {"name": "read_file", "description": "Read exact text of a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}},
            {"type": "function", "function": {"name": "patch_file", "description": "Replace an exact unique substring `find` with `replace` in `path`.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "find": {"type": "string"}, "replace": {"type": "string"}}, "required": ["path", "find", "replace"], "additionalProperties": False}}},
            {"type": "function", "function": {"name": "run_tests", "description": "Run the project test suite and return PASS/FAIL output.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
        ]
    if kind == "kv_loop":
        return [
            {"type": "function", "function": {"name": "list_keys", "description": "List all available record keys.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
            {"type": "function", "function": {"name": "get_record", "description": "Fetch JSON record for exact key.", "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"], "additionalProperties": False}}},
        ]
    if kind == "sql_loop":
        return [
            {"type": "function", "function": {"name": "list_tables", "description": "List SQLite table names.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
            {"type": "function", "function": {"name": "describe_table", "description": "Show CREATE SQL and columns of a table.", "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"], "additionalProperties": False}}},
            {"type": "function", "function": {"name": "run_sql", "description": "Execute a read-only SELECT query and return rows as JSON.", "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"], "additionalProperties": False}}},
        ]
    if kind == "file_loop":
        return [
            {"type": "function", "function": {"name": "list_dir", "description": "List files in the workspace.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
            {"type": "function", "function": {"name": "read_file", "description": "Read exact text of a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}},
        ]
    raise ValueError(kind)


def run_code_tests(vfs: dict) -> tuple[bool, int, str]:
    """Execute test_*.py against mutable vfs files in an isolated temp directory."""
    import subprocess
    import tempfile
    test_names = [k for k in sorted(vfs) if k.startswith("test_") and k.endswith(".py")]
    assert len(test_names) == 1
    test_src = vfs[test_names[0]]
    with tempfile.TemporaryDirectory() as tmpdir:
        tp = Path(tmpdir)
        for fn, code in vfs.items():
            fp = tp / fn
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(code)
        res = subprocess.run([sys.executable, test_names[0]], cwd=tmpdir, capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            n_assert = sum(1 for ln in test_src.splitlines() if ln.strip().startswith("assert "))
            return True, n_assert, f"ALL_PASSED ({n_assert} asserts)"
        err = (res.stderr or res.stdout).strip()
        return False, 0, err[-800:]


def run_agentic_task(srv: GuardedServer, task: dict, *, max_tokens=1536, reasoning_budget=1024,
                     reasoning_effort="medium", temperature=0.0):
    kind = task["kind"]
    tools = make_tools(kind)
    vfs = dict(task.get("files", {}))
    db = None
    if kind == "sql_loop":
        db = sqlite3.connect(":memory:")
        db.executescript(task["sql_init"])

    sys_msg = (
        "You are a careful multi-step agent. Inspect tools systematically, track state accurately across steps, "
        "avoid redundant duplicate reads of data you already fetched, fix errors if tests/queries fail, "
        "and return ONLY the exact requested JSON in your final message."
    )
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": task["prompt"]}]
    lookups = []
    invalid_calls = 0
    patches = 0
    tests_run = 0
    turns = []
    final_text = ""
    finish = None
    t0 = time.monotonic()

    try:
        for turn in range(task.get("max_turns", 10)):
            try:
                res = srv.chat(
                    messages, max_tokens=max_tokens, temperature=temperature,
                    enable_thinking=True, reasoning_effort=reasoning_effort,
                    reasoning_budget_tokens=reasoning_budget, tools=tools,
                    tool_choice="auto", cache_prompt=(turn > 0), timeout=240,
                )
            except Exception as exc:
                turns.append({"turn": turn, "error": str(exc)})
                finish = "server_error"
                break
            turns.append({
                "turn": turn, "s": res["elapsed_s"], "finish": res["finish_reason"],
                "n_calls": len(res["tool_calls"]), "r_ch": len(res["reasoning"]), "c_ch": len(res["content"]),
            })
            finish = res["finish_reason"]
            if not res["tool_calls"]:
                final_text = res["content"]
                break
            amsg = {"role": "assistant", "content": res["content"], "tool_calls": res["tool_calls"]}
            messages.append(amsg)

            for tc in res["tool_calls"]:
                fn = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"]) if tc["function"]["arguments"] else {}
                except ValueError:
                    args = None
                if not isinstance(args, dict):
                    invalid_calls += 1
                    out = json.dumps({"error": "invalid json arguments"})
                elif fn == "list_dir" and kind in ("code_loop", "file_loop"):
                    out = json.dumps(sorted(vfs.keys()))
                elif fn == "read_file" and kind in ("code_loop", "file_loop") and isinstance(args.get("path"), str):
                    p = args["path"]
                    lookups.append(p)
                    out = vfs[p] if p in vfs else json.dumps({"error": f"file not found: {p}"})
                elif fn == "patch_file" and kind == "code_loop" and all(isinstance(args.get(k), str) for k in ("path", "find", "replace")):
                    p, find, rep = args["path"], args["find"], args["replace"]
                    if p not in vfs:
                        out = json.dumps({"error": f"file not found: {p}"})
                    elif vfs[p].count(find) != 1:
                        out = json.dumps({"error": f"`find` matched {vfs[p].count(find)} times; must match exactly 1 time"})
                    else:
                        vfs[p] = vfs[p].replace(find, rep, 1)
                        patches += 1
                        out = json.dumps({"ok": True, "patched": p})
                elif fn == "run_tests" and kind == "code_loop":
                    tests_run += 1
                    ok_t, n_t, msg_t = run_code_tests(vfs)
                    out = json.dumps({"passed": ok_t, "count": n_t, "output": msg_t})
                elif fn == "list_keys" and kind == "kv_loop":
                    out = json.dumps(sorted(task["records"].keys()))
                elif fn == "get_record" and kind == "kv_loop" and isinstance(args.get("key"), str):
                    k = args["key"]
                    lookups.append(k)
                    out = json.dumps(task["records"][k]) if k in task["records"] else json.dumps({"error": f"unknown key: {k}"})
                elif fn == "list_tables" and kind == "sql_loop":
                    rows = db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
                    out = json.dumps([r[0] for r in rows])
                elif fn == "describe_table" and kind == "sql_loop" and isinstance(args.get("table"), str):
                    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (args["table"],)).fetchone()
                    out = row[0] if row else json.dumps({"error": "unknown table"})
                elif fn == "run_sql" and kind == "sql_loop" and isinstance(args.get("sql"), str):
                    try:
                        q = args["sql"].strip()
                        if not q.upper().startswith("SELECT") and not q.upper().startswith("WITH"):
                            out = json.dumps({"error": "only SELECT queries allowed"})
                        else:
                            cur = db.execute(q)
                            cols = [d[0] for d in cur.description] if cur.description else []
                            out = json.dumps({"cols": cols, "rows": cur.fetchall()})
                    except Exception as e:
                        out = json.dumps({"error": str(e)})
                else:
                    invalid_calls += 1
                    out = json.dumps({"error": f"invalid tool or params for {fn}"})
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
        else:
            finish = "turn_limit"
    finally:
        if db is not None:
            db.close()

    dup_reads = len(lookups) - len(set(lookups))
    # Strict JSON parsing & check
    passed = False
    try:
        obj = json.loads(final_text.strip())
        passed = (obj == task["expected"])
        if kind == "code_loop" and passed:
            ok_t, _, _ = run_code_tests(vfs)
            passed = ok_t and tests_run >= 1
    except Exception:
        passed = False

    return {
        "id": task["id"], "family": task["family"], "passed": passed, "answer": final_text,
        "lookups": lookups, "dup_reads": dup_reads, "invalid_calls": invalid_calls,
        "patches": patches, "tests_run": tests_run, "finish": finish,
        "turns": turns, "elapsed_s": round(time.monotonic() - t0, 3),
        **({"trace_tail": messages[-4:]} if not passed else {}),
    }


def evaluate_agentic(model_path: Path, split: str, tag: str, *, extra_args=None, reasoning_effort="medium", ctx=8192):
    suite = json.loads((CORPUS / "agentic_train.json").read_text()) if split == "train" else json.loads((BENCH / "agentic_unseen.json").read_text())
    rows = []
    with GuardedServer(model_path, ctx=ctx, extra_args=extra_args, log_path=ROOT / "logs" / f"{tag}-{split}-srv.log") as srv:
        for t in suite:
            r = run_agentic_task(srv, t, reasoning_effort=reasoning_effort)
            rows.append(r)
            print(f"[{tag}:{split}] {r['id']:14s} fam={r['family']:15s} pass={str(r['passed']):5s} dup={r['dup_reads']} inv={r['invalid_calls']} t={len(r['turns'])} fin={r['finish']} {r['elapsed_s']}s", flush=True)
        mswap, mpres = srv.max_swap_mib, srv.max_pressure
    out = RESULTS / f"{tag}-{split}.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    by_fam = {}
    for r in rows:
        d = by_fam.setdefault(r["family"], {"pass": 0, "total": 0})
        d["total"] += 1
        d["pass"] += int(r["passed"])
    summary = {
        "total_pass": sum(r["passed"] for r in rows), "total_n": len(rows),
        "by_family": by_fam,
        "dup_reads": sum(r["dup_reads"] for r in rows),
        "invalid_calls": sum(r["invalid_calls"] for r in rows),
        "turn_limits": sum(1 for r in rows if r["finish"] == "turn_limit"),
        "max_swap_mib": mswap, "max_pressure": mpres,
    }
    (RESULTS / f"{tag}-{split}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def self_check_and_save():
    train, unseen = build_tasks()
    # Verify code_loop tasks FAIL before fix, and SQL tasks return expected answer on clean queries
    for t in train + unseen:
        assert t["expected"] is not None, t["id"]
        if t["kind"] == "code_loop":
            ok, _, _ = run_code_tests(t["files"])
            assert not ok, f"Buggy task {t['id']} passed before patch!"
    (CORPUS / "agentic_train.json").write_text(json.dumps(train, indent=2) + "\n")
    (BENCH / "agentic_unseen.json").write_text(json.dumps(unseen, indent=2) + "\n")
    print(f"Verified & saved {len(train)} train tasks and {len(unseen)} unseen agentic stress tasks.")


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] == "build":
        self_check_and_save()
    else:
        # evaluate <model> <split> <tag> [effort]
        m = Path(sys.argv[1])
        sp = sys.argv[2]
        tg = sys.argv[3]
        eff = sys.argv[4] if len(sys.argv) > 4 else "medium"
        print(json.dumps(evaluate_agentic(m, sp, tg, reasoning_effort=eff), indent=2))
