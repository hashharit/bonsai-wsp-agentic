#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=== Starting Modern Public Comparison Suite (WSP vs Untouched AtomicChat) ==="
date

echo ">>> [1/5] GSM8K (150 seeded test tasks)"
python3 modern_bench.py --arm wsp    --suites gsm8k --gsm-limit 150 --reasoning-budget 512
python3 modern_bench.py --arm atomic --suites gsm8k --gsm-limit 150 --reasoning-budget 512

echo ">>> [2/5] IFEval-EN Strict (100 seeded prompts, 24 deterministic English rules)"
python3 modern_bench.py --arm wsp    --suites ifeval --ifeval-limit 100 --reasoning-budget 512
python3 modern_bench.py --arm atomic --suites ifeval --ifeval-limit 100 --reasoning-budget 512

echo ">>> [3/5] Full Official HumanEval & HumanEval+ (164 tasks)"
python3 modern_bench.py --arm wsp    --suites humaneval --he-limit 0 --reasoning-budget 512
python3 modern_bench.py --arm atomic --suites humaneval --he-limit 0 --reasoning-budget 512

echo ">>> [4/5] MATH-500 Stratified (50 tasks across Levels 1-5)"
python3 modern_bench.py --arm wsp    --suites math500 --math-limit 50 --reasoning-budget 512
python3 modern_bench.py --arm atomic --suites math500 --math-limit 50 --reasoning-budget 512

echo ">>> [5/5] Multi-Depth Long-Context Needle Recall (32K & 64K x 10/50/90%)"
python3 modern_bench.py --arm wsp    --suites needle --needle-lengths 32768 65536 --needle-depths 10 50 90 --kv q4_0
python3 modern_bench.py --arm atomic --suites needle --needle-lengths 32768 65536 --needle-depths 10 50 90 --kv q4_0

echo "=== ALL COMPARISON SUITES COMPLETE ==="
date
