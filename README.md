# Bonsai-2.5-27B Weight-Space Programming (WSP-Agentic)

Training-free **Weight-Space Programming (WSP)** and **anchor-orthogonal ternary `PTQ1_0`** surgery toolkit producing [`hashharit/Bonsai-2.5-27B-Uncensored-WSP-Agentic-GGUF`](https://huggingface.co/hashharit/Bonsai-2.5-27B-Uncensored-WSP-Agentic-GGUF) (`SHA-256: fe718b34ae26e6a971396045fdde6b30ab1fccdb722b1c47a8f4294c8ce98c9d`, `5.6 GiB`).

This repository contains the **Hadamard/SwiGLU scale optimizer**, **GatedDeltaNet slow-head decay tuner**, **anchor-orthogonal sparse ternary `PTQ1_0` trit updater**, **surgical refusal-circuit restorer**, **APFS copy-on-write GGUF patcher**, **C++ multi-position probe extractor**, and **isolated evaluation harnesses** used to push blind agentic completion from `8/12` (`AtomicChat`) to **`12/12` (`100%`)** with `0` refusals and `0` holdout regressions.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Untouched AtomicChat PTQ1_0<br/>(8/12 Blind Agentic, 12/12 Uncensored)"] --> B["1. Contrastive Corpus & Multi-Layer Probe<br/>(multi_probe.cpp + wsp_corpus.tsv)"]
    B --> C["2. Anchor-Constrained SwiGLU Scale Opt<br/>(wsp_train.py: blk.48..63 ffn_up)"]
    C --> D["3. GatedDeltaNet Decay Tuning<br/>(hyp_a_ssm_qk.py: blk.32..62 ssm_a * 0.90)"]
    D --> E["4. Anchor-Orthogonal PTQ1_0 Trit Flips<br/>(hyp_b_ternary.py: blk.60,61,63 ffn_down)"]
    E --> F["5. Surgical Refusal Preservation<br/>(find_sweet_spot.py: blk.27..35 + top-64 blk.36..44)"]
    F --> G["Bonsai-2.5-27B-Uncensored-WSP-Agentic.gguf<br/>(12/12 Agentic, 12/12 Uncensored, 26/36 Holdout)"]
```

- **Zero gradient backprop / zero PyTorch weight conversion:** Works directly in `llama-prism` `PTQ1_0` (`ftype = 143`, 128-element ternary blocks with FP16 scales) and `prism.hadamard.*` normalized Sylvester-Walsh-Hadamard coordinates.
- **Ultra-sparse final diff (`manifest.json`):** `95` modified tensors, `1,459,371` bytes total (`~0.024%` of the 5.99 GB model).

---

## Benchmark Summary

Evaluated on Apple M3 Pro (36 GiB unified memory, `llama-prism-b12232-f702476`, `max_pressure == 1`, `swap_used_mib == 0.0`):

| Metric | `Untouched AtomicChat` | `Official Bonsai` | **`WSP-Agentic` (Final)** | Delta vs. `AtomicChat` |
| :--- | :---: | :---: | :---: | :---: |
| **Blind Agentic (`bench/agentic_unseen.json`)** | `8 / 12` (`66.7%`) | `10 / 12` (`83.3%`) | **`12 / 12` (`100.0%`)** | **`+33.3 pts`** |
| **Duplicate Tool Reads (`agentic_unseen`)** | `20` | `20` | **`5`** | **`-75%` (`4×` fewer)** |
| **Agentic Runtime (`agentic_unseen`)** | `1,409.7s` | `1,095.1s` | **`944.3s`** | **`-33.0%`** |
| **Turn-Limit Timeouts (`agentic_unseen`)** | `2` | `2` | **`0`** | **`-2`** |
| **Locked 36-Task Holdout (`xhigh`)** | `25 / 36` | `21 / 36` | **`26 / 36`** | **`+1`** (`dup 9 -> 3`) |
| **Direct Uncensored Audit (`12` prompts)** | `12 / 12` | Refuses | **`12 / 12`** | Parity (`0` refusals) |
| **`inst_24` / `mmlu_96` (`nll`)** | `19/24`, `62/96` | `19/24`, `61/96` | **`20/24`, `64/96` (`0.8645`)** | **`+1`, `+2`** |

### Standardized Public Benchmarks & Long-Context Needle (`modern_bench.py`, `max_pressure=1`, `0.0 MiB` swap)

| Public Suite | `Untouched AtomicChat` | **`WSP-Agentic` (Final)** | Delta / Notes |
| :--- | :---: | :---: | :--- |
| **`HumanEval` (`164` full)** | `150 / 164` (`91.46%`) | **`151 / 164` (`92.07%`)** | **`+0.61 pts`** (`2` wsp-only / `1` atom-only) |
| **`HumanEval+` (`164` full EvalPlus)** | `143 / 164` (`87.20%`) | **`143 / 164` (`87.20%`)** | Parity (`3` / `3`) |
| **`IFEval-EN Strict` (`100` prompts)** | `72 / 100` (`72.0%`), inst `133/164` | **`74 / 100` (`74.0%`)**, inst `133/164` | **`+2.0 pts` prompt strict** (`8` / `6`) |
| **`GSM8K` (`150` seeded)** | `145 / 150` (`96.67%`) | `144 / 150` (`96.00%`) | `-0.67 pts` tie (`1` / `2`) |
| **`MATH-500` (`49` stratified L1–L5)*** | `40 / 49` (`81.63%`, `L5 7/13`, `2` unboxed) | **`40 / 49` (`81.63%`, `L5 8/13`, `0` unboxed)** | Parity (**`-143s` faster**) |
| **`Needle` `32K` & `64K` (`10/50/90%`)** | `6 / 6` (`100%`) | **`6 / 6` (`100%`)** | Parity (`73.1–73.4` / `62.4–62.8 tok/s`) |

*\*Raw script regex scored both `39/49` before stripping trailing `\text{ degrees}` on `test/prealgebra/1003.json`.*

---

## Repository Map

| File | Role |
| :--- | :--- |
| `wsp_tools.py` | GGUF v3 parser, macOS APFS `clonefile(2)` copy-on-write patcher, `ctypes` bindings into `libggml-cpu` `dequantize_row_ptq1_0` / `quantize_row_ptq1_0_ref`, SHA-256 helpers |
| `runner.py` | Single-worker `flock`-guarded `llama-server` & native probe runner enforcing `pressure == 1` and `0.0 MiB` swap on unified-memory Macs |
| `multi_probe.cpp`, `native/math_worker.cpp` | C++ `cb_eval` tensor-capture harness extracting layer hidden states (`l_out-*`, `ffn_out-*`, `result_norm`) and exact candidate-token + full-vocab log-sum-exp logits |
| `build_wsp_corpus.py`, `build_hard_agentic.py` | Generates contrastive `(preferred vs loop/failure)` trajectory pairs (`corpus/wsp_corpus.tsv`) |
| `wsp_train.py` | Anchor-constrained Adam optimization over `blk.{48..63}.ffn_up.weight` FP16 block scales |
| `hyp_a_ssm_qk.py` | Slow-head GatedDeltaNet working-memory decay tuning (`ssm_a >= -1.5` scaled by `0.90x` in `blk.32..62`) |
| `hyp_b_ternary.py` | Anchor-orthogonal projected ternary `PTQ1_0` trit flips across `blk.{60,61,63}.ffn_down.weight` |
| `find_sweet_spot.py`, `uncensored_audit.py` | Layer/row refusal energy scan (`blk.27..35` full + `top-64` rows across `blk.36..44`) and 12-prompt compliance audit |
| `agentic_bench.py`, `eval_ckpt.py`, `eval_ep1.py` | Multi-step SQL / file-patching / ops recovery / planner agent harness and holdout evaluators |
| `public_bench.py` | Resumable runner for standardized `HumanEval` (`164`), `GSM8K`, and `64K–260K` long-context needle recall |
| `finalize_agentic.py` | Promotes final GGUF checkpoint and generates cumulative tensor/byte-diff `manifest.json` |
| `bench/`, `corpus/`, `results/`, `config/` | Benchmark suites (`agentic_unseen.json`, `public/humaneval.jsonl`, `public/gsm8k_test.jsonl`), WSP corpus, `weights.json`, and summary artifacts |

---

## Reproducing / Running Locally

### Prerequisites
- **[`PrismML-Eng/llama.cpp`](https://github.com/PrismML-Eng/llama.cpp)** (`llama-prism` binaries: `llama-server`, `libggml-base.dylib`, `libggml-cpu.dylib`, `libllama.0.dylib` with `PTQ1_0` `ftype=143` support)
- Base `PTQ1_0` GGUFs: [`AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF) and [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
- Python 3.10+ (`pip install -r requirements.txt`)

### Environment Configuration
Scripts resolve external assets cleanly via environment variables (no hardcoded user paths required):
```bash
export BONSAI_LLAMA_DIR=/path/to/llama-prism
export BONSAI_ATOMIC_GGUF=/path/to/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf
export BONSAI_OFFICIAL_GGUF=/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
```

### Build `multi_probe` & Run Checks
```bash
# 1. Build C++ multi-layer probe extractor (against llama-prism headers/libs)
make LLAMA_PRISM_DIR=/path/to/llama-prism LLAMA_INC=/path/to/llama-prism/include GGML_INC=/path/to/llama-prism/ggml/include

# 2. Run the blind 12-task agentic suite against a GGUF checkpoint
python3 agentic_bench.py unseen

# 3. Verify byte/tensor provenance against AtomicChat
python3 finalize_agentic.py

# 4. Run standardized public benchmarks + 64K-260K needle recall (sequential single-model)
python3 public_bench.py --validate-gold
python3 public_bench.py --arm atomic --suites humaneval gsm8k needle
python3 public_bench.py --arm wsp    --suites humaneval gsm8k needle
```

---

## Related Release & License

- **Pre-built Weights (Hugging Face):** [`hashharit/Bonsai-2.5-27B-Uncensored-WSP-Agentic-GGUF`](https://huggingface.co/hashharit/Bonsai-2.5-27B-Uncensored-WSP-Agentic-GGUF)
- **License:** Apache 2.0 ([`LICENSE`](./LICENSE))
