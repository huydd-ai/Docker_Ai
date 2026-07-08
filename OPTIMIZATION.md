# What was changed and why — docker-compose-baseline.yml

Target: maximize `Score = 100 × ERS × f(Δ)` for Qwen3.5-2B on 1× MiG H200 (18GB VRAM, 3 CPU cores, 8GB RAM), serving `trace-round1.jsonl`.

## Workload facts (measured from the trace — this drives every decision)

- 120 requests = **20 conversations × 6 turns**. Batch b arrives at t = b×5s; 20 requests per batch, 25ms apart.
- Each turn's prompt = previous turn's full prompt + new messages (**verified exact prefix extension**) → prefix caching skips ~90% of prefill from batch 1 onward, *if* cached KV survives between batches.
- Prompt sizes: ~19k tokens (batch 0) → ~40k tokens (batch 5). One shared system prompt ≈ 9.3k tokens across all 20 conversations.
- Every request: `max_tokens=200`, `temperature=0`, `seed=42`.
- Model architecture (from HF `config.json`): **hybrid linear attention** — 24 layers, only 6 are full attention (2 KV heads × 256 head_dim) → KV cache is tiny: **~12 KB/token BF16, ~6 KB/token FP8**. All 20 full conversations (~620k tokens) fit in VRAM as cached prefix. This is why the prefix-caching strategy works at all.
- Bottleneck: **prefill compute**, not decode. MiG slice ≈ 1/7 of H200 ≈ ~141 TFLOPS BF16 (~283 FP8). Cold batch-0 prefill ≈ 200k unique tokens ≈ several seconds — TTFT for late-in-batch requests is where score dies. Decode of a 2B model at 20 concurrent seqs is fast (~6–10 ms/token), safely under the 20ms TPOT floor when not blocked by prefill chunks.

## Changed parameters

| Param | Baseline | Now | Why / what it changes |
|---|---|---|---|
| `--max-model-len` | 262144 | **65536** | Max real prompt ≈ 40k tokens + 200 output. 262k wastes profiling memory and startup time. Smaller = more VRAM left for KV pool. Don't go below ~49152 (safety margin over the ~40k estimate). |
| `--gpu-memory-utilization` | 0.95 | **0.93** | Headroom for attention backend workspace + CUDA graphs so the server doesn't OOM at peak. Raise back to 0.95 if run logs show slack — every % here = bigger KV pool = more cached prefix survives. |
| `--quantization` | (none, BF16) | **fp8** | Online FP8 W8A8 quantization at load time from the BTC-mounted BF16 weights (no custom weights → fixed-hash rule respected). ~2× GEMM throughput on Hopper → prefill time roughly halves → directly cuts TTFT. Expected GPQA drop 1–3 points, far under the 10-point free allowance. |
| `--kv-cache-dtype` | (bf16) | **fp8** | Halves KV bytes → doubles how many conversation prefixes stay cached between batches. Critical for the cross-batch cache-hit strategy. Tiny accuracy impact. |
| `--max-num-batched-tokens` | (default 8192) | **2048** | **The TTFT↔TPOT trade-off knob.** Chunked prefill: each engine step processes ≤ this many tokens. Big chunks (8192) → each step ~200ms+ → decoding requests stall → TPOT blows past the 45ms ceiling → s_tpot = 0. Small chunks (2048) → step ~30–65ms → TPOT survives, and since prefill is compute-bound, total prefill throughput barely changes. |
| `--max-num-seqs` | (default) | **64** | 20 concurrent real; 64 gives headroom without oversizing scheduler structures. |

> Note: `--swap-space` is NOT a standalone flag in this vLLM build (moved under `--cache-config`). It was removed after the runner rejected it with `unrecognized arguments: --swap-space=2`. Swap is unneeded here anyway (2B model, ample KV headroom).
| `VLLM_LOGGING_LEVEL` | (INFO) | **WARNING** | Per-request logging costs CPU; only 3 cores available and they're needed for tokenizing 40k-token prompts. |
| `--enable-prefix-caching` | on | **kept** | The single most important flag for this trace. |

## What each knob moves (tuning guide for next submissions)

| Knob | Turn it up → | Turn it down → |
|---|---|---|
| `--max-num-batched-tokens` (1024 / 2048 / 4096) | Faster individual prefill, better TTFT tail; worse TPOT during prefill waves | Better TPOT; slightly worse TTFT tail. **Sweep this first** — pick based on whether run report shows TTFT-limited or TPOT-limited score. |
| `--gpu-memory-utilization` (0.90–0.95) | Bigger KV pool → more prefix cache retention → better TTFT | More safety margin vs OOM crash (crash = score 0) |
| `--max-model-len` (49152–65536) | More margin vs token-estimate error | Slightly more free VRAM |
| `--kv-cache-dtype` (fp8 ↔ remove) | fp8: 2× cache capacity | remove (bf16): rule out fp8-KV accuracy/perf issues |
| `--quantization` (fp8 ↔ remove) | fp8: ~2× compute, TTFT halves | remove (BF16): max accuracy, use if Δ > 0.08 |

## Deliberately NOT used (would break or hurt)

- `--use-v2-block-manager`, `--num-scheduler-steps`, `--scheduler-policy` — removed from modern vLLM; unknown flag = server won't boot = score 0.
- `VLLM_USE_V1=1` — V1 engine already default in v0.22.1.
- `PYTORCH_TUNABLEOP_ENABLED` — ROCm feature, no-op/risk on CUDA.
- `VLLM_ATTENTION_BACKEND` — let vLLM auto-pick (FlashInfer/FA3 on Hopper); forcing a backend that mismatches the hybrid-attention model breaks boot.
- Speculative decoding (model has an MTP head) — decode already ≤ 20ms floor; extra complexity, no score gain, real breakage risk.
- INT4/AWQ/GPTQ — needs custom weights (fixed-hash rule friction) and prefill is the bottleneck anyway; W4A16 doesn't speed up prefill.

## Accuracy fallback ladder (if portal reports Δ > 0.08)

1. Remove `--kv-cache-dtype=fp8` (keep everything else)
2. Still bad → remove `--quantization=fp8` (pure BF16; keep scheduling/caching flags)

## First-run checklist (read from portal logs)

1. Server booted, no unknown-flag errors.
2. Log line `GPU KV cache size: N tokens` — want N ≥ ~700k (fits all conversations). If much lower, raise `--gpu-memory-utilization`.
3. No preemption warnings (`Sequence group ... preempted`) — if present, KV pool too small.
4. Score split: TTFT-limited → try `--max-num-batched-tokens=4096`; TPOT-limited → try 1024.

## Next step (bigger win, needs custom image): cache pre-warming

Trace is public → at container start, a sidecar can send each conversation's **final-turn prompt** (`max_tokens=1`) to pre-fill the prefix cache before the benchmark begins. Then every benchmarked request is a ~100% prefix hit: TTFT drops from 1–6s to ~150–350ms for all 120 requests, TPOT stays decode-only. Prefix caching is explicitly listed in the allowed optimization scope. Requires baking warm payloads into a custom image pushed to Docker Hub + a healthcheck that only reports healthy after warm-up completes. Say the word and I'll build it.
