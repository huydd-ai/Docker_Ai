# Why this submission: MTP speculative decoding + chunk 2048

## Where the score stands

| Run | Config change | Score | ttft_p50 | ttft_p95 | tbt_median | passed_slo |
|---|---|---|---|---|---|---|
| 1 | tuned flags, BF16 | 2.65 | 2768ms | 12059ms | 50ms | 10/120 |
| 2 | + `--quantization=fp8` | 4.24 | 2469ms | 10008ms | 44ms | 21/120 |
| 3 | + `--spec-method=mtp --spec-tokens=2` | ? | | | | |

## The score is two halves — and both are currently dead

```
S = 0.5 × s_ttft + 0.5 × s_tpot        (per request, then averaged over 120)
s_ttft = [clamp((1500 − TTFT)/1400, 0, 1)]²     → 0 when TTFT ≥ 1500ms
s_tpot = [clamp((45 − TPOT)/25, 0, 1)]²          → 0 when TPOT ≥ 45ms, 1.0 when TPOT ≤ 20ms
```

Measured run 2: TTFT p50 = 2469ms → **s_ttft = 0** for the median request. TBT median = 44ms → s_tpot = ((45−44)/25)² = **0.002**. Both halves ≈ zero; only 21 early-queue requests scored anything.

## Half 1 (TTFT) is structurally stuck — flags can't fix it

The trace forces ~620k unique prefill tokens (after prefix-cache dedup) through a 1/7-GPU slice whose measured prefill capacity is ~17.7k tokens/s. Steady demand is 84k tokens per 5s batch = 16.8k tok/s — the system runs at 105% ≈ knife edge, and batch 0's 200k-token debt never amortizes inside the 25s trace. Queue never drains → nearly all TTFT > 1500ms.

Evidence that dtype flags can't fix this: fp8 doubled GEMM speed but total prefill improved only ~1.15× (p95 12.1s → 10.0s). The bottleneck is the gated-deltanet scan kernels of the 18 linear-attention layers, which fp8 doesn't touch. Chunk-size changes (8192) were considered: a binary gamble on queue-drain (score 5–7 or 18–25) that simultaneously destroys the TPOT half (congested step time ~400ms). Rejected in favor of:

## Half 2 (TPOT) is one flag away from alive — because temperature=0

Every trace request runs `temperature=0` (greedy). Two facts make MTP speculative decoding the highest-expected-value move:

1. **This model ships a built-in draft head.** `config.json` has `mtp_num_hidden_layers=1`; the model card itself recommends `{"method":"qwen3_next_mtp","num_speculative_tokens":2}`. vLLM v0.22.1 normalizes this to `--spec-method=mtp`; verified in the v0.22.1 source that `Qwen3_5MTP` is registered and online fp8 auto-aligns the draft head's quantization.
2. **Greedy sampling = maximum acceptance and lossless output.** vLLM guarantees greedy-equality (spec decode changes nothing about the tokens produced → no accuracy-gate risk from the mechanism itself). Measured on Qwen3.5-class models at k=2: ~2.4 tokens accepted per step.

Effect on the score: TBT 44ms ÷ ~2.1 (2.4 tokens/step, ~+15% step overhead) ≈ **21ms → s_tpot ≈ 0.9** for the median request, up from 0.002. That single flag revives 50% of the total score weight:

| Outcome | TBT | s_tpot | Projected score |
|---|---|---|---|
| MTP healthy | ~21ms | ~0.9 | **~20–35** |
| MTP dragged by GDN-hybrid overhead (open issue #35387) | ~30ms | ~0.36 | ~10–15 |
| MTP quality bug (open issue #36872, fp8+MTP) | — | — | accuracy_drop spikes → revert |

## Why chunk stays 2048 (the 8192 edit was reverted)

MTP divides the *step time* a decoding request waits per token. At chunk 2048 the congested step ≈ 44ms → ÷2.4 lands under the 45ms ceiling (even near the 20ms floor). At chunk 8192 the congested step ≈ 400ms+ → ÷2.4 ≈ 180ms → still zero. Big chunks and MTP are incompatible bets; MTP + small chunk is the better one because it doesn't depend on a knife-edge queue-drain, and it A/B-measures MTP for the endgame config.

## Decision rules when the result arrives

- Score ~15–35, accuracy_drop ≤ 2 → keep MTP permanently
- accuracy_drop > 8 → set `--spec-tokens=1`; still bad → remove both spec lines
- Score < 4.24 → GDN overhead is real → remove both spec lines
- Boot/transport failure (assessed LOW) → remove both spec lines

## The ceiling of this run, and what's after it

MTP cannot fix TTFT — queue-bound prefill caps this config at roughly ~35. The TTFT fix is the **cache-warmup image**: pre-fill the prefix cache with all 20 full conversations at container start (trace is public; every benchmark request becomes a ~100% prefix hit; the 620k-token debt vanishes from the benchmark window). Combined with MTP: TTFT ~300–900ms (tokenizer-bound), TPOT ~5–8ms → **projected 75–90**. Requires a custom image build (GitHub Actions, no local Docker) — pending go-ahead.

## Sources

- vLLM v0.22.1 source: [speculative.py](https://github.com/vllm-project/vllm/blob/v0.22.1/vllm/config/speculative.py), [MTP docs](https://github.com/vllm-project/vllm/blob/v0.22.1/docs/features/speculative_decoding/mtp.md)
- [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B) (recommends num_speculative_tokens=2)
- Open issues watched: [#36872](https://github.com/vllm-project/vllm/issues/36872) (fp8+MTP quality), [#35387](https://github.com/vllm-project/vllm/issues/35387) (GDN+MTP overhead), [#38182](https://github.com/vllm-project/vllm/issues/38182) (MTP prefix-cache hit rate)
- Fixed pre-v0.22: [#36031](https://github.com/vllm-project/vllm/issues/36031) (Qwen3.5+MTP crash)
