# Deploy — LFM2.5-1.2B-Instruct (bf16 baseline)

Docker setup for the competition's **new** target model. Replaces the old Qwen3.5-2B
setup (see `WHY-MTP.md`, `plan-a/`, `plan-b/` — all obsolete under the new rules).

## What changed in the rules

| | Old (Qwen work) | New (`rule.txt`) |
|---|---|---|
| Model | `Qwen/Qwen3.5-2B` | `LiquidAI/LFM2.5-1.2B-Instruct` |
| served-model-name | `Qwen3.5-2B` | `LFM2.5-1.2B-Instruct` |
| TTFT ceiling `C_ttft` | 1500 ms | **400 ms** |
| TPOT ceiling `C_tpot` | 45 ms | **10 ms** |
| Workload | 120 reqs | 70 convos Poisson + 15 primer = **330 graded** |
| Input size | 19k–40k tok | **~4k tok (12k char)**, out ≤200 |

Score: `Score = 100 × ERS × f(Δ)`. TTFT>400ms → s_ttft=0. TPOT>10ms → s_tpot=0.
`f(Δ)=1.0` while accuracy drop Δ≤0.10 (generous headroom).

## Verified facts

- LFM2.5 `config.json`: `architectures: ["Lfm2ForCausalLM"]`, `model_type: "lfm2"`, 16 layers, **no MTP/draft head**.
- vLLM v0.22.1 registry **has** `Lfm2ForCausalLM` → boots on the pinned base image.
- Model is **not gated** on HF → no token needed at build.
- Spec-decode (MTP) is dead: it was a Qwen built-in head; LFM2.5 has none.

## Files

| File | Role |
|---|---|
| `Dockerfile` | `vllm/vllm-openai:v0.22.1` + bakes LFM2.5 weights to `/model` at build (rule §5: no runtime network) |
| `docker-compose.yml` | the submission — single service, bf16, CUDA graphs on |
| `.github/workflows/build-image.yml` | CI build+push (no local Docker needed) |

## Deploy steps

1. **Commit + push** (the CI workflow builds from the pushed repo):
   ```bash
   git add Dockerfile docker-compose.yml .github/workflows/build-image.yml DEPLOY-LFM25.md
   git commit -m "Rebuild docker setup for LFM2.5-1.2B-Instruct (bf16 baseline)"
   git push
   ```
2. **Confirm secrets** — GitHub repo → Settings → Secrets and variables → Actions:
   `DOCKERHUB_USERNAME` + `DOCKERHUB_TOKEN` (already used by the old push-image workflow).
3. **Run build** — Actions tab → **build-image** → *Run workflow*. ~10–20 min. Watch for `Pushed ...`.
4. **Make repo Public** — hub.docker.com → `alexheizdoobert/optimize_vllm` → Settings → Visibility → Public (rule §4).
5. **Submit** `docker-compose.yml` to the BTC portal.

## Deliberate config choices

- **No `--enforce-eager`** → CUDA graphs stay ON. Top bf16 TPOT lever at the 10ms ceiling.
- **No `VLLM_ATTENTION_BACKEND`** → let vLLM pick per-arch for the hybrid conv+attn model.
- **bf16, no `--quantization`** → zero accuracy-gate risk on build 1.
- **`--max-model-len=8192`, not tighter** → a request exceeding it errors → hard `S_request=0`.

## Tuning ladder — one lever per submit (no local boot-test → every test = 1 submit)

| Build | Change | Target |
|---|---|---|
| 1 | this bf16 baseline | confirm boot + ERS floor |
| 2 | `+ --quantization=fp8` (alone) | ~2× decode → s_tpot up; Δ likely stays under 0.10 |
| 3 | sweep `--max-num-batched-tokens` (1024↔4096) | TTFT vs TPOT balance |
| 4 | sweep `--max-num-seqs` | if TTFT p95 shows queueing |
| 5+ | n-gram spec / fp8 KV / attention backend | if ceiling not hit |
