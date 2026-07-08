# LLM Inference Optimization — Parameters Reference

## Tổng quan

Dự án benchmark LLM inference serving model **Qwen3.5-2B** trên hạ tầng:
- **GPU:** 1 instance MiG H200 (18GB VRAM)
- **CPU:** 3 Core
- **RAM:** 8GB
- **OS:** Ubuntu 22.04, CUDA 12.x
- **OS:** vLLM OpenAI-compatible API server

## Cấu trúc file

- `docker-compose-baseline.yml` — file cấu hình Docker Compose duy nhất được nộp
- `trace-round1.jsonl` — workload benchmark (120 requests, 6 batch, mỗi batch 20 requests, cách nhau 5s)

## Tất cả tham số tối ưu

### 1. Command flags

Thêm vào dòng `command` trong `docker-compose.yml`:

| Tham số | Giá trị | Ý nghĩa |
|---------|---------|---------|
| `--kv-cache-dtype=fp8` | `fp8` | Lưu KV cache dạng FP8 thay vì BF16 → giảm ~50% dung lượng KV cache → cho phép xử lý nhiều request đồng thời hơn |
| `--dtype=bfloat16` | `bfloat16` | Kiểu dữ liệu weights khi load (BF16 là chuẩn của model) |
| `--max-num-seqs=256` | 128–1024 | Số sequence tối đa xử lý cùng lúc → tăng để tận dụng dynamic batching |
| `--max-num-batched-tokens=65536` | 32768–131072 | Tổng số token tối đa trong 1 batch → batch lớn hơn = throughput cao hơn |
| `--block-size=64` | 16/32/64/128 | Kích thước mỗi block trong PagedAttention. Block lớn = ít quản lý overhead, block nhỏ = ít lãng phí bộ nhớ |
| `--num-scheduler-steps=8` | 1–10 | Số bước scheduler chạy 1 lần (multi-step) → giảm overhead scheduling |
| `--use-v2-block-manager` | — | Block manager v2 → quản lý memory hiệu quả hơn |
| `--enable-prefix-caching` | — | Cache phần prompt giống nhau giữa các request → **rất quan trọng** nếu system prompt trùng lặp |
| `--gpu-memory-utilization=0.90` | 0.85–0.95 | % VRAM được sử dụng. Cao = nhiều KV cache, thấp = dành headroom cho kernel ops |
| `--disable-log-requests` | — | Tắt log từng request → giảm CPU overhead |
| `--disable-log-stats` | — | Tắt log thống kê định kỳ → giảm CPU overhead |
| `--scheduler-policy=fcfs` | `fcfs` | First-Come-First-Served (mặc định) |
| `--swap-space=16` | 4–16 | GB CPU RAM dùng để swap KV cache khi đầy VRAM |

### 2. Environment variables

Thêm vào section `environment` trong `docker-compose.yml`:

| Biến | Giá trị | Ý nghĩa |
|------|---------|---------|
| `VLLM_ATTENTION_BACKEND` | `FLASH_ATTN` / `FLASHINFER` / `XFORMERS` | Chọn backend attention kernel. Mỗi backend có kernel CUDA khác nhau. `FLASHINFER` thường nhanh nhất |
| `VLLM_USE_V1` | `1` | Bật V1 engine (multi-step scheduler, memory pool cải tiến) |
| `PYTORCH_TUNABLEOP_ENABLED` | `1` | Tự động benchmark các kernel lúc warm-up → chọn kernel nhanh nhất |
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | `1` | Cho phép max-model-len vượt giới hạn mặc định |

### 3. Resource

Trong section `deploy.resources`:

| Tham số | Mô tả |
|---------|-------|
| `devices[].count` | Số GPU (giữ nguyên = 1) |

### 4. `shm_size`

| Giá trị | Ghi chú |
|---------|---------|
| `2g` | Baseline — đủ cho 1 GPU + model 2B |
| `4g` / `8g` / `16g` | Tăng nếu dùng attention backend cần nhiều shared memory |

## Tiêu chí đánh giá

### ERS (Effective Request Score)

```
ERS = (1/N) * Σ S_request,i   ∈ [0, 1]

S_request = 0  (nếu lỗi / timeout / trả về 0 token)
S_request = w·s_ttft + (1-w)·s_tpot  (nếu thành công)

s_ttft = [ clamp((C_ttft - TTFT) / (C_ttft - F_ttft), 0, 1) ]^γ
s_tpot = [ clamp((C_tpot - TPOT_mean) / (C_tpot - F_tpot), 0, 1) ]^γ
```

| Ký hiệu | Ý nghĩa | Giá trị |
|---------|---------|---------|
| F_ttft | Floor TTFT (điểm tối đa) | **100 ms** |
| C_ttft | Ceiling TTFT (điểm 0) | **1500 ms** |
| F_tpot | Floor TPOT (điểm tối đa) | **20 ms** |
| C_tpot | Ceiling TPOT (điểm 0) | **45 ms** |
| γ | Hệ số lũy thừa | **2** |
| w | Trọng số TTFT | **0.5** |

### Accuracy Gate (GPQA Diamond)

- 100 câu hỏi cố định từ GPQA Diamond
- Baseline accuracy (BF16) ≈ **0.4** (40%)
- Δ = baseline_accuracy - team_accuracy (chênh lệch tuyệt đối)

### Hàm phạt f(Δ)

| Δ (sụt giảm accuracy) | f(Δ) |
|---|---|
| Δ ≤ 0.10 (≤10%) | **1.0** (không phạt) |
| 0.10 < Δ < 0.16 | 1.0 - (Δ - 0.10)/0.06 (giảm dần) |
| Δ ≥ 0.16 (≥16%) | **0.0** (mất toàn bộ điểm) |

### Điểm cuối

```
Score = 100 × ERS × f(Δ)
```

## Phân tích & Chiến lược tối ưu

### Ý nghĩa của scoring đối với tuning

**TTFT (Time to First Token):**
- Target lý tưởng: **≤100ms** (đạt điểm tối đa)
- Nếu TTFT = 200ms → x = (1500-200)/(1500-100) = 0.93 → s_ttft = 0.93² = **0.86**
- Nếu TTFT = 500ms → x = 0.71 → s_ttft = **0.51**
- Nếu TTFT = 800ms → x = 0.50 → s_ttft = **0.25**
- γ=2 làm điểm giảm nhanh khi TTFT càng xa floor

**TPOT (Time per Output Token):**
- Target lý tưởng: **≤20ms** (đạt điểm tối đa)
- Nếu TPOT = 25ms → x = (45-25)/(45-20) = 0.80 → s_tpot = 0.80² = **0.64**
- Nếu TPOT = 30ms → x = 0.60 → s_tpot = **0.36**
- Nếu TPOT = 35ms → x = 0.40 → s_tpot = **0.16**
- Ceiling rất thấp (45ms) → **TPOT là bottleneck chính**

### Accuracy-Quantization tradeoff

| Kỹ thuật | Accuracy drop dự kiến | f(Δ) | An toàn? |
|----------|----------------------|------|----------|
| BF16 (gốc) | 0% | 1.0 | ✅ An toàn |
| FP8 E4M3 | ~0-1% | 1.0 | ✅ An toàn |
| INT8 | ~1-3% | 1.0 | ✅ An toàn |
| INT4 (AWQ/GPTQ) | ~2-5% | 1.0 | ⚠️ An toàn nếu drop ≤10% |
| INT4 (nặng) | >10% | <1.0 | ❌ Rủi ro |

### Thứ tự ưu tiên thử nghiệm

Với trace `trace-round1.jsonl`:
- 120 requests, chia 6 batch, mỗi batch 20 requests, cách nhau 5s
- **Tất cả request có system prompt giống hệt nhau** → prefix caching giúp giảm TTFT mạnh sau request đầu

**Pha 1 — Tối ưu latency (ERS):**
1. Giữ BF16 hoặc FP8 weights (giữ accuracy)
2. Bật `--enable-prefix-caching` (baseline đã bật)
3. Thêm `--kv-cache-dtype=fp8` → tiết kiệm VRAM → giảm TPOT
4. Tăng `--max-num-seqs` → tận dụng dynamic batching
5. Thêm `--num-scheduler-steps` → multi-step scheduling
6. Tune `--block-size` → tìm block size tối ưu cho TTFT vs TPOT
7. Thử backend attention (`FLASHINFER` vs `FLASH_ATTN`)
8. Bật env vars (VLLM_USE_V1, PYTORCH_TUNABLEOP_ENABLED)

**Pha 2 — Tối ưu accuracy:**
9. Đo accuracy với GPQA Diamond sau mỗi thay đổi
10. Nếu Δ ≤ 0.1 → chấp nhận được
11. Nếu Δ > 0.1 → giảm mức quantization hoặc dùng mixed-precision

**Lưu ý:** Với H200 18GB VRAM + model 2B (~4GB BF16), việc quantize xuống INT4 có thể không cần thiết vì VRAM dư thừa. Ưu tiên FP8 để cân bằng speed và accuracy.
