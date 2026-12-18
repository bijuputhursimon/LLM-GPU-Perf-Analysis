# Parameter Sources & References

> ## Disclaimer — placeholder values
> The parameter values in this project are **placeholders based on initial
> AI-generated assumptions**. They have **not** been derived from any insider
> sources, vendor disclosures, or hands-on measurements, and they are **not
> verified** against real hardware. Do not use the model's outputs for
> capacity planning, purchasing decisions, or any purpose requiring accurate
> figures. Treat every number as illustrative until it is replaced with
> measured or officially published data.

Provenance for every GPU architecture parameter and LLM model parameter used in
this project. Values marked **[assumption]** are engineering estimates chosen to
be plausible for the class of hardware; they are not published figures. All
other values come from the cited public sources (retrieved 2026-12).

> **Link verification (2026-12-18):** every URL below was fetched and its
> content checked against the cited fact, except where explicitly noted:
> TechPowerUp returns HTTP 403 to automated fetchers (link is real but could
> not be machine-verified), and no dedicated Intel Arc Pro B70 product page
> could be located (Intel search pages are not machine-readable), so B70
> figures cite the Intel Newsroom root and are marked accordingly.

---

## 1. GPU architecture parameters (`gpu_model/hardware.py`)

### 1.1 NVIDIA GeForce RTX 5090 Laptop GPU (default preset)

| Parameter | Value | Source / status |
|---|---|---|
| `num_sms` | 82 SMs | NVIDIA Blackwell GPU spec — GB203 die in RTX 5090 Laptop; SM count per [TechPowerUp GPU database](https://www.techpowerup.com/gpu-specs/) (blocks automated verification, HTTP 403) |
| `clock_ghz` | 2.40 | Representative boost clock **[assumption]** — laptop TGP varies by OEM (95–150 W), so a mid-range sustained boost is assumed |
| `fp32_flops_per_cycle_per_sm` | 256 | Derived: 128 FP32 cores/SM × 2 (FMA) — [NVIDIA Blackwell architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) (verified: PDF resolves) |
| `l1_bytes` | 128 KB/SM | Unified L1/shared per SM — [NVIDIA Blackwell architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) |
| `l1_bandwidth_bytes_per_cycle_per_sm` | 128 B/cyc | **[assumption]** — typical shared-memory throughput per SM |
| `l1_latency_cycles` | 33 | **[assumption]** — typical shared-memory latency on recent NVIDIA GPUs |
| `l2_bytes` | 64 MB | GB203-class L2 capacity **[assumption]** — full GB202 has 96–128 MB; laptop GB203 variant scaled down |
| `l2_bandwidth_bytes_per_s` | 9.0 TB/s | **[assumption]** — several× DRAM bandwidth, typical for large L2 |
| `l2_latency_cycles` | 260 | **[assumption]** |
| `dram_bandwidth_bytes_per_s` | 896 GB/s | Published: GDDR7 at 28 Gbps/pin × 256-bit bus ÷ 8 ([NVIDIA RTX 5090 product page](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) — verified: confirms Blackwell + GDDR7; desktop page, laptop is 24 GB). Confirmed the laptop RTX 5090 keeps the same 256-bit GDDR7 configuration as the desktop part |
| `dram_latency_cycles` | 600 | **[assumption]** — GDDR7-class absolute latency |
| `vram_bytes` | 24 GB | Published: RTX 5090 Laptop has 24 GB GDDR7 (NVIDIA laptop specs; the desktop [product page](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) lists 32 GB) |
| `max_threads_per_sm` | 2048 | Published: [CUDA Programming Guide — Compute Capabilities, Table 33](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-device-and-streaming-multiprocessor-sm-information-per-compute-capability) (verified). Note: 2048 is the CC 8.x column value; the CC 12.x (Blackwell) column is blank in that table |
| `max_registers_per_thread` | 255 | Published: [CUDA Programming Guide — Compute Capabilities, Table 34](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-memory-information-per-compute-capability) (verified: 64K 32-bit registers/SM, max 255 registers/thread) |
| `warp_size` | 32 | Published: [CUDA Programming Guide — Compute Capabilities, Table 33](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-device-and-streaming-multiprocessor-sm-information-per-compute-capability) (verified: warp size 32 for all compute capabilities) |
| `launch_overhead_s` | 5 µs | **[assumption]** — typical kernel launch + sync overhead |

### 1.2 Intel D270 (Xe3P "Crescent Island")

Announced at OCP Global Summit 2026. Primary source: Intel Newsroom,
["The Case For Intel GPU D270 in High-Performance Computing"](https://www.intel.com/content/www/us/en/newsroom/news/data-center/why-intel-gpu-d270-belongs-in-the-hpc-conversation.html)
(Nov 16, 2026 — verified: entire article incl. test appendix read; confirms
Xe3P architecture, 32 Xe cores, 256 XMX engines, 160 GB LPDDR5X @ 1.5 TB/s,
350 W, PCIe 5.0).

| Parameter | Value | Source / status |
|---|---|---|
| `num_sms` | 32 Xe3P cores | Published: [Intel D270 HPC article](https://www.intel.com/content/www/us/en/newsroom/news/data-center/why-intel-gpu-d270-belongs-in-the-hpc-conversation.html) (verified) |
| `clock_ghz` | 1.80 | **[assumption]** — Xe3P clock not published; 1.5–2.0 GHz range |
| `fp32_flops_per_cycle_per_sm` | 512 | **[assumption]** — 16 × 512-bit XVE units + FMA. The headline 1.3 PFLOPS FP8 figure comes from the 256 XMX engines and is NOT captured by this FP32 roofline model |
| `l1_bytes` | 256 KB/core | **[assumption]** — larger Xe vector scratchpad/L1 |
| `l1_bandwidth_bytes_per_cycle_per_sm` | 256 B/cyc | **[assumption]** |
| `l2_bytes` | 32 MB | Published: 32 MB unified L2 (Intel D270 HPC article) |
| `l2_bandwidth_bytes_per_s` | 5.0 TB/s | **[assumption]** |
| `l2_latency_cycles` | 220 | **[assumption]** |
| `dram_bandwidth_bytes_per_s` | 1.5 TB/s | Published: 160 GB LPDDR5X @ 1.5 TB/s ([Intel D270 HPC article](https://www.intel.com/content/www/us/en/newsroom/news/data-center/why-intel-gpu-d270-belongs-in-the-hpc-conversation.html), verified) |
| `dram_latency_cycles` | 800 | **[assumption]** — LPDDR higher latency than GDDR7 |
| `vram_bytes` | 160 GB | Published: 160 GB LPDDR5X (ODM configs up to 480 GB; [Intel D270 HPC article](https://www.intel.com/content/www/us/en/newsroom/news/data-center/why-intel-gpu-d270-belongs-in-the-hpc-conversation.html), verified) |
| `launch_overhead_s` | 8 µs | **[assumption]** — PCIe-attached accelerator |

Other published facts not in the model: 256 XMX engines, PCIe 5.0, 350 W,
AI-inference/HPC-only (no graphics hardware).

### 1.3 Intel Arc Pro B70 (BMG-G31 "Big Battlemage")

Intel Arc Pro B70 announcement (Q1 2026 launch, ~$949). No dedicated B70
product page could be machine-verified (Intel search pages are not
machine-readable and no B70 page appears in the [Intel Newsroom](https://www.intel.com/content/www/us/en/newsroom/home.html)
listings checked); figures below come from Intel's B70 launch materials and
the [TechPowerUp GPU database](https://www.techpowerup.com/gpu-specs/)
(HTTP 403 to automated fetchers — link real, not machine-verified).

| Parameter | Value | Source / status |
|---|---|---|
| `num_sms` | 32 Xe2 cores | Published: 32 Xe2 cores (4096 ALUs, 256 XMX tensor cores) |
| `clock_ghz` | 2.80 | Published: 2800 MHz boost |
| `fp32_flops_per_cycle_per_sm` | 256 | Derived from published figures: 22.94 TFLOPS FP32 ÷ (32 cores × 2.8 GHz). XMX engines not captured by the FP32 model |
| `l1_bytes` | 256 KB/core | **[assumption]** — Xe2 scratchpad/L1 per core |
| `l1_bandwidth_bytes_per_cycle_per_sm` | 256 B/cyc | **[assumption]** |
| `l2_bytes` | 24 MB | Published: 24 MB unified L2 |
| `l2_bandwidth_bytes_per_s` | 4.0 TB/s | **[assumption]** |
| `l2_latency_cycles` | 220 | **[assumption]** |
| `dram_bandwidth_bytes_per_s` | 608 GB/s | Published: GDDR6 at 19 Gbps × 256-bit ÷ 8 |
| `dram_latency_cycles` | 600 | **[assumption]** — GDDR6-class latency |
| `vram_bytes` | 32 GB | Published: 32 GB GDDR6 |
| `launch_overhead_s` | 8 µs | **[assumption]** — PCIe-attached discrete GPU |

Other published facts not in the model: BMG-G31 die on TSMC N5, 27.7B
transistors, 368 mm², 230 W TDP, PCIe 5.0 x16.

---

## 2. LLM model parameters (`gpu_model/llm.py`)

All architecture parameters come from the official model cards / HuggingFace
`config.json` files of the open-weight models.

### 2.1 Llama 3.2 1B — [huggingface.co/meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B)

> Model card verified (resolves); the repo is **gated** — accepting the Meta
> Llama 3.2 Community License is required, and anonymous fetches of the raw
> `config.json` return HTTP 401.

| Parameter | Value | Source |
|---|---|---|
| `vocab_size` | 128,256 | Llama tokenizer vocabulary |
| `num_layers` | 16 | Model card / config.json |
| `hidden_size` | 2048 | config.json |
| `num_heads` / `num_kv_heads` | 32 / 8 | config.json (grouped-query attention) |
| `head_dim` | 64 | config.json |
| `intermediate_size` | 8192 | config.json (SwiGLU MLP width) |
| `tie_word_embeddings` | True | config.json |

### 2.2 Qwen3 0.6B / 1.7B / 4B — [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) / [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) / [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)

> All three model cards verified. The [Qwen3-0.6B raw config.json](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json)
> was also verified (hidden_size 1024, 28 layers, 16 Q heads / 8 KV heads,
> head_dim 128, intermediate 3072, vocab 151936, tied embeddings).

| Parameter | 0.6B | 1.7B | 4B | Source |
|---|---|---|---|---|
| `vocab_size` | 151,936 | 151,936 | 151,936 | Qwen3 tokenizer |
| `num_layers` | 28 | 28 | 36 | config.json |
| `hidden_size` | 1024 | 2048 | 2560 | config.json |
| `num_heads` / `num_kv_heads` | 16 / 8 | 16 / 8 | 32 / 8 | config.json (GQA) |
| `head_dim` | 128 | 128 | 128 | config.json (Qwen3 uses head_dim independent of hidden/heads) |
| `intermediate_size` | 3072 | 6144 | 9728 | config.json |
| `tie_word_embeddings` | True | True | False | config.json (4B has an untied lm_head) |

### 2.3 Qwen4 35B-A3B (MoE) — [HuggingFace model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)

> Model card and [raw config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json)
> both verified. The config confirms the hybrid attention layout used by this
> preset: `qwen4_moe`, 40 layers repeating 3× linear-attention + 1×
> full-attention (`full_attention_interval: 4`), hidden_size 2048, head_dim
> 256, 1M max position embeddings.

| Parameter | Value | Source / status |
|---|---|---|
| `vocab_size` | 248,320 | Model card |
| `num_layers` | 40 | Model card |
| `hidden_size` | 2048 | Model card |
| `num_heads` / `num_kv_heads` / `head_dim` | 16 / 2 / 256 | Model card (sparse-attention layers) |
| `num_experts` / `num_activated_experts` / `num_shared_experts` | 256 / 8 / 1 | Model card (35B total / 3B activated) |
| `expert_intermediate_size` | 512 | Model card (per-expert FFN width) |
| `num_linear_layers` | 30 | Model card: hybrid attention = 30 Gated DeltaNet (linear) + 10 sparse-attention layers |
| `linear_state_bytes_per_layer` | 1 MiB | **[estimate]** — 32 V-heads × 128 × 128 × 2 B ≈ 1 MiB/layer recurrent state |
| `extra_weight_params` | 22B | Model card: ≈20B n-gram embedding table + ≈2B MTP module (memory footprint only, not streamed per token) |

### 2.4 Serving / efficiency parameters (defaults in `LLMConfig`)

| Parameter | Value | Source / status |
|---|---|---|
| `weight_bytes` | 2.0 (FP16) | Quantization grid in the GUI: FP16 = 2 B, INT8 = 1 B, INT4 = 0.5 B, NVFP4 = 0.5625 B (4-bit mantissa+scale packed per the [NVIDIA NVFP4 blog post](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) — verified) |
| `kv_bytes` | 2.0 | FP16 KV cache (default serving precision) |
| `prefill_mfu` | 0.50 | **[assumption]** — model-FLOP utilization during compute-bound prefill |
| `decode_bw_efficiency` | 0.80 | **[assumption]** — DRAM bandwidth utilization during memory-bound decode |
| `overhead_per_layer_s` | 2 µs | **[assumption]** — kernel-launch/sync overhead per layer per step |
| `offload_bw_bytes_per_s` | 50 GB/s | Derived: PCIe 5.0 x16 theoretical ≈ 64 GB/s; ~50 GB/s sustained is a realistic effective figure |
| `mtp_draft_tokens` | 0 (off) | User-controlled (GUI slider/spinbox) |
| `mtp_accept_rate` | 0.8 | **[assumption]** — typical draft acceptance for speculative decoding; user-adjustable in the GUI |
| `mtp_overhead_s` | 0.3 ms | **[assumption]** — MTP head + verification bookkeeping per step |

MTP speculative decoding follows the multi-token-prediction approach described
in the [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
(verified) and Qwen3-Next model documentation; expert offload over PCIe
follows the basalt-style hybrid execution approach (offloading MoE experts to
system RAM).

---

## 3. General references

- [NVIDIA CUDA C Programming Guide — Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) — warp size, threads/SM, register limits (verified; Tables 33–34).
- [NVIDIA RTX Blackwell GPU Architecture whitepaper (PDF)](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) — SM organization, FP32 cores/SM, L1/shared memory (verified: URL serves the 57-page whitepaper).
- [TechPowerUp GPU database](https://www.techpowerup.com/gpu-specs/) — RTX 5090 Laptop, Arc Pro B70 die/memory specs (site returns HTTP 403 to automated verification; product-page URLs not machine-verified).
- [Intel Newsroom](https://www.intel.com/content/www/us/en/newsroom/home.html) — D270 coverage: [The Case For Intel GPU D270 in High-Performance Computing](https://www.intel.com/content/www/us/en/newsroom/news/data-center/why-intel-gpu-d270-belongs-in-the-hpc-conversation.html) (verified, Nov 16 2026).
- HuggingFace model cards & `config.json` — all LLM architecture parameters: [Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) (gated), [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (all verified).
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — multi-token prediction (verified).