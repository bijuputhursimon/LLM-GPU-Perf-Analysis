# Survey: GPU / LLM Performance Models — Literature, NVIDIA Tools, and Open Source

> **Purpose.** This survey compares the GPU roofline / LLM performance model in this repository
> against (a) NVIDIA's own performance-analysis tooling and methodology, (b) the academic
> literature on roofline and analytical performance models, and (c) open-source simulators.
> For each family we note what it does, what features it has that we lack, and how our model
> could be improved.
>
> **Date:** 2026-12-18. All URLs were verified reachable at the time of writing.
> Citations marked ⚠ could not be independently verified and are included from background
> knowledge only.

---

## 1. What our model does today (baseline for comparison)

| Capability | Status |
|---|---|
| Editable GPU block diagram (SMs, tensor cores, L2, DRAM, interconnects) | ✅ |
| Roofline cost model (compute vs memory bound, per-kernel) | ✅ |
| GEMM tile-config sweep → optimal config search | ✅ |
| LLM decode/prefill throughput prediction (tok/s) | ✅ |
| KV-cache VRAM feasibility limits | ✅ |
| MoE expert offload modeling | ✅ |
| Speculative decoding (draft count + accept-rate slider) | ✅ |
| Quantization presets (FP16 / INT8 / INT4 / NVFP4) | ✅ |
| GPU presets (RTX 5090 Laptop, Intel D270, Intel B70) + LLM presets | ✅ |
| Interactive PySide6 GUI with block diagram + roofline chart | ✅ |

**What it does *not* do:** serving-system dynamics (queuing, continuous batching, SLOs),
multi-GPU / multi-node interconnect performance, cache-hierarchy-aware per-level rooflines,
occupancy/latency-hiding effects, memory contention modeling, measured/validated accuracy
against real hardware, per-layer/per-op breakdowns, trace-driven workloads.

---

## 2. NVIDIA tools and methodology

NVIDIA's ecosystem is overwhelmingly **measurement-based** (profilers and benchmarking
harnesses). There is **no general analytical predictor** for hypothetical GPU configurations —
our tool fills a genuine gap. However, NVIDIA's *methodology* documents contain several
ideas we can adopt directly.

### 2.1 Nsight Compute (kernel profiler)
- **URL:** https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- Kernel-level profiler with:
  - **SpeedOfLight section** — achieved % of theoretical peak for compute and memory.
  - **Hierarchical Roofline charts** per precision, including
    `SpeedOfLight_HierarchicalTensorRooflineChart` (separate tensor-core ceiling) —
    validates our design decision to model tensor cores as a distinct roofline ceiling.
  - **MemoryWorkloadAnalysis** — three-way taxonomy: *Mem Busy* / *Max Bandwidth* /
    *Mem Pipes Busy*.
  - **Occupancy** (theoretical vs achieved), **SchedulerStats** (eligible warps),
    **WarpStateStats** (stall reasons), **ComputeWorkloadAnalysis**, **LaunchStats**.

### 2.2 LLM serving benchmarking: GenAI-Perf / Perf Analyzer / AIPerf
- **URLs:** https://github.com/triton-inference-server/perf_analyzer ,
  https://github.com/ai-dynamo/aiperf
- GenAI-Perf is being phased out in favor of **AIPerf**.
- Measures **TTFT, ITL, tok/s, req/s** with p75/p90/p99 percentiles; concurrency and
  request-rate sweeps (`analyze` subcommand); synthetic datasets; `moon_cake` payload
  format for KV-cache-reuse and speculative-decoding scenarios.

### 2.3 Deep Learning Performance guides (closest analogue to our methodology)
- **GPU background:** https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html
  — SM/L2/DRAM hierarchy, peak FLOPS derivation, memory/math/latency-bound classification.
- **Matrix multiplication:** https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html
  — GEMM FLOPs = 2MNK; arithmetic intensity = MNK/(MK+NK+MN); ops:byte thresholds
  (e.g. V100 FP16 tensor core = 138.9 FLOPS/B); GEMV is always memory-bound.

### 2.4 Libraries and harnesses
- **cuBLAS / cuBLASLt:** https://docs.nvidia.com/cuda/cublas/index.html — heuristic
  (not analytical) algorithm selection; Tensor Core 16-byte alignment gating (§2.1.11);
  Split-K for tall-skinny GEMMs (§2.1.10).
- **CUTLASS:** https://github.com/NVIDIA/cutlass — tile space mirrors our sweep space.
- **nvbench:** https://github.com/NVIDIA/nvbench — benchmarking harness.
- **Speculative decoding blog:** https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/
  — acceptance-rate × speedup math; EAGLE-3; TensorRT-Model-Optimizer.
- **Transformer Engine:** https://docs.nvidia.com/deeplearning/transformer-engine/ —
  FP8 / MXFP8 / NVFP4 reference.

### 2.5 NVIDIA Dynamo (inference orchestration layer)
- **URLs:** https://github.com/ai-dynamo/dynamo , https://docs.nvidia.com/dynamo/
- **What it is:** NVIDIA's open-source (Apache-2.0), datacenter-scale distributed
  inference serving framework — ~8.7k stars, very active (docs at v1.8.0). Built in
  Rust for performance with Python for extensibility.
- **Positioning:** Dynamo is the *orchestration layer above* inference engines — it
  does not replace vLLM, SGLang, or TensorRT-LLM; it turns them into a coordinated
  multi-node inference system.
- **Key features:**
  - **Disaggregated serving** — prefill and decode run on independently scaled
    worker pools (separate GPUs/nodes per phase).
  - **KV-aware intelligent routing** — routes requests to workers that already hold
    relevant KV-cache blocks, avoiding redundant prefill computation.
  - **Multi-tier KV caching** — KV blocks tiered across HBM / host DRAM / disk /
    remote stores.
  - **SLA-driven autoscaling** — scales replicas to meet latency SLOs at minimum TCO,
    with fast cold-starts for new replicas.
- **Scope:** LLM, reasoning, multimodal, and video-generation workloads; Kubernetes
  native; integrates vLLM / SGLang / TensorRT-LLM backends.
- **Relevance to us:** Dynamo is a *serving framework*, not a performance model — but
  its concepts map directly onto our serving-dynamics gap (§4.1 item 1): a
  disaggregated-serving cost model (separate prefill/decode throughput per pool),
  KV-cache tiering effects on TTFT, and SLA-aware capacity search are all things our
  analytical model could emulate. Its roadmap is public:
  https://github.com/ai-dynamo/dynamo/issues/14124.

### 2.6 AI Configurator (aiconfigurator) — offline LLM serving config optimizer
- **URLs:** https://github.com/ai-dynamo/aiconfigurator , paper:
  https://arxiv.org/abs/2601.06288 ("AIConfigurator: Lightning-Fast Configuration
  Optimization for Multi-Framework LLM Serving")
- **What it is:** NVIDIA's open-source (Apache-2.0, ~479★) *offline configuration
  search* tool for disaggregated LLM serving — "Offline optimization of your
  disaggregated Dynamo graph". Given a model, GPU type, and GPU count, it searches
  the deployment configuration space (prefill/decode worker counts, per-worker
  parallelism, batch sizes, replica counts) and emits ready-to-deploy config files
  for **Dynamo or llm-d**. Backends: TensorRT-LLM (default), vLLM, SGLang.
- **How it models performance:** not a pure analytical model — it ships *collected
  silicon performance data* (checked-in Parquet profiles per system, e.g.
  `h200_sxm`) and falls back to Speed-Of-Light + empirical estimates. Four database
  modes: `SILICON` (default, measured data only — the reproducible mode), `HYBRID`
  (silicon where available, else SOL+empirical), `EMPIRICAL`, and `SOL`
  (speed-of-light only; non-SILICON modes are research-grade).
- **Key features:**
  - **SLA-driven search** — constraints via `--ttft`, `--tpot`, or end-to-end
    `--request-latency`; returns the best config meeting the SLA.
  - **Procurement sizing** (`recommend` mode) — minimum GPU count to meet an SLA at
    a target request rate / concurrency.
  - **Agg vs disagg comparison + Pareto frontier** — tokens/s/GPU-cluster vs
    tokens/s/user, with xPyD replica math (total GPUs = replicas × GPUs/replica).
  - **Experiment sweeps** (`exp` mode, YAML-defined, incl. heterogeneous setups)
    and a `support` mode to verify model/hardware coverage.
- **Architecture:** two wheels — `aiconfigurator` (CLI/generator) plus
  `aiconfigurator-core` (SDK, model/system data, native **Rust/PyO3** extension).
  Python 3.11–3.13; PyPI wheels are **Linux x86-64 only** (no supported Windows
  install path).
- **Status caveat:** AIConfigurator is in a **maintenance-only transition to
  AISimulate** (https://github.com/ai-dynamo/aisimulate) — new features and model
  coverage are being developed there; AIC accepts only bug/security fixes.
- **Relevance to us:** this is the closest NVIDIA tool to *our* use case — it
  answers "what config is optimal for this model on this GPU fleet" using measured
  data + SOL. Two ideas are directly adoptable: (1) the **SOL+silicon hybrid
  estimation** (our model is pure-SOL; measured calibration points would raise its
  accuracy, cf. roadmap item 13), and (2) **SLA-driven config search** over
  disaggregated prefill/decode pools (pairs with roadmap item 10). Its
  agg-vs-disagg Pareto output is a good template for our LLM predictor's reporting.

### 2.7 Adoptable NVIDIA features (10)
1. SpeedOfLight % normalization (achieved vs peak, per kernel).
2. Per-precision roofline ceilings (FP32 / FP16 / FP8 / INT8 / NVFP4).
3. Three-way memory limiting taxonomy (Mem Busy / Max Bandwidth / Mem Pipes Busy).
4. AI vs ops:byte classification per GPU preset.
5. Occupancy-aware latency hiding.
6. LLM serving metrics suite (TTFT / ITL / percentiles / concurrency sweeps).
7. Prefix / KV-cache-aware workloads (moon_cake style).
8. Split-K in the tile sweep.
9. Tensor Core alignment gating (16-byte alignment rules).
10. Spec-dec speedup model tied to acceptance rate.

---

## 3. Academic literature

### 3.1 Roofline family
| Work | Citation | Relevance |
|---|---|---|
| Classic Roofline | Williams, Waterman, Patterson, *CACM* 2009, DOI 10.1145/1498765.1498785 | Foundation of our model |
| Hierarchical Roofline for DL | arXiv:2009.05257 (NERSC/LBNL 2020) | Tensor-core peaks + full memory hierarchy (regs/L1/L2/DRAM) rooflines — **highly relevant** |
| Time-Based Roofline | arXiv:2009.04598 | Adds overhead terms (launch overhead, tail effects) |
| oneDNN roofline | arXiv:2009.11224 | DL-library-specific roofline |
| CARM tool | arXiv:2605.29740 (IISWC 2024) | Automated roofline modeling |
| Roofline Model Toolkit | DOI 10.1007/978-3-319-17248_7 | Empirical roofline construction |
| Instruction Roofline for GPUs | DOI 10.1109/pmbs49563.2019.00007 | Per-instruction-type ceilings |
| Occupancy Roofline | DOI 10.1109/PDP.2016.120 | Occupancy as roofline dimension |
| HPC AI500 | arXiv:2007.00279 | AI-focused roofline variant |

### 3.2 Analytical GPU performance models
- **Hong & Kim, ISCA 2009** — DOI 10.1145/1555754.1555775. Contention/queuing-aware
  analytical GPU model (MSHRs, DRAM channels as queues; TLP/MLP). Canonical analytical model.
- **Volkov & Demmel, SC 2008** — "Benchmarking GPUs to tune dense linear algebra",
  DOI 10.1109/sc.2008.5214359. Occupancy vs ILP tradeoff, cache blocking — intellectual
  ancestor of our tile sweep.

### 3.3 DNN accelerator / tiling models
- **Timeloop** — ISPASS 2019, DOI 10.1109/ispass.2019.00042. Loop-nest/tiling enumeration
  over the memory hierarchy with per-level traffic accounting. ✅
- **MAESTRO** (ISPASS 2018), **ZigZag** (PPoPP 2022, GPU tiling + SMEM bank conflicts),
  **DNNWeaver** (PLDI 2020), **SCALE** (ASPLOS 2024) — ⚠ not API-verified; cited from
  background knowledge.
- **Interstellar** — arXiv:1809.04070. ✅

### 3.4 LLM inference modeling (most comparable to our tool)
- **LLM-Viewer / "LLM Inference Unveiled"** — arXiv:2402.16363 (Yuan et al. 2024):
  roofline framework applied to LLM techniques (quantization, MoE, early exit).
  **Most comparable published work to our tool.**
- **Vidur** — arXiv:2405.05465 (MLSys 2024): LLM inference simulator, <9% latency error.
- **Efficiently Scaling Transformer Inference** — arXiv:2211.05102 (Pope et al.):
  analytical prefill/decode cost model, batch-dependent arithmetic intensity.
- **Splitwise** — arXiv:2311.18677 (ISCA 2024): prompt vs token-generation phase
  characterization.
- **CAP principle survey** — arXiv:2405.11299. ✅
- **KV cache management survey** — arXiv:2607.02574. ✅
- "Mars" — could NOT be confirmed; dropped from this survey.

### 3.5 Adoptable academic features (12)
1. Per-level memory hierarchy ceilings (regs/L1/L2/DRAM rooflines).
2. Instruction/unit-specific ceilings.
3. Occupancy / latency-hiding term.
4. Contention / queueing model (Hong & Kim style).
5. Timeloop-style loop-nest cost formalization.
6. SMEM bank-conflict modeling.
7. Prefill/decode arithmetic-intensity split.
8. Batch-dependent KV-cache traffic.
9. MoE active-vs-total parameter modeling.
10. Quantization as arithmetic-intensity shift.
11. Spec-dec as batch expansion.
12. Overhead terms (launch overhead, tail effects).

---

## 4. Open-source simulators and tools

| Project | URL | Stars / License | Notes |
|---|---|---|---|
| Vidur | https://github.com/microsoft/vidur | 749★ MIT | Profiling + random-forest regression; TTFT/TPOT/E2E; capacity-per-dollar search; models serving dynamics (queuing, batching, scheduling) |
| LLM-Viewer | https://github.com/hahnyuan/LLM-Viewer | 694★ MIT | Purely analytical roofline per-layer; **closest philosophical match**; semi-dormant (last update Sep 2024) |
| infersize | https://github.com/Prajwal7-2002/infersize | 2★ | Analytical modeling + VRAM planning + spec-dec sizing + roofline; most direct feature analog but tiny/unvalidated |
| llmservingsim | https://github.com/casys-kaist/llmservingsim | 502★ MIT | Discrete-event sim on Astra-sim; disaggregated serving; very active |
| Astra-sim | https://github.com/astra-sim/astra-sim | 741★ | Training-scale networks / disaggregation |
| TVM (Ansor) | https://github.com/apache/tvm | — | Ansor auto-scheduler in `python/tvm/auto_scheduler/`; learned cost model + tile-schedule search |
| nersc-roofline | https://github.com/cyanguwa/nersc-roofline | — | Stale |
| carm-roofline | https://github.com/champ-hub/carm-roofline | — | Active |
| triton-kernels | https://github.com/bassrehab/triton-kernels | — | Kernel collection |
| DeepSpeed | https://github.com/deepspeedai/DeepSpeed | — | Not a cost-model tool |
| NVIDIA Dynamo | https://github.com/ai-dynamo/dynamo | 8.7k★ Apache-2.0 | Datacenter-scale inference *orchestration* (not a simulator): disaggregated prefill/decode, KV-aware routing, multi-tier KV cache, SLA autoscaling; Rust+Python over vLLM/SGLang/TensorRT-LLM (§2.5) |
| NVIDIA AI Configurator | https://github.com/ai-dynamo/aiconfigurator | 479★ Apache-2.0 | Offline config-space search for disaggregated LLM serving; measured silicon data + SOL/empirical perf models; emits Dynamo/llm-d configs; maintenance-only, transitioning to AISimulate (§2.6) |

**Not found:** Splitwise simulator, SimLLM, Google Ailment, standalone Ansor repo.

**Niche observation:** MoE offload performance modeling is an open niche — our tool's
MoE-offload feature has no strong open-source competitor.

### 4.1 Features we lack vs open source (8)
1. Serving-system dynamics (queuing, continuous batching, SLO capacity search).
2. Trace-driven workloads.
3. Validated accuracy vs real hardware.
4. Interconnect / multi-node modeling.
5. Learned/measured cost models for tile configs.
6. Cache-hierarchy awareness.
7. Per-layer / per-op graph breakdown.
8. Kernel-level quantization modeling.

---

## 5. Comparison summary

| Feature | Ours | NCU | LLM-Viewer | Vidur | llmservingsim | Timeloop |
|---|---|---|---|---|---|---|
| Analytical (no hardware needed) | ✅ | ❌ | ✅ | ❌ (profile-based) | ✅ | ✅ |
| Hypothetical GPU configs | ✅ | ❌ | ❌ | ❌ | partial | ✅ |
| Interactive GUI | ✅ | ✅ | ❌ | ✅ (web) | ❌ | ❌ |
| GEMM tile sweep | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| LLM decode/prefill tok/s | ✅ | ❌ | ✅ | ✅ | ✅ | ❌ |
| KV-cache limits | ✅ | ❌ | ✅ | ✅ | ✅ | ❌ |
| MoE offload | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ |
| Speculative decoding | ✅ | ❌ | partial | ❌ | ❌ | ❌ |
| Quantization presets | ✅ | ❌ | ✅ | ❌ | ❌ | ❌ |
| Serving dynamics (queuing/batching) | ❌ | ❌ | ❌ | ✅ | ✅ | ❌ |
| Multi-GPU / interconnect perf | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| Cache-hierarchy rooflines | ❌ | ✅ | ✅ | ❌ | ❌ | ✅ |
| Occupancy / latency hiding | ❌ | ✅ | ❌ | ❌ | partial | ❌ |
| Validated vs real HW | ❌ | n/a | ❌ | ✅ | ✅ | ❌ |

---

## 6. Improvement roadmap (prioritized)

### High value, low effort
1. **SpeedOfLight normalization** — show achieved % of peak per kernel/preset (NCU idea).
2. **Per-precision roofline ceilings** — separate FP32/FP16/FP8/INT8/NVFP4 ceilings on the
   roofline chart (hierarchical roofline, arXiv:2009.05257).
3. **Prefill/decode arithmetic-intensity split** — make the AI difference explicit in the
   LLM predictor (Pope et al., arXiv:2211.05102).
4. **Overhead terms** — kernel launch overhead and tail effects in the time-based roofline
   (arXiv:2009.04598).

### Medium value, medium effort
5. **Cache-hierarchy rooflines** — add L1/SMEM levels between L2 and DRAM.
6. **Occupancy term** — occupancy-aware latency hiding (Occupancy Roofline,
   DOI 10.1109/PDP.2016.120).
7. **Split-K in the GEMM sweep** — for tall-skinny matrices (cuBLAS §2.1.10).
8. **Tensor Core alignment gating** — 16-byte alignment rules in tile validation.
9. **Batch-dependent KV-cache traffic** — model KV traffic as a function of batch size.

### High value, high effort
10. **Serving dynamics** — queuing / continuous batching / SLO capacity search (Vidur,
    llmservingsim); model disaggregated prefill/decode pools and KV-cache tiering as
    Dynamo does in production (NVIDIA Dynamo, §2.5), and add SLA-driven config search
    over those pools as NVIDIA AI Configurator does (§2.6).
11. **Contention model** — Hong & Kim style queueing for MSHRs / DRAM channels.
12. **Multi-GPU / interconnect performance** — extend the block diagram beyond topology.
13. **Validation against real hardware** — measure a few GEMM/LLM points on real GPUs and
    report model error (target: Vidur's <9%).

---

## 7. Key takeaway

No existing tool combines **analytical prediction for hypothetical GPU configurations**,
**interactive GUI editing**, **GEMM tile sweeps**, and **LLM serving features (MoE offload,
spec-dec, quantization)** in one place. The closest published work is LLM-Viewer
(arXiv:2402.16363), and the closest simulator is Vidur — but neither supports editable
hardware block diagrams or GEMM tile search. Our differentiators are the editable block
diagram and the unified GEMM+LLM scope; our biggest gaps are serving dynamics,
cache-hierarchy fidelity, and validation against real hardware.