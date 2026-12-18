"""Generate the GPU_MODEL architecture document as a PDF.

Run:  python make_architecture_doc.py
Output: GPU_MODEL_Architecture.pdf (next to this script)
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table,
    TableStyle, PageBreak, KeepTogether,
)
from reportlab.graphics.shapes import Drawing, Rect, String, Line

OUT = "GPU_MODEL_Architecture.pdf"

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1x", parent=styles["Heading1"], fontSize=17, spaceAfter=8,
                    textColor=colors.HexColor("#1a3c6e"))
H2 = ParagraphStyle("H2x", parent=styles["Heading2"], fontSize=13, spaceBefore=12,
                    spaceAfter=5, textColor=colors.HexColor("#2a5aa0"))
BODY = ParagraphStyle("BODYx", parent=styles["BodyText"], fontSize=9.5, leading=13.5,
                      spaceAfter=6)
CODE = ParagraphStyle("CODEx", parent=styles["Code"], fontSize=8, leading=10.5,
                      backColor=colors.HexColor("#f4f4f4"), borderPadding=4,
                      spaceBefore=3, spaceAfter=8)
TITLE = ParagraphStyle("TITLEX", parent=styles["Title"], fontSize=24, leading=30,
                       textColor=colors.HexColor("#1a3c6e"))
SUB = ParagraphStyle("SUBx", parent=styles["Normal"], fontSize=12, alignment=TA_CENTER,
                     textColor=colors.HexColor("#555555"))

def P(text, style=BODY):
    return Paragraph(text, style)

def tbl(data, widths=None, header=True, fontsize=8.5):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3c6e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f8")]),
        ]
    t.setStyle(TableStyle(style))
    return t

# ---------------------------------------------------------------- diagrams

def module_diagram():
    """Layered module architecture diagram."""
    d = Drawing(480, 300)
    def box(x, y, w, h, title, sub, fill="#dce8f7", stroke="#2a5aa0"):
        d.add(Rect(x, y, w, h, fillColor=colors.HexColor(fill),
                   strokeColor=colors.HexColor(stroke), rx=6, ry=6))
        d.add(String(x + w / 2, y + h - 16, title, textAnchor="middle",
                     fontSize=9, fontName="Helvetica-Bold", fillColor=colors.HexColor("#1a3c6e")))
        d.add(String(x + w / 2, y + h - 30, sub, textAnchor="middle",
                     fontSize=7.5, fillColor=colors.HexColor("#444444")))
    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=colors.HexColor("#888888")))

    box(20, 230, 440, 50, "gpu_gui.py  (tkinter GUI)",
        "BlockDiagram | ParamEditor | ConnectionEditor | GEMM panel | LLM panel | matplotlib roofline")
    box(20, 150, 210, 50, "gpu_model.llm",
        "LLMConfig | MODEL_PRESETS | make_llm()")
    box(250, 150, 210, 50, "gpu_model.sweep",
        "sweep_tilings() | find_optimal()")
    box(20, 70, 130, 50, "hardware.py", "GPU | MemoryLevel")
    box(175, 70, 130, 50, "kernel.py", "TilingConfig | GEMMKernel")
    box(330, 70, 130, 50, "cost_model.py", "estimate_time() | roofline")
    arrow(125, 150, 85, 120)
    arrow(125, 150, 240, 120)
    arrow(355, 150, 395, 120)
    arrow(355, 150, 240, 120)
    arrow(125, 230, 125, 200)
    arrow(355, 230, 355, 200)
    d.add(String(240, 12, "gpu_model/__init__.py re-exports the public API",
                 textAnchor="middle", fontSize=7.5, fillColor=colors.HexColor("#666666")))
    return d

def hw_diagram():
    """GPU memory-hierarchy block diagram mirroring the GUI canvas."""
    d = Drawing(480, 240)
    def box(x, y, w, h, title, sub, fill):
        d.add(Rect(x, y, w, h, fillColor=colors.HexColor(fill),
                   strokeColor=colors.HexColor("#2a5aa0"), rx=8, ry=8))
        d.add(String(x + w / 2, y + h - 18, title, textAnchor="middle",
                     fontSize=10, fontName="Helvetica-Bold", fillColor=colors.HexColor("#1a3c6e")))
        d.add(String(x + w / 2, y + h - 34, sub, textAnchor="middle",
                     fontSize=7.5, fillColor=colors.HexColor("#333333")))
    box(20, 120, 220, 100, "SM x 82", "256 FP32 FLOPs/cycle/SM | L1 128 KB | 2048 threads",
        "#dce8f7")
    box(300, 150, 160, 60, "L2 Cache", "64 MB | 9.0 TB/s | 260 cyc", "#e2f0dc")
    box(300, 30, 160, 60, "DRAM (GDDR7)", "896 GB/s | 600 cyc", "#f7e3d4")
    d.add(Line(240, 170, 300, 180, strokeColor=colors.HexColor("#888888")))
    d.add(String(268, 186, "L1 BW 25.2 TB/s", textAnchor="middle", fontSize=7,
                 fillColor=colors.HexColor("#555555")))
    d.add(Line(380, 150, 380, 90, strokeColor=colors.HexColor("#888888")))
    d.add(String(415, 118, "896 GB/s", textAnchor="middle", fontSize=7,
                 fillColor=colors.HexColor("#555555")))
    d.add(String(240, 8, "Peak FP32 = 256 x 82 x 2.4 GHz = 50.4 TFLOPS",
                 textAnchor="middle", fontSize=7.5, fillColor=colors.HexColor("#666666")))
    return d

# ---------------------------------------------------------------- content

story = []

# Title page
story += [Spacer(1, 120), P("GPU Architecture Roofline Model", TITLE),
          P("Detailed Architectural Document", SUB), Spacer(1, 10),
          P("Analytical performance model for GEMM and LLM inference on selectable "
            "GPUs (RTX 5090 Laptop, Intel D270, Intel B70), with an interactive "
            "tkinter GUI.", SUB),
          Spacer(1, 300),
          P("Project: GPU_MODEL &nbsp;&nbsp;|&nbsp;&nbsp; Version 2.0", SUB),
          PageBreak()]

# 1. Overview
story.append(P("1. Overview and Goals", H1))
story.append(P(
    "GPU_MODEL is a pure-Python analytical (roofline-style) performance model for a "
    "modern GPU. It answers two questions without running any real kernel:"))
story.append(P(
    "<b>1. GEMM study:</b> for a matrix multiplication C[M,N] = A[M,K] @ B[K,N], which "
    "tiling configuration (block tile, per-thread tile, vectorization) is fastest, and "
    "what TFLOPS / efficiency will it achieve?<br/>"
    "<b>2. LLM inference study:</b> how fast will a transformer language model "
    "(dense or MoE) prefill a prompt and decode tokens on this GPU, at a given "
    "quantization and batch size?"))
story.append(P(
    "The model is deliberately <i>analytical</i>: every estimate is a closed-form "
    "expression over hardware parameters (FLOPs, bandwidths, latencies, capacities). "
    "This makes it fast to sweep thousands of configurations and easy to explore "
    "\u201cwhat-if\u201d hardware changes interactively in the GUI."))
story.append(P("Repository layout:", H2))
story.append(tbl([
    ["Path", "Role"],
    ["gpu_model/hardware.py", "GPU and MemoryLevel dataclasses; GPU_PRESETS "
     "(RTX 5090 Laptop, Intel D270, Intel B70); make_gpu() factory"],
    ["gpu_model/kernel.py", "TilingConfig + GEMMKernel: traffic and FLOP accounting"],
    ["gpu_model/cost_model.py", "Roofline time estimate with efficiency derating"],
    ["gpu_model/sweep.py", "Configuration-space sweep; find_optimal()"],
    ["gpu_model/llm.py", "LLMConfig, roofline prefill/decode model, MODEL_PRESETS"],
    ["gpu_model/__init__.py", "Public API re-exports"],
    ["gpu_gui.py", "Interactive tkinter GUI (block diagram, editors, study panels)"],
    ["study.py", "Command-line driver for batch GEMM studies"],
    ["make_architecture_doc.py", "This document's generator script"],
], widths=[62 * mm, 108 * mm]))
story.append(Spacer(1, 8))
story.append(P("Module architecture", H2))
story.append(module_diagram())

# 2. Hardware model
story.append(PageBreak())
story.append(P("2. Hardware Model (gpu_model/hardware.py)", H1))
story.append(P(
    "The <font face='Courier'>GPU</font> dataclass captures every parameter the cost "
    "model needs. Defaults target an <b>RTX 5090 Laptop (GB203)</b>; the "
    "<font face='Courier'>GPU_PRESETS</font> dictionary adds Intel D270 and Intel B70 "
    "profiles, and <font face='Courier'>make_gpu(name, **overrides)</font> builds any "
    "preset with field overrides. "
    "<font face='Courier'>MemoryLevel</font> describes each memory tier "
    "(capacity, bandwidth, latency in cycles). The diagram below shows the RTX 5090 "
    "Laptop defaults; the GUI redraws block titles and the stats strip for the "
    "selected preset."))
story.append(hw_diagram())
story.append(Spacer(1, 6))
story.append(tbl([
    ["Parameter", "Default value", "Notes"],
    ["name", "RTX 5090 Laptop (GB203)", "Label only"],
    ["clock_ghz", "2.40", "Boost clock"],
    ["num_sms", "82", "Streaming multiprocessors"],
    ["fp32_flops_per_cycle_per_sm", "256", "128 FP32 cores x 2 (FMA)"],
    ["peak_flops (derived)", "50.4 TFLOPS", "256 x 82 x 2.4 GHz"],
    ["l1_bytes / SM", "128 KB", "Shared/L1 unified"],
    ["l1_bandwidth", "128 B/cycle/SM = 25.2 TB/s", "Per-cycle x clock x SMs"],
    ["l1_latency_cycles", "33", ""],
    ["l2_bytes", "64 MB", "Shared on-chip"],
    ["l2_bandwidth_bytes_per_s", "9.0 TB/s", ""],
    ["l2_latency_cycles", "260", ""],
    ["dram_bandwidth_bytes_per_s", "896 GB/s", "GDDR7 28 Gbps x 256-bit / 8"],
    ["dram_latency_cycles", "600", ""],
    ["max_threads_per_sm", "2048", ""],
    ["max_registers_per_thread", "255", ""],
    ["warp_size", "32", ""],
    ["launch_overhead_s", "5 us", "Kernel launch cost"],
    ["memory_type", "GDDR7", "Label shown in GUI diagram / stats strip"],
], widths=[58 * mm, 52 * mm, 60 * mm]))
story.append(Spacer(1, 8))
story.append(P("GPU presets (GPU_PRESETS)", H2))
story.append(tbl([
    ["Parameter", "RTX 5090 Laptop", "Intel D270 (Crescent Island)", "Intel B70 (Battlemage)"],
    ["Architecture", "GB203", "Xe3P", "BMG-G31 (TSMC N5)"],
    ["Clock (GHz)", "2.40", "1.80", "2.80"],
    ["SMs / XMX cores", "82 SMs", "32 SMs", "32 SMs (256 XMX)"],
    ["FP32 flops/cyc/SM", "256", "512", "256"],
    ["Peak FP32 (derived)", "50.4 TFLOPS", "29.5 TFLOPS", "22.9 TFLOPS"],
    ["L1 / SM", "128 KB", "256 KB", "128 KB"],
    ["L2", "64 MB @ 9.0 TB/s", "32 MB @ 5.0 TB/s", "24 MB @ 4.0 TB/s"],
    ["Memory", "24 GB GDDR7 @ 896 GB/s", "160 GB LPDDR5X @ 1.5 TB/s", "32 GB GDDR6 @ 608 GB/s"],
    ["Launch overhead", "5 us", "8 us", "8 us"],
], widths=[42 * mm, 40 * mm, 44 * mm, 44 * mm]))
story.append(P(
    "Caveats: the D270's headline 1.3 PFLOPS is an <b>FP8 XMX</b> figure that the "
    "FP32 roofline does not capture; its 160 GB LPDDR5X is a published capacity with "
    "assumed bandwidth. The B70 profile follows published Battlemage specs "
    "(27.7 B transistors, 368 mm&sup2;, 4096 ALUs, 230 W, PCIe 5.0 x16, Q1 2026)."))

# 3. Kernel model
story.append(PageBreak())
story.append(P("3. GEMM Kernel Model (gpu_model/kernel.py)", H1))
story.append(P(
    "The kernel model represents a standard 3-level tiled SGEMM: a grid of "
    "ceil(M/BM) x ceil(N/BN) thread blocks, each computing a BM x BN block tile "
    "staged through L1/shared memory in BK-deep K steps, with each thread owning a "
    "TM x TN register tile and using vectorized (float4-style) loads."))
story.append(P("TilingConfig knobs:", H2))
story.append(tbl([
    ["Knob", "Default", "Meaning"],
    ["bm, bn", "128, 128", "Block tile rows / cols"],
    ["bk", "8", "K-step depth staged through shared memory"],
    ["tm, tn", "8, 8", "Per-thread register tile"],
    ["vector_width", "4", "Vectorized load width"],
    ["double_buffer", "True", "Overlap load with compute (2x shared memory)"],
], widths=[38 * mm, 30 * mm, 102 * mm]))
story.append(P(
    "Derived quantities: <font face='Courier'>threads_per_block = (BM/TM)(BN/TN)</font>; "
    "feasibility requires threads_per_block &le; max_threads_per_sm and tile bytes "
    "(BM&middot;BK + BK&middot;BN)&middot;4 (doubled if double-buffered) &le; L1 capacity."))
story.append(P("Traffic accounting:", H2))
story.append(tbl([
    ["Quantity", "Formula", "Rationale"],
    ["total_flops", "2&middot;M&middot;N&middot;K", "One FMA per MAC"],
    ["global_traffic_bytes", "4(MK + KN + MN)", "Read A, B once; write C once (FP32)"],
    ["l1_traffic_bytes", "4 &middot; blocks &middot; (BM&middot;K + K&middot;BN)",
     "Every block loads its A and B tiles through L1"],
    ["l2_traffic_bytes", "DRAM traffic if working set &le; L2, else DRAM &middot; (1 + 1/reuse)",
     "Partial row-panel reuse in L2, reuse capped at 8"],
], widths=[40 * mm, 62 * mm, 68 * mm]))

# 4. Cost model
story.append(PageBreak())
story.append(P("4. Roofline Cost Model (gpu_model/cost_model.py)", H1))
story.append(P(
    "The core estimate is <font face='Courier'>estimate_time(gpu, kernel, m, n, k)</font>. "
    "It follows the roofline principle: execution time is the <b>maximum</b> of compute "
    "and memory time, plus launch overhead:"))
story.append(P("T = max(T_compute, T_memory) + launch_overhead", CODE))
story.append(P("Compute time", H2))
story.append(P(
    "T_compute = 2MNK / F_eff, where the effective throughput applies four derating "
    "factors to peak FLOPS:"))
story.append(P("F_eff = peak &middot; tail &middot; occupancy &middot; sm_pressure &middot; parallel_eff", CODE))
story.append(tbl([
    ["Factor", "Formula", "Captures"],
    ["tail_efficiency", "(BM&middot;BN) / (ceil(M/BM)&middot;BM &middot; ceil(N/BN)&middot;BN)",
     "Padding waste when M, N are not multiples of the tile"],
    ["occupancy", "min(1, threads_per_block / max_threads_per_sm)",
     "Under-filled SMs"],
    ["sm_pressure", "min(1, 0.75&middot;L1 / tile_bytes)",
     "Shared-memory pressure limiting resident blocks"],
    ["parallel_eff", "grid saturation &times; wave quantization",
     "Fewer blocks than SM slots; partial last wave"],
], widths=[34 * mm, 74 * mm, 62 * mm]))
story.append(P("Memory time", H2))
story.append(P(
    "T_memory = max over the three tiers of (bytes / bandwidth), with L1 latency added "
    "when double buffering is off:"))
story.append(P(
    "T_memory = max( global/BW_dram, l2/BW_l2, l1/BW_l1 [+ l1_latency] )", CODE))
story.append(P(
    "Helper functions: <font face='Courier'>arithmetic_intensity(m,n,k) = 2mnk / "
    "4(mk+kn+mn)</font>, <font face='Courier'>roofline_bound(gpu, ai) = min(peak, "
    "BW_dram &middot; ai)</font>, <font face='Courier'>achieved_flops</font> and "
    "<font face='Courier'>efficiency</font> for reporting."))

# 5. Sweep
story.append(P("5. Configuration Sweep (gpu_model/sweep.py)", H1))
story.append(P(
    "<font face='Courier'>sweep_tilings()</font> evaluates every valid "
    "TilingConfig in the search space for one problem size and returns results sorted "
    "by time; <font face='Courier'>find_optimal()</font> returns the fastest. The "
    "default space:"))
story.append(P(
    "BM, BN &isin; {32, 64, 128, 256} &nbsp;&times;&nbsp; BK &isin; {4, 8, 16} "
    "&nbsp;&times;&nbsp; TM, TN &isin; {2, 4, 8, 16} with TM&middot;TN &le; 256 "
    "(register-pressure heuristic) &rarr; ~1,000 candidates, filtered by "
    "<font face='Courier'>is_valid()</font>.", BODY))
story.append(P(
    "Small tiles (BM/BN = 32) are included so small matrices can still fill all 82 SMs "
    "and avoid severe wave-quantization penalties. Each SweepResult carries the config, "
    "predicted time, achieved FLOPS and efficiency vs peak."))

# 6. LLM model
story.append(PageBreak())
story.append(P("6. LLM Inference Predictor (gpu_model/llm.py)", H1))
story.append(P(
    "<font face='Courier'>LLMConfig</font> describes a decoder-only transformer "
    "(dense or MoE, with optional hybrid linear-attention layers) and predicts "
    "prefill and decode performance with the same roofline methodology."))
story.append(P("Parameter counting", H2))
story.append(tbl([
    ["Component", "Formula"],
    ["Attention / layer", "h&sup2; + h&middot;kv_dim + h&middot;kv_dim + h&sup2; (Q, K, V, O projections)"],
    ["MLP / layer (dense)", "3 &middot; h &middot; intermediate"],
    ["MLP / layer (MoE)", "experts_per_layer &middot; 3 &middot; h &middot; expert_intermediate"],
    ["Embedding", "vocab &middot; h (tied head reuses it)"],
    ["Total weight params", "embed + attn + mlp + norms + head + extra_weight_params"],
    ["Active weight params", "dense: = total; MoE: activated experts (+ extra_weight_streamed)"],
    ["KV bytes / token", "2 &middot; full_attn_layers &middot; kv_dim &middot; kv_bytes"],
], widths=[46 * mm, 124 * mm]))
story.append(P(
    "The MoE distinction is critical: <font face='Courier'>extra_weight_params</font> "
    "(e.g. Qwen4's ~22B n-gram embedding + MTP weights) contribute to the "
    "<b>memory footprint</b> but are <b>not streamed per token</b> "
    "(<font face='Courier'>extra_weight_streamed</font> = 0), so decode speed depends "
    "only on <i>active</i> parameters."))
story.append(P("Prefill (compute-bound)", H2))
story.append(P(
    "FLOPs = (2 &middot; active_params &middot; t + 4 &middot; h &middot; t&sup2; &middot; "
    "full_attn_layers) &middot; batch &nbsp;&mdash;&nbsp; the quadratic term is "
    "attention over the prompt. Time = max(FLOPs / (peak &middot; prefill_mfu), "
    "bytes / BW) + per-layer overhead.", BODY))
story.append(P("Decode (memory-bound)", H2))
story.append(P(
    "Bytes per step = active_weight_bytes + kv_bytes_per_token &middot; ctx &middot; "
    "batch + linear_state_bytes. Time = max(bytes / (BW &middot; decode_bw_efficiency), "
    "compute check) + per-layer overhead. Decode is almost always bandwidth-bound, so "
    "tokens/s &asymp; BW &middot; efficiency / bytes_per_step."))
story.append(P("Model presets (MODEL_PRESETS)", H2))
story.append(tbl([
    ["Model", "Layers", "Hidden", "Heads Q/KV", "MLP / experts", "Total params"],
    ["Llama 3.2 1B", "16", "2048", "32 / 8", "8192 dense", "1.24 B"],
    ["Qwen3 0.6B", "28", "1024", "16 / 8", "3072 dense", "0.54 B"],
    ["Qwen3 1.7B", "28", "2048", "16 / 8", "6144 dense", "1.72 B"],
    ["Qwen3 4B", "36", "2560", "32 / 8", "9728 dense", "4.13 B"],
    ["Qwen4 35B-A3B (MoE)", "40", "2048", "16 / 2", "256+1 experts, 8 active, dim 512; 30 linear-attn layers",
     "55.27 B (2.06 B active)"],
], widths=[36 * mm, 14 * mm, 16 * mm, 20 * mm, 52 * mm, 32 * mm], fontsize=7.5))
story.append(P(
    "<font face='Courier'>make_llm(model, **overrides)</font> builds a config from a "
    "preset with any field overridden (prompt length, batch, quantization, etc.)."))
story.append(P("Quantization and NVFP4", H2))
story.append(P(
    "Weight width is <font face='Courier'>weight_bytes</font> (FP16 = 2.0, INT8 = 1.0, "
    "INT4 = 0.5, <b>NVFP4 = 0.5625</b> B/param &mdash; 4-bit mantissa plus per-block "
    "FP8 scales). KV-cache width is <font face='Courier'>kv_bytes</font>. The GUI "
    "exposes NVFP4 in its quantization Combobox, matching basalt-style NVFP4 "
    "deployment of Qwen4 35B-A3B."))
story.append(P("KV-cache limits", H2))
story.append(P(
    "<font face='Courier'>kv_limit_report(gpu)</font> splits the VRAM budget between "
    "weights (minus offloaded experts) and KV cache, then reports "
    "<font face='Courier'>kv_bytes_per_token</font> = 2 &middot; full_attn_layers "
    "&middot; kv_dim &middot; kv_bytes, the <b>maximum context</b> (budget / "
    "(kv_bytes_per_token &middot; batch)) and <b>maximum batch</b> at a given context "
    "(per-sequence cost = kv_bytes_per_token &middot; ctx + linear_state_bytes), plus "
    "weights_fit and the KV VRAM fraction. Linear-attention layers contribute a fixed "
    "<font face='Courier'>linear_state_bytes_per_layer</font> instead of growing KV."))
story.append(P("Basalt-style expert offload", H2))
story.append(P(
    "When weights do not fit in VRAM, <font face='Courier'>_apply_offload_policy</font> "
    "(invoked by make_llm) streams the excess <b>expert FFN bytes</b> over PCIe at "
    "<font face='Courier'>offload_bw_bytes_per_s</font> (default 50 GB/s). Only "
    "<i>activated</i> experts are streamed per token "
    "(<font face='Courier'>offloaded_expert_bytes_active</font>), so decode time adds "
    "the streamed bytes / offload bandwidth term. An explicit "
    "<font face='Courier'>offloaded_expert_bytes &gt; 0</font> short-circuits the "
    "policy. Example: Qwen4 35B-A3B at FP16 on the 24 GB laptop offloads 64.7 GB and "
    "decodes at ~11 tok/s; at NVFP4 only 9.1 GB is offloaded (~75 tok/s)."))
story.append(P("MTP speculative decoding", H2))
story.append(P(
    "<font face='Courier'>mtp_draft_tokens</font> (k), "
    "<font face='Courier'>mtp_accept_rate</font> (p) and "
    "<font face='Courier'>mtp_overhead_s</font> model multi-token prediction: expected "
    "tokens per verification step = 1 + &Sigma;<sub>i=1..k</sub> p<sup>i</sup> "
    "(prefix acceptance), and each step's wall time grows by the draft overhead. "
    "Qwen4 ships MTP weights; e.g. k = 3, p = 0.8 gives ~2.89&times; effective decode "
    "throughput on the laptop at NVFP4."))

# 7. GUI
story.append(PageBreak())
story.append(P("7. Interactive GUI (gpu_gui.py)", H1))
story.append(P(
    "A single-window tkinter application with three regions: an architecture block "
    "diagram (left), a GEMM study panel (top right), and an LLM inference panel "
    "(bottom right)."))
story.append(tbl([
    ["Component", "Responsibility"],
    ["BlockDiagram", "Canvas drawing of SM / L2 / DRAM blocks and the two interconnects; "
     "blocks and connections are clickable"],
    ["ParamEditor", "Modal editor for one block's GPU attributes (BLOCK_PARAMS / BLOCK_TITLES)"],
    ["ConnectionEditor", "Modal editor for the attributes feeding a connection "
     "(CONNECTION_INFO / CONNECTION_PARAMS), e.g. DRAM bandwidth"],
    ["GEMM study panel", "Matrix-size Text widget, results Treeview, embedded matplotlib "
     "roofline plot; auto-refreshes on edits via <<Modified>> binding"],
    ["LLM inference panel", "Model + quantization Comboboxes, prompt/output/batch entries, "
     "Predict button and result label; auto-refresh via StringVar traces"],
    ["GPU preset selector", "Readonly Combobox over GPU_PRESETS; switching rebuilds the "
     "GPU instance, redraws block titles and refreshes all results"],
    ["App.run_study", "Parses sizes, calls find_optimal() per size, updates table + plot"],
    ["App.run_llm_predict", "Calls make_llm() with quantization weight_bytes, then "
     "LLMConfig.predict(gpu)"],
], widths=[42 * mm, 128 * mm]))
story.append(P("Design notes:", H2))
story.append(P(
    "&bull; Every GUI edit mutates the shared <font face='Courier'>GPU</font> instance, "
    "so the next study run immediately reflects the change.<br/>"
    "&bull; Quantization presets: FP16 = 2.0 B/param, INT8 = 1.0, INT4 = 0.5, "
    "NVFP4 = 0.5625.<br/>"
    "&bull; Block titles are GPU-aware lambdas (BLOCK_TITLES): SM count, L2 size and "
    "memory type (GDDR7 / LPDDR5X / GDDR6) update when the GPU preset changes; the "
    "stats strip shows name, peak FP32, DRAM bandwidth + memory type, VRAM and the "
    "roofline ridge point.<br/>"
    "&bull; The roofline plot shows the DRAM/L2/L1 ceilings, the peak-FLOPS ceiling, and "
    "the achieved points for each matrix size."))

# 8. Results
story.append(P("8. Verified Results (RTX 5090 Laptop, FP16, 512 prompt / 128 output, batch 1)", H1))
story.append(tbl([
    ["Model", "Params", "Weights", "Prefill", "Decode", "End-to-end"],
    ["Llama 3.2 1B", "1.24 B", "2.47 GB", "9,916 tok/s", "284.9 tok/s", "~232 tok/s"],
    ["Qwen3 0.6B", "0.54 B", "1.07 GB", "22,172 tok/s", "603.3 tok/s", "~490 tok/s"],
    ["Qwen3 1.7B", "1.72 B", "3.43 GB", "7,073 tok/s", "201.7 tok/s", "~166 tok/s"],
    ["Qwen3 4B", "4.13 B", "8.25 GB", "2,982 tok/s", "85.3 tok/s", "~71 tok/s"],
    ["Qwen4 35B-A3B (FP16)*", "55.27 B (2.06 B active)", "110.5 GB", "6,045 tok/s",
     "11.0 tok/s", "~11 tok/s"],
    ["Qwen4 35B-A3B (INT4)", "55.27 B (2.06 B active)", "31.1 GB", "6,045 tok/s",
     "114.2 tok/s", "~112 tok/s"],
    ["Qwen4 35B-A3B (NVFP4)", "55.27 B (2.06 B active)", "31.1 GB", "6,045 tok/s",
     "75.0 tok/s", "~74 tok/s"],
], widths=[38 * mm, 32 * mm, 20 * mm, 24 * mm, 24 * mm, 22 * mm], fontsize=8))
story.append(P(
    "* Qwen4 at FP16 does not fit the laptop's 24 GB VRAM: the offload policy streams "
    "64.7 GB of expert weights over PCIe per token, which dominates decode time "
    "(~11 tok/s). INT4/NVFP4 shrink the footprint to ~31 GB (9.1 GB offloaded at "
    "NVFP4). With MTP (k = 3, p = 0.8) NVFP4 decode rises to ~216 tok/s effective.", BODY))
story.append(P("Other GPU presets (Qwen4 35B-A3B, NVFP4, same workload)", H2))
story.append(tbl([
    ["GPU", "Decode", "Prefill", "Offload", "Max context"],
    ["RTX 5090 Laptop (24 GB)", "75.0 tok/s", "6,045 tok/s", "9.1 GB", "47.3K"],
    ["Intel D270 (160 GB)", "923.3 tok/s", "3,540 tok/s", "0 GB", "6.2M"],
    ["Intel B70 (32 GB)", "253.8 tok/s", "2,754 tok/s", "1.1 GB", "47K"],
], widths=[46 * mm, 28 * mm, 28 * mm, 24 * mm, 26 * mm], fontsize=8))
story.append(P(
    "The D270's 160 GB LPDDR5X holds the whole model in VRAM (no offload); its lower "
    "FP32 roofline trades prefill throughput for capacity. The B70 fits weights with a "
    "small expert offload.", BODY))

# 9. Assumptions
story.append(P("9. Assumptions and Limitations", H1))
story.append(P(
    "&bull; <b>Analytical, not empirical:</b> no real kernel timing; derating factors "
    "(prefill MFU 0.50, decode bandwidth efficiency 0.80) are engineering estimates.<br/>"
    "&bull; <b>FP32 GEMM path:</b> traffic accounting assumes 4-byte elements; LLM path "
    "uses the configured quantization width.<br/>"
    "&bull; <b>L2 reuse model</b> is a coarse approximation (reuse factor capped at 8).<br/>"
    "&bull; <b>LLM model</b> ignores attention sparsity, KV-cache paging, and multimodal "
    "encoders; Qwen4's hybrid linear-attention layers are approximated by a fixed "
    "1 MiB/layer state. Speculative decoding is modeled only as MTP with a fixed "
    "acceptance rate (no tree drafting or per-position acceptance profiles).<br/>"
    "&bull; <b>VRAM capacity</b> is enforced through the offload policy: weights that "
    "exceed the budget are streamed over PCIe at a fixed 50 GB/s, and KV limits are "
    "reported against the remaining budget. Real paged-KV allocators and NVLink/"
    "unified-memory fabrics are not modeled."))
story.append(P("10. Usage", H1))
story.append(P("Interactive GUI:", H2))
story.append(P("python gpu_gui.py", CODE))
story.append(P("Command-line study:", H2))
story.append(P("python study.py", CODE))
story.append(P("Library:", H2))
story.append(P(
    "from gpu_model import GPU, find_optimal, make_llm<br/>"
    "gpu = GPU()<br/>"
    "best = find_optimal(gpu, 4096, 4096, 4096)<br/>"
    "llm = make_llm('Qwen4 35B-A3B')<br/>"
    "print(llm.predict(gpu))", CODE))

# ---------------------------------------------------------------- build

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawString(MARGIN, 10 * mm, "GPU_MODEL - Architectural Document")
    canvas.drawRightString(PAGE_W - MARGIN, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()

doc = BaseDocTemplate(
    OUT, pagesize=A4,
    leftMargin=MARGIN, rightMargin=MARGIN, topMargin=16 * mm, bottomMargin=16 * mm,
    title="GPU_MODEL Architectural Document", author="GPU_MODEL project",
)
frame = Frame(MARGIN, 16 * mm, PAGE_W - 2 * MARGIN, PAGE_H - 32 * mm, id="main")
doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=footer)])
doc.build(story)
print("Wrote", OUT)