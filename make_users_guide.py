"""Generate the GPU_MODEL user guide as a PDF.

Run:  python make_users_guide.py
Output: GPU_MODEL_User_Guide.pdf (next to this script)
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

OUT = "GPU_MODEL_User_Guide.pdf"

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

def layout_diagram():
    """Simplified sketch of the main window layout."""
    d = Drawing(480, 300)
    def box(x, y, w, h, title, fill="#dce8f7", stroke="#2a5aa0"):
        d.add(Rect(x, y, w, h, fillColor=colors.HexColor(fill),
                   strokeColor=colors.HexColor(stroke), rx=6, ry=6))
        d.add(String(x + w / 2, y + h / 2 - 3, title, textAnchor="middle",
                     fontSize=8.5, fontName="Helvetica-Bold",
                     fillColor=colors.HexColor("#1a3c6e")))
    # Left column
    box(15, 150, 220, 130, "GPU block diagram")
    box(15, 100, 220, 40, "LLM inference study", fill="#e8f5e9", stroke="#2e7d32")
    # Right column
    box(250, 235, 215, 45, "GEMM study controls", fill="#fff3e0", stroke="#e65100")
    box(250, 150, 215, 75, "Results table")
    box(250, 20, 215, 120, "Roofline plot", fill="#fce4ec", stroke="#ad1457")
    d.add(String(240, 290, "GPU Architecture Explorer - main window",
                 textAnchor="middle", fontSize=10, fontName="Helvetica-Bold",
                 fillColor=colors.HexColor("#333333")))
    return d

def dataflow_diagram():
    """How edits flow through the app."""
    d = Drawing(480, 120)
    def box(x, y, w, h, title, fill="#dce8f7"):
        d.add(Rect(x, y, w, h, fillColor=colors.HexColor(fill),
                   strokeColor=colors.HexColor("#2a5aa0"), rx=5, ry=5))
        d.add(String(x + w / 2, y + h / 2 - 3, title, textAnchor="middle",
                     fontSize=8, fontName="Helvetica-Bold",
                     fillColor=colors.HexColor("#1a3c6e")))
    def arrow(x1, y1, x2, y2, label):
        d.add(Line(x1, y1, x2, y2, strokeColor=colors.HexColor("#888888")))
        d.add(String((x1 + x2) / 2, y1 + 6, label, textAnchor="middle",
                     fontSize=7, fillColor=colors.HexColor("#555555")))
    box(10, 45, 110, 34, "Your edit", fill="#fff3e0")
    box(160, 45, 130, 34, "GPU / LLM config")
    box(330, 45, 140, 34, "Table + roofline + LLM", fill="#e8f5e9")
    arrow(120, 62, 160, 62, "auto")
    arrow(290, 62, 330, 62, "recompute")
    return d

# ---------------------------------------------------------------- content

def build_story():
    story = []

    # ---- Title page
    story.append(Spacer(1, 60))
    story.append(P("GPU Architecture Explorer", TITLE))
    story.append(P("User Guide", ParagraphStyle("t2", parent=TITLE, fontSize=18,
                                                textColor=colors.HexColor("#555555"))))
    story.append(Spacer(1, 10))
    story.append(P("LLM-GPU-Perf-Analysis  |  version 1.0", SUB))
    story.append(Spacer(1, 20))
    story.append(layout_diagram())
    story.append(Spacer(1, 20))
    story.append(P("An interactive tool for studying GEMM (matrix-multiply) performance "
                   "and LLM inference throughput across GPU architectures, with an editable "
                   "hardware block diagram, a roofline model, and an LLM inference predictor.",
                   SUB))
    story.append(PageBreak())

    # ---- 1. Introduction
    story.append(P("1. What this tool does", H1))
    story.append(P(
        "GPU Architecture Explorer is a desktop application (PySide6 / Qt) that lets you "
        "model a GPU as a three-level memory hierarchy - SM (compute), L2 cache, and DRAM - "
        "and then use that model to answer two questions:"))
    story.append(P("<b>1. GEMM study:</b> for a list of matrix sizes (M, N, K), what is the "
                   "best tile configuration, how long does the multiply take, and how close "
                   "to the hardware roofline does it get?", BODY))
    story.append(P("<b>2. LLM inference study:</b> how fast will a given model (dense or MoE) "
                   "run prefill and decode on the selected GPU, including quantization, "
                   "KV-cache limits, expert offload, and multi-token prediction (MTP)?", BODY))
    story.append(P(
        "Every parameter of the model - SM count, clock, cache sizes, bandwidths, latencies - "
        "is editable directly from the block diagram, so you can experiment with hypothetical "
        "hardware or tune the model to match a real device."))
    story.append(Spacer(1, 6))
    story.append(dataflow_diagram())
    story.append(Spacer(1, 8))

    story.append(P("2. Installation and launching", H1))
    story.append(P("Requirements: Python 3.10+ and two packages:"))
    story.append(P("pip install PySide6 numpy", CODE))
    story.append(P("Then start the GUI from the project folder:"))
    story.append(P("python gpu_gui.py", CODE))
    story.append(P("The window opens with the RTX 5090 Laptop preset loaded and a default "
                   "study already run, so results appear immediately."))

    story.append(P("3. The block diagram (left, top)", H1))
    story.append(P(
        "The diagram shows the GPU as three blocks connected by two links:"))
    story.append(tbl([
        ["Block / link", "What it models", "Key editable parameters"],
        ["SM (compute)", "Streaming multiprocessors: FLOPs per cycle, L1 cache, "
         "thread limits, kernel launch overhead",
         "num_sms, clock_ghz, fp32_flops_per_cycle_per_sm, l1_bytes, "
         "l1_bandwidth_bytes_per_cycle_per_sm, l1_latency_cycles, "
         "max_threads_per_sm, launch_overhead_s"],
        ["L2 cache", "Shared on-chip cache between SMs and DRAM",
         "l2_bytes, l2_bandwidth_bytes_per_s, l2_latency_cycles"],
        ["DRAM (VRAM)", "Off-chip memory: bandwidth and access latency",
         "dram_bandwidth_bytes_per_s, dram_latency_cycles"],
        ["L1 <-> L2 fabric", "The SM-to-L2 interconnect",
         "l1_bandwidth_bytes_per_cycle_per_sm, l1_latency_cycles, clock_ghz"],
        ["Memory bus", "The L2-to-DRAM bus",
         "dram_bandwidth_bytes_per_s, dram_latency_cycles"],
    ], widths=[70, 150, 260]))
    story.append(Spacer(1, 6))
    story.append(P("<b>To edit a block:</b> click its <b>Edit</b> button, change the values "
                   "(bytes per second, cycles, GHz, etc.), and press <b>Apply</b>. "
                   "<b>To edit a connection:</b> click the <b>Edit</b> button on the link label "
                   "between blocks. The stats strip under the diagram shows the derived "
                   "peak TFLOPS, DRAM bandwidth, VRAM size, and ridge point, and updates "
                   "immediately after Apply."))
    story.append(P("Invalid (non-numeric) input is rejected with a warning dialog; nothing "
                   "changes until a valid Apply."))

    story.append(P("4. GPU presets", H1))
    story.append(P("Use the <b>GPU</b> combo box (right column, top) to switch between "
                   "built-in presets. Switching a preset reloads every block parameter, "
                   "the window title, the diagram labels, and re-runs both studies:"))
    story.append(tbl([
        ["Preset", "Memory", "VRAM", "DRAM BW", "Notes"],
        ["RTX 5090 Laptop", "GDDR7", "24 GB", "896 GB/s",
         "82 SMs @ 2.40 GHz; the default"],
        ["Intel D270 (Crescent Island)", "LPDDR5X", "160 GB", "1.5 TB/s",
         "32 Xe cores @ 1.80 GHz; huge VRAM, modest compute"],
        ["Intel B70 (Battlemage)", "GDDR6", "32 GB", "608 GB/s",
         "32 Xe cores @ 2.80 GHz"],
    ], widths=[130, 60, 50, 70, 170]))
    story.append(Spacer(1, 6))
    story.append(P("Presets are a starting point - after switching you can still fine-tune "
                   "any parameter via the block editors."))

    story.append(P("5. GEMM study (right column)", H1))
    story.append(P("Enter matrix sizes as <b>M,N,K</b> - one per line (semicolons also work). "
                   "Six example sizes are pre-filled. The study re-runs automatically as you "
                   "type; <b>Run study</b> forces a manual re-run."))
    story.append(P("For each size the tool searches the tile-configuration space and reports:", BODY))
    story.append(tbl([
        ["Column", "Meaning"],
        ["Size", "The M x N x K problem"],
        ["Best config", "Winning tile / warp layout, e.g. tile 128x128, warp 64x32"],
        ["Time (ms)", "Predicted kernel time"],
        ["GFLOPS", "Achieved throughput"],
        ["Eff %", "Fraction of peak FLOPs achieved"],
    ], widths=[90, 390]))
    story.append(Spacer(1, 6))
    story.append(P("The <b>roofline plot</b> below the table shows the DRAM roofline "
                   "(bandwidth x arithmetic intensity), the peak-compute ceiling (dashed), "
                   "and one point per matrix size for the best tiled GEMM. Points below the "
                   "roof are memory-bound; points near the dashed line are compute-bound."))

    story.append(PageBreak())
    story.append(P("6. LLM inference study (left, bottom)", H1))
    story.append(P("The LLM panel predicts end-to-end inference performance for a model on "
                   "the currently selected GPU. Controls:"))
    story.append(tbl([
        ["Control", "Options / default", "Effect"],
        ["Model", "Llama 3.2 1B, Qwen3 0.6B / 1.7B / 4B, Qwen4 35B-A3B (MoE)",
         "Loads the preset's parameter count, architecture, and KV geometry"],
        ["Quantization", "FP16 (2 B/param), INT8 (1), INT4 (0.5), NVFP4 (0.5625)",
         "Weight bytes per parameter; NVFP4 includes the 4-bit block scale overhead"],
        ["Prompt tokens", "1 - 1,000,000 (default 512)", "Prefill length"],
        ["Output tokens", "1 - 1,000,000 (default 128)", "Decode length"],
        ["Batch", "1 - 4096 (default 1)", "Concurrent sequences sharing the decode step"],
        ["MTP draft tokens", "0 - 8 (default 0)",
         "Speculative-decoding draft length; 0 disables MTP"],
        ["Accept rate", "0 - 100% slider (default 80%)",
         "Fraction of draft tokens accepted by verification"],
    ], widths=[85, 175, 220]))
    story.append(Spacer(1, 6))
    story.append(P("All controls re-run the prediction automatically; <b>Predict</b> forces "
                   "a manual re-run. The result block reports:"))
    story.append(P(
        "- <b>Weights</b> line: parameter count and total weight footprint.<br/>"
        "- <b>Prefill</b>: time and tok/s for the prompt (compute-bound, uses peak FLOPs).<br/>"
        "- <b>Decode</b>: ms per token and tok/s (memory-bound, uses DRAM bandwidth).<br/>"
        "- <b>MTP</b>: expected accepted tokens per step and effective tok/s.<br/>"
        "- <b>Total / end-to-end</b>: full request time including prefill.<br/>"
        "- <b>Offload</b> (MoE only): GB of expert weights streamed from RAM at the "
        "configured offload bandwidth.<br/>"
        "- <b>KV cache</b>: active KV bytes, KiB per token, max context tokens and max "
        "batch that fit in the remaining VRAM."))
    story.append(Spacer(1, 4))
    story.append(P("<b>Warning markers:</b> a line prefixed with a warning triangle means "
                   "the KV cache exceeds the VRAM budget for the current context, or the "
                   "weights themselves do not fit in VRAM (in which case the tool reports "
                   "how much is offloaded and the resulting slowdown)."))

    story.append(P("7. Worked examples", H1))
    story.append(P("<b>Example A - Qwen4 35B-A3B on RTX 5090 Laptop with NVFP4:</b> "
                   "select GPU <i>RTX 5090 Laptop</i>, model <i>Qwen4 35B-A3B</i>, "
                   "quantization <i>NVFP4</i>. Weights are ~19.6 GB so they fit in 24 GB "
                   "VRAM; decode runs around 75 tok/s with ~47K tokens of KV context and "
                   "max batch ~22. Raising the MTP draft to 3 at 80% accept rate lifts "
                   "effective decode to roughly 216 tok/s."))
    story.append(P("<b>Example B - same model in FP16:</b> weights grow to ~110 GB. The "
                   "tool flags that the model does not fit, offloads ~65 GB of experts to "
                   "RAM, and decode collapses to ~11 tok/s - a quick way to see why "
                   "quantization matters."))
    story.append(P("<b>Example C - big-VRAM inference server:</b> switch GPU to "
                   "<i>Intel D270</i> (160 GB LPDDR5X). Qwen4 NVFP4 fits entirely on-device "
                   "with no offload and much higher prefill throughput despite lower peak "
                   "compute."))
    story.append(P("<b>Example D - GEMM tuning:</b> add a skinny size like "
                   "<i>4096,4096,64</i> to the size list. Low arithmetic intensity puts it "
                   "under the DRAM roofline; edit <i>dram_bandwidth_bytes_per_s</i> on the "
                   "DRAM block and watch the roofline and Eff % move."))

    story.append(P("8. Command line and library use", H1))
    story.append(P("The GUI is optional - everything is available from Python:"))
    story.append(P("# Batch GEMM sweep on the default GPU\npython study.py", CODE))
    story.append(P("# Library use\n"
                   "from gpu_model import make_gpu, make_llm\n\n"
                   "gpu = make_gpu(\"Intel D270 (Crescent Island)\")\n"
                   "llm = make_llm(\"Qwen4 35B-A3B\", vram_bytes=gpu.vram_bytes,\n"
                   "               weight_bytes=0.5625)   # NVFP4\n"
                   "r = llm.predict(gpu)\n"
                   "print(r[\"decode_tps\"], r[\"kv_limits\"])", CODE))
    story.append(P("Key result fields: <font face='Courier'>decode_tps, prefill_tps, "
                   "mtp_decode_tps, e2e_tps, memory_footprint_bytes, kv_limits</font> "
                   "(with <font face='Courier'>weights_fit, max_context_tokens, "
                   "max_batch_size, offloaded_expert_bytes</font>)."))

    story.append(P("9. Troubleshooting", H1))
    story.append(tbl([
        ["Symptom", "Fix"],
        ["ModuleNotFoundError: PySide6", "pip install PySide6 (QtCharts ships with it)"],
        ["Window is blank / tiny on HiDPI",
         "Qt auto-scales; if needed set QT_SCALE_FACTOR=1.25 or similar"],
        ["\"Invalid sizes\" warning",
         "Each line must be exactly three comma-separated integers (M,N,K)"],
        ["\"Invalid value\" on Apply",
         "Block editors accept plain numbers only - no units, commas, or suffixes "
         "(enter 8.96e11, not 896 GB/s)"],
        ["LLM result shows a warning triangle",
         "The model or KV cache exceeds the VRAM budget; reduce context/batch, "
         "quantize harder, or pick a larger-VRAM GPU preset"],
        ["Numbers differ from your real GPU",
         "Presets are analytical models; edit block parameters to calibrate "
         "against measured benchmarks"],
    ], widths=[150, 330]))
    story.append(Spacer(1, 10))
    story.append(P("For the mathematical cost model behind these predictions, see "
                   "GPU_MODEL_Architecture.pdf in the same folder.", SUB))

    return story

def main():
    doc = BaseDocTemplate(
        OUT, pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=MARGIN,
        title="GPU Architecture Explorer - User Guide",
        author="LLM-GPU-Perf-Analysis",
    )
    frame = Frame(MARGIN, MARGIN, PAGE_W - 2 * MARGIN, PAGE_H - 2 * MARGIN, id="main")

    def footer(canvas, _doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#888888"))
        canvas.drawString(MARGIN, 10 * mm, "GPU Architecture Explorer - User Guide")
        canvas.drawRightString(PAGE_W - MARGIN, 10 * mm, f"page {canvas.getPageNumber()}")
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=footer)])
    doc.build(build_story())
    print(f"wrote {OUT}")

if __name__ == "__main__":
    main()