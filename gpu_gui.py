"""Interactive GUI for the GPU GEMM cost model.

Shows a GPU architecture block diagram (SMs, L2, DRAM, interconnect) where
each block's parameters can be edited, and connections between blocks carry
bandwidth/latency values. Editing a parameter and re-running the study
re-evaluates the cost model with the new GPU.

Usage:
    python gpu_gui.py
"""

import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from gpu_model import GPU, GPU_PRESETS, make_gpu, find_optimal, arithmetic_intensity, LLMConfig, MODEL_PRESETS, make_llm

# ----------------------------------------------------------------------------
# Block diagram layout (canvas coordinates)
# ----------------------------------------------------------------------------

CANVAS_W, CANVAS_H = 980, 620

# Each block: (x, y, w, h, title, subtitle)
SM_X, SM_Y, SM_W, SM_H = 40, 40, 420, 300
L2_X, L2_Y, L2_W, L2_H = 560, 60, 380, 110
DRAM_X, DRAM_Y, DRAM_W, DRAM_H = 560, 420, 380, 110

# Connections: (from_block, to_block, label_key)
# label_key selects which GPU attribute feeds the connection label.
CONNECTIONS = [
    ("SM", "L2", "l1_bw"),      # L1 <-> L2 path
    ("L2", "DRAM", "dram_bw"),  # L2 <-> DRAM path
]


def fmt_bytes(b):
    if b >= 1e9:
        return f"{b/1e9:.2f} GB"
    if b >= 1e6:
        return f"{b/1e6:.1f} MB"
    if b >= 1e3:
        return f"{b/1e3:.1f} KB"
    return f"{b:.0f} B"


def fmt_bw(b_per_s):
    if b_per_s >= 1e12:
        return f"{b_per_s/1e12:.2f} TB/s"
    if b_per_s >= 1e9:
        return f"{b_per_s/1e9:.1f} GB/s"
    return f"{b_per_s/1e6:.0f} MB/s"


# ----------------------------------------------------------------------------
# Parameter definitions per block. Each entry: (attr, label, unit_hint)
# ----------------------------------------------------------------------------

BLOCK_PARAMS = {
    "SM": [
        ("num_sms", "Number of SMs", ""),
        ("clock_ghz", "Clock (GHz)", ""),
        ("fp32_flops_per_cycle_per_sm", "FP32 FLOPs/cycle/SM", ""),
        ("l1_bytes", "L1/Shared per SM", "bytes"),
        ("l1_bandwidth_bytes_per_cycle_per_sm", "L1 BW (B/cycle/SM)", ""),
        ("l1_latency_cycles", "L1 latency (cycles)", ""),
        ("max_threads_per_sm", "Max threads/SM", ""),
        ("launch_overhead_s", "Launch overhead (s)", "e.g. 5e-6"),
    ],
    "L2": [
        ("l2_bytes", "L2 capacity", "bytes"),
        ("l2_bandwidth_bytes_per_s", "L2 bandwidth (B/s)", ""),
        ("l2_latency_cycles", "L2 latency (cycles)", ""),
    ],
    "DRAM": [
        ("dram_bandwidth_bytes_per_s", "DRAM bandwidth (B/s)", ""),
        ("dram_latency_cycles", "DRAM latency (cycles)", ""),
    ],
}

# Block titles are derived from the active GPU so the diagram updates when
# the preset changes. Each entry: (title_fn(gpu), subtitle_fn(gpu)).
BLOCK_TITLES = {
    "SM": (lambda g: f"Compute Engines ({g.num_sms} SMs)",
           lambda g: f"{g.name} — compute + L1"),
    "L2": (lambda g: f"L2 Cache ({fmt_bytes(g.l2_bytes)})",
           lambda g: "shared on-chip"),
    "DRAM": (lambda g: f"DRAM / {g.memory_type}",
             lambda g: f"{fmt_bw(g.dram_bandwidth_bytes_per_s)} off-chip"),
}

# Connection label sources: attr on GPU, formatter
CONNECTION_LABELS = {
    "l1_bw": lambda g: fmt_bw(g.l1_bandwidth),
    "dram_bw": lambda g: fmt_bw(g.dram_bandwidth_bytes_per_s),
}

# Connection metadata: (from_block, to_block, label_key, title, description).
# Clicking a connection opens an editor for the GPU attributes that feed it.
CONNECTION_INFO = {
    "sm_l2": ("SM", "L2", "l1_bw", "L1 ↔ L2 fabric",
              "On-chip path between SMs and L2 cache"),
    "l2_dram": ("L2", "DRAM", "dram_bw", "Memory bus",
                "Off-chip path between L2 cache and DRAM"),
}

# GPU attributes editable from each connection's editor.
CONNECTION_PARAMS = {
    "sm_l2": [
        ("l1_bandwidth_bytes_per_cycle_per_sm", "L1 BW (B/cycle/SM)", ""),
        ("l1_latency_cycles", "L1 latency (cycles)", ""),
        ("clock_ghz", "Clock (GHz)", ""),
    ],
    "l2_dram": [
        ("dram_bandwidth_bytes_per_s", "DRAM bandwidth (B/s)", ""),
        ("dram_latency_cycles", "DRAM latency (cycles)", ""),
    ],
}


class BlockDiagram(tk.Canvas):
    """GPU architecture block diagram with editable blocks and connections."""

    def __init__(self, master, app):
        super().__init__(master, width=CANVAS_W, height=CANVAS_H,
                         bg="#1e1e2e", highlightthickness=0)
        self.app = app
        self.gpu = app.gpu
        self._scale = 1.0
        self.bind("<Configure>", lambda e: self.redraw())
        self.redraw()

    def redraw(self):
        # Scale the fixed 980x620 layout to whatever space the column gives
        # us, so the rightmost block (DRAM) is never clipped.
        w = self.winfo_width()
        h = self.winfo_height()
        if w > 10 and h > 10:
            self._scale = min(w / CANVAS_W, h / CANVAS_H)
        else:
            self._scale = 1.0
        self._redraw()

    def _redraw(self):
        self.delete("all")
        g = self.gpu

        # --- Connections first (under blocks) ---
        # SM <-> L2 : horizontal from SM right edge to L2 left edge
        x1, y1 = self._anchor("SM", "right")
        x2, y2 = self._anchor("L2", "left")
        self._draw_link(x1, y1, x2, y2, CONNECTION_LABELS["l1_bw"](g),
                        "L1 <-> L2 fabric", "sm_l2")
        # L2 <-> DRAM : vertical
        x1, y1 = self._anchor("L2", "bottom")
        x2, y2 = self._anchor("DRAM", "top")
        self._draw_link(x1, y1, x2, y2, CONNECTION_LABELS["dram_bw"](g),
                        "memory bus", "l2_dram")

        # --- Blocks ---
        self._draw_block("SM", "#2d2d44", "#89b4fa")
        self._draw_block("L2", "#2d2d44", "#a6e3a1")
        self._draw_block("DRAM", "#2d2d44", "#f38ba8")

        # Derived stats strip
        ridge = g.peak_flops / g.dram_bandwidth_bytes_per_s
        stats1 = (f"{g.name}   |   "
                  f"Peak FP32: {g.peak_flops/1e12:.2f} TFLOPS   |   "
                  f"DRAM: {fmt_bw(g.dram_bandwidth_bytes_per_s)} {g.memory_type}")
        stats2 = (f"VRAM: {fmt_bytes(g.vram_bytes)}   |   "
                  f"Ridge point: AI = {ridge:.1f} FLOPs/byte")
        self.create_text(CANVAS_W / 2, CANVAS_H - 36, text=stats1,
                         fill="#cdd6f4", font=("Consolas", 11))
        self.create_text(CANVAS_W / 2, CANVAS_H - 16, text=stats2,
                         fill="#cdd6f4", font=("Consolas", 11))

        # Scale the whole drawing to fit the actual canvas size.
        s = self._scale
        if s != 1.0:
            self.scale("all", 0, 0, s, s)

    def set_gpu(self, gpu):
        self.gpu = gpu
        self.redraw()

    def _block_rect(self, key):
        if key == "SM":
            return SM_X, SM_Y, SM_W, SM_H
        if key == "L2":
            return L2_X, L2_Y, L2_W, L2_H
        return DRAM_X, DRAM_Y, DRAM_W, DRAM_H

    def _anchor(self, key, side):
        x, y, w, h = self._block_rect(key)
        cx, cy = x + w / 2, y + h / 2
        if side == "right":
            return x + w, cy
        if side == "left":
            return x, cy
        if side == "top":
            return cx, y
        return cx, y + h

    def _draw_link(self, x1, y1, x2, y2, bw_label, sub_label, key):
        tag = f"conn_{key}"
        self.create_line(x1, y1, x2, y2, fill="#f9e2af", width=4,
                         arrow=tk.LAST, tags=(tag,))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        self.create_rectangle(mx - 70, my - 26, mx + 70, my + 26,
                              fill="#313244", outline="#f9e2af", dash=(4, 2),
                              tags=(tag,))
        self.create_text(mx, my - 10, text=bw_label, fill="#f9e2af",
                         font=("Consolas", 11, "bold"), tags=(tag,))
        self.create_text(mx, my + 10, text=sub_label, fill="#bac2de",
                         font=("Segoe UI", 8), tags=(tag,))
        self.tag_bind(tag, "<Button-1>",
                      lambda e, k=key: self.app.open_editor(k))

    def _draw_block(self, key, fill, accent):
        x, y, w, h = self._block_rect(key)
        title_fn, subtitle_fn = BLOCK_TITLES[key]
        title, subtitle = title_fn(self.gpu), subtitle_fn(self.gpu)
        self.create_rectangle(x, y, x + w, y + h, fill=fill,
                              outline=accent, width=2)
        self.create_text(x + w / 2, y + 18, text=title, fill=accent,
                         font=("Segoe UI", 12, "bold"))
        self.create_text(x + w / 2, y + 36, text=subtitle, fill="#bac2de",
                         font=("Segoe UI", 9, "italic"))

        # Parameter summary lines (clickable)
        g = self.gpu
        lines = []
        for attr, label, _hint in BLOCK_PARAMS[key]:
            val = getattr(g, attr)
            if attr.endswith("_bytes") or attr == "l1_bytes":
                shown = fmt_bytes(val)
            elif "bandwidth" in attr and "cycle" not in attr:
                shown = fmt_bw(val)
            elif attr == "l1_bandwidth_bytes_per_cycle_per_sm":
                shown = f"{val:.0f} B/cyc/SM"
            elif attr == "launch_overhead_s":
                shown = f"{val*1e6:.1f} µs"
            else:
                shown = f"{val:g}"
            lines.append(f"{label}: {shown}")

        y0 = y + 56
        for i, line in enumerate(lines):
            self.create_text(x + 14, y0 + i * 20, text="• " + line,
                             anchor="w", fill="#cdd6f4",
                             font=("Consolas", 9))

        # Edit button (clickable). Tag must be unique per block, otherwise a
        # single tag_bind would fire the last-registered block's handler.
        tag = f"editbtn_{key}"
        bx, by = x + w - 64, y + h - 30
        self.create_rectangle(bx, by, bx + 54, by + 22, fill=accent,
                              outline="", tags=(tag,))
        self.create_text(bx + 27, by + 11, text="Edit", fill="#1e1e2e",
                         font=("Segoe UI", 9, "bold"), tags=(tag,))
        self.tag_bind(tag, "<Button-1>",
                      lambda e, k=key: self.app.open_editor(k))


class ParamEditor(tk.Toplevel):
    """Modal editor for one block's parameters."""

    def __init__(self, master, app, block_key):
        super().__init__(master)
        self.app = app
        self.block_key = block_key
        self.title(f"Edit — {BLOCK_TITLES[block_key][0](app.gpu)}")
        self.resizable(False, False)
        self.transient(master)

        frame = ttk.Frame(self, padding=12)
        frame.pack(fill="both", expand=True)

        self.entries = {}
        gpu = app.gpu
        for row, (attr, label, hint) in enumerate(BLOCK_PARAMS[block_key]):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w",
                                              pady=4, padx=(0, 8))
            var = tk.StringVar(value=str(getattr(gpu, attr)))
            ent = ttk.Entry(frame, textvariable=var, width=24)
            ent.grid(row=row, column=1, pady=4)
            if hint:
                ttk.Label(frame, text=hint, foreground="gray").grid(
                    row=row, column=2, sticky="w", padx=(8, 0))
            self.entries[attr] = var

        btns = ttk.Frame(frame)
        btns.grid(row=len(BLOCK_PARAMS[block_key]), column=0, columnspan=3,
                  pady=(12, 0), sticky="e")
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(
            side="right", padx=(8, 0))
        ttk.Button(btns, text="Apply", command=self._apply).pack(side="right")

        self.bind("<Return>", lambda e: self._apply())
        self.bind("<Escape>", lambda e: self.destroy())

    def _apply(self):
        gpu = self.app.gpu
        try:
            for attr, var in self.entries.items():
                val = float(var.get())
                if attr in ("num_sms", "max_threads_per_sm"):
                    val = int(val)
                setattr(gpu, attr, val)
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc), parent=self)
            return
        self.app.on_gpu_changed()
        self.destroy()


class ConnectionEditor(tk.Toplevel):
    """Modal editor for the parameters that feed a connection link."""

    def __init__(self, master, app, conn_key):
        super().__init__(master)
        self.app = app
        self.conn_key = conn_key
        title, desc = CONNECTION_INFO[conn_key][3], CONNECTION_INFO[conn_key][4]
        self.title(f"Edit — {title}")
        self.resizable(False, False)
        self.transient(master)

        frame = ttk.Frame(self, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text=desc, foreground="gray").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))

        self.entries = {}
        gpu = app.gpu
        for row, (attr, label, hint) in enumerate(CONNECTION_PARAMS[conn_key], start=1):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w",
                                              pady=4, padx=(0, 8))
            var = tk.StringVar(value=str(getattr(gpu, attr)))
            ent = ttk.Entry(frame, textvariable=var, width=24)
            ent.grid(row=row, column=1, pady=4)
            if hint:
                ttk.Label(frame, text=hint, foreground="gray").grid(
                    row=row, column=2, sticky="w", padx=(8, 0))
            self.entries[attr] = var

        btns = ttk.Frame(frame)
        btns.grid(row=len(CONNECTION_PARAMS[conn_key]) + 1, column=0,
                  columnspan=3, pady=(12, 0), sticky="e")
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(
            side="right", padx=(8, 0))
        ttk.Button(btns, text="Apply", command=self._apply).pack(side="right")

        self.bind("<Return>", lambda e: self._apply())
        self.bind("<Escape>", lambda e: self.destroy())

    def _apply(self):
        gpu = self.app.gpu
        try:
            for attr, var in self.entries.items():
                val = float(var.get())
                if attr in ("num_sms", "max_threads_per_sm"):
                    val = int(val)
                setattr(gpu, attr, val)
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc), parent=self)
            return
        self.app.on_gpu_changed()
        self.destroy()


class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.geometry("1500x900")
        self.root.minsize(1200, 760)
        self.gpu = GPU()
        self.root.title(f"GPU Architecture Explorer — GEMM Cost Model ({self.gpu.name})")

        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)
        # Two resizable columns: diagram on the left, study panels on the right.
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        # Left: block diagram (top) + LLM inference study (bottom), so the
        # space below the diagram is used and the LLM results stay visible.
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew")
        left.rowconfigure(0, weight=1)
        left.rowconfigure(1, weight=0)
        left.columnconfigure(0, weight=1)
        self.diagram = BlockDiagram(left, self)
        self.diagram.grid(row=0, column=0, sticky="nsew")

        # Right: study controls + results
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        right.rowconfigure(1, weight=1)
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)

        ctrl = ttk.LabelFrame(right, text="GEMM study", padding=8)
        ctrl.grid(row=0, column=0, sticky="ew")

        # GPU preset selector
        gpu_row = ttk.Frame(ctrl)
        gpu_row.pack(fill="x", pady=(0, 4))
        ttk.Label(gpu_row, text="GPU:").pack(side="left")
        self.gpu_name = tk.StringVar(value=self.gpu.name)
        self.gpu_combo = ttk.Combobox(gpu_row, textvariable=self.gpu_name,
                                      values=list(GPU_PRESETS), state="readonly", width=32)
        self.gpu_combo.pack(side="left", padx=6)
        self.gpu_combo.bind("<<ComboboxSelected>>", self._on_gpu_preset)

        ttk.Label(ctrl, text="Matrix sizes (M,N,K per line, e.g. 1024,1024,1024):").pack(anchor="w")
        self.sizes_text = tk.Text(ctrl, height=7, width=34, font=("Consolas", 9))
        self.sizes_text.pack(fill="x", pady=4)
        # Re-run automatically when the size list is edited, so the button
        # is only needed for manual re-runs (e.g. after a transient error).
        self.sizes_text.bind("<<Modified>>", self._on_sizes_modified)
        for s in [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024),
                  (2048, 2048, 2048), (4096, 4096, 4096), (4096, 4096, 64)]:
            self.sizes_text.insert("end", f"{s[0]},{s[1]},{s[2]}\n")

        ttk.Button(ctrl, text="Run study", command=self.run_study).pack(anchor="e", pady=4)

        # Results table
        cols = ("size", "config", "time_ms", "gflops", "eff")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=10)
        for col, text, width in [
            ("size", "Size", 110), ("config", "Best config", 300),
            ("time_ms", "Time (ms)", 90), ("gflops", "GFLOPS", 90),
            ("eff", "Eff %", 70),
        ]:
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="w")
        self.tree.grid(row=1, column=0, sticky="nsew", pady=(8, 0))

        # Plot
        self.fig = Figure(figsize=(7, 4.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().grid(row=2, column=0, sticky="nsew", pady=(8, 0))

        # LLM inference study (bottom of the left column, under the diagram)
        self._build_llm_panel(left)

        self.run_study()
        self.run_llm_predict()

    # ------------------------------------------------------------------
    # LLM inference predictor
    # ------------------------------------------------------------------

    QUANT_BYTES = {"FP16": 2.0, "INT8": 1.0, "INT4": 0.5, "NVFP4": 0.5625}

    def _build_llm_panel(self, parent):
        panel = ttk.LabelFrame(parent, text="LLM inference study", padding=8)
        panel.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        row1 = ttk.Frame(panel)
        row1.pack(fill="x")
        ttk.Label(row1, text="Model:").pack(side="left")
        self.llm_model = tk.StringVar(value="Llama 3.2 1B")
        ttk.Combobox(row1, textvariable=self.llm_model, width=14, state="readonly",
                     values=list(MODEL_PRESETS)).pack(side="left", padx=(4, 12))
        ttk.Label(row1, text="Quantization:").pack(side="left")
        self.llm_quant = tk.StringVar(value="FP16")
        ttk.Combobox(row1, textvariable=self.llm_quant, width=8, state="readonly",
                     values=list(self.QUANT_BYTES)).pack(side="left", padx=(4, 12))
        ttk.Label(row1, text="Prompt tokens:").pack(side="left")
        self.llm_prompt = tk.StringVar(value="512")
        ttk.Entry(row1, textvariable=self.llm_prompt, width=8).pack(side="left", padx=(4, 12))
        ttk.Label(row1, text="Output tokens:").pack(side="left")
        self.llm_output = tk.StringVar(value="128")
        ttk.Entry(row1, textvariable=self.llm_output, width=8).pack(side="left", padx=(4, 12))
        ttk.Label(row1, text="Batch:").pack(side="left")
        self.llm_batch = tk.StringVar(value="1")
        ttk.Entry(row1, textvariable=self.llm_batch, width=5).pack(side="left", padx=(4, 12))
        ttk.Button(row1, text="Predict", command=self.run_llm_predict).pack(side="right")

        # Row 2: MTP (multi-token prediction / speculative decoding)
        row2 = ttk.Frame(panel)
        row2.pack(fill="x", pady=(6, 0))
        ttk.Label(row2, text="MTP draft tokens:").pack(side="left")
        self.llm_mtp_draft = tk.IntVar(value=0)
        ttk.Spinbox(row2, from_=0, to=8, width=4, textvariable=self.llm_mtp_draft,
                    command=self.run_llm_predict).pack(side="left", padx=(4, 12))
        ttk.Label(row2, text="Accept rate:").pack(side="left")
        self.llm_mtp_accept = tk.DoubleVar(value=0.8)
        ttk.Scale(row2, from_=0.0, to=1.0, orient="horizontal", length=180,
                  variable=self.llm_mtp_accept,
                  command=lambda v: self.llm_mtp_accept.set(float(v))).pack(
            side="left", padx=(4, 4))
        self.llm_mtp_pct = ttk.Label(row2, text="80%", width=5)
        self.llm_mtp_pct.pack(side="left")

        self.llm_result = ttk.Label(panel, text="", font=("Consolas", 9),
                                    justify="left", foreground="#005000",
                                    wraplength=640)
        self.llm_result.pack(anchor="w", pady=(6, 0))

        # Auto-refresh on input edits, consistent with the GEMM study.
        for var in (self.llm_model, self.llm_quant, self.llm_prompt, self.llm_output, self.llm_batch):
            var.trace_add("write", lambda *_: self.run_llm_predict())
        self.llm_mtp_draft.trace_add("write", lambda *_: self.run_llm_predict())
        self.llm_mtp_accept.trace_add("write", lambda *_: self._on_mtp_slider())

    def _on_mtp_slider(self):
        self.llm_mtp_pct.config(text=f"{self.llm_mtp_accept.get()*100:.0f}%")
        self.run_llm_predict()

    def run_llm_predict(self):
        try:
            prompt = int(self.llm_prompt.get())
            output = int(self.llm_output.get())
            batch = int(self.llm_batch.get())
            draft = int(self.llm_mtp_draft.get())
            if prompt < 1 or output < 1 or batch < 1 or draft < 0:
                raise ValueError
        except (ValueError, tk.TclError):
            return  # ignore transient/invalid input while typing
        llm = make_llm(
            self.llm_model.get(),
            vram_bytes=self.gpu.vram_bytes,
            weight_bytes=self.QUANT_BYTES[self.llm_quant.get()],
            prompt_tokens=prompt,
            generated_tokens=output,
            batch_size=batch,
            mtp_draft_tokens=draft,
            mtp_accept_rate=self.llm_mtp_accept.get(),
        )
        r = llm.predict(self.gpu)
        kv = r["kv_limits"]
        offload_line = ""
        if kv["offloaded_expert_bytes"] > 0:
            offload_line = (
                f"  |  experts offloaded {kv['offloaded_expert_bytes']/1e9:.1f} GB "
                f"→ RAM (streamed @ {llm.offload_bw_bytes_per_s/1e9:.0f} GB/s)"
            )
        if kv["weights_fit"]:
            kv_line = (
                f"KV cache: {kv['kv_bytes_active']/1e9:.3f} GB "
                f"({kv['kv_bytes_per_token']/1024:.1f} KiB/tok)  |  "
                f"max ctx {kv['max_context_tokens']/1000:.1f}K tok  |  "
                f"max batch {kv['max_batch_size']}"
            )
            if not kv["current_context_fits"]:
                kv_line += "  ⚠ KV exceeds VRAM budget"
        else:
            kv_line = (
                f"⚠ Weights {r['memory_footprint_bytes']/1e9:.1f} GB exceed "
                f"VRAM {kv['vram_bytes']/1e9:.0f} GB — model does not fit"
            )
        exp_tok = r["mtp_expected_tokens"]
        if draft > 0:
            mtp_line = (
                f"MTP: {draft} draft @ {llm.mtp_accept_rate*100:.0f}% accept "
                f"→ {exp_tok:.2f} tok/step  |  effective {r['mtp_decode_tps']:.0f} tok/s"
            )
        else:
            mtp_line = "MTP: off"
        self.llm_result.config(text=(
            f"{llm.name}  |  {r['params']/1e9:.2f}B params  |  "
            f"weights {r['weight_bytes_total']/1e9:.2f} GB\n"
            f"Prefill {prompt} tok: {r['prefill_time_s']*1e3:.1f} ms "
            f"({r['prefill_tps']:.0f} tok/s)  |  "
            f"Decode: {r['decode_step_ms']:.2f} ms/tok ({r['decode_tps']:.0f} tok/s)\n"
            f"{mtp_line}\n"
            f"Total {r['total_time_s']:.2f} s  |  end-to-end {r['e2e_tps']:.0f} tok/s{offload_line}\n"
            f"{kv_line}"
        ))

    # ------------------------------------------------------------------

    def open_editor(self, key):
        if key in BLOCK_PARAMS:
            ParamEditor(self.root, self, key)
        elif key in CONNECTION_PARAMS:
            ConnectionEditor(self.root, self, key)

    def on_gpu_changed(self):
        self.diagram.set_gpu(self.gpu)
        self.run_study()
        self.run_llm_predict()

    def _on_gpu_preset(self, event=None):
        name = self.gpu_name.get()
        if name not in GPU_PRESETS:
            return
        self.gpu = make_gpu(name)
        self.root.title(f"GPU Architecture Explorer — GEMM Cost Model ({self.gpu.name})")
        self.on_gpu_changed()

    def _on_sizes_modified(self, event=None):
        if self.sizes_text.edit_modified():
            self.sizes_text.edit_modified(False)
            self.run_study()

    def _parse_sizes(self):
        sizes = []
        for line in self.sizes_text.get("1.0", "end").strip().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.replace(";", ",").split(",")]
            if len(parts) != 3:
                raise ValueError(f"Expected M,N,K but got: {line!r}")
            m, n, k = (int(float(p)) for p in parts)
            sizes.append((m, n, k))
        if not sizes:
            raise ValueError("Enter at least one matrix size")
        return sizes

    def run_study(self):
        try:
            sizes = self._parse_sizes()
        except ValueError as exc:
            messagebox.showerror("Invalid sizes", str(exc))
            return

        self.tree.delete(*self.tree.get_children())
        ai_list, flops_list, labels = [], [], []
        for (m, n, k) in sizes:
            best = find_optimal(self.gpu, m, n, k)
            c = best.config
            self.tree.insert("", "end", values=(
                f"{m}x{n}x{k}", c.describe(),
                f"{best.time_s*1e3:.3f}", f"{best.flops/1e9:.1f}",
                f"{best.efficiency*100:.1f}",
            ))
            ai_list.append(arithmetic_intensity(m, n, k))
            flops_list.append(best.flops / 1e9)
            labels.append(f"{m}x{n}x{k}")

        # Roofline plot
        import numpy as np
        self.ax.clear()
        ai_range = np.logspace(np.log10(min(ai_list) * 0.5),
                               np.log10(max(ai_list) * 2), 200)
        roof = np.minimum(self.gpu.peak_flops,
                          self.gpu.dram_bandwidth_bytes_per_s * ai_range) / 1e9
        self.ax.loglog(ai_range, roof, "k-", lw=2, label="Roofline (DRAM)")
        self.ax.axhline(self.gpu.peak_flops / 1e9, color="gray", ls="--",
                        label=f"Peak {self.gpu.peak_flops/1e9:.1f} GFLOPS")
        self.ax.loglog(ai_list, flops_list, "o", ms=7, label="Best tiled GEMM")
        for x, y, lab in zip(ai_list, flops_list, labels):
            self.ax.annotate(lab, (x, y), textcoords="offset points",
                             xytext=(8, 4), fontsize=7)
        self.ax.set_xlabel("Arithmetic intensity (FLOPs/byte)")
        self.ax.set_ylabel("GFLOPS")
        self.ax.set_title(f"Roofline: {self.gpu.name}")
        self.ax.legend(fontsize=8)
        self.ax.grid(True, which="both", alpha=0.3)
        self.fig.tight_layout()
        self.canvas.draw()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    App().run()