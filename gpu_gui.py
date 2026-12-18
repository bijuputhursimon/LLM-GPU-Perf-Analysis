"""GPU Architecture Explorer — PySide6 GUI.

Interactive block diagram of the GPU memory hierarchy with editable
parameters, a GEMM cost-model study (results table + roofline plot) and an
LLM inference predictor. Uses PySide6 (QtWidgets + QtCharts) so it runs on
Linux without tkinter/matplotlib.
"""

import math

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import (QColor, QFont, QPainter, QPen, QBrush, QPalette)
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                               QComboBox, QPushButton, QPlainTextEdit,
                               QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QHBoxLayout, QGridLayout, QGroupBox, QSpinBox,
                               QSlider, QDialog, QLineEdit, QMessageBox)
from PySide6.QtCharts import (QChart, QChartView, QLineSeries, QScatterSeries,
                              QValueAxis)

from gpu_model import (GPU, GPU_PRESETS, make_gpu, find_optimal,
                       arithmetic_intensity, MODEL_PRESETS, make_llm)

# ----------------------------------------------------------------------
# Block diagram geometry (fixed logical layout, scaled to fit)
# ----------------------------------------------------------------------
CANVAS_W, CANVAS_H = 980, 620

SM_X, SM_Y, SM_W, SM_H = 40, 40, 420, 300
L2_X, L2_Y, L2_W, L2_H = 560, 60, 380, 110
DRAM_X, DRAM_Y, DRAM_W, DRAM_H = 560, 420, 380, 110

BG_COLOR = "#1e1e2e"
BLOCK_FILL = "#2d2d44"
TEXT_MAIN = "#cdd6f4"
TEXT_SUB = "#bac2de"
LINK_COLOR = "#f9e2af"
LINK_BOX_FILL = "#313244"


def fmt_bytes(b):
    if b >= 1e9:
        return f"{b/1e9:.1f} GB"
    if b >= 1e6:
        return f"{b/1e6:.1f} MB"
    if b >= 1e3:
        return f"{b/1e3:.1f} KB"
    return f"{b:.0f} B"


def fmt_bw(b_per_s):
    if b_per_s >= 1e12:
        return f"{b_per_s/1e12:.2f} TB/s"
    if b_per_s >= 1e9:
        return f"{b_per_s/1e9:.0f} GB/s"
    return f"{b_per_s/1e6:.0f} MB/s"


# ----------------------------------------------------------------------
# Editable parameter metadata
# ----------------------------------------------------------------------
BLOCK_PARAMS = {
    "SM": [
        ("num_sms", "SMs"),
        ("clock_ghz", "Clock (GHz)"),
        ("fp32_flops_per_cycle_per_sm", "FP32 FLOPs/cycle/SM"),
        ("l1_bytes", "L1 size (bytes)"),
        ("l1_bandwidth_bytes_per_cycle_per_sm", "L1 BW (B/cycle/SM)"),
        ("l1_latency_cycles", "L1 latency (cycles)"),
        ("max_threads_per_sm", "Max threads/SM"),
        ("launch_overhead_s", "Kernel launch overhead (s)"),
    ],
    "L2": [
        ("l2_bytes", "L2 size (bytes)"),
        ("l2_bandwidth_bytes_per_s", "L2 bandwidth (B/s)"),
        ("l2_latency_cycles", "L2 latency (cycles)"),
    ],
    "DRAM": [
        ("dram_bandwidth_bytes_per_s", "DRAM bandwidth (B/s)"),
        ("dram_latency_cycles", "DRAM latency (cycles)"),
    ],
}

BLOCK_TITLES = {
    "SM": (lambda g: f"Compute Engines ({g.num_sms} SMs)",
           lambda g: f"{g.name} — compute + L1"),
    "L2": (lambda g: f"L2 Cache ({fmt_bytes(g.l2_bytes)})",
           lambda g: "shared on-chip"),
    "DRAM": (lambda g: f"DRAM / {g.memory_type}",
             lambda g: f"{fmt_bw(g.dram_bandwidth_bytes_per_s)} off-chip"),
}

CONNECTION_LABELS = {
    "l1_bw": lambda g: fmt_bw(g.l1_bandwidth),
    "dram_bw": lambda g: fmt_bw(g.dram_bandwidth_bytes_per_s),
}

CONNECTION_INFO = {
    "sm_l2": ("SM", "L2", "l1_bw", "L1 ↔ L2 fabric",
              "On-chip path between SMs and L2 cache"),
    "l2_dram": ("L2", "DRAM", "dram_bw", "Memory bus",
                "Off-chip path between L2 cache and DRAM"),
}

CONNECTION_PARAMS = {
    "sm_l2": [
        ("l1_bandwidth_bytes_per_cycle_per_sm", "L1 bandwidth (B/cycle/SM)"),
        ("l1_latency_cycles", "L1 latency (cycles)"),
        ("clock_ghz", "Clock (GHz)"),
    ],
    "l2_dram": [
        ("dram_bandwidth_bytes_per_s", "DRAM bandwidth (B/s)"),
        ("dram_latency_cycles", "DRAM latency (cycles)"),
    ],
}


# ----------------------------------------------------------------------
# Block diagram widget
# ----------------------------------------------------------------------
class BlockDiagram(QWidget):
    """GPU architecture block diagram with editable blocks and connections."""

    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        self.gpu = app.gpu
        self.setMinimumSize(320, 220)
        # Hit regions in logical coordinates: (rect, key)
        self._hits = []

    def set_gpu(self, gpu):
        self.gpu = gpu
        self.update()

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

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(BG_COLOR))

        # Scale the fixed 980x620 layout to whatever space we have, so the
        # rightmost block (DRAM) is never clipped.
        s = min(self.width() / CANVAS_W, self.height() / CANVAS_H)
        ox = (self.width() - CANVAS_W * s) / 2
        oy = (self.height() - CANVAS_H * s) / 2
        p.translate(ox, oy)
        p.scale(s, s)

        self._hits = []
        g = self.gpu

        # --- Connections first (under blocks) ---
        x1, y1 = self._anchor("SM", "right")
        x2, y2 = self._anchor("L2", "left")
        self._draw_link(p, x1, y1, x2, y2, CONNECTION_LABELS["l1_bw"](g),
                        "L1 <-> L2 fabric", "sm_l2")
        x1, y1 = self._anchor("L2", "bottom")
        x2, y2 = self._anchor("DRAM", "top")
        self._draw_link(p, x1, y1, x2, y2, CONNECTION_LABELS["dram_bw"](g),
                        "memory bus", "l2_dram")

        # --- Blocks ---
        self._draw_block(p, "SM", "#89b4fa")
        self._draw_block(p, "L2", "#a6e3a1")
        self._draw_block(p, "DRAM", "#f38ba8")

        # Derived stats strip
        ridge = g.peak_flops / g.dram_bandwidth_bytes_per_s
        stats1 = (f"{g.name}   |   "
                  f"Peak FP32: {g.peak_flops/1e12:.2f} TFLOPS   |   "
                  f"DRAM: {fmt_bw(g.dram_bandwidth_bytes_per_s)} {g.memory_type}")
        stats2 = (f"VRAM: {fmt_bytes(g.vram_bytes)}   |   "
                  f"Ridge point: AI = {ridge:.1f} FLOPs/byte")
        p.setFont(QFont("Consolas", 11))
        p.setPen(QColor(TEXT_MAIN))
        p.drawText(QRectF(0, CANVAS_H - 48, CANVAS_W, 24),
                   Qt.AlignHCenter | Qt.AlignVCenter, stats1)
        p.drawText(QRectF(0, CANVAS_H - 28, CANVAS_W, 24),
                   Qt.AlignHCenter | Qt.AlignVCenter, stats2)

    def _draw_link(self, p, x1, y1, x2, y2, bw_label, sub_label, key):
        p.setPen(QPen(QColor(LINK_COLOR), 4))
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        # Arrow head at the end point
        ang = math.atan2(y2 - y1, x2 - x1)
        ah = 14
        for da in (math.radians(155), math.radians(-155)):
            p.drawLine(QPointF(x2, y2),
                       QPointF(x2 + ah * math.cos(ang + da),
                               y2 + ah * math.sin(ang + da)))

        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        box = QRectF(mx - 70, my - 26, 140, 52)
        pen = QPen(QColor(LINK_COLOR), 1)
        pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        p.setBrush(QBrush(QColor(LINK_BOX_FILL)))
        p.drawRoundedRect(box, 4, 4)

        p.setFont(QFont("Consolas", 11, QFont.Bold))
        p.setPen(QColor(LINK_COLOR))
        p.drawText(QRectF(mx - 70, my - 24, 140, 22),
                   Qt.AlignHCenter | Qt.AlignVCenter, bw_label)
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QColor(TEXT_SUB))
        p.drawText(QRectF(mx - 70, my + 2, 140, 20),
                   Qt.AlignHCenter | Qt.AlignVCenter, sub_label)

        self._hits.append((box, key))

    def _draw_block(self, p, key, accent):
        x, y, w, h = self._block_rect(key)
        title_fn, subtitle_fn = BLOCK_TITLES[key]
        title, subtitle = title_fn(self.gpu), subtitle_fn(self.gpu)

        rect = QRectF(x, y, w, h)
        p.setBrush(QBrush(QColor(BLOCK_FILL)))
        p.setPen(QPen(QColor(accent), 2))
        p.drawRoundedRect(rect, 6, 6)

        p.setFont(QFont("Segoe UI", 12, QFont.Bold))
        p.setPen(QColor(accent))
        p.drawText(QRectF(x, y + 6, w, 24),
                   Qt.AlignHCenter | Qt.AlignVCenter, title)
        p.setFont(QFont("Segoe UI", 9, -1, True))
        p.setPen(QColor(TEXT_SUB))
        p.drawText(QRectF(x, y + 28, w, 18),
                   Qt.AlignHCenter | Qt.AlignVCenter, subtitle)

        # Parameter summary lines
        g = self.gpu
        p.setFont(QFont("Consolas", 9))
        p.setPen(QColor(TEXT_MAIN))
        y0 = y + 56
        for i, (attr, label) in enumerate(BLOCK_PARAMS[key]):
            val = getattr(g, attr)
            if attr.endswith("_bytes") or attr == "l1_bytes":
                shown = fmt_bytes(val)
            elif attr == "l1_bandwidth_bytes_per_cycle_per_sm":
                shown = f"{val:.0f} B/cyc/SM"
            elif "bandwidth" in attr and "cycle" not in attr:
                shown = fmt_bw(val)
            elif attr == "launch_overhead_s":
                shown = f"{val*1e6:.1f} µs"
            else:
                shown = f"{val:g}"
            p.drawText(QRectF(x + 14, y0 + i * 20, w - 28, 20),
                       Qt.AlignLeft | Qt.AlignVCenter, "• " + f"{label}: {shown}")

        # Edit button (clickable)
        bx, by = x + w - 64, y + h - 30
        btn = QRectF(bx, by, 54, 22)
        p.setBrush(QBrush(QColor(accent)))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(btn, 4, 4)
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        p.setPen(QColor(BG_COLOR))
        p.drawText(btn, Qt.AlignCenter, "Edit")
        self._hits.append((btn, key))

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        s = min(self.width() / CANVAS_W, self.height() / CANVAS_H)
        ox = (self.width() - CANVAS_W * s) / 2
        oy = (self.height() - CANVAS_H * s) / 2
        lx = (event.position().x() - ox) / s
        ly = (event.position().y() - oy) / s
        for rect, key in self._hits:
            if rect.contains(QPointF(lx, ly)):
                self.app.open_editor(key)
                return


# ----------------------------------------------------------------------
# Modal editors
# ----------------------------------------------------------------------
class ParamEditor(QDialog):
    """Modal editor for one block's parameters."""

    def __init__(self, parent, app, block_key):
        super().__init__(parent)
        self.app = app
        self.block_key = block_key
        self.setWindowTitle(f"Edit — {BLOCK_TITLES[block_key][0](app.gpu)}")
        self.setModal(True)

        layout = QGridLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        self.entries = {}
        gpu = app.gpu
        for row, (attr, label) in enumerate(BLOCK_PARAMS[block_key]):
            layout.addWidget(QLabel(label), row, 0)
            ent = QLineEdit(str(getattr(gpu, attr)))
            ent.setFixedWidth(180)
            layout.addWidget(ent, row, 1)
            self.entries[attr] = ent

        btns = QHBoxLayout()
        btns.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        apply_btn = QPushButton("Apply")
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self._apply)
        btns.addWidget(cancel)
        btns.addWidget(apply_btn)
        layout.addLayout(btns, len(BLOCK_PARAMS[block_key]), 0, 1, 2)

    def _apply(self):
        gpu = self.app.gpu
        try:
            for attr, ent in self.entries.items():
                val = float(ent.text())
                if attr in ("num_sms", "max_threads_per_sm"):
                    val = int(val)
                setattr(gpu, attr, val)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            return
        self.app.on_gpu_changed()
        self.accept()


class ConnectionEditor(QDialog):
    """Modal editor for the parameters that feed a connection link."""

    def __init__(self, parent, app, conn_key):
        super().__init__(parent)
        self.app = app
        self.conn_key = conn_key
        title, desc = CONNECTION_INFO[conn_key][3], CONNECTION_INFO[conn_key][4]
        self.setWindowTitle(f"Edit — {title}")
        self.setModal(True)

        layout = QGridLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        desc_lbl = QLabel(desc)
        desc_lbl.setStyleSheet("color: gray;")
        layout.addWidget(desc_lbl, 0, 0, 1, 2)

        self.entries = {}
        gpu = app.gpu
        for row, (attr, label) in enumerate(CONNECTION_PARAMS[conn_key], start=1):
            layout.addWidget(QLabel(label), row, 0)
            ent = QLineEdit(str(getattr(gpu, attr)))
            ent.setFixedWidth(180)
            layout.addWidget(ent, row, 1)
            self.entries[attr] = ent

        btns = QHBoxLayout()
        btns.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        apply_btn = QPushButton("Apply")
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self._apply)
        btns.addWidget(cancel)
        btns.addWidget(apply_btn)
        layout.addLayout(btns, len(CONNECTION_PARAMS[conn_key]) + 1, 0, 1, 2)

    def _apply(self):
        gpu = self.app.gpu
        try:
            for attr, ent in self.entries.items():
                val = float(ent.text())
                if attr in ("num_sms", "max_threads_per_sm"):
                    val = int(val)
                setattr(gpu, attr, val)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            return
        self.app.on_gpu_changed()
        self.accept()


# ----------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------
class App(QMainWindow):
    QUANT_BYTES = {"FP16": 2.0, "INT8": 1.0, "INT4": 0.5, "NVFP4": 0.5625}

    def __init__(self):
        super().__init__()
        self.gpu = GPU()
        self.setWindowTitle(
            f"GPU Architecture Explorer — GEMM Cost Model ({self.gpu.name})")
        self.resize(1500, 900)
        self.setMinimumSize(1200, 760)

        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)
        main.setContentsMargins(8, 8, 8, 8)
        main.setSpacing(12)

        # Left column: block diagram (top) + LLM inference study (bottom)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.diagram = BlockDiagram(self)
        left.addWidget(self.diagram, 1)
        self._build_llm_panel(left)
        main.addLayout(left, 1)

        # Right column: study controls + results table + roofline plot
        right = QVBoxLayout()
        right.setSpacing(8)

        ctrl = QGroupBox("GEMM study")
        ctrl_layout = QVBoxLayout(ctrl)

        gpu_row = QHBoxLayout()
        gpu_row.addWidget(QLabel("GPU:"))
        self.gpu_combo = QComboBox()
        self.gpu_combo.addItems(list(GPU_PRESETS))
        self.gpu_combo.setCurrentText(self.gpu.name)
        self.gpu_combo.currentTextChanged.connect(self._on_gpu_preset)
        gpu_row.addWidget(self.gpu_combo, 1)
        ctrl_layout.addLayout(gpu_row)

        ctrl_layout.addWidget(QLabel(
            "Matrix sizes (M,N,K per line, e.g. 1024,1024,1024):"))
        self.sizes_text = QPlainTextEdit()
        self.sizes_text.setFixedHeight(130)
        self.sizes_text.setFont(QFont("Consolas", 9))
        self.sizes_text.setPlainText("\n".join(
            f"{s[0]},{s[1]},{s[2]}" for s in
            [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024),
             (2048, 2048, 2048), (4096, 4096, 4096), (4096, 4096, 64)]))
        ctrl_layout.addWidget(self.sizes_text)
        # Re-run automatically when the size list is edited. Connect after
        # seeding the text so the initial content does not trigger a run
        # before the results table and chart exist.
        self.sizes_text.textChanged.connect(self._on_sizes_modified)

        run_btn = QPushButton("Run study")
        run_btn.clicked.connect(self.run_study)
        run_row = QHBoxLayout()
        run_row.addStretch()
        run_row.addWidget(run_btn)
        ctrl_layout.addLayout(run_row)
        right.addWidget(ctrl)

        # Results table
        self.tree = QTableWidget(0, 5)
        self.tree.setHorizontalHeaderLabels(
            ["Size", "Best config", "Time (ms)", "GFLOPS", "Eff %"])
        self.tree.verticalHeader().setVisible(False)
        self.tree.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tree.setSelectionBehavior(QTableWidget.SelectRows)
        self.tree.horizontalHeader().setStretchLastSection(True)
        right.addWidget(self.tree, 1)

        # Roofline plot (QtCharts)
        self.chart = QChart()
        self.chart_view = QChartView(self.chart)
        self.chart_view.setMinimumHeight(220)
        right.addWidget(self.chart_view, 1)

        main.addLayout(right, 1)

        self.run_study()
        self.run_llm_predict()

    # ------------------------------------------------------------------
    # LLM inference predictor
    # ------------------------------------------------------------------
    def _build_llm_panel(self, parent_layout):
        panel = QGroupBox("LLM inference study")
        v = QVBoxLayout(panel)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Model:"))
        self.llm_model = QComboBox()
        self.llm_model.addItems(list(MODEL_PRESETS))
        self.llm_model.setCurrentText("Llama 3.2 1B")
        row1.addWidget(self.llm_model)
        row1.addWidget(QLabel("Quantization:"))
        self.llm_quant = QComboBox()
        self.llm_quant.addItems(list(self.QUANT_BYTES))
        row1.addWidget(self.llm_quant)
        row1.addWidget(QLabel("Prompt tokens:"))
        self.llm_prompt = QSpinBox()
        self.llm_prompt.setRange(1, 1_000_000)
        self.llm_prompt.setValue(512)
        row1.addWidget(self.llm_prompt)
        row1.addWidget(QLabel("Output tokens:"))
        self.llm_output = QSpinBox()
        self.llm_output.setRange(1, 1_000_000)
        self.llm_output.setValue(128)
        row1.addWidget(self.llm_output)
        row1.addWidget(QLabel("Batch:"))
        self.llm_batch = QSpinBox()
        self.llm_batch.setRange(1, 4096)
        self.llm_batch.setValue(1)
        row1.addWidget(self.llm_batch)
        row1.addStretch()
        predict_btn = QPushButton("Predict")
        predict_btn.clicked.connect(self.run_llm_predict)
        row1.addWidget(predict_btn)
        v.addLayout(row1)

        # Row 2: MTP (multi-token prediction / speculative decoding)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("MTP draft tokens:"))
        self.llm_mtp_draft = QSpinBox()
        self.llm_mtp_draft.setRange(0, 8)
        self.llm_mtp_draft.valueChanged.connect(self.run_llm_predict)
        row2.addWidget(self.llm_mtp_draft)
        row2.addWidget(QLabel("Accept rate:"))
        self.llm_mtp_accept = QSlider(Qt.Horizontal)
        self.llm_mtp_accept.setRange(0, 100)
        self.llm_mtp_accept.setValue(80)
        self.llm_mtp_accept.setFixedWidth(180)
        self.llm_mtp_accept.valueChanged.connect(self._on_mtp_slider)
        row2.addWidget(self.llm_mtp_accept)
        self.llm_mtp_pct = QLabel("80%")
        self.llm_mtp_pct.setFixedWidth(40)
        row2.addWidget(self.llm_mtp_pct)
        row2.addStretch()
        v.addLayout(row2)

        self.llm_result = QLabel("")
        self.llm_result.setFont(QFont("Consolas", 9))
        self.llm_result.setStyleSheet("color: #005000;")
        self.llm_result.setWordWrap(True)
        self.llm_result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.llm_result)

        # Auto-refresh on input edits, consistent with the GEMM study.
        self.llm_model.currentTextChanged.connect(
            lambda *_: self.run_llm_predict())
        self.llm_quant.currentTextChanged.connect(
            lambda *_: self.run_llm_predict())
        self.llm_prompt.valueChanged.connect(lambda *_: self.run_llm_predict())
        self.llm_output.valueChanged.connect(lambda *_: self.run_llm_predict())
        self.llm_batch.valueChanged.connect(lambda *_: self.run_llm_predict())

        parent_layout.addWidget(panel)

    def _on_mtp_slider(self, value):
        self.llm_mtp_pct.setText(f"{value}%")
        self.run_llm_predict()

    def run_llm_predict(self):
        prompt = self.llm_prompt.value()
        output = self.llm_output.value()
        batch = self.llm_batch.value()
        draft = self.llm_mtp_draft.value()
        llm = make_llm(
            self.llm_model.currentText(),
            vram_bytes=self.gpu.vram_bytes,
            weight_bytes=self.QUANT_BYTES[self.llm_quant.currentText()],
            prompt_tokens=prompt,
            generated_tokens=output,
            batch_size=batch,
            mtp_draft_tokens=draft,
            mtp_accept_rate=self.llm_mtp_accept.value() / 100.0,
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
        self.llm_result.setText(
            f"{llm.name}  |  {r['params']/1e9:.2f}B params  |  "
            f"weights {r['weight_bytes_total']/1e9:.2f} GB\n"
            f"Prefill {prompt} tok: {r['prefill_time_s']*1e3:.1f} ms "
            f"({r['prefill_tps']:.0f} tok/s)  |  "
            f"Decode: {r['decode_step_ms']:.2f} ms/tok ({r['decode_tps']:.0f} tok/s)\n"
            f"{mtp_line}\n"
            f"Total {r['total_time_s']:.2f} s  |  end-to-end {r['e2e_tps']:.0f} tok/s{offload_line}\n"
            f"{kv_line}"
        )

    # ------------------------------------------------------------------

    def open_editor(self, key):
        if key in BLOCK_PARAMS:
            dlg = ParamEditor(self, self, key)
        elif key in CONNECTION_PARAMS:
            dlg = ConnectionEditor(self, self, key)
        else:
            return
        dlg.exec()

    def on_gpu_changed(self):
        self.diagram.set_gpu(self.gpu)
        self.run_study()
        self.run_llm_predict()

    def _on_gpu_preset(self, name):
        if name not in GPU_PRESETS:
            return
        self.gpu = make_gpu(name)
        self.setWindowTitle(
            f"GPU Architecture Explorer — GEMM Cost Model ({self.gpu.name})")
        self.on_gpu_changed()

    def _on_sizes_modified(self):
        self.run_study()

    def _parse_sizes(self):
        sizes = []
        for line in self.sizes_text.toPlainText().strip().splitlines():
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
            QMessageBox.warning(self, "Invalid sizes", str(exc))
            return

        self.tree.setRowCount(0)
        ai_list, flops_list, labels = [], [], []
        for (m, n, k) in sizes:
            best = find_optimal(self.gpu, m, n, k)
            c = best.config
            row = self.tree.rowCount()
            self.tree.insertRow(row)
            for col, text in enumerate((
                f"{m}x{n}x{k}", c.describe(),
                f"{best.time_s*1e3:.3f}", f"{best.flops/1e9:.1f}",
                f"{best.efficiency*100:.1f}",
            )):
                self.tree.setItem(row, col, QTableWidgetItem(text))
            ai_list.append(arithmetic_intensity(m, n, k))
            flops_list.append(best.flops / 1e9)
            labels.append(f"{m}x{n}x{k}")

        self._draw_roofline(ai_list, flops_list, labels)

    def _draw_roofline(self, ai_list, flops_list, labels):
        g = self.gpu
        self.chart.removeAllSeries()
        self.chart.setTitle(f"Roofline: {g.name}")

        ai_range = np.logspace(np.log10(min(ai_list) * 0.5),
                               np.log10(max(ai_list) * 2), 200)
        roof = np.minimum(g.peak_flops,
                          g.dram_bandwidth_bytes_per_s * ai_range) / 1e9

        roof_series = QLineSeries()
        roof_series.setName("Roofline (DRAM)")
        for x, y in zip(ai_range, roof):
            roof_series.append(float(x), float(y))
        self.chart.addSeries(roof_series)

        peak_series = QLineSeries()
        peak_series.setName(f"Peak {g.peak_flops/1e9:.1f} GFLOPS")
        peak_series.append(float(ai_range[0]), g.peak_flops / 1e9)
        peak_series.append(float(ai_range[-1]), g.peak_flops / 1e9)
        peak_series.setPen(QPen(QColor("gray"), 1, Qt.DashLine))
        self.chart.addSeries(peak_series)

        gemm_series = QScatterSeries()
        gemm_series.setName("Best tiled GEMM")
        gemm_series.setColor(QColor("#89b4fa"))
        gemm_series.setMarkerSize(9)
        for x, y in zip(ai_list, flops_list):
            gemm_series.append(float(x), float(y))
        self.chart.addSeries(gemm_series)

        # Log-spaced ticks (QtCharts QValueAxis has no log mode; the data
        # itself is already log-sampled, so linear ticks on log-spaced data
        # would be uneven — use explicit log tick positions instead).
        x_axis = QValueAxis()
        x_lo, x_hi = float(min(ai_list) * 0.5), float(max(ai_list) * 2)
        x_axis.setRange(x_lo, x_hi)
        x_axis.setTickCount(6)
        x_axis.setTickInterval((x_hi - x_lo) / 5)
        x_axis.setLabelFormat("%.0f")
        x_axis.setTitleText("Arithmetic intensity (FLOPs/byte)")
        y_axis = QValueAxis()
        y_lo = float(min(flops_list) * 0.5)
        y_hi = float(max(g.peak_flops / 1e9, max(flops_list)) * 2)
        y_axis.setRange(y_lo, y_hi)
        y_axis.setTickCount(6)
        y_axis.setTickInterval((y_hi - y_lo) / 5)
        y_axis.setLabelFormat("%.0f")
        y_axis.setTitleText("GFLOPS")
        self.chart.addAxis(x_axis, Qt.AlignBottom)
        self.chart.addAxis(y_axis, Qt.AlignLeft)
        for s in (roof_series, peak_series, gemm_series):
            s.attachAxis(x_axis)
            s.attachAxis(y_axis)

        self.chart.legend().setVisible(True)
        self.chart.legend().setAlignment(Qt.AlignBottom)

    def run(self):
        self.show()


if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    win = App()
    win.run()
    sys.exit(app.exec())