# LLM-GPU-Perf-Analysis

A roofline-based performance model for studying GPU matrix multiplication (GEMM)
and LLM inference across different GPU architectures.

## Features

- **GPU architecture block diagram GUI** (PySide6) with editable parameters for
  compute engines, L2 cache, and DRAM, plus connection bandwidths.
- **GEMM cost model** that sweeps matrix sizes and predicts the best kernel
  configuration (tile size, blocking) per size, with a roofline plot.
- **LLM inference predictor** with model presets (Llama 3.2 1B, Qwen3
  0.6B/1.7B/4B, Qwen4 35B-A3B MoE), quantization options (FP16/INT8/INT4/NVFP4),
  KV-cache limits, basalt-style MoE expert offload over PCIe, and MTP
  speculative decoding with an acceptance-rate slider.
- **Multiple GPU presets**: NVIDIA RTX 5090 Laptop (GB203, GDDR7),
  Intel D270 (Crescent Island, LPDDR5X), Intel Arc Pro B70 (Battlemage, GDDR6).

## Usage

### GUI

```powershell
python gpu_gui.py
```

### Command-line study

```powershell
python study.py
```

### Library

```python
from gpu_model import make_gpu, make_llm

gpu = make_gpu("RTX 5090 Laptop")
llm = make_llm("Qwen4 35B-A3B", weight_bytes=0.5625)  # NVFP4
result = llm.predict(gpu)
print(result["decode_tps"], "tok/s")
```

## Layout

| Path | Description |
|------|-------------|
| `gpu_model/hardware.py` | GPU dataclass, memory hierarchy, GPU presets |
| `gpu_model/kernel.py` | GEMM kernel configuration model |
| `gpu_model/cost_model.py` | Roofline cost model for GEMM |
| `gpu_model/sweep.py` | Matrix-size sweep utilities |
| `gpu_model/llm.py` | LLM inference roofline predictor |
| `gpu_gui.py` | PySide6 GUI (block diagram + GEMM study + LLM panel) |
| `study.py` | CLI entry point |
| `make_architecture_doc.py` | Generates the architecture PDF document |
| `GPU_MODEL_Architecture.pdf` | Architecture document (v2.0) |
| `make_users_guide.py` | Generates the user guide PDF document |
| `GPU_MODEL_User_Guide.pdf` | User guide for the GUI and model |
| `requirements.txt` | Python dependencies |
| `SOURCES.md` | References for every GPU and LLM parameter (published vs. assumed). **Note:** assumed values are AI-generated placeholders, not verified — see the disclaimer in that file |
| `VERSION.md` | Version notes for tagged releases |
| `SURVEY.md` | Detailed survey of GPU/LLM performance models (literature, NVIDIA tooling, open source) — feature comparison, gaps, and prioritized improvement roadmap |

## Requirements

- Python 3.10+
- PySide6 (GUI toolkit, includes QtCharts for the roofline plot)
- numpy

```bash
pip install PySide6 numpy
```