# Version Notes

This file tracks the version history of the LLM-GPU-Perf-Analysis project.
Every tagged release must add an entry here (newest first).

## v1.0 — 2026-12-18

First public release.

- GPU roofline cost model (`gpu_model/`): GEMM study with configurable SM / L2 / DRAM
  block parameters and interconnects, plus a sweep-based optimal-config search.
- Interactive PySide6 GUI (`gpu_gui.py`): architecture block diagram with editable
  blocks and links, GEMM study table + roofline chart, LLM inference predictor panel.
- LLM inference predictor (`gpu_model/llm.py`): 5 model presets (Llama 3.2 1B,
  Qwen3 0.6B/1.7B/4B, Qwen4 35B-A3B), quantization options (FP16/INT8/INT4/NVFP4),
  KV-cache VRAM limits, MoE expert offload, and MTP speculative decoding with an
  adjustable draft-token count and accept-rate slider.
- 3 GPU presets: RTX 5090 Laptop (GB203, GDDR7 896 GB/s), Intel D270 (Crescent
  Island, LPDDR5X), Intel B70 (Battlemage, GDDR6).
- Documentation: `GPU_MODEL_Architecture.pdf` (v2.0), `GPU_MODEL_User_Guide.pdf`,
  README, and `requirements.txt`.
- Fix: GUI startup failure caused by a missing `QGridLayout` import.