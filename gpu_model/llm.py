"""Analytical performance model for transformer LLM inference.

Predicts prefill (prompt processing) and decode (token generation)
throughput for open-weight models such as Llama 3.2 1B on a modeled GPU.

The model is roofline-based:
  * Prefill is compute-bound: cost ~ 2 * params * tokens FLOPs,
    plus attention quadratic in sequence length.
  * Decode is memory-bandwidth-bound: every generated token must stream
    all active weights (plus the KV cache) through DRAM.

All parameters are editable so the model can be retargeted to other
GPUs or quantization schemes.

Parameter provenance (model cards / config.json vs. engineering
assumptions) for every LLM preset and serving parameter is documented
in SOURCES.md at the repository root.
"""

from dataclasses import dataclass


@dataclass
class LLMConfig:
    """Architecture + serving parameters of an open-weight LLM."""

    name: str = "Llama 3.2 1B"
    vocab_size: int = 128_256
    num_layers: int = 16
    hidden_size: int = 2048
    num_heads: int = 32
    num_kv_heads: int = 8          # grouped-query attention
    head_dim: int = 64
    intermediate_size: int = 8192  # SwiGLU MLP width

    # Serving / workload
    prompt_tokens: int = 512
    generated_tokens: int = 128
    batch_size: int = 1

    # Quantization: bytes per weight (16 = fp16/bf16, 8 = int8, 4 = int4)
    weight_bytes: float = 2.0

    # Efficiency factors (fraction of theoretical peak actually achieved)
    prefill_mfu: float = 0.50          # compute utilization during prefill
    decode_bw_efficiency: float = 0.80  # DRAM bandwidth utilization during decode
    overhead_per_layer_s: float = 2e-6  # kernel-launch / sync overhead per layer per step

    # KV-cache precision: bytes per element (2 = fp16)
    kv_bytes: float = 2.0

    # lm_head is a separate (untied) output projection, e.g. Qwen3-4B
    tie_word_embeddings: bool = True

    # --- MoE support (e.g. Qwen4-35B-A3B); dense models use defaults ---
    num_experts: int = 0            # 0 = dense MLP
    num_activated_experts: int = 0  # routed experts active per token
    num_shared_experts: int = 0     # always-active experts per token
    expert_intermediate_size: int = 0  # per-expert MLP width (SwiGLU)

    # --- Linear-attention (Gated DeltaNet) layers, e.g. Qwen4 hybrid ---
    num_linear_layers: int = 0      # layers with linear attention (state-based,
                                    # constant-size state: no KV cache growth)
    linear_state_bytes_per_layer: float = 0.0  # recurrent-state bytes streamed
                                    # per decode step for these layers

    # --- Extra weights (n-gram embeddings, MTP module, ...) ---
    # extra_weight_params: total extra params (memory footprint only).
    # extra_weight_streamed: subset of those that IS read per decode step
    # (e.g. an MTP module); lookup tables like n-gram embeddings are not.
    extra_weight_params: float = 0.0
    extra_weight_streamed: float = 0.0

    # --- Expert offload (basalt-style hybrid execution) ---
    # When the full weight footprint exceeds VRAM, engines like basalt keep
    # the non-expert weights resident and stream MoE expert weights from
    # system RAM over PCIe each decode step.
    # offloaded_expert_bytes: expert weight bytes that live in system RAM
    #   instead of VRAM (0 = everything resident).
    # offload_bw_bytes_per_s: effective host->device streaming bandwidth
    #   for those experts (PCIe 5.0 x16 theoretical ~64 GB/s; ~50 GB/s
    #   effective is a realistic sustained figure).
    offloaded_expert_bytes: float = 0.0
    offload_bw_bytes_per_s: float = 50e9

    # --- Multi-token prediction (MTP) speculative decoding ---
    # An MTP head proposes `mtp_draft_tokens` extra tokens per step; the
    # target model verifies them in ONE forward pass (verification is
    # compute-bound and nearly free at small draft counts). Each accepted
    # draft token saves a full decode step.
    # mtp_draft_tokens: number of tokens proposed per step (0 = MTP off).
    # mtp_accept_rate: probability that any single draft token is accepted
    #   (drafts are accepted as a prefix; expected accepted tokens per step
    #   = sum_{k=1..K} p^k).
    # mtp_overhead_s: extra latency per step for running the MTP head +
    #   verification bookkeeping.
    mtp_draft_tokens: int = 0
    mtp_accept_rate: float = 0.8
    mtp_overhead_s: float = 0.3e-3

    def __post_init__(self):
        if self.extra_weight_streamed > self.extra_weight_params:
            self.extra_weight_streamed = self.extra_weight_params
        # Qwen3-style models use head_dim independent of hidden_size/num_heads
        # (e.g. 16 heads * 128 head_dim != 1024 hidden), so only reject clearly
        # inconsistent configs (head_dim smaller than hidden/num_heads).
        if self.head_dim * self.num_heads < self.hidden_size:
            raise ValueError(
                f"num_heads * head_dim ({self.num_heads * self.head_dim}) "
                f"is inconsistent with hidden_size ({self.hidden_size})"
            )

    # ------------------------------------------------------------------
    # Derived sizes
    # ------------------------------------------------------------------

    @property
    def kv_dim(self) -> int:
        """Total KV head dimension (num_kv_heads * head_dim)."""
        return self.num_kv_heads * self.head_dim

    @property
    def num_full_attn_layers(self) -> int:
        """Layers with softmax/sparse attention (the ones with a KV cache)."""
        return self.num_layers - self.num_linear_layers

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    @property
    def experts_per_layer(self) -> int:
        """Routed + shared experts per MoE layer."""
        return self.num_experts + self.num_shared_experts

    @property
    def activated_experts_per_layer(self) -> int:
        """Experts actually run per token in each MoE layer."""
        return self.num_activated_experts + self.num_shared_experts

    @property
    def attn_params(self) -> float:
        """Attention projection weights across all layers."""
        return self.num_layers * (
            self.hidden_size * self.hidden_size          # q_proj
            + self.hidden_size * self.kv_dim             # k_proj
            + self.hidden_size * self.kv_dim             # v_proj
            + self.hidden_size * self.hidden_size        # o_proj
        )

    @property
    def mlp_params(self) -> float:
        """Total MLP/MoE weights (all experts, embeddings excluded)."""
        if self.is_moe:
            return self.num_layers * self.experts_per_layer * (
                3 * self.hidden_size * self.expert_intermediate_size)
        return self.num_layers * 3 * self.hidden_size * self.intermediate_size

    @property
    def weight_params(self) -> float:
        """Total weight parameter count (embeddings included)."""
        vocab = self.vocab_size * self.hidden_size
        norms = 2 * self.num_layers * self.hidden_size
        head = 0.0 if self.tie_word_embeddings else self.vocab_size * self.hidden_size
        return vocab + self.attn_params + self.mlp_params + norms + head \
            + self.extra_weight_params

    @property
    def active_weight_params(self) -> float:
        """Parameters touched per token (dense: all; MoE: activated experts only)."""
        if not self.is_moe:
            return self.weight_params
        vocab = self.vocab_size * self.hidden_size
        norms = 2 * self.num_layers * self.hidden_size
        head = 0.0 if self.tie_word_embeddings else self.vocab_size * self.hidden_size
        active_mlp = self.num_layers * self.activated_experts_per_layer * (
            3 * self.hidden_size * self.expert_intermediate_size)
        return vocab + self.attn_params + active_mlp + norms + head \
            + self.extra_weight_streamed

    @property
    def weight_bytes_total(self) -> float:
        """Bytes of weights that must be streamed per decode step.

        For MoE models only the activated experts are read per token;
        the rest of the weights only affect the memory footprint.
        """
        return self.active_weight_params * self.weight_bytes

    @property
    def memory_footprint_bytes(self) -> float:
        """Total bytes needed to hold ALL weights (MoE: every expert)."""
        return self.weight_params * self.weight_bytes

    @property
    def vram_weight_bytes(self) -> float:
        """Weight bytes that must be resident in VRAM.

        Expert weights listed in `offloaded_expert_bytes` live in system
        RAM instead (streamed over PCIe per decode step), so they don't
        consume VRAM.
        """
        return max(0.0, self.memory_footprint_bytes - self.offloaded_expert_bytes)

    @property
    def offloaded_expert_bytes_active(self) -> float:
        """Bytes of OFFLOADED expert weights actually read per decode step.

        Only activated experts are streamed; offloaded-but-inactive expert
        weights stay untouched in system RAM.
        """
        if not self.is_moe or self.offloaded_expert_bytes <= 0:
            return 0.0
        total_expert_bytes = self.mlp_params * self.weight_bytes
        if total_expert_bytes <= 0:
            return 0.0
        frac = min(1.0, self.offloaded_expert_bytes / total_expert_bytes)
        return self.weight_bytes_total * frac

    @property
    def mtp_expected_tokens(self) -> float:
        """Expected tokens emitted per decode step with MTP speculation.

        Drafts are accepted as a prefix: with per-token acceptance
        probability p and K draft tokens, the expected number of tokens
        per step is 1 + sum_{k=1..K} p^k (the bonus token is always
        emitted by the target model).
        """
        k = self.mtp_draft_tokens
        if k <= 0:
            return 1.0
        p = min(max(self.mtp_accept_rate, 0.0), 1.0)
        return 1.0 + sum(p ** i for i in range(1, k + 1))

    @property
    def kv_bytes_per_token(self) -> float:
        """KV-cache bytes added per token per sequence.

        Only full-attention layers grow a KV cache; linear-attention
        (DeltaNet) layers keep a constant-size recurrent state instead.
        """
        return 2 * self.num_full_attn_layers * self.kv_dim * self.kv_bytes

    @property
    def kv_bytes_active(self) -> float:
        """Total KV-cache bytes for the current batch/context."""
        ctx = self.prompt_tokens + self.generated_tokens
        return self.kv_bytes_per_token * ctx * self.batch_size

    @property
    def linear_state_bytes(self) -> float:
        """Constant recurrent-state bytes for linear-attention layers."""
        return self.num_linear_layers * self.linear_state_bytes_per_layer

    # ------------------------------------------------------------------
    # KV-cache limits (vs. VRAM capacity)
    # ------------------------------------------------------------------

    def vram_budget_bytes(self, gpu) -> float:
        """VRAM left for the KV cache after weights and constant state.

        A small fixed reserve (activation buffers, CUDA context, etc.)
        is subtracted so the estimate stays realistic.
        """
        reserve = 1e9  # ~1 GB for activations / runtime overhead
        return max(0.0, gpu.vram_bytes - self.vram_weight_bytes - reserve)

    def max_context_tokens(self, gpu, batch_size: int = None) -> float:
        """Longest total context (prompt + generated) that fits in VRAM.

        Linear-attention layers contribute a constant state, so they only
        reduce the budget once; the growth limit comes from full-attention
        layers. Returns 0 if the weights alone don't fit.
        """
        batch = self.batch_size if batch_size is None else batch_size
        if batch < 1:
            return 0.0
        budget = self.vram_budget_bytes(gpu) - self.linear_state_bytes * batch
        if budget <= 0 or self.kv_bytes_per_token <= 0:
            return 0.0
        return budget / (self.kv_bytes_per_token * batch)

    def max_batch_size(self, gpu, context_tokens: int = None) -> int:
        """Largest batch that fits in VRAM at the given context length.

        Defaults to the current prompt + generated context. Returns 0 if
        the weights alone don't fit.
        """
        ctx = self.prompt_tokens + self.generated_tokens if context_tokens is None \
            else context_tokens
        budget = self.vram_budget_bytes(gpu)
        per_seq = self.kv_bytes_per_token * ctx + self.linear_state_bytes
        if per_seq <= 0:
            return 0
        return int(budget // per_seq)

    def kv_limit_report(self, gpu) -> dict:
        """KV-cache capacity analysis against the GPU's VRAM."""
        weights_fit = self.vram_weight_bytes <= gpu.vram_bytes
        budget = self.vram_budget_bytes(gpu)
        max_ctx = self.max_context_tokens(gpu)
        max_batch = self.max_batch_size(gpu)
        return {
            "vram_bytes": gpu.vram_bytes,
            "weights_fit": weights_fit,
            "offloaded_expert_bytes": self.offloaded_expert_bytes,
            "kv_budget_bytes": budget,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "kv_bytes_active": self.kv_bytes_active,
            "kv_vram_fraction": self.kv_bytes_active / gpu.vram_bytes,
            "max_context_tokens": max_ctx,
            "max_batch_size": max_batch,
            "current_context_fits": self.kv_bytes_active <= budget,
        }

    # ------------------------------------------------------------------
    # Cost model
    # ------------------------------------------------------------------

    def prefill_flops(self, prompt_tokens: int, batch_size: int) -> float:
        """FLOPs to process a prompt of `prompt_tokens` tokens."""
        t = prompt_tokens
        # Linear layers: ~2 FLOPs per ACTIVE weight per token
        linear = 2.0 * self.active_weight_params * t
        # Attention score+value: 4 * hidden * seq per full-attention layer
        attn = 4.0 * self.hidden_size * t * t * self.num_full_attn_layers
        return (linear + attn) * batch_size

    def prefill_time_s(self, gpu, prompt_tokens: int, batch_size: int) -> float:
        flops = self.prefill_flops(prompt_tokens, batch_size)
        compute = flops / (gpu.peak_flops * self.prefill_mfu)
        # Weights are read once per prefill call (amortized over the prompt)
        mem = self.weight_bytes_total / gpu.dram_bandwidth_bytes_per_s
        overhead = self.overhead_per_layer_s * self.num_layers
        return max(compute, mem) + overhead

    def decode_step_time_s(self, gpu, batch_size: int) -> float:
        """Time for one generated token (one forward pass over all layers)."""
        # Memory-bound: stream active weights (shared across batch) + per-seq
        # KV cache + constant linear-attention state
        bytes_moved = self.weight_bytes_total \
            + self.kv_bytes_per_token * (self.prompt_tokens + self.generated_tokens) * batch_size \
            + self.linear_state_bytes
        mem = bytes_moved / (gpu.dram_bandwidth_bytes_per_s * self.decode_bw_efficiency)
        # Offloaded experts stream from system RAM over PCIe (not VRAM BW).
        off_bytes = self.offloaded_expert_bytes_active * batch_size
        if off_bytes > 0:
            mem += off_bytes / self.offload_bw_bytes_per_s
        # Compute check: batched GEMMs approach peak faster than batch=1
        flops = 2.0 * self.active_weight_params * batch_size
        compute = flops / (gpu.peak_flops * self.prefill_mfu)
        overhead = self.overhead_per_layer_s * self.num_layers
        return max(mem, compute) + overhead

    def predict(self, gpu) -> dict:
        """Full inference prediction: timings and throughput."""
        t_prefill = self.prefill_time_s(gpu, self.prompt_tokens, self.batch_size)
        t_step = self.decode_step_time_s(gpu, self.batch_size)

        # MTP speculation: each step costs the base step + MTP overhead but
        # emits on average mtp_expected_tokens tokens instead of 1.
        exp_tokens = self.mtp_expected_tokens
        if self.mtp_draft_tokens > 0:
            t_step_eff = t_step + self.mtp_overhead_s
        else:
            t_step_eff = t_step
        t_total = t_prefill + t_step_eff * self.generated_tokens / exp_tokens

        return {
            "params": self.weight_params,
            "active_params": self.active_weight_params,
            "memory_footprint_bytes": self.memory_footprint_bytes,
            "weight_bytes_total": self.weight_bytes_total,
            "kv_bytes_active": self.kv_bytes_active,
            "prefill_time_s": t_prefill,
            "prefill_tps": self.prompt_tokens * self.batch_size / t_prefill,
            "decode_step_ms": t_step * 1e3,
            "decode_tps": self.batch_size / t_step,
            "mtp_expected_tokens": exp_tokens,
            "mtp_decode_tps": self.batch_size * exp_tokens / t_step_eff,
            "total_time_s": t_total,
            "e2e_tps": (self.prompt_tokens + self.generated_tokens)
                       * self.batch_size / t_total,
            "kv_limits": self.kv_limit_report(gpu),
        }


# ----------------------------------------------------------------------
# Model presets — architecture parameters of well-known open-weight models.
# ----------------------------------------------------------------------

MODEL_PRESETS: dict = {
    "Llama 3.2 1B": dict(
        name="Llama 3.2 1B",
        vocab_size=128_256,
        num_layers=16,
        hidden_size=2048,
        num_heads=32,
        num_kv_heads=8,
        head_dim=64,
        intermediate_size=8192,
        tie_word_embeddings=True,
    ),
    "Qwen3 0.6B": dict(
        name="Qwen3 0.6B",
        vocab_size=151_936,
        num_layers=28,
        hidden_size=1024,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=3072,
        tie_word_embeddings=True,
    ),
    "Qwen3 1.7B": dict(
        name="Qwen3 1.7B",
        vocab_size=151_936,
        num_layers=28,
        hidden_size=2048,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=6144,
        tie_word_embeddings=True,
    ),
    "Qwen3 4B": dict(
        name="Qwen3 4B",
        vocab_size=151_936,
        num_layers=36,
        hidden_size=2560,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=9728,
        tie_word_embeddings=False,
    ),
    # Qwen4-35B-A3B (from the HuggingFace model card):
    #   35B total / 3B activated MoE, 40 layers, hidden 2048, vocab 248320.
    #   Hybrid attention: 30 Gated DeltaNet (linear) layers + 10 sparse-attention
    #   layers (16 Q heads, 2 KV heads, head_dim 256).
    #   MoE: 256 routed experts + 1 shared, 8 routed activated, expert FFN
    #   intermediate 512.
    #   extra_weight_params ≈ 22B: 20B n-gram embedding table + 2B MTP module
    #   (memory footprint only; not streamed per token).
    #   Linear-state estimate: 32 V-heads x 128 x 128 x 2 B ≈ 1 MiB/layer.
    "Qwen4 35B-A3B": dict(
        name="Qwen4 35B-A3B",
        vocab_size=248_320,
        num_layers=40,
        hidden_size=2048,
        num_heads=16,
        num_kv_heads=2,
        head_dim=256,
        intermediate_size=512,
        tie_word_embeddings=True,
        num_experts=256,
        num_activated_experts=8,
        num_shared_experts=1,
        expert_intermediate_size=512,
        num_linear_layers=30,
        linear_state_bytes_per_layer=1_048_576.0,
        extra_weight_params=22e9,
        extra_weight_streamed=0.0,
    ),
}


def make_llm(model: str, vram_bytes: float = 24e9, **overrides) -> LLMConfig:
    """Build an LLMConfig from a named preset, applying any overrides.

    vram_bytes sets the VRAM budget used by the expert-offload policy
    (default 24 GB = RTX 5090 Laptop; pass gpu.vram_bytes for other GPUs).
    """
    if model not in MODEL_PRESETS:
        raise KeyError(f"Unknown model '{model}'. "
                       f"Available: {', '.join(MODEL_PRESETS)}")
    cfg = LLMConfig(**MODEL_PRESETS[model], **overrides)
    _apply_offload_policy(cfg, vram_bytes=vram_bytes)
    return cfg


def _apply_offload_policy(cfg: LLMConfig, vram_bytes: float = 24e9) -> None:
    """Basalt-style expert offload when weights don't fit in VRAM.

    Qwen4-35B-A3B at NVFP4 (~4.5 bits/weight incl. FP8 block scales) needs
    ~31 GB — more than the 24 GB of an RTX 5090 Laptop. Basalt keeps the
    non-expert weights (attention, embeddings, norms, MTP) resident in VRAM
    and streams MoE expert weights from system RAM over PCIe per decode
    step. We model that by offloading the expert FFN weights that exceed
    the VRAM budget (leaving ~1 GB reserve for KV cache / activations).
    """
    if cfg.offloaded_expert_bytes > 0:
        return  # explicit offload already configured
    # Offload until resident weights + 2 GB reserve fit in VRAM: the 1 GB
    # reserve here plus the 1 GB reserve inside vram_budget_bytes() leaves
    # ~1 GB for the KV cache / activations.
    reserve = 1e9
    budget = vram_bytes - cfg.memory_footprint_bytes - 2e9
    if budget >= 0 or not cfg.is_moe:
        return
    total_expert_bytes = cfg.mlp_params * cfg.weight_bytes
    offload = min(total_expert_bytes, -budget)
    cfg.offloaded_expert_bytes = offload