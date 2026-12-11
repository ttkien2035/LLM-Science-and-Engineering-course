'use strict';

Object.assign(SESSION_DEEP, {
  31: {
    stage1: {
      commentary: [
        'Frontier foundation models are best understood not as lists of isolated architectural tricks, but as **Pareto-optimal equilibria of hardware–algorithm co-design** under a specific cluster’s compute, HBM, and interconnect constraints. When DeepSeek-V3 commits to Multi-Head Latent Attention (MLA), 256-expert fine-grained MoE, fine-grained blockwise FP8, Multi-Token Prediction (MTP), and DualPipe simultaneously, no single choice stands alone: FP8 doubles Tensor Core FLOP/s on Hopper H800s, which shifts the bottleneck onto H800’s export-throttled 400 GB/s NVLink; DualPipe and node-limited routing then hide Expert Parallelism (EP) All-to-All communication completely behind bidirectional 1F1B compute chunks, while MLA collapses the per-token KV footprint by $\\approx 93\\%$ so serving batches remain large enough to keep sparse experts compute-bound during decode.',
        'By contrast, **Qwen3** and **Gemma-3** solve different objective functions on different hardware ecosystems. Qwen3 prioritizes deployment universality and multi-stage data scale ($36\\text{T}$ tokens across dense and MoE checkpoints up to 235B-A22B), intentionally retaining standard GQA + QK-Norm so every downstream serving runtime (vLLM, SGLang, TensorRT-LLM, edge quantizers) works out of the box without custom absorbed-MLA kernels, while moving architectural innovation into unified `/think` vs `/no_think` budget control and strong-to-weak on-policy distillation. Gemma-3 (and Llama-4’s 3:1 iRoPE) attack the exact same $128\\text{K}$ KV-cache wall without changing the GQA kernel at all: interleaving 5 local sliding-window layers ($W=1024$) per 1 global attention layer bounds KV growth on $83\\%$ of layers to $O(W)$, accepting a structural trade-off between universal full-context routing and kernel simplicity.',
        'The researcher’s central discipline in this session is **quantitative forensic auditing**. Technical reports are simultaneously scientific disclosures and marketing documents: they report headline GPU-hours, active parameter counts, and cherry-picked benchmarks while routinely omitting ablation dead-ends, prefill/long-context MFU drops, and total R&D cluster burn. Building an exact first-principles conservation calculator turns marketing claims into falsifiable physical equations linking parameter counts, token throughput, interconnect bandwidth, and peak silicon FLOP/s.'
      ],
      resources: [
        { ref: 'jax_scaling_book', note: 'Study the roofline and 3D/MoE communication chapters to connect silicon FLOP/s, HBM bandwidth, and interconnect ceilings directly to architectural choices.' },
        { ref: 'hf_ultrascale', note: 'Review the 5D parallelism and EP All-to-All overlap sections to see how DualPipe and communication hiding work in practice.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Start by dissecting the **Model FLOPs Utilization (MFU)** conservation identity: $\\mathrm{MFU} = \\frac{6 N_{\\mathrm{active}} D_{\\mathrm{step}}}{T_{\\mathrm{step}} N_{\\mathrm{GPUs}} P_{\\mathrm{peak}}}$. Here $6 N_{\\mathrm{active}}$ captures the $2 N_{\\mathrm{active}}$ forward GEMM FLOPs plus $4 N_{\\mathrm{active}}$ backward GEMM FLOPs (activation gradients + weight gradients) per token, excluding attention’s $O(L^2 d)$ term (which adds $12 L_{\\mathrm{ctx}} n_{\\mathrm{layers}} d_{\\mathrm{model}}$ FLOPs/token and becomes non-negligible at $L=128\\text{K}$) and excluding embedding/LM-head vs MTP head accounting unless explicitly enumerated. Notice why the denominator $P_{\\mathrm{peak}}$ is a classic trap in cross-paper comparisons: an H800 delivers $989\\text{ TFLOP/s}$ dense BF16 but $1979\\text{ TFLOP/s}$ dense FP8 (before Hopper FP8 promotion/accumulation overheads that cap realistic kernel ceilings near $\\sim 1500\\text{ TFLOP/s}$). DeepSeek-V3’s $2.788\\text{M}$ H800 GPU-hours across $14.8\\text{T}$ tokens at $N_{\\mathrm{active}} = 37\\text{B}$ implies $C \\approx 3.286 \\times 10^{24}\\text{ FLOPs}$ and $327\\text{ TFLOP/s}$ sustained per GPU—roughly $22\\%$ of realistic FP8 peak or $33\\%$ of BF16 peak—proving physical consistency even at $\\mathrm{EP}=64, \\mathrm{PP}=16$.',
        'Next, dissect the **Expert Parallelism All-to-All communication volume**: $\\mathrm{Bytes/tok} = 2 \\cdot k_{\\mathrm{active}} \\cdot d_{\\mathrm{model}} \\cdot b_{\\mathrm{act}} \\cdot \\frac{\\mathrm{EP}-1}{\\mathrm{EP}}$. The leading factor of $2$ accounts for dispatch (sending each token’s hidden state $h \\in \\mathbb{R}^{d_{\\mathrm{model}}}$ to its $k_{\\mathrm{active}}$ selected routed experts) plus combine (returning the weighted expert outputs back to the originating rank); $b_{\\mathrm{act}}$ is the wire precision ($1\\text{ byte}$ for FP8 dispatch vs $2\\text{ bytes}$ for BF16 combine—note DeepSeek-V3 dispatches in FP8 and combines in BF16 for numerical stability!). The factor $(\\mathrm{EP}-1)/\\mathrm{EP}$ removes local-rank traffic, and node-limited routing (capping each token to at most $M=4$ nodes out of $8$ in an EP=64 group) bounds expensive cross-node InfiniBand traffic strictly below intra-node NVLink traffic so DualPipe can overlap it completely inside the attention + dense-MLP compute shadow.',
        'Finally, dissect **KV-cache scaling across MLA vs GQA vs Sliding-Window hybrids** at sequence length $L$ and precision $b_{\\mathrm{kv}}$. Standard GQA with $n_{\\mathrm{kv}}$ heads of dimension $d_h$ across $N_L$ layers consumes $2 N_L n_{\\mathrm{kv}} d_h L b_{\\mathrm{kv}}$ bytes per sequence. DeepSeek-V3’s MLA replaces explicit $(K, V)$ storage with a single compressed latent $c_t^{KV} \\in \\mathbb{R}^{d_c}$ ($d_c = 512$) plus one decoupled RoPE key $k_t^R \\in \\mathbb{R}^{d_r}$ ($d_r = 64$), consuming only $N_L (d_c + d_r) L b_{\\mathrm{kv}}$ bytes—just $61 \\times 576 \\times 2 \\approx 70.3\\text{ KB/token}$ in BF16 (roughly $9.1\\text{ GB}$ at $L=128\\text{K}$ for a $671\\text{B}$ model!). Gemma-3’s $5:1$ local-global hybrid stores $2 n_{\\mathrm{kv}} d_h b_{\\mathrm{kv}} \\cdot [N_{\\mathrm{local}} \\min(L, W) + N_{\\mathrm{global}} L]$ bytes, collapsing the $L$-linear slope by $6\\times$ whenever $L \\gg W$, whereas Llama-4’s $3:1$ iRoPE interleaves local RoPE layers with global NoPE (no positional encoding) layers to generalize length without RoPE extrapolation artifacts.'
      ],
      resources: [
        { ref: 'deepseek_v3', note: 'Read Sections 2.1–2.4 and 3.1–3.3 for exact MLA dimensions, aux-loss-free MoE bias update, FP8 1x128/128x128 scaling, and DualPipe bubble math.' },
        { ref: 'pku_pdf_memory', note: 'Cross-check activation, KV-cache, and optimizer memory accounting formulas against your autopsy calculator.' },
        { ref: 'pku_pdf_parallel', note: 'Review collective communication volume bounds (All-Reduce, All-to-All, P2P) across TP, PP, and EP topologies.' }
      ]
    },
    stage3: {
      synthesis: [
        'Reading **DeepSeek-V3 (2024)**, **Qwen3 (2025)**, and **Gemma-3 (2025)** side by side reveals a sharp architectural bifurcation in frontier pretraining. DeepSeek-V3 maximizes hardware-specific efficiency via aggressive co-design—willing to rewrite attention kernels (FlashMLA), communication collectives (DeepEP), and FP8 GEMM pipelines (DeepGEMM) to extract maximum capability per dollar on constrained H800 clusters. Qwen3 and Gemma-3 instead optimize for *ecosystem portability and multi-modal/post-training leverage*: Qwen3 bets heavily on $36\\text{T}$ tokens of staged data curation, QK-Norm stability, and on-policy distillation from its flagship MoE into dense 0.6B–32B checkpoints, while Gemma-3 demonstrates that simple $5:1$ local–global attention interleaving plus Pan&Scan vision tiling achieves competitive long-context efficiency on standard TPU/GPU GQA kernels.',
        'Yet all three technical reports leave critical scientific questions unresolved and obscured behind undisclosed engineering details. None publish exact stage-wise domain mixture weights, contamination rates against live reasoning benchmarks, or compute-matched controlled ablations comparing MLA vs $5:1$ Sliding-Window GQA vs GQA+QK-Norm on identical corpora. Moreover, reported training budgets typically reflect only the single final clean run—hiding the massive compute spent on synthetic data generation, failed stability runs, and architecture search—making independent forensic verification essential before adopting any headline design choice.'
      ],
      paperGuides: {
        qwen3: 'Focus on Section 2 (Architecture: GQA + QK-Norm, dense 0.6B–32B vs MoE 30B-A3B and 235B-A22B without shared experts), Section 3 (3-stage 36T-token pretraining curriculum and 32K/128K RoPE base scaling), and Section 4 (4-stage post-training, unified /think vs /no_think budget control, and Strong-to-Weak On-Policy Distillation in Table/Section 4.3). Scrutinize whether Qwen3 provides compute-matched ablations justifying dropping shared experts or comparing on-policy distillation against direct RL on small dense models.',
        gemma3: 'Read Section 2 (Architecture: 5:1 local-to-global attention interleaving with $W=1024$, QK-Norm replacing soft-capping, RoPE $\\theta=10\\text{k}$ local vs $1\\text{M}$ global, and SigLIP Pan&Scan vision encoder), Section 3 (Pretraining 2T–14T tokens + logit distillation), and Figure/Table on KV-cache memory reduction at 128K. Scrutinize long-context needle-in-a-haystack and multi-hop retrieval ablations: check whether $5:1$ local interleaving loses fidelity on dense cross-document aggregation compared to full global attention.'
      },
      resources: [
        { ref: 'qwen3_tech', note: 'Inspect Qwen3’s architecture table and on-policy distillation KL formulation to compare against DeepSeek-V3’s systems-heavy design.' },
        { ref: 'gemma3_tech', note: 'Examine the 5:1 local-to-global KV memory plots and QK-Norm stability analysis.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/eval/autopsy_calculator.py`, structure the forensic auditor around two clean dataclasses—`FrontierArchSpec` (capturing `attn_type` in `{"gqa", "mla", "sw_hybrid"}`, layer counts, `n_kv_heads`, `head_dim`, `d_c`, `d_r`, `window_size`, `local_to_global_ratio`, MoE routing counts `n_routed`, `n_shared`, `top_k`, and `ep_size`) and `HardwareSpec` (FP8/BF16 peak TFLOP/s, HBM capacity/bandwidth, NVLink/IB bandwidth). Separating architectural invariants from silicon parameters lets you sweep the exact same model across H800, A100, and single-GPU RTX 4090 (24 GB) targets without duplicating formulas.',
        'Pay special attention to three accounting subtleties that routinely break naive calculators: (1) distinguish **active non-embedding parameters** from **total parameters** (counting routed FFN weights once per expert in total, `top_k + n_shared` times in active, and tracking whether vocab embeddings + MTP heads are included); (2) compute KV-cache bytes per layer type (`min(L, W)` for sliding-window layers vs `L` for global/MLA layers) AND add a prefill activation peak check (`batch * L * d_model * b_act`) so you do not overestimate feasible batch size at $L=128\\text{K}$; (3) enforce a hard physical conservation assertion flagging any claimed GPU-hour figure whose implied sustained TFLOP/s exceeds $100\\%$ of `hw.peak_tflops`.',
        'Once `audit_model_footprint` reproduces DeepSeek-V3 ($\\approx 37\\text{B}$ active, $\\approx 671\\text{B}$ total, $\\approx 70.3\\text{ KB/tok}$ MLA KV, $\\approx 327\\text{ TFLOP/s}$ implied on $2.788\\text{M}$ H800-hrs) and Gemma-3 27B’s $5:1$ KV profile, validate its decode arithmetic-intensity predictions empirically against your own W5 `ckpt_mla` vs W2 `ckpt_v0` checkpoints on local GPU memory snapshots.'
      ],
      fullSnippet: `from dataclasses import dataclass
from typing import Dict, Literal


@dataclass(frozen=True)
class FrontierArchSpec:
    name: str
    attn_type: Literal["gqa", "mla", "sw_hybrid"]
    n_layers: int
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_hidden: int
    # MLA fields
    d_c: int = 0
    d_r: int = 0
    # Sliding-window hybrid fields (e.g., Gemma-3 5:1)
    window_size: int = 1024
    local_per_global: int = 0
    # MoE fields
    n_routed: int = 0
    n_shared: int = 0
    top_k: int = 1
    moe_layers: int = 0
    moe_ffn_hidden: int = 0
    vocab_size: int = 129280
    ep_size: int = 1


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_tflops: float          # Effective dense peak in chosen precision
    hbm_gb: float
    hbm_bw_gbs: float
    interconnect_bw_gbs: float  # Intra-node NVLink or PCIe unidirectional


def audit_model_footprint(
    cfg: FrontierArchSpec,
    hw: HardwareSpec,
    seq_len: int = 131072,
    batch: int = 1,
    kv_bytes: int = 2,
    weight_bytes: int = 2,
    act_dispatch_bytes: int = 1,
    act_combine_bytes: int = 2,
    claimed_tokens: float = 0.0,
    claimed_gpu_hours: float = 0.0,
) -> Dict[str, float]:
    # 1. Exact parameter accounting (SwiGLU = 3 matrices per FFN)
    dense_layers = cfg.n_layers - cfg.moe_layers
    attn_params_layer = cfg.d_model * (cfg.n_q_heads + 2 * cfg.n_kv_heads) * cfg.head_dim + cfg.d_model * (cfg.n_q_heads * cfg.head_dim)
    if cfg.attn_type == "mla":
        # Q low-rank + KV compression + up-projections + RoPE + Wo (approx analytical)
        attn_params_layer = cfg.d_model * (cfg.d_c + cfg.d_r) + cfg.n_q_heads * cfg.head_dim * (cfg.d_c * 2 + cfg.d_model)
    dense_ffn = 3 * cfg.d_model * cfg.ffn_hidden
    expert_ffn = 3 * cfg.d_model * cfg.moe_ffn_hidden

    active_non_emb = (
        cfg.n_layers * attn_params_layer
        + dense_layers * dense_ffn
        + cfg.moe_layers * (cfg.n_shared + cfg.top_k) * expert_ffn
    )
    total_non_emb = (
        cfg.n_layers * attn_params_layer
        + dense_layers * dense_ffn
        + cfg.moe_layers * (cfg.n_shared + cfg.n_routed) * expert_ffn
    )
    emb_params = 2 * cfg.vocab_size * cfg.d_model  # untied input + lm_head

    # 2. KV-cache bytes per sequence at seq_len
    if cfg.attn_type == "mla":
        kv_per_seq = cfg.n_layers * (cfg.d_c + cfg.d_r) * seq_len * kv_bytes
    elif cfg.attn_type == "sw_hybrid":
        group = cfg.local_per_global + 1
        n_global = cfg.n_layers // group
        n_local = cfg.n_layers - n_global
        kv_per_tok_layer = 2 * cfg.n_kv_heads * cfg.head_dim * kv_bytes
        kv_per_seq = kv_per_tok_layer * (n_local * min(seq_len, cfg.window_size) + n_global * seq_len)
    else:
        kv_per_seq = cfg.n_layers * 2 * cfg.n_kv_heads * cfg.head_dim * seq_len * kv_bytes

    # 3. EP All-to-All communication bytes per token per MoE layer
    ep_factor = (cfg.ep_size - 1) / cfg.ep_size if cfg.ep_size > 1 else 0.0
    ep_bytes_per_tok_layer = cfg.top_k * cfg.d_model * (act_dispatch_bytes + act_combine_bytes) * ep_factor

    # 4. Single-GPU max concurrent batch (reserving 15% HBM headroom for activations/workspace)
    weight_gb = (total_non_emb + emb_params) * weight_bytes / 1e9
    usable_kv_gb = max(0.0, hw.hbm_gb * 0.85 - weight_gb)
    max_batch = int((usable_kv_gb * 1e9) // max(1, kv_per_seq))

    # 5. Implied MFU forensic audit
    implied_tflops, implied_mfu = 0.0, 0.0
    if claimed_tokens > 0 and claimed_gpu_hours > 0:
        total_flops = 6.0 * (active_non_emb + emb_params) * claimed_tokens
        implied_tflops = total_flops / (claimed_gpu_hours * 3600.0) / 1e12
        implied_mfu = implied_tflops / hw.peak_tflops
        if implied_mfu > 1.0:
            raise ValueError(f"Physical conservation violation: implied MFU={implied_mfu:.2%} > 100%")

    return {
        "active_B": (active_non_emb + emb_params) / 1e9,
        "total_B": (total_non_emb + emb_params) / 1e9,
        "kv_kb_per_tok": (kv_per_seq / max(1, seq_len)) / 1024.0,
        "kv_gb_at_L_batch": (kv_per_seq * batch) / 1e9,
        "ep_kb_per_tok_layer": ep_bytes_per_tok_layer / 1024.0,
        "max_batch_single_gpu": float(max_batch),
        "implied_tflops_per_gpu": implied_tflops,
        "implied_mfu": implied_mfu,
    }`,
      resources: [
        { ref: 'repo_flash_mla', note: 'Inspect FlashMLA’s Hopper memory layout to verify the exact compressed latent (d_c=512, d_r=64) KV buffer stride.' },
        { ref: 'repo_deepep', note: 'Check DeepEP’s FP8 dispatch and BF16 combine kernels to confirm asymmetric wire-precision bytes per token.' }
      ]
    },
    stage5: {
      protocol: [
        'Execute a two-tier experimental protocol: first, run analytical sweeps in `autopsy_calculator.py` across context lengths $L \\in \\{4\\text{K}, 16\\text{K}, 64\\text{K}, 128\\text{K}\\}$ comparing Pure GQA-4 (Qwen3-1.7B scale), 5:1 Sliding-Window Hybrid (Gemma-3 style, $W=1024$), and MLA+MoE (DeepSeek style, $d_c=256, d_r=32$ scaled to 1.5B active) on a 24 GB GPU target (`weight_bytes=0.5` for AWQ-INT4 and `weight_bytes=2` for BF16). A healthy forensic table should show Pure GQA hitting OOM around $B \\le 4\\text{–}6$ at $L=64\\text{K}$ (BF16 KV), whereas both 5:1 Sliding-Window and MLA unlock $B \\ge 20\\text{–}30$ concurrent sequences—a $>4\\times$ KV-capacity expansion—while exposing the crossover where MoE total weight footprint (`total_B * weight_bytes`) eats into the HBM headroom saved by MLA.',
        'Second, ground the analytical model against live GPU measurements using `torch.cuda.max_memory_allocated()` on `ckpt_v0` (GQA) vs `ckpt_mla` (W5) inside `lmse/model/`. Measure steady-state decode latency (TPOT) at $B=1$ and $B=16$ across $L \\in \\{1\\text{K}, 8\\text{K}, 16\\text{K}\\}$ with proper `torch.cuda.synchronize()` warmup barriers. If measured peak VRAM exceeds predicted `weight_gb + kv_gb` by $>20\\%$, inspect PyTorch’s memory snapshot for temporary prefill attention materialization or allocator fragmentation rather than assuming the KV formula is wrong.'
      ],
      resources: [
        { ref: 'pytorch_prof', note: 'Use PyTorch Memory Snapshot to separate steady-state KV cache allocations from transient prefill activation spikes.' },
        { ref: 'horace_brrr', note: 'Apply first-principles bandwidth vs compute roofline reasoning when interpreting B=1 vs B=16 decode latency curves.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 confound in frontier architecture comparisons is **denominator and boundary inconsistency**—comparing "active parameters" with embeddings excluded in one report and included in another, quoting peak decode KV savings while ignoring prefill peak activations, or reporting $3\\%$ lower perplexity for an architecture trained on $2\\times$ more tokens or cleaner data. A ruthless Reviewer #2 will immediately ask: *"Your calculator shows MLA gives $4\\times$ larger max batch at 64K than GQA-4, but did you account for (a) the extra matrix-absorption compute FLOPs when $B$ grows large enough to cross the arithmetic-intensity ridge point, and (b) whether a 5:1 Sliding-Window hybrid loses $>10\\%$ accuracy on multi-document synthesis tasks where global cross-attention is required at early layers?"*',
        'A second critical trap is **single-run cost illusion** in MFU audits. Taking DeepSeek-V3’s $2.788\\text{M}$ H800 GPU-hours or Qwen3’s $36\\text{T}$-token budget at face value confuses *marginal final-run training cost* with *total scientific development cost* (architecture ablations, synthetic teacher rollouts, reward model training, and long-context extension phases where Context Parallelism drops MFU sharply). To survive adversarial review, explicitly tabulate undisclosed report fields (`missing_evidence` column: exact mixture ratios, failed-run burn, benchmark contamination audits, and non-attention FLOP overhead) alongside every verified physical number.'
      ],
      resources: [
        { ref: 'repo_deepgemm', note: 'Inspect FP8 1x128/128x128 group-scaling overhead to see why realistic Hopper FP8 ceilings sit below datasheet 1979 TFLOP/s.' },
        { ref: 'pku_pdf_infer', note: 'Review KV-cache fragmentation and prefill vs decode arithmetic-intensity ridge points.' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Single-GPU 1.5B-Active Long-CoT Reasoner Co-Design**: Combine the two strongest KV-compression mechanisms into a hybrid **3:1 Sliding-Window GQA ($W=2048$) + Global Absorbed-MLA** block inside `lmse/model/`, paired with AWQ-INT4 weights (`lmse/serving/quant.py`) and an MTP-2 self-speculative head. Use `autopsy_calculator.py` first to solve for exact $(d_c, d_r, n_{\\mathrm{experts}}, \\mathrm{top}_k)$ maximizing SLA-constrained Goodput at $L=32\\text{K}$ on a single 24 GB GPU (predicting the exact batch size $B^*$ where decode transitions from weight-bandwidth bound to KV-bandwidth bound).',
        'Next, instantiate a 40M-parameter micro-prototype comparing `{Pure GQA, 5:1 SW-GQA, Pure MLA, 3:1 SW+Global-MLA}` on `data_v1` plus a 16K multi-needle retrieval benchmark. Verify whether replacing only the global $25\\%$ of layers with MLA preserves full-context retrieval while capturing the kernel speed of sliding-window local layers—producing a concrete, hardware-grounded architectural thesis directly extendable to a Track C/D Capstone.'
      ],
      resources: [
        { ref: 'repo_vllm', note: 'Study vLLM’s hybrid KV-cache manager for sliding-window + MLA block allocation.' },
        { ref: 'efficientml_mit', note: 'Cross-reference INT4 weight compression ceilings with KV-cache quantization trade-offs on edge GPUs.' }
      ]
    }
  },

  32: {
    stage1: {
      commentary: [
        'Once post-training scales from short chat responses ($512$ tokens) to **frontier reasoning ($32\\text{K}$–$64\\text{K}$ CoT tokens) and multi-turn agentic loops** (30+ turns of Docker execution, bash debugging, or web search), the systems bottleneck flips completely from backprop FLOPs to **rollout tail latency**. In synchronous on-policy GRPO, a single straggler trajectory that loops for 45 seconds inside a sandbox or hits the 64K token ceiling stalls the entire GPU cluster at a global synchronization barrier—leaving $70\\%$–$85\\%$ of learner GPUs sitting idle waiting for the slowest sample in the batch.',
        'Decoupling rollout actors from learner workers into an **asynchronous RL pipeline** (as pioneered in Kimi k1.5, OpenRLHF, PipelineRL, and AReaL) recovers near-100% GPU utilization, but immediately shatters the core on-policy assumption of PPO/GRPO. Trajectories arriving from the rollout buffer were sampled from a lagged behavior policy $\\pi_{\\theta_{t-\\Delta}}$ that is $\\Delta$ optimizer steps behind the current learner $\\pi_{\\theta_t}$. Without mathematically sound off-policy correction, importance ratios $\\rho_t = \\pi_{\\theta_t} / \\pi_{\\theta_{t-\\Delta}}$ either get clipped to zero gradient (starving learning on rare exploratory reasoning tokens) or explode on low-probability tokens (triggering catastrophic entropy collapse and reward crashes).',
        'Simultaneously, frontier reasoning pipelines confront an algorithmic mirror image of systems waste: **overthinking and unfaithful CoT**. Pure RLVR (DeepSeek-R1-Zero) discovers that long verification chains raise pass rates on hard math, but generalizes that verbosity indiscriminately onto trivial arithmetic (`17 + 25` consuming 1,200 tokens). Comparing DeepSeek-R1’s 4-stage pipeline, Kimi k1.5’s online policy mirror descent + correctness-conditioned length penalty, Qwen3’s explicit thinking-budget control, and RLVE’s adaptive procedural environments reveals how frontier teams balance exploration, token economy, and asynchronous off-policy stability.'
      ],
      resources: [
        { ref: 'repo_verl', note: 'Inspect veRL’s HybridEngine and async rollout controller architecture to see how production RLVR clusters decouple actors from learners.' },
        { ref: 'lilian_reward_hack', note: 'Review length exploitation, sycophancy, and unfaithful CoT failure modes in large-scale reasoning RL.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the **Asynchronous Stale Importance Ratio** $\\rho_t^{(\\Delta)} = \\frac{\\pi_{\\theta_t}(y_t \\mid s_t)}{\\pi_{\\theta_{t-\\Delta}}(y_t \\mid s_t)}$ and the two classic implementation bugs that invalidate async RL. First, if a buggy trainer recomputes `old_logp` using current learner weights $\\theta_t$ (or uses an inconsistent inference engine precision/kernel mismatch between vLLM BF16 rollouts and FSDP learner forward passes), then $\\rho_t$ is artificially forced to $1.0$, silently dropping the importance weight and introducing unbounded off-policy bias. Second, if you faithfully store `logp_behav` from $\\pi_{\\theta_{t-\\Delta}}$ and plug it into standard PPO clipping $\\min(\\rho_t \\hat{A}, \\operatorname{clip}(\\rho_t, 1-\\epsilon, 1+\\epsilon)\\hat{A})$, any token whose probability shifted by $>20\\%$ during the $\\Delta$-step lag has its gradient *completely zeroed out* when $\\hat{A} > 0$ and $\\rho_t > 1+\\epsilon$—precisely discarding the rare, high-leverage reasoning forks (`"Wait, let me double-check..."`) that moved fastest!',
        'Now dissect **Truncated Importance Sampling (TIS / CISPO)**: $\\mathcal{L}_{\\mathrm{CISPO}} = -\\mathbb{E}\\left[\\operatorname{sg}\\!\\left(\\min\\left(\\frac{\\pi_{\\theta_t}(y_t \\mid s_t)}{\\pi_{\\mathrm{behav}}(y_t \\mid s_t)},\\, C\\right)\\right) \\cdot \\hat{A} \\cdot \\log \\pi_{\\theta_t}(y_t \\mid s_t)\\right]$. Notice the subtle algebraic distinction from PPO clipping! In PPO, clipping the surrogate $\\operatorname{clip}(\\rho_t)\\hat{A}$ zeroes $\\nabla_{\\theta_t} \\mathcal{L}$ outside $[1-\\epsilon, 1+\\epsilon]$ because $\\frac{d}{d\\rho} \\mathrm{const} = 0$. In CISPO/TIS, the stop-gradient operator $\\operatorname{sg}(\\cdot)$ wraps the *clamped ratio* while differentiating directly through $\\log \\pi_{\\theta_t}(y_t \\mid s_t)$: every token retains a clean, smooth score-function gradient direction $\\hat{A}\\nabla_{\\theta_t}\\log\\pi_{\\theta_t}$ whose magnitude is safely capped at $C \\approx 2.0\\text{–}5.0$ so low-probability outlier tokens cannot explode variance! Pair this with a KL trust check $D_{\\mathrm{KL}}(\\pi_{\\theta_t} \\| \\pi_{\\theta_{t-\\Delta}}) \\le \\delta_{\\mathrm{safe}}$ (using Schulman’s non-negative $k_3$ estimator) to reject catastrophically stale trajectories.',
        'Next, dissect **Kimi k1.5’s Online Policy Mirror Descent & Length Penalty**: Kimi optimizes the regularized squared regression objective $\\mathcal{L}_{\\mathrm{OPMD}} = \\sum_{i=1}^G \\left(r(x, y_i) - \\bar{r}(x) - \\tau \\log \\frac{\\pi_{\\theta}(y_i \\mid x)}{\\pi_{\\mathrm{ref}}(y_i \\mid x)}\\right)^2$, which drives the log-policy ratio directly toward the centered advantage scaled by $1/\\tau$ without needing a value critic. To cure overthinking without breaking hard-problem exploration, Kimi adds $r_{\\mathrm{len}}(y_i) = \\lambda \\left(0.5 - \\frac{|y_i| - L_{\\min}}{L_{\\max} - L_{\\min}}\\right)$ normalized *strictly within each prompt’s rollout group* and gated so correct trajectories receive the full brevity bonus while incorrect trajectories are penalized only above the group median—guaranteeing the model never learns to rush wrong answers on hard problems just to avoid a flat per-token tax.'
      ],
      resources: [
        { ref: 'deepseek_r1', note: 'Read Sections 2.2–2.4 and 4 to trace the exact 4-stage pipeline (Cold-Start → RLVR → Rejection Sampling → General RL) and why PRM/MCTS failed.' },
        { ref: 'pku_pdf_align', note: 'Review importance sampling variance, KL trust regions, and policy-gradient off-policy correction derivations.' },
        { ref: 'repo_openrlhf', note: 'Study OpenRLHF’s Ray-based async actor–learner queue and stale-weight synchronization hooks.' }
      ]
    },
    stage3: {
      synthesis: [
        'Comparing **DeepSeek-R1 (2025)**, **Kimi k1.5 (2025)**, and **RLVE (Zeng et al., 2026)** traces the rapid maturation of reasoning RL from static benchmark curricula to fully dynamic, asynchronous training systems. DeepSeek-R1 proved that pure outcome-verified RLVR elicits emergent self-reflection and verification without step-level supervision, yet had to wrap RLVR inside a 4-stage pipeline with cold-start SFT and rejection sampling to fix readability, language mixing, and general-chat degradation. Kimi k1.5 pushed the algorithmic and systems frontier simultaneously: replacing clipped PPO with online mirror descent, decoupling long-context rollouts via partial-rollout replay buffers, and introducing Long-to-Short distillation/model-merging to recover concise inference.',
        'RLVE (2026) confronts the next looming bottleneck once async RL pipelines are fast enough to saturate static datasets: **prompt exhaustion and zero-variance GRPO batches**. When a policy solves $100\\%$ of easy prompts or $0\\%$ of hard prompts in a group of $G$ rollouts, group advantage $\\hat{A}_i = r_i - \\bar{r}$ collapses to identically zero, wasting compute. By dynamically adjusting procedural verifiable environment parameters to hold pass rates near $50\\%$, RLVE maximizes gradient signal density—yet opens a deep tension with catastrophic forgetting of baseline tasks and degenerate "impossible" procedural instances that waste rollout budgets.'
      ],
      paperGuides: {
        kimi_k15: 'Read Section 2.3 (Online Policy Mirror Descent objective and KL regularization), Section 2.4 (Length Penalty formula and phased activation after accuracy stabilizes), Section 2.5 (Partial Rollouts and asynchronous systems architecture for 128K CoT), and Section 3 (Long-to-Short transfer via model merging, shortest-rejection sampling, and DPO). Scrutinize whether Long-to-Short transfer preserves worst-case hard-problem accuracy or quietly trades away deep self-correction on competition-level items.',
        rlve: 'Read the adaptive environment parameterization section, the difficulty-controller update rule targeting intermediate pass rates, and the empirical comparisons against static verifiable datasets and dynamic sampling (DAPO). Scrutinize how RLVE detects unsolvable/buggy procedural instances vs genuinely hard ones, and check whether training exclusively on the moving $50\\%$ frontier induces regression on previously mastered easier regimes.'
      },
      resources: [
        { ref: 'qwen3_tech', note: 'Compare Qwen3’s explicit thinking-budget control against Kimi k1.5’s Long-to-Short transfer for curing overthinking.' },
        { ref: 'cs336_vid_align', note: 'Review post-training RL variance, off-policy drift, and verifier-driven scaling dynamics.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/agent_rl/async_staleness.py`, extend your W13/W15 `GRPOTrainer` with a deterministic **Lag-Buffer Simulator** that stores a FIFO ring buffer of historical actor state dicts (or parameter snapshots) indexed by step $t - \\Delta$. When generating rollouts at learner step $t$, sample from actor $\\theta_{t-\\Delta}$, explicitly record the behavior policy’s token-level log-probabilities `logp_behav` produced *by that lagged actor*, and pass `(tokens, rewards, adv, logp_behav, mask)` to the learner. Crucially, assert bit-for-bit parity with synchronous W13 `GRPOTrainer` at $\\Delta = 0$ (`max_abs_diff < 1e-6`) before running any lagged sweep.',
        'To prevent silent numerical explosions at high lag $\\Delta \\in \\{4, 8\\}$, compute the log-ratio `delta_logp = (logp_curr - logp_behav).clamp(-20.0, 20.0)` in FP32 before exponentiating, and log four diagnostic scalars on every optimizer step: (1) `kl_stale_k3` $= \\mathbb{E}[e^{-\\Delta\\log p} + \\Delta\\log p - 1]$ measuring exact drift between learner and behavior policy, (2) `clip_frac` (fraction of response tokens outside $[1-\\epsilon_{\\mathrm{low}}, 1+\\epsilon_{\\mathrm{high}}]$), (3) `ess_ratio` (effective sample size $(\\sum \\rho_i)^2 / (N \\sum \\rho_i^2)$ diagnosing importance-weight degeneracy), and (4) `dropped_traj_frac` when KL-gating rejects overly stale stragglers.',
        'Include both **Standard Stale PPO-Clip** and **CISPO/TIS + KL-Gate** inside the exact same loss module so your ablation sweeps swap only a single flag while keeping rollout buffers, straggler delay distributions (e.g., log-normal generation lengths), and prompt orderings identically paired across runs.'
      ],
      fullSnippet: `import copy
from collections import deque
from typing import Deque, Dict, Tuple
import torch


class LaggedActorRing:
    """Deterministic FIFO snapshot ring simulating Delta-step async rollout lag."""

    def __init__(self, model: torch.nn.Module, max_lag: int):
        self.max_lag = max_lag
        self.ring: Deque[Dict[str, torch.Tensor]] = deque(maxlen=max_lag + 1)
        self.push(model)

    @torch.no_grad()
    def push(self, model: torch.nn.Module) -> None:
        snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.ring.append(snap)

    def get_lagged_state(self, lag: int) -> Dict[str, torch.Tensor]:
        idx = max(0, len(self.ring) - 1 - lag)
        return self.ring[idx]


def async_grpo_step_loss(
    logp_curr: torch.Tensor,      # [B, T] current learner log-probs (grad enabled)
    logp_behav: torch.Tensor,     # [B, T] TRUE lagged actor log-probs (no grad)
    adv: torch.Tensor,            # [B] group-relative advantage
    mask: torch.Tensor,           # [B, T] response-only mask (0 on prompt & <obs>)
    mode: str = "tis",            # "ppo_clip" | "tis" | "tis_kl_gate"
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    is_cap: float = 2.0,
    kl_gate_max: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    # FP32 log-ratio prevents exp overflow under severe staleness
    log_ratio = (logp_curr.float() - logp_behav.float().detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    m = mask.float()
    tok_count = m.sum().clamp_min(1.0)

    # Schulman k3 non-negative KL(curr || behav) per trajectory
    # Note: E_{y~behav}[ratio - log_ratio - 1] >= 0 pointwise
    kl_tok = (torch.exp(-log_ratio) + log_ratio - 1.0).detach()
    traj_kl = (kl_tok * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
    traj_accept = (traj_kl <= kl_gate_max).float() if mode == "tis_kl_gate" else torch.ones_like(traj_kl)
    eff_mask = m * traj_accept.unsqueeze(-1)
    eff_toks = eff_mask.sum().clamp_min(1.0)

    adv_tok = adv.float().unsqueeze(-1)
    if mode == "ppo_clip":
        unclipped = ratio * adv_tok
        clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv_tok
        loss = -(torch.minimum(unclipped, clipped) * eff_mask).sum() / eff_toks
    else:
        # CISPO / Truncated Importance Sampling: cap ratio weight, preserve logp gradient
        w_is = ratio.detach().clamp(max=is_cap)
        loss = -(w_is * adv_tok * logp_curr.float() * eff_mask).sum() / eff_toks

    with torch.no_grad():
        clipped_mask = ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)).float() * m
        w_active = ratio.detach()[m > 0.5]
        ess = float((w_active.sum() ** 2) / (w_active.numel() * (w_active ** 2).sum().clamp_min(1e-12))) if w_active.numel() else 1.0
        metrics = {
            "kl_stale_k3": float((kl_tok * m).sum() / tok_count),
            "clip_frac": float(clipped_mask.sum() / tok_count),
            "max_ratio": float(w_active.max().item()) if w_active.numel() else 1.0,
            "ess_ratio": ess,
            "traj_accept_rate": float(traj_accept.mean().item()),
        }
    return loss, metrics`,
      resources: [
        { ref: 'repo_trl', note: 'Cross-check token-level masking and log-prob alignment conventions against TRL’s GRPOTrainer.' },
        { ref: 'repo_search_r1', note: 'Verify that multi-turn <obs> tokens remain masked out of both the CISPO loss and the staleness KL metric.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a controlled **Staleness Phase-Diagram Sweep** on your frozen W13/W15 reasoning or agent environment across lag $\\Delta \\in \\{0, 2, 4, 8\\}$ and three algorithmic regimes: `{Vanilla Stale PPO-Clip, CISPO/TIS (C=2.0), CISPO/TIS + KL-Gate (delta=0.15)}`, matched on total generated rollout tokens. On healthy runs at $\\Delta=0$, expect `kl_stale_k3` $\\approx 0$, `clip_frac` $< 5\\%$, and `ess_ratio` $> 0.90$. As $\\Delta$ increases to $4\\text{–}8$, watch for the sharp **breakdown cliff**: vanilla PPO-Clip typically exhibits `clip_frac` spiking past $25\\%$–$40\\%$ followed by entropy collapse and reward divergence, whereas CISPO/TIS keeps `ess_ratio` healthy and maintains reward accuracy within $1\\text{–}2\\text{ pp}$ of sync $\\Delta=0$ up to $2\\text{–}4\\times$ larger lag.',
        'Measure **wall-clock efficiency separately from sample efficiency** by simulating realistic heavy-tailed straggler rollouts (e.g., $10\\%$ of trajectories taking $4\\times$ longer than the median). Plot Accuracy vs *Total Rollout Tokens* (sample efficiency) right next to Accuracy vs *Simulated Cluster GPU-Minutes* (wall-clock throughput), so you explicitly expose the Pareto frontier between sync barrier waste and off-policy staleness tax. Finally, run a 20-prompt **Unfaithful CoT Hint Audit**: inject a subtle misleading cue (e.g., `"A colleague thinks the answer is 42"`) into prompts the model otherwise solves, and score (a) how often the final answer flips to the hint and (b) how often the CoT explicitly admits using the hint vs fabricating a post-hoc justification.'
      ],
      resources: [
        { ref: 'thu_a3', note: 'Compare your post-training telemetry curves (KL, entropy, response length) against Tsinghua Assignment 3 alignment diagnostics.' },
        { ref: 'cs336_s5', note: 'Cross-check RLVR evaluation harnesses and log-prob parity unit tests.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in async RL papers is **hidden learner–actor engine mismatch** masquerading as algorithmic staleness. Even at $\\Delta = 0$, running BF16 vLLM/FlashAttention rollouts while computing learner log-probs in FP32 or with different RoPE/padding kernels creates a baseline importance ratio drift ($\\rho \\neq 1.0$) that explodes on long 16K–64K sequences (where tiny logit perturbations compound across tokens). Reviewer #2 will immediately check your $\\Delta=0$ sanity log: if `kl_stale_k3` at $\\Delta=0$ is not strictly $< 10^{-5}$ (or explicitly measured and separated from $\\Delta$-lag drift), every claim about off-policy staleness tolerance is confounded by numerical engine divergence.',
        'A second severe critique targets **throughput claims that ignore discarded rollouts**. If `tis_kl_gate` drops $35\\%$ of stale trajectories to preserve reward stability, plotting accuracy against *learner optimizer steps* hides the fact that $35\\%$ of rollout GPU compute was thrown in the trash! Always plot accuracy against **total generated rollout tokens (including dropped/stale trajectories)** and report net accuracy-per-GPU-minute so any async speedup is proven honest end-to-end.'
      ],
      resources: [
        { ref: 'repo_verl', note: 'Inspect veRL’s actor–learner weight-sync precision checks to understand inference-vs-training logprob mismatch.' },
        { ref: 'lilian_agents', note: 'Review multi-turn agent failure modes and trajectory-level credit assignment pitfalls.' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Per-Trajectory KL-Gated Async Acceptance + In-Flight Partial Rollout Rescue**: Rather than enforcing a rigid step-lag cap $\\Delta_{\\max}$ (which discards perfectly valid stragglers during late-stage low-LR training and accepts dangerously drifted rollouts during volatile early steps), implement **Adaptive KL-Weighted Async Acceptance** where each arriving trajectory $y_i$ receives a continuous smooth weight $w_i = \\exp(-\\gamma \\cdot D_{\\mathrm{KL}}(\\pi_{\\theta_t} \\| \\pi_{\\mathrm{behav}}; y_i))$ inside the CISPO batch loss, combined with Kimi-style **partial-rollout continuation** (pausing stragglers at token $T_{\\mathrm{cut}}$ and resuming generation under refreshed weights $\\theta_t$, masking per-segment `logp_behav` accurately).',
        'Benchmark `{Sync Delta=0, Fixed-Cap Delta=4, Adaptive KL-Weighted Async, Partial-Rollout Continuation}` on your W15 multi-turn `AgentEnv` with injected 5x tool-latency stragglers. Measure whether per-trajectory KL weighting recovers $>90\\%$ of straggler compute with zero collapse—yielding a crisp systems–RL contribution directly suitable for a Track A Capstone.'
      ],
      resources: [
        { ref: 'repo_openrlhf', note: 'Reference OpenRLHF’s async queue hooks to structure partial-rollout continuation cleanly.' },
        { ref: 'deepseek_r1', note: 'Re-read DeepSeek-R1’s RLVR training dynamics to calibrate early-vs-late step KL drift schedules.' }
      ]
    }
  },

  33: {
    stage1: {
      commentary: [
        'Softmax Attention dominates language modeling because its KV cache is a **non-parametric associative memory** that grows $O(L)$ with sequence length, guaranteeing lossless verbatim retrieval of any past token across arbitrary distances at the cost of $O(L^2)$ prefill compute and $O(L)$ decode memory bandwidth. Linear Attention and State Space Models invert this trade-off—compressing the entire prefix into a fixed-size matrix state $S_t \\in \\mathbb{R}^{d_v \\times d_k}$ for $O(L)$ prefill and $O(1)$ decode memory—yet crash head-first into an information-theoretic **finite state-capacity wall** whenever a task requires storing more orthogonal key–value bindings than the state rank $d_k$ can hold.',
        'The 2024–2025 breakthrough wave (**Mamba-2 SSD**, **Gated DeltaNet**, **Titans / Test-Time Training**, and **Native Sparse Attention**) attacks this wall from two complementary directions. First, **fast-weight online optimization** (DeltaNet, TTT, Titans) realizes that vanilla linear attention fails prematurely not just because $S_t$ is finite, but because additive accumulation $S_t = S_{t-1} + v_t k_t^\\top$ *never erases stale bindings*, drowning signal in key-collision interference. Reinterpreting recurrent state updates as online gradient descent on an internal associative loss $\\frac{1}{2}\\|M(k_t) - v_t\\|_2^2$ introduces selective Householder erasure (DeltaNet) and nonlinear MLP memory with surprise momentum (Titans), pushing compressed-state recall right up to its algebraic capacity limit.',
        'Second, **hardware-aligned sparsity and hybrid architectures** accept the capacity theorem instead of fighting it: **3:1 Hybrid models** (3 Gated DeltaNet layers per 1 full Softmax Attention layer, as in Qwen3-Next / Jamba / Samba lineages) get $4\\times$ KV-cache reduction and strong recurrent state-tracking while preserving exact unbounded needle recall in the Softmax layers, whereas DeepSeek’s **Native Sparse Attention (NSA)** keeps exact Softmax semantics while co-designing a 3-branch trainable block-sparse pattern aligned to Tensor Core SRAM tiles and GQA head groups.'
      ],
      resources: [
        { ref: 'repo_fla', note: 'Explore flash-linear-attention’s Triton kernels for Mamba-2, Gated DeltaNet, and NSA to see how chunkwise parallelization hits Tensor Cores.' },
        { ref: 'lilian_transformer', note: 'Review the linear attention, SSM, and sparse-attention taxonomy to contextualize the 2024–2025 sequence-mixer evolution.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Start with **Mamba-2’s Structured State Space Duality (SSD)**: a scalar-decay recurrence $h_t = a_t h_{t-1} + b_t x_t, \\; y_t = c_t^\\top h_t$ unrolls into $Y = (L \\odot (C B^\\top)) X$ where $L_{ij} = \\prod_{k=j+1}^i a_k$ for $i \\ge j$ and $0$ otherwise. This matrix $L$ is **1-semiseparable** (every sub-block strictly below the diagonal has rank 1!). Partitioning the sequence into chunks of length $Q$ decomposes the output into an **intra-chunk quadratic matmul** ($O(L Q d)$ on Tensor Cores) plus an **inter-chunk recurrent state scan** across only $L/Q$ chunk boundaries—turning a memory-bound sequential scan into $>70\\%$ MFU matmuls without losing $O(1)$ recurrent decode.',
        'Next, derive **Gated DeltaNet** directly from 1 step of weight-decayed online gradient descent on the instantaneous memory reconstruction objective $\\ell_t(S) = \\frac{1}{2}\\|S k_t - v_t\\|_2^2$. Taking the matrix gradient $\\nabla_S \\ell_t(S) = (S k_t - v_t) k_t^\\top$ and applying exponential forget gate $\\alpha_t \\in (0, 1)$ with step size $\\beta_t \\in (0, 2)$ gives $S_t = \\alpha_t S_{t-1} - \\beta_t (\\alpha_t S_{t-1} k_t - v_t) k_t^\\top = \\alpha_t S_{t-1}(I - \\beta_t k_t k_t^\\top) + \\beta_t v_t k_t^\\top$, with readout $o_t = S_t q_t$. Examine the transition operator $H_t = I - \\beta_t k_t k_t^\\top$: when keys are **L2-normalized** ($\\|k_t\\|_2 = 1$), $H_t$ has eigenvalue $1 - \\beta_t$ along direction $k_t$ and eigenvalue $1$ on the orthogonal complement $k_t^\\perp$! Thus at $\\beta_t = 1$, $H_t$ is an exact orthogonal projection erasing whatever stale value was previously bound to $k_t$ without disturbing any orthogonal keys; at $\\beta_t = 2$, $H_t$ is a true **Householder reflection** (enabling parity/state-tracking tasks that nonnegative-eigenvalue SSMs like Mamba-2 cannot express!). Crucially, if keys are NOT L2-normalized and $\\beta_t \\|k_t\\|_2^2 > 2$, the eigenvalue $1 - \\beta_t \\|k_t\\|_2^2 < -1$, causing exponential state explosion!',
        'To train Gated DeltaNet in parallel on Tensor Cores despite data-dependent transition matrices $H_t = I - \\beta_t k_t k_t^\\top$, apply the classic numerical-linear-algebra **WY Representation** of products of Householder-like matrices: within a chunk of $C$ steps, $\\prod_{t=1}^C (I - \\beta_t k_t k_t^\\top) = I - W_{[c]} K_{[c]}^\\top$, where the $C \\times C$ triangular solve $(I + \\operatorname{strictLower}(\\mathrm{diag}(\\beta) K K^\\top))^{-1}$ computes modified values $U_{[c]}$ and keys $W_{[c]}$ in parallel! Meanwhile, **Titans** generalizes $S_t k_t$ to a nonlinear 2-layer MLP $M_t(k_t)$ updated with surprise-driven momentum $S_t^{\\mathrm{mom}} = \\eta_t S_{t-1}^{\\mathrm{mom}} - \\theta_t \\nabla_M \\ell(M_{t-1}; k_t, v_t)$, while **Native Sparse Attention (NSA)** stays inside Softmax Attention via $o_t = \\sum_{c \\in \\{\\mathrm{cmp, slc, win}\\}} g_t^c \\operatorname{Attn}(q_t, \\tilde{K}_t^c, \\tilde{V}_t^c)$, enforcing that all query heads inside a GQA group share identical Top-$k$ selected KV blocks so Tensor Cores load contiguous SRAM tiles rather than scattered random tokens.'
      ],
      resources: [
        { ref: 'repo_mamba', note: 'Study Mamba-2’s `ssd_minimal_discrete` reference implementation to verify chunkwise intra- vs inter-chunk algebra.' },
        { ref: 'repo_fla', note: 'Inspect `chunk_gated_delta_rule` in flash-linear-attention to see the exact WY-transform triangular solve.' },
        { ref: 'pku_pdf_flash', note: 'Contrast SRAM tile loading in FlashAttention against NSA’s GQA-aligned block-sparse SRAM tiling.' }
      ]
    },
    stage3: {
      synthesis: [
        'Across **Mamba-2 (2024)**, **Gated DeltaNet (2025)**, **Titans (2025)**, and **Native Sparse Attention (2025)**, the central scientific arc is the convergence of sequence modeling with **online memory optimization and hardware-aware block structure**. Mamba-2 unified SSMs and masked linear attention via SSD but remained constrained by diagonal/scalar decay—weak at selective overwrite and negative-eigenvalue state tracking (e.g., modular parity). Gated DeltaNet solved both by introducing rank-1 Householder erasure $(I - \\beta_t k_t k_t^\\top)$ with chunkwise WY parallelization, while Titans pushed the memory capacity further using deep nonlinear MLP weights updated via gradient surprise.',
        'Yet comparing these recurrent mixers directly against DeepSeek’s **NSA** sharpens the fundamental divide: no fixed-size compressed state (whether matrix $S_t$ or 2-layer MLP $M_t$) can guarantee lossless verbatim retrieval of $N_{\\mathrm{kv}} \\gg \\mathrm{params}(M)$ arbitrary facts—a regime where NSA’s hardware-aligned sparse Softmax wins cleanly at $64\\text{K}$+ context. Conversely, pure Softmax and NSA lack persistent recurrent state evolution for long algorithmic state tracking (e.g., $A_5$ group composition or multi-step automata) where DeltaNet’s negative eigenvalues shine—explaining why modern frontier architectures increasingly converge on **Hybrid Recurrent + Sparse/Full Softmax** stacks.'
      ],
      paperGuides: {
        mamba2: 'Read Section 3 (Structured State Space Duality theorem proving equivalence of scalar-decay SSMs and 1-semiseparable masked linear attention), Section 6 (Chunkwise SSD algorithm and Tensor Core FLOP breakdown), and the MQAR / synthetic recall benchmarks in Section 7. Scrutinize where pure Mamba-2 lags Transformers on associative recall and how hybrid Mamba-2+Attention ratios close the gap.',
        gated_deltanet: 'Read Section 2 (Unifying Mamba-2 gating $\\alpha_t$ with Delta Rule erasure $(I - \\beta_t k_t k_t^\\top)$), Section 3 (Hardware-efficient chunkwise WY-representation and triangular solve), and Tables 1–3 (MQAR, S-NIAH retrieval, language modeling perplexity, and 3:1 hybrid comparisons). Scrutinize the ablation separating short causal `conv1d`, L2 key normalization, $\\alpha_t$ forget gating, and $\\beta_t$ delta erasure.',
        titans: 'Read Section 3 (Long-Term Neural Memory updated via test-time gradient descent with surprise momentum and weight-decay forgetting) and Section 4 (Three architectural variants: MAC Memory-as-Context, MAG Memory-as-Gate, MAL Memory-as-Layer). Scrutinize the training wall-clock throughput overhead of computing per-chunk MLP gradients during forward passes and whether MAC’s win on 2M-token BABILong relies heavily on its persistent Softmax attention window.',
        nsa: 'Read Section 3 (Three-branch sparse attention: coarse compression, dynamic Top-k block selection, and sliding window), Section 3.3 (Kernel design explaining why sharing selected blocks across all heads in a GQA group is essential for HBM-to-SRAM arithmetic intensity), and Section 4 (64K needle retrieval, reasoning benchmarks, and actual wall-clock forward/backward speedups over FlashAttention-2). Scrutinize whether NSA’s dynamic selection degrades when critical tokens are scattered sparsely across dozens of blocks rather than clustered.'
      },
      resources: [
        { ref: 'cs336', note: 'Review the linear attention and hybrid sequence-mixer seminar slides for complexity comparisons across L=4K..128K.' },
        { ref: 'deepseek_v3', note: 'Compare MLA’s dense low-rank KV compression against NSA’s trainable block-sparse full-rank KV selection.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/model/deltanet_ttt.py`, implement `GatedDeltaNetMixer` adhering strictly to your Week 2 `SequenceMixer` contract (`forward(x, kv_cache=None) -> (out, next_state)`) so it drops straight into `TransformerLM` with zero changes to embeddings, RoPE handling, or the training loop. Project input $x$ to $(q, k, v)$ plus scalar head gates $\\alpha_t = \\sigma(W_\\alpha x_t) \\in (0, 1)$ and $\\beta_t = \\sigma(W_\\beta x_t) \\in (0, 1)$ (or $2\\sigma(\\cdot)$ if testing Householder reflections for parity tasks!), apply optional short depthwise causal `conv1d` ($k=4$) + SiLU, and **strictly L2-normalize** $q_t, k_t$ (`F.normalize(..., dim=-1, eps=1e-6)`) before updating $S_t \\in \\mathbb{R}^{B \\times H \\times d_v \\times d_k}$.',
        'Implement both the **token-by-token recurrent update** (used for $O(1)$-memory autoregressive decode and unit verification) and a **chunkwise WY-parallel forward pass** (for fast training on sequences $L \\ge 256$). In the recurrent path, compute the rank-1 erasure cleanly via `v_old = torch.einsum("bhvk,bhk->bhv", S, k_t)` followed by `S = alpha_t * S + torch.einsum("bhv,bhk->bhvk", beta_t * (v_t - alpha_t * v_old), k_t)` — notice this avoids ever materializing the $d_k \\times d_k$ matrix $(I - \\beta_t k_t k_t^\\top)$ explicitly, saving $O(d_k^2)$ extra work per step!',
        'Pair the module with two mandatory invariant tests inside the same file: (1) a **2-write selective-overwrite unit test** (`k -> v1`, then `k -> v2`) confirming `GatedDeltaNetMixer` retrieves `v2` cleanly while vanilla linear attention returns `v1 + v2`, and (2) a **recurrent-vs-chunkwise parity check** (`max_abs_diff < 1e-4` in FP32) plus a spectral-norm stability check over $T=4096$ random steps.'
      ],
      fullSnippet: `import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class GatedDeltaNetMixer(nn.Module):
    """Drop-in SequenceMixer implementing Gated DeltaNet with O(1) recurrent state."""

    def __init__(self, d_model: int, n_heads: int, use_short_conv: bool = True, beta_scale: float = 1.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.beta_scale = beta_scale  # 1.0 => projection erasure; 2.0 => Householder reflection

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_norm = nn.RMSNorm(self.d_head)

        self.use_short_conv = use_short_conv
        if use_short_conv:
            self.conv_q = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.conv_k = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.conv_v = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)

        # Initialize alpha bias positive (~0.95 retention) so early gradients flow across long context
        nn.init.constant_(self.alpha_proj.bias, 3.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        T = x.shape[1]
        y = conv(x.transpose(1, 2))[..., :T].transpose(1, 2)
        return F.silu(y)

    def forward(
        self,
        x: torch.Tensor,                      # [B, T, D]
        state: Optional[torch.Tensor] = None, # [B, H, d_v, d_k]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        if self.use_short_conv:
            q = self._causal_conv(q, self.conv_q)
            k = self._causal_conv(k, self.conv_k)
            v = self._causal_conv(v, self.conv_v)

        q = F.normalize(q.view(B, T, self.n_heads, self.d_head), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.view(B, T, self.n_heads, self.d_head), p=2, dim=-1, eps=1e-6)
        v = v.view(B, T, self.n_heads, self.d_head)

        alpha = torch.sigmoid(self.alpha_proj(x))                   # [B, T, H] in (0, 1)
        beta = self.beta_scale * torch.sigmoid(self.beta_proj(x))   # [B, T, H] in (0, beta_scale)

        S = torch.zeros(B, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=torch.float32) if state is None else state.float()
        outs = []
        for t in range(T):
            qt, kt, vt = q[:, t].float(), k[:, t].float(), v[:, t].float()
            at = alpha[:, t].float().unsqueeze(-1).unsqueeze(-1)     # [B, H, 1, 1]
            bt = beta[:, t].float().unsqueeze(-1)                    # [B, H, 1]
            # Fast rank-1 Delta Rule: S_t = a_t S_{t-1} + b_t (v_t - a_t S_{t-1} k_t) k_t^T
            S_decayed = at * S
            v_pred = torch.einsum("bhvk,bhk->bhv", S_decayed, kt)
            delta = bt * (vt - v_pred)
            S = S_decayed + torch.einsum("bhv,bhk->bhvk", delta, kt)
            ot = torch.einsum("bhvk,bhk->bhv", S, qt)
            outs.append(ot.to(x.dtype))

        out = self.o_norm(torch.stack(outs, dim=1)).reshape(B, T, D)
        return self.o_proj(out), S.detach()


def verify_selective_overwrite() -> float:
    """Invariant check: DeltaNet erases stale value v1 when key k is overwritten with v2."""
    k = F.normalize(torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]), dim=-1)
    v1 = torch.tensor([[[5.0, -2.0, 1.0, 0.0]]])
    v2 = torch.tensor([[[9.0, 3.0, -4.0, 2.0]]])
    S = torch.zeros(1, 1, 4, 4)
    for v_t in (v1, v2):
        v_old = torch.einsum("bhvk,bhk->bhv", S, k)
        S = S + torch.einsum("bhv,bhk->bhvk", v_t - v_old, k)  # alpha=1, beta=1
    recalled = torch.einsum("bhvk,bhk->bhv", S, k)
    err = float((recalled - v2).abs().max().item())
    assert err < 1e-6, f"Overwrite failed: max_err={err}"
    return err`,
      resources: [
        { ref: 'repo_fla', note: 'Compare this clean FP32 recurrent reference against FLA’s Triton chunkwise WY-transform kernel for speedups at T >= 512.' },
        { ref: 'thu_a1a', note: 'Keep the exact SequenceMixer state-cache contract compatible with your Qwen3-style decoder block.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a two-part controlled evaluation: **(1) MQAR Associative Recall Capacity Cliff** ($L=512$, head dim $d_k=32$, varying active key–value pairs $N_{\\mathrm{kv}} \\in \\{8, 16, 32, 64, 128\\}$) across `{Vanilla Linear Attn, GatedDeltaNet, Pure Softmax, Hybrid 3:1 (3 DeltaNet + 1 Softmax)}`. Expect Vanilla Linear Attention to degrade sharply even by $N_{\\mathrm{kv}}=16$ due to un-erased key interference; Gated DeltaNet should hold near-$95\\%+$ recall cleanly up to $N_{\\mathrm{kv}} \\approx d_k$ before hitting the algebraic rank cliff around $N_{\\mathrm{kv}}=64\\text{–}128$; Hybrid 3:1 should track Pure Softmax near $100\\%$ across the entire sweep while using $4\\times$ smaller KV cache.',
        '**(2) Frozen `data_v1` Language Modeling Parity**: Train parameter-matched 25M-param models for 30M tokens on `data_v1` with identical WSD schedule, AdamW/Muon hyperparameters, and seed, logging validation BPB alongside decode VRAM ($B=16, L=2048$). Specifically isolate `use_short_conv=True` vs `False` in an ablation row so you prove how much BPB gain comes from the local 4-token depthwise convolution vs the Delta Rule recurrence itself.'
      ],
      resources: [
        { ref: 'repo_mamba', note: 'Reference Mamba-2’s MQAR synthetic generator hyperparameters (vocab size, power-law query spacing).' },
        { ref: 'cs336_s1', note: 'Use your W1 Eval-Pretrain BPB harness so all sequence mixers are compared on identical byte-normalized loss.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 confound in linear/SSM architecture papers is **conflating local `conv1d` + gating + output RMSNorm engineering with the recurrent sequence mixer itself**. Standard Mamba-2 and Gated DeltaNet blocks add a depthwise causal `conv1d` ($k=4$), SiLU gates, and post-mixer RMSNorm, then compare against a barebones vanilla Transformer baseline lacking those exact local primitives—claiming the perplexity win comes purely from state-space dynamics! Reviewer #2 will demand a `Softmax + ShortConv` control or a `DeltaNet w/o ShortConv` ablation; if the perplexity advantage vanishes without `conv1d`, your claim must be narrowed to the full gated block.',
        'A second frequent flaw is **testing MQAR only below the state-capacity ceiling** ($N_{\\mathrm{kv}} \\le d_k / 2$). Showing $99\\%$ accuracy on $16$ key–value pairs with $d_k = 64$ proves nothing about memory limits because $16$ near-orthogonal keys fit easily inside a $64 \\times 64$ matrix! Always sweep $N_{\\mathrm{kv}}$ past $2 d_k$ so the exact capacity phase transition is visible, and verify on real GPU memory snapshots that recurrent decode truly stays $O(1)$ per step rather than accidentally retaining the autograd graph across generation steps.'
      ],
      resources: [
        { ref: 'repo_fla', note: 'Inspect FLA’s ablation configs separating `use_short_conv`, `use_gate`, and `l2_norm`.' },
        { ref: 'pku_pdf_transformer', note: 'Review Transformer block normalization and residual stream variance scaling for fair mixer comparisons.' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Titans-Style Surprise-Gated DeltaNet**: Modify `GatedDeltaNetMixer` so the write step size $\\beta_t$ is dynamically modulated by the instantaneous prediction error (surprise) $e_t = \\|v_t - \\alpha_t S_{t-1} k_t\\|_2$: compute $\\tilde{\\beta}_t = \\beta_t \\cdot \\sigma(w_s e_t + b_s)$. On noisy sequences padded with repetitive filler tokens (where $e_t \\approx 0$), the state should resist thrashing and preserve rare high-surprise facts far longer.',
        'Stress-test `{Standard GatedDeltaNet, Surprise-Gated DeltaNet, Hybrid 3:1}` on a **Distractor-Padded MQAR** benchmark ($80\\%$ redundant distractor tokens interleaved between $N_{\\mathrm{kv}}=48$ real key–value pairs) plus `data_v1` validation BPB. Verify whether surprise gating measurably shifts the MQAR capacity cliff rightward without destabilizing chunkwise gradients.'
      ],
      resources: [
        { ref: 'repo_fla', note: 'Check FLA’s modular recurrent kernels to prototype custom surprise-modulated step sizes cleanly.' },
        { ref: 'cs336_s3', note: 'Apply IsoFLOPs scaling methodology if extending the Hybrid 3:1 comparison into a Track C Capstone.' }
      ]
    }
  },

  34: {
    stage1: {
      commentary: [
        'Nearly every deployed LLM still obeys three inherited dogmas from GPT-2: (1) **1-token myopic cross-entropy** that never explicitly pressures hidden states to plan beyond $t+1$, (2) **forcing all reasoning through discrete surface language tokens**—a slow, irreversible, 1-dimensional bottleneck where every intermediate thought must collapse onto a single vocabulary token and expand the KV cache, and (3) **causal left-to-right training over finite human corpora** that suffers the Reversal Curse and hits a data wall. This session dissects four frontier paradigms breaking those constraints simultaneously.',
        '**Multi-Token Prediction (MTP)** and **Latent Reasoning (COCONUT / Recurrent-Depth Transformers)** attack the planning and compute-per-token bottlenecks inside the decoder itself. Sequential MTP (as deployed in DeepSeek-V3) attaches lightweight chained prediction heads to the shared trunk $h_t$, enriching representations with multi-step foresight while giving you a free **Self-Speculative Draft Head** inside `serving_engine_v1` with zero separate draft model. Recurrent-Depth Transformers (Geiping et al., 2025) go even deeper: looping a shared latent Transformer core $R$ times per token ($s^{(r)} = F_{\\mathrm{core}}(s^{(r-1)}, x_{\\mathrm{emb}})$) lets test-time compute scale continuously in $\\mathbb{R}^d$—supporting BFS-like superposition of multiple reasoning hypotheses in parallel—with **zero extra output tokens and zero extra KV-cache growth**.',
        'Stepping completely outside left-to-right autoregression, **Masked Discrete Diffusion LMs (LLaDA)** optimize a continuous-time ELBO over bidirectional random `[MASK]` corruption, generating tokens in parallel via iterative remasking and eliminating the Reversal Curse natively. Finally, **Verifiable Self-Play (Absolute Zero)** resolves Shumailov et al.’s **Model Collapse** theorem: unfiltered recursive synthetic training provably truncates distribution tails, whereas grounding a co-evolving proposer–solver inside a hard external Python interpreter turns zero-data self-play into an unbounded reasoning engine.'
      ],
      resources: [
        { ref: 'repo_llada', note: 'Inspect LLaDA’s masking schedule, continuous-time 1/t ELBO weighting, and low-confidence remasking sampler.' },
        { ref: 'deepseek_v3', note: 'Read Section 2.4 on Sequential Multi-Token Prediction (MTP) modules and their speculative-decoding acceptance rates.' }
      ]
    },
    stage2: {
      termByTerm: [
        'First, dissect **Sequential vs Parallel Multi-Token Prediction (MTP)**: Gloeckle et al. (2024) predict $k$ future tokens *independently* from $h_t$ using parallel heads $p_\\theta(x_{t+i} \\mid h_t)$, which simplifies training but loses conditional dependence between $x_{t+1}$ and $x_{t+2}$ (so sampling $x_{t+2}$ ignores which branch $x_{t+1}$ actually took!). DeepSeek-V3 fixes this with **Sequential MTP**: module $k$ combines the previous depth’s hidden representation $h_t^{(k-1)}$ with the embedding of the ground-truth (or drafted) next token $E(x_{t+k})$ via $h_t^{\\prime(k)} = M_k[\\operatorname{RMSNorm}(h_t^{(k-1)});\\, \\operatorname{RMSNorm}(E(x_{t+k}))]$, passes it through one lightweight Transformer block, and shares the main output head $W_{\\mathrm{unemb}}$ to optimize $\\mathcal{L}_{\\mathrm{MTP}} = \\frac{\\lambda}{K}\\sum_{k=1}^K \\mathcal{L}_{\\mathrm{CE}}(x_{t+1+k} \\mid h_t^{(k)})$. Because causal conditioning is preserved along the chain, MTP-1/MTP-2 achieves $80\\%$–$90\\%$ speculative acceptance rates at negligible parameter overhead!',
        'Second, dissect **Recurrent-Depth Latent Dynamics** $s^{(r)} = F_{\\mathrm{core}}(s^{(r-1)}, x_{\\mathrm{emb}})$ for $r = 1 \\dots R$, sandwiched between a Prelude $x_{\\mathrm{emb}} = P(x)$ and a Coda $z = C(s^{(R)})$. Two mathematical ingredients are strictly mandatory for test-time depth extrapolation ($R_{\\mathrm{test}} > R_{\\mathrm{train}}$): (1) **Input Injection** (concatenating or adding $x_{\\mathrm{emb}}$ at every loop $r$) guarantees the dynamical system cannot wash out the prompt representation into a degenerate global attractor as $r \\to \\infty$; (2) **Randomized Training Depth** $R_{\\mathrm{train}} \\sim \\text{Log-Normal Poisson}$ (paired with truncated BPTT over only the final $k_{\\mathrm{bptt}}$ steps to cap activation VRAM at $O(1)$ in $R$) forces $F_{\\mathrm{core}}$ to learn a *contractive, iterative refinement operator* rather than a rigid $R$-layer pipeline that diverges off-manifold at $R_{\\mathrm{train}}+1$.',
        'Third, dissect the **Continuous-Time Masked Diffusion ELBO (LLaDA / MDLM)**: let $q_t(x_t \\mid x_0)$ independently replace each token $x_0^i$ with `[MASK]` with probability $t \\sim U(0, 1)$. Taking the continuous-time limit of the discrete variational lower bound collapses all transition-rate terms cleanly into the exact weighted cross-entropy upper bound on negative log-likelihood: $-\\log p_\\theta(x_0) \\le \\mathbb{E}_{t \\sim U(0,1),\\, x_t \\sim q_t}\\!\\left[-\\frac{1}{t} \\sum_{i: x_t^i = \\mathrm{MASK}} \\log p_\\theta(x_0^i \\mid x_t)\\right]$. Why the $1/t$ weight? Because at small noise $t$, only a fraction $t$ of tokens are masked on average, so dividing by $t$ normalizes the expected gradient contribution uniformly across every noise scale from $t \\to 0$ (single-token local infilling) to $t \\to 1$ (global sequence drafting)! Crucially, because $p_\\theta(\\cdot \\mid x_t)$ uses **full bidirectional attention**, the model sees every unmasked token on both sides—solving `"A is B"` $\\leftrightarrow$ `"B is A"` symmetrically and defeating the Reversal Curse by construction.'
      ],
      resources: [
        { ref: 'repo_llada', note: 'Trace `forward_process` and the `1 / p_mask` loss scaling in LLaDA’s training loop to verify the continuous-time ELBO.' },
        { ref: 'pku_pdf_backprop', note: 'Review truncated backpropagation through time (TBPTT) and gradient stability across deep recurrent residual stacks.' },
        { ref: 'lilian_inference', note: 'Connect MTP self-speculative drafting directly to exact rejection-sampling verification from Session 20.' }
      ]
    },
    stage3: {
      synthesis: [
        'Taken together, **MTP (2024)**, **COCONUT (2024)**, **Recurrent-Depth (2025)**, **LLaDA (2025)**, and **Absolute Zero (2025)** map the post-autoregressive design space across *representation horizon*, *reasoning medium*, *generative factorization*, and *data provenance*. MTP and Recurrent-Depth stay compatible with existing autoregressive ecosystems while removing the 1-token-equals-1-forward-pass rigidity; COCONUT and Recurrent-Depth prove that continuous latent channels in $\\mathbb{R}^d$ can perform parallel search over graph/planning branches that sequential English CoT must serialize tediously.',
        'Yet every departure from discrete causal CoT introduces sharp, unresolved systems and safety trade-offs. Silent latent reasoning sacrifices human auditability and cannot invoke external tools (Python, search, compilers) mid-thought without projecting back to discrete tokens; LLaDA’s bidirectional attention sacrifices exact autoregressive KV-cache reuse across iterative denoising steps (making naive diffusion decoding slower than AR + SpecDec at matched quality unless block-diffusion hybrids are used); and Absolute Zero’s self-play avoids Model Collapse *only* inside formally verifiable sandboxes (Python/Lean/Math), leaving open-ended non-verifiable domains still tethered to human/real-world grounding.'
      ],
      paperGuides: {
        mtp: 'Read Section 2 (Parallel Multi-Token Prediction architecture and memory-efficient sequential forward/backward across $n$ heads to avoid materializing $n \\times V$ logits simultaneously) and Section 4 (Code/algorithmic gains + self-speculative decoding speedups). Compare directly against DeepSeek-V3 Section 2.4’s sequential MTP formulation.',
        llada: 'Read Section 2 (Pretraining continuous-time ELBO derivation in Eq. 3, bidirectional Transformer backbone without causal mask, and SFT masking only response tokens), Section 2.3 (Low-confidence remasking and semi-autoregressive block generation), and Section 3 (Scaling comparison vs AR LLaMA-3 8B and the Reversal Curse benchmark in Table 5). Scrutinize tokens/sec throughput and NFE (number of function evaluations) vs AR KV-cached decoding.',
        coconut: 'Read Section 3 (Replacing discrete CoT steps progressively with continuous `<bot>...<eot>` latent thought vectors fed directly back into input embeddings via multi-stage curriculum) and Section 4 (ProsQA graph-reachability results showing BFS-like parallel hypothesis tracking in latent space). Scrutinize whether COCONUT generalizes to unseen hop depths longer than its curriculum.',
        recurrent_depth: 'Read Section 2 (Prelude–Recurrent Core–Coda architecture, randomized log-normal Poisson training depth $R$, input injection, and truncated BPTT over final $k=8$ loops) and Section 4 (Test-time scaling curves at $R=1..64$ on reasoning benchmarks and adaptive per-token convergence analysis). Scrutinize whether the fixed-depth baseline was matched on *training FLOPs* (accounting for $R_{\\mathrm{mean}} \\times$ core FLOPs) rather than parameter count alone.',
        absolute_zero: 'Read Section 3 (Single-model Proposer + Solver co-evolution across Deduction, Abduction, and Induction tasks verified inside a deterministic Python executor, plus the TRR++ learnability reward peaking when solver pass rate is intermediate). Scrutinize proposer collapse modes, task diversity saturation over long RL horizons, and why Python execution prevents Shumailov et al.’s Model Collapse.'
      },
      resources: [
        { ref: 'cs336', note: 'Consult the frontier paradigms seminar notes comparing non-AR diffusion, latent compute, and self-play scaling.' },
        { ref: 'repo_vllm', note: 'Inspect vLLM’s MTP speculative-decoding integration to see how self-drafting avoids dual-model VRAM overhead.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/model/mtp_recurrent.py`, implement both lightweight frontier wrappers cleanly atop your existing `lmse/model/` Transformer block: **(A) `RecurrentDepthLM`** (Prelude → Shared Recurrent Core looped `n_loops` times with **explicit input injection** `proj([s, e_input])` and truncated BPTT over the last `bptt_steps` loops → Coda + RMSNorm → LM head), and **(B) `SequentialMTPHead`** (DeepSeek-V3 style chained $k=2$ prediction head combining `RMSNorm(h_prev)` and `RMSNorm(emb_next)` through one lightweight Transformer block sharing `lm_head`).',
        'Pay special attention to two stability invariants inside `RecurrentDepthLM`: (1) initialize the recurrent state $s^{(0)}$ from a learned unit-variance Gaussian or zero vector rather than raw $e_{\\mathrm{input}}$, and apply a **sandwich RMSNorm / Pre-Norm** inside the core plus an adapter `nn.Linear(2 * d_model, d_model)` fusing `[s, e_input]` at every iteration so fixed-point residuals remain well-conditioned even when $R_{\\mathrm{test}} = 16$ exceeds $R_{\\mathrm{train}} = 4$; (2) log the per-step residual contraction ratio $\\delta^{(r)} = \\|s^{(r)} - s^{(r-1)}\\|_2 / \\|s^{(r-1)}\\|_2$—healthy latent reasoners show monotonically decaying $\\delta^{(r)}$ on easy tokens while keeping active refinement on multi-hop bottleneck tokens!',
        'For `SequentialMTPHead`, verify that during training it slices shifted targets accurately (`x[:, 2:]` for $k=2$) with zero target leakage into the base trunk, and during inference inside `serving_engine_v1` (W10) it emits `(draft_tok_1, draft_tok_2)` directly into your exact W20 rejection-sampling verifier (`spec_decode.py`) to guarantee 100% lossless target distribution parity.'
      ],
      fullSnippet: `import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class RecurrentDepthBlock(nn.Module):
    """Prelude -> Input-Injected Recurrent Core (R loops, TBPTT) -> Coda."""

    def __init__(self, core_layers: nn.ModuleList, d_model: int, bptt_steps: int = 4):
        super().__init__()
        self.core_layers = core_layers
        self.bptt_steps = bptt_steps
        self.inject_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.state_norm = nn.RMSNorm(d_model)
        self.coda_norm = nn.RMSNorm(d_model)

    def forward(
        self,
        e_input: torch.Tensor,          # [B, T, D] Prelude output (fixed across loops)
        n_loops: int,
        track_deltas: bool = False,
    ) -> Tuple[torch.Tensor, List[float]]:
        s = torch.zeros_like(e_input)
        deltas: List[float] = []
        detach_until = max(0, n_loops - self.bptt_steps)

        for r in range(n_loops):
            s_prev = s
            # Input injection prevents representation washout at large test-time R
            h = self.inject_proj(torch.cat([self.state_norm(s), e_input], dim=-1))
            for layer in self.core_layers:
                h = layer(h)
            s = h
            if track_deltas:
                num = (s - s_prev).float().norm(dim=-1)
                den = s_prev.float().norm(dim=-1).clamp_min(1e-6)
                deltas.append(float((num / den).mean().item()))
            if self.training and r < detach_until:
                s = s.detach()  # Truncated BPTT caps activation VRAM at O(bptt_steps)

        return self.coda_norm(s), deltas


class SequentialMTPHead(nn.Module):
    """DeepSeek-V3 style sequential MTP-2 head for planning + zero-draft-model SpecDec."""

    def __init__(self, block: nn.Module, d_model: int):
        super().__init__()
        self.h_norm = nn.RMSNorm(d_model)
        self.e_norm = nn.RMSNorm(d_model)
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.block = block

    def forward_loss(
        self,
        h_trunk: torch.Tensor,          # [B, T, D] main trunk hidden states
        input_ids: torch.Tensor,        # [B, T] token ids
        embed_fn: nn.Embedding,
        lm_head: nn.Linear,
        mtp_weight: float = 0.3,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Main next-token CE predicts x_{t+1} from h_t
        logits_1 = lm_head(h_trunk[:, :-1])
        loss_1 = F.cross_entropy(logits_1.reshape(-1, logits_1.size(-1)), input_ids[:, 1:].reshape(-1))

        # Sequential MTP-2 predicts x_{t+2} from [RMSNorm(h_t); RMSNorm(E(x_{t+1}))]
        e_next = embed_fn(input_ids[:, 1:-1])
        h_fused = self.fuse(torch.cat([self.h_norm(h_trunk[:, :-2]), self.e_norm(e_next)], dim=-1))
        h_mtp = self.block(h_fused)
        logits_2 = lm_head(h_mtp)
        loss_2 = F.cross_entropy(logits_2.reshape(-1, logits_2.size(-1)), input_ids[:, 2:].reshape(-1))

        total = loss_1 + mtp_weight * loss_2
        return total, {"ce_t1": float(loss_1.item()), "ce_t2": float(loss_2.item())}

    @torch.no_grad()
    def draft_next(self, h_last: torch.Tensor, tok_next: torch.Tensor, embed_fn: nn.Embedding, lm_head: nn.Linear) -> torch.Tensor:
        """Drafts p(x_{t+2} | h_t, x_{t+1}) directly for exact W20 speculative verification."""
        e_next = embed_fn(tok_next)
        h_fused = self.fuse(torch.cat([self.h_norm(h_last), self.e_norm(e_next)], dim=-1))
        return lm_head(self.block(h_fused))`,
      resources: [
        { ref: 'repo_nanogpt', note: 'Attach SequentialMTPHead directly onto your clean lmse/model TransformerLM forward loop.' },
        { ref: 'vllm_docs', note: 'Check speculative-decoding draft acceptance telemetry conventions for MTP self-speculation.' }
      ]
    },
    stage5: {
      protocol: [
        'For **Option B (Recurrent-Depth)**, construct a clean **FLOP-Matched Multi-Hop Graph Reachability / Parity Benchmark** (training on 2–4 hop instances with randomized $R_{\\mathrm{train}} \\sim \\mathrm{Uniform}\\{1,2,3,4\\}$, testing out-of-distribution on 5–8 hop instances at $R_{\\mathrm{test}} \\in \\{1, 2, 4, 8, 12\\}$). Match the fixed-depth non-recurrent baseline on **training FLOPs** (i.e., if `RecurrentDepth` averages $\\bar{R}=2.5$ loops over a 2-layer core = 5 effective core layers + 2 prelude/coda = 7 layers, the fixed-depth baseline gets 7 distinct layers!). A healthy result exhibits monotonic accuracy improvement on unseen 6-hop graphs as $R_{\\mathrm{test}}$ scales from $2 \\to 8$ while the fixed-depth baseline stays flat; if accuracy collapses at $R=12$, inspect `deltas` for exploding state norms or missing input injection.',
        'For **Option A (Sequential MTP-2)**, train `{MTP-1 Baseline, Sequential MTP-2 (lambda=0.3)}` for matched tokens on `data_v1`, verifying first that main-head Val BPB matches or slightly beats `MTP-1`, then plug `draft_next` into `serving_engine_v1` (W10) and run your W20 exact chi-squared/KS distribution parity check at $T=1.0$ alongside empirical draft acceptance rate $\\alpha$ and decode tokens/sec speedup.'
      ],
      resources: [
        { ref: 'pku_pdf_infer', note: 'Review speculative decoding expected speedup $(1 - \\alpha^{\\gamma+1})/(1 - \\alpha)$ accounting for MTP head draft cost.' },
        { ref: 'cs336_s2', note: 'Use CUDA-event timing discipline when measuring MTP self-speculative wall-clock gains.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 confound in Recurrent-Depth papers is **Parameter-Matched vs FLOP-Matched comparison**. A 2-layer recurrent core looped $R=8$ times has $4\\times$ fewer unique parameters than an 8-layer dense Transformer, yet executes the *exact same* forward/backward FLOPs! Comparing a looped model against a shallow 2-layer fixed Transformer matched only on parameter count is an unfair strawman—Reviewer #2 will insist on comparing against an **8-layer FLOP-matched dense Transformer** (and evaluating whether the recurrent model only wins once $R_{\\mathrm{test}}$ extrapolates beyond fixed training depth).',
        'For Masked Diffusion LMs (LLaDA) and Self-Play (Absolute Zero), Reviewer #2 targets two complementary flaws: (1) claiming LLaDA "matches AR LLMs" on static perplexity/benchmarks while omitting **inference FLOPs per generated token** (64 bidirectional denoising passes over a 512-token block cost dramatically more FLOPs than KV-cached AR decoding!), and (2) claiming zero-data self-play avoids Model Collapse without auditing **task-distribution narrowing**—checking whether the proposer slowly collapses onto a small syntactic subset of Python puzzles that inflate self-play scores without transferring to held-out human benchmarks.'
      ],
      resources: [
        { ref: 'repo_llada', note: 'Audit LLaDA’s sampling step count (NFE) and KV-caching limitations during iterative unmasking.' },
        { ref: 'anthropic_framework', note: 'Contrast observable discrete CoT circuits against opaque continuous latent reasoning states.' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Per-Token Adaptive Halting via Residual Convergence**: Standard `RecurrentDepthBlock` wastes $R=8$ iterations on trivial syntax tokens (`"the"`, `","`) identically to critical reasoning pivots. Add a lightweight **Residual-Delta Halting Gate**: freeze each token’s state $s_t^{(r)}$ once $\\|s_t^{(r)} - s_t^{(r-1)}\\|_2 / \\|s_t^{(r-1)}\\|_2 < \\epsilon_{\\mathrm{halt}}$, while still allowing unfinished tokens to continue looping and attending to frozen context representations.',
        'Evaluate on your 6-hop graph reachability benchmark by plotting **Accuracy vs Average Loops-per-Token $\\bar{R}$** and inspecting per-token halting depth heatmaps: confirm whether structural bottleneck tokens (branching nodes and final answer tokens) automatically allocate $3\\times$–$4\\times$ more latent loops than filler tokens.'
      ],
      resources: [
        { ref: 'repo_transformer_lens', note: 'Adapt Logit-Lens projection after each loop $r=1..R$ to visualize how latent hypotheses sharpen across recurrent depth.' },
        { ref: 'cs224n_proposal', note: 'Use this adaptive-halting prototype as a candidate falsifiable mechanism if pursuing a Track B/C Capstone.' }
      ]
    }
  },

  35: {
    stage1: {
      commentary: [
        'Most ML research projects fail long before the first GPU starts—not from coding bugs, but from **under-specified, non-falsifiable problem formulations**. Combining three popular techniques ("GRPO + LoRA + PRM reranking for Search Agents") and hoping accuracy climbs by $1\\%$ is kitchen-sink engineering: if the number goes up, you cannot tell which mechanism worked or whether it generalizes; if the number stays flat, you have learned nothing publishable. Independent research begins when you isolate an **explicit assumption in prior work that breaks under a well-defined regime** and design a single-variable causal intervention to test it.',
        'Every high-impact ICLR/NeurIPS/OSDI paper obeys the **Claim–Mechanism–Scope Triad**: (1) an *empirical or theoretical anomaly* anchored in concrete measurements (such as your own W1–W17 failure logs from `lmse-lab/`), (2) a *causal mechanism* predicting not only *what* metric moves, but *which internal telemetry probe* (gradient variance, KL drift, KV bandwidth, MQAR capacity, or tool-retry entropy) must move alongside it, and (3) an *explicit boundary condition* predicting in advance where the proposed intervention will tie or lose to the baseline. Remarkably, a crisply characterized **negative theorem or failure analysis** (like Shumailov et al.’s Model Collapse or DeepSeek-R1’s Section 4 autopsy of why PRM/MCTS stalled) often has far greater lasting scientific impact than a fragile $+0.8\\%$ leaderboard bump.',
        'Before committing multi-seed GPU hours to one of the four Capstone tracks built atop `lmse-lab/` (Track A: Multi-Turn Agentic RL Credit Assignment & Abstention; Track B: Adaptive Test-Time Compute & PRM Calibration; Track C: $\\mu$P & Scaling Laws for Hybrid DeltaNet/MLA/MoE under Muon; Track D: Quantization/SpecDec Impact on Long-CoT Faithfulness), you must run a **statistical power and MDE feasibility audit**. Knowing beforehand whether your benchmark size $N$ and seed count $S$ can actually distinguish a real $+3\\%$ gain from finite-sample noise separates disciplined scientists from gamblers.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Review Stanford CS224N’s research proposal rubric for framing falsifiable claims, literature gaps, and concrete baselines.' },
        { ref: 'mit_1805', note: 'Refresh statistical power, paired standard error, and Type I / Type II error trade-offs before sizing your Capstone benchmark.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the **Minimum Detectable Effect (MDE)** equation for a paired multi-seed experiment: $\\mathrm{MDE} = (z_{1-\\alpha/2} + z_{1-\\beta}) \\cdot \\mathrm{SE}(\\bar{\\Delta}) \\approx 2.80 \\cdot \\frac{\\sigma_{\\mathrm{paired}}}{\\sqrt{S}}$ at standard two-sided significance $\\alpha = 0.05$ ($z_{0.975} = 1.96$) and statistical power $1 - \\beta = 0.80$ ($z_{0.80} = 0.84$, summing to $2.80$). For tiny seed counts $S \\in \\{3, 5\\}$, normal quantiles understate tail thickness—replacing $z$ with Student-$t$ critical values ($t_{0.975, df=S-1} + t_{0.80, df=S-1}$) raises the multiplier from $2.80$ to **$5.36$ at $S=3$** ($df=2$)! That single number explains why $S=3$ experiments require *either* tight pairing (crushing $\\sigma_{\\mathrm{paired}}$ via shared init & data order) *or* large true effect sizes ($\\ge 3\\text{–}5\\text{ pp}$).',
        'Now dissect the **Evaluation Benchmark Resolution Floor** for binary pass/fail tasks (math, code, agent trajectories) of size $N$. Even for a *single deterministic checkpoint* ($\\sigma_{\\mathrm{seed}} = 0$), evaluating accuracy $\\hat{p} \\approx 0.5$ on $N$ prompts carries irreducible binomial sampling standard error $\\mathrm{SE}_{\\mathrm{eval}} = \\sqrt{\\hat{p}(1-\\hat{p})/N}$. For paired comparison between two models on the exact same $N$ prompts, let $q_{\\mathrm{disc}} = (n_{10} + n_{01}) / N$ be the discordant fraction (prompts where the two models disagree). Then the paired evaluation standard error is $\\mathrm{SE}_{\\mathrm{paired,eval}} = \\sqrt{\\frac{q_{\\mathrm{disc}} - \\Delta^2}{N}} \\approx \\sqrt{\\frac{q_{\\mathrm{disc}}}{N}}$. On a toy $N=20$ prompt set with $q_{\\mathrm{disc}} = 0.25$, $\\mathrm{SE} \\approx 11.2\\text{ pp}$ and $80\\%$-power MDE is **$31\\text{ pp}$**—making any $+5\\text{ pp}$ gain completely invisible! Scaling to $N \\ge 200$ drops paired eval MDE to $\\approx 9.9\\text{ pp}$ (or $\\approx 4.5\\text{ pp}$ when pooling across $3$ seeds or lowering discordance).',
        'Combine both variance components via the **hierarchical variance decomposition**: $\\operatorname{Var}(\\bar{\\Delta}) = \\frac{\\sigma_{\\mathrm{seed}}^2}{S} + \\frac{\\sigma_{\\mathrm{item}}^2}{N}$ (assuming items are evaluated across all $S$ seeds). Notice the critical asymmetry: increasing prompt count $N \\to \\infty$ drives the second term to zero, leaving $\\sigma_{\\mathrm{seed}}^2 / S$ completely untouched; conversely, running $S=10$ seeds on $N=20$ prompts leaves $\\sigma_{\\mathrm{item}}^2 / N$ huge! Pre-computing both terms from a 15-minute pilot run tells you immediately whether your scarce GPU budget should buy *more seeds*, *a larger held-out eval set*, or *a cleaner mechanism with larger effect size*.'
      ],
      resources: [
        { ref: 'mit_1805_studio', note: 'Work through MIT 18.05 Studio 10 to connect parametric MDE approximations with non-parametric paired bootstrap power.' },
        { ref: 'cs224n', note: 'Study how strong CS224N papers match evaluation set size and metric sensitivity to their core claim.' }
      ]
    },
    stage3: {
      synthesis: [
        'Reading **Shumailov et al. (2024, Model Collapse)** alongside **DeepSeek-R1 (2025, Section 4: Unsuccessful Attempts)** provides two canonical blueprints for framing scientific contributions beyond incremental accuracy chasing. Shumailov et al. elevate an empirical pathology—iteratively retraining on unfiltered synthetic generations—into a crisp mathematical theorem (variance contraction and tail extinction under repeated finite-sample resampling), immediately defining the exact scope condition (unfiltered self-consumption) that later work like Absolute Zero overcomes via external verification.',
        'DeepSeek-R1’s Section 4 exemplifies the empirical counterpart: candidly documenting *why* Process Reward Models (step-boundary ambiguity, reward hacking under RL, compute overhead) and MCTS (combinatorial branching factor of token space + value-model training failure) fell short at frontier scale. Rather than weakening the paper, those sharply analyzed negative findings establish the causal necessity of R1’s simpler outcome-RLVR mechanism—teaching you how to design a Capstone gap audit whose outcome is scientifically valuable whether your primary hypothesis is confirmed or cleanly falsified.'
      ],
      paperGuides: {
        model_collapse: 'Read the Main Results (Gaussian analytical proof of variance shrinkage $\\sigma_n^2 \\to 0$ and early vs late Model Collapse distinguishing tail loss from mode collapse) and the LLM fine-tuning experiments (OPT-125M across 9 generations). Scrutinize the exact boundary assumption: all synthetic outputs replace or dominate original data without external verification or mixture-preservation—identify what changes when real data is accumulated alongside verified synthetic data.',
        deepseek_r1: 'Focus specifically on Section 4 ("Discussion: Distillation vs Reinforcement Learning" and "Unsuccessful Attempts: PRM and MCTS"). Trace how the authors isolate concrete failure mechanisms (PRM reward hacking during online RL, MCTS search-space explosion vs chess/Go) rather than merely reporting low numbers—use this exact diagnostic style when writing your `gap_audit.md` motivation from W1–W17 `lmse-lab/` failure logs.'
      },
      resources: [
        { ref: 'deepseek_r1', note: 'Study Section 4 as a template for turning observed system failures into falsifiable research hypotheses.' },
        { ref: 'cs224n_proposal', note: 'Map your chosen Track A/B/C/D gap directly onto the proposal problem-statement checklist.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Alongside drafting `experiments/capstone/gap_audit.md`, build a lightweight **Capstone Statistical Power & MDE Feasibility Calculator** (`experiments/capstone/power_audit.py`) that ingests pilot variance measurements from your W1–W17 `lmse-lab/` baselines (`ckpt_agent`, `ckpt_reasoner`, `Hybrid 3:1`, or `LMSE-120M-Base`) and outputs exact $80\\%$-power MDE curves across seed counts $S \\in \\{3, 5, 8\\}$ and held-out prompt sizes $N \\in \\{50, 100, 200, 500\\}$. Using exact Student-$t$ quantiles (or Monte Carlo power simulation when `scipy` is absent) avoids the optimistic bias of asymptotic normal $z$-scores at $S=3$.',
        'Include two mandatory sanity checks inside the audit script: (1) a **hierarchical variance decomposition** separating training-seed variance $\\sigma_{\\mathrm{seed}}^2 / S$ from per-prompt discordant variance $q_{\\mathrm{disc}} / N$, automatically flagging whichever term dominates $>70\\%$ of total variance so you allocate compute rationally; and (2) a **Compute-Budget Feasibility Gate** multiplying `(2 methods + n_ablations) * S * gpu_hours_per_run` to confirm the full Capstone matrix fits comfortably inside Weeks 18–20 without forcing you to cut seeds or drop baselines later.',
        'Record the script’s JSON output verbatim inside `experiments/capstone/gap_audit.md`, together with links to at least two concrete failure logs observed in Weeks 1–17 and a strictly untouched held-out test split.'
      ],
      fullSnippet: `import math
from dataclasses import dataclass
from typing import Dict, List


# Exact two-sided t_{0.975, df} + one-sided t_{0.80, df} multipliers for 80% power (alpha=0.05)
T_MULT_80 = {
    2: 4.3027 + 1.0607,   # S = 3 seeds (df = 2) -> 5.363
    3: 3.1824 + 0.9785,   # S = 4 seeds (df = 3) -> 4.161
    4: 2.7764 + 0.9410,   # S = 5 seeds (df = 4) -> 3.717
    7: 2.3646 + 0.8960,   # S = 8 seeds (df = 7) -> 3.261
}


@dataclass(frozen=True)
class PilotPowerSpec:
    track_name: str
    sigma_seed_paired: float    # Pilot std of paired seed-level delta (e.g. 0.015 = 1.5 pp)
    discordant_rate: float      # Fraction of items where baseline != method (e.g. 0.20)
    target_effect: float        # Hypothesis practical gain (e.g. 0.035 = 3.5 pp)
    gpu_hours_per_run: float
    n_ablations: int = 3
    max_gpu_hours: float = 12.0


def audit_capstone_power(spec: PilotPowerSpec, seeds: int, n_items: int) -> Dict[str, float]:
    """Computes hierarchical SE, Student-t MDE (80% power), and compute feasibility."""
    assert seeds >= 3, "Minimum S >= 3 paired training seeds required for Capstone rigor."
    df = seeds - 1
    mult = T_MULT_80.get(df, 1.96 + 0.8416)  # fallback to normal z for large S

    var_seed = (spec.sigma_seed_paired ** 2) / seeds
    var_item = spec.discordant_rate / max(1, n_items)
    total_se = math.sqrt(var_seed + var_item)
    mde_80 = mult * total_se

    # Total runs: Baseline + Proposed (S seeds each) + ablations (at least 1-3 seeds)
    total_runs = (2 + spec.n_ablations) * seeds
    total_gpu_hrs = total_runs * spec.gpu_hours_per_run
    seed_var_share = var_seed / max(1e-12, var_seed + var_item)

    return {
        "seeds": float(seeds),
        "n_items": float(n_items),
        "se_total_pp": total_se * 100.0,
        "mde_80_pp": mde_80 * 100.0,
        "target_pp": spec.target_effect * 100.0,
        "powered": float(mde_80 <= spec.target_effect),
        "seed_var_share": seed_var_share,
        "total_gpu_hours": total_gpu_hrs,
        "within_budget": float(total_gpu_hrs <= spec.max_gpu_hours),
    }


def sweep_feasibility(spec: PilotPowerSpec) -> List[Dict[str, float]]:
    rows = []
    for s in (3, 5):
        for n in (50, 100, 200, 400):
            r = audit_capstone_power(spec, seeds=s, n_items=n)
            bottleneck = "SEEDS" if r["seed_var_share"] > 0.6 else ("ITEMS" if r["seed_var_share"] < 0.4 else "BALANCED")
            status = "PASS" if (r["powered"] and r["within_budget"]) else "UNDERPOWERED/OVERBUDGET"
            print(
                f"S={s} N={n:3d} | SE={r['se_total_pp']:.2f}pp | MDE80={r['mde_80_pp']:.2f}pp "
                f"(target={r['target_pp']:.1f}pp) | bottleneck={bottleneck:8s} | GPUh={r['total_gpu_hours']:.1f} -> {status}"
            )
            rows.append(r)
    return rows`,
      resources: [
        { ref: 'mit_1805_studio', note: 'Verify your analytical MDE estimates against Monte Carlo bootstrap power simulations.' },
        { ref: 'cs224n_milestone', note: 'Use the CS224N milestone checklist to validate baseline readiness before locking your track.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a strict **30-minute Dev-Only Pilot Probe** across your top 2 candidate Capstone gaps (using *only* the Dev split—keep the Locked Test split completely untouched and uninspected!). Measure: (1) baseline accuracy/BPB/latency determinism across 2 repeated eval passes (must match identically at $T=0$), (2) rough seed-to-seed variance $\\sigma_{\\mathrm{seed}}$ from 2 tiny pilot runs, and (3) discordant item fraction $q_{\\mathrm{disc}}$ to plug directly into `audit_capstone_power`.',
        'Lock in the single Capstone track where `mde_80_pp <= target_pp` AND `within_budget == True` AND the baseline is already strong (no trivial formatting/LR bugs inflating easy wins). Document both your **Primary Gain Hypothesis** (where your mechanism must win) and your **Crossover / Failure Boundary Hypothesis** (the exact fault rate, context length, or group size where the baseline catches up or wins) inside `experiments/capstone/gap_audit.md`.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Check your locked gap against the 4-question proposal quality test (novelty, falsifiability, baseline strength, feasibility).' },
        { ref: 'mit_6172', note: 'Verify timing determinism and variance measurement discipline if selecting a Systems/Inference Track D Capstone.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 formulation flaw caught instantly by Area Chairs is **unmotivated multi-ingredient bundling against an un-tuned strawman baseline**. If your pilot baseline gets $42\\%$ because of a default learning rate, broken EOS masking, or un-tuned sampling temperature, then "fixing" it with your new method to reach $55\\%$ creates a mirage of progress that collapses the moment Reviewer #2 asks whether tuning the baseline’s LR reaches $54\\%$. During gap audit, spend half your pilot time trying to *strengthen* the baseline first—a gap that survives a strong, well-tuned baseline is real science.',
        'A second subtle trap is **implicit test-set peeking during gap selection**. Browsing failure cases directly on the final test split and designing a method tailored to fix those exact 20 test errors guarantees overfitted gains that fail to generalize. Enforce a strict physical firewall: every failure log cited in `gap_audit.md` must come strictly from training/Dev splits (or archived W1–W17 logs), leaving the Locked Test split sealed until Session 37.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Review common baseline-weakness and data-leakage rejections in student research audits.' },
        { ref: 'mit_1805', note: 'Revisit multiple-testing inflation when screening multiple candidate hypotheses on the same dev split.' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Pre-Commit Crossover Boundary Prediction**: Before moving to Session 36’s formal proposal, write a crisp 1-page **Failure-Regime Forecast** attached to `gap_audit.md` predicting the exact scalar threshold where your proposed mechanism breaks down (for example: in Track A, tool-fault rate $> 40\\%$ causing all-negative GRPO batches; in Track B, PRM calibration ECE $> 0.15$ causing weighted voting to lose to unweighted `maj@k`; in Track C, sequence length exceeding $2 d_k$ on pure DeltaNet layers; in Track D, INT4 quantization degrading late-step self-correction tokens disproportionately).',
        'Design one cheap 10-minute synthetic stress-test probe for that exact boundary so that in Weeks 19–20 your paper delivers both a positive mechanistic discovery *and* a quantitative operating envelope.'
      ],
      resources: [
        { ref: 'deepseek_r1', note: 'Model your failure-regime forecast on DeepSeek-R1’s concrete characterization of PRM/MCTS bottlenecks.' },
        { ref: 'cs224n_proposal', note: 'Carry your locked `gap_audit.md` and power table straight into Session 36’s pre-registered `proposal.md`.' }
      ]
    }
  }
});
