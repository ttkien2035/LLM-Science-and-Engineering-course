'use strict';

Object.assign(SESSION_DEEP, {
  16: {
    stage1: {
      commentary: [
        'A fast forward attention kernel solves only one-third of pretraining: in a Transformer step, backward consumes $\\sim 2\\times$ the FLOPs of forward ($\\sim 2.5\\times$ inside attention!) and dictates peak activation VRAM. Standard PyTorch autograd caches the entire $O(BHN^2)$ probability matrix $P = \\operatorname{softmax}(QK^\\top / \\sqrt{d})$ during forward so backward can multiply $P^\\top dO$ and evaluate the softmax Jacobian—immediately destroying the $O(N)$ memory triumph of Session 15 and re-exposing the HBM bandwidth wall.',
        'FlashAttention Backward flips classical activation checkpointing into an **IO-optimal recomputation engine**. Rather than storing the $N^2$ matrix $P$ in HBM, forward saves *only* the $O(N)$ output tensor $O$ and the 1D log-sum-exp vector $L_i = m_i + \\ln l_i$ ($N$ FP32 floats per head!). During backward, whenever a threadblock loads tiles $(Q_i, K_j, V_j, dO_i)$ into fast on-chip SRAM, it **recomputes** $P_{ij} = \\exp(Q_i K_j^\\top / \\sqrt{d} - L_i)$ in a single fused Tensor Core + SFU pass—paying $+33\\%$ extra compute FLOPs to eliminate $100\\%$ of the $O(N^2)$ HBM memory reads and writes! Because attention is otherwise bandwidth-bound, recomputing $P_{ij}$ in SRAM is actually *faster* in wall-clock time than reading pre-stored $P_{ij}$ back from HBM.',
        'The architectural leap from FlashAttention-2 to **FlashAttention-3** (Shah et al., 2024) reveals the next hardware frontier: on NVIDIA Hopper (H100), synchronous load-compute loops leave Tensor Cores idle while waiting on SRAM/HBM transfers and stall during softmax SFU instructions. FA3 introduces **warp-specialization**—splitting warps inside each threadblock into dedicated *producer* warps issuing asynchronous Tensor Memory Accelerator (TMA) loads and *consumer* warps running asynchronous WGMMA matrix multiplies overlapped with softmax—plus **incoherent Hadamard FP8 quantization**, pushing H100 utilization from $\\sim 35\\%$ to $>75\\%$ of peak FLOP/s.'
      ],
      resources: [
        { ref: 'pku_pdf_flash', note: 'Study the FlashAttention backward recomputation slides comparing $O(N^2)$ HBM read cost against SRAM recompute FLOPs.' },
        { ref: 'pku_pdf_backprop', note: 'Review exact matrix calculus for softmax Jacobian vector-Jacobian products ($dS = P \\circ (dP - D)$) before coding.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Derive every backward matrix equation cleanly and count exact FLOPs. Given upstream gradient $dO \\in \\mathbb{R}^{N \\times d}$, since $O = P V$, the gradients with respect to $V$ and $P$ are $dV = P^\\top dO$ ($2 N^2 d$ FLOPs) and $dP = dO V^\\top$ ($2 N^2 d$ FLOPs). Next, propagate $dP$ through row-wise softmax $p_i = \\operatorname{softmax}(s_i)$ whose Jacobian is $J_i = \\operatorname{diag}(p_i) - p_i p_i^\\top$: this yields $dS_{ij} = P_{ij}\\left(dP_{ij} - \\sum_k P_{ik} dP_{ik}\\right)$. Computing $\\sum_k P_{ik} dP_{ik}$ directly would require a second full pass over $k = 1\\dots N$! The algebraic breakthrough of FlashAttention is recognizing that $\\sum_k P_{ik} dP_{ik} = \\sum_k P_{ik} \\langle dO_i, V_k \\rangle = \\langle dO_i, \\sum_k P_{ik} V_k \\rangle = \\langle dO_i, O_i \\rangle = \\operatorname{rowsum}(dO_i \\circ O_i) \\equiv D_i$—an $O(N d)$ reduction completely independent of $K, V, P$!',
        'With $D_i$ precomputed once in a tiny $O(Nd)$ kernel, a single SRAM tile recomputes $S_{ij} = Q_i K_j^\\top / \\sqrt{d}$ ($2 N^2 d$ FLOPs, the recomputation tax!), recovers $P_{ij} = \\exp(S_{ij} - L_i)$, computes $dP_{ij} = dO_i V_j^\\top$, forms $dS_{ij} = P_{ij}(dP_{ij} - D_i)$, and accumulates the three output gradients: $dV_j \\mathrel{+}= P_{ij}^\\top dO_i$, $dK_j \\mathrel{+}= \\frac{1}{\\sqrt{d}} dS_{ij}^\\top Q_i$ ($2 N^2 d$ FLOPs), and $dQ_i \\mathrel{+}= \\frac{1}{\\sqrt{d}} dS_{ij} K_j$ ($2 N^2 d$ FLOPs). Summing all 5 matmuls gives **$10 N^2 d$ FLOPs** (or $5 N^2 d$ causal)—$2.5\\times$ forward FLOPs, yet still strictly $O(N^2 d^2 / M)$ HBM IO!',
        'Now trace the **parallelization & numeric-precision trade-off** between 1-kernel atomic backward vs 2-kernel split backward. If you parallelize the outer loop over KV tiles $(K_j, V_j)$, each threadblock accumulates `(dK_j, dV_j)` privately in FP32 registers and writes them to HBM once with zero contention, but multiple KV blocks write simultaneously to the same `dQ_i` rows—requiring `tl.atomic_add` into an FP32 staging buffer. FP16/BF16 atomics are catastrophically inaccurate and slow; even FP32 atomics are non-associative (breaking bitwise determinism across runs) and contend heavily at long $N$. Running a **2-kernel split backward**—Kernel A (outer KV loop) computing `(dK, dV)` and Kernel B (outer Q loop) computing `dQ`—doubles $Q, K, V$ HBM reads slightly but eliminates all atomic stalls and restores deterministic gradients.'
      ],
      resources: [
        { ref: 'triton_tut', note: 'Trace `_attn_bwd_preprocess`, `_attn_bwd_dkdv`, and `_attn_bwd_dq` in Triton Tutorial 06 to verify every transpose and `sm_scale` factor.' },
        { ref: 'cs336_s2', note: 'Verify the exact `torch.autograd.Function` contract and backward finite-difference tolerance rules in CS336 Assignment 2.' },
        { ref: 'repo_flash_attn', note: 'Inspect FA2’s backward tile sizes and see why backward uses smaller `BLOCK_M`/`BLOCK_N` than forward due to holding 7 live matrices in SRAM.' }
      ]
    },
    stage3: {
      synthesis: [
        'Milakov & Gimelshein (2018) laid the numerical foundation by deriving 2-pass online softmax normalization, eliminating the third HBM pass of textbook safe softmax. FlashAttention-1/2 fused that online recurrence with tiling and the $D_i = \\operatorname{rowsum}(dO_i \\circ O_i)$ backward identity, establishing exact $O(N)$ attention training across Ampere GPUs. Yet as tensor core throughput outpaced SRAM and SFU scaling on Hopper (H100’s BF16 Tensor Cores grew $3.1\\times$ over A100 while SFU `exp2` throughput grew only $\\sim 1.5\\times$), softmax evaluation and synchronous pipeline stalls became the new bottleneck.',
        'Shah et al. (2024, FlashAttention-3) answered Hopper’s microarchitectural shift by breaking the rigid SPMD lockstep model: producer warps issue asynchronous TMA bulk copies while consumer warps overlap `WGMMA` matrix multiplies from step $j$ with `exp2` softmax from step $j-1$ (**ping-pong scheduling**), and blockwise FP8 attention applies a randomized Hadamard transform to suppress outlier channels before E4M3 quantization. Importantly for Triton engineers: portable Triton exposes `num_stages` software pipelining and TMA descriptors, but fine-grained intra-CTA warp-role specialization and register reallocation (`setmaxnreg`) still require CUTLASS/CuTe C++ or specialized kernels like FlashMLA.'
      ],
      paperGuides: {
        online_softmax: 'Read Section 3 (Algorithms 1–3 deriving the running max $m_j$ and rescaled normalizer $d_j$) and Theorem 1 (proving exact algebraic equivalence to 3-pass safe softmax). Scrutinize edge cases when an entire block contains $-\\infty$ masked logits, causing $(-\\infty) - (-\\infty) = \\mathrm{NaN}$ in the rescaling term.',
        flash3: 'Focus on Section 3.1 (Warp-Specialization with TMA producers and WGMMA consumers, Figure 2 pipeline timeline), Section 3.2 (Interleaving WGMMA and SFU softmax across two warp groups), and Section 3.3 (Block quantization + Incoherent Processing via Hadamard transform to reduce FP8 attention RMSE by $2.6\\times$). Scrutinize Figure 5 comparing FA3 BF16/FP8 backward TFLOP/s against FA2 and note why backward still trails forward in % peak.'
      },
      resources: [
        { ref: 'repo_flash_mla', note: 'Inspect how Hopper warp-specialized kernels handle KV compression and async TMA pipelines in production inference.' },
        { ref: 'cs336_vid_triton', note: 'Review the discussion of what Triton abstracts cleanly vs where CUTLASS/PTX hardware primitives still win.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Building `lmse/kernels/flash_bwd.py` cleanly follows the **3-kernel architecture** of Triton Tutorial 06: (1) `_bwd_preprocess` computing $D_i = \\sum_d dO_{id} O_{id}$ in FP32 ($O(Nd)$); (2) `_bwd_dkdv_kernel` parallelized over `(KV_block, B*H)` computing exact `dK_j` and `dV_j` in registers with zero atomics; and (3) `_bwd_dq_kernel` parallelized over `(Q_block, B*H)` computing `dQ_i` cleanly in registers with zero atomics. Notice the causal loop bounds flip symmetrically between the two kernels: in `_bwd_dkdv_kernel`, a key block `start_n` only attends to queries at or *after* it, so the inner query loop starts at `lo = start_n` (`for start_m in range(lo, T, BLOCK_M)`), whereas in `_bwd_dq_kernel`, a query block `start_m` only attends to keys at or *before* it (`hi = min(T, start_m + BLOCK_M)`).',
        'Double-check the exact placement of `sm_scale` ($1/\\sqrt{d}$) and base-2 conversion (`LOG2E = 1.44269504`): forward saved *natural-log* LSE $L_i = \\ln \\sum_j e^{S_{ij}}$. Inside backward, recompute `qk = tl.dot(q, tl.trans(k)) * sm_scale` (natural scale) and `p = tl.exp(qk - l_i[:, None])` (or multiply both `qk` and `l_i` by `LOG2E` and use `tl.math.exp2`—never mix base-2 `qk` with natural-log `l_i`!). And remember the chain-rule factor `sm_scale` on `dQ` and `dK`: since $S = (QK^\\top) \\cdot \\text{scale}$, $dK = (dS^\\top Q) \\cdot \\text{scale}$ and $dQ = (dS K) \\cdot \\text{scale}$—apply `sm_scale` *once* at the end of the `dk` / `dq` accumulation rather than inside every inner tile to save scalar FLOPs!',
        'Wrap forward and backward inside `TritonFlashAttention(torch.autograd.Function)` saving `(q, k, v, out, L)` via `ctx.save_for_backward(...)`, and call `.contiguous()` on `do` inside `backward` so non-contiguous upstream slices never break stride indexing. Before plugging into `LMSE-120M-Base`, pass `torch.autograd.gradcheck` in FP64/FP32 mode on unaligned shape `(B=2, H=3, T=19, D=16)` (testing both `causal=True` and `causal=False`) so every single sign, scale, and mask boundary is mathematically proven.'
      ],
      fullSnippet: `import math
import torch
import triton
import triton.language as tl

@triton.jit
def _bwd_preprocess(O, dO, D, T, D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_m, pid_bh = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_HEAD)
    base = pid_bh * T * D_HEAD + offs_m[:, None] * D_HEAD + offs_d[None, :]
    mask = offs_m[:, None] < T
    o = tl.load(O + base, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(dO + base, mask=mask, other=0.0).to(tl.float32)
    tl.store(D + pid_bh * T + offs_m, tl.sum(o * do, axis=1), mask=offs_m < T)

@triton.jit
def _bwd_dkdv_kernel(
    Q, K, V, dO, L, D, dK, dV, T, sm_scale,
    CAUSAL: tl.constexpr, D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_n, pid_bh = tl.program_id(0), tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_HEAD)
    bh_off = pid_bh * T * D_HEAD
    kv_mask = offs_n[:, None] < T
    k = tl.load(K + bh_off + offs_n[:, None] * D_HEAD + offs_d[None, :], mask=kv_mask, other=0.0)
    v = tl.load(V + bh_off + offs_n[:, None] * D_HEAD + offs_d[None, :], mask=kv_mask, other=0.0)
    dk = tl.zeros([BLOCK_N, D_HEAD], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D_HEAD], dtype=tl.float32)
    lo = (pid_n * BLOCK_N) if CAUSAL else 0

    for start_m in range(lo, T, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q_mask = offs_m[:, None] < T
        q = tl.load(Q + bh_off + offs_m[:, None] * D_HEAD + offs_d[None, :], mask=q_mask, other=0.0)
        do = tl.load(dO + bh_off + offs_m[:, None] * D_HEAD + offs_d[None, :], mask=q_mask, other=0.0)
        lse = tl.load(L + pid_bh * T + offs_m, mask=offs_m < T, other=0.0)
        Di = tl.load(D + pid_bh * T + offs_m, mask=offs_m < T, other=0.0)

        qk = tl.dot(q, tl.trans(k)) * sm_scale
        valid = (offs_m[:, None] < T) & (offs_n[None, :] < T)
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - Di[:, None])
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

    dk = dk * sm_scale
    tl.store(dK + bh_off + offs_n[:, None] * D_HEAD + offs_d[None, :], dk.to(dK.dtype.element_ty), mask=kv_mask)
    tl.store(dV + bh_off + offs_n[:, None] * D_HEAD + offs_d[None, :], dv.to(dV.dtype.element_ty), mask=kv_mask)`,
      resources: [
        { ref: 'triton_tut', note: 'Pair `_bwd_dkdv_kernel` with its symmetric `_bwd_dq_kernel` (outer Q loop) and `torch.autograd.Function` wrapper.' },
        { ref: 'pytorch_prof', note: 'Verify in Chrome trace that `_bwd_preprocess`, `_bwd_dkdv_kernel`, and `_bwd_dq_kernel` launch with zero hidden PyTorch fallback ops.' }
      ]
    },
    stage5: {
      protocol: [
        'Validate `TritonFlashAttention` at two levels: unit gradient parity and end-to-end `LMSE-120M-Base` training integration. First, run `torch.autograd.gradcheck` on small shapes and compare `(dQ, dK, dV)` individually against an FP64 PyTorch reference across $T \\in \\{1, 63, 65, 129, 513\\}$ (`atol=2e-2` in BF16, `< 1e-4` in FP32). Second, plug `TritonFlashAttention` into `CausalSelfAttention` (`lmse/model/attention.py`) and run 200 training steps of `LMSE-120M-Base` at $L \\in \\{512, 1024, 2048, 4096\\}$ comparing **Eager PyTorch**, **your Triton Fwd+Bwd**, and **PyTorch SDPA (`flash_sdp`)** using `torch.profiler.profile(..., profile_memory=True)`.',
        'Healthy end-to-end telemetry at $L=2048$ shows peak training VRAM dropping $>3\\times$ (and avoiding OOM completely at $L=4096$), end-to-end step throughput rising $>2.0\\times$ over Eager, and 200-step training loss matching SDPA within `< 0.005` nats with identical `grad_norm` envelopes. Notice Amdahl’s Law in the profiler breakdown: at $L=512$, attention is only $\\sim 20\\text{–}25\\%$ of total step time (MLP/QKV GEMMs + AdamW dominate), so a $3\\times$ faster attention kernel yields $\\sim 1.15\\times$ full-step speedup; by $L=4096$, attention exceeds $60\\%$ of step time and full-step speedup exceeds $2.5\\times$! Broken telemetry (diverging loss after step 30 or NaN gradients on $T=129$) immediately flags a missing `sm_scale` on `dQ`/`dK` or a mismatched `causal` boundary between `_bwd_dkdv` and `_bwd_dq`.'
      ],
      resources: [
        { ref: 'pytorch_prof', note: 'Export `memory_timeline.html` and operator-breakdown tables to verify $O(N)$ activation memory scaling during backward.' },
        { ref: 'thu_a1b', note: 'Cross-check your unaligned `(dQ, dK, dV)` parity suite against Tsinghua Assignment 1B backward test criteria.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 systems confound an OSDI/MLSys reviewer catches in custom backward-kernel papers is **microbenchmarking forward+backward in isolation while hiding Amdahl’s Law, silent `contiguous()` copies, or `autocast` dtype mismatches in end-to-end training**. A custom `torch.autograd.Function` without explicit `@torch.amp.custom_fwd` / `@torch.amp.custom_bwd` decorators can accidentally force FP32 fallback inside `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, or trigger hidden `tensor.contiguous()` copies on transposed `(B, H, T, D)` views—quietly consuming extra VRAM and adding HBM bandwidth overhead that erases kernel gains!',
        'Reviewers also scrutinize **determinism vs atomic `dQ` contention** and **incomplete gradient checks**: checking only `dQ` or only square power-of-2 shapes (`T=512`) frequently misses indexing bugs in `dK` on the diagonal causal block or non-atomic race conditions. Refute every critique by (1) logging `gradcheck` AND separate max errors for `dQ`, `dK`, `dV` on unaligned `T=129`, (2) verifying bitwise repeatability across 5 identical backward calls (2-kernel non-atomic design!), and (3) reporting full-step `LMSE-120M-Base` MFU and profiler operator shares alongside raw kernel TFLOP/s.'
      ],
      resources: [
        { ref: 'horace_brrr', note: 'Use the profiler attribution mindset to distinguish true kernel acceleration from hidden `.contiguous()` layout conversions.' },
        { ref: 'cs336_s2', note: 'Audit your `autograd.Function` against CS336 Assignment 2’s mixed-precision and gradient-equivalence checklist.' }
      ]
    },
    stage7: {
      blueprint: [
        'Run a focused 1-day systems ablation inside `lmse/kernels/flash_bwd.py`: implement a **1-kernel atomic `dQ` backward** (updating `dQ` via `tl.atomic_add` into an FP32 buffer inside the KV-outer loop alongside `dK, dV`) and race it head-to-head against your **2-kernel split non-atomic backward** (`_bwd_dkdv` + `_bwd_dq`) across $L \\in \\{512, 1024, 2048, 4096\\}$ and batch sizes $B \\in \\{1, 4, 16\\}$. Measure (1) median CUDA-event backward latency, (2) cross-run bitwise determinism (`max_diff` across 10 identical calls), and (3) `dQ` FP32 numerical drift vs FP64 reference.',
        'Falsification criterion: theoretically, 1-kernel atomic backward saves reading `Q, K, V, dO` a second time (winning at small $L$ where HBM reads dominate and contention is mild), but as $L$ grows ($L \\ge 2048$), dozens of KV threadblocks hammer the same early `dQ` rows (`m < 128`, which attend to almost no keys in causal mode or all keys in non-causal mode!), causing atomic serialization and nondeterministic rounding drift. The crossover hypothesis is **falsified** if 2-kernel split backward strictly beats 1-kernel atomic across *all* $L \\ge 512$ (or if atomic contention never materializes even at $L=4096$ non-causal).'
      ],
      resources: [
        { ref: 'repo_flash_attn', note: 'Compare your 1-kernel atomic vs 2-kernel split crossover curve against FA2’s `deterministic` backward flag overhead.' },
        { ref: 'pytorch_prof', note: 'Inspect GPU warp-stall metrics (`nsys` / profiler) to verify atomic L2 serialization vs extra HBM reads.' }
      ]
    }
  },

  17: {
    stage1: {
      commentary: [
        'Training a $\\Psi$-parameter Transformer in mixed-precision AdamW requires **$16\\Psi$ bytes** of persistent model state before a single activation is stored: $2\\Psi$ bytes for BF16 weights, $2\\Psi$ bytes for BF16 gradients, $4\\Psi$ bytes for FP32 master weights, and $8\\Psi$ bytes for FP32 Adam first and second moments ($m_t, v_t$). A 7B model therefore demands $112$ GB of static state alone—already overflowing an 80 GB H100! Standard **Distributed Data Parallelism (DDP)** replicates all $16\\Psi$ bytes redundantly across all $R$ GPUs, wasting $(R - 1)/R$ of total cluster HBM while only parallelizing the microbatch dimension.',
        'The **Zero Redundancy Optimizer (ZeRO, Rajbhandari et al., 2020)** and **PyTorch FSDP** eliminate that replication systematically in three stages across $R$ data-parallel ranks while keeping mathematical equivalence to single-GPU global-batch training. **ZeRO-1** shards only optimizer states ($12\\Psi / R$ bytes, cutting a 7B model on 8 GPUs from $112$ GB to $38.5$ GB) at **literally zero extra communication bytes** over DDP! **ZeRO-2** additionally shards gradients ($2\\Psi / R$); **ZeRO-3 / FSDP** shards the BF16 model weights themselves ($16\\Psi / R$ total persistent bytes—just $14$ GB/GPU for 7B on 8 GPUs!), reconstructing each layer’s weights right before forward/backward via `All-Gather` and freeing them immediately after.',
        'Achieving near-linear scaling efficiency ($>85\\text{–}90\\%$) in DDP or FSDP is an exercise in **hiding collective communication behind Tensor Core compute**. Naive synchronous communication—waiting for the entire backward pass to finish before calling `All-Reduce`, or issuing one NCCL launch per small parameter tensor—exposes full network latency and bandwidth directly on the critical path. Production engines fuse parameters into contiguous **gradient buckets** (DDP) or layer units (FSDP) and overlap backward `Reduce-Scatter` and forward `All-Gather` prefetching on a dedicated CUDA communication stream.'
      ],
      resources: [
        { ref: 'hf_ultrascale', note: 'Read the Data Parallelism & ZeRO-1/2/3/FSDP chapter with step-by-step memory-vs-communication diagrams across 8–64 GPUs.' },
        { ref: 'pku_pdf_parallel', note: 'Study the Ring All-Reduce decomposition into Reduce-Scatter + All-Gather and exact per-rank byte-volume proofs.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Derive the exact **Ring Collective communication bounds** using the $\\alpha\\text{–}\\beta$ network model ($T = \\alpha_{\\mathrm{lat}} + V / B_{\\mathrm{net}}$). To sum a gradient buffer of $S = 2\\Psi$ bytes across $R$ ranks, **Reduce-Scatter** partitions $S$ into $R$ chunks of size $S/R$ and circulates them for $R-1$ ring hops, transferring $\\frac{R-1}{R} S$ bytes per rank so rank $r$ ends with the exact global sum of chunk $r$. **All-Gather** then broadcasts each rank’s $S/R$ chunk in $R-1$ hops for another $\\frac{R-1}{R} S$ bytes per rank. A **Ring All-Reduce** is literally `Reduce-Scatter` followed by `All-Gather`, totaling $V_{\\mathrm{AR}} = 2\\frac{R-1}{R} S \\approx 4\\Psi$ bytes/rank—remarkably *bandwidth-optimal* and independent of $R$ as $R \\to \\infty$!',
        'Now see why **ZeRO-1 costs zero extra bytes over DDP** while **ZeRO-3/FSDP costs exactly $1.5\\times$ DDP**: in DDP, backward runs `All-Reduce` ($2S$ bytes) and every rank redundantly steps all $\\Psi$ AdamW states. In ZeRO-1, backward runs only `Reduce-Scatter` ($S$ bytes), each rank updates only its $1/R$ shard of FP32 master weights + Adam states, and then runs `All-Gather` ($S$ bytes) on the updated BF16 weights—totaling $S + S = 2S$ bytes! In ZeRO-3/FSDP, parameters are freed after forward, so each step needs **one `All-Gather` in forward** ($S$), **one `All-Gather` in backward** ($S$), and **one `Reduce-Scatter` of gradients** ($S$), totaling $V_{\\mathrm{FSDP}} = 3\\frac{R-1}{R}(2\\Psi) = 6\\frac{R-1}{R}\\Psi$ bytes/rank ($1.5\\times$ DDP).',
        'Calculate the **Compute-to-Communication Overlap Condition** (Roofline for distributed training): each rank performs $F = 6 \\Psi B_{\\mathrm{loc}} L$ FLOPs per step at achieved compute rate $P_{\\mathrm{eff}}$, taking $T_{\\mathrm{comp}} = 6 \\Psi B_{\\mathrm{loc}} L / P_{\\mathrm{eff}}$, while FSDP moves $6\\Psi$ bytes over inter-node bandwidth $B_{\\mathrm{net}}$, taking $T_{\\mathrm{comm}} \\approx 6\\Psi / B_{\\mathrm{net}}$. Notice $\\Psi$ cancels completely! Communication is completely hidden ($T_{\\mathrm{comp}} \\ge T_{\\mathrm{comm}}$) if and only if local tokens per step satisfy $B_{\\mathrm{loc}} L \\ge P_{\\mathrm{eff}} / B_{\\mathrm{net}}$ (the **network ridge point**!). On an H100 ($P_{\\mathrm{eff}} \\approx 400$ TFLOP/s) with $50$ GB/s InfiniBand, you need $B_{\\mathrm{loc}} L \\ge 8{,}000$ tokens/GPU/step—which is why tiny microbatches expose communication stalls immediately! Also enforce **token-weighted DDP averaging**: if rank $r$ has $n_r$ unmasked tokens (e.g., variable-length SFT or packed shards), multiply rank $r$’s local mean loss by $R \\cdot n_r / \\sum_k n_k$ before `all_reduce(AVG)` so every token receives equal weight.'
      ],
      resources: [
        { ref: 'jax_scaling_book', note: 'Read Chapters 3–4 deriving the exact network ridge point $B_{\\mathrm{loc}} L \\ge P_{\\mathrm{eff}} / B_{\\mathrm{net}}$ for FSDP overlap.' },
        { ref: 'pku_pdf_memory', note: 'Cross-check activation memory scaling ($O(B_{\\mathrm{loc}} L d n_l)$) against persistent state $16\\Psi / R$ to find when activation checkpointing becomes mandatory.' },
        { ref: 'cs336_s2', note: 'Review Sections 5 & 8.2 of Assignment 2 covering bucketed DDP hooks and optimizer-state sharding invariants.' }
      ]
    },
    stage3: {
      synthesis: [
        'Li et al. (2020, PyTorch DDP) established asynchronous post-accumulate gradient bucketing as the workhorse of multi-GPU training, proving that grouping small tensors into ~25 MB contiguous buckets amortizes NCCL launch latency while initiating Ring All-Reduce in reverse topological order as soon as deep layers finish backward. Rajbhandari et al. (2020, ZeRO) shattered DDP’s memory wall by observing that data-parallel ranks need identical weights *only during the brief millisecond a layer computes*—not persistently across the whole step.',
        'From 2024–2026, PyTorch **FSDP2** (`torchtitan`, per-parameter `DTensor` sharding replacing FSDP1’s fragile `FlatParameter` wrapper) and **Hybrid Sharding (HSDP)** resolved ZeRO-3’s two production pain points: (1) FSDP1’s flat-tensor packing broke per-parameter optimizer rules (like $\\mu$P or Muon 2D-vs-1D splitting) and fragmented CUDA caching allocator pools; (2) across 1,000+ GPUs, full global ZeRO-3 creates cross-node All-Gather congestion, so HSDP runs **FSDP inside each 8-GPU NVLink node** ($R_{\\mathrm{intra}}=8$) and **DDP/ZeRO-1 across InfiniBand nodes** (or overlaps gradient accumulation steps locally with `no_sync()` before syncing once per global step).'
      ],
      paperGuides: {
        ddp: 'Read Section 3 (Gradient Bucketing architecture and Figure 3 showing backward compute vs All-Reduce overlap), Section 4 (Wait-free bucket readiness tracking and why the first backward step rebuilds bucket order dynamically), and Section 5 (throughput vs bucket size ablation). Scrutinize why oversized buckets delay overlap onset while tiny buckets saturate collective launch latency $\\alpha_{\\mathrm{lat}}$.',
        zero: 'Focus on Section 3 (Table 1 & Figure 1 comparing $16\\Psi$ baseline vs $P_{os}, P_{os+g}, P_{os+g+p}$ memory and communication multipliers $1\\times$ vs $1.5\\times$), Section 4 (ZeRO-R residual activation partitioning and contiguous memory buffers), and Section 6 (super-linear speedup claims!). Scrutinize how ZeRO achieves *super-linear* scaling in Figure 4—not by violating Amdahl’s Law, but because freeing weight memory unlocks larger $B_{\\mathrm{loc}}$ that pushes Tensor Cores past the compute ridge point!'
      },
      resources: [
        { ref: 'repo_torchtitan', note: 'Inspect `torchtitan/distributed/parallel_dims.py` and FSDP2 `fully_shard` calls to see modern per-parameter DTensor sharding.' },
        { ref: 'hf_ultrascale', note: 'Study the activation-checkpointing + FSDP interaction charts showing why 33% recompute can raise net throughput by expanding $B_{\\mathrm{loc}}$.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/dist/fsdp_mini.py`, build `MiniZero1Optimizer` (and `BucketedDDP`) cleanly on top of `torch.distributed` so every single invariant executes locally via `torch.multiprocessing.spawn` with the CPU `gloo` backend ($R=2, 4$) AND runs verbatim on multi-GPU `nccl` clusters without changing a line! The cleanest ZeRO-1 implementation packs all trainable parameters into a contiguous flat buffer padded to a multiple of `world_size` $R$, slices out rank $r$’s owned shard `[r*shard_len : (r+1)*shard_len]`, and instantiates a standard FP32 `AdamW` strictly on that $1/R$ FP32 master shard—guaranteeing exact $1/R$ optimizer memory reduction.',
        'Trace the three subtle bugs that silently break hand-written ZeRO/FSDP wrappers: (1) **Gradient accumulation + `no_sync()`**: when accumulating $K$ microbatches before an optimizer step, never call `reduce_scatter` on every microbatch—accumulate local gradients for $K-1$ microbatches and reduce-scatter strictly on the final microbatch, cutting communication volume by $K\\times$! (2) **Global gradient clipping across sharded states**: under ZeRO-1/FSDP, each rank holds only its $1/R$ shard of the reduced gradient vector, so computing local norm $\\|g_r\\|_2^2$ gives the wrong clipping scale! You MUST run `dist.all_reduce(local_sq_norm, op=dist.ReduceOp.SUM)` across the DP group and take `sqrt(global_sq_norm)` before scaling local shards. (3) **Parameter aliasing / tied weights**: if `embed` and `lm_head` share storage, deduplicate by `p.data_ptr()` before flattening so you do not double-count gradients!',
        'For `BucketedDDP`, register `p.register_post_accumulate_grad_hook` on each parameter during init; as backward finishes computing each tensor’s gradient, copy it into its assigned bucket slot, decrement the bucket’s remaining counter, and when `remaining == 0`, immediately launch `dist.all_reduce(bucket.buf, async_op=True)` returning a future handle waited right before `optimizer.step()`. Notice how `register_post_accumulate_grad_hook` works cleanly even with gradient accumulation and does not interfere with autograd graph retention!'
      ],
      fullSnippet: `import torch
import torch.distributed as dist

class MiniZero1Optimizer:
    """From-scratch ZeRO-1: shards FP32 master weights + AdamW states across DP ranks."""
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.1):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        # Deduplicate tied parameters by storage pointer
        seen, self.params = set(), []
        for p in params:
            if p.requires_grad and p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                self.params.append(p)
        self.total_elems = sum(p.numel() for p in self.params)
        self.shard_len = (self.total_elems + self.world - 1) // self.world
        self.padded_len = self.shard_len * self.world
        self.device = self.params[0].device
        self.dtype = self.params[0].dtype

        # Build local 1/R FP32 master shard & AdamW state strictly for owned slice
        flat_init = self._pack_params()
        start, end = self.rank * self.shard_len, (self.rank + 1) * self.shard_len
        self.master_shard = flat_init[start:end].detach().float().clone().requires_grad_(True)
        self.inner_opt = torch.optim.AdamW([self.master_shard], lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    def _pack_params(self) -> torch.Tensor:
        buf = torch.zeros(self.padded_len, device=self.device, dtype=self.dtype)
        off = 0
        for p in self.params:
            n = p.numel()
            buf[off : off + n].copy_(p.data.view(-1))
            off += n
        return buf

    def _pack_grads(self) -> torch.Tensor:
        buf = torch.zeros(self.padded_len, device=self.device, dtype=self.dtype)
        off = 0
        for p in self.params:
            n = p.numel()
            if p.grad is not None:
                buf[off : off + n].copy_(p.grad.view(-1))
            off += n
        return buf

    @torch.no_grad()
    def step(self, max_grad_norm: float | None = 1.0):
        # 1) Reduce-Scatter gradients (1/R volume per rank; AVG across ranks)
        flat_g = self._pack_grads()
        grad_shard = torch.empty(self.shard_len, device=self.device, dtype=self.dtype)
        dist.reduce_scatter_tensor(grad_shard, flat_g, op=dist.ReduceOp.SUM)
        grad_shard.div_(self.world)
        self.master_shard.grad = grad_shard.float()

        # 2) Global L2 grad norm across sharded ranks (mandatory for single-GPU parity!)
        if max_grad_norm is not None:
            sq = self.master_shard.grad.pow(2).sum()
            dist.all_reduce(sq, op=dist.ReduceOp.SUM)
            scale = min(1.0, max_grad_norm / (sq.sqrt().item() + 1e-6))
            self.master_shard.grad.mul_(scale)

        # 3) Local AdamW step on 1/R shard + All-Gather updated weights back to all ranks
        self.inner_opt.step()
        self.inner_opt.zero_grad(set_to_none=True)
        updated_shard = self.master_shard.detach().to(self.dtype)
        gathered = torch.empty(self.padded_len, device=self.device, dtype=self.dtype)
        dist.all_gather_into_tensor(gathered, updated_shard)
        off = 0
        for p in self.params:
            n = p.numel()
            p.data.view(-1).copy_(gathered[off : off + n])
            off += n`,
      resources: [
        { ref: 'cs336_s2', note: 'Verify your `reduce_scatter_tensor` + `all_gather_into_tensor` ZeRO-1 parity against Assignment 2’s distributed tests.' },
        { ref: 'repo_torchtitan', note: 'Compare flat-buffer ZeRO-1 against FSDP2’s per-parameter sharding when handling mixed 2D/1D parameter groups.' }
      ]
    },
    stage5: {
      protocol: [
        'Execute a deterministic two-stage verification suite. Stage A (Local `gloo` Equivalence, <3 min on any machine): spawn $R=2$ and $R=4$ worker processes training a small `LMSE` decoder for 50 steps with `MiniZero1Optimizer` and `BucketedDDP` against a single-process global-batch reference (using identical batch slices per step). Assert (1) **parameter trajectory parity**: `max_param_diff < 1e-5` (FP32) across *all* weights after 50 steps (including global grad clipping!); (2) **unequal-token loss weighting**: give rank 0 two valid tokens and rank 1 eight valid tokens and assert exact gradient match to the concatenated 10-token batch; and (3) **state-byte audit**: confirm `MiniZero1Optimizer` allocates strictly $\\approx 1/R$ the optimizer state bytes of DDP.',
        'Stage B (Multi-GPU Scaling & Overlap Profiling, 2–4 GPUs): benchmark `LMSE-120M-Base` and a `500M` config across `{Naive per-tensor DDP, Bucketed DDP (1MB vs 25MB), MiniZero1, PyTorch FSDP2}` at fixed global batch size (strong scaling) and fixed local batch size (weak scaling), capturing PyTorch Profiler CUDA stream traces. Healthy multi-GPU telemetry shows `Bucketed DDP` (25 MB) hiding $>80\\%$ of backward communication behind compute (strong scaling efficiency $>88\\%$ on NVLink, vs $<60\\%$ for naive per-tensor DDP), and `MiniZero1` matching DDP throughput within $\\pm 3\\%$ while slashing optimizer VRAM by $R\\times$.'
      ],
      resources: [
        { ref: 'pytorch_prof', note: 'Inspect the separate `compute` and `nccl` streams in Chrome Trace to measure exact exposed (un-overlapped) collective tail time.' },
        { ref: 'mit_6172', note: 'Always separate strong scaling (fixed global batch) from weak scaling (fixed per-GPU batch) when reporting scaling efficiency.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'An OSDI/MLSys reviewer spots three fatal flaws in distributed-training benchmarks within 30 seconds: (1) **conflating weak scaling with strong scaling**—keeping local batch size $B_{\\mathrm{loc}}$ fixed as $R$ grows from 1 to 8 increases the *global* batch size $8\\times$, potentially pushing training past $B_{\\mathrm{crit}}$ (Session 07) so throughput scales linearly while *tokens-to-target-loss* degrades! Always label weak vs strong scaling and verify global batch $\\le B_{\\mathrm{crit}}$; (2) **forgetting global gradient norm reduction** in ZeRO/FSDP—clipping local shards independently silently alters effective learning rates as $R$ varies, causing mysterious validation loss differences between 1-GPU and 8-GPU runs; and (3) **ignoring unequal-mask token weighting** on packed/padded SFT batches.',
        'Reviewers also catch **fake overlap numbers**: running a single microbatch at huge sequence length hides communication effortlessly, while real RL/fine-tuning workloads with small $B_{\\mathrm{loc}}$ fall below the network ridge point $P_{\\mathrm{eff}} / B_{\\mathrm{net}}$ and stall completely. Always report **achieved MFU**, **exposed communication % from Profiler traces**, and **exact weight-norm / loss parity against single-GPU global batch** before claiming linear scaling.'
      ],
      resources: [
        { ref: 'hf_ultrascale', note: 'Check the Ultra-Scale Playbook’s MFU and exposed-communication diagnostic plots for NVLink vs Ethernet/InfiniBand.' },
        { ref: 'jax_scaling_book', note: 'Cross-check your weak-vs-strong scaling accounting against the Roofline critical batch size derivation.' }
      ]
    },
    stage7: {
      blueprint: [
        'Run a 1-day **Tapered Gradient Bucketing** experiment inside `lmse/dist/fsdp_mini.py`. In standard uniform-bucket DDP (25 MB everywhere), the very last backward layers (Layer 0 + input embeddings) sit at the end of the backward pass where *zero* compute remains to overlap their All-Reduce—creating an exposed communication tail at the end of every step! Conversely, making the *first* backward bucket (near the LM head) small (e.g., 2–4 MB) starts the NCCL ring immediately instead of waiting for 25 MB to fill, and sizing the *final* bucket tightly isolates Layer 0 from stalling the step.',
        'Modify `BucketedDDP` (~20 lines) to support a configurable bucket schedule `[first_mb, mid_mb, last_mb]` and profile `LMSE-120M-Base` (or `500M`) on 2–4 GPUs (or simulated bandwidth-throttled `gloo`/NCCL) comparing uniform `25 MB` vs tapered `[4 MB, 25 MB, 4 MB]`. Falsification criterion: measure **exposed tail communication time** (time between last backward GEMM kernel and final `all_reduce` completion in PyTorch Profiler). The hypothesis is **falsified** if tapered bucketing reduces exposed tail communication by $<10\\%$ or increases net step time due to extra collective launch latency $\\alpha_{\\mathrm{lat}}$.'
      ],
      resources: [
        { ref: 'pytorch_prof', note: 'Measure exact milliseconds between the final backward matmul event and the final NCCL kernel completion event.' },
        { ref: 'hf_ultrascale', note: 'Reference how PyTorch DDP’s `bucket_cap_mb` (and smaller first bucket `first_bucket_cap_mb=1MB`) tunes overlap in production.' }
      ]
    }
  },

  18: {
    stage1: {
      commentary: [
        'Data Parallelism and FSDP alone eventually hit two brick walls at frontier scale: (1) **activation memory & single-layer latency**—even when parameters are sharded $1/R$, a single GPU must still materialize the full forward activations of a layer at microbatch $B_{\\mathrm{loc}} \\ge 1$, and total global batch size $R \\cdot B_{\\mathrm{loc}} \\cdot L$ cannot grow past critical batch size $B_{\\mathrm{crit}}$ without wasting tokens; (2) **inter-node bandwidth**—running FSDP across thousands of GPUs over slower InfiniBand links exposes All-Gather stalls. Scaling to 70B–671B models therefore requires **3D/5D Parallelism**: combining intra-node **Tensor Parallelism (TP)** + **Sequence Parallelism (SP)**, inter-node **Pipeline Parallelism (PP)**, **Context Parallelism (CP)**, **Expert Parallelism (EP)** for MoE, and **Data Parallelism (DP/FSDP)**.',
        '**Megatron Tensor Parallelism** (Shoeybi et al., 2019) splits individual matrix multiplications *inside* every attention and MLP block across $T_P$ GPUs connected by ultra-fast intra-node NVLink ($400\\text{–}900$ GB/s), requiring just **two synchronous All-Reduces per Transformer block** (one after Attention $W_O$, one after MLP $W_{\\mathrm{down}}$)—a masterpiece of algebraic layout pairing Column-Parallel before Row-Parallel so elementwise nonlinearities (`SwiGLU`/`GeLU`) execute locally with zero communication. **Pipeline Parallelism** slices $L$ layers across $p$ stages over slower inter-node links (sending only thin boundary activations!), but naive GPipe suffers huge idle pipeline bubbles and $O(m)$ activation memory; **1F1B** shrinks activation memory to $O(p)$, and **Zero-Bubble / DualPipe** splits backward into activation-gradient $B_x$ and weight-gradient $B_w$ to pack idle bubble slots nearly completely.',
        'At the arithmetic level, doubling effective Tensor Core throughput on Hopper/Blackwell requires dropping from BF16 to **FP8** (`E4M3` forward, `E5M2` backward). Yet naive per-tensor FP8 scaling fails catastrophically on LLMs because a single activation outlier ($|x| \\sim 100$) forces the global scale factor so high that $99\\%$ of normal coordinates underflow to zero! **Fine-grained blockwise FP8** (DeepSeek-V3: $1 \\times 128$ activation tiles, $128 \\times 128$ weight blocks, promoted to FP32 Tensor Core accumulation every 128 elements) isolates outliers locally and trains a 671B model within $<0.25\\%$ of BF16 loss.'
      ],
      resources: [
        { ref: 'hf_ultrascale', note: 'Study the 3D/5D Parallelism chapters (TP + SP, 1F1B vs Interleaved vs Zero-Bubble PP, and CP/EP topology placement).' },
        { ref: 'deepseek_v3', note: 'Read Sections 3.2–3.3 on DualPipe bidirectional pipeline scheduling and fine-grained $1\\times 128$ / $128\\times 128$ FP8 blockwise quantization.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Trace the exact conjugate autograd operators $(f, g)$ of **Megatron Tensor Parallelism**. In a SwiGLU MLP, $Y = (\\operatorname{SiLU}(X W_{\\mathrm{gate}}) \\odot (X W_{\\mathrm{up}})) W_{\\mathrm{down}}$. Partition both $W_{\\mathrm{gate}}$ and $W_{\\mathrm{up}}$ **column-wise** across $T_P$ ranks ($A = [A_1 \\mid \\dots \\mid A_{T_P}]$). Forward applies $f(X) = X$ (identity—broadcasted input $X$ is already identical on all TP ranks!), computes local slices $H_r = \\operatorname{SiLU}(X W_{\\mathrm{gate}, r}) \\odot (X W_{\\mathrm{up}, r})$ with *zero* communication, and feeds $H_r$ into **row-parallel** $W_{\\mathrm{down}}$ ($B = [B_1; \\dots; B_{T_P}]$). Each rank computes partial sum $Y_r = H_r B_r$ and calls $g(Y_r) = \\operatorname{AllReduce}(Y_r) = \\sum_r Y_r$. Now check the **backward pass**: because $g$ summed outputs in forward, its transpose in backward is identity ($dY_r = dY$); conversely, because $f$ replicated $X$ across $T_P$ branches in forward, its transpose in backward MUST sum the partial input gradients via **`AllReduce(dX_r)`**! Adding **Sequence Parallelism** replaces `AllReduce` with `Reduce-Scatter` before RMSNorm/Residual and `All-Gather` after RMSNorm—moving the *exact same* communication volume $2\\frac{T_P-1}{T_P}(B L d \\cdot 2\\text{B})$ per sublayer while shrinking activation memory of norms/residuals by $1/T_P$!',
        'Next verify **Pipeline Parallelism bubble and memory math**: with $p$ pipeline stages and $m$ microbatches, each forward pass takes $T_f$ and backward takes $T_b \\approx 2 T_f$. In GPipe and **1F1B**, startup and cooldown bubbles waste $(p-1)(T_f + T_b)$ while useful compute is $m(T_f + T_b)$, giving bubble fraction $\\frac{p - 1}{m + p - 1}$. Whereas GPipe holds all $m$ microbatches’ activations in flight simultaneously ($O(m)$ VRAM), **1F1B** enters steady state after $p$ forwards and immediately frees 1 microbatch’s activations on every backward ($O(p)$ VRAM). **Zero-Bubble (ZB-1P)** decouples backward into $B_x = dY W$ (critical path feeding stage $s-1$) and $B_w = dY^\\top X$ (off critical path—only needed before `optimizer.step()`), sliding $B_w$ blocks into the cooldown bubble to push bubble fraction toward $\\frac{(p-1)(T_f + T_{B_x} - T_{B_w})}{m(T_f + T_b)} \\approx 0$!',
        'Finally dissect **FP8 dynamic range & blockwise SQNR**: IEEE/OCP `E4M3` has 1 sign bit, 4 exponent bits, 3 mantissa bits (max representable value $448$, minimum normal $2^{-6} \\approx 0.0156$), while `E5M2` sacrifices 1 mantissa bit for $57{,}344$ max range. Quantizing a tile $X_{\\mathrm{blk}}$ uses scale $s = \\max|X_{\\mathrm{blk}}| / 448$ and rounds $\\hat{X} = s \\cdot \\mathrm{fp8}(X / s)$. Under per-tensor scaling, one activation outlier of $120$ forces $s = 0.268$, quantizing typical entries ($|x| \\approx 0.1$) to coarse subnormals with catastrophic relative error; under DeepSeek-V3’s $1 \\times 128$ tile scaling, that outlier only inflates the scale of its own 128-element token tile, leaving the other $99\\%$ of channels at full 3-bit mantissa precision!'
      ],
      resources: [
        { ref: 'jax_scaling_book', note: 'Read Chapters 5–6 comparing TP+SP, PP (1F1B vs Interleaved), and CP communication volumes and memory footprints analytically.' },
        { ref: 'pku_pdf_parallel', note: 'Verify the exact forward/backward conjugate `(f, g)` autograd table for Column-Parallel vs Row-Parallel layers.' },
        { ref: 'pku_pdf_mixed', note: 'Review floating-point bit layouts (`FP32`, `BF16`, `FP16`, `FP8 E4M3/E5M2`) and dynamic-range underflow calculations.' }
      ]
    },
    stage3: {
      synthesis: [
        'Shoeybi et al. (2019, Megatron-LM) defined the blueprint for intra-node Tensor Parallelism that every frontier training framework (Megatron-Core, TorchTitan, Nanotron) still executes verbatim—extended in 2022 with Sequence Parallelism (Korthikanti et al.) to eliminate replicated LayerNorm/Dropout activations. Yet TP’s two blocking All-Reduces per layer confine it strictly within a single NVLink node ($T_P \\le 8$); crossing nodes requires Pipeline Parallelism, whose bubble overhead historically forced huge microbatch counts $m \\gg p$ and collided with critical batch size limits.',
        'Qi et al. (2024, Zero-Bubble PP) and DeepSeek-V3 (2024, **DualPipe**) broke the pipeline-bubble barrier by exploiting $B_x / B_w$ splitting and bidirectional scheduling—simultaneously overlapping inter-node MoE **Expert Parallelism All-to-All** communication inside DualPipe’s forward-backward overlap windows! The unresolved engineering tension is *complexity and memory vs bubble savings*: ZB-2P and DualPipe require storing $2\\times$ model weights (DualPipe) or extra in-flight activations for deferred $B_w$ passes plus careful global-norm optimizer synchronization, which is why smaller dense clusters still prefer **FSDP2 + TP + Interleaved 1F1B** while massive MoE clusters adopt DualPipe + fine-grained FP8.'
      ],
      paperGuides: {
        megatron: 'Read Section 3 (Figures 3a–3b showing Column-Parallel + Row-Parallel MLP and Attention head sharding, plus the conjugate operators $f$ and $g$) and Section 5 (scaling efficiency across 8–512 GPUs). Scrutinize why input/output embeddings are also vocab-parallelized with a parallel cross-entropy loss to avoid materializing full `(B, L, |V|)` logits on every TP rank.',
        zero_bubble: 'Focus on Section 2 (splitting backward into $B$ for activation grad and $W$ for weight grad, Figure 1 & Figure 2 comparing 1F1B vs ZB-H1/ZB-H2 schedules), Section 3 (Optimizer Step Synchronization & Post-Validation rollback to handle gradient norm/NaN checks without breaking zero-bubble fill), and Table 1 (memory vs throughput trade-off). Scrutinize the exact extra activation memory needed when $W$ passes are deferred.'
      },
      resources: [
        { ref: 'repo_megatron', note: 'Inspect `megatron/core/tensor_parallel/layers.py` (`ColumnParallelLinear`, `RowParallelLinear`, and `_CopyToModelParallelRegion`).' },
        { ref: 'repo_deepgemm', note: 'Study DeepSeek’s FP8 fine-grained $1\\times 128$ / $128\\times 128$ scaling and FP32 accumulation promotion pattern.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/dist/tp_megatron.py`, never forget the **conjugate autograd pair** `_CopyToTP` ($f$) and `_ReduceFromTP` ($g$): beginners routinely write `ColumnParallelLinear` as a plain `F.linear(x, W_r)` and `RowParallelLinear` with `dist.all_reduce(y)`—which passes *forward* equivalence tests identically, yet fails *backward* silently because `dX` never gets all-reduced across TP ranks, leaving upstream `RMSNorm` weights diverged across GPUs after step 1! Wrapping `x = _CopyToTP.apply(x, tp_group)` at the entry of `ColumnParallelLinear` guarantees `dX` is automatically all-reduced during backward, while `_ReduceFromTP.apply(y, tp_group)` all-reduces `y` in forward and passes `dY` straight through in backward.',
        'Watch out for **weight slicing and bias handling** when testing `TensorParallelBlock` against a single-rank `TransformerBlock` at $T_P = 2$: for `ColumnParallelLinear` (`out_features` split by $T_P$), slice `W_full[r*out_local : (r+1)*out_local, :]` and bias `b_full[r*out_local : (r+1)*out_local]`; for `RowParallelLinear` (`in_features` split by $T_P$), slice `W_full[:, r*in_local : (r+1)*in_local]` and add the full bias *after* `_ReduceFromTP` (never before the All-Reduce, otherwise bias gets multiplied by $T_P$!). Similarly, in `TensorParallelAttention`, assert `n_kv_heads % tp_size == 0` so each rank owns a clean integer slice of GQA query and KV heads.',
        'In the companion `lmse/dist/sim_3d.py`, model two realistic hardware topologies explicitly: (a) intra-node NVLink ($B_{\\mathrm{NV}} = 450\\text{–}900$ GB/s bidirectional) for TP/EP, and (b) inter-node InfiniBand ($B_{\\mathrm{IB}} = 50$ GB/s per GPU) for DP/PP/CP. Pair the analytical simulator with an **E4M3 fake-quantizer** comparing per-tensor scaling (`amax = x.abs().max()`) against DeepSeek-V3’s blockwise scaling (`x.view(..., -1, 128).abs().amax(dim=-1, keepdim=True)`) directly on live activations of `LMSE-120M-Base`!'
      ],
      fullSnippet: `import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

class _CopyToTP(torch.autograd.Function):
    """Megatron operator f: identity in forward, All-Reduce dX in backward."""
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x
    @staticmethod
    def backward(ctx, grad_out):
        grad_in = grad_out.clone()
        dist.all_reduce(grad_in, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad_in, None

class _ReduceFromTP(torch.autograd.Function):
    """Megatron operator g: All-Reduce Y in forward, identity in backward."""
    @staticmethod
    def forward(ctx, x, group):
        out = x.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
        return out
    @staticmethod
    def backward(ctx, grad_out):
        return grad_out, None

class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, group=None, bias: bool = False):
        super().__init__()
        self.group = group
        tp = dist.get_world_size(group)
        assert out_features % tp == 0
        self.weight = nn.Parameter(torch.empty(out_features // tp, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features // tp)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_tp = _CopyToTP.apply(x, self.group)
        return F.linear(x_tp, self.weight, self.bias)

class RowParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, group=None, bias: bool = False):
        super().__init__()
        self.group = group
        tp = dist.get_world_size(group)
        assert in_features % tp == 0
        self.weight = nn.Parameter(torch.empty(out_features, in_features // tp))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x_shard: torch.Tensor) -> torch.Tensor:
        partial = F.linear(x_shard, self.weight, None)
        out = _ReduceFromTP.apply(partial, self.group)
        return out + self.bias if self.bias is not None else out

class TensorParallelSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, group=None):
        super().__init__()
        self.w_gate = ColumnParallelLinear(d_model, d_ff, group=group)
        self.w_up   = ColumnParallelLinear(d_model, d_ff, group=group)
        self.w_down = RowParallelLinear(d_ff, d_model, group=group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))`,
      resources: [
        { ref: 'repo_megatron', note: 'Verify how `Megatron-Core` handles RNG state seeding across TP ranks when Dropout is enabled on sharded activations.' },
        { ref: 'repo_torchtitan', note: 'Check `torchtitan/distributed/tensor_parallel.py` for clean TP + FSDP2 2D `DeviceMesh` composition.' }
      ]
    },
    stage5: {
      protocol: [
        'Run three tightly scoped validations for `dist_engine`. Test 1 (Exact TP=2 Forward + Backward Parity on local `gloo` or 2 GPUs): instantiate a full `TransformerBlock` (Attention + SwiGLU + RMSNorm), shard its exact weights into `TensorParallelBlock`, run forward + backward on identical inputs, and assert (a) `max(|Y_tp - Y_ref|) < 1e-5`, (b) `max(|dX_tp - dX_ref|) < 1e-5` (specifically testing `_CopyToTP` backward All-Reduce!), and (c) sharded parameter gradients match slices of `ref` gradients to `< 1e-5`. Test 2 (FP8 Simulation on `LMSE-120M-Base`): evaluate validation BPB on `data_v1` under `{BF16 reference, Per-Tensor E4M3, 1x128 / 128x128 Blockwise E4M3}` and record per-layer activation SQNR and kurtosis.',
        'Test 3 (`sim_3d.py` Topology Optimization): sweep `(DP, TP, PP, CP)` configurations for a 7B Dense model and a 16B/2.4B MoE model on (i) an 8×H100 NVLink node ($900$ GB/s intra-node) and (ii) a 64×GPU InfiniBand cluster ($50$ GB/s inter-node). Healthy telemetry confirms: Blockwise FP8 preserves `LMSE-120M-Base` validation BPB within `< 0.005` of BF16 while Per-Tensor FP8 degrades visibly ($+0.02\\text{–}0.15$ BPB) on outlier layers; and `sim_3d.py` reproduces hand-verified 1F1B bubble fractions $\\frac{p-1}{m+p-1}$ and shows TP collapsing below $20\\%$ MFU if placed across inter-node InfiniBand links.'
      ],
      resources: [
        { ref: 'deepseek_v3', note: 'Compare your per-layer SQNR outlier distribution on `LMSE-120M-Base` against DeepSeek-V3’s FP8 ablation findings (Section 3.3).' },
        { ref: 'hf_ultrascale', note: 'Validate your `sim_3d.py` memory & MFU projections against the Ultra-Scale Playbook’s 8B/70B cluster tables.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 confound an MLSys/OSDI reviewer catches in TP/PP/FP8 papers is **ignoring interconnect hierarchy and RNG/gradient-sync subtleties**. Running a TP benchmark on 2 NVLink GPUs and linearly extrapolating to TP=16 across two nodes is invalid because crossing from NVLink ($900$ GB/s) to InfiniBand ($50$ GB/s) jumps TP All-Reduce latency by $18\\times$—moving TP from $<8\\%$ overhead to $>65\\%$ stalled time! In FP8 simulation papers, reviewers immediately catch **simulating FP8 only on forward weights while leaving backward gradients or high-kurtosis activations in FP32**, or forgetting that Hopper WGMMA FP8 accumulates into lower-precision (~14-bit) internal registers unless promoted to FP32 CUDA cores every 128 K-elements (as DeepSeek-V3 discovered!).',
        'A rigorous reviewer also inspects **boundary-stage pipeline imbalance**: dividing 32 layers cleanly across $p=4$ stages (8 layers each) leaves Stage 0 and Stage 3 overloaded by vocabulary embeddings and the LM-head cross-entropy softmax ($O(B L |V|)$ memory & compute), creating hidden stage-skew bubbles that formula $\\frac{p-1}{m+p-1}$ misses unless modeled explicitly in `sim_3d.py`.'
      ],
      resources: [
        { ref: 'repo_deepep', note: 'Examine how MoE Expert Parallelism All-to-All traffic shifts the inter-node bottleneck differently from Dense TP/PP.' },
        { ref: 'repo_deepgemm', note: 'Review the Hopper FP8 WGMMA 14-bit accumulator truncation phenomenon documented by DeepSeek-V3.' }
      ]
    },
    stage7: {
      blueprint: [
        'Run a 1-day **Layerwise Activation Outlier & Selective-FP8 Autopsy** on your own trained `LMSE-120M-Base` checkpoint using `lmse/dist/sim_3d.py`. For every layer $\\ell \\in [0, 11]$ and every projection (`qkv`, `o_proj`, `gate_up`, `down_proj`, `lm_head`), measure the **outlier ratio** $\\max|X| / \\mathrm{RMS}(X)$, per-tensor E4M3 SQNR, and $1 \\times 128$ blockwise E4M3 SQNR on `data_v1` validation batches. Notice which layers spike (in Pre-Norm Transformers, Layer 0, Layer 1, and `down_proj` in the final 2 layers almost always harbor $10\\text{–}50\\times$ outlier channels!).',
        'Test a concrete systems hypothesis: does keeping just the top-2 worst-SQNR layers (plus embeddings/LM head) in BF16 while running all remaining layers in cheap **per-tensor FP8** match full **$1 \\times 128$ blockwise FP8** validation BPB (within `0.002` BPB) without blockwise scale overhead? Falsification criterion: if selective BF16 on the top-2 outlier layers still trails $1 \\times 128$ blockwise FP8 by $>0.01$ BPB, then outliers are distributed broadly across middle layers too—proving fine-grained blockwise scaling is structurally indispensable rather than a 2-layer edge fix.'
      ],
      resources: [
        { ref: 'deepseek_v3', note: 'Cross-check which modules DeepSeek-V3 keeps in BF16/FP32 (embeddings, LM head, MoE gating, norms, attention) vs FP8 GEMMs.' },
        { ref: 'pku_pdf_mixed', note: 'Use exact E4M3 finite representation bounds ($\\pm 448$, 3-bit mantissa) inside your fake-quantizer.' }
      ]
    }
  },

  19: {
    stage1: {
      commentary: [
        'Session 19 executes the **Strategic Bridge** of the entire curriculum: instead of abandoning our clean `lmse/model/TransformerLM` codebase for opaque third-party wrappers as we enter Post-Training, Reasoning, and Agent RL (Act II), we load real pretrained **`Qwen2.5` / `Qwen3-Base` (0.5B–3B)** weights directly into our own Week 2 `SequenceMixer` decoder via a ~120-line `hf_bridge.py` mapper—verified to `max_diff < 1e-4` against HuggingFace! Every single SFT, DPO, GRPO, and Multi-Turn Agent experiment in Weeks 11–17 now runs natively inside `lmse-lab/` where you own every logit, KV block, and gradient.',
        'Once real weights are loaded, autoregressive **LLM serving** confronts two brutal HBM bottlenecks that are completely different from pretraining. First, **KV-cache fragmentation and static batching**: pre-allocating contiguous `max_seq_len` KV tensors wastes $60\\text{–}80\\%$ of VRAM on internal fragmentation (unused future slots) and external fragmentation (gaps between variable-length requests), while request-level batching forces short replies to sit idle waiting for the longest sequence in the batch. **PagedAttention** (Kwon et al., 2023) borrows virtual memory from operating systems—slicing each sequence’s KV cache into tiny non-contiguous physical pages ($B_{\\mathrm{blk}} = 16$ tokens) indexed by a logical-to-physical **Block Table**, cutting waste to $<4\\%$, unlocking **Copy-on-Write (CoW) prefix sharing** (massive win for GRPO’s $G=8$ rollouts sharing one prompt!), and enabling iteration-level **Continuous Batching**.',
        'Second, **weight-bandwidth starvation during decode**: generating one token at small batch size $B$ reads the entire $2\\Psi$-byte BF16 weight matrix from HBM for just $2B\\Psi$ FLOPs—arithmetic intensity $I \\approx B \\ll I^* \\approx 156\\text{–}295$! Compressing weights $4\\times$ from BF16 to **INT4** directly multiplies decode speed by up to $3\\text{–}4\\times$ and shrinks model VRAM $4\\times$. Naive Round-to-Nearest (RTN) INT4 destroys perplexity because ~1% of channels carry huge activation magnitudes; **AWQ (Activation-Aware Weight Quantization)** (Lin et al., 2024) protects those salient 1% channels via pure per-channel scaling *before* uniform INT4 quantization—recovering near-FP16 accuracy with zero mixed-precision hardware complexity!'
      ],
      resources: [
        { ref: 'pku_pdf_infer', note: 'Read the LLM Inference & Serving slides covering prefill vs decode Roofline intensity, KV-cache sizing, and PagedAttention.' },
        { ref: 'efficientml_mit', note: 'Study MIT 6.5940 Quantization lectures on groupwise INT4, SmoothQuant, and AWQ activation-channel salience.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Audit the exact memory math of **PagedAttention** and **Copy-on-Write prefix sharing**. Without paging, serving $B$ requests with reserved `max_len` $M$ and actual mean length $\\bar{L}$ wastes $B (M - \\bar{L}) \\cdot 2 n_l n_{kv} d_h \\cdot 2$ bytes ($>75\\%$ waste when $M=4096, \\bar{L}=800$). With fixed physical pages of $B_{\\mathrm{blk}} = 16$ tokens, every sequence wastes at most $B_{\\mathrm{blk}} - 1 = 15$ token slots in its *final* page—strictly bounded internal waste and **zero** external fragmentation! Furthermore, when $G$ parallel rollouts (Best-of-$N$ or GRPO) share a common prompt of $L_p$ tokens, all $G$ logical Block Tables point to the exact same $\\lfloor L_p / B_{\\mathrm{blk}} \\rfloor$ physical block IDs with `ref_count = G`. Only when a child sequence writes into a partially filled shared final block does the `BlockManager` trigger **Copy-on-Write** (copying just that 1 block to a fresh physical page and decrementing `ref_count`), slashing GRPO prompt KV memory by $G\\times$!',
        'Now derive the exact **AWQ error-reduction identity**. Uniform symmetric groupwise INT4 (group size $g=128$) maps weight $w$ to $Q(w) = \\Delta \\cdot \\operatorname{clamp}(\\operatorname{round}(w / \\Delta), -8, 7)$ with quantization step $\\Delta = \\max|W_{\\mathrm{grp}}| / 7$ and rounding error $|\\epsilon| \\le \\Delta / 2$. Consider output coordinate $y = \\sum_j w_j x_j$: if channel $j$ has a $10\\times$ larger activation magnitude $|x_j|$, its quantization error $|\\epsilon_j x_j|$ dominates the output! AWQ scales channel $j$ by $s_j > 1$ before quantization and absorbs $1/s_j$ into the preceding RMSNorm/linear layer: $\\hat{y}_j = Q(s_j w_j) \\cdot (x_j / s_j) = (s_j w_j + \\epsilon_j\') (x_j / s_j) = w_j x_j + \\frac{\\epsilon_j\'}{s_j} x_j$. Crucially, as long as scaling the 1% salient channels by $s_j$ barely changes the group maximum ($\\Delta\' \\approx \\Delta$), relative error on those critical channels drops directly by factor **$1 / s_j$**! Finding optimal $s_j = (\\bar{|x_j|})^\\alpha$ via a fast 1D grid search over $\\alpha \\in [0, 1]$ minimizing $\\|W X - Q(W \\operatorname{diag}(s)) \\operatorname{diag}(s)^{-1} X\\|_F^2$ avoids overfitting calibration sets.',
        'Check the exact **HF Weight Bridge (`Qwen2.5` / `Qwen3`)** tensor algebra invariants so zero subtle bugs sneak into Act II: (1) Qwen2.5 has `bias=True` on `q_proj, k_proj, v_proj` and `bias=False` on `o_proj`, whereas **Qwen3** removes QKV biases and adds **per-head `q_norm` and `k_norm` (`RMSNorm(head_dim)`)** right before RoPE! (2) Both use **split-half RoPE** (`[x1, x2] -> [-x2, x1]`, NOT interleaved even/odd pairs) with `rope_theta = 1_000_000.0` (1M base!); (3) `tie_word_embeddings` is `True` on `0.5B/0.6B/1.5B/1.7B` and `False` on `Qwen2.5-3B+`—verify `config.json` dynamically so `lm_head.weight` never stays randomly initialized!'
      ],
      resources: [
        { ref: 'vllm_docs', note: 'Study vLLM’s `BlockSpaceManager` logical-to-physical mapping, reference counting, and Automatic Prefix Caching (APC) design.' },
        { ref: 'mit_65940', note: 'Review the exact AWQ per-channel scaling proof ($\\Delta\' / \\Delta$ ratio) and why activation-based selection beats weight-based selection.' },
        { ref: 'thu_a1a', note: 'Cross-check Tsinghua IIIS Assignment 1A’s Qwen3 weight-mapping table (`q_norm`, `k_norm`, `rope_theta`, tied embeddings) and parity checks.' }
      ]
    },
    stage3: {
      synthesis: [
        'Kwon et al. (2023, SOSP, vLLM/PagedAttention) revolutionized LLM serving by treating KV-cache management as an OS memory-virtualization problem rather than a tensor-padding problem—raising serving throughput $2\\text{–}4\\times$ with zero algorithmic approximation. Lin et al. (2024, MLSys, AWQ) solved the companion weight-bandwidth bottleneck without hardware-unfriendly mixed-precision outliers (unlike LLM.int8()) and without GPTQ’s brittle second-order Hessian overfitting to the calibration set.',
        'In 2024–2026 production engines (vLLM v1, SGLang RadixAttention, TensorRT-LLM), these ideas converged further: SGLang generalized PagedAttention’s CoW prefix sharing into a **Radix Tree** caching shared multi-turn agent histories across requests, while **KV-cache FP8/INT4 quantization** and **MLA** (Session 09) attack the KV-cache footprint directly when model weights are already INT4/FP8 quantized. The remaining tension is *kernel indirection vs short-request overhead*: PagedAttention’s block-table scatter/gather adds slight indexing cost at batch size 1, and AWQ’s W4A16 dequantization kernel only accelerates decode while reverting to compute-bound FP16 GEMM speed during long prefills.'
      ],
      paperGuides: {
        paged: 'Read Section 4 (PagedAttention kernel & Block Table design, Figure 5–6 illustrating logical-to-physical KV mapping), Section 4.3 (Copy-on-Write for parallel sampling & beam search—directly relevant to GRPO!), and Section 5 (Eviction/preemption policies when physical blocks run out). Scrutinize Figure 12 showing how much throughput gain comes from eliminating fragmentation vs continuous batching.',
        awq: 'Focus on Section 3.1 (Table 1 proving protecting 1% weights by *activation magnitude* cuts PPL far more than protecting by *weight magnitude*!), Section 3.2 (the scaling derivation $Q(Ws)(X/s)$ and grid search over $\\alpha \\in [0, 1]$), and Section 4 (generalization across domains when calibrated on a small Pile subset vs GPTQ’s calibration overfitting). Scrutinize Table 4 comparing W4A16 AWQ speedup on desktop vs datacenter GPUs.'
      },
      resources: [
        { ref: 'repo_vllm', note: 'Inspect `vllm/core/block_manager.py` to see exact reference-counting invariants during `fork()` and `free()`.' },
        { ref: 'repo_awq', note: 'Check `awq/quantize/auto_scale.py` for the exact 20-point grid search over $\\alpha \\in [0, 1]$ and LayerNorm scale absorption.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Implementing the three modules cleanly sets up your entire Act II infrastructure. In `lmse/model/hf_bridge.py`, load `safetensors` directly (or `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float32)` once to extract `state_dict`), map every HuggingFace key explicitly (`model.embed_tokens.weight`, `layers.{i}.self_attn.{q,k,v,o}_proj`, optional `q_norm`/`k_norm`, `mlp.{gate,up,down}_proj`, `input_layernorm`, `post_attention_layernorm`, `model.norm`), assert `len(missing) == 0 and len(unexpected) == 0`, and run an automated **multi-token prefill + 10-step incremental KV-cache equivalence check** against HF (`max_diff < 1e-4` in FP32). Testing incremental cached decoding immediately catches RoPE offset off-by-one bugs and GQA `repeat_interleave` head-order mistakes!',
        'In `lmse/serving/paged_kv.py`, design `BlockManager` around a single pool of physical block IDs `[0 .. num_blocks - 1]` with a `ref_count` array initialized to `0`. Every sequence holds `block_table: list[int]` and `seq_len: int`. When `fork_prefix(parent_id, child_id)` creates a sibling GRPO rollout, it copies `parent.block_table` (incrementing `ref_count[blk] += 1` for every block) with **zero KV tensor copies**! When `append_token(seq_id)` writes to the final block `last_blk` and sees `ref_count[last_blk] > 1`, it allocates a fresh physical block `new_blk`, copies just that 1 block’s KV slice (`k_pool[:, new_blk] = k_pool[:, last_blk]`), decrements `ref_count[last_blk] -= 1`, and replaces `block_table[-1] = new_blk`—exact OS Copy-on-Write!',
        'In `lmse/serving/quant.py`, implement `awq_quantize_linear(W, X_calib, group_size=128)` cleanly: compute per-input-channel activation mean `act_scale = X_calib.abs().mean(dim=0).clamp(min=1e-5)`, sweep 20 grid values $\\alpha \\in [0, 1]$ computing `s = act_scale.pow(alpha)` (normalized by geometric mean `s / (s.max() * s.min()).sqrt()` to keep scales well-conditioned), simulate groupwise symmetric INT4 quantization on `W * s[None, :]`, divide back by `s`, and pick the $\\alpha^*$ minimizing calibration output MSE $\\|X W^\\top - X \\hat{W}^\\top\\|_2^2$. Notice that at inference time, `s` is folded directly into the preceding RMSNorm weight (or stored as a tiny 1D FP16 vector) so AWQ executes with zero runtime overhead!'
      ],
      fullSnippet: `import torch

class BlockManager:
    """OS-style PagedAttention physical block allocator with Copy-on-Write prefix sharing."""
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks - 1, -1, -1))
        self.ref_counts = [0] * num_blocks
        self.tables: dict[int, list[int]] = {}
        self.lengths: dict[int, int] = {}

    def _alloc(self) -> int:
        if not self.free_blocks:
            raise RuntimeError("KV cache physical block pool exhausted (trigger preemption)")
        blk = self.free_blocks.pop()
        self.ref_counts[blk] = 1
        return blk

    def allocate_seq(self, seq_id: int, num_tokens: int) -> list[int]:
        n_blks = (num_tokens + self.block_size - 1) // self.block_size
        blks = [self._alloc() for _ in range(n_blks)]
        self.tables[seq_id], self.lengths[seq_id] = blks, num_tokens
        return blks

    def fork_prefix(self, parent_id: int, child_id: int) -> None:
        """Zero-copy prefix sharing for GRPO / Best-of-N rollouts."""
        self.tables[child_id] = list(self.tables[parent_id])
        self.lengths[child_id] = self.lengths[parent_id]
        for blk in self.tables[child_id]:
            self.ref_counts[blk] += 1

    def append_slot(self, seq_id: int, copy_block_fn) -> tuple[int, int]:
        """Return (physical_block_id, offset_in_block), performing CoW if tail block is shared."""
        pos = self.lengths[seq_id]
        blk_idx, offset = divmod(pos, self.block_size)
        table = self.tables[seq_id]
        if offset == 0:
            table.append(self._alloc())
        elif self.ref_counts[table[blk_idx]] > 1:
            old_blk = table[blk_idx]
            new_blk = self._alloc()
            copy_block_fn(old_blk, new_blk)  # Copy only 1 shared tail block!
            self.ref_counts[old_blk] -= 1
            table[blk_idx] = new_blk
        self.lengths[seq_id] = pos + 1
        return table[blk_idx], offset

    def free_seq(self, seq_id: int) -> None:
        for blk in self.tables.pop(seq_id, []):
            self.ref_counts[blk] -= 1
            if self.ref_counts[blk] == 0:
                self.free_blocks.append(blk)
        self.lengths.pop(seq_id, None)

@torch.no_grad()
def awq_quantize_groupwise_int4(W: torch.Tensor, X_calib: torch.Tensor, group_size: int = 128):
    """Activation-aware per-channel scaling + symmetric groupwise INT4 fake-quant."""
    out_f, in_f = W.shape
    act_scale = X_calib.reshape(-1, in_f).abs().mean(dim=0).clamp(min=1e-5)
    ref_out = X_calib @ W.T
    best_err, best_s, best_q = float("inf"), None, None
    for step in range(21):
        alpha = step / 20.0
        s = act_scale.pow(alpha)
        s = s / (s.max() * s.min()).sqrt().clamp(min=1e-5)
        W_s = (W * s[None, :]).view(out_f, -1, group_size)
        delta = W_s.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        q = torch.clamp(torch.round(W_s / delta), -8, 7)
        W_hat = (q * delta).view(out_f, in_f) / s[None, :]
        err = (ref_out - X_calib @ W_hat.T).pow(2).mean().item()
        if err < best_err:
            best_err, best_s, best_q = err, s, W_hat
    return best_q, best_s`,
      resources: [
        { ref: 'repo_vllm', note: 'Compare your `BlockManager.append_slot` CoW trigger against vLLM’s `append_slots` reference-counting test suite.' },
        { ref: 'repo_awq', note: 'Check how `best_s` is folded cleanly into preceding `RMSNorm.weight` so zero extra scaling op is needed at decode.' }
      ]
    },
    stage5: {
      protocol: [
        'Verify all three deliverables on `Qwen2.5-0.5B` / `Qwen3-0.6B` and `1.5B/1.7B Base` (~40 min on 1 GPU). Check 1 (HF Bridge Exactness): test 5 diverse prompts (English, Python code, math, Unicode) through both prefill and 10 greedy cached decode steps; require `max(|lmse_logits - hf_logits|) < 1e-4` (FP32) and `< 2e-2` (BF16) with 100% identical greedy token IDs. Check 2 (Paged KV + CoW Equivalence): verify non-contiguous paged attention matches contiguous KV cache to `< 1e-5` (FP32); fork 8 child sequences from a shared 512-token prompt, diverge all 8, free 4 siblings, and assert the remaining 4 children match unshared generation bit-for-bit with zero leaked blocks (`len(free_blocks) == num_blocks` after freeing all 8!).',
        'Check 3 (AWQ vs RTN Quantization & Continuous Batching): calibrate AWQ on 128 *disjoint* held-out sequences from `data_v1`, then evaluate validation perplexity on both `data_v1` and a math/code split across `{BF16, INT8, RTN-INT4 (g=128), AWQ-INT4 (g=128)}`. Healthy telemetry shows RTN-INT4 degrading PPL visibly ($+0.5\\text{–}2.5$ PPL or collapsing on small 0.5B models) while AWQ-INT4 recovers $>97\\text{–}98\\%$ of BF16 PPL at identical 4-bit weight storage, and `ContinuousBatchScheduler + PagedKVCache` lifting mixed-length decode throughput $>2.5\\times$ over static padded batching.'
      ],
      resources: [
        { ref: 'qwen3_tech', note: 'Check Qwen3-0.6B/1.7B architecture specs (`head_dim=128`, `q_norm`/`k_norm`, GQA ratio) when verifying `hf_bridge.py`.' },
        { ref: 'lilian_inference', note: 'Review quantization PPL sensitivity tables and KV-cache memory utilization curves across batch sizes.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'An MLSys reviewer dissecting quantization and serving implementations checks three classic traps: (1) **Calibration-set leakage in AWQ**: calibrating channel scales `act_scale` on the *same* dataset (e.g., WikiText-2) used to report perplexity artificially flatters AWQ—and worse, calibrating only on English prose can silently destroy **Code or Math reasoning accuracy** (where different outlier channels fire!) even when WikiText PPL looks spotless; (2) **Fake INT4 speedup via FP16 dequantization**: running `W_hat = q * delta` in eager PyTorch actually *slows down* inference because it adds dequantization overhead while still executing FP16 reads/writes—clearly distinguish *accuracy simulation* (fake-quant PPL) from *fused W4A16 Triton/Marlin kernel latency*!',
        'On the PagedAttention side, reviewers catch **silent reference-counting leaks and unmeasured preemption overhead**: if freeing a forked sequence forgets to guard `ref_count == 0`, blocks either leak permanently (causing slow OOM after 1,000 requests) or get prematurely reused by another request, corrupting KV caches silently! Always include a stress test running 500 random allocate/fork/diverge/free cycles asserting `len(free_blocks) == num_blocks` at quiescence.'
      ],
      resources: [
        { ref: 'mit_65940', note: 'Check MIT 6.5940’s calibration-set domain-shift ablations showing why multi-domain calibration (Web + Code + Math) is critical.' },
        { ref: 'vllm_docs', note: 'Review vLLM’s prefix-caching hit-rate and block-table memory accounting diagnostics.' }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day **GRPO Shared-Prefix Stress Benchmark** directly inside `lmse/serving/paged_kv.py` that prepares your engine for Weeks 13–15. In GRPO / Best-of-$N$ reasoning rollouts, every prompt of length $L_p = 1024$ spawns $G = 8$ or $16$ stochastic completions of length $L_o = 256\\text{–}512$. Compare (a) naive unshared KV cache (re-prefilling or duplicating the prompt $G$ times) against (b) your `BlockManager.fork_prefix()` Copy-on-Write shared-prefix PagedKV engine on `Qwen-0.5B/1.5B` loaded via `hf_bridge.py`, measuring peak KV VRAM, prefill wall-clock time, and max concurrent prompts before OOM.',
        'Falsification criterion: analytically, for $L_p = 1024, L_o = 256, G = 8$, unshared KV needs $8 \\times 1280 = 10{,}240$ token slots whereas CoW shared-prefix needs only $1024 + 8 \\times 256 = 3{,}072$ slots—a **$3.33\\times$ theoretical KV VRAM reduction** plus an **$8\\times$ prefill FLOPs reduction**! Your prototype is **falsified** (indicating a hidden CoW over-copying bug or block-table overhead) if measured KV VRAM savings fall below $2.8\\times$ or end-to-end rollout throughput gains fall below $1.5\\times$.'
      ],
      resources: [
        { ref: 'repo_vllm', note: 'Reference vLLM’s `n > 1` parallel sampling CoW path when benchmarking your GRPO rollout batching loop.' },
        { ref: 'pku_pdf_infer', note: 'Verify your analytical prefill-vs-decode time split for $L_p=1024, L_o=256, G=8$ against Roofline predictions.' }
      ]
    }
  },

  20: {
    stage1: {
      commentary: [
        'Every autoregressive decode step at small batch size ($B \\in [1, 8]$) sits deeply below the GPU’s Roofline ridge point: to generate *one single token*, the GPU hauls billions of weight bytes across HBM while utilizing $<2\\%$ of its Tensor Cores. **Speculative Decoding** (Leviathan et al., 2023; Chen et al., 2023) turns that wasted compute headroom into free wall-clock acceleration without changing a *single bit* of the target model’s probability distribution!',
        'The mechanism exploits a fundamental asymmetry of Transformers: generating $\\gamma$ tokens sequentially requires $\\gamma$ memory-bound forward passes, whereas *scoring* $\\gamma + 1$ candidate tokens simultaneously in **one parallel forward pass** reads the target weights from HBM *only once*—costing virtually the same wall-clock latency as 1 decode step as long as $B(\\gamma + 1) < I^*$! A tiny, fast **draft model** $q$ (e.g., `Qwen-0.5B` drafting for `Qwen-3B` or `1.5B`, or a Multi-Token Prediction head as in DeepSeek-V3) proposes $\\gamma$ tokens cheaply; the large **target model** $p$ verifies all $\\gamma + 1$ positions in parallel, and **modified rejection sampling** guarantees that every emitted token follows $p(x)$ *mathematically identically*—not approximately!',
        'Closing Pillar 3, we pair `spec_decode.py` with `paged_kv.py` and `quant.py` into **`serving_engine_v1`** and evaluate it under **real production serving metrics** rather than misleading offline `tokens/sec` averages. Interactive users care about **TTFT** (Time-To-First-Token, governed by prefill compute and queueing) and **TPOT** (Time-Per-Output-Token, governed by decode bandwidth and prefill interference). Under open-loop Poisson arrivals, colocation of long prefills stalls running decodes and craters **Goodput** (requests/sec meeting *both* TTFT and TPOT SLAs simultaneously)—motivating **Chunked Prefill** (Sarathi) and **Prefill–Decode Disaggregation** (DistServe, Zhong et al., 2024).'
      ],
      resources: [
        { ref: 'lilian_inference', note: 'Read the Speculative Decoding derivation and continuous-batching / serving latency sections.' },
        { ref: 'pku_pdf_infer', note: 'Review the exact TTFT, TPOT, Goodput, and Prefill–Decode interference Roofline diagrams.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Verify the exact **Losslessness Proof** of Speculative Decoding step by step so you never introduce a subtle sampling bias in code. Given draft token $x_i \\sim q(x)$ and target distribution $p(x)$ at step $i$, draw $u \\sim \\mathrm{Uniform}[0, 1]$ and accept $x_i$ if $u \\le \\min\\!\\left(1, \\frac{p(x_i)}{q(x_i)}\\right)$. The probability of drafting $x$ AND accepting it is $q(x)\\min(1, p(x)/q(x)) = \\min(p(x), q(x))$. Summing over the vocabulary gives total acceptance probability $\\alpha = \\sum_y \\min(p(y), q(y)) = 1 - \\mathrm{TV}(p, q)$ (directly governed by Total Variation distance between draft and target!), so rejection occurs with probability $\\beta = 1 - \\alpha$. Upon rejection, we resample from the normalized positive residual $p\'(x) = \\frac{\\max(0, p(x) - q(x))}{Z}$ where $Z = \\sum_y \\max(0, p(y) - q(y))$. Since $\\max(0, p - q) + \\min(p, q) = p$, summing over $y$ proves $Z + \\alpha = 1 \\implies Z = 1 - \\alpha = \\beta$! Thus $\\mathbb{P}(\\text{emit } x) = \\min(p(x), q(x)) + \\beta \\cdot \\frac{\\max(0, p(x) - q(x))}{\\beta} = \\min(p(x), q(x)) + \\max(0, p(x) - q(x)) = p(x)$—exact identity at *every* temperature $T > 0$!',
        'Now dissect the **expected speedup and Roofline batch-size crossover**. If each step accepts with i.i.d. probability $\\alpha$, the number of tokens emitted per verification cycle (always at least 1, up to $\\gamma + 1$ when all $\\gamma$ accept plus the free bonus token from target logits $p_{\\gamma+1}$!) is a truncated geometric sum $\\mathbb{E}[\\tau] = \\frac{1 - \\alpha^{\\gamma+1}}{1 - \\alpha}$. Letting $c = T_{\\mathrm{draft}} / T_{\\mathrm{target}}$ be the draft-to-target latency ratio and $k(\\gamma, B) = T_{\\mathrm{verify}}(\\gamma+1, B) / T_{\\mathrm{target}}(1, B)$ be the parallel verification overhead factor, net wall-clock speedup is $S = \\frac{\\mathbb{E}[\\tau]}{\\gamma c + k(\\gamma, B)}$. At $B=1$, $k(\\gamma, 1) \\approx 1.05$ (bandwidth-bound!), so $\\alpha=0.8, \\gamma=4, c=0.1$ yields $S \\approx 3.36 / 1.45 = 2.3\\times$; at $B=64$, $B(\\gamma+1) = 320 > I^*$ pushes target verification into the compute-bound ceiling where $k(\\gamma, 64) \\approx 4.2$, crashing speedup to $S = 3.36 / 4.6 = 0.73\\times$ (a net *slowdown*)!',
        'On the serving queueing side, connect **Little’s Law** ($L = \\lambda W$: average concurrent requests $L$ equals arrival rate $\\lambda$ times mean latency $W$) to **Goodput** under open-loop Poisson arrivals ($\\Delta t \\sim \\mathrm{Exp}(\\lambda)$). Unlike closed-loop benchmarking (fixed $N$ clients sending a new request only after receiving a reply, which artificially caps queue depth and hides latency explosions!), open-loop arrivals keep arriving at rate $\\lambda$ even when the GPU stalls during a 4,096-token prefill—exposing the sharp cliff where P99 TTFT and TPOT blow past SLAs and Goodput collapses to zero.'
      ],
      resources: [
        { ref: 'jax_scaling_book', note: 'Study Chapter 7 on inference arithmetic intensity, batch-size ridge points, and why speculative decoding loses steam at high concurrency.' },
        { ref: 'vllm_docs', note: 'Review vLLM’s speculative decoding configuration (`num_speculative_tokens`, draft-model vs n-gram vs Eagle/MTP) and `bench serve` open-loop metrics.' },
        { ref: 'mit_6172', note: 'Check queueing theory, open-loop vs closed-loop load generation, and trace-boundary censoring discipline.' }
      ]
    },
    stage3: {
      synthesis: [
        'Leviathan et al. (2023, ICML) and Chen et al. (2023) established lossless speculative decoding with an independent small draft model—proving that exact target-distribution preservation requires zero retraining of the target model. Yet deploying a separate draft model introduces operational friction (two sets of weights/KV caches, mandatory identical tokenizers, and draft drift after post-training). Between 2024 and 2026, the frontier moved sharply toward **self-drafting and tree verification**: **Medusa / EAGLE-2 / DeepSeek-V3 Multi-Token Prediction (MTP)** attach tiny lightweight draft heads directly onto the target model’s hidden states (achieving $c < 0.03$ and higher $\\alpha$ without a separate KV cache!), while tree-attention masks verify multiple branching drafts simultaneously.',
        'In parallel, Zhong et al. (2024, OSDI, **DistServe**) reframed serving optimization around **SLA-constrained Goodput** rather than raw tokens/sec, demonstrating that colocating compute-bound prefill and bandwidth-bound decode on the same GPU forces an impossible trade-off between TTFT and TPOT—solved cleanly by disaggregating prefill GPUs and decode GPUs connected via fast KV-cache transfer. The practical tension for smaller clusters (1–4 GPUs) is **Chunked Prefill** (Sarathi-Serve, slicing long prefills into 512-token chunks piggybacked onto decode batches) vs full DistServe disaggregation, which requires $\\ge 2$ GPUs and high inter-GPU bandwidth to transfer KV caches without hurting TTFT.'
      ],
      paperGuides: {
        spec_dec: 'Focus on Section 2.3 (Algorithm 1: exact modified rejection sampling loop), Appendix A.1 (Theorem 1 proving $P(\\text{emit } x) = p(x)$ identically), and Section 3 (Equation 1 for $\\mathbb{E}[\\tau]$ and optimal $\\gamma^*$ as a function of $\\alpha$ and cost ratio $c$). Scrutinize Section 3.4’s assumption that target verification cost $T_{\\mathrm{verify}}(\\gamma+1) \\approx T_{\\mathrm{target}}(1)$—ask at what exact batch size $B$ that assumption breaks on your GPU!',
        distserve: 'Read Section 2 (Figure 3 quantifying severe TPOT spikes caused by prefill-decode interference), Section 3–4 (Goodput definition under joint TTFT + TPOT SLAs and prefill/decode parallelism decoupling—e.g. lower TP for prefill, higher TP for decode!), and Section 6 (evaluation comparing vLLM, Sarathi Chunked Prefill, and DistServe). Scrutinize how KV-cache transfer latency over PCIe vs NVLink/InfiniBand constrains disaggregation.'
      },
      resources: [
        { ref: 'deepseek_v3', note: 'Read Section 2.3 on Multi-Token Prediction (MTP) to see how modern frontier models build zero-overhead speculative drafting straight into pretraining.' },
        { ref: 'repo_vllm', note: 'Inspect `vllm/spec_decode/rejection_sampler.py` to see vectorized GPU rejection sampling and numerical clamping guards.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Three implementation bugs silently break 80% of first-time `lmse/serving/spec_decode.py` implementations—and **none of them are caught by greedy ($T = 0$) testing alone!** Bug 1: **off-by-one target logit alignment**. If prefix ends at token `last_tok` (already in KV cache up to `prefix_len - 1`) and the draft model generates $\\gamma$ tokens `[x_1, ..., x_gamma]`, you feed `[last_tok, x_1, ..., x_gamma]` (length $\\gamma + 1$) into `target_model`: target logits at index `0` predict `x_1` (matching `q_1`), index `i` predicts `x_{i+1}`, and index `gamma` predicts the **bonus token** $x_{\\gamma+1}$ if all $\\gamma$ tokens accept! Shifting by 1 index verifies every token against the wrong context.',
        'Bug 2: **KV-cache rollback corruption on rejection**. Suppose all $\\gamma$ draft tokens were appended into `draft_kv` (now at length `L + gamma`) and all $\\gamma + 1$ verification tokens were appended into `target_kv` (now at length `L + gamma + 1`). If rejection occurs at step `i` ($0 \\le i < \\gamma$), you accept `x_1 .. x_i` plus the resampled token `x_res` (total `i + 1` new tokens!) and MUST truncate *both* `target_kv` and `draft_kv` cleanly back to length `L + i` (so the newly accepted `x_res` becomes the next `last_tok` fed cleanly on the next cycle!). Failing to roll back rejected KV pages leaks future rejected tokens into RoPE positions and attention keys, subtly poisoning subsequent generations.',
        'Bug 3: **numerical division-by-zero & temperature mismatch**. Always apply the *exact same* temperature $T$ and top-$p$/top-$k$ nucleus filter to both `draft_logits` and `target_logits` *before* computing probabilities $q$ and $p$—applying top-$p$ only to target or sampling raw logits breaks the losslessness theorem! Guard `p_i / q_i.clamp(min=1e-12)` and `diff = (p_dist - q_dist).clamp(min=0.0)` with a safe fallback to `p_dist` if `diff.sum() < 1e-9` (which occurs in FP32 when $p \\equiv q$ up to rounding).'
      ],
      fullSnippet: `import torch
import torch.nn.functional as F

def _sample_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    return F.softmax(logits.float() / temperature, dim=-1)

@torch.no_grad()
def speculative_step(
    target_model, draft_model, target_kv, draft_kv, last_tok: torch.Tensor, gamma: int = 4, temperature: float = 1.0
) -> tuple[list[int], int]:
    """Exact lossless speculative decoding step with KV rollback on both draft & target.
    last_tok: (1, 1) token not yet ingested into target_kv / draft_kv."""
    base_len = target_kv.seq_len
    draft_tokens, draft_probs = [], []
    cur = last_tok

    # 1) Draft gamma candidate tokens sequentially using cheap draft model
    for _ in range(gamma):
        d_logits = draft_model.forward_with_cache(cur, draft_kv)[:, -1, :]
        q = _sample_probs(d_logits, temperature)[0]
        tok = torch.multinomial(q, num_samples=1) if temperature > 0 else q.argmax(keepdim=True)
        draft_tokens.append(int(tok.item()))
        draft_probs.append(q)
        cur = tok.view(1, 1)

    # 2) Single parallel target forward pass on [last_tok, x_1, ..., x_gamma] (length gamma + 1)
    verify_ids = torch.tensor([[int(last_tok.item())] + draft_tokens], device=last_tok.device)
    t_logits = target_model.forward_with_cache(verify_ids, target_kv)[0]  # (gamma+1, V)

    # 3) Modified rejection sampling loop (exact target distribution p(x) guaranteed)
    accepted: list[int] = []
    for i in range(gamma):
        p = _sample_probs(t_logits[i : i + 1], temperature)[0]
        q = draft_probs[i]
        x_i = draft_tokens[i]
        accept_prob = min(1.0, float(p[x_i].item()) / max(float(q[x_i].item()), 1e-12))
        if torch.rand((), device=p.device).item() <= accept_prob:
            accepted.append(x_i)
        else:
            residual = torch.clamp(p - q, min=0.0)
            res_sum = residual.sum()
            resample_dist = (residual / res_sum) if res_sum > 1e-9 else p
            new_tok = int(torch.multinomial(resample_dist, num_samples=1).item())
            accepted.append(new_tok)
            # Roll back both KV caches to base_len + len(accepted) (excluding new_tok, fed next step)
            target_kv.truncate(base_len + i + 1)
            draft_kv.truncate(base_len + i + 1)
            return accepted, i  # i draft tokens accepted + 1 resampled token

    # All gamma accepted: sample free bonus token from t_logits[gamma]
    p_bonus = _sample_probs(t_logits[gamma : gamma + 1], temperature)[0]
    bonus_tok = int((torch.multinomial(p_bonus, 1) if temperature > 0 else p_bonus.argmax()).item())
    accepted.append(bonus_tok)
    # target_kv already consumed [last_tok, x_1..x_gamma] (length base_len + gamma + 1);
    # draft_kv consumed [last_tok, x_1..x_{gamma-1}] (length base_len + gamma) -> sync x_gamma on next step or feed now
    draft_model.forward_with_cache(torch.tensor([[draft_tokens[-1]]], device=last_tok.device), draft_kv)
    return accepted, gamma`,
      resources: [
        { ref: 'repo_vllm', note: 'Notice the subtle final-line `draft_kv` catch-up when all $\\gamma$ tokens accept—verify `draft_kv.seq_len == target_kv.seq_len` at every exit!' },
        { ref: 'vllm_docs', note: 'Cross-check how PagedKV `truncate()` frees or decrements physical tail blocks on rejection without leaking blocks.' }
      ]
    },
    stage5: {
      protocol: [
        'Validate `serving_engine_v1` (`hf_bridge` + `paged_kv` + `quant` + `spec_decode`) with a two-part statistical & systems protocol (~35 min on 1 GPU using `Qwen-0.5B` drafting `Qwen-1.5B` or `3B`). Part 1 (Mathematical Losslessness Proof): (a) at $T=0$, verify 20 prompts generate **100% bit-identical token sequences** to target decoding; (b) at $T=1.0$, draw $N=2{,}000$ single-step next-token samples from a fixed controlled prefix (or restrict to top-50 bins + tail) under Standard Target vs Speculative Decoding and run a Pearson $\\chi^2$ goodness-of-fit test—requiring $p\\text{-value} > 0.05$ (confirming the `norm(max(0, p - q))` branch is exact!); (c) inject forced rejections and assert `target_kv` and `draft_kv` tensors match non-speculative KV states to `< 1e-5`.',
        'Part 2 (Domain $\\alpha/\\gamma$ & Open-Loop Goodput Profiling): sweep domain `{Code, Math, English Prose}`, draft length $\\gamma \\in \\{2, 4, 8\\}$, and batch size $B \\in \\{1, 4, 16\\}$. Healthy telemetry shows $\\alpha_{\\mathrm{code}} \\approx 0.78\\text{–}0.88 > \\alpha_{\\mathrm{math}} \\approx 0.68\\text{–}0.78 > \\alpha_{\\mathrm{prose}} \\approx 0.55\\text{–}0.68$, yielding $1.8\\text{–}2.5\\times$ net wall-clock speedup at $B=1$ and shrinking toward $\\le 1.1\\times$ by $B=16$. Finally, run an **open-loop Poisson load generator** (arrival rates $\\lambda \\in \\{0.5, 1, 2, 4, 8\\}$ req/s) plotting P50/P99 TTFT, P50/P99 TPOT, and joint Goodput (`TTFT <= 300ms` AND `TPOT <= 40ms`) to expose the saturation cliff where raw `tok/s` stays flat while Goodput crashes.'
      ],
      resources: [
        { ref: 'mit_1805_studio', note: 'Use the exact $\\chi^2$ goodness-of-fit test (with minimum expected bin count $\\ge 5$) and bootstrap CIs on $\\alpha$ and P99 TPOT.' },
        { ref: 'mit_6172', note: 'Verify your open-loop load generator uses async scheduled arrival timestamps (never waiting on previous responses) and retains timed-out requests in the Goodput denominator.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'An OSDI/ICML reviewer immediately flags three fatal flaws in speculative decoding and serving evaluations: (1) **Testing losslessness only at greedy $T=0$**: greedy decoding only checks `argmax(p) == argmax(q)` and *never* exercises the residual distribution `norm(max(0, p - q))`! A broken sampler that resamples from raw `p` instead of `norm(max(0, p - q))` passes greedy tests 100% while silently distorting stochastic sampling distributions (invalidating RL/GRPO rollouts in Weeks 13–15!). (2) **Reporting acceptance rate $\\alpha$ or $\\mathbb{E}[\\tau]$ without wall-clock speedup**: a giant draft model gives $\\alpha = 0.92$ yet runs slower than target-only decoding once draft time $\\gamma c$ and KV rollback overhead are included!',
        'In serving benchmarks, the #1 systems confound is **closed-loop load generation and censored trace cutoffs**: sending requests from $N=16$ synchronous threads hides queueing explosion (making P99 TTFT look falsely bounded!), while discarding unfinished in-flight requests at the end of a 60-second benchmark drops the slowest stragglers and inflates Goodput. Refute every critique with (a) a $T=1.0$ $\\chi^2$ test, (b) end-to-end wall-clock latency including draft + rollback across $B \\in \\{1, 4, 16\\}$, and (c) true open-loop Poisson arrivals with full uncensored drain.'
      ],
      resources: [
        { ref: 'vllm_docs', note: 'Check vLLM’s open-loop benchmark harness design (`--request-rate` Poisson arrivals and full request completion accounting).' },
        { ref: 'jax_scaling_book', note: 'Verify your batch-size speedup collapse against the theoretical bandwidth-to-compute Roofline crossover.' }
      ]
    },
    stage7: {
      blueprint: [
        'Upgrade `lmse/serving/spec_decode.py` in 1 day with **Entropy-Adaptive Dynamic Drafting** (~15 lines of code) and test whether it beats fixed $\\gamma$ on mixed reasoning/coding workloads (the exact workload `serving_engine_v1` will run for GRPO in Week 13!). In standard fixed-$\\gamma$ SpecDec, drafting $\\gamma = 6$ tokens across a high-entropy branching reasoning step wastes $4\\text{–}5$ draft forward passes that are almost certain to be rejected on step 1, while fixing $\\gamma = 2$ under-utilizes predictable Python boilerplate where $\\alpha > 0.95$. Inside your draft loop, track the draft confidence $\\max_v q_i(v)$ (or Shannon entropy $H(q_i) = -\\sum_v q_i \\ln q_i$) and **break early** as soon as $\\max q_i < \\tau_p$ (e.g., $\\tau_p \\in \\{0.35, 0.50, 0.65\\}$) up to $\\gamma_{\\max} = 8$!',
        'Notice the beauty of the losslessness proof: because stopping the draft loop early depends *strictly* on the draft distribution $q_1 \\dots q_i$ (never peeking at target $p$!), every verification step remains **100% mathematically lossless**! Benchmark fixed $\\gamma \\in \\{2, 4, 6, 8\\}$ vs adaptive $(\\gamma_{\\max}=8, \\tau_p)$ on a 50/50 mixture of Python code completion and chain-of-thought math prompts. Falsification criterion: adaptive drafting is **falsified** if its net wall-clock tokens/sec fails to beat the best single fixed $\\gamma^*$ by at least $+8\\%$ on the mixed workload (meaning early-exit savings are smaller than the extra target verification passes triggered on false-alarm low-confidence tokens).'
      ],
      resources: [
        { ref: 'lilian_inference', note: 'Review adaptive draft-length heuristics and how expected tokens $\\mathbb{E}[\\tau]$ varies across high-entropy vs low-entropy spans.' },
        { ref: 'repo_vllm', note: 'Check how dynamic draft-length stopping interacts cleanly with your `serving_engine_v1` batched rollout interface for Week 13 GRPO.' }
      ]
    }
  }
});
