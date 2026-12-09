'use strict';

SESSIONS.push(
  {
    id: 15,
    week: 8,
    pillar: 3,
    hours: 5,
    title: 'GPU Roofline Modeling, Online Softmax & Triton FlashAttention Forward',
    artifactIn: ['LMSE-120M-Base (lmse/model/attention.py)'],
    artifactOut: 'lmse/kernels/flash_fwd.py',
    evalSuite: 'Eval-Systems',
    firstPrinciples: {
      hook: 'Standard attention materializes an $O(N^2)$ score/probability matrix in slow GPU HBM (~2–3 TB/s), spending almost all wall-clock time waiting on memory reads/writes while $100\\text{–}989$ TFLOP/s Tensor Cores sit idle.',
      failureOfPrior: 'PyTorch eager attention executes 4 separate HBM kernel launches ($QK^\\top \\to \\text{mask} \\to \\text{softmax} \\to PV$), scaling memory usage quadratically ($O(BHN^2)$) and running strictly memory-bandwidth bound at long contexts.'
    },
    deepTheory: {
      derivation: [
        'Under the **Roofline Model**, a kernel performing $F$ FLOPs and transferring $Q$ bytes across HBM has lower-bound runtime $T \\ge \\max(F/P_{\\mathrm{peak}}, Q/B_{\\mathrm{HBM}})$ and arithmetic intensity $I = F/Q$. On an A100/H100 (ridge point $I^* = P_{\\mathrm{peak}}/B_{\\mathrm{HBM}} \\approx 150\\text{–}300$ FLOP/byte), naive attention transfers $\\Theta(N^2)$ bytes for $\\Theta(N^2 d)$ FLOPs ($I \\approx O(d)$ masked by 4 passes), hitting the bandwidth ceiling.',
        '**Online Softmax (Milakov & Gimelshein)** computes exact softmax without ever storing the full row in HBM by maintaining running max $m_i$, running denominator $l_i$, and unnormalized output accumulator $u_i$ across key-value tiles $(K_j, V_j)$ loaded into fast on-chip **SRAM** (~20 TB/s). When tile $j$ yields local max $\\tilde{m}_{ij}$, set $m_i^{\\mathrm{new}} = \\max(m_i, \\tilde{m}_{ij})$, rescale old state by $e^{m_i - m_i^{\\mathrm{new}}}$, and accumulate.',
        'FlashAttention-2 flips the loop order (outer loop over query blocks $Q_i$ across SMs/threadblocks, inner loop over KV tiles $K_j, V_j$), caches only $O(N)$ log-sum-exp $L_i = m_i + \\ln l_i$ for backward, skips all upper-triangular causal blocks ($j > i$) completely, and trims HBM traffic to $\\Theta(N^2 d^2 M_{\\mathrm{SRAM}}^{-1})$ — $10\\times$ lower IO than naive attention.'
      ],
      equations: '$$T \\ge \\max\\!\\left(\\frac{F}{P_{\\mathrm{peak}}},\\; \\frac{Q}{B_{\\mathrm{HBM}}}\\right), \\qquad m^{\\mathrm{new}} = \\max(m, \\tilde{m}_{ij}), \\quad \\alpha = e^{m - m^{\\mathrm{new}}}, \\quad \\tilde{P}_{ij} = e^{S_{ij} - m^{\\mathrm{new}}}$$\n$$l^{\\mathrm{new}} = \\alpha l + \\operatorname{rowsum}(\\tilde{P}_{ij}), \\qquad O_i^{\\mathrm{new}} = \\alpha O_i + \\tilde{P}_{ij} V_j, \\qquad O_i^{\\mathrm{final}} = O_i / l_i$$',
      assumptions: [
        { assumption: 'Every query row $i$ contains at least one unmasked valid key $j$ (e.g., $j \\le i$ under causal masking).', breaksWhen: 'In an arbitrary/block-sparse mask where an entire query row is masked ($-\\infty$ everywhere), $m^{\\mathrm{new}} = -\\infty$ causes $(-\\infty) - (-\\infty) = \\mathrm{NaN}$ inside $\\exp(m - m^{\\mathrm{new}})$ unless empty tiles are explicitly guarded!' },
        { assumption: 'On-chip SRAM / register budget comfortably holds tiles $(B_r, B_c, d)$ concurrently without register spilling.', breaksWhen: 'Choosing oversized tiles $(B_r = 128, B_c = 128, d = 128)$ overflows SM registers into slow local HBM memory ("spilling") and drops active warps/occupancy, making the kernel slower than smaller tiles!' }
      ],
      workedExample: 'Suppose A100 has $P = 312$ TFLOP/s (BF16) and $B = 2.0$ TB/s $\\implies$ ridge point $I^* = 156$ FLOP/byte. For $N = 4096, d = 128$, FlashAttention transfers $Q, K, V, O$ once ($4 \\times 4096 \\times 128 \\times 2 = 4$ MiB per head) and performs $4 N^2 d = 8.59$ GFLOPs per head, yielding arithmetic intensity $I \\approx 2{,}048$ FLOP/byte $\\gg 156$ — transforming attention from severely memory-bound into deeply **compute-bound**!',
      checkQuestion: 'In a Triton FlashAttention kernel where sequence length $T = 129$ and tile size $B_c = 64$, why does masking memory loads with `other=0.0` (zero-padding invalid keys $j \\ge 129$) *without* also adding `-inf` to attention scores corrupt the output?',
      checkAnswer: 'Zero-padding key vectors puts $k_j = \\mathbf{0}$ in SRAM, producing dot-product score $s_{ij} = q_i^\\top \\mathbf{0} = 0.0$. Inside softmax, $\\exp(0.0) = 1.0 > 0$, so every padded invalid key steals probability mass from real keys! You MUST apply both a **pointer/address mask** (`mask=(j < T)`) for safe loads AND a **score mask** (`tl.where(valid_j & causal, s_ij, -float("inf"))`) before `exp`.'
    },
    research: {
      papers: ['flash1', 'flash2'],
      critiquePrompt: 'Compare Dao et al. (2022, FlashAttention-1) against Dao (2023, FlashAttention-2). Analyze the two key architectural changes in FA2 (outer-loop $Q$ vs outer-loop $KV$, and delaying division by $l_i$ to the epilogue + reducing non-matmul FLOPs) and evaluate how much speedup came from IO reduction vs Tensor Core warp utilization.',
      sourceRefs: [
        { key: 'triton_tut', guide: 'Study Triton Tutorial 06 (`06-fused-attention.html`): block pointers, strides, online rescaling, and causal skipping.' },
        { key: 'cs336_s2', guide: 'Section 2 & 4: Benchmarking script, PyTorch Profiler / Nsight, and Triton FlashAttention forward.' },
        { key: 'mit_6172', guide: 'Measurement & timing discipline: warm-up iterations, CUDA events, and clock-throttling variance.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/kernels/flash_fwd.py',
      spec: 'Implement `triton_flash_attn_fwd(q, k, v, causal=True)` supporting arbitrary unaligned sequence lengths $T$, head dims $d \\in \\{64, 128\\}$, BF16/FP16 inputs with **FP32 accumulator** (`acc`), causal half-tile skipping, and returning `(out, logsumexp_L)` needed by S16 backward.',
      invariants: [
        'Boundary & unaligned length test: matches PyTorch FP32 reference within `atol=1e-2, rtol=1e-2` (BF16) and `1e-5` (FP32) for $T \\in \\{1, 63, 64, 65, 129, 1025\\}$.',
        'Peak memory scaling: peak allocated VRAM scales linearly $O(N)$ rather than $O(N^2)$ across $N \\in [512, 8192]$.',
        'CUDA-event timing discipline: reports warmed-up median over 50 runs using `torch.cuda.Event(enable_timing=True)`.'
      ],
      snippet: `@triton.jit
def _flash_fwd_kernel(Q, K, V, Out, L, stride_qz, ..., BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Maintain m_i, l_i, acc in tl.float32; apply causal + boundary score mask (-1e9 / -inf); divide acc/l_i once at end`
    },
    experimentation: {
      hypothesis: 'Triton FlashAttention Forward eliminates the $O(N^2)$ VRAM wall and beats eager PyTorch attention in latency for $N \\ge 512$, while oversized block tiles `(128, 128)` degrade throughput on consumer/server GPUs due to register spilling.',
      baselines: ['Eager PyTorch Attention', 'PyTorch `F.scaled_dot_product_attention` (cuDNN/Flash backend)'],
      ablationMatrix: 'Sweep $N \\in \\{256, 512, 1024, 2048, 4096, 8192\\}$ and tile sizes `(BLOCK_M, BLOCK_N) \\in \\{(32,32), (64,64), (128,64), (128,128)\\}$; measure latency, achieved TFLOP/s (vs Roofline ceiling), and peak VRAM.',
      computeBudget: '1 GPU (A100/H100/RTX 4090, ~25 min profiling + autotune).'
    },
    criticalEval: {
      checklist: [
        'Did you explicitly call `torch.cuda.synchronize()` / CUDA events rather than `time.perf_counter()` around async CUDA launches?',
        'Did you verify that `L = m_i + tl.log(l_i)` saved by your forward kernel matches exact `torch.logsumexp(S, dim=-1)` across all causal rows?',
        'Did you inspect why your Triton kernel lags or matches PyTorch SDPA at $N=256$ (launch overhead) vs $N=4096$ (shared memory/warp occupancy)?'
      ],
      deliverable: 'Roofline plot + Memory/Latency vs $N$ benchmark + verified `flash_fwd.py`.'
    },
    innovation: {
      openGap: 'Custom attention variants like **QK logit soft-capping** ($c \\tanh(S/c)$, Gemma-2/3) or **Sliding-Window + Sink Attention** require materializing $O(N^2)$ masks/intermediates in eager PyTorch because standard SDPA lacks fused support.',
      microHypotheses: [
        'Fuse **tanh logit soft-capping** + **sliding-window causal mask** directly inside your Triton `flash_fwd.py` kernel (looping only over `[max(0, i - W), i]` KV blocks!) and benchmark speedup & memory savings vs eager PyTorch at $N=4096$.'
      ],
      predictionPrompt: 'Predict the speedup factor at $N=4096, W=512$ when combining window-block skipping with fused soft-capping vs eager PyTorch.'
    }
  },
  {
    id: 16,
    week: 8,
    pillar: 3,
    hours: 6,
    title: 'FlashAttention Backward Recomputation, Warp Partitioning & Drop-In Model Acceleration',
    artifactIn: ['LMSE-120M-Base', 'lmse/kernels/flash_fwd.py'],
    artifactOut: 'triton_flash_attn (lmse/kernels/flash_bwd.py plugged into LMSE-120M-Base)',
    evalSuite: 'Eval-Systems',
    firstPrinciples: {
      hook: 'A fast forward pass is useless for pretraining if backward still saves or materializes the $O(N^2)$ attention matrix $P$ — wiping out all memory savings and re-exposing the HBM bottleneck.',
      failureOfPrior: 'Standard PyTorch autograd checkpoints $P = \\operatorname{softmax}(QK^\\top/\\sqrt{d})$ during forward for backward use ($O(BHN^2)$ activation memory), forcing aggressive activation checkpointing or tiny batch sizes.'
    },
    deepTheory: {
      derivation: [
        'During backward we receive $dO$ and need $(dQ, dK, dV)$ without ever storing $P \\in \\mathbb{R}^{N \\times N}$. Because forward saved only $O$ and the 1D log-sum-exp vector $L_i = \\log \\sum_j e^{S_{ij}}$ ($O(N)$ memory!), any SRAM tile $(i, j)$ can **recompute** exact attention probabilities on the fly: $P_{ij} = \\exp(Q_i K_j^\\top / \\sqrt{d} - L_i)$.',
        'Derive the softmax backward Jacobian trick in SRAM: $dP_{ij} = dO_i V_j^\\top$, and since $P_{ij} = \\exp(S_{ij} - L_i)$, multiplying by the row-wise softmax Jacobian $J_i = \\operatorname{diag}(p_i) - p_i p_i^\\top$ gives $dS_{ij} = P_{ij} \\left(dP_{ij} - \\sum_k P_{ik} dP_{ik}\\right)$. Notice that $\\sum_k P_{ik} dP_{ik} = \\sum_k P_{ik} (dO_i v_k^\\top) = dO_i \\cdot (\\sum_k P_{ik} v_k)^\\top = \\operatorname{rowsum}(dO_i \\circ O_i) \\equiv D_i$!',
        'Thus a lightweight $O(N)$ pre-pass computes $D_i = \\operatorname{rowsum}(dO_i \\circ O_i)$, and the tiled backward kernel accumulates $dV_j \\mathrel{+}= P_{ij}^\\top dO_i$, $dK_j \\mathrel{+}= dS_{ij}^\\top Q_i / \\sqrt{d}$ (inner loop over $Q_i$, zero atomic contention on $K, V$!), and $dQ_i \\mathrel{+}= dS_{ij} K_j / \\sqrt{d}$ (either via atomic adds or a separate $Q$-outer-loop kernel as in FA2/FA3!).'
      ],
      equations: '$$P_{ij} = \\exp\\!\\left(\\frac{Q_i K_j^\\top}{\\sqrt{d}} - L_i\\right), \\qquad D_i = \\operatorname{rowsum}(dO_i \\circ O_i)$$\n$$dS_{ij} = P_{ij}\\,(dO_i V_j^\\top - D_i), \\qquad dV_j = \\sum_i P_{ij}^\\top dO_i, \\quad dK_j = \\frac{1}{\\sqrt{d}}\\sum_i dS_{ij}^\\top Q_i, \\quad dQ_i = \\frac{1}{\\sqrt{d}}\\sum_j dS_{ij} K_j$$',
      assumptions: [
        { assumption: 'Deterministic `atomic_add` or split-kernel $dQ$ accumulation preserves gradient accuracy without nondeterministic FP rounding blowing up variance.', breaksWhen: 'Using FP16 `tl.atomic_add` across many KV tiles introduces non-associative rounding error and nondeterminism across runs; use FP32 staging buffers or a separate $Q$-outer pass for exact reproducibility.' },
        { assumption: 'Recomputing $P_{ij}$ in SRAM costs less wall-clock time than reading $P$ from HBM.', breaksWhen: 'On tiny sequence lengths ($N \\le 128$) or ultra-small head dims, kernel launch + recomputation overhead exceeds simple HBM traffic.' }
      ],
      workedExample: 'Verify the identity $D_i = \\operatorname{rowsum}(dO_i \\circ O_i)$ numerically on 1 query row of length $2$ ($d=2$): let $p = [0.8, 0.2]$, $V = [[1, 0], [0, 2]]$, $dO = [3, 1]$. Then $O = p V = [0.8, 0.4]$. Direct calculation: $dP = dO \\cdot V^\\top = [3, 2]$, so $\\sum_k p_k dP_k = 0.8(3) + 0.2(2) = 2.8$. Using the trick: $\\operatorname{rowsum}(dO \\circ O) = 3(0.8) + 1(0.4) = 2.4 + 0.4 = 2.8$ — exact match without knowing $V$ or $P$!',
      checkQuestion: 'Why does FlashAttention-2 parallelize its **backward** pass with an outer loop over *KV tiles* $(K_j, V_j)$ (unlike forward which parallelizes over $Q_i$) — and what happens to $dQ_i$ updates in that layout?',
      checkAnswer: 'In the $KV$-outer / $Q$-inner backward layout, each threadblock owns $(dK_j, dV_j)$ locally in registers/SRAM and writes them to HBM **once** at the end without atomics. Because multiple $KV$ blocks simultaneously contribute to the same $dQ_i$, $dQ_i$ must either use `atomic_add` into an FP32 buffer or be computed by a second $Q$-outer/KV-inner pass (as FlashAttention-3 / tuned Triton kernels often do to avoid slow atomic contention).'
    },
    research: {
      papers: ['online_softmax', 'flash3'],
      critiquePrompt: 'Read Milakov & Gimelshein (2018) alongside Shah et al. (2024, FlashAttention-3). Analyze how FA3 breaks Hopper hardware bottlenecks via warp-specialization (producer TMA async memory warps overlapping consumer WGMMA Tensor Core warps) and incoherent processing for FP8 attention — and identify which parts of FA3 cannot be expressed directly in portable Triton.',
      sourceRefs: [
        { key: 'triton_tut', guide: 'Study the backward pre-pass (`_attn_bwd_preprocess`) and `dQ` / `dK, dV` Triton kernels.' },
        { key: 'pytorch_prof', guide: 'Capture PyTorch Profiler memory timeline & CUDA kernel traces (`nsys`/Chrome trace) inside `LMSE-120M-Base`.' },
        { key: 'cs336_s2', guide: 'Wrap forward + backward inside `torch.autograd.Function` and verify full end-to-end backward parity.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/kernels/flash_bwd.py',
      spec: 'Implement `triton_flash_attn_bwd` (preprocessing $D_i$, $dK/dV$ pass, and $dQ$ pass) wrapped with `flash_fwd.py` inside a clean `torch.autograd.Function` (`TritonFlashAttention`). Register it as an optional backend inside `CausalSelfAttention` (`lmse/model/attention.py`) and benchmark full training step speedup on `LMSE-120M-Base`.',
      invariants: [
        'Autograd parity: `(dQ, dK, dV)` match PyTorch FP32 reference within `atol=2e-2` (BF16) and `1e-4` (FP32) across causal & unaligned shapes.',
        'Finite-difference `gradcheck`: passes `torch.autograd.gradcheck` in FP64/FP32 mode on small tensor shapes.',
        'Drop-in training parity: 200 training steps of `LMSE-120M-Base` using `TritonFlashAttention` match PyTorch SDPA loss trajectory while cutting peak activation VRAM at $L=2048$.'
      ],
      snippet: `class TritonFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal: bool = True):
        out, L = triton_flash_attn_fwd(q, k, v, causal=causal)
        ctx.save_for_backward(q, k, v, out, L)
        ctx.causal = causal
        return out
    @staticmethod
    def backward(ctx, do): ...`
    },
    experimentation: {
      hypothesis: 'Replacing eager attention in `LMSE-120M-Base` with your `TritonFlashAttention` (Fwd+Bwd) cuts peak training VRAM by $>3\\times$ and raises tokens/sec by $>2\\times$ at sequence length $L=2048$.',
      baselines: ['Eager PyTorch Attention (Fwd+Bwd)', 'PyTorch SDPA (`flash_sdp`)'],
      ablationMatrix: 'Profile full forward+backward+optimizer step of `LMSE-120M-Base` at $L \\in \\{512, 1024, 2048, 4096\\}$ comparing Eager vs your Triton kernel vs PyTorch SDPA; compare Profiler trace breakdowns (attention vs linear GEMMs vs optimizer).',
      computeBudget: '1 GPU (~30 min profiling + training step verification).'
    },
    criticalEval: {
      checklist: [
        'Did you test `dQ, dK, dV` *individually* on non-square/unaligned lengths ($T=129$), where indexing bugs frequently hide in $dQ$ vs $dK$?',
        'Did you account for Amdahl’s Law: if attention is only 25% of step time at $L=512$, verify why overall step speedup is smaller than raw attention kernel speedup?',
        'Did you verify that `TritonFlashAttention` does not break `torch.cuda.amp.autocast` or gradient clipping?'
      ],
      deliverable: 'Profiler trace comparison + `gradcheck` report + `triton_flash_attn` integrated into `LMSE-120M-Base`.'
    },
    innovation: {
      openGap: 'FlashAttention backward computes $dK, dV$ and $dQ$ by reading $Q, K, V, dO$ multiple times across two separate loops or atomic writes.',
      microHypotheses: [
        'Compare a **2-kernel backward** (separate clean `dKdV` kernel and `dQ` kernel without atomics) against a **1-kernel atomic `dQ`** implementation on determinism and throughput across $L \\in [512, 4096]$.'
      ],
      predictionPrompt: 'Predict at what sequence length $L$ atomic contention on `dQ` flips from negligible to measurable slowdown compared to a separate non-atomic `dQ` pass.'
    }
  },
  {
    id: 17,
    week: 9,
    pillar: 3,
    hours: 5,
    title: 'Collective Communication Bounds, ZeRO-1/2/3 & Mini-FSDP Implementation',
    artifactIn: ['LMSE-120M-Base + triton_flash_attn'],
    artifactOut: 'lmse/dist/fsdp_mini.py',
    evalSuite: 'Eval-Systems',
    firstPrinciples: {
      hook: 'Once model weights + optimizer states exceed single-GPU HBM ($16\\Psi$ bytes in mixed-precision AdamW, e.g. 112 GB for a 7B model), replication breaks; scaling out demands sharding state across ranks while hiding collective communication behind compute.',
      failureOfPrior: 'Naive Data Parallelism (DDP) duplicates all parameters, gradients, and AdamW states on every GPU, wasting $(R-1)/R$ of cluster HBM; naive layer-by-layer blocking communication stalls Tensor Cores on every step.'
    },
    deepTheory: {
      derivation: [
        'Let $\\Psi$ be parameter count, $R$ be DP ranks, and $S = 2\\Psi$ bytes (BF16 weights/grads). A **Ring All-Reduce** splits $S$ into $R$ chunks, running Reduce-Scatter ($\\frac{R-1}{R} S$ bytes sent/rank) followed by All-Gather ($\\frac{R-1}{R} S$ bytes sent/rank) for total traffic $2\\frac{R-1}{R}S$ bytes/rank. Crucially, if microbatches are divided properly, DP communication scales with $\\Psi$ while compute scales with $B_{\\mathrm{local}} L \\Psi$.',
        '**ZeRO (Zero Redundancy Optimizer)** eliminates replication progressively across $R$ ranks: **ZeRO-1** shards optimizer states ($12\\Psi / R$ bytes, same $2S$ comm via Reduce-Scatter + All-Gather of updated params); **ZeRO-2** also shards gradients ($2\\Psi / R$); **ZeRO-3 / FSDP** shards BF16 weights too ($\\Psi \\cdot 16 / R$ total persistent bytes!), using **All-Gather** right before a layer’s forward/backward and **Reduce-Scatter** on gradients right after, raising total comm from $2S$ to $3S$ (or $1.5\\times$ DDP) — which is hidden via **prefetching** the next layer’s All-Gather during current-layer compute!',
        'Recall the **token-weighted DDP averaging trap**: if rank $r$ has $n_r$ valid tokens (with unequal sequence masking), naive `all_reduce(AVG)` gives each rank equal weight $1/R$ instead of $n_r / \\sum_k n_k$, biasing gradients unless local loss is scaled by $R \\cdot n_r / N_{\\mathrm{global}}$.'
      ],
      equations: '$$\\text{Per-Rank Memory: } M_{\\mathrm{DDP}} = 16\\Psi, \\quad M_{\\mathrm{ZeRO1}} = 4\\Psi + \\frac{12\\Psi}{R}, \\quad M_{\\mathrm{FSDP/ZeRO3}} = \\frac{16\\Psi}{R}$$\n$$\\text{Comm Volume/Rank: } V_{\\mathrm{DDP/Z1/Z2}} \\approx 2\\frac{R-1}{R}(2\\Psi), \\quad V_{\\mathrm{FSDP}} \\approx 3\\frac{R-1}{R}(2\\Psi)$$',
      assumptions: [
        { assumption: 'Compute time per Transformer block exceeds the All-Gather / Reduce-Scatter communication time ($T_{\\mathrm{comp}} > T_{\\mathrm{comm}}$) so async prefetch fully hides bandwidth.', breaksWhen: 'Microbatch size $B_{\\mathrm{local}}$ is too small (e.g., $B_{\\mathrm{local}}=1$) or interconnect is slow PCIe/Ethernet instead of NVLink, exposing communication directly on the critical path.' },
        { assumption: 'Backward gradient hooks fire reliably in reverse execution order so buckets overlap with earlier-layer compute.', breaksWhen: 'Using tiny individual tensor all-reduces instead of contiguous **gradient bucketing** saturates NCCL launch latency; conversely, giant buckets wait too long before starting communication.' }
      ],
      workedExample: 'Calculate per-rank persistent memory for a $\\Psi = 1\\text{B}$ model across $R = 8$ GPUs (BF16 weights + grads, FP32 master + Adam moments = $16\\Psi = 16$ GB). DDP: $16$ GB/GPU. ZeRO-1: $4 + 12/8 = 5.5$ GB/GPU. ZeRO-2: $2 + 14/8 = 3.75$ GB/GPU. FSDP/ZeRO-3: $16/8 = 2.0$ GB/GPU! At $50$ GB/s inter-GPU bandwidth, $3S = 6$ GB communication takes $\\approx 105$ ms if un-overlapped; overlapping behind 150 ms of forward+backward compute yields near-linear scaling.',
      checkQuestion: 'Why does **ZeRO-1** achieve massive memory savings ($16\\Psi \\to 4\\Psi + 12\\Psi/R$) at **zero extra communication bytes** compared to standard DDP?',
      checkAnswer: 'Standard DDP runs All-Reduce on gradients (`Reduce-Scatter + All-Gather` = $2S$ bytes) and then every rank updates all weights redundantly. ZeRO-1 simply stops after `Reduce-Scatter` ($S$ bytes): each rank now holds the exact summed gradient for only its $1/R$ shard of optimizer states, updates its $1/R$ shard of master weights, and runs `All-Gather` ($S$ bytes) on the updated BF16 parameters — totaling the exact same $S + S = 2S$ bytes!'
    },
    research: {
      papers: ['ddp', 'zero'],
      critiquePrompt: 'Compare Li et al. (2020, PyTorch DDP bucketing) against Rajbhandari et al. (2020, ZeRO). Audit ZeRO-3/FSDP’s vulnerability to activation memory spikes when microbatch size is increased to stay compute-bound, and analyze the exact trade-off between **Activation Checkpointing** (adding 33% compute for $1.5\\times$ comm overlap headroom) and **FSDP**. ',
      sourceRefs: [
        { key: 'cs336_s2', guide: 'Sections 5 & 8.2: Implement naive DDP, bucketed DDP, optimizer-state sharding (ZeRO-1), and verify single-GPU equivalence.' },
        { key: 'pku_llm', guide: 'Lecture 12: Distributed training — DDP, ZeRO stages, and overlap analysis.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/dist/fsdp_mini.py',
      spec: 'Implement from scratch using `torch.distributed` (works on multi-GPU `nccl` AND multi-process CPU `gloo` so every invariant runs locally even on 1 machine!): (1) `BucketedDDP` with post-accumulate grad hooks, and (2) `MiniZero1` / `MiniFSDP` parameter-sharded wrapper for `LMSE-120M-Base`.',
      invariants: [
        'Bitwise/numerical trajectory parity: 50 steps of `MiniZero1` / `MiniFSDP` across $R=2$ or $R=4$ ranks (`gloo` or `nccl`) matches single-rank global-batch training to `max_param_diff < 1e-5` (FP32).',
        'Unequal-token weighting test: when rank 0 has 2 valid tokens and rank 1 has 8 valid tokens, weighted gradient matches single-rank concatenated batch exactly.',
        'Peak memory drop check: `MiniZero1` and `MiniFSDP` strictly verify expected per-rank parameter/optimizer byte reductions.'
      ],
      snippet: `class MiniZero1Optimizer:
    # Shard flat param list across ranks [0..R-1]; step() only on local shard
    # Sync gradients via dist.reduce_scatter, then dist.all_gather updated BF16 params`
    },
    experimentation: {
      hypothesis: 'Bucketed DDP overlaps backward communication with compute to beat unbucketed per-tensor DDP, while `MiniZero1` shrinks optimizer memory by $\\sim 3\\times$ across 4 ranks with negligible throughput loss.',
      baselines: ['Single-GPU global batch', 'Naive per-parameter DDP', 'Bucketed DDP'],
      ablationMatrix: 'Verify correctness on CPU `gloo` ($R=2, 4$), then if 2–4 cloud GPUs are rented for 2 hours, benchmark `LMSE-120M-Base` & a `500M` config across `{Naive DDP, Bucketed DDP (bucket=1MB/25MB), MiniZero1, FSDP}` measuring peak VRAM and scaling efficiency.',
      computeBudget: 'Local `gloo` tests (< 5 min) + optional 2–4× GPU cloud burst (~1–2 hours, ~\$4–\$8).'
    },
    criticalEval: {
      checklist: [
        'Did you verify that `MiniZero1` and `BucketedDDP` match *single-GPU* weights after 50 steps, not just loss?',
        'Did you measure scaling efficiency at **fixed global batch size** (weak vs strong scaling clearly labeled)?',
        'Did you separate All-Reduce latency overhead (many small tensors) from raw bandwidth time?'
      ],
      deliverable: 'Multi-rank parity log + DDP/ZeRO-1/FSDP memory & scaling table.'
    },
    innovation: {
      openGap: 'Uniform bucket sizes in DDP/FSDP often wait too long on the final backward layers (embedding/first block) where no compute remains to overlap communication.',
      microHypotheses: [
        'Implement a **tapered bucket schedule** (larger buckets in deep layers, smaller final bucket near layer 0) and measure exposed tail communication time in PyTorch Profiler.'
      ],
      predictionPrompt: 'Predict why the *first* Transformer layer (last in backward) is always on the exposed communication critical path unless its bucket is small.'
    }
  },
  {
    id: 18,
    week: 9,
    pillar: 3,
    hours: 5,
    title: 'Megatron Tensor Parallelism, 1F1B/Zero-Bubble Pipeline Schedules & FP8 Blockwise',
    artifactIn: ['LMSE-120M-Base', 'lmse/dist/fsdp_mini.py'],
    artifactOut: 'dist_engine (lmse/dist/tp_megatron.py, lmse/dist/sim_3d.py)',
    evalSuite: 'Eval-Systems',
    firstPrinciples: {
      hook: 'Even with FSDP, single-layer activations at huge batch/context or single-GPU latency limits require splitting *individual matrix multiplications* and *layers* across GPUs — trading ultra-low-latency intra-node NVLink bandwidth against inter-node Pipeline bubbles and FP8 quantization error.',
      failureOfPrior: 'Pure Data Parallelism cannot fit activations of very large sequences or exceed critical batch size $B_{\\mathrm{crit}}$; naive Pipeline Parallelism wastes $(p-1)/p$ GPU time in idle bubbles, while global per-tensor FP8 scaling suffers severe outlier clipping.'
    },
    deepTheory: {
      derivation: [
        '**Megatron Tensor Parallelism (TP)**: Partition MLP `Y = GeLU/SwiGLU(X A) B` with **Column-Parallel** $A = [A_1 \\mid A_2]$ (no comm before activation, because $\\sigma(X A_1)$ acts elementwise!) followed by **Row-Parallel** $B = \\begin{bmatrix} B_1 \\\\ B_2 \\end{bmatrix}$ giving $Y = Y_1 + Y_2$ via **1 All-Reduce** per MLP (and similarly 1 All-Reduce per MHA block by sharding $Q, K, V$ heads across ranks). Add **Sequence Parallelism** on RMSNorm/Dropout so activation memory also shrinks by $1/T_P$ using Reduce-Scatter + All-Gather ($= 1$ All-Reduce volume!).',
        '**Pipeline Parallelism (PP)**: Splitting $L$ layers across $p$ stages with $m$ microbatches incurs bubble fraction $\\frac{p-1}{m + p - 1}$ under GPipe and **1F1B** (1F1B slashes peak activation memory from $O(m)$ to $O(p)$). **Zero-Bubble (ZB-1P/DualPipe)** splits backward into activation gradient $B_x$ (needed immediately by stage $s-1$) and weight gradient $B_w$ (can sit anywhere in idle bubble slots!), collapsing bubbles near zero.',
        '**FP8 Blockwise Mixed Precision (DeepSeek-V3)**: E4M3 (4-bit exp, 3-bit mantissa, max 448) covers forward/activations; E5M2 covers wider-range gradients. Rather than 1 global scale per tensor (which crushes small channels whenever 1 outlier spikes), DeepSeek-V3 scales activations in $1 \\times 128$ tiles and weights in $128 \\times 128$ blocks with FP32 Tensor Core accumulation every 128 elements.'
      ],
      equations: '$$\\text{Megatron MLP: } Z = \\mathrm{SwiGLU}(X [A_1 \\mid A_2]), \\quad Y = \\mathrm{AllReduce}(Z_1 B_1 + Z_2 B_2)$$\n$$\\text{1F1B Bubble Fraction} = \\frac{p - 1}{m + p - 1}, \\qquad \\text{Activation Mem: } O(m) \\;(\\text{GPipe}) \\to O(p) \\;(\\text{1F1B})$$',
      assumptions: [
        { assumption: 'Tensor Parallelism runs strictly inside a high-bandwidth NVLink domain ($\\ge 400\\text{–}900$ GB/s) where 2 All-Reduces per layer cost $< 10\\%$ of layer time.', breaksWhen: 'Running TP=8 across slow InfiniBand/PCIe links exposes 2 synchronous All-Reduces per layer on the critical path, crushing MFU below 20%.' },
        { assumption: '1F1B Pipeline stages have balanced layer/embedding/head compute.', breaksWhen: 'Embedding + LM-head softmax on stage 0 and stage $p-1$ create memory/compute skew unless 1–2 Transformer layers are trimmed from boundary stages.' }
      ],
      workedExample: 'Compute TP communication and PP bubble for a 32-layer model ($d=4096$, $B_{\\mathrm{micro}}=2, L=2048$) across $p=4$ PP stages, $m=16$ microbatches, $TP=2$. 1F1B bubble fraction $= (4-1)/(16+4-1) = 3/19 = 15.8\\%$, and only $p=4$ microbatches of activations stay live instead of $16$. Each TP All-Reduce moves $2 \\cdot \\frac{2-1}{2} \\cdot (2 \\cdot 2048 \\cdot 4096 \\cdot 2\\text{B}) = 32$ MiB $\\times 2$ per layer $= 64$ MiB/layer; on 400 GB/s NVLink that takes $0.16$ ms/layer.',
      checkQuestion: 'Why does Megatron-LM always pair **Column-Parallel** first and **Row-Parallel** second — what breaks if you reverse the order (Row-Parallel first, Column-Parallel second)?',
      checkAnswer: 'If $A$ were Row-Parallel first, each rank holds only partial sums $X_1 A_1$ and $X_2 A_2$. Because $\\mathrm{SwiGLU}$ / $\\mathrm{GeLU}$ is nonlinear, $\\sigma(X_1 A_1 + X_2 A_2) \\neq \\sigma(X_1 A_1) + \\sigma(X_2 A_2)$ — forcing an extra All-Reduce **before** the activation and another after $B$ (or duplicating $B$), doubling communication or memory!'
    },
    research: {
      papers: ['megatron', 'zero_bubble'],
      critiquePrompt: 'Compare Shoeybi et al. (2019, Megatron-LM) with Qi et al. (2024, Zero-Bubble Pipeline Parallelism) and DeepSeek-V3 Section 3.3 (FP8 Blockwise + DualPipe). Critique the practical engineering complexity of Zero-Bubble scheduling (optimizer step synchronization & memory footprint of holding $B_w$ activations) vs classic interleaved 1F1B.',
      sourceRefs: [
        { key: 'pku_llm', guide: 'Lecture 12: 3D Parallelism (DP + TP + PP) and collective traffic derivations.' },
        { key: 'deepseek_v3', guide: 'Section 3.2–3.3: DualPipe bidirectional PP and fine-grained FP8 blockwise quantization.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/dist/tp_megatron.py',
      spec: 'Implement two tightly scoped modules (no scope bloat!): (1) `ColumnParallelLinear` & `RowParallelLinear` + `TensorParallelMLP` + `TensorParallelAttention` tested on $TP=2$ (`gloo`/`nccl`) for exact equivalence to single-GPU `TransformerBlock`; (2) `lmse/dist/sim_3d.py`: a deterministic **3D/4D Parallelism & FP8 Simulator** computing exact HBM per rank, NVLink/IB comm times, PP bubble %, and simulating `E4M3` blockwise vs per-tensor quantization error on `LMSE-120M-Base` weights/activations.',
      invariants: [
        'Exact TP equivalence: `TensorParallelBlock(x)` ($TP=2$) matches single-rank `TransformerBlock(x)` forward outputs AND backward weight/input gradients within `1e-5` (FP32).',
        'FP8 scaling audit: $1 \\times 128$ / $128 \\times 128$ blockwise FP8 simulation yields lower SQNR error than per-tensor FP8 on outlier-heavy activations from `LMSE-120M-Base`.',
        '3D simulator sanity: matches hand-calculated memory & bubble fractions for `DP=8, TP=4, PP=4`.'
      ],
      snippet: `class ColumnParallelLinear(nn.Module):
    # Forward: identity (X broadcast) -> local Y_r = X W_r^T
    # Backward: all-reduce dX across TP group so input gradient is complete!
class RowParallelLinear(nn.Module):
    # Forward: local Y_r = X_r W_r^T -> all-reduce(Y_r) across TP group
    # Backward: identity on dY -> local dX_r = dY W_r`
    },
    experimentation: {
      hypothesis: 'Simulating 3D parallelism on a 7B Dense vs 16B/2.4B MoE architecture reveals that Dense models hit TP/activation bottlenecks first whereas MoE hits All-to-All EP bandwidth bottlenecks unless DualPipe/overlap is used; meanwhile blockwise FP8 preserves `LMSE-120M-Base` validation BPB within `< 0.005` where per-tensor FP8 degrades.',
      baselines: ['Per-tensor FP8 simulation', 'BF16 reference (`LMSE-120M-Base`)'],
      ablationMatrix: '1) Run TP=2 exact parity test; 2) Evaluate `LMSE-120M-Base` under simulated `{BF16, Per-tensor FP8, 1x128 Blockwise FP8}` on `data_v1` val; 3) Use `sim_3d.py` to optimize `(DP, TP, PP, CP)` under an 8×H100 NVLink node vs 64×GPU InfiniBand cluster.',
      computeBudget: 'Local TP=2 `gloo` parity + FP8 eval (~15 min on 1 GPU) + optional 2× GPU TP timing.'
    },
    criticalEval: {
      checklist: [
        'In TP backward, did you verify that `ColumnParallelLinear` runs `all_reduce` on `dX` (custom autograd `f` / `g` conjugate pair) so upstream RMSNorm receives identical gradients across TP ranks?',
        'Did you verify that Dropout/sampling RNG across TP ranks stays synchronized for replicated paths and distinct for sharded paths?',
        'Did your `sim_3d.py` separate intra-node NVLink bandwidth from inter-node InfiniBand bandwidth?'
      ],
      deliverable: 'Verified `tp_megatron.py` + `sim_3d.py` topology Pareto report + FP8 error table (`dist_engine`).'
    },
    innovation: {
      openGap: 'TP incurs 2 synchronous All-Reduces per layer; when scaling `LMSE-120M-Base` or `7B` across PCIe-only workstations (no NVLink), TP collapses unless overlapped or replaced.',
      microHypotheses: [
        'Use `sim_3d.py` to find the exact sequence-length and microbatch threshold where **Context Parallelism (Ring Attention)** + FSDP beats TP=4 on a PCIe cluster.',
        'Test mixed **FP8 forward + BF16 attention** vs full FP8 on outlier-heavy layers (Layer 0 and final layer) of `LMSE-120M-Base`.'
      ],
      predictionPrompt: 'Predict which specific layers in `LMSE-120M-Base` (first, middle, or final) exhibit the highest activation outliers and largest FP8 quantization error.'
    }
  },
  {
    id: 19,
    week: 10,
    pillar: 3,
    hours: 6,
    title: 'HF Weight Bridge, Mini-PagedAttention, Continuous Batching & AWQ Quantization',
    artifactIn: ['lmse/model/transformer.py', 'Qwen2.5 / Qwen3 Base checkpoint (0.5B + 1.5B)'],
    artifactOut: 'HF Weight Bridge (lmse/model/hf_bridge.py) + Paged KV & AWQ (lmse/serving/)',
    evalSuite: 'Eval-Systems',
    firstPrinciples: {
      hook: 'To study frontier Post-Training, Reasoning, and Agent RL without throwing away our own codebase, we must bridge pretrained `Qwen-Base` weights directly into `lmse/model/` — then eliminate the two twin killers of LLM serving: KV-cache memory fragmentation and memory-bandwidth weight loading.',
      failureOfPrior: 'Reserving contiguous `max_seq_len` KV slabs wastes 60–80% of VRAM on internal/external fragmentation; static request-level batching forces fast requests to wait for the longest sequence in a batch; naive uniform INT4 quantization destroys outlier weight channels.'
    },
    deepTheory: {
      derivation: [
        '**Strategic Bridge (`HF Weight Bridge`)**: Pretrained `Qwen2.5/Qwen3-Base` checkpoints use exact Pre-Norm RMSNorm, split-half RoPE, GQA (plus QK-Norm in Qwen3), and SwiGLU — identical to our Week 2 `TransformerLM`! Writing a ~120-line state-dict mapper loads real 0.5B–3B weights directly into `lmse/model/`, keeping all Act II experiments inside `lmse-lab/`.',
        '**PagedAttention & Continuous Batching**: Partition each sequence’s KV cache into fixed physical **blocks (pages)** of size $B_{\\mathrm{blk}}$ tokens (e.g. 16 tokens), mapped via a logical-to-physical **Block Table** (just like OS virtual memory!). Only the final block suffers bounded internal waste ($\\le B_{\\mathrm{blk}}-1$ tokens), enabling **prefix sharing (Copy-on-Write)** for system prompts/GRPO rollouts and **iteration-level Continuous Batching** (inserting new prefill chunks as soon as any sequence finishes).',
        '**AWQ (Activation-Aware Weight Quantization)**: Uniform symmetric INT4 rounds $W$ to 16 levels: $\\hat{W} = \\Delta \\operatorname{round}(W/\\Delta)$ where $\\Delta = \\max|W|/7$. Crucially, only **~1% salient weight channels** — identified by *large activation magnitude* $\\|X_{:,j}\\|$ rather than weight magnitude! — cause most output error. Scaling those channels up by $s_j > 1$ before quantization and inversely scaling activations ($\\tilde{W}_j = s_j W_j$, $\\tilde{X}_j = X_j / s_j$) slashes quantization error by $s_j^{-1}$ without mixed-precision hardware!'
      ],
      equations: '$$\\text{Paged KV Waste/Seq} \\le B_{\\mathrm{blk}} - 1 \\text{ tokens}, \\qquad \\text{AWQ: } Q(W_j s_j) \\cdot \\frac{X_j}{s_j}, \\quad s = \\left(\\frac{\\|X\\|_1}{\\min \\|X\\|_1}\\right)^\\alpha$$\n$$\\mathrm{SQNR}_{\\mathrm{INT4}} \\approx 6.02 b - 4.77 \\text{ dB (for Gaussian)}, \\quad \\text{Groupwise } (g=128) \\text{ bounds } \\Delta_g \\text{ locally}$$',
      assumptions: [
        { assumption: 'Every layer’s KV-cache block table supports non-contiguous physical reads during decode attention without copying tensors.', breaksWhen: 'Allocating new KV blocks via `torch.cat` every token triggers $O(T^2)$ memory copies and allocator fragmentation.' },
        { assumption: 'Calibration activations used to estimate AWQ channel scales $s_j$ generalize to target inference prompts.', breaksWhen: 'Calibrating AWQ solely on English prose degrades accuracy on Code/Math/Tool-calling tokens with distinct outlier channels.' }
      ],
      workedExample: 'Serving 32 requests with `max_len=2048` and actual average length `400` ($d_{\\mathrm{kv}} = 128\\text{ KB/tok}$). Contiguous static allocation reserves $32 \\times 2048 \\times 128\\text{ KB} = 8.0\\text{ GB}$ (80.5% wasted!). PagedAttention ($B_{\\mathrm{blk}}=16$) uses $32 \\times \\lceil 400/16 \\rceil \\times 16 = 12{,}800$ token slots ($1.56\\text{ GB}$), cutting VRAM $5.1\\times$ and letting $5\\times$ more requests batch concurrently. On `Qwen-Base`, AWQ scale $s_j = 4$ cuts quantization step $\\Delta$ on salient channels by $4\\times$ while preserving pure INT4 groupwise storage.',
      checkQuestion: 'Prove why multiplying weight column $j$ by $s_j > 1$ and dividing input activation column $j$ by $s_j$ reduces quantization error of that channel without changing the exact floating-point matrix product $W X$.',
      checkAnswer: 'In exact arithmetic, $(s_j W_{:,j})(X_{j,:}/s_j) = W_{:,j} X_{j,:}$. Under groupwise quantization of $W_{:,j}$ with step $\\Delta = \\max|W_{\\mathrm{group}}| / 7$, as long as scaling channel $j$ by $s_j$ stays below or moderately adjusts $\\Delta$ (e.g., $\\Delta\' \\approx \\Delta$), rounding error $|\\epsilon_j| \\le \\Delta\'/2$ becomes $(s_j W_{:,j} + \\epsilon_j)(X_j / s_j) = W_{:,j} X_j + \\frac{\\epsilon_j}{s_j} X_j$, shrinking the output error contributed by high-activation channel $j$ by factor $1/s_j$!'
    },
    research: {
      papers: ['paged', 'awq'],
      critiquePrompt: 'Read Kwon et al. (2023, PagedAttention) and Lin et al. (2024, AWQ). Analyze AWQ’s core observation that protecting 1% salient weights by *activation* magnitude beats protecting by *weight* magnitude, and critique where PagedAttention’s block table indirection adds kernel overhead for very short single-request decoding.',
      sourceRefs: [
        { key: 'vllm_docs', guide: 'PagedAttention block manager architecture, prefix caching, and continuous batching scheduler.' },
        { key: 'mit_65940', guide: 'MIT 6.5940 Quantization lectures: SmoothQuant, AWQ, groupwise INT4, and activation outliers.' },
        { key: 'thu_llm', guide: 'Assignment 1A: Qwen3 weight loading equivalence and KV-cache inference validation.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/model/hf_bridge.py',
      spec: 'Build three focused deliverables: (1) `hf_bridge.py` loading `Qwen2.5-0.5B` / `Qwen3-0.6B` & `1.5B/1.7B Base` cleanly into `lmse/model/TransformerLM`; (2) `lmse/serving/paged_kv.py`: `BlockManager` + `PagedKVCache` + `ContinuousBatchScheduler` (with Copy-on-Write shared prefix blocks!); (3) `lmse/serving/quant.py`: Groupwise `INT8`/`INT4` + `AWQLinear` calibration & dequantized forward.',
      invariants: [
        'HF Bridge exactness: `max(|lmse_model(ids) - hf_model(ids)|) < 1e-4` (FP32) and `< 2e-2` (BF16) across prompt + 10 generated greedy tokens.',
        'Paged KV equivalence: paged non-contiguous KV attention matches contiguous `TransformerLM` KV cache to `< 1e-5` (FP32), and Copy-on-Write prefix sharing leaves parent blocks unmutated when child sequences diverge.',
        'AWQ vs Naive INT4: on `data_v1` val PPL, `AWQLinear (INT4, g=128)` strictly beats naive uniform `INT4 (g=128)` at identical bitwidth.'
      ],
      snippet: `def load_qwen_into_lmse(hf_repo_id: str, lmse_model: TransformerLM) -> None:
    # Map model.embed_tokens, layers.{i}.self_attn.{q,k,v,o}_proj, q_norm, k_norm, mlp.{gate,up,down}_proj
    # Assert 0 missing / 0 unexpected keys and run 1-prompt logit equivalence check`
    },
    experimentation: {
      hypothesis: 'AWQ-INT4 recovers >98% of FP16/BF16 perplexity on `Qwen-Base` where naive RTN-INT4 collapses, and Continuous Batching + Paged KV increases multi-request decode throughput $>2.5\\times$ over static padded batching.',
      baselines: ['BF16 unquantized (`Qwen-0.5B/1.5B-Base`)', 'Round-to-Nearest (RTN) INT4', 'Static padded batching'],
      ablationMatrix: '1) Evaluate `{BF16, INT8, RTN-INT4, AWQ-INT4}` perplexity on `data_v1` + simple math subset; 2) Benchmark `PagedKVCache + ContinuousBatchScheduler` vs static batching on mixed prompt/output lengths (including shared-prefix batching for GRPO!).',
      computeBudget: '1 GPU (~40 min on `Qwen-0.5B/1.5B-Base`).'
    },
    criticalEval: {
      checklist: [
        'Did you test `hf_bridge.py` on *multi-token prompts AND cached incremental steps* (catching RoPE position-offset or GQA-broadcast bugs)?',
        'Did you calibrate AWQ using a small held-out calibration set *disjoint* from your perplexity test set?',
        'In PagedKV prefix sharing, did you verify reference counting so freeing one sequence never frees a shared prompt block still used by siblings?'
      ],
      deliverable: 'Verified `hf_bridge.py` (`max_diff < 1e-4`) + AWQ vs RTN PPL table + `PagedKVCache` with CoW prefix sharing.'
    },
    innovation: {
      openGap: 'In GRPO / Best-of-N rollouts (W13–W14), $G=8$ or $16$ completions share the exact same prompt prefix — yet naive KV caching copies prompt KVs $G$ times.',
      microHypotheses: [
        'Benchmark **Copy-on-Write Shared-Prefix PagedKV** for $G=8$ parallel rollouts per prompt vs unshared KV cache inside `paged_kv.py`, measuring peak KV VRAM saved and prefill speedup.'
      ],
      predictionPrompt: 'Predict the VRAM savings ratio for prompt length $L_p = 1024$, output length $L_o = 256$, and group size $G = 8$ when sharing prompt blocks.'
    }
  },
  {
    id: 20,
    week: 10,
    pillar: 3,
    hours: 5,
    title: 'Speculative Decoding (Lossless Rejection Sampling) & Goodput/TTFT/TPOT Profiling',
    artifactIn: ['HF Weight Bridge', 'lmse/serving/paged_kv.py'],
    artifactOut: 'serving_engine_v1 (lmse/serving/spec_decode.py)',
    evalSuite: 'Eval-Systems',
    firstPrinciples: {
      hook: 'Memory-bandwidth-bound autoregressive decode wastes >95% of GPU Tensor Core FLOPs reading model weights once per single token; verifying $\\gamma+1$ candidate tokens in *one* parallel forward pass unlocks arithmetic intensity without sacrificing output distribution.',
      failureOfPrior: 'Naive approximate drafting (using a small model directly or greedy-accept heuristics) changes output quality and breaks alignment guarantees; aggregate `tokens/sec` benchmarks hide latency SLA violations on interactive TTFT and TPOT.'
    },
    deepTheory: {
      derivation: [
        'Let target model distribution be $p(x)$ and fast draft model distribution be $q(x)$ (e.g. `Qwen-0.5B` drafting for `Qwen-3B` or `1.5B`). Given $\\gamma$ drafted tokens $x_1,\\dots,x_\\gamma \\sim q$, verify all $\\gamma+1$ positions in **one parallel forward pass** of target $p$. For each step $i=1\\dots\\gamma$ in order: accept $x_i$ with probability $\\min\\left(1, \\frac{p(x_i)}{q(x_i)}\\right)$. At the *first* rejection, resample $x_i \\sim p\'(x) = \\operatorname{norm}(\\max(0, p(x) - q(x)))$ and discard $x_{>i}$; if all $\\gamma$ accept, sample bonus token $x_{\\gamma+1} \\sim p$.',
        '**Losslessness Proof**: For any vocabulary token $x$, the probability of emitting $x$ equals $\\mathbb{P}(\\text{draft } x \\text{ & accept}) + \\mathbb{P}(\\text{any rejection}) \\cdot p\'(x) = q(x)\\min(1, p(x)/q(x)) + \\left(1 - \\sum_y \\min(p(y), q(y))\\right) \\frac{\\max(0, p(x) - q(x))}{\\sum_y \\max(0, p(y) - q(y))}$. Since $\\sum_y \\max(0, p(y)-q(y)) = 1 - \\sum_y \\min(p(y), q(y))$, the denominator cancels identically, leaving $\\min(p(x), q(x)) + \\max(0, p(x) - q(x)) = p(x)$ — **100% exact target distribution**!',
        'Under i.i.d. acceptance probability $\\alpha = \\mathbb{E}[\\sum_x \\min(p(x), q(x))]$, expected tokens generated per verification pass is $\\mathbb{E}[\\tau] = \\frac{1 - \\alpha^{\\gamma+1}}{1 - \\alpha}$. On the serving side, measure true **Goodput** (requests/sec satisfying *both* $\\mathrm{TTFT} \\le \\tau_{\\mathrm{ttft}}$ and $\\mathrm{TPOT} \\le \\tau_{\\mathrm{tpot}}$ under open-loop arrivals, alongside Little’s Law $L = \\lambda W$).'
      ],
      equations: '$$P(\\text{emit } x) = \\min(p(x), q(x)) + \\left(1 - \\sum_y \\min(p(y), q(y))\\right) \\frac{\\max(0, p(x) - q(x))}{1 - \\sum_y \\min(p(y), q(y))} = p(x)$$\n$$\\mathbb{E}[\\tau] = \\frac{1 - \\alpha^{\\gamma+1}}{1 - \\alpha}, \\qquad \\mathrm{TTFT} = t_{\\mathrm{first}} - t_{\\mathrm{arr}}, \\quad \\mathrm{TPOT} = \\frac{t_{\\mathrm{end}} - t_{\\mathrm{first}}}{L - 1}$$',
      assumptions: [
        { assumption: 'Parallel verification of $\\gamma+1$ tokens costs roughly the same wall-clock time as $1$ decode step (batch/compute still under the GPU ridge point).', breaksWhen: 'Large active batch sizes push target verification into the compute-bound regime, making $\\gamma+1$ verification cost nearly $(\\gamma+1)\\times$ a single token and erasing SpecDec speedups!' },
        { assumption: 'On rejection at step $i$, KV caches of *both* draft and target models are cleanly rolled back to position $t + i - 1$.', breaksWhen: 'Forgetting to truncate or overwrite rejected KV-cache slots leaks future rejected keys into subsequent tokens and silently breaks losslessness.' }
      ],
      workedExample: 'Suppose draft acceptance rate is $\\alpha = 0.8$ with draft length $\\gamma = 4$. Expected accepted tokens per verify step is $\\mathbb{E}[\\tau] = (1 - 0.8^5)/(1 - 0.8) = 0.6723 / 0.2 = 3.36$ tokens! If target step takes $15$ ms and 4 draft steps cost $4 \\times 1.5 = 6$ ms, total cycle $= 21$ ms for $3.36$ tokens ($6.25$ ms/token vs $15$ ms/token = $2.4\\times$ speedup). Note how dropping to $\\alpha = 0.3$ gives $\\mathbb{E}[\\tau] = 1.43$ tokens ($14.7$ ms/token — almost zero gain!).',
      checkQuestion: 'Why does Speculative Decoding’s speedup collapse when serving a large concurrent batch (e.g., batch size 64), whereas it shines at batch size 1–8 — and how does Chunked Prefill / DistServe address TTFT vs TPOT interference?',
      checkAnswer: 'At batch 1, decode arithmetic intensity is $\\sim 1$ FLOP/byte (deeply bandwidth-bound), so verifying $\\gamma+1=5$ tokens reads the weights *once* and costs nearly $1\\times$ time. At batch 64, arithmetic intensity is already $\\sim 64$ (near or past the ridge point), so verifying $64 \\times 5 = 320$ tokens scales runtime almost linearly with FLOPs, turning SpecDec into a slowdown! Meanwhile, long prefills stall active decodes in the same GPU (spiking TPOT), which Sarathi solves by chunking prefill and DistServe solves by disaggregating prefill/decode GPUs.'
    },
    research: {
      papers: ['spec_dec', 'distserve'],
      critiquePrompt: 'Read Leviathan et al. (2023, Speculative Decoding) alongside Zhong et al. (2024, DistServe). Audit Speculative Decoding’s hidden system assumptions (draft-target tokenizer alignment, KV rollback overhead, batch-size scaling) and critique DistServe’s multi-GPU requirements vs single-GPU chunked prefill.',
      sourceRefs: [
        { key: 'vllm_docs', guide: 'Speculative decoding & `bench serve` open-loop TTFT / TPOT / goodput metrics.' },
        { key: 'mit_6172', guide: 'Open-loop vs closed-loop load generation, Little’s law, and censoring at trace cutoffs.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/serving/spec_decode.py',
      spec: 'Implement `SpeculativeDecoder(target_lmse, draft_lmse, paged_kv_or_cache)` inside `lmse-lab/` with exact modified rejection sampling and clean KV-cache rollback, bundling `paged_kv.py` + `quant.py` + `spec_decode.py` into **`serving_engine_v1`** — which will directly power GRPO/TTC/Agent rollouts in Weeks 13–15!',
      invariants: [
        'Exact greedy equivalence ($T=0$): Speculative Decoding produces bit-identical token sequences to standard target decoding across 20 prompts.',
        'Stochastic distribution parity ($T=1.0$): Chi-squared / KS goodness-of-fit test over 2,000 samples at a controlled prefix confirms next-token distribution matches target $p(x)$ ($p\\text{-value} > 0.05$).',
        'KV rollback check: after forced rejections, target KV cache length and contents match non-speculative target prefix generation exactly.'
      ],
      snippet: `def speculative_step(target, draft, prefix_ids, gamma: int = 4, temperature: float = 1.0):
    # 1) Draft gamma tokens + save draft probs q_1..q_gamma
    # 2) Single parallel forward pass of target on [last_tok, x_1..x_gamma]
    # 3) Accept/reject loop with norm(max(0, p - q)) resampling + KV rollback`
    },
    experimentation: {
      hypothesis: 'Acceptance rate $\\alpha$ and optimal draft length $\\gamma^*$ depend strongly on domain entropy (Code $>$ Prose $>$ Creative), and open-loop arrival bursts reveal Goodput collapse invisible to raw tokens/sec.',
      baselines: ['Standard target decode (`Qwen-1.5B/3B`)', 'Fixed $\\gamma \\in \\{2, 4, 8\\}$ SpecDec'],
      ablationMatrix: 'Measure $\\alpha$, $\\mathbb{E}[\\tau]$, and wall-clock tokens/s across Code, Math, and English prompts using `Qwen-0.5B` drafting `Qwen-1.5B/3B` at batch sizes $B \\in \\{1, 4, 16\\}$; also measure TTFT/TPOT/Goodput under open-loop Poisson arrivals on `serving_engine_v1`.',
      computeBudget: '1 GPU (~35 min inference benchmarks).'
    },
    criticalEval: {
      checklist: [
        'Did you run the statistical $\\chi^2$ / distribution test at $T=1.0$ (since greedy $T=0$ tests only argmax matching, not the `norm(max(0, p - q))` branch)?',
        'Did you include draft-model forward time and KV rollback overhead inside total wall-clock speedup?',
        'In open-loop Goodput testing, did you verify that the client load generator is not bottlenecked and retain failed/timed-out requests in the denominator?'
      ],
      deliverable: 'Statistical distribution proof log + domain $\\alpha/\\gamma$ speedup matrix + `serving_engine_v1`.'
    },
    innovation: {
      openGap: 'Fixed draft length $\\gamma$ wastes draft compute on high-entropy uncertain tokens (early rejections) and under-drafts predictable boilerplate/code blocks.',
      microHypotheses: [
        'Implement **Entropy-Adaptive Drafting**: halt drafting early whenever draft entropy $H(q_i) > \\tau_H$ or $\\max q_i < \\tau_p$, and benchmark tokens/s on mixed Code + Reasoning prefixes against fixed $\\gamma=4$.'
      ],
      predictionPrompt: 'Predict the speedup gain of stopping early at $\\max q_i < 0.4$ when average $\\alpha$ varies wildly between boilerplate (`0.95`) and branching reasoning (`0.35`).'
    }
  }
);
