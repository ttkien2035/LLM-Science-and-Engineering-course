'use strict';

SESSIONS.push(
  {
    id: 7,
    week: 4,
    pillar: 2,
    hours: 5,
    title: 'Decoupled Weight Decay (AdamW), Critical Batch Size & WSD Schedules',
    artifactIn: ['data_v1', 'ckpt_v0 (lmse/model/transformer.py)'],
    artifactOut: 'lmse/optim/adamw_wsd.py',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Adaptive optimizers rescale every gradient coordinate by historical curvature/magnitude estimates, accidentally coupling regularization strength to gradient variance; meanwhile, classical Cosine decay locks you into a single fixed horizon before training even starts.',
      failureOfPrior: 'L2 regularization in Adam scales penalty $\\lambda\\theta$ by $1/\\sqrt{\\hat{v}_t}$, giving smaller effective decay to high-gradient parameters; Cosine decay forces full re-runs whenever you want to extend pretraining or branch mid-training checkpoints.'
    },
    deepTheory: {
      derivation: [
        'In plain SGD, adding L2 penalty $\\frac{\\lambda}{2}\\|\\theta\\|_2^2$ to the loss yields update $\\theta_{t+1} = (1 - \\eta\\lambda)\\theta_t - \\eta g_t$, identical to decoupled decay. With an adaptive diagonal preconditioner $D_t = (\\sqrt{\\hat{v}_t} + \\varepsilon)^{-1}$ in Adam, L2 adds $\\lambda\\theta_t$ inside $g_t$, producing inhomogeneous shrinkage $\\theta_{t+1} = \\theta_t - \\eta D_t(m_t + \\lambda\\theta_t)$. **AdamW** decouples decay back into uniform shrinkage $\\theta_{t+1} = (1 - \\eta\\lambda)\\theta_t - \\eta m̂_t / (\\sqrt{\\hat{v}_t} + \\varepsilon)$ and shows that optimal $\\lambda$ scales with $1/\\sqrt{T}$ or total decay mass $\\eta\\lambda$.',
        'How does batch size $B$ interact with step count under fixed token budget $D = B \\cdot S$? Define the **Gradient Noise Scale** $B_{\\mathrm{noise}} = \\frac{\\operatorname{tr}(\\Sigma)}{\\|\\nabla L\\|^2}$ (McCandlish et al.): for $B \\ll B_{\\mathrm{crit}}$, doubling $B$ halves step count with nearly zero token-efficiency loss; beyond $B_{\\mathrm{crit}}$, gradient variance is already tiny so larger batches waste tokens unless step count stays high.',
        'The **Warmup–Stable–Decay (WSD)** schedule replaces Cosine with (1) linear warmup ($0 \\to \\eta_{\\max}$), (2) a flat plateau at $\\eta_{\\max}$ from which *any* checkpoint can be forked cleanly for continual training, and (3) a short 10–15% decay phase ($1 - \\sqrt{t}$ or cosine down to $0$) paired with high-quality data annealing — recovering or beating Cosine without committing to $T$ up front.'
      ],
      equations: '$$m_t = \\beta_1 m_{t-1} + (1 - \\beta_1) g_t, \\quad v_t = \\beta_2 v_{t-1} + (1 - \\beta_2) g_t^2$$\n$$\\theta_{t+1} = (1 - \\eta_t \\lambda)\\theta_t - \\eta_t \\frac{\\hat{m}_t}{\\sqrt{\\hat{v}_t} + \\varepsilon}, \\qquad S_{\\min}(E) = S_0\\left(1 + \\frac{B_{\\mathrm{noise}}}{B}\\right)$$',
      assumptions: [
        { assumption: '1D biases, RMSNorm weights, and optionally embeddings should be excluded from weight decay (`weight_decay = 0`).', breaksWhen: 'Applying weight decay to RMSNorm $\\gamma$ forces scale contraction in a scale-invariant network, distorting effective LR of downstream linear layers.' },
        { assumption: 'When changing batch size under a fixed token budget $D$, effective decay $\\sum_t \\eta_t \\lambda$ and Adam $\\beta_2$ horizon remain tuned.', breaksWhen: 'Doubling batch size halves update count $S$: keeping $\\lambda$ and $\\beta_2=0.999$ unchanged cuts cumulative decay in half and changes the effective EMA window in tokens by 2×.' }
      ],
      workedExample: 'Fix token budget $D = 20\\text{M}$ tokens. At batch $B = 16\\text{k}$ tokens/step, $S = 1,250$ updates; at $\\eta=10^{-3}, \\lambda=0.1$, cumulative multiplicative decay is $(1 - 10^{-4})^{1250} \\approx 0.882$. Doubling batch to $B = 32\\text{k}$ halves updates to $S = 625$, changing decay to $(1 - 10^{-4})^{625} \\approx 0.939$ unless $\\lambda$ or $\\eta$ is adjusted. Meanwhile, $\\beta_2 = 0.95$ averages over $\\approx 1/(1-0.95) = 20$ steps ($320\\text{k}$ vs $640\\text{k}$ tokens).',
      checkQuestion: 'In a scale-invariant layer $y = \\mathrm{RMSNorm}(Wx)$, multiplying $W \\leftarrow c W$ leaves $y$ unchanged. Explain why weight decay still meaningfully optimizes training dynamics in Transformers rather than being redundant.',
      checkAnswer: 'In $y = \\mathrm{RMSNorm}(Wx)$, the forward output is scale-invariant, so gradient $\\nabla_W \\mathcal{L}$ is orthogonal to $W$ and satisfies $\\|\\nabla_{cW} \\mathcal{L}\\| = \\frac{1}{c}\\|\\nabla_W \\mathcal{L}\\|$. Without weight decay, noisy updates cause $\\|W\\|$ to grow via random walk, shrinking the *effective* angular step size $\\eta \\|\\nabla W\\| / \\|W\\| \\propto 1/\\|W\\|^2$. Weight decay balances this radial drift, stabilizing an equilibrium weight norm $\\|W\\|^*$ that maintains constant effective LR.'
    },
    research: {
      papers: ['adamw', 'minicpm_wsd'],
      critiquePrompt: 'Loshchilov & Hutter (2017) demonstrated AdamW decoupling on vision benchmarks, while Hu et al. (2024, MiniCPM) popularized WSD for LLMs. Audit the claim that WSD always matches Cosine: examine the loss spike/drop dynamics at the transition from the Stable plateau into Decay, and check whether WSD hides sensitivity to decay shape (linear vs $1-\\sqrt{t}$ vs cosine).',
      sourceRefs: [
        { key: 'pku_llm', guide: 'Lectures 8–9: Adaptive SGD, AdamW decoupling, and gradient clipping.' },
        { key: 'cs336_s1', guide: 'Implement AdamW, cosine + WSD learning rate schedules, and global-norm gradient clipping.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/optim/adamw_wsd.py',
      spec: 'Implement `AdamW` from scratch (no `torch.optim.AdamW` wrapper) with separate parameter groups (`decay_2d` vs `no_decay_1d`), bias-corrected moments, decoupled weight decay, global L2 gradient norm clipping, and `WSDScheduler` supporting `warmup`, `stable`, and `decay` (`cosine` or `1-sqrt`) phases plus clean branch-and-decay resumption.',
      invariants: [
        'Exact parity with `torch.optim.AdamW` on 100 steps of random gradients (`max_param_diff < 1e-6` in FP32).',
        'No-decay invariance: 1D RMSNorm/bias group has `0.0` decay applied.',
        'Global grad clipping: when raw global norm $g_{\\mathrm{norm}} > \\tau$, rescaled gradients satisfy `||g_clipped||_2 == tau` within `1e-5`.'
      ],
      snippet: `def clip_grad_global_norm_(params, max_norm: float) -> float:
    total_sq = sum(p.grad.detach().float().pow(2).sum() for p in params if p.grad is not None)
    norm = total_sq.sqrt().item()
    scale = min(1.0, max_norm / (norm + 1e-6))
    for p in params:
        if p.grad is not None: p.grad.mul_(scale)
    return norm`
    },
    experimentation: {
      hypothesis: 'On `data_v1` at matched 30M-token budget, WSD (75% stable + 25% $1-\\sqrt{t}$ decay) matches or beats Cosine decay while producing reusable mid-run checkpoints that can extend from 30M → 60M tokens without restarting.',
      baselines: ['Cosine Decay (30M)', 'Constant LR (no decay)', 'WSD (linear vs $1-\\sqrt{t}$ decay)'],
      ablationMatrix: 'Train `ckpt_v0` (25M params) on `data_v1` under Cosine vs WSD; test branching the WSD 20M-token stable checkpoint to a 10M-token decay vs extending to 40M tokens; also sweep batch size $B \\in \\{8\\text{k}, 32\\text{k}, 128\\text{k}\\}$ to empirically estimate $B_{\\mathrm{crit}}$.',
      computeBudget: '4 short runs on 1 GPU (~40 min total).'
    },
    criticalEval: {
      checklist: [
        'Did you verify that Cosine baseline decays all the way to the same `min_lr` (typically $0.1\\eta_{\\max}$ or $0$) as WSD?',
        'When sweeping batch size, did you separate *steps-to-target* from *tokens-to-target*?',
        'Did you exclude RMSNorm parameters and bias vectors from weight decay in all runs?'
      ],
      deliverable: 'WSD vs Cosine vs Constant validation BPB curves + empirical $B_{\\mathrm{crit}}$ plot.'
    },
    innovation: {
      openGap: 'In standard WSD, the decay phase uses a fixed duration fraction (10–20%) regardless of gradient noise or plateau curvature.',
      microHypotheses: [
        'Test whether coupling WSD decay phase strictly with `data_v1` annealing shard (Stage 2 high-quality mix) beats WSD decay on Stage 1 uniform data.',
        'Measure whether $\\beta_2 = 0.95$ vs $\\beta_2 = 0.99$ changes how sharply loss drops during the final 15% WSD decay.'
      ],
      predictionPrompt: 'Predict before running: why does loss drop dramatically only *after* LR begins decaying in WSD, and what happens to `||ΔW|| / ||W||` during the stable plateau vs decay?'
    }
  },
  {
    id: 8,
    week: 4,
    pillar: 2,
    hours: 5,
    title: 'Matrix Steepest Descent (Muon / Newton-Schulz), Resumable State & Loss Spike Forensics',
    artifactIn: ['data_v1', 'lmse/optim/adamw_wsd.py'],
    artifactOut: 'trainer_v1 + ckpt_dense (lmse/optim/muon.py, lmse/train/trainer.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Linear layer weights in Transformers are 2D matrices operating on activation vectors, not arbitrary flat 1D vectors; meanwhile, real LLM training runs fail silently from non-deterministic restarts and sudden catastrophic loss spikes.',
      failureOfPrior: 'Elementwise preconditioners like AdamW ignore matrix spectral geometry (allowing top singular directions to dominate updates), while weights-only checkpoints fail to reproduce trajectories or diagnose silent BF16 underflow and attention-logit spikes.'
    },
    deepTheory: {
      derivation: [
        '**Muon** (MomentUm Orthogonalized by Newton-Schulz) derives from steepest descent on matrix parameters $W \\in \\mathbb{R}^{m \\times n}$ under the **Spectral Norm** constraint $\\|\\Delta W\\|_2 \\le \\eta$ (inducing $\\Theta(1)$ RMS feature change regardless of layer aspect ratio). The exact spectral-norm steepest descent direction for momentum matrix $M_t = U \\Sigma V^\\top$ is the **polar factor** $\\operatorname{msign}(M_t) = U V^\\top$ (replacing all nonzero singular values by $1$, amplifying rare/under-trained orthogonal directions!).',
        'Computing exact SVD every step is expensive, so Muon approximates $U V^\\top$ in pure BF16 matmuls using $K=5$ steps of an odd quintic polynomial **Newton-Schulz iteration** $X_{k+1} = a X_k + b(X_k X_k^\\top)X_k + c(X_k X_k^\\top)^2 X_k$ starting from $X_0 = M_t / \\|M_t\\|_F$ (tuned coefficients $(a,b,c) = (3.4445, -4.7750, 2.0315)$ push singular values in $(0, 1]$ toward $\\approx 0.85\\text{–}1.15$ without full orthogonalization overhead). Embeddings, LM head, and 1D norms still use AdamW.',
        'For **Resumable State & Forensics**, a training run is a deterministic Markov state $S_{t+1} = F(S_t, \\text{batch}_t, \\text{RNG}_t)$: exact resumption requires saving weights, optimizer moments, scheduler step, Python/NumPy/CUDA RNG states, and `TokenShardMixer` cursors. Spike forensics instruments `grad_norm`, `update_rms = ||ΔW||_F / sqrt(mn)`, `weight_rms`, and `max_attn_logit` per layer.'
      ],
      equations: '$$\\operatorname{argmax}_{\\|\\Delta W\\|_2 \\le 1} \\langle -M_t, \\Delta W \\rangle = -U V^\\top = -\\operatorname{msign}(M_t)$$\n$$X_0 = \\frac{M_t}{\\|M_t\\|_F + \\varepsilon}, \\quad X_{k+1} = a X_k + b (X_k X_k^\\top) X_k + c (X_k X_k^\\top)^2 X_k \\quad (k=0\\dots 4)$$',
      assumptions: [
        { assumption: 'All singular values of $X_0 = M_t / \\|M_t\\|_F$ lie in $[0, 1]$ so the Newton-Schulz polynomial stays contractive and bounded.', breaksWhen: 'Omitting Frobenius normalization or using coefficients with unstable fixed points causes $X_k$ singular values to explode exponentially to `NaN` within 5 iterations.' },
        { assumption: 'Embedding and unembedding matrices are excluded from Muon orthogonalization.', breaksWhen: 'Embeddings are one-hot lookup tables (row-sparse) rather than dense linear maps; orthogonalizing embedding gradients distorts rare-token learning and degrades perplexity.' }
      ],
      workedExample: 'Take a rank-2 momentum matrix $M = \\operatorname{diag}(10, 0.1)$ (condition number $100$). Frobenius norm $\\|M\\|_F \\approx 10.0005$, so $X_0 \\approx \\operatorname{diag}(1.0, 0.01)$. Under AdamW with uniform $v$, the second singular direction moves $100\\times$ slower than the first. One step of $f(x) = 3.4445x - 4.7750x^3 + 2.0315x^5$ lifts $0.01 \\to 0.0344$, and after 5 iterations maps $0.01 \\to 0.87$ while keeping $1.0 \\to 0.99$, boosting learning along low-variance matrix directions by nearly $90\\times$!',
      checkQuestion: 'Why does Muon require scaling its step size by $\\sqrt{\\max(1, m/n)}$ (or aspect-ratio correction) when updating rectangular matrices $W \\in \\mathbb{R}^{m \\times n}$ (e.g., MLP up/down projections where $m \\neq n$)?',
      checkAnswer: 'An $m \\times n$ orthogonal/polar matrix $U V^\\top$ has $r = \\min(m,n)$ singular values of $1$, so $\\|U V^\\top\\|_F = \\sqrt{\\min(m,n)}$ and entrywise RMS norm equals $\\sqrt{\\min(m,n)/(mn)} = 1/\\sqrt{\\max(m,n)}$. For a rectangular up-projection ($m = 4d, n = d$), each output coordinate sums $n=d$ inputs, yielding output update scale $\\|\\Delta W x\\|_2 \\approx \\sqrt{m/n}\\|x\\|_2$ (spectral norm 1) if unscaled. Adjusting by $\\sqrt{\\max(1, m/n)}$ (or matching RMS-to-RMS operator norm) aligns update magnitude across QKV, O, and MLP matrices.'
    },
    research: {
      papers: ['muon', 'olmo2_stability'],
      critiquePrompt: 'Compare Liu et al. (2025, Muon is Scalable for LLM Training) with OLMo-2 (2024/2025) training-stability findings. Critique Muon’s extra hyperparameter sensitivity (coupled weight decay & learning rate matching with the AdamW group for embeddings/norms) and evaluate OLMo-2’s evidence on which interventions actually prevent late-stage loss spikes.',
      sourceRefs: [
        { key: 'thu_llm', guide: 'Pretraining pipeline: deterministic checkpointing, data cursors, and mixed-precision training loops.' },
        { key: 'cs336_s1', guide: 'Implement resumable checkpointing & complete pretraining loop with gradient verification.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/optim/muon.py',
      spec: 'Implement `Muon` (with 5-step Newton-Schulz in BF16, aspect-ratio LR scaling, and internal AdamW fallback for 1D/embed/head parameters) AND `ResumableTrainer` (`lmse/train/trainer.py`) saving weights, optimizer, scheduler, RNG states, and `data_v1` cursors, plus live spike-forensics telemetry. Train `ckpt_dense` on `data_v1`.',
      invariants: [
        'Exact restart invariance: interrupting at step 500 and resuming to step 1000 matches uninterrupted steps `0..1000` to `max_param_diff == 0.0` (CPU) or `< 1e-5` (CUDA deterministic).',
        'Newton-Schulz polar check: on a random $64 \\times 32$ matrix, `X_5.T @ X_5` has singular values within `[0.7, 1.3]` and never produces NaN even on near-zero inputs.',
        'Orthogonal direction test: `<X_5, M> > 0` (strict descent alignment).'
      ],
      snippet: `def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1): X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if G.size(0) > G.size(1) else X`
    },
    experimentation: {
      hypothesis: 'On `data_v1` at equal token budget (50M tokens), Muon (2D matrices) + AdamW (1D/embed/head) achieves lower validation BPB than tuned AdamW, and deliberate LR-induced loss spikes exhibit precursory jumps in `max_attn_logit` and `||ΔW||/||W||` before loss diverges.',
      baselines: ['Tuned AdamW + WSD (`ckpt_dense_adamw`)', 'Muon + AdamW + WSD (`ckpt_dense`)'],
      ablationMatrix: 'Compare AdamW vs Muon across 2 learning-rate scales; also inject a deliberate 5× LR spike at step 800 with and without QK-Norm/z-loss to observe spike forensics telemetry.',
      computeBudget: '2 full 50M-token runs + 2 short spike diagnostics (~60 min on 1 GPU).'
    },
    criticalEval: {
      checklist: [
        'Did you tune AdamW LR independently rather than reusing Muon LR (Muon typically runs at much higher LR ~0.02 vs AdamW ~1e-3)?',
        'Did you test exact resumption across a mid-epoch checkpoint by comparing *next batch token IDs*, not just loss?',
        'Did you include the extra FLOPs of Newton-Schulz in wall-clock throughput comparison (step time vs token efficiency)?'
      ],
      deliverable: 'Resumable `trainer_v1` + `ckpt_dense` + Muon vs AdamW token/wall-clock curves + loss-spike autopsy log.'
    },
    innovation: {
      openGap: 'Muon matches spectral update scale across layers, yet sudden batch anomalies can still cause rare singular directions or weight-norm drift over long runs.',
      microHypotheses: [
        'Test adding **weight-norm clipping / cautious Muon** (masking momentum updates whose sign disagrees with current gradient, Cautious Optimizer style) vs standard Muon.',
        'Measure whether Newton-Schulz 3 steps vs 5 steps trades negligible BPB for lower optimizer step overhead.'
      ],
      predictionPrompt: 'Predict whether 3 Newton-Schulz steps leaves too much condition-number anisotropy or preserves >95% of Muon’s token-efficiency gain.'
    }
  },
  {
    id: 9,
    week: 5,
    pillar: 2,
    hours: 5,
    title: 'KV Bandwidth Compression: GQA vs Multi-Head Latent Attention (MLA) & Matrix Absorption',
    artifactIn: ['data_v1', 'trainer_v1', 'SequenceMixer interface (lmse/model/attention.py)'],
    artifactOut: 'ckpt_mla (lmse/model/mla.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Autoregressive decoding reads the entire historical KV cache from HBM for every single generated token: arithmetic intensity is $O(1)$ FLOPs/byte, so decode speed and max batch size are dictated by KV-cache bytes per token, not parameter count.',
      failureOfPrior: 'Standard MHA duplicates KV projections for every query head ($2 n_l n_h d_h$ bytes/token); aggressive MQA ($n_{kv}=1$) slashes cache size but sacrifices attention head diversity and degrades quality.'
    },
    deepTheory: {
      derivation: [
        'Grouped-Query Attention (GQA) partitions $H$ query heads into $G$ groups sharing $K, V$ heads, reducing KV cache by factor $H/G$ to $2 n_l G d_h$ scalars/token. Yet GQA stores *separate* $K$ and $V$ vectors and cannot surpass the expressivity ceiling of $G$ distinct heads.',
        '**Multi-Head Latent Attention (MLA, DeepSeek-V2/V3)** compresses the hidden state $h_t$ into a single shared low-rank latent vector $c_t^{KV} = W^{DKV} h_t \\in \\mathbb{R}^{d_c}$ ($d_c \\ll H d_h$, e.g. $d_c = 512$), and reconstructs per-head keys and values during training via up-projections $k_t^C = W^{UK} c_t^{KV}$ and $v_t^C = W^{UV} c_t^{KV}$.',
        'The algebraic breakthrough is **Matrix Absorption** during decode: because $q_t^\\top k_j^C = (W^Q h_t)^\\top (W^{UK} c_j^{KV}) = ((W^{UK})^\\top W^Q h_t)^\\top c_j^{KV}$, at inference we absorb $W^{UK}$ into $W^Q$ (and $W^{UV}$ into $W^O$), so **only $c_t^{KV}$ needs to be cached** — never $k_t^C$ or $v_t^C$! Why does RoPE break absorption? Because $R_m$ sits between $q_t$ and $k_j$: $(W^Q h)^\\top R_{j-t} W^{UK} c_j$ cannot fold $W^{UK}$ past $R_{j-t}$. MLA solves this via **Decoupled RoPE**: splitting each head into a no-RoPE content part (absorbed into $c_t^{KV}$) plus a tiny shared RoPE key $k_t^R \\in \\mathbb{R}^{d_r}$ ($d_r = 64$), cutting total KV cache to just $(d_c + d_r)$ per layer!'
      ],
      equations: '$$c_t^{KV} = W^{DKV} h_t \\in \\mathbb{R}^{d_c}, \\qquad k_t = [W^{UK} c_t^{KV};\\; \\mathrm{RoPE}(W^{KR} h_t)], \\qquad v_t = W^{UV} c_t^{KV}$$\n$$\\text{Decode Absorption: } \\tilde{q}_t^C = (W^{UK})^\\top W^{UQ} c_t^Q \\implies (\\tilde{q}_t^C)^\\top c_j^{KV} = (q_t^C)^\\top k_j^C, \\qquad \\text{Cache/tok} = n_l (d_c + d_r)$$',
      assumptions: [
        { assumption: 'KV cache bandwidth is the dominant inference bottleneck rather than compute FLOPs during $q_t \\cdot c_j^{KV}$ absorption.', breaksWhen: 'During *prefill* (long prompt, compute-bound), caching $c_t^{KV}$ and multiplying via absorbed matrices increases FLOPs per token vs projecting $k, v$ directly; hence real engines use standard expanded $k, v$ in prefill and absorbed $c_t^{KV}$ in decode!' },
        { assumption: 'Compressing all heads into rank $d_c$ preserves multi-head specialization without rank collapse.', breaksWhen: 'Setting $d_c$ too small relative to $d_{\\mathrm{model}}$ starves heads of independent feature subspaces on multi-fact retrieval tasks.' }
      ],
      workedExample: 'Compare a 24-layer model with $d=2048, H=16, d_h=128$ in BF16 (2 bytes). Standard MHA stores $2 \\times 24 \\times 16 \\times 128 \\times 2 = 196{,}608$ bytes/token (~187.5 KiB/tok; 24 GiB for 128k context). GQA-4 ($G=4$) cuts this $4\\times$ to $49{,}152$ bytes/token. MLA with $d_c=256, d_r=64$ stores only $24 \\times (256+64) \\times 2 = 15{,}360$ bytes/token — **$12.8\\times$ smaller than MHA** and **$3.2\\times$ smaller than GQA-4**, while maintaining $H=16$ effective content heads!',
      checkQuestion: 'Explain step-by-step why Decoupled RoPE is mandatory for MLA matrix absorption, and trace where $W^{UV}$ gets absorbed so cached decode never materializes $v_j$ either.',
      checkAnswer: '1) RoPE applies a position-dependent rotation $R_n$ to keys. If RoPE were applied *after* $W^{UK} c_n^{KV}$, the attention score $q_m^\\top R_{n-m} W^{UK} c_n^{KV}$ depends on $R_{n-m}$ which does not commute with $W^{UK}$, blocking pre-absorption of $W^{UK}$ into $W^Q$. Splitting $k = [k^C; k^R]$ keeps $k^C$ position-free (absorbable) and limits RoPE to a tiny shared $k^R$. 2) For values, $\\sum_j p_{mj} (W^{UV} c_j^{KV}) = W^{UV} (\\sum_j p_{mj} c_j^{KV})$, so $W^O (W^{UV} \\sum_j p_{mj} c_j^{KV}) = (W^O W^{UV}) \\sum_j p_{mj} c_j^{KV}$: attention weights aggregate $c_j^{KV}$ directly and $W^O W^{UV}$ is applied once!'
    },
    research: {
      papers: ['gqa', 'deepseek_v2'],
      critiquePrompt: 'Compare Ainslie et al. (2023, GQA) with DeepSeek-AI (2024, DeepSeek-V2 Section 2.1 on MLA). Evaluate DeepSeek’s claim that MLA achieves *better* validation loss than full MHA while using less KV cache than MQA: isolate whether extra projection parameters or low-rank inductive bias drives that gain when total parameters are matched.',
      sourceRefs: [
        { key: 'deepseek_v3', guide: 'Section 2.1: MLA equations, decoupled RoPE dimensions, and KV cache accounting.' },
        { key: 'pku_llm', guide: 'Lectures 4 & 18: Memory accounting, KV-cache sizing, and GQA bandwidth scaling.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/model/mla.py',
      spec: 'Implement `MultiHeadLatentAttention(SequenceMixer)` with both (a) training/prefill materialized path (`k_c, v_c` projected from `c_kv`) and (b) inference-time **absorbed decode path** caching only `[c_kv, k_rope]`. Plug directly into `TransformerLM` from W2.',
      invariants: [
        'Exact algebraic equivalence: `max(|out_prefill_path - out_absorbed_decode|) < 1e-5` (FP32) across multi-step generation.',
        'KV-cache memory assertion: `cache_bytes(MLA) == n_layers * B * T * (d_c + d_r) * dtype_bytes`.',
        'Causal invariance: modifying token $T-1$ produces zero diff on earlier positions.'
      ],
      snippet: `class MultiHeadLatentAttention(SequenceMixer):
    # Training/prefill: compute c_kv = W_dkv(x), expand k_c = W_uk(c_kv), v = W_uv(c_kv)
    # Absorbed decode: cache (c_kv, k_rope) only; absorb W_uk into q_nope and W_uv into W_o`
    },
    experimentation: {
      hypothesis: 'At matched total active FLOPs/parameters on `data_v1` + `trainer_v1`, MLA matches or beats MHA validation BPB while beating GQA-4 on both BPB and KV-cache footprint.',
      baselines: ['MHA (`ckpt_dense`)', 'GQA-4 (`SequenceMixer`)', 'MLA ($d_c = d/4, d_r = d_h/2$)'],
      ablationMatrix: 'Train all 3 variants (~35M params) on identical `data_v1` shards and `trainer_v1` schedule (50M tokens); compare val BPB, MQAR recall accuracy, and measured decode latency + cache VRAM at context $L=2048$.',
      computeBudget: '3 matched 50M-token runs on 1 GPU (~60–75 min total).'
    },
    criticalEval: {
      checklist: [
        'Did you match *parameter count* (or FLOPs) fairly — remembering that MLA adds $W^{DKV}, W^{DQ}$ low-rank bottleneck projections?',
        'Did you test exact equivalence between materialized MLA and absorbed MLA *after* training (with non-random weights)?',
        'Did you check prefill latency overhead of MLA vs GQA in addition to decode cache savings?'
      ],
      deliverable: 'MHA vs GQA vs MLA Pareto curve (Val BPB vs KV bytes/token) + `ckpt_mla`.'
    },
    innovation: {
      openGap: 'MLA uses a uniform compression rank $d_c$ across every Transformer layer, even though lower layers often exhibit different effective rank than middle/retrieval layers.',
      microHypotheses: [
        'Test allocating a variable latent budget $d_c(\\ell)$ (smaller $d_c$ in shallow layers, larger $d_c$ in middle/upper layers) at fixed total KV bytes.',
        'Test adding QK-Norm inside MLA’s absorbed latent path and observe high-LR stability.'
      ],
      predictionPrompt: 'Predict which layers lose the most recall accuracy when $d_c$ is halved (bottom 1/3 vs middle 1/3 vs top 1/3).'
    }
  },
  {
    id: 10,
    week: 5,
    pillar: 2,
    hours: 5,
    title: 'Sparse Mixture of Experts (MoE) Routing & Auxiliary-Loss-Free Load Balancing',
    artifactIn: ['data_v1', 'trainer_v1', 'ckpt_dense'],
    artifactOut: 'ckpt_moe (lmse/model/moe.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Dense Transformers couple model capacity (total parameters) linearly to per-token compute ($6ND$ FLOPs). Scaling knowledge capacity without scaling FLOPs requires conditional computation — routing each token to a small subset of specialized FFN experts.',
      failureOfPrior: 'Naive Top-$k$ routing collapses onto 1–2 "rich-get-richer" experts; classical auxiliary load-balancing loss ($\\mathcal{L}_{\\mathrm{aux}}$) rescues balance only by adding an artificial gradient that fights cross-entropy loss and degrades model quality.'
    },
    deepTheory: {
      derivation: [
        'Given $E$ routed FFN experts $\\{F_e\\}_{e=1}^E$ (plus optional shared expert(s) $F_s$ always active for common knowledge), a router computes affinity scores $s_{t,e} = g_e(x_t) = \\operatorname{softmax/sigmoid}(W_r x_t)_e$, selects top-$k$ indices $\\mathcal{T}_t = \\operatorname{TopK}(s_t, k)$, and outputs $y_t = F_s(x_t) + \\sum_{e \\in \\mathcal{T}_t} \\tilde{s}_{t,e} F_e(x_t)$. Total capacity scales with $E$, while active FLOPs scale only with $k + n_{\\mathrm{shared}}$.',
        'Because Top-$k$ is discrete, load collapse leaves $E-k$ experts dead with zero gradient. Switch/Mixtral add **Auxiliary Load-Balancing Loss** $\\mathcal{L}_{\\mathrm{aux}} = \\alpha E \\sum_{e=1}^E f_e P_e$, where $f_e$ is empirical token fraction routed to $e$ and $P_e$ is average router probability. However, large $\\alpha$ forces tokens onto sub-optimal experts just to balance batches.',
        '**Auxiliary-Loss-Free Balancing (DeepSeek-V3)** eliminates gradient interference completely: routing selection adds a **non-differentiable dynamic bias** $b_e$ strictly inside $\\operatorname{TopK}(s_{t,e} + b_e, k)$, while *gating weights* multiply by raw $s_{t,e}$ (no bias!). After each step, if expert $e$ is overloaded ($c_e > \\bar{c}$), update $b_e \\leftarrow b_e - \\gamma$; if underloaded, $b_e \\leftarrow b_e + \\gamma$. Routing balance is enforced dynamically with **zero distortion to the LM gradient**!'
      ],
      equations: '$$y_t = F_{\\mathrm{shared}}(x_t) + \\sum_{e \\in \\operatorname{TopK}(s_t + \\mathbf{b},\\, k)} \\frac{s_{t,e}}{\\sum_{j \\in \\mathcal{T}_t} s_{t,j}} F_e(x_t)$$\n$$\\mathcal{L}_{\\mathrm{aux}} = \\alpha E \\sum_{e=1}^E f_e P_e \\quad \\text{vs.} \\quad b_e \\leftarrow b_e + \\gamma \\cdot \\operatorname{sign}(\\bar{c} - c_e) \\;\\text{(Aux-Loss-Free)}$$',
      assumptions: [
        { assumption: 'Expert specialization emerges smoothly when $k$ fine-grained experts share common knowledge via a shared expert.', breaksWhen: 'Too few experts with coarse granularity ($E=4, k=1$) or no shared expert forces each expert to re-learn basic syntax/embeddings redundantly.' },
        { assumption: 'Bias update step $\\gamma$ adapts faster than routing drift but slower than batch noise.', breaksWhen: 'Setting $\\gamma$ too large oscillates expert assignments every step; setting $\\gamma \\approx 0$ fails to rescue collapsed experts early in training.' }
      ],
      workedExample: 'Consider $E=8$ experts, $k=2$ routed + $1$ shared expert, batch of $B \\cdot T = 1024$ tokens ($2048$ total expert assignments, target $\\bar{c} = 256$ tokens/expert). Suppose Expert 0 receives $c_0 = 400$ tokens and Expert 7 receives $c_7 = 80$ tokens. With $\\gamma = 10^{-3}$, Aux-Loss-Free updates $b_0 \\leftarrow b_0 - 10^{-3}$ and $b_7 \\leftarrow b_7 + 10^{-3}$. Crucially, the weight multiplying Expert 0’s output remains pure $s_{t,0}$, so the backward pass receives zero balancing penalty.',
      checkQuestion: 'Why does $\\mathcal{L}_{\\mathrm{aux}} = \\alpha E \\sum_e f_e P_e$ attain its minimum at uniform routing ($f_e = P_e = 1/E$), and why is $f_e$ treated as non-differentiable in the gradient of $\\mathcal{L}_{\\mathrm{aux}}$?',
      checkAnswer: 'Since $\\sum_e f_e = 1$ and $\\sum_e P_e = 1$, by Cauchy-Schwarz / symmetry under convex constraint (when $f_e \\approx P_e$), $\\sum_e (1/E)(1/E) = 1/E$, giving $\\mathcal{L}_{\\mathrm{aux}} = \\alpha$. Because $f_e = \\frac{1}{T}\\sum_t \\mathbb{1}[e \\in \\mathcal{T}_t]$ is a step function of Top-$k$ selection, $\\nabla_{W_r} f_e = 0$ almost everywhere; therefore gradients flow strictly through $P_e = \\frac{1}{T}\\sum_t s_{t,e}$, pushing router probabilities down on over-selected experts.'
    },
    research: {
      papers: ['switch_moe', 'deepseek_v3'],
      critiquePrompt: 'Compare Fedus et al. (2022, Switch Transformers) with DeepSeek-V3 (2024, Section 2.2 on Aux-Loss-Free Load Balancing + Fine-Grained Experts). Evaluate why DeepSeek still retains a tiny sequence-wise complementary balance loss ($\\alpha = 10^{-4}$) alongside bias updates, and examine what breaks if sequence-level collapse occurs inside individual prompts.',
      sourceRefs: [
        { key: 'deepseek_v3', guide: 'Section 2.2: DeepSeekMoE architecture, shared experts, sigmoid gating, and aux-loss-free bias update.' },
        { key: 'cs336', guide: 'Mixture of Experts lecture: routing, token dropping, capacity factor, and active-param matching.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/model/moe.py',
      spec: 'Implement `SparseMoELayer` (fine-grained SwiGLU experts + optional `n_shared` experts + `balance_mode in {"none", "aux_loss", "aux_free"}`). Log per-expert token load entropy, max-to-mean load ratio, and dead-expert count every step. Train `ckpt_moe` on `data_v1` + `trainer_v1` matched on *active FLOPs/token* with `ckpt_dense`.',
      invariants: [
        'Active-parameter parity check: `active_params_per_token(MoE) == dense_params_per_token(ckpt_dense)` within $\\pm 2\\%$.',
        'Gradient flow check: every active expert receives nonzero gradients and router `W_r.grad` is nonzero even under `aux_free` (via sigmoid/softmax gating weights $s_{t,e}$).',
        'Load balance stability: under `aux_free`, max/mean expert load ratio converges below `1.25` within 500 steps with 0 dead experts.'
      ],
      snippet: `class SparseMoELayer(nn.Module):
    # Route top-k via (scores + self.expert_bias), weight outputs by raw scores (no bias!)
    @torch.no_grad()
    def update_load_bias(self, counts: torch.Tensor, gamma: float = 1e-3):
        target = counts.mean()
        self.expert_bias.add_(gamma * torch.sign(target - counts))`
    },
    experimentation: {
      hypothesis: 'At equal active FLOPs/token on `data_v1`, Fine-Grained MoE with Aux-Loss-Free balancing achieves lower validation BPB than both `ckpt_dense` and Aux-Loss MoE without expert collapse.',
      baselines: ['Dense (`ckpt_dense`, active-FLOP matched)', 'MoE (`balance_mode="none"`)', 'MoE (`balance_mode="aux_loss"`)'],
      ablationMatrix: 'Compare `{Dense, MoE-none, MoE-aux_loss, MoE-aux_free}` ($E=8$ routed, $k=2$, $1$ shared) on 50M tokens of `data_v1`; plot Val BPB vs training steps alongside expert load entropy and max/mean load imbalance.',
      computeBudget: '3 MoE runs (~60 min total on 1 GPU, reusing `ckpt_dense` baseline).'
    },
    criticalEval: {
      checklist: [
        'Did you match *active* FLOPs/token (not total parameters, which obviously favors MoE)?',
        'Did you measure wall-clock token/s overhead of your PyTorch expert dispatch loop vs dense GEMM?',
        'Did you inspect domain specialization: do different experts actually specialize in Code vs Math vs English, or is specialization weak?'
      ],
      deliverable: 'Expert load entropy & BPB ablation chart + specialization heatmap + `ckpt_moe`.'
    },
    innovation: {
      openGap: 'Static bias step $\\gamma$ applies equally throughout training and across all layers, ignoring that early routing is noisy while late routing hardens.',
      microHypotheses: [
        'Test a decaying/PID bias controller $\\gamma_t$ (larger early to break symmetry, decaying late to let genuine specialization settle) vs constant $\\gamma$.',
        'Combine `MLA` (S09) + `MoE` (S10) into a mini-DeepSeek block and compare active-FLOP vs KV-cache Pareto optimality against `ckpt_dense`.'
      ],
      predictionPrompt: 'Predict whether combining MLA + MoE compounds gains additively on `data_v1` or creates optimization interference requiring QK-Norm or adjusted Muon LR.'
    }
  },
  {
    id: 11,
    week: 6,
    pillar: 2,
    hours: 5,
    title: 'Compute Accounting, IsoFLOPs & Chinchilla / Data-Constrained / Inference-Optimal Scaling',
    artifactIn: ['data_v1', 'trainer_v1'],
    artifactOut: 'lmse/eval/scaling_fit.py (IsoFLOPs scaling model)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Training frontier models costs millions of dollars; you cannot afford trial-and-error hyperparameter/size guessing at target scale. Scaling laws turn small-scale experiments into quantitative predictive physics across orders of magnitude of compute $C$.',
      failureOfPrior: 'Early heuristics (Kaplan et al. 2020) undercounted embedding/schedule effects and over-allocated compute to model size $N$ vs tokens $D$, training severely under-trained models; conversely, blind Chinchilla $20N$ ratios ignore data exhaustion and inference-serving cost.'
    },
    deepTheory: {
      derivation: [
        'Count dense training FLOPs accurately: each forward linear matmul costs $2 N_{\\mathrm{non\\text{-}emb}} D$ FLOPs, backward adds $4 N_{\\mathrm{non\\text{-}emb}} D$, giving $C \\approx 6 N D$ (plus attention $12 n_l n_h d_h L^2$ per sequence, dominant only at ultra-long context). Parameterize validation loss via the Chinchilla parametric law $L(N, D) = E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}$.',
        'Minimizing $L(N, D)$ subject to fixed compute $C = 6ND$ via Lagrange multipliers yields optimal allocation exponents $N_{\\mathrm{opt}}(C) \\propto C^a$ and $D_{\\mathrm{opt}}(C) \\propto C^b$ where $a = \\frac{\\beta}{\\alpha + \\beta}$ and $b = \\frac{\\alpha}{\\alpha + \\beta}$. Empirical Chinchilla fits give $\\alpha \\approx 0.34, \\beta \\approx 0.28 \\implies a \\approx 0.45, b \\approx 0.55$ (roughly $D \\approx 20N$ tokens for compute-optimal training).',
        'Two critical post-Chinchilla extensions govern 2025–2026 practice: (1) **Data-Constrained Scaling** (Muennighoff et al.): repeating unique tokens $U$ decays effective value exponentially beyond $\\approx 4$ epochs ($D\' = U + U R^* (1 - e^{-R/R^*})$); (2) **Inference-Optimal Scaling**: when lifetime inference tokens $D_{\\mathrm{inf}}$ dwarf training tokens, minimizing total lifecycle cost $C_{\\mathrm{train}} + C_{\\mathrm{inf}}$ shifts optimal models *much smaller and vastly overtrained* (e.g., $D/N \\approx 100\\text{–}1000$, like Llama-3 8B on 15T tokens or Qwen3-0.6B/1.7B!).'
      ],
      equations: '$$L(N, D) = E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}, \\qquad C \\approx 6ND \\implies N_{\\mathrm{opt}} \\propto C^{\\frac{\\beta}{\\alpha+\\beta}}, \\quad D_{\\mathrm{opt}} \\propto C^{\\frac{\\alpha}{\\alpha+\\beta}}$$\n$$\\text{Total Lifecycle FLOPs} = 6ND_{\\mathrm{train}} + 2N D_{\\mathrm{inf}} \\implies D_{\\mathrm{train}}^* \\text{ shifts well past } 20N$$',
      assumptions: [
        { assumption: 'Every point $(N, D)$ on an IsoFLOPs curve completes a full LR decay schedule ending at $D$ tokens.', breaksWhen: 'Reading intermediate points along a single Cosine run ("Kaplan trap") understates performance of smaller models because their LR has not decayed yet — WSD solves this cleanly by decaying multiple checkpoints!' },
        { assumption: 'Power-law exponents $(\\alpha, \\beta)$ remain stable across 2–3 orders of magnitude of compute.', breaksWhen: 'Non-embedding parameter dominance ($N_{\\mathrm{emb}} \\gg N_{\\mathrm{non\\text{-}emb}}$ at tiny $<10\\text{M}$ scale) or batch-size saturation ($B > B_{\\mathrm{crit}}$) warps tiny-scale fits.' }
      ],
      workedExample: 'Suppose fitted exponents on `data_v1` are $\\alpha = 0.36, \\beta = 0.30$ with $A=12, B=25, E=1.50$. Then $a = 0.30/0.66 = 0.455$ and $b = 0.36/0.66 = 0.545$. If at $C_1 = 10^{16}$ FLOPs the optimum is $(N_1 = 20\\text{M}, D_1 = 83\\text{M})$, scaling compute $16\\times$ to $C_2 = 1.6\\times 10^{17}$ predicts $N_2 = 20\\text{M} \\cdot 16^{0.455} \\approx 70.6\\text{M}$ and $D_2 = 83\\text{M} \\cdot 16^{0.545} \\approx 376\\text{M}$. Check: $6 N_2 D_2 \\approx 1.59\\times 10^{17}$.',
      checkQuestion: 'Why does Kaplan et al. (2020) arrive at $N_{\\mathrm{opt}} \\propto C^{0.73}$ whereas Hoffmann et al. (2022, Chinchilla) arrives at $N_{\\mathrm{opt}} \\propto C^{0.50}$ on essentially similar Transformer architectures?',
      checkAnswer: 'Two methodological flaws in Kaplan: (1) They used a *single* cosine schedule tuned for a fixed $2.5\\times 10^5$-step horizon and read intermediate checkpoints, leaving shorter token budgets un-decayed; (2) they counted *non-embedding* parameters $N_{\\mathrm{non\\text{-}emb}}$ in tiny models where embedding FLOPs/parameters still mattered, biasing the fit toward larger $N$ and fewer tokens per parameter.'
    },
    research: {
      papers: ['chinchilla', 'data_constrained'],
      critiquePrompt: 'Reconstruct Chinchilla’s Method 2 (IsoFLOPs parabola fitting) vs Method 3 (parametric $L(N,D)$ fit) and compare with Muennighoff et al. (2023) data-constrained extensions. Critically explain why two points cannot establish a scaling law and audit how noisy small-scale parabolic minima can skew extrapolated $N_{\\mathrm{opt}}$ by 2×.',
      sourceRefs: [
        { key: 'cs336_s3', guide: 'Assignment 3 (Scaling Laws): fit IsoFLOPs curves, predict held-out compute optimum, and quantify extrapolation error.' },
        { key: 'pku_llm', guide: 'Lecture 14: Compute-optimal scaling laws and inference-optimal overtraining.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/eval/scaling_fit.py',
      spec: 'Implement `count_exact_flops(cfg, seq_len)` (including attention $O(L^2)$ and embedding/head terms), `fit_isoflops_parabolas(runs)` (quadratic fit in $\\log N$ per IsoFLOPs slice), and `fit_chinchilla_parametric(runs)` via L-BFGS / Huber loss in $\\log$-space with bootstrap prediction intervals.',
      invariants: [
        'Exact FLOP identity: `6 * N_non_emb * D` matches explicit layer-by-layer matmul FLOP sum within expected attention/norm residual term (< 5% at $L=512$).',
        'Synthetic recovery: given noiseless samples from known $(E, A, B, \\alpha, \\beta)$, `fit_chinchilla_parametric` recovers $\\alpha, \\beta$ within `1e-3`.',
        'Strictly uses *decayed* final checkpoint loss (never un-decayed plateau loss) for every $(N, D)$ point.'
      ],
      snippet: `def fit_chinchilla_parametric(N: np.ndarray, D: np.ndarray, L: np.ndarray):
    # Minimize Huber loss over log-sum-exp parametrization of E + A/N^alpha + B/D^beta
    # Return fitted parameters + predicted N_opt(C), D_opt(C) + bootstrap 95% CI`
    },
    experimentation: {
      hypothesis: 'Using WSD-decayed runs across 3 IsoFLOPs budgets ($C_1, 3C_1, 9C_1$) spanning $N \\in [4\\text{M}, 40\\text{M}]$, fitted Chinchilla curves predict the optimal model size and validation BPB of a held-out $27C_1$ budget within $\\pm 0.02$ BPB.',
      baselines: ['Naive extrapolation from $C_1$ only', 'Kaplan fixed-schedule mis-fit (un-decayed)'],
      ablationMatrix: 'Run 12–15 tiny models on `data_v1` (using WSD branching to cheaply generate multiple $D$ decays per model size!), fit `scaling_fit.py`, predict $(N^*, D^*, L^*)$ for $C_{\\mathrm{holdout}}$, then run $C_{\\mathrm{holdout}}$ to measure true prediction error.',
      computeBudget: '12–15 tiny runs (5M–40M on small tokens, ~60–90 min on 1 GPU).'
    },
    criticalEval: {
      checklist: [
        'Did you exclude embedding parameters from $N$ or explicitly test how including/excluding embeddings shifts $\\alpha$ at small scale?',
        'Did you report a 95% bootstrap confidence interval on your extrapolated $N_{\\mathrm{opt}}(C_{\\mathrm{holdout}})$?',
        'Did every point on every IsoFLOPs slice reach full LR decay (using WSD branches)?'
      ],
      deliverable: 'IsoFLOPs parabolas + frontier envelope plot + held-out extrapolation error audit.'
    },
    innovation: {
      openGap: 'Chinchilla optimizes *validation loss*, yet downstream reasoning/retrieval tasks often exhibit steeper or shifted compute thresholds than cross-entropy.',
      microHypotheses: [
        'Fit separate IsoFLOPs curves for **Web BPB vs Code BPB vs Math BPB** on `data_v1` and test whether optimal $N/D$ ratio differs across domains.',
        'Measure how **Muon** shifts the scaling constant $A, B$ or exponents $\\alpha, \\beta$ compared to AdamW.'
      ],
      predictionPrompt: 'Predict whether Code/Math has a higher $\\alpha$ (capacity-hungry) or higher $\\beta$ (token-hungry) than prose Web text.'
    }
  },
  {
    id: 12,
    week: 6,
    pillar: 2,
    hours: 6,
    title: 'Maximal Update Parametrization (μP), Coordinate Checks & LMSE-120M-Base',
    artifactIn: ['data_v1', 'trainer_v1', 'lmse/eval/scaling_fit.py'],
    artifactOut: 'LMSE-120M-Base (trajectory ckpts) via lmse/optim/mup.py',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Under standard PyTorch initialization and AdamW, optimal learning rate and initialization variance shift dramatically as model width $d$ increases — making proxy tuning invalid at target scale.',
      failureOfPrior: 'Standard Parametrization (SP) causes hidden-layer activations or feature updates $\\Delta h_\\ell$ to either blow up or collapse to zero (NTK regime, zero feature learning) as $d \\to \\infty$, forcing expensive grid searches at every new model scale.'
    },
    deepTheory: {
      derivation: [
        'Consider a linear layer $h_{\\mathrm{out}} = W h_{\\mathrm{in}}$ with $h_{\\mathrm{in}} \\in \\mathbb{R}^{d_{\\mathrm{in}}}$. Under **Maximal Update Parametrization ($\mu$P)**, we demand that at *every* layer $\\ell$ and training step $t$, activations $h_\\ell$, forward outputs, and feature updates $\\Delta h_\\ell = \\Delta W_\\ell h_{\\mathrm{in}}$ remain $\\Theta(1)$ coordinate-wise as width $d \\to \\infty$ (so features actually evolve by $O(1)$ without exploding).',
        'Derive the exact **abc-parametrization rules for Adam/AdamW**: for a hidden layer ($d_{\\mathrm{in}} \\propto d, d_{\\mathrm{out}} \\propto d$), initializing $W \\sim \\mathcal{N}(0, \\sigma^2 / d)$ keeps $W h_{\\mathrm{in}} = \\Theta(1)$, while Adam’s normalized step gives entrywise $|\\Delta W_{ij}| \\approx \\eta$. Since $\\Delta W h_{\\mathrm{in}}$ sums $d$ terms of coherent sign aligned with $h_{\\mathrm{in}}$ (by LLN/alignment after step 1), $\\Delta h \\sim \\Theta(\\eta \\cdot d)$! Therefore, to keep $\\Delta h = \\Theta(1)$, **hidden-layer Adam LR MUST scale as $\\eta_{\\mathrm{hidden}} \\propto 1/d$**!',
        'Check the boundaries: (1) **Input/Embedding layer** ($d_{\\mathrm{in}} = |V|$ fixed, $d_{\\mathrm{out}} \\propto d$): $\\Delta h = \\Delta W x$ does *not* sum over growing $d$, so $\\eta_{\\mathrm{embed}}$ stays **$\Theta(1)$** (independent of width $d$)! (2) **Output Unembedding head** ($d_{\\mathrm{in}} \\propto d, d_{\\mathrm{out}} = |V|$ fixed): scaling logits by $1/\\text{width\\_mult}$ (or $W_u$ init $\\propto 1/d$ and $\\eta_{\\mathrm{head}} \\propto 1/d$) keeps logits $\\Theta(1)$ and prevents output-layer gradient explosion; also attention score scaling uses **$1/d_k$** (not $1/\\sqrt{d_k}$) if $d_k$ itself scales, or $1/\\sqrt{d_k}$ when width grows via head count $H$.'
      ],
      equations: '$$\\mu\\text{P (AdamW, } m = d/d_{\\mathrm{base}}\\text{): } \\quad \\eta_{\\mathrm{embed}} = \\eta_0, \\quad \\eta_{\\mathrm{hidden}} = \\frac{\\eta_0}{m}, \\quad \\sigma_{\\mathrm{hidden}} = \\frac{\\sigma_0}{\\sqrt{m}}, \\quad z = \\frac{1}{m} W_u h_L$$',
      assumptions: [
        { assumption: 'Weight decay scales appropriately with width so $\\eta_{\\mathrm{hidden}} \\cdot \\lambda_{\\mathrm{hidden}}$ preserves the target weight-norm equilibrium.', breaksWhen: 'Keeping $\\lambda$ constant while scaling $\\eta \\propto 1/m$ shrinks per-step decay $\\eta\\lambda$ by $1/m$, causing hidden weight norms to drift upward at large width unless using independent weight decay ($\lambda_{\\mathrm{indep}} = \\eta\\lambda$ fixed).' },
        { assumption: 'Depth $L$ and head dimension $d_k$ stay fixed (scaling via width $d$/heads $H$), or depth scaling ($\text{CompleteP}$ / $1/\\sqrt{L}$ residual) is added separately.', breaksWhen: 'Trying to transfer $\\mu$P LR simultaneously across huge jumps in *depth* without $1/\\sqrt{L}$ residual scaling breaks depth invariance.' }
      ],
      workedExample: 'Base proxy model has width $d_{\\mathrm{base}}=128$ ($H=2, d_k=64$). Target model has width $d=768$ ($H=12, d_k=64$), so width multiplier $m = 768/128 = 6$. At base scale, optimal AdamW LR is $\\eta_0 = 3\\times 10^{-3}$. Under SP, running $3\\times 10^{-3}$ at $d=768$ diverges or over-shoots. Under $\\mu$P: embeddings keep $\\eta = 3\\times 10^{-3}$; all hidden `q,k,v,o,gate,up,down` weights use $\\eta = 3\\times 10^{-3}/6 = 5\\times 10^{-4}$ and init std $\\sigma_0/\\sqrt{6}$; and LM head logits are divided by $6$ (with untied head LR $\\propto 1/6$ or tied embedding handling).',
      checkQuestion: 'Explain how a **Coordinate Check** immediately catches a buggy $\\mu$P implementation *before* you ever run a full training curve.',
      checkAnswer: 'In a Coordinate Check, you run just 10 steps across widths $d \\in \\{128, 256, 512, 1024\\}$ on a fixed batch and plot mean absolute activation $|h_\\ell|$ and update $|\\Delta h_\\ell|$ at steps $1, 2, 5, 10$ against $d$. In SP, curves fan upward or downward with $d$ (slope $\\neq 0$ on log-log plot). In bug-free $\\mu$P, all curves stay completely flat (constant $\\Theta(1)$ across all widths) for every layer (embeddings, attention, MLP, logits)!'
    },
    research: {
      papers: ['mup', 'inf_optimal'],
      critiquePrompt: 'Read Yang et al. (2022, Tensor Programs V / $\mu$P) alongside Sardana et al. (2024, Beyond Chinchilla / Inference-Optimal Scaling). Analyze why $\mu$P’s strict theoretical assumptions require *untied* input/output embeddings or careful tied-head handling, and evaluate how inference-optimal overtraining interacts with $\mu$P’s optimal LR transfer across token horizons.',
      sourceRefs: [
        { key: 'cs336', guide: 'Scaling & μP lecture: abc-parametrization derivation and zero-shot hyperparameter transfer.' },
        { key: 'cs336_s3', guide: 'Extend Scaling Laws assignment with width-scaling LR transfer experiments.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/optim/mup.py',
      spec: 'Implement `apply_mup_init_and_param_groups(model, d_base, base_lr, base_wd)` + `run_coordinate_check(widths=[128, 256, 512, 1024])`. Then train **`LMSE-120M-Base`** ($d=768, L=12$) on `data_v1` using zero-shot hyperparameters transferred from a $d=128$ proxy (~5M params), saving checkpoints at steps `{0, 200, 500, 1000, 2000, final}` for Week 7 dissection and Week 8–9 acceleration.',
      invariants: [
        'Coordinate Check flatness: across widths $d \\in \\{128, 256, 512, 1024\\}$ at step 5, `max(log|Δh_l|) - min(log|Δh_l|) < 0.35` for every layer type.',
        'SP contrast test: deliberately turning off $\\mu$P scaling causes $|\\Delta h|$ or logits to diverge across widths by $> 3\\times$.',
        'Trajectory persistence: `LMSE-120M-Base` saves verifiable deterministic checkpoints used directly in S13, S14, S16, S17.'
      ],
      snippet: `def run_coordinate_check(widths=(128, 256, 512, 1024), steps=10):
    # Measure mean |h_l| and |Delta h_l| across widths for embed, attn, mlp, logits
    # Bug-free muP shows flat width-invariant curves on log-log plot`
    },
    experimentation: {
      hypothesis: 'The optimal base LR $\\eta_0^*$ swept on a tiny $d=128$ (~5M) proxy transfers **zero-shot** (no re-tuning!) to `LMSE-120M-Base` ($d=768$) under $\\mu$P, whereas SP’s optimal LR at $d=128$ degrades or diverges at $d=768$.',
      baselines: ['Standard Parametrization (SP) LR sweep across widths', '$\\mu$P LR sweep across widths'],
      ablationMatrix: 'Sweep 5 learning rates on $d=128$ (5M) and $d=384$ (35M) under SP vs $\\mu$P to verify optimal LR alignment; then run 1 zero-shot transferred `LMSE-120M-Base` training run on `data_v1` saving intermediate checkpoints.',
      computeBudget: '10 tiny sweep runs (~25 min) + 1 `LMSE-120M-Base` run (~60–90 min on 1 GPU).'
    },
    criticalEval: {
      checklist: [
        'Did you run and plot the 10-step Coordinate Check *before* launching the 120M run?',
        'Did you verify independent weight decay (`wd_effective = base_wd / width_mult` or coupled `eta * lambda` fixed) across widths?',
        'Did you save the step-trajectory checkpoints of `LMSE-120M-Base` (`0, 200, 500, 1k, ...`) for Week 7 interpretability?'
      ],
      deliverable: 'SP vs μP Coordinate Check + LR-transfer U-curve + `LMSE-120M-Base` checkpoint trajectory.'
    },
    innovation: {
      openGap: 'Original $\\mu$P was derived for SGD and AdamW; matrix optimizers like **Muon** normalize by spectral/Frobenius norm, changing how width scales updates.',
      microHypotheses: [
        'Derive and run a **Coordinate Check for Muon** across widths $d \\in \\{128, 256, 512, 1024\\}$ to test empirically whether Muon’s `sqrt(max(1, m/n))` or `1/d` scaling gives flat activation updates.',
        'Test whether `base_lr` tuned with Muon at $d=128$ transfers zero-shot to $d=512$ with your derived Muon-$\mu$P rule.'
      ],
      predictionPrompt: 'Predict from spectral norm theory: for a square $d \\times d$ matrix updated by $U V^\\top$ (singular values $= 1$), how does $\\|\\Delta W x\\|_2$ scale with $d$ if $\\|x\\|_2 \\sim \\sqrt{d}$, and what LR scaling keeps $\\Delta h$ coordinate-wise $\\Theta(1)$?'
    }
  },
  {
    id: 13,
    week: 7,
    pillar: 2,
    hours: 5,
    title: 'Residual Stream Circuits, Logit Lens, Activation Patching & Induction Heads',
    artifactIn: ['LMSE-120M-Base (checkpoint trajectory from W6)'],
    artifactOut: 'lmse/interp/circuits.py',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Loss curves tell you *whether* a model improved, never *what algorithm* it learned or *when* internal circuits formed. Viewing the Transformer as a linear residual stream read from and written to by parallel OV/QK circuits turns black-box weights into causal mechanisms.',
      failureOfPrior: 'Correlation-only probing (training a linear probe on activations) cannot distinguish features the model *actually uses* causally from epiphenomenal correlations.'
    },
    deepTheory: {
      derivation: [
        'Unrolling a Pre-Norm decoder gives $h_L = h_0 + \\sum_{\\ell=1}^L \\mathrm{Attn}_\\ell(h_{\\ell-1}) + \\sum_{\\ell=1}^L \\mathrm{MLP}_\\ell(h\'_{\\ell-1})$: every head writes additively into a shared **Residual Stream**. Within each head $h$, attention separates cleanly into two bilinear circuits: the **QK Circuit** $W_{QK}^h = W_Q^{h\\top} W_K^h$ (decides *where* to attend) and the **OV Circuit** $W_{OV}^h = W_O^h W_V^h$ (decides *what* content to copy/transform into the residual stream).',
        '**In-Context Learning (ICL)** emerges via a 2-layer **Induction Head** circuit: Layer 1 hosts a *Previous-Token Head* attending from token $B$ at $t-1$ to $A$ at $t-2$, copying identity $A$ into $B$’s residual stream; Layer 2 hosts an *Induction Head* whose query at current token $A$ matches $B$’s key (because $B$ carries $A$-written-by-Layer-1!) and copies $B$ via $W_{OV}$ to predict $[A][B]\\dots[A] \\to [B]$!',
        '**Causal Activation Patching** establishes necessity and sufficiency: given clean prompt $x_{\\mathrm{clean}}$ (answer $y_+$) and corrupted prompt $x_{\\mathrm{corr}}$ (answer $y_-$), overwrite a specific component’s activation $a_c(x_{\\mathrm{corr}}) \\leftarrow a_c(x_{\\mathrm{clean}})$ and measure normalized logit-difference recovery $\\frac{\\Delta L_{\\mathrm{patched}} - \\Delta L_{\\mathrm{corr}}}{\\Delta L_{\\mathrm{clean}} - \\Delta L_{\\mathrm{corr}}}$.'
      ],
      equations: '$$\\mathrm{Attn}_h(X) = \\operatorname{softmax}\\!\\left(\\frac{X W_Q^h (X W_K^h)^\\top}{\\sqrt{d_k}} + M\\right) X W_V^h W_O^h$$\n$$\\text{Logit Lens}(\\ell, t) = \\operatorname{softmax}(W_u \\,\\mathrm{RMSNorm}_{\\mathrm{final}}(h_{\\ell, t})), \\qquad \\mathrm{PatchScore}(c) = \\frac{\\Delta_{\\mathrm{patch}} - \\Delta_{\\mathrm{corr}}}{\\Delta_{\\mathrm{clean}} - \\Delta_{\\mathrm{corr}}}$$',
      assumptions: [
        { assumption: 'Intermediate residual states align closely enough with the final unembedding basis $W_u$ for Logit Lens to be informative.', breaksWhen: 'Early layers store features in rotated/non-unembedding subspaces (or norms differ drastically from $h_L$), making raw Logit Lens noisy unless calibrated via Tuned Lens.' },
        { assumption: 'Single-component activation patching isolates clean modular circuits.', breaksWhen: 'Backup/Hydra effect: when one head is ablated, downstream/parallel heads partially compensate, masking true circuit importance unless path-patching or multi-site ablation is used.' }
      ],
      workedExample: 'Pass a repeated random token sequence `[r1, r2, ..., r50, r1, r2, ..., r50]` (total length 100) into `LMSE-120M-Base` checkpoints `{0, 200, 500, 1000, final}`. Compute each head’s **prefix-matching score** (attention weight placed on $j+1$ when query token equals token $j$) and **ICL score** ($L_{50\\dots 99} - L_{0\\dots 49}$). At step 200, prefix-matching score $\\approx 0.02$ and ICL score $\\approx 0$; during the phase transition window (typically steps 400–1000), 2–4 specific heads jump to prefix-matching $> 0.6$ simultaneously with a sharp drop in late-context loss!',
      checkQuestion: 'Why can a **1-layer** attention-only Transformer implement bigram skipping ($[A] \\to [B]$ seen globally in weights) or current-token copying, yet mathematically *cannot* implement a general unseen-token induction circuit $[A][B]\\dots[A] \\to [B]$?',
      checkAnswer: 'In a 1-layer model, the key vector at position $j$ (token $B$) is a function solely of token $B$ itself (plus position) — it has *no knowledge* of what preceded $B$ at $j-1$ ($A$). Thus a query at the second $A$ cannot compute similarity to "$B$ preceded by $A$". Composition across $\\ge 2$ attention layers is strictly required so Layer 1 writes "$A$ preceded me" into $B$’s residual state for Layer 2’s QK circuit to match.'
    },
    research: {
      papers: ['induction_heads', 'activation_patching'],
      critiquePrompt: 'Read Olsson et al. (2022, In-Context Learning and Induction Heads) and Meng et al. / Heimersheim & Nanda (Activation Patching best practices). Critique Olsson et al.’s causal claim linking the phase-change bump in training loss exclusively to induction heads: what alternative hypotheses could explain a sudden loss-curve bump, and how would you test patching specificity?',
      sourceRefs: [
        { key: 'anthropic_interp', guide: 'In-Context Learning & Induction Heads: prefix-matching scores, OV eigenvalues, and phase-change plots.' },
        { key: 'cs336', guide: 'Interpretability & model diagnostics lecture: hooks, residual stream analysis, and causal interventions.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/interp/circuits.py',
      spec: 'Build a clean PyTorch hook instrumentation module (`HookedLMSE`) wrapping `LMSE-120M-Base` without modifying model weights. Implement: (1) `logit_lens(tokens)`, (2) `induction_head_scores(random_repeat_batch)` across all saved W6 checkpoints, and (3) `activation_patching(clean_tokens, corrupt_tokens, target_pos, pos_token, neg_token)` across every layer/head.',
      invariants: [
        'Zero-perturbation hook check: running `HookedLMSE` with identity hooks matches original `LMSE-120M-Base` logits bit-for-bit (`max_diff == 0.0`).',
        'Self-patching sanity: patching clean activations into a corrupted run across *all* layers simultaneously recovers `100.0%` of clean logit difference.',
        'Induction score boundedness: prefix-matching attention sum lies strictly in `[0, 1]`.'
      ],
      snippet: `def prefix_matching_score(attn_probs: torch.Tensor, offset: int) -> torch.Tensor:
    # attn_probs: (B, H, T, T) on repeated random block [R, R] of period offset
    # For query i >= offset + 1, measure attention weight onto key (i - offset + 1)`
    },
    experimentation: {
      hypothesis: 'Across the saved `LMSE-120M-Base` checkpoint trajectory from W6, induction-head prefix-matching scores undergo a sharp phase transition that coincides chronologically with a drop in In-Context Learning loss ($L_{400} - L_{50}$), and patching the top-3 induction heads causally restores ICL on corrupted prompts.',
      baselines: ['Step-0 random weights', 'Mean-ablated induction heads vs random-head ablation'],
      ablationMatrix: 'Evaluate all saved checkpoints of `LMSE-120M-Base` on (a) random-repeat induction test and (b) synthetic few-shot pattern completion; ablate top-3 induction heads vs 3 random heads and measure ICL collapse vs general `data_v1` BPB impact.',
      computeBudget: 'Inference-only forward/patching passes on 1 GPU (~15 min).'
    },
    criticalEval: {
      checklist: [
        'Did you test random tokens *never seen in training* (unigram random ints) to prove induction is algorithmic rather than memorized $n$-grams?',
        'When patching/ablating heads, did you use *mean ablation* or *resample ablation* rather than zero-ablation (which shifts LayerNorm/RMSNorm distributions out-of-distribution)?',
        'Did you distinguish *pure copying* induction from *semantic/fuzzy* induction on real text?'
      ],
      deliverable: 'Checkpoint-by-checkpoint Induction Phase Transition plot + Head Causal Patching heatmap on `LMSE-120M-Base`.'
    },
    innovation: {
      openGap: 'It remains unclear how alternative sequence mixers like **MLA** (low-rank compressed KV, `ckpt_mla`) or **MoE** (`ckpt_moe`) alter the sparsity and localization of induction circuits compared to standard dense attention.',
      microHypotheses: [
        'Run your exact `circuits.py` induction & patching pipeline on **`ckpt_mla` (W5)** vs **`ckpt_dense` (W4)** to test whether MLA’s shared latent $c_t^{KV}$ distributes induction across more heads or concentrates it in the decoupled RoPE subspace.',
        'Measure whether **Muon** forms induction heads earlier (in fewer tokens) than **AdamW**.'
      ],
      predictionPrompt: 'Predict before measuring: in `ckpt_mla`, does ablating the decoupled RoPE component collapse induction heads completely, or can the un-rotated $c_t^{KV}$ subspace carry positional offset via Layer 1?'
    }
  },
  {
    id: 14,
    week: 7,
    pillar: 2,
    hours: 5,
    title: 'Grokking Dynamics, Linear Superposition & TopK Sparse Autoencoders (SAEs)',
    artifactIn: ['LMSE-120M-Base', 'lmse/interp/circuits.py'],
    artifactOut: 'ckpt_sae (lmse/interp/sae.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Models store vastly more conceptual features than they have residual-stream dimensions ($M \\gg d$), packing them via nearly orthogonal superposition — making individual neurons polysemantic and obscuring sudden phase changes like grokking.',
      failureOfPrior: 'Inspecting individual neurons or PCA components fails to recover ground-truth features because superposition creates non-orthogonal, overcomplete feature dictionaries ($M > d$) where PCA merges unrelated concepts into dense directions.'
    },
    deepTheory: {
      derivation: [
        '**Grokking**: On algorithmic tasks like modular addition $(a + b) \\bmod p$, models first memorize the training table ($100\\%$ train acc, $0\\%$ test acc), then—long after train loss plateaus—suddenly generalize to $100\\%$ test acc! Mechanism: weight decay penalizes high-norm memorization lookup weights while rewarding a compact **Fourier circuit** $\\cos(\\omega_k(a+b))$ whose generalization solution has strictly smaller $\\|W\\|_F^2$.',
        '**Superposition & Sparse Autoencoders (SAEs)**: By Johnson-Lindenstrauss, a $d$-dimensional residual stream can pack $M \\gg d$ sparse feature directions $\\mathbf{d}_i$ with pairwise coherence $|\\langle \\mathbf{d}_i, \\mathbf{d}_j \\rangle| \\le \\epsilon$, provided at most $k \\ll d$ features fire simultaneously. To disentangle $h \\in \\mathbb{R}^d$ into monosemantic latents $f \\in \\mathbb{R}^M$ ($M = 8d\\text{–}32d$), an SAE learns an encoder/decoder $f = \\operatorname{Act}(W_{\\mathrm{enc}}(h - b_{\\mathrm{dec}}) + b_{\\mathrm{enc}})$, $\\hat{h} = W_{\\mathrm{dec}} f + b_{\\mathrm{dec}}$ with unit-norm decoder columns $\\|W_{\\mathrm{dec}, i}\\|_2 = 1$.',
        'Classical $L_1$ SAEs ($\\|h - \\hat{h}\\|_2^2 + \\lambda \\|f\\|_1$) suffer **shrinkage bias** ($L_1$ systematically under-estimates true feature amplitudes) and dead latents. **TopK SAEs** enforce exact sparsity $f = \\operatorname{TopK}(W_{\\mathrm{enc}}(h - b_{\\mathrm{dec}}), k)$ directly in the architecture, eliminating $L_1$ shrinkage while providing direct compute/sparsity Pareto control (paired with an auxiliary loss reviving dead latents).'
      ],
      equations: '$$\\hat{h}(h) = W_{\\mathrm{dec}}\\, \\operatorname{TopK}\\!\\left(W_{\\mathrm{enc}}(h - b_{\\mathrm{dec}}) + b_{\\mathrm{enc}},\\; k\\right) + b_{\\mathrm{dec}}, \\qquad \\|W_{\\mathrm{dec}, :, i}\\|_2 = 1$$\n$$\\mathcal{L}_{\\mathrm{SAE}} = \\|h - \\hat{h}(h)\\|_2^2 + \\alpha_{\\mathrm{aux}} \\|e_{\\mathrm{dead}} - \\hat{e}_{\\mathrm{dead}}\\|_2^2$$',
      assumptions: [
        { assumption: 'Linear Representation Hypothesis: semantic concepts correspond to 1D linear directions whose compositions add linearly in $h$.', breaksWhen: 'Cyclic, hierarchical, or multi-dimensional manifold features (e.g., calendar days, modular angles) require 2D/multi-dim subspaces or nonlinear encodings.' },
        { assumption: 'SAE reconstruction error $\\|h - \\hat{h}\\|_2^2$ accurately preserves downstream model behavior.', breaksWhen: 'Even 95% variance explained can still incur a huge Cross-Entropy spike ("CE recovered" $< 80\\%$) when replacing $h \\to \\hat{h}$ if low-variance steering directions are dropped.' }
      ],
      workedExample: 'Take `LMSE-120M-Base` ($d = 768$) at Layer 6 residual stream. Build a $8\\times$ TopK SAE ($M = 6144$ latents, $k = 32$ active per token). Number of SAE parameters $\\approx 2 \\times 768 \\times 6144 \\approx 9.4\\text{M}$. Normalize `data_v1` activations by $\\sqrt{d}$ so $\\mathbb{E}[\\|h\\|_2^2] \\approx d$, track **Normalized MSE**, **Dead Latent %** (latents firing $< 10^{-5}$ frequency), and **CE Recovered** $= \\frac{L_{\\mathrm{ablate}} - L_{\\mathrm{SAE}}}{L_{\\mathrm{ablate}} - L_{\\mathrm{clean}}}$ when splicing $\\hat{h}$ back into Layer 6!',
      checkQuestion: 'Why must decoder columns of an SAE be constrained to unit L2 norm $\\|W_{\\mathrm{dec}, :, i}\\|_2 = 1$ when using an $L_1$ penalty — and why does normalization still matter for TopK SAEs?',
      checkAnswer: 'In an $L_1$ SAE, without unit-norm columns, the optimizer can trivially cheat by scaling $W_{\\mathrm{dec}} \\leftarrow c W_{\\mathrm{dec}}$ and $f \\leftarrow f / c$ for large $c \\to \\infty$: reconstruction $\\hat{h} = W_{\\mathrm{dec}} f$ stays identical while $\\lambda \\|f\\|_1 \\to 0$! Even in TopK SAEs (which have no $L_1$ penalty), normalizing decoder columns prevents arbitrary scale drift between $W_{\\mathrm{enc}}$ and $W_{\\mathrm{dec}}$, makes feature firing strengths $f_i$ directly comparable across latents, and keeps auxiliary dead-latent gradients well-conditioned.'
    },
    research: {
      papers: ['grokking', 'topk_sae'],
      critiquePrompt: 'Read Power et al. (2022, Grokking) and Gao et al. (2024, Scaling and Evaluating Sparse Autoencoders). Critique SAE evaluation: why can high variance explained ($R^2 > 0.95$) and clean top-activating token examples still mislead researchers about causal monosemanticity ("absorption" and "feature splitting")?',
      sourceRefs: [
        { key: 'anthropic_interp', guide: 'Toy Models of Superposition & Scaling Monosemanticity: interference geometry, dead features, and steering.' },
        { key: 'cs336', guide: 'Grokking & Mechanistic Interpretability notes: Fourier representation in modular addition and SAE metrics.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/interp/sae.py',
      spec: 'Implement two clean experiments: (1) `grokking_mod_add(p=97)` reproducing delayed generalization on a 2-layer Transformer + plotting Fourier weight spectrum & weight norm; (2) `TopKSAE(d_in=768, n_latents=6144, k=32)` with unit-norm decoder projection + gradient projection removal + dead-latent auxiliary loss, trained on Layer-6 activations of `LMSE-120M-Base` (`ckpt_sae`).',
      invariants: [
        'Unit-norm decoder constraint: `||W_dec[:, i]||_2 == 1.0` within `1e-5` after every optimizer step.',
        'Exact TopK sparsity: `((f > 0).sum(dim=-1) <= k).all()` on every forward pass.',
        'Causal splice check: splicing `h -> h_hat` into Layer 6 of `LMSE-120M-Base` achieves **CE Recovered > 85%** vs mean-ablation baseline.'
      ],
      snippet: `class TopKSAE(nn.Module):
    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=0)
    def encode(self, h: torch.Tensor) -> torch.Tensor:
        pre = F.relu((h - self.b_dec) @ self.W_enc + self.b_enc)
        vals, idx = torch.topk(pre, self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)`
    },
    experimentation: {
      hypothesis: 'Increasing TopK SAE dictionary size $M \\in \\{2d, 4d, 8d\\}$ at fixed sparsity $k=32$ strictly improves Normalized MSE and CE Recovered along a predictable power law, while higher weight decay shifts Grokking transition earlier.',
      baselines: ['$L_1$ SAE matched at average $\\|f\\|_0 \\approx 32$', 'PCA ($k=32$ components) baseline'],
      ablationMatrix: '1) Grokking: sweep weight decay $\\lambda \\in \\{0.0, 0.1, 1.0\\}$ on $(a+b)\\bmod 97$ over 10k steps. 2) SAE: compare PCA-32 vs $L_1$ SAE vs TopK SAE ($M \\in \\{1536, 3072, 6144\\}$) on `LMSE-120M-Base` Layer-6 activations (`data_v1`).',
      computeBudget: 'Grokking (~10 min on 1 GPU) + activation cache & SAE sweeps (~35 min on 1 GPU).'
    },
    criticalEval: {
      checklist: [
        'Did you compare SAE reconstruction against a **PCA / Random Linear Subspace** baseline of equal $k$ (not against zero)?',
        'Did you measure **CE Recovered** via live model splicing rather than relying solely on offline MSE?',
        'Did you inspect random firing contexts (not just top-10 max activations) of 5 discovered latents to check for false monosemanticity?'
      ],
      deliverable: 'Grokking Fourier spectrum + TopK vs L1 vs PCA Pareto plot + `ckpt_sae` feature atlas.'
    },
    innovation: {
      openGap: 'SAEs explain *what* features fire at one layer, yet steering by adding $+\\alpha \\mathbf{d}_i$ often degrades unrelated fluency or misses cross-layer circuits.',
      microHypotheses: [
        'Find a clear interpretable feature in `ckpt_sae` (e.g., Python syntax / Vietnamese diacritic / digit / negation feature) and test causal steering strength $\\alpha$ vs KL divergence on unrelated `data_v1` tokens.',
        'Test **Cross-Layer Transcoder / Matryoshka TopK SAE** (nested $k=16$ inside $k=32$) to suppress feature splitting.'
      ],
      predictionPrompt: 'Predict the maximum steering multiplier $\\alpha$ before general perplexity on `data_v1` jumps by >10%, and how you can detect steering saturation before text turns incoherent.'
    }
  }
);
