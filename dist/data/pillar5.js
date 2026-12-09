'use strict';

SESSIONS.push(
  {
    id: 31,
    week: 16,
    pillar: 5,
    hours: 6,
    title: 'Frontier Pretraining & Architecture Co-Design Autopsy (DeepSeek-V3 vs Qwen3 vs Gemma-3)',
    artifactIn: ['dist_engine (sim_3d.py)', 'ckpt_mla', 'ckpt_moe'],
    artifactOut: 'lmse/eval/autopsy_calculator.py',
    evalSuite: 'Eval-Systems',
    firstPrinciples: {
      hook: 'A frontier model is never an arbitrary grab-bag of tricks — it is a tightly coupled **hardware–algorithm co-design equilibrium**. Reading isolated components misses how KV compression, MoE granularity, FP8 precision, and pipeline overlap interlock to hit cost and quality targets.',
      failureOfPrior: 'Copying isolated hyperparameters from a technical report onto different interconnects (e.g., NVLink vs PCIe) or different token/param budgets fails because every design choice solves a specific bottleneck in the creator’s hardware stack.'
    },
    deepTheory: {
      derivation: [
        '**Case 1 — DeepSeek-V3 (671B Total / 37B Active, 14.8T Tokens)**: Every piece attacks a specific H800 (throttled NVLink 400 GB/s) constraint: (1) **MLA** ($d_c=512, d_r=64$) shrinks KV cache by ~93%, enabling large serving batches; (2) **Fine-Grained MoE** (256 routed + 1 shared, Top-8) with **Aux-Loss-Free Balancing** boosts specialization without routing gradient conflict; (3) **Multi-Token Prediction (MTP)** adds dense future supervision + zero-extra-model speculative decoding; (4) **FP8 Blockwise ($1\\times 128 / 128\\times 128$)** doubles Tensor Core throughput; (5) **DualPipe** overlaps All-to-All EP communication completely behind bidirectional 1F1B chunks.',
        '**Case 2 — Qwen3 (0.6B–235B-A22B MoE, 36T Tokens)**: Standardizes on **GQA + QK-Norm** (clean stability + wide inference ecosystem support), trains across 3 data stages (General → STEM/Code/Reasoning → Long-Context 32K/128K), unifies **Hybrid Thinking / Non-Thinking** inside one checkpoint via `/think` vs `/no_think` budget control, and scales small dense models via **Strong-to-Weak On-Policy Distillation**.',
        '**Case 3 — Gemma-3 & Llama-4**: Attack the $O(L)$ KV memory wall differently without MLA by interleaving **Local Sliding-Window Attention + Global Attention** (5:1 in Gemma-3; 3:1 **iRoPE** with NoPE global layers in Llama-4) plus early-fusion vision tokens — slashing KV cache 5× while keeping standard GQA kernels.'
      ],
      equations: '$$\\mathrm{MFU} = \\frac{6 N_{\\mathrm{active}} \\cdot D_{\\mathrm{step}}}{T_{\\mathrm{step}} \\cdot N_{\\mathrm{GPUs}} \\cdot P_{\\mathrm{peak}}}, \\qquad \\mathrm{EP\\;All\\text{-}to\\text{-}All\\;Bytes/tok} = 2 \\cdot k_{\\mathrm{active}} \\cdot d_{\\mathrm{model}} \\cdot b_{\\mathrm{act}} \\cdot \\frac{\\mathrm{EP}-1}{\\mathrm{EP}}$$',
      assumptions: [
        { assumption: 'Published training FLOP/cost figures reflect actual sustained MFU achievable across all training phases (including long-context 128K extension).', breaksWhen: 'Reports routinely quote only the *final* clean run’s GPU-hours, omitting failed ablation runs, dead restarts, and synthetic data generation costs; additionally, 128K attention sequences drop MFU sharply due to CP/communication overhead.' },
        { assumption: 'Architectural choices optimized for H800/H100 FP8 clusters transfer directly to consumer or older A100 GPUs.', breaksWhen: 'A100 lacks native FP8 Tensor Cores and DeepSeek’s FP8 blockwise kernels; consumer RTX GPUs lack NVLink, turning EP All-to-All into a wall.' }
      ],
      workedExample: 'Forensically audit DeepSeek-V3’s claimed **2.788M H800 GPU-hours** on 14.8T tokens ($37\\text{B}$ active params, FP8 peak $\\approx 1979$ TFLOP/s dense, realistic $\\sim 1500$ TFLOP/s effective). Total training FLOPs $\\approx 6 \\times 37\\times 10^9 \\times 14.8\\times 10^{12} = 3.286\\times 10^{24}$ FLOPs (plus ~3–5% MTP/attention). Dividing by $2.788\\times 10^6 \\times 3600 = 1.004\\times 10^{10}$ GPU-seconds gives **$327$ TFLOP/s sustained per H800** ($\approx 22\%$ of FP8 peak / $\approx 33\%$ of BF16 peak) — confirming physical consistency across EP=64 + PP=16!',
      checkQuestion: 'Compare how **DeepSeek-V3** (MLA) vs **Gemma-3** (5:1 Sliding Window + Global) vs **Llama-4** (3:1 iRoPE) each solve the 128K-context KV-cache bottleneck — which approach preserves exact full-context retrieval at *every* layer, and which sacrifices full-context layers for kernel simplicity?',
      checkAnswer: 'DeepSeek-V3’s MLA preserves full-sequence attention at **every** layer while compressing the KV representation into a $512+64$ latent vector — paying custom kernel complexity for universal long-range recall. Gemma-3 (5:1 local:global) and Llama-4 (3:1 local:global + NoPE) keep standard GQA kernels intact and slash average KV cache ~4–5× by restricting 75–83% of layers to finite sliding windows, betting that only periodic global layers need full-context routing.'
    },
    research: {
      papers: ['qwen3', 'gemma3'],
      critiquePrompt: 'Read Qwen3 (2025) and Gemma-3 (2025) technical reports alongside DeepSeek-V3 (2024). Audit what critical science each technical report *omits* (exact data mixture ratios, failed scaling runs, contamination overlap on benchmarks, and true ablation parity between architectures), and identify 2 claims in these reports that lack controlled public evidence.',
      sourceRefs: [
        { key: 'deepseek_v3', guide: 'Full systems-architecture co-design dossier: MLA, DeepSeekMoE, MTP, FP8, DualPipe.' },
        { key: 'qwen3_tech', guide: 'Pretraining stages, thinking/non-thinking unification, and on-policy distillation.' },
        { key: 'gemma3_tech', guide: '5:1 local-to-global attention interleaving, QK-Norm, and Pan&Scan vision tiling.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/eval/autopsy_calculator.py',
      spec: 'Build a quantitative **Frontier Autopsy Forensics Tool** (`autopsy_calculator.py`) taking any model architecture config (`Dense`, `GQA+SW`, `MLA+MoE`) and hardware spec (`A100`, `H800`, `4090`) and computing: (1) exact active/total params, (2) KV-cache bytes at $L=128\\text{K}$ & max concurrent batch, (3) EP All-to-All / TP comm bytes vs compute arithmetic intensity, and (4) implied MFU audit of published GPU-hour claims.',
      invariants: [
        'DeepSeek-V3 audit parity: reproduces ~37B active / ~671B total params and ~70 KB/token MLA KV footprint.',
        'Gemma-3 5:1 audit: accurately separates sliding-window bounded KV (`min(L, W)`) from global-layer linear KV (`L`).',
        'Physical conservation check: flags any hypothetical report claiming $>100\\%$ theoretical MFU.'
      ],
      snippet: `def audit_model_footprint(cfg: FrontierArchSpec, seq_len: int = 131072, batch: int = 1):
    # Compute active_params, total_params, kv_bytes (MLA vs GQA vs SW-hybrid), EP comm volume, implied MFU`
    },
    experimentation: {
      hypothesis: 'Using `autopsy_calculator.py` to design a `1.5B-active` model targeting **single-24GB-GPU 64K-context serving**, an MLA or 4:1 Local-Global hybrid architecture sustains $>4\\times$ larger batch size than pure GQA-4 at identical quality budget.',
      baselines: ['Pure GQA-4 Dense (Qwen3-1.7B style)', '5:1 Sliding-Window Hybrid (Gemma-3 style)', 'MLA + Fine-Grained MoE (DeepSeek style)'],
      ablationMatrix: 'Run quantitative design sweeps across 4 context lengths $L \\in \\{4\\text{K}, 16\\text{K}, 64\\text{K}, 128\\text{K}\\}$ and validate local micro-prototype throughput/VRAM on `lmse/model/` (`ckpt_mla` vs `ckpt_v0`).',
      computeBudget: 'Forensic analysis + micro-prototype VRAM verification (~20 min).'
    },
    criticalEval: {
      checklist: [
        'Did you verify whether technical report numbers include embedding/MTP weights in "active parameters"?',
        'Did you check KV-cache *fragmentation* and *activation peak during prefill* alongside steady-state decode KV bytes?',
        'Did you explicitly list what evidence is **missing or undisclosed** in each frontier technical report?'
      ],
      deliverable: '3-way Frontier Autopsy Matrix (`DeepSeek-V3` vs `Qwen3` vs `Gemma-3`) + verified `autopsy_calculator.py`.'
    },
    innovation: {
      openGap: 'Every frontier architecture currently optimizes primarily for **cloud H100/H800 multi-node clusters**, leaving single-GPU / edge reasoning models (which must hold Long-CoT 32K KV caches + fast decode) under-designed.',
      microHypotheses: [
        'Synthesize a **Single-GPU Optimal 1.5B-Active Reasoner Blueprint** combining `3:1 Sliding-Window + Global MLA` + `FP8/AWQ weights` + `MTP-2` and prove quantitatively via `autopsy_calculator.py` + `lmse/model/` micro-tests what Goodput gain it achieves at $L=32\\text{K}$ on 24GB VRAM.'
      ],
      predictionPrompt: 'Predict whether KV-cache bandwidth or MoE weight-loading bandwidth dominates decode latency at $L=32\\text{K}, B=1$ vs $B=16$ for a 1.5B-active MoE on 1 GPU.'
    }
  },
  {
    id: 32,
    week: 16,
    pillar: 5,
    hours: 5,
    title: 'Frontier Post-Training, Reasoning & Async Agentic RL Autopsy (DeepSeek-R1 vs Kimi k1.5)',
    artifactIn: ['ckpt_reasoner', 'ckpt_agent', 'lmse/posttrain/grpo.py', 'lmse/agent_rl/multiturn_grpo.py'],
    artifactOut: 'autopsy_suite (lmse/agent_rl/async_staleness.py)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'At frontier scale (64K CoT rollouts or 30-turn Docker/Search agent loops), synchronous on-policy RL stalls 80% of training GPUs waiting for the slowest "straggler" rollout. Scaling Agentic & Reasoning RL requires **asynchronous decoupled rollout–learner pipelines** — immediately exposing training to **policy staleness** and **importance-sampling variance**.',
      failureOfPrior: 'Synchronous barrier RL wastes massive cluster FLOPs on long-tail rollout stragglers; blindly running fully async off-policy GRPO without staleness bounds or clipped importance ratios diverges catastrophically when trainer steps pull far ahead of rollout actors.'
    },
    deepTheory: {
      derivation: [
        'Compare the **4-stage R1 pipeline** (`Cold-Start SFT -> RLVR Reasoning -> Rejection Sampling + General SFT -> Mixed General+Reasoning RL`) with **Kimi k1.5** (Online Policy Mirror Descent $\\mathcal{L} = \\sum (r_i - \\bar{r} - \\tau \\log \\frac{\\pi_\\theta}{\\pi_{\\mathrm{ref}}})^2$ + **Length Penalty** to cure overthinking + **Long-to-Short transfer** merging long-CoT reasoning into fast short-CoT models) and **Qwen3 Thinking Mode Budget Control**.',
        'Dissect the **Async Off-Policy Staleness Problem**: suppose rollout engine generates trajectory $y \\sim \\pi_{\\theta_{t - \\Delta}}$ from weights lagged by $\\Delta$ optimizer steps! When the learner at $\\theta_t$ updates on $(y, \\hat{A})$, the true ratio is $\\rho_t = \\frac{\\pi_{\\theta_t}(y_t|s_t)}{\\pi_{\\theta_{t-\\Delta}}(y_t|s_t)}$. Notice two distinct failures: (1) if you recompute `old_logp` under $\\theta_t$ (pretending it was on-policy), you violate importance sampling! (2) if you keep true rollout `behavior_logp` ($\\pi_{\\theta_{t-\\Delta}}$), large $\\Delta$ pushes many tokens outside $[1-\\epsilon, 1+\\epsilon]$, zeroing gradients (clipped away) or exploding ratios when $\\pi_{\\theta_{t-\\Delta}}(y_t)$ was tiny.',
        '**Fixes used in frontier async RL (PipelineRL / AReaL / OpenRLHF)**: bounded staleness window $\\Delta \\le \\Delta_{\\max}$, **Dual-Clip PPO / Truncated Importance Sampling (CISPO / TIS)** capping $\\min(\\rho_t, C_{\\mathrm{IS}})$ while decoupling clip bounds from gradient masking, and **in-flight weight streaming** mid-generation.'
      ],
      equations: '$$\\text{Stale Ratio: } \\rho_t^{(\\Delta)} = \\frac{\\pi_{\\theta_t}(y_t \\mid s_t)}{\\pi_{\\theta_{t-\\Delta}}(y_t \\mid s_t)}, \\qquad \\text{CISPO/TIS: } \\tilde{\\rho}_t = \\operatorname{sg}\\!\\left(\\min\\left(\\frac{\\pi_{\\theta_t}}{\\pi_{\\mathrm{behav}}},\\, C\\right)\\right) \\cdot \\hat{A} \\cdot \\log \\pi_{\\theta_t}(y_t \\mid s_t)$$\n$$\\text{Kimi Length Penalty: } r_{\\mathrm{len}}(y_i) = \\lambda \\left(0.5 - \\frac{|y_i| - L_{\\min}}{L_{\\max} - L_{\\min}}\\right) \\text{ (applied smoothly when } L_{\\max} > L_{\\min}\\text{)}$$',
      assumptions: [
        { assumption: 'Policy drift over $\\Delta$ stale steps remains bounded in KL ($D_{\\mathrm{KL}}(\\pi_{\\theta_t} \\| \\pi_{\\theta_{t-\\Delta}}) \\le \\delta_{\\mathrm{safe}}$).', breaksWhen: 'High RL learning rate or large batch updates cause $\\Delta=4$ stale rollouts to exhibit $>30\\%$ clipped tokens, collapsing training or causing sudden reward crashes.' },
        { assumption: 'Long CoT reflects faithful causal computation inside the model.', breaksWhen: '**Unfaithful CoT**: frontier models frequently alter answers because of hidden prompt cues while inventing plausible post-hoc CoT rationalizations that never mention the cue.' }
      ],
      workedExample: 'Simulate a rollout lagging by $\\Delta = 3$ steps where behavior probability of an exploratory token was $\\pi_{\\theta_{t-3}} = 0.01$ and current policy grew to $\\pi_{\\theta_t} = 0.05$: raw importance ratio is $\\rho = 5.0$. Standard PPO clips any further upward step at $1+\\epsilon=1.2$ (grad $= 0$), whereas Truncated IS (`C = 2.0`) keeps a bounded $2.0 \\times \\hat{A} \\nabla \\log \\pi_{\\theta_t}$ signal without blowing up variance by $5\\times$.',
      checkQuestion: 'Why does **overthinking** (spending 1,500 CoT tokens on `"What is 17 + 25?"`) emerge naturally in RLVR, and why can naive negative length rewards break hard-problem accuracy?',
      checkAnswer: 'In RLVR, correct answers yield $+1$ whether achieved in 30 tokens or 1,500 tokens; meanwhile early exploration discovers that checking steps boosts accuracy on medium/hard problems, so RL generalizes verbose self-checking onto trivial problems too! A naive flat penalty per token punishes *necessary* exploration on hard problems (pushing the model to rush and guess). Kimi k1.5 avoids this by applying length penalty **conditioned on correctness and normalized strictly per prompt’s min/max group lengths** (and delaying it until accuracy stabilizes).'
    },
    research: {
      papers: ['kimi_k15', 'rlve'],
      critiquePrompt: 'Compare DeepSeek-R1 (2025), Kimi k1.5 (2025), and RLVE (Zeng et al., 2026 — Adaptive Verifiable Environments). Analyze Kimi k1.5’s Long-to-Short transfer and critique RLVE’s adaptive environment generator: when an environment dynamically raises difficulty to keep pass rates near 50%, how do you guard against catastrophic forgetting of baseline tasks or degenerate impossible tasks?',
      sourceRefs: [
        { key: 'deepseek_r1', guide: 'Full 4-stage post-training pipeline, failed attempts (PRM/MCTS), and RLVR dynamics.' },
        { key: 'qwen3_tech', guide: 'Hybrid thinking mode switching and thinking-budget control.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/agent_rl/async_staleness.py',
      spec: 'Plug an **Async Staleness & Straggler Stress-Test Harness** directly into your W13/W15 `GRPOTrainer`: intentionally delay rollout actor weight syncs by $\\Delta \\in \\{0, 1, 2, 4, 8\\}$ steps (and simulate straggler distributions!) to empirically find the exact staleness failure threshold, then test **Truncated Importance Sampling (TIS/CISPO)** vs naive PPO clipping.',
      invariants: [
        'Exact staleness replay: at $\\Delta = 0$, matches synchronous W13 `GRPOTrainer` bit-for-bit.',
        'Behavior-logp tracking: stores true `behavior_logp` from the lagged actor $\\theta_{t-\\Delta}$ separately from learner $\\theta_t$ so $\\rho^{(\\Delta)}$ reflects genuine policy drift.',
        'Clipped-fraction & KL telemetry: accurately logs `% tokens clipped` and `KL(theta_t || theta_{t-Delta})` at every step.'
      ],
      snippet: `def tis_grpo_loss(logp_curr, logp_behav, adv, mask, is_cap: float = 2.0):
    ratio = torch.exp(logp_curr - logp_behav).detach().clamp(max=is_cap)
    return -(ratio * adv.unsqueeze(-1) * logp_curr * mask).sum() / mask.sum().clamp_min(1.0)`
    },
    experimentation: {
      hypothesis: 'Increasing rollout staleness $\\Delta$ from $0 \\to 8$ collapses vanilla unclipped/PPO-clipped GRPO once `KL(curr || behav)` crosses a sharp threshold, whereas Truncated Importance Sampling (`CISPO/TIS`) extends the safe async window by $2\\text{–}4\\times$ with higher throughput.',
      baselines: ['Sync GRPO ($\Delta = 0$)', 'Stale GRPO ($\Delta \\in \\{2, 4, 8\\}$) with standard PPO clip'],
      ablationMatrix: 'Sweep lag $\\Delta \\in \\{0, 2, 4, 8\\}$ across `{Vanilla Stale GRPO, TIS/CISPO (cap=2.0), TIS + KL-guard}` on your W13/W15 environment; plot accuracy, `% clipped tokens`, and `KL(curr || behav)` vs step. Bundle into `autopsy_suite`.',
      computeBudget: '1 GPU (~45 min simulated async lag runs).'
    },
    criticalEval: {
      checklist: [
        'Did you verify that `logp_behav` truly came from the $\\Delta$-step-old policy rather than accidentally recomputing `old_logp` with current weights?',
        'Did you log wall-clock straggler speedup vs sample-efficiency degradation separately so the net *accuracy per GPU-minute* trade-off is clear?',
        'Did you also test **Unfaithful CoT** by injecting a subtle wrong hint into 20 prompts and checking whether the model adopts the hint while fabricating reasoning?'
      ],
      deliverable: 'Staleness breakdown curve ($\Delta=0..8$) + R1 vs Kimi k1.5 autopsy report + `autopsy_suite`.'
    },
    innovation: {
      openGap: 'Fixed staleness cap $\\Delta_{\\max}$ or fixed IS cap $C$ discards useful rollouts on slow-moving steps and under-protects fast-moving early RL steps.',
      microHypotheses: [
        'Test **KL-Gated Async Acceptance**: dynamically drop or down-weight stale trajectories only when empirical trajectory $D_{\\mathrm{KL}}(\\pi_{\\theta_t} \\| \\pi_{\\theta_{t-\\Delta}}) > \\delta_{\\mathrm{kl}}$, comparing accuracy vs GPU utilization against fixed $\\Delta=4$.'
      ],
      predictionPrompt: 'Predict why gating by *per-trajectory KL* preserves more usable straggler rollouts than a fixed step-lag cutoff $\\Delta_{\\max}$.'
    }
  },
  {
    id: 33,
    week: 17,
    pillar: 5,
    hours: 6,
    title: 'Beyond Softmax Attention: Mamba-2 (SSD), Gated DeltaNet, Titans/TTT & NSA',
    artifactIn: ['SequenceMixer interface (W2)', 'data_v1 (W3)', 'LMSE-120M-Base'],
    artifactOut: 'lmse/model/deltanet_ttt.py (plugged into SequenceMixer)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Softmax Attention achieves lossless associative recall across arbitrary distances by storing *every* past key-value ($O(L)$ memory, $O(L^2)$ prefill). Linear/Recurrent mixers compress history into fixed-size state $S_t$ ($O(1)$ decode memory, $O(L)$ prefill) — yet bump directly into a **finite state-capacity ceiling** unless memory is written/erased dynamically like online optimization or paired with Hybrid/Sparse attention.',
      failureOfPrior: 'Vanilla Linear Attention ($S_t = S_{t-1} + v_t k_t^\\top$) simply *adds* keys onto $S_t$ forever without erasure, causing severe interference/collision as soon as sequence length exceeds head state dimension $d_k$.'
    },
    deepTheory: {
      derivation: [
        '**Mamba-2 & Structured State Space Duality (SSD)**: A diagonal/scalar-decay SSM $h_t = a_t h_{t-1} + b_t x_t, \\; y_t = c_t^\\top h_t$ is mathematically **identical** to masked causal linear attention $Y = (L \\odot (Q K^\\top)) V$ where $L_{ij} = \\prod_{k=j+1}^i a_k$ is a 1-semiseparable decay mask! Chunking sequences into blocks converts slow sequential scans into fast Tensor Core matmuls.',
        '**Gated DeltaNet / RWKV-7 (Fast Weights as Online Gradient Descent)**: Instead of blindly adding $v_t k_t^\\top$, interpret matrix state $S_t \\in \\mathbb{R}^{d_v \\times d_k}$ as an associative memory minimizing instantaneous reconstruction loss $\\ell_t(S) = \\frac{1}{2}\\|S k_t - v_t\\|_2^2$. Taking 1 step of decayed gradient descent with learning rate $\\beta_t$ and forget gate $\\alpha_t$ yields the **Gated Delta Rule**: $S_t = \\alpha_t S_{t-1}(I - \\beta_t k_t k_t^\\top) + \\beta_t v_t k_t^\\top$. Notice the $(I - \\beta_t k_t k_t^\\top)$ Householder-like projection: it **selectively erases** the stale value currently bound to direction $k_t$ before writing $v_t$!',
        '**Test-Time Training (TTT) & Titans**: Push online optimization further by replacing linear matrix $S_t$ with a small **nonlinear 2-layer MLP memory** $M_t(k)$ updated by gradient descent (plus surprise-based momentum in Titans) *during forward inference*! **Native Sparse Attention (NSA, DeepSeek)**: Keep exact Softmax Attention while training hardware-aligned 3-branch sparsity end-to-end (coarse compressed tokens + dynamic Top-$k$ block selection + local sliding window).'
      ],
      equations: '$$\\text{Gated DeltaNet: } S_t = \\alpha_t S_{t-1}\\!\\left(I - \\beta_t k_t k_t^\\top\\right) + \\beta_t v_t k_t^\\top, \\qquad o_t = S_t q_t$$\n$$\\text{Chunkwise Parallel Form: } S_{[c+1]} = \\text{inter-chunk decay}(S_{[c]}) + \\text{intra-chunk WY-transform}(K_{[c]}, V_{[c]}, \\beta_{[c]})$$',
      assumptions: [
        { assumption: 'For any recurrent linear/delta state $S_t \\in \\mathbb{R}^{d \\times d}$, exact recall holds cleanly only while active distinct key-value associations $\\le O(d)$ (with normalized/near-orthogonal keys).', breaksWhen: 'In long-context **Multi-Query Associative Recall (MQAR)** or verbatim needle copying where distinct associations exceed state capacity $d$, pure recurrent mixers drop sharply unless interleaved with Softmax Attention layers (e.g., 3:1 Hybrid)!' },
        { assumption: 'Keys are L2-normalized ($\\|k_t\\|_2 = 1$) inside the Delta Rule so $(I - \\beta_t k_t k_t^\\top)$ has eigenvalues in $[1 - \\beta_t, 1]$ for $\\beta_t \\in [0, 2]$.', breaksWhen: 'Unnormalized keys with $\\|k_t\\|_2 > 1$ make $\\beta_t \\|k_t\\|_2^2 > 2$, causing exponential explosion of $S_t$!' }
      ],
      workedExample: 'Trace **selective overwrite** in DeltaNet with $d=2, \\alpha=1, \\beta=1$ and normalized keys $k_1 = [1, 0]^\\top, v_1 = [5, 0]^\\top$, followed later by updating the *same* key $k_2 = [1, 0]^\\top$ with new value $v_2 = [9, 0]^\\top$. Vanilla Linear Attention stores $S = v_1 k_1^\\top + v_2 k_2^\\top = [[14, 0],[0,0]]$ — querying $k_1$ wrongly returns $14$! DeltaNet applies $S_1(I - k_2 k_2^\\top) + v_2 k_2^\\top$: $(I - k_2 k_2^\\top)$ zeros out the old `[5, 0]` entry cleanly, storing exact `[[9, 0],[0,0]]`!',
      checkQuestion: 'Derive the Gated DeltaNet update directly from one step of decayed SGD on $\\mathcal{L}(S) = \\frac{1}{2}\\|S k_t - v_t\\|_2^2$, and explain why adding **Hybrid 3:1 (3 DeltaNet : 1 Softmax Attention)** beats both pure DeltaNet and pure Softmax Attention at 128K context.',
      checkAnswer: 'Gradient $\\nabla_S \\mathcal{L}(S) = (S k_t - v_t) k_t^\\top = S k_t k_t^\\top - v_t k_t^\\top$. Applying weight decay $\\alpha_t$ and step size $\\beta_t$: $S_t = \\alpha_t S_{t-1} - \\beta_t (\\alpha_t S_{t-1} k_t k_t^\\top - v_t k_t^\\top) = \\alpha_t S_{t-1}(I - \\beta_t k_t k_t^\\top) + \\beta_t v_t k_t^\\top$ (up to $\\alpha_t$ placement). A 3:1 Hybrid reduces total KV cache by $4\\times$ while using the 25% Softmax Attention layers for exact unbounded needle retrieval and the 75% DeltaNet layers for fast $O(L)$ state tracking and smoothing.'
    },
    research: {
      papers: ['mamba2', 'gated_deltanet', 'titans', 'nsa'],
      critiquePrompt: 'Synthesize Mamba-2 (Dao & Gu, 2024), Gated DeltaNet (Yang et al., 2025), Titans (Behrouz et al., 2025), and Native Sparse Attention (Yuan et al., 2025). Compare **state-compressed recurrence (DeltaNet/Titans)** vs **hardware-aligned sparse Softmax (NSA)**: on which task families (MQAR/needle retrieval, algorithmic state tracking like parity, and throughput at 128K) does each paradigm fundamentally win or lose?',
      sourceRefs: [
        { key: 'cs336', guide: 'Linear Attention, State Space Duality, and Hybrid Sequence Mixers.' },
        { key: 'deepseek_v3', guide: 'Compare MLA compression vs NSA trainable block-sparse attention.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/model/deltanet_ttt.py',
      spec: 'Implement `GatedDeltaNetMixer(SequenceMixer)` (plus optional `TTTLinearMixer` toggle) adhering strictly to the **W2 `SequenceMixer` interface**, and build a **3:1 Hybrid (`3 DeltaNet + 1 Softmax`)** model! Plug directly into `TransformerLM` and train/evaluate on `data_v1` (W3) AND an **MQAR (Multi-Query Associative Recall)** synthetic capacity stress test.',
      invariants: [
        'Stability bound: L2-normalized keys + $\\beta_t \\in (0, 1)$ keep state spectral norm bounded over $T=4096$ synthetic steps.',
        'Overwrite accuracy check: in a controlled 2-write key-overwrite unit test (`k->v1`, then `k->v2`), DeltaNet retrieves `v2` while vanilla linear attention fails.',
        'Recurrent vs chunk-parallel equivalence: sequential token-by-token recurrence matches chunked/parallel forward within `1e-4` (FP32).'
      ],
      snippet: `class GatedDeltaNetMixer(SequenceMixer):
    # Normalize q, k; compute alpha_t = sigmoid(g_t), beta_t = sigmoid(b_t)
    # State update: S = alpha_t * (S - (S @ k) @ (beta_t * k).T) + v @ (beta_t * k).T`
    },
    experimentation: {
      hypothesis: 'On MQAR as number of KV pairs scales past head state dimension $d_k$, Vanilla Linear Attention collapses first, Gated DeltaNet holds significantly longer via selective erasure, and a **3:1 Hybrid (DeltaNet + Softmax)** matches Pure Softmax recall while slashing KV-cache size $4\\times$ and beating Pure Softmax on `data_v1` BPB at matched params.',
      baselines: ['Pure Softmax Attention (`ckpt_v0`)', 'Vanilla Linear Attention', 'Pure Gated DeltaNet'],
      ablationMatrix: '1) Run MQAR capacity curve ($N_{\\mathrm{kv}} \\in \\{8, 16, 32, 64, 128\\}$ at $L=512$) across `{LinearAttn, GatedDeltaNet, Pure Softmax, Hybrid 3:1}`; 2) Train 25M-param `{Softmax, Pure DeltaNet, Hybrid 3:1}` on `data_v1` (30M tokens) and compare Val BPB + decode latency.',
      computeBudget: '1 GPU (~50 min across MQAR + `data_v1` runs).'
    },
    criticalEval: {
      checklist: [
        'Did you include `L2` normalization + short depthwise causal conv (`conv1d` kernel=4) as used in Mamba-2/DeltaNet, or clearly isolate their contribution vs the Delta Rule itself?',
        'Did you test MQAR at sequence lengths where $N_{\\mathrm{kv}} > d_{\\mathrm{head}}$ so you actually observe the memory-capacity phase cliff?',
        'Did you verify recurrent decode memory stays $O(1)$ per step for DeltaNet vs $O(T)$ for Softmax?'
      ],
      deliverable: 'MQAR capacity cliff curve + `data_v1` BPB vs KV-bytes comparison (`deltanet_ttt.py`).'
    },
    innovation: {
      openGap: 'Fixed 3:1 Hybrid layer schedules assign identical Softmax capacity regardless of input entropy or surprise.',
      microHypotheses: [
        'Implement a **Titans-style Surprise-Gated DeltaNet** where write step $\\beta_t$ is modulated by prediction error $\\|S_{t-1} k_t - v_t\\|_2$ (allocating stronger memory updates to surprising tokens and ignoring redundant filler), and test on MQAR + `data_v1`.'
      ],
      predictionPrompt: 'Predict whether surprise-modulated $\\beta_t$ reduces key-collision interference on noisy MQAR sequences padded with distractor tokens.'
    }
  },
  {
    id: 34,
    week: 17,
    pillar: 5,
    hours: 6,
    title: 'Beyond Token-by-Token CoT: MTP, Latent Reasoning (Recurrent-Depth), Diffusion LMs & Self-Play',
    artifactIn: ['serving_engine_v1 (W10)', 'ckpt_prm / TTC (W14)', 'SequenceMixer'],
    artifactOut: 'frontier_blocks (lmse/model/mtp_recurrent.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Standard LLMs embed three unchallenged bottlenecks: (1) 1-token myopic next-token loss, (2) forcing all multi-step reasoning through discrete surface English tokens (slow, leaky, irreversible), and (3) static curated datasets that run out of human data.',
      failureOfPrior: 'Single-token prediction under-trains planning representations; surface CoT wastes thousands of sequential decode steps on simple latent loops; naive recursive synthetic self-training without grounding suffers **Model Collapse**.'
    },
    deepTheory: {
      derivation: [
        '**Multi-Token Prediction (MTP, Gloeckle et al. / DeepSeek-V3)**: Predict $k$ future tokens simultaneously from shared trunk $h_t$ using sequential lightweight MTP heads ($\\mathcal{L}_{\\mathrm{MTP}} = \\sum_{i=1}^k \\lambda_i \\mathcal{L}_{\\mathrm{CE}}(x_{t+i} \\mid h_t, x_{t+1:t+i-1})$). MTP forces $h_t$ to encode medium-horizon planning features AND acts as an intrinsic **Self-Speculative Draft Head** inside `serving_engine_v1` with zero external draft model!',
        '**Latent Reasoning & Recurrent-Depth Transformers (COCONUT / Geiping et al., 2025)**: Instead of emitting $R$ discrete CoT tokens, loop a shared recurrent core block $s_t^{(r)} = F_{\\mathrm{core}}(s_t^{(r-1)}, e_t)$ for $R$ continuous latent iterations *before* projecting to logits! Test-time compute scales with **latent depth $R$** while keeping KV cache and output sequence length constant — enabling continuous parallel superposition of reasoning paths (BFS-like search in $\\mathbb{R}^d$).',
        '**Discrete Masked Diffusion LMs (MDLM / LLaDA)** & **Verifiable Self-Play**: LLaDA replaces causal left-to-right masking with random absorbing `[MASK]` corruption at noise level $t \\sim U(0,1)$ and optimizes the continuous-time **ELBO** $-\\mathbb{E}_t[\\frac{1}{t} \\sum_{i: x_i^{(t)}=\\mathrm{MASK}} \\log p_\\theta(x_i^0 \\mid x^{(t)})]$, generating tokens in parallel via iterative remasking! Meanwhile **Model Collapse** (Shumailov et al.) proves iterative synthetic training loses distribution tails *unless* filtered by a hard external verifier (**Absolute Zero / Prover-Verifier Self-Play**).'
      ],
      equations: '$$\\text{MTP: } \\mathcal{L} = \\sum_{k=1}^K \\gamma_k \\mathcal{L}_{\\mathrm{CE}}^{(k)}, \\qquad \\text{Recurrent Depth: } s^{(r)} = F_{\\mathrm{core}}(s^{(r-1)}, x_{\\mathrm{emb}}) \\quad (r=1\\dots R)$$\n$$\\text{Masked Diffusion ELBO (LLaDA): } \\mathcal{L}_{\\mathrm{MDLM}} \\le -\\mathbb{E}_{t \\sim U(0,1),\\, x_t \\sim q_t}\\!\\left[\\frac{1}{t} \\sum_{i \\in \\mathcal{M}_t} \\log p_\\theta(x_0^i \\mid x_t)\\right]$$',
      assumptions: [
        { assumption: 'For Recurrent-Depth blocks, fixed-point / stable residual dynamics prevent hidden state blow-up when increasing $R$ at test time beyond $R_{\\mathrm{train}}$.', breaksWhen: 'Training only at $R=2$ without randomizing $R_{\\mathrm{train}}$ or injecting $x_{\\mathrm{emb}}$ ("input injection") causes latent states to diverge off-manifold at $R=8\\text{–}16$!' },
        { assumption: 'In Self-Play (Absolute Zero), an external deterministic verifier (Python/Math interpreter) filters every self-proposed task & solution.', breaksWhen: 'Without a grounded verifier (or task-diversity regularizer), self-play collapses onto trivial tautologies ($1+1=2$) or hallucinates correlated errors (Model Collapse).' }
      ],
      workedExample: 'Compare test-time compute of **Explicit CoT** vs **Recurrent-Depth ($R$ loops)** on a $4$-layer recurrent core ($d=384$): Explicit CoT emitting 64 reasoning tokens requires 64 sequential decode passes AND expands the KV cache by 64 slots. Looping the recurrent core $R=8$ times at each step runs 32 layer evaluations *in latent space* with **1 token output and zero extra KV cache**, while letting all $d=384$ continuous channels carry soft multi-path hypotheses until projection!',
      checkQuestion: 'Explain the exact structural difference in **Gradient Flow & Conditioning** between **Causal Autoregressive LM** vs **Masked Diffusion LM (LLaDA)** — why can LLaDA reverse-solve "A is B, who is B?" (avoiding the Reversal Curse) natively?',
      checkAnswer: 'Causal AR models enforce $p(x_t | x_{<t})$ with a triangular attention mask, so tokens can never attend rightward; training on `"A is B"` never updates backward prediction of `"A"` given `"B"` ("Reversal Curse"). LLaDA uses **bidirectional full attention** over partially masked sequences $x_t$: when `"A"` is masked and `"B"` is unmasked at step $t$, the model directly learns $p(A \\mid \\text{"is B"})$ across all mask patterns!'
    },
    research: {
      papers: ['mtp', 'llada', 'coconut', 'recurrent_depth', 'absolute_zero'],
      critiquePrompt: 'Read Gloeckle et al. (2024, MTP), Geiping et al. (2025, Recurrent-Depth Latent Reasoning), Nie et al. (2025, LLaDA), and Zhao et al. (2025, Absolute Zero). Identify the fundamental trade-off between **Latent Reasoning (COCONUT / Recurrent-Depth)** and **Discrete CoT**: where does latent reasoning sacrifice interpretability, external tool invocation, and exact symbolic scratchpad capacity?',
      sourceRefs: [
        { key: 'deepseek_v3', guide: 'Section 2.4: Sequential Multi-Token Prediction (MTP) training + speculative decoding deployment.' },
        { key: 'cs336', guide: 'Frontier architectures & non-autoregressive / reasoning paradigms seminar.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/model/mtp_recurrent.py',
      spec: 'Choose and implement **Option A (MTP + Self-SpecDec)** OR **Option B (Recurrent-Depth Block + TTC curve)** — or both lightweight wrappers inside `lmse-lab/`: (A) Add a `k=2` MTP prediction head onto `TransformerLM` (`data_v1`) and benchmark Self-Speculative Decoding inside `serving_engine_v1` (W10); (B) Build a `RecurrentDepthLM` (Prelude → Recurrent Core looped $R \\sim \\mathrm{Poisson/Uniform}(1..4)$ during training → Coda) evaluated on a multi-hop graph reachability / parity / arithmetic task at $R \\in \\{1, 2, 4, 8, 16\\}$!',
      invariants: [
        'Input-injection stability (Recurrent): injecting `e_t` at every recurrent step prevents representation washout across $R=1..16$.',
        'MTP loss & speculative parity: `k=1` MTP head matches standard next-token CE, while `k=2` Self-SpecDec passes the exact rejection-sampling distribution check from S20.',
        'Recurrent compute scaling: at $R=1$ matches shallow baseline; accuracy on multi-hop reasoning strictly increases with $R$ on unseen depth.'
      ],
      snippet: `class RecurrentDepthBlock(nn.Module):
    def forward(self, e_input: torch.Tensor, n_loops: int) -> torch.Tensor:
        s = self.init_state(e_input)
        for _ in range(n_loops):
            s = self.core(torch.cat([s, e_input], dim=-1) if self.concat_in else s + e_input)
        return self.coda(s)`
    },
    experimentation: {
      hypothesis: 'A `RecurrentDepthLM` trained with randomized loop depth $R_{\\mathrm{train}} \\in [1, 4]$ generalizes out-of-distribution to deeper test loops $R_{\\mathrm{test}} \\in \\{8, 12\\}$ on multi-hop graph/state-tracking tasks without emitting CoT tokens; OR an `MTP-2` model matches single-token Val BPB on `data_v1` while unlocking $1.5\\times+$ Self-Speculative Decoding speedup with zero draft model.',
      baselines: ['Fixed-depth Transformer matched on training FLOPs (no recurrence)', 'Single-token head (`MTP-1`)'],
      ablationMatrix: 'Compare `{Fixed-Depth Baseline, RecurrentDepth (R=1,2,4,8,12)}` on 2-hop vs 6-hop synthetic reasoning; OR compare `{MTP-1, MTP-2, MTP-4}` on `data_v1` BPB + `serving_engine_v1` Self-SpecDec acceptance $\\alpha$. Bundle into `frontier_blocks`.',
      computeBudget: '1 GPU (~45–60 min).'
    },
    criticalEval: {
      checklist: [
        'For Recurrent-Depth: did you match the fixed-depth baseline on *training FLOPs* (not just parameter count, since looping $R=4$ costs $4\\times$ core FLOPs)?',
        'For Recurrent-Depth: did you test whether accuracy degrades or saturates beyond $R_{\\mathrm{test}} > 2 R_{\\mathrm{train}}$?',
        'For MTP: did you verify Self-Speculative Decoding acceptance $\\alpha$ with exact target verification?'
      ],
      deliverable: 'Recurrent-Depth Accuracy vs Latent Depth curve (or MTP Self-SpecDec benchmark) + `frontier_blocks`.'
    },
    innovation: {
      openGap: 'Recurrent-Depth loops *all* tokens for a uniform $R$ steps, wasting compute on trivial tokens (`"the"`, `"."`) just like non-adaptive TTC.',
      microHypotheses: [
        'Add a **Per-Token Adaptive Halting Gate** (ponder-cost / residual delta $\\|s^{(r)} - s^{(r-1)}\\| < \\epsilon$) to `RecurrentDepthBlock` and test whether easy tokens halt at $r=2$ while hard reasoning tokens continue to $r=8$.'
      ],
      predictionPrompt: 'Predict whether residual-change convergence $\\|s^{(r)} - s^{(r-1)}\\| < \\epsilon$ correlates with token difficulty on graph-reachability bottlenecks.'
    }
  }
);
