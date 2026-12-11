'use strict';

// Updated December 2026: 12 verified Frontier Model & Mechanism Autopsy Dossiers
// spanning 2024–2026 hardware–algorithm co-design, hybrid linear/sparse attention,
// conditional memory, native FP4, post-GRPO RL, and 100B block-diffusion LMs.
const FRONTIER_DOSSIERS = [
  {
    id: 'kimi-k2-k3',
    name: 'Kimi K2 (MuonClip) → Kimi Linear (KDA) → Kimi K3 (2.8T / 104B Active)',
    org: 'Moonshot AI',
    year: 2026,
    category: 'Pretraining & Co-Design',
    url: 'https://arxiv.org/abs/2607.24653',
    summary: 'Traces Moonshot AI’s complete 2025–2026 frontier arc: stabilizing 1T-parameter Muon pretraining via QK-Clip (Kimi K2, arXiv:2507.20534), inventing channel-wise Kimi Delta Attention (Kimi Linear, arXiv:2510.26692) and visual Agent Swarm (K2.5, arXiv:2602.02276), culminating in Kimi K3 (2.8T/104B active, KDA + Attention Residuals, 1M multimodal context).',
    architectureDiff: [
      'MuonClip (Kimi K2): pairs Newton-Schulz matrix steepest descent (Muon) with post-update QK-Clip rescaling on query/key projection weights whenever max attention logits exceed threshold τ, eliminating attention logit explosion at 1T scale.',
      'Kimi Delta Attention (KDA, arXiv:2510.26692): refines Gated DeltaNet from coarse head-wise decay to fine-grained channel-wise gating in a 3:1 KDA:MLA hybrid, beating full MLA across short, long, and RL regimes.',
      'Kimi K3 (arXiv:2607.24653): scales to 2.8T total / 104B active MoE combining KDA with Attention Residuals (AttnRes) to optimize cross-depth residual information flow across a native 1M-token multimodal context.'
    ],
    coDesignBottleneck: 'Standard Muon doubled token efficiency over AdamW but suffered catastrophic attention-logit spikes above 100B parameters; QK-Clip solved optimizer stability at 15.5T tokens with zero loss spikes, while 3:1 KDA:MLA cut KV-cache memory by ~75% and delivered up to 6× decode throughput at 1M context.',
    dataAndRlRecipe: 'K2: 15.5T tokens (zero spikes via MuonClip) -> large-scale synthetic agentic tool-use & joint RL; K2.5 (arXiv:2602.02276): native visual-agentic pretraining + Agent Swarm orchestration; K3: trillion-scale multimodal & long-horizon agentic RL.',
    quantitativeAudit: [
      'Kimi K2 (July 2025, arXiv:2507.20534): 1T total / 32B active MLA-MoE trained on 15.5T tokens with 0 loss spikes',
      'Kimi Linear (Oct 2025, arXiv:2510.26692): 48B total / 3B active 3:1 KDA:MLA achieves ~75% KV-cache reduction & up to 6× decode speedup at 1M context',
      'Kimi K3 (July 2026, arXiv:2607.24653): 2.8T total / 104B active MoE with native 1M multimodal context (text + vision)'
    ],
    openGaps: [
      'Exact theoretical interaction between Muon’s orthogonalized spectral updates, QK-Clip threshold τ, and μP width scaling when combined with KDA recurrent states.',
      'Serving & speculative-decoding state rollback complexity for 2.8T hybrid KDA + AttnRes backbones under multi-tenant prefix sharing.'
    ],
    linkedSessions: [8, 9, 10, 31, 33]
  },
  {
    id: 'gemma-4',
    name: 'Google Gemma 4 (2.3B–31B Dense & 26B-A4B MoE)',
    org: 'Google DeepMind',
    year: 2026,
    category: 'Pretraining & Post-Training',
    url: 'https://arxiv.org/abs/2607.02770',
    summary: 'Mid-2026 open-weight efficiency frontier spanning 2.3B–31B dense models and a 26B-A4B sparse MoE, introducing a unified encoder-free 12B multimodal backbone, native Thinking Mode, Proportional RoPE to 256K, and built-in draft/MTP decoding acceleration.',
    architectureDiff: [
      'Unified Encoder-Free Architecture (12B variant): removes separate vision/audio towers to ingest raw image patches and audio frames directly into one Transformer trunk.',
      'Dual-topology family: Dense (2.3B, 4.5B, 12B, 31B with 60 layers, d=5376, d_ff=21504, 262K vocab) alongside a 26B total / ~3.8B–4B active MoE for high-throughput edge/server deployment.',
      'Alternating local sliding-window + global full GQA layers with QK-Norm, pre+post RMSNorm, Proportional/Dual RoPE to 256K context, and integrated Thinking Mode + auxiliary draft components.'
    ],
    coDesignBottleneck: 'Attacks both the edge KV-cache wall (via alternating local/global GQA) and multimodal pipeline fragmentation (eliminating separate ViT/audio encoder bottlenecks in the 12B encoder-free architecture) while keeping active FLOPs at 4B in the 26B MoE.',
    dataAndRlRecipe: 'Massive multilingual + native multimodal pretraining (262K vocab) -> Thinking Mode post-training enabling explicit internal reasoning traces for STEM, AIME, and LiveCodeBench alongside fast non-thinking paths.',
    quantitativeAudit: [
      'Flagship Dense 31B: 60 layers, d_model=5,376, d_ff=21,504, 262,144 vocabulary, 256K context window',
      'Sparse MoE Variant: ~26B total / ~3.8B–4B active parameters (~6.5× sparsity) targeting single-GPU high-batch serving',
      '12B Encoder-Free variant proves raw-patch/audio unified ingestion can match separate ~550M vision-encoder towers'
    ],
    openGaps: [
      'Exact scaling crossover where unified encoder-free raw-patch ingestion beats dedicated ViT/audio encoders on dense OCR and fine-grained video understanding.',
      'Optimal local-to-global sliding-window ratio when long-horizon Thinking Mode reasoning exceeds 64K tokens.'
    ],
    linkedSessions: [3, 4, 19, 20, 31]
  },
  {
    id: 'nemotron-3-super',
    name: 'NVIDIA Nemotron 3 Super (120B-A12B): LatentMoE, Mamba-2 & Native NVFP4',
    org: 'NVIDIA Research',
    year: 2026,
    category: 'Pretraining & Co-Design',
    url: 'https://arxiv.org/abs/2604.12374',
    summary: 'April 2026 open-science milestone: 120B total / 12B active Mamba-2 + Attention hybrid natively pre-trained from step 0 in 4-bit NVFP4 on 25T tokens, introducing LatentMoE (~4× expert routing compression) and built-in MTP for 1M-context agentic reasoning.',
    architectureDiff: [
      'LatentMoE: projects token hidden states into a ~4× compressed latent subspace BEFORE routing and expert FFN computation, cutting expert weight loads and All-to-All communication so capacity can scale to 512 fine-grained experts without an MoE memory tax.',
      'Hybrid Mamba-2 + Sparse Attention + MoE interleaving delivering linear-time state updates across a 1M-token context window.',
      'Native NVFP4 Pretraining from gradient step 0 (leveraging Blackwell FP4 Tensor Cores) paired with embedded Multi-Token Prediction (MTP) layers for zero-external-draft speculative decoding.'
    ],
    coDesignBottleneck: 'Attacks the two dominant 2026 hardware walls simultaneously: (1) HBM bandwidth & EP All-to-All traffic in fine-grained MoEs (via LatentMoE compression), and (2) Tensor Core arithmetic density (via native NVFP4 pretraining), achieving up to 2.2× throughput over gpt-oss-120b and 7.5× over Qwen3.5-122B.',
    dataAndRlRecipe: '25T tokens natively in NVFP4 (with open-sourced Nemotron-Pretraining-Specialized-v1.1 & NeMo-Run recipes) -> multi-stage verifiable RL across dozens of agentic/coding/reasoning environments + On-Policy Distillation (OPD).',
    quantitativeAudit: [
      'Total / Active Params: 120B / 12B (10× sparsity) with LatentMoE enabling up to 512 fine-grained experts',
      'Pretraining Precision & Scale: Native NVFP4 from step 0 across 25 trillion tokens; 1M context verified on RULER',
      'Serving Throughput: up to 2.2× vs gpt-oss-120b and up to 7.5× vs Qwen3.5-122B at comparable accuracy'
    ],
    openGaps: [
      'Quantifying representational capacity loss of LatentMoE’s 4× bottleneck projection on rare factual recall vs full-dimension DeepSeekMoE or Engram lookup tables.',
      'Stability boundaries of native NVFP4 during long-horizon off-policy RLVR updates where small logit shifts alter importance-sampling ratios.'
    ],
    linkedSessions: [10, 18, 20, 31, 33, 34]
  },
  {
    id: 'glm5-async-rl',
    name: 'GLM-5 (744B-A40B): Agentic Engineering, DSA & Async RL (`slime`)',
    org: 'Zhipu AI & Tsinghua University',
    year: 2026,
    category: 'Agentic RL & Systems',
    url: 'https://arxiv.org/abs/2602.15763',
    summary: 'Titled "GLM-5: from Vibe Coding to Agentic Engineering" (Feb 2026): scales an open 744B/40B-active MoE adopting DeepSeek Sparse Attention (DSA) and introduces `slime` — a fully asynchronous RL infrastructure decoupling rollout generation from policy updates for long-horizon software engineering.',
    architectureDiff: [
      '744B total / 40B active MoE backbone integrating DeepSeek Sparse Attention (DSA) to slash quadratic attention costs across long multi-file coding trajectories.',
      'Decoupled Asynchronous RL (`slime`): physically separates trajectory rollout actors (executing slow docker/shell/test environments) from gradient-update learners to eliminate synchronous cluster idle bubbles.',
      'Asynchronous Agentic RL algorithms engineered specifically to stay stable under off-policy policy lag Δ during multi-turn repo-scale tool execution.'
    ],
    coDesignBottleneck: 'In synchronous RLVR, 1 slow 50-turn coding trajectory straggler stalls hundreds of GPUs waiting at the barrier; `slime` converts agent RL into a continuous asynchronous producer–consumer stream while DSA prevents 128K–1M agent context histories from saturating HBM.',
    dataAndRlRecipe: 'Large-scale pretraining + dedicated agentic/long-context midtraining -> SFT + asynchronous multi-environment RL across verifiable Agentic, Reasoning, and Coding (ARC) tasks.',
    quantitativeAudit: [
      'Scale: 744B total / 40B active MoE (~18.6× sparsity) continuing the GLM-4.5 (arXiv:2508.06471) ARC lineage',
      'Cross-lab architectural convergence: validates DeepSeek Sparse Attention (DSA) as a portable, general-purpose sparse attention primitive beyond DeepSeek’s own stack',
      'Eliminates straggler-induced GPU underutilization in multi-turn coding/terminal sandboxes via decoupled `slime` async RL'
    ],
    openGaps: [
      'Exact staleness tolerance boundary Δ_max where asynchronous off-policy trajectories degrade long-horizon tool-use calibration or trigger entropy collapse.',
      'Credit assignment across 30+ turn coding trajectories when a single early bash mistake causes a delayed test failure 20 turns later.'
    ],
    linkedSessions: [26, 29, 30, 31, 32]
  },
  {
    id: 'deepseek-mhc-engram',
    name: 'DeepSeek 2025–2026 Trilogy: V3.2 (DSA), mHC & Engram Conditional Memory',
    org: 'DeepSeek-AI & Peking University',
    year: 2026,
    category: 'Breakthrough Architectures',
    url: 'https://arxiv.org/abs/2601.07372',
    summary: 'DeepSeek’s three foundational 2025–2026 structural breakthroughs: DeepSeek-V3.2’s Lightning-Indexed Sparse Attention (arXiv:2512.02556), Manifold-Constrained Hyper-Connections on the Birkhoff Polytope (mHC, arXiv:2512.24880), and Engram O(1) Conditional Memory (arXiv:2601.07372).',
    architectureDiff: [
      'DeepSeek-V3.2 DSA (arXiv:2512.02556): adds a lightweight Lightning Indexer scoring query–key relevance I_{t,s} to feed fine-grained Top-k tokens into FlashMLA/DeepGEMM.',
      'mHC (arXiv:2512.24880): expands the single residual stream into multi-stream Hyper-Connections while projecting mixing matrices onto the Birkhoff polytope (doubly stochastic matrices) to strictly preserve identity-mapping stability at scale.',
      'Engram (arXiv:2601.07372): introduces Conditional Memory as a second axis of sparsity orthogonal to MoE — O(1) modernized N-gram lookup tables contextually gated into early hidden states, freeing early layers from simulating static factual recall.'
    ],
    coDesignBottleneck: 'Unconstrained Hyper-Connections diverged at scale (mHC fixes this with doubly stochastic manifold projection + fused DualPipe recomputation), while MoEs wasted active GPU FLOPs reconstructing static entities (Engram offloads giant deterministic N-gram tables to cheap CPU DRAM / CXL host memory via runtime prefetching with negligible GPU throughput overhead).',
    dataAndRlRecipe: 'Engram formalizes a U-shaped Sparsity Allocation Scaling Law splitting a fixed parameter budget between neural compute (MoE) and static lookup memory (Engram); DeepSeek-V3.2 pairs DSA with large-scale agentic task synthesis & scalable RL (V3.2-Speciale).',
    quantitativeAudit: [
      'Engram-27B vs strict iso-param / iso-FLOP MoE baseline: MMLU +3.4, CMMLU +4.0, BBH +5.0, ARC-C +3.7, HumanEval +3.0, MATH +2.4',
      'Long-context surprise: Multi-Query NIAH jumped from 84.2 → 97.0 because offloading static lookups frees early attention depth for reasoning',
      'mHC restores stable residual norm propagation across deep networks while preserving multi-stream representational gains'
    ],
    openGaps: [
      'Combining all three primitives (DSA + mHC + Engram) inside a single trillion-parameter model: how does Engram’s CPU-offloaded table prefetching interact with async RL rollout clusters and Speculative Decoding?',
      'Updating or unlearning static facts stored inside Engram N-gram tables post-training without catastrophic interference in gated fusion layers.'
    ],
    linkedSessions: [9, 10, 11, 13, 31, 33]
  },
  {
    id: 'qwen3',
    name: 'Qwen3 → Qwen3.5 & Qwen3-Coder-Next (3:1 GDN Hybrid · 80B-A3B / 397B-A17B)',
    org: 'Alibaba Qwen Team',
    year: 2026,
    category: 'Pretraining & Post-Training',
    url: 'https://arxiv.org/abs/2603.00729',
    summary: 'Tracks Qwen’s dramatic 2025→2026 architectural leap: from Qwen3’s 36T-token GQA + QK-Norm & Hybrid Thinking (arXiv:2505.09388) to Qwen3-Next / Qwen3.5 (397B-A17B) & Qwen3-Coder-Next (80B-A3B, arXiv:2603.00729) built on 3:1 Gated DeltaNet + Full Attention ultra-sparse MoE.',
    architectureDiff: [
      'Qwen3 (May 2025, arXiv:2505.09388): pure GQA + QK-Norm (0.6B–235B-A22B) introducing unified /think vs /no_think budget control inside one model + On-Policy Distillation.',
      'Qwen3-Next / Qwen3.5 / Coder-Next (2026): pivots 75% of layers (3:1 ratio) to Gated DeltaNet (linear-time O(1) recurrent state) interleaved with 25% Full Gated Softmax Attention layers.',
      'Ultra-sparse MoE scaling: Qwen3-Coder-Next activates only 3B out of 80B parameters (26.7× sparsity!), while Qwen3.5-397B-A17B & Qwen3.5-Omni (arXiv:2604.15804, Thinker-Talker MoE) push native 256K–1M multimodal agentic workflows.'
    ],
    coDesignBottleneck: 'Qwen3 prioritized universal GQA kernel velocity; by 2026, multi-turn 256K coding agents hit a hard KV-cache & active-FLOP wall, prompting Qwen3-Next/3.5 to adopt 3:1 Gated DeltaNet + 3B-active MoE so local & cloud coding agents run at extreme throughput while preserving exact retrieval.',
    dataAndRlRecipe: 'Qwen3: 36T tokens (119 languages) + 4-stage Thinking Fusion & On-Policy Distillation. Qwen3-Coder-Next (arXiv:2603.00729): large-scale synthetic verifiable coding tasks (`SWE-universe`) + executable sandbox RL directly on compiler/unit-test feedback loops.',
    quantitativeAudit: [
      'Qwen3-Coder-Next (arXiv:2603.00729): 80B total / 3B active (A3B) clears >70% on SWE-Bench Verified with standard SWE-Agent scaffolds',
      'Qwen3.5-397B-A17B matches or exceeds earlier >1T dense/MoE flagships at a fraction of active compute',
      'On-Policy Distillation (Qwen3) achieves ~10× compute efficiency over pure RLVR for 0.6B–8B dense students'
    ],
    openGaps: [
      'Quantifying exact recall degradation of 3:1 Gated DeltaNet vs full attention on dense multi-file cross-reference bugs beyond 256K tokens.',
      'How agentic midtraining (injecting hundreds of billions of synthetic trajectories before RL) trades off against general world knowledge.'
    ],
    linkedSessions: [3, 12, 19, 27, 30, 31, 33]
  },
  {
    id: 'gspo-cispo-rlvr',
    name: 'Post-GRPO Scaling RL: GSPO (Qwen3) & CISPO (MiniMax-M1)',
    org: 'Alibaba Qwen / MiniMax',
    year: 2025,
    category: 'Reasoning & RLVR',
    url: 'https://arxiv.org/abs/2507.18071',
    summary: 'Solves the two fatal scaling instabilities of vanilla token-level GRPO on massive MoE and 1M-context reasoning models: GSPO moves importance sampling to the sequence level (arXiv:2507.18071), while CISPO clips importance weights rather than token gradients (MiniMax-M1, arXiv:2506.13585).',
    architectureDiff: [
      'GSPO (Group Sequence Policy Optimization, arXiv:2507.18071): replaces token-level importance ratios r_{i,t} with length-normalized sequence-level importance ratios s_i(θ) = (π_θ(y_i|x) / π_old(y_i|x))^{1/|y_i|}, aligning optimization granularity with sequence-level verifiable rewards.',
      'CISPO (Clipped Importance Sampling Policy Optimization, arXiv:2506.13585): clips the detached importance-sampling weight itself instead of zeroing out gradients via PPO/GRPO min-clipping, preserving gradient signal on rare reflective tokens ("Wait", "However") that drive long-CoT breakthroughs.',
      'MiniMax-M1 pairs CISPO with a 456B/45.9B-active MoE + Lightning Attention hybrid supporting native 1M-token test-time reasoning.'
    ],
    coDesignBottleneck: 'In giant sparse MoEs, tiny weight updates flip discrete Top-K expert routing on individual tokens, causing wild token-level importance ratio spikes under vanilla GRPO that trigger catastrophic training collapse; GSPO’s sequence-level geometric mean smooths out per-token MoE routing jitter without requiring brittle routing-replay hacks.',
    dataAndRlRecipe: 'GSPO powered Qwen3’s large-scale MoE RL scaling; MiniMax-M1 ran full-scale CISPO RLVR across math, code, and software engineering environments at a fraction of expected cluster compute cost.',
    quantitativeAudit: [
      'GSPO eliminates MoE RL collapse where vanilla GRPO diverges mid-training, delivering faster and higher final RL reward per rollout FLOP',
      'CISPO preserves gradient updates on low-probability reflection tokens that PPO/GRPO clipping systematically discards',
      'MiniMax-M1 (arXiv:2506.13585): 456B total / 45.9B active Lightning-Attention MoE with native 1M context window'
    ],
    openGaps: [
      'Combining GSPO’s sequence-level ratio with multi-turn Agentic RL where trajectories interleave environment observations of vastly differing lengths.',
      'Theoretical bias–variance analysis of CISPO vs TIS (Truncated Importance Sampling) under extreme asynchronous policy staleness Δ ≥ 4.'
    ],
    linkedSessions: [25, 26, 27, 32]
  },
  {
    id: 'deepseek-v3',
    name: 'DeepSeek-V3 (671B / 37B Active · Foundational Co-Design Baseline)',
    org: 'DeepSeek-AI',
    year: 2024,
    category: 'Pretraining & Co-Design',
    url: 'https://arxiv.org/abs/2412.19437',
    summary: 'The canonical open blueprint for modern hardware–algorithm co-design: uniting MLA, Auxiliary-Loss-Free Fine-Grained MoE, sequential Multi-Token Prediction, FP8 blockwise mixed precision, and DualPipe to train a 671B model in 2.788M H800 GPU-hours.',
    architectureDiff: [
      'Multi-Head Latent Attention (MLA): compresses KV states into d_c=512 latent + d_r=64 decoupled RoPE key, absorbing W^{UK} and W^{UV} into W^Q/W^O during decode (~93% KV-cache reduction vs MHA).',
      'DeepSeekMoE (256 routed + 1 shared expert, Top-8 active, 37B active params/token) replacing dense FFN with fine-grained expert routing.',
      'Auxiliary-Loss-Free Load Balancing: injects dynamic bias b_e strictly into Top-K selection while keeping gating weights pure, plus tiny 1e-4 sequence-wise balance guard.',
      'Sequential Multi-Token Prediction (MTP, depth 1): predicts t+2 token conditioned on trunk state + true t+1 embedding, reused at inference for self-speculative decoding.'
    ],
    coDesignBottleneck: 'Designed specifically around H800 NVLink bandwidth limits (400 GB/s vs H100 900 GB/s): DualPipe overlaps EP64 All-to-All dispatch/combine completely inside bidirectional 1F1B chunks, while fine-grained FP8 (1x128 activation tiles, 128x128 weight blocks, periodic FP32 Wgrad accumulation) doubles Tensor Core compute without activation outlier collapse.',
    dataAndRlRecipe: '14.8T multilingual/code/math tokens -> 2-stage YaRN context extension (4K -> 32K -> 128K) -> R1-distilled reasoning & general post-training -> later extended by DeepSeek-V3.2 (DSA) in Dec 2025.',
    quantitativeAudit: [
      'Total / Active Params: 671B / 37B (18.1× sparsity ratio)',
      'KV Cache Footprint (BF16, 61 layers): ~70 KB/token (~8.7 GB at 128K context, B=1)',
      'Compute Budget: ~3.3e24 FLOPs across 2.788M H800 hours (~327 TFLOP/s sustained/GPU, ~22% FP8 peak)',
      'Reported Final Training Cost (excluding prior ablations): ~$5.58M at $2/H800-hr'
    ],
    openGaps: [
      'MLA matrix absorption increases compute FLOPs during prefill vs GQA; 2025–2026 successors responded with DSA (V3.2) and 3:1 KDA:MLA (Kimi Linear).',
      'MTP depth > 1 acceptance rate drops quickly outside boilerplate/code; adaptive MTP depth remains under-explored.',
      'Undisclosed: exact domain mix ratios, number of discarded failed runs before final 14.8T run, and exact FP8 divergence recovery heuristics.'
    ],
    linkedSessions: [9, 10, 18, 31, 34]
  },
  {
    id: 'deepseek-r1',
    name: 'DeepSeek-R1 & R1-Zero (The RLVR Catalyst)',
    org: 'DeepSeek-AI',
    year: 2025,
    category: 'Reasoning & RLVR',
    url: 'https://arxiv.org/abs/2501.12948',
    summary: 'Demonstrated that pure verifiable RL (GRPO on R1-Zero) induces emergent long-CoT self-verification and backtracking without human reasoning labels, sparking the 2025–2026 RLVR wave (DAPO, Dr. GRPO, GSPO, CISPO, and asynchronous Agentic RL).',
    architectureDiff: [
      'Identical base architecture to DeepSeek-V3 (671B/37B MLA+MoE); breakthrough sits entirely in the RLVR post-training pipeline and verifiable reward design.',
      'R1-Zero eliminates SFT completely and applies GRPO directly onto V3-Base using deterministic math/code accuracy + strict <think>/<answer> format rewards.',
      'Full R1 adds thousands of curated Cold-Start CoT traces before RLVR, adds language-consistency reward, and distills 800K verified traces into 1.5B–70B dense models.'
    ],
    coDesignBottleneck: 'Critic-free GRPO removed the 671B Value Network required by PPO (saving >1.5 TB optimizer/weight memory), while 16K–64K RL rollouts exposed rollout straggler bubbles and MoE routing instability — directly motivating 2025–2026 follow-ups (GSPO, CISPO, and `slime`/LoongSage async RL).',
    dataAndRlRecipe: 'Stage 1: Cold-Start Long-CoT SFT -> Stage 2: Reasoning RLVR (GRPO + lang consistency) -> Stage 3: 600K Reasoning Rejection Sampling + 200K General SFT -> Stage 4: Mixed RLVR (reasoning) + RLHF (helpfulness/safety).',
    quantitativeAudit: [
      'AIME 2024 pass@1: 71.0% (R1-Zero) -> 79.8% (R1), maj@64 reaching 86.7%',
      'Distillation surprise: R1-Distill-Qwen-7B (55.5% AIME) far exceeds pure-RL on Qwen-32B-Zero (47.0%)',
      'Explicitly reported Failed Attempts: Step-level PRM & MCTS hit search-space explosion and reward hacking at scale'
    ],
    openGaps: [
      'Overthinking as a credence good (late-2026 studies show max-effort thinking burns redundant verification tokens across multi-turn agent loops without proportional gains).',
      'Unfaithful Chain-of-Thought: models can steer reasoning post-hoc around hidden prompt hints without verbalizing the real causal factor.',
      'Weak transfer of R1-Zero pure RL to small (<3B) models vs strong-to-weak On-Policy Distillation.'
    ],
    linkedSessions: [25, 26, 27, 28, 32]
  },
  {
    id: 'deltanet-titans',
    name: 'Linear Attention Evolution: Gated DeltaNet, KDA, Titans/TTT & Sparse State Expansion',
    org: 'MIT / NVIDIA / Google / Moonshot / Qwen',
    year: 2026,
    category: 'Breakthrough Sequence Mixers',
    url: 'https://arxiv.org/abs/2412.06464',
    summary: 'Tracks how recurrent linear attention crossed from academic benchmarks into 2026 trillion-parameter production: Gated DeltaNet (arXiv:2412.06464) → Qwen3.5/Coder-Next (3:1 GDN hybrid) & Kimi Linear/K3 (channel-wise KDA, arXiv:2510.26692), alongside Titans/TTT neural memory and 2026 Sparse State Expansion (SSE).',
    architectureDiff: [
      'Gated DeltaNet: S_t = α_t S_{t-1}(I - β_t k_t k_t^T) + β_t v_t k_t^T — combines exponential decay α_t with Householder key erasure; KDA upgrades scalar head-wise α_t to channel-wise diagonal gating.',
      'TTT / Titans: replaces linear matrix state S_t with a 2-layer nonlinear MLP updated via mini-batch gradient descent (+ surprise-based momentum) during inference.',
      '2026 Sparse State Expansion (SSE): uses row-sparse top-k state routing across multiple memory partitions to decouple recurrent state capacity from parameter size, closing the reasoning/AIME gap.'
    ],
    coDesignBottleneck: 'Eliminates O(L) KV-cache explosion and O(L^2) prefill while keeping Tensor Core utilization high via chunkwise WY-representation / SSD block matmuls; 2026 frontier labs converged on 3:1 Hybrids (75% GDN/KDA/Mamba-2 + 25% Full Softmax Attention) as the Pareto winner.',
    dataAndRlRecipe: 'Drop-in SequenceMixer inside Pre-Norm SwiGLU/MoE blocks (requiring L2-normalized Q/K and short causal conv1d); proven at 80B–2.8T scale across MQAR, RULER 1M, SWE-Bench, and long-CoT RL.',
    quantitativeAudit: [
      'Decode State Memory: constant O(d_k * d_v) per linear layer regardless of sequence length (~75% total KV-cache reduction in 3:1 hybrids at 1M context)',
      'Production proof (2026): powers Qwen3-Coder-Next (80B-A3B), Qwen3.5 (397B-A17B), Kimi Linear (48B-A3B), and Kimi K3 (2.8T-A104B)',
      'Chunkwise Triton kernels (FLA library) surpass FlashAttention prefill throughput beyond L ~ 4K–8K and reach up to 6× decode speedup at 1M'
    ],
    openGaps: [
      'Exact theoretical capacity scaling of nonlinear Titans/TTT & Sparse State Expansion (SSE) vs 3:1 Hybrid Softmax layers at 1M+ tokens.',
      'Speculative Decoding & tree-attention verification over recurrent states S_t (rolling back rejected draft branches requires lightweight state snapshots or reversible updates).'
    ],
    linkedSessions: [3, 33]
  },
  {
    id: 'nsa-moba',
    name: 'The Sparse Attention Frontier: NSA, MoBA, DeepSeek DSA & Log-Linear LLSA',
    org: 'DeepSeek-AI / Moonshot AI / Open Research',
    year: 2026,
    category: 'Breakthrough Sparse Attention',
    url: 'https://arxiv.org/abs/2502.11089',
    summary: 'Maps the 2025–2026 evolution of hardware-aligned trainable sparse attention: from GQA-block Native Sparse Attention (NSA, arXiv:2502.11089) & MoBA to production DeepSeek Sparse Attention (DSA + Lightning Indexer in V3.2 & GLM-5) and hierarchical Log-Linear Sparse Attention (LLSA).',
    architectureDiff: [
      'NSA (arXiv:2502.11089): learnable 3-branch sum of (1) compressed coarse blocks, (2) Top-k selected fine blocks shared across every query head in a GQA group, and (3) local sliding window.',
      'DeepSeek Sparse Attention (DSA, arXiv:2512.02556): introduces a dedicated lightweight Lightning Indexer scoring token-pair relevance I_{t,s} followed by fine-grained Top-k KV selection integrated natively into FlashMLA/DeepGEMM — adopted in both DeepSeek-V3.2 and GLM-5.',
      'Log-Linear Sparse Attention (LLSA, 2026): replaces flat single-level Top-k selection (which itself hits quadratic O(L^2) scoring overhead at 1M+ length) with hierarchical multi-level Top-k routing achieving O(L log L) complexity.'
    ],
    coDesignBottleneck: 'Early post-hoc sparse methods picked scattered tokens that ruined coalesced HBM loads; NSA aligned sparsity to contiguous SRAM GQA blocks, DSA solved MLA compatibility via Lightning Indexer + FlashMLA, and LLSA attacked the remaining quadratic indexer bottleneck at million-token lengths.',
    dataAndRlRecipe: 'Pretrained and midtrained end-to-end (eliminating post-hoc approximation gaps) across 64K–1M long-context & multi-file coding/agentic RL workloads.',
    quantitativeAudit: [
      'NSA at 64K context: ~9.0× forward, ~6.0× backward, ~11.6× decode wall-clock speedup vs FlashAttention-2 with equal or higher accuracy',
      'DSA deployed in production at 671B–744B scale across both DeepSeek-V3.2 (arXiv:2512.02556) and Zhipu GLM-5 (arXiv:2602.15763)',
      'Systematic 2025–2026 "Sparse Frontier" evaluations show dynamic block/indexer routing dominates static attention-sink or sliding windows on needle retrieval'
    ],
    openGaps: [
      'Head-to-head iso-FLOP Pareto curve at 1M tokens: pure MLA + DSA (DeepSeek-V3.2 / GLM-5) vs 3:1 Linear-Attention Hybrids (Qwen3.5 / Kimi K3 / Nemotron 3).',
      'Adaptive per-layer, per-query sparsity budget k(x) learned jointly during test-time reasoning.'
    ],
    linkedSessions: [15, 31, 33]
  },
  {
    id: 'llada-latent',
    name: 'LLaDA 2.0 (100B Block Diffusion), Block-Hybrid dLLMs & Latent Reasoning',
    org: 'Ant Group / Renmin Univ. / UMD / Meta FAIR',
    year: 2026,
    category: 'Non-Autoregressive & Latent Frontiers',
    url: 'https://arxiv.org/abs/2512.15745',
    summary: 'Follows discrete Diffusion LMs from 8B proof-of-concept (LLaDA, arXiv:2502.09992) to 100B MoE scale (LLaDA 2.0, arXiv:2512.15745) via 3-phase Block-Diffusion WSD AR-conversion, 2026 Block-Hybrid/SparseD dLLMs (dQwen3.5, arXiv:2609.20751), and continuous Recurrent-Depth latent reasoning.',
    architectureDiff: [
      'LLaDA 2.0 (arXiv:2512.15745): scales Masked Diffusion LMs to 16B-mini and 100B-flash sparse MoEs by converting pretrained AR models via a 3-phase Block-Level WSD schedule (progressive block warmup -> full-sequence diffusion stable -> compact block decay).',
      'Block-Hybrid dLLMs & SparseD (2026): retrofits linear attention over past blocks while keeping exact bidirectional softmax strictly inside the active parallel-denoising block (e.g., dQwen3.5, arXiv:2609.20751) and reuses head-consistent sparsity after early critical denoising steps.',
      'Recurrent-Depth / COCONUT: decouples reasoning compute steps R from discrete output tokens by looping a shared latent Transformer core R times with constant KV footprint.'
    ],
    coDesignBottleneck: 'Pure full-sequence bidirectional diffusion broke prefix KV caching; Block Diffusion maps directly onto existing serving primitives like SGLang Chunked-Prefill so completed prefix blocks stay cached while the active block denoises tokens in parallel (yielding up to ~1.7×–3× throughput gains without an external draft model).',
    dataAndRlRecipe: 'LLaDA 2.0: AR weight inheritance -> 3-phase Block-Level WSD conversion -> SFT & DPO alignment; Block-Hybrid retrofit (e.g. dQwen3.5) converts hybrid AR backbones in ~60 GPU-hours; Recurrent-Depth samples randomized training loop depths R ~ Poisson/LogNormal.',
    quantitativeAudit: [
      'LLaDA 2.0-flash (arXiv:2512.15745): first 100B-parameter sparse MoE discrete diffusion LM with day-0 SGLang / dInfer KV-cached block serving',
      'Block-Hybrid retrofitting preserves coding/math accuracy with ~1.7× decoding speedup after minimal (~60h) post-training conversion',
      'Recurrent-Depth 3.5B scales smoothly across R=1..32 latent steps on math/coding with constant KV-cache footprint'
    ],
    openGaps: [
      'Scaling verifiable RLVR (GRPO/GSPO) cleanly onto 100B Block-Diffusion LMs where exact sequence log-likelihood requires multi-step denoising trajectory ELBO approximations.',
      'Optimal hybrid boundary between parallel block-diffusion text drafting, continuous latent loops, and explicit verifiable CoT / tool execution.'
    ],
    linkedSessions: [28, 34]
  }
];
