'use strict';

const FRONTIER_DOSSIERS = [
  {
    id: 'deepseek-v3',
    name: 'DeepSeek-V3 (671B / 37B Active)',
    org: 'DeepSeek-AI',
    year: 2024,
    category: 'Pretraining & Co-Design',
    url: 'https://arxiv.org/abs/2412.19437',
    summary: 'Full-stack hardware–algorithm co-design uniting MLA, Auxiliary-Loss-Free Fine-Grained MoE, sequential Multi-Token Prediction, FP8 blockwise mixed precision, and DualPipe to train a frontier model in 2.788M H800 GPU-hours.',
    architectureDiff: [
      'Multi-Head Latent Attention (MLA): compresses KV states into d_c=512 latent + d_r=64 decoupled RoPE key, absorbing W^{UK} and W^{UV} into W^Q/W^O during decode (~93% KV-cache reduction vs MHA).',
      'DeepSeekMoE (256 routed + 1 shared expert, Top-8 active, 37B active params/token) replacing dense FFN with fine-grained expert routing.',
      'Auxiliary-Loss-Free Load Balancing: injects dynamic bias b_e strictly into Top-K selection while keeping gating weights pure, plus tiny 1e-4 sequence-wise balance guard.',
      'Sequential Multi-Token Prediction (MTP, depth 1): predicts t+2 token conditioned on trunk state + true t+1 embedding, reused at inference for self-speculative decoding.'
    ],
    coDesignBottleneck: 'Designed specifically around H800 NVLink bandwidth limits (400 GB/s vs H100 900 GB/s): DualPipe overlaps EP64 All-to-All dispatch/combine completely inside bidirectional 1F1B chunks, while fine-grained FP8 (1x128 activation tiles, 128x128 weight blocks, periodic FP32 Wgrad accumulation) doubles Tensor Core compute without activation outlier collapse.',
    dataAndRlRecipe: '14.8T multilingual/code/math tokens -> 2-stage YaRN context extension (4K -> 32K -> 128K) -> R1-distilled reasoning & general post-training.',
    quantitativeAudit: [
      'Total / Active Params: 671B / 37B (18.1x sparsity ratio)',
      'KV Cache Footprint (BF16, 61 layers): ~70 KB/token (~8.7 GB at 128K context, B=1)',
      'Compute Budget: ~3.3e24 FLOPs across 2.788M H800 hours (~327 TFLOP/s sustained/GPU, ~22% FP8 peak)',
      'Reported Final Training Cost (excluding prior ablations): ~$5.58M at $2/H800-hr'
    ],
    openGaps: [
      'MLA matrix absorption increases compute FLOPs during prefill vs GQA; optimal threshold between MLA and Hybrid Sliding-Window GQA under batch-1 edge serving remains open.',
      'MTP depth > 1 acceptance rate drops quickly outside boilerplate/code; adaptive MTP depth remains under-explored.',
      'Undisclosed: exact domain mix ratios, number of discarded failed runs before final 14.8T run, and exact FP8 divergence recovery heuristics.'
    ],
    linkedSessions: [9, 10, 18, 31, 34]
  },
  {
    id: 'deepseek-r1',
    name: 'DeepSeek-R1 & R1-Zero',
    org: 'DeepSeek-AI',
    year: 2025,
    category: 'Reasoning & RLVR',
    url: 'https://arxiv.org/abs/2501.12948',
    summary: 'Demonstrated that pure verifiable RL (GRPO on R1-Zero) induces emergent long-CoT self-verification and backtracking without human reasoning labels, followed by a 4-stage Cold-Start + RLVR + Rejection-Sampling + Distillation pipeline.',
    architectureDiff: [
      'Identical base architecture to DeepSeek-V3 (671B/37B MLA+MoE); breakthrough sits entirely in the RLVR post-training pipeline and verifiable reward design.',
      'R1-Zero eliminates SFT completely and applies GRPO directly onto V3-Base using deterministic math/code accuracy + strict <think>/<answer> format rewards.',
      'Full R1 adds thousands of curated Cold-Start CoT traces before RLVR, adds language-consistency reward, and distills 800K verified traces into 1.5B–70B dense models.'
    ],
    coDesignBottleneck: 'Critic-free GRPO removes the 671B Value Network required by PPO (saving >1.5 TB optimizer/weight memory), while long 16K–64K RL rollouts turn rollout generation throughput and straggler balancing into the primary cluster bottleneck.',
    dataAndRlRecipe: 'Stage 1: Cold-Start Long-CoT SFT -> Stage 2: Reasoning RLVR (GRPO + lang consistency) -> Stage 3: 600K Reasoning Rejection Sampling + 200K General SFT -> Stage 4: Mixed RLVR (reasoning) + RLHF (helpfulness/safety).',
    quantitativeAudit: [
      'AIME 2024 pass@1: 71.0% (R1-Zero) -> 79.8% (R1), maj@64 reaching 86.7%',
      'Distillation surprise: R1-Distill-Qwen-7B (55.5% AIME) far exceeds pure-RL on Qwen-32B-Zero (47.0%)',
      'Explicitly reported Failed Attempts: Step-level PRM & MCTS hit search-space explosion and reward hacking at scale'
    ],
    openGaps: [
      'Overthinking on trivial queries (burning >1,000 tokens on basic arithmetic) and Dr. GRPO length/difficulty biases in vanilla GRPO.',
      'Unfaithful Chain-of-Thought: models can steer reasoning post-hoc around hidden prompt hints without verbalizing the real causal factor.',
      'Weak transfer of R1-Zero pure RL to small (<3B) models vs strong-to-weak distillation.'
    ],
    linkedSessions: [25, 26, 27, 28, 32]
  },
  {
    id: 'qwen3',
    name: 'Qwen3 (0.6B–235B-A22B Hybrid Thinking)',
    org: 'Alibaba Qwen Team',
    year: 2025,
    category: 'Pretraining & Post-Training',
    url: 'https://arxiv.org/abs/2505.09388',
    summary: 'Pairs ultra-clean GQA + QK-Norm scaling across 36T tokens with unified Hybrid Thinking / Non-Thinking control inside a single model and Strong-to-Weak On-Policy Distillation for small checkpoints.',
    architectureDiff: [
      'Retains standard GQA + QK-Norm (dropping QKV bias, normalizing Q and K per head) for maximum ecosystem kernel compatibility and training stability.',
      'Unified /think vs /no_think mode switching inside one weight set, supporting explicit thinking-token budget truncation.',
      'Flagship 235B-A22B MoE (128 experts, Top-8, no shared experts) alongside dense 0.6B–32B family.'
    ],
    coDesignBottleneck: 'Trades DeepSeek’s custom MLA kernel savings for universal deployment velocity across vLLM/SGLang/edge quantization, solving small-model reasoning via On-Policy Distillation (student generates rollouts, teacher logits supply dense token-level KL supervision!).',
    dataAndRlRecipe: '36T tokens across 3 pretraining stages: Stage 1 (30T general, 4K) -> Stage 2 (5T STEM/Code/Reasoning) -> Stage 3 (hundreds of B high-quality long-context 32K) + 4-stage post-training (Long-CoT Cold Start -> Reasoning RL -> Thinking Mode Fusion -> General RL & On-Policy Distillation).',
    quantitativeAudit: [
      'Pretraining Scale: 36 trillion tokens (~2x Qwen2.5 token budget; extreme inference-optimal overtraining on 0.6B/1.7B/4B)',
      'Qwen3-4B matches Qwen2.5-72B-Instruct on several STEM/coding benchmarks via 36T pretrain + distillation',
      'On-Policy Distillation achieves ~10x compute efficiency over pure RLVR for 0.6B–8B dense students'
    ],
    openGaps: [
      'Exact mechanism and trade-offs of Thinking Mode Fusion (how /no_think avoids bleeding /think verbosity or losing calibration).',
      'Strong-to-weak on-policy distillation depends on a stronger teacher already existing — cannot bootstrap capabilities beyond the frontier teacher.'
    ],
    linkedSessions: [3, 12, 19, 27, 31]
  },
  {
    id: 'deltanet-titans',
    name: 'Gated DeltaNet & Titans / TTT Neural Memory',
    org: 'MIT / NVIDIA / Google Research',
    year: 2025,
    category: 'Breakthrough Sequence Mixers',
    url: 'https://arxiv.org/abs/2412.06464',
    summary: 'Breaks past additive Linear Attention’s memory collisions by interpreting recurrent hidden state updates as online gradient descent (Delta Rule / neural MLP test-time training) with selective erasure and surprise gating.',
    architectureDiff: [
      'Gated DeltaNet: S_t = α_t S_{t-1}(I - β_t k_t k_t^T) + β_t v_t k_t^T — combines Mamba-2 exponential decay α_t with Householder key erasure.',
      'TTT / Titans: replaces linear matrix state S_t with a 2-layer nonlinear MLP updated via mini-batch gradient descent (+ surprise-based momentum) during inference.',
      'Practical deployment uses 3:1 Hybrid blocks (3 DeltaNet/SSM layers : 1 Full Softmax Attention layer) to retain exact needle retrieval.'
    ],
    coDesignBottleneck: 'Eliminates O(L) KV-cache explosion and O(L^2) prefill while keeping Tensor Core utilization high via chunkwise WY-representation / SSD block matmuls — hitting a fundamental state-capacity vs context-length trade-off.',
    dataAndRlRecipe: 'Drop-in replacement inside Pre-Norm SwiGLU blocks (requiring L2-normalized Q/K and short causal conv1d); evaluated heavily on MQAR associative recall, RULER long-context, and state-tracking.',
    quantitativeAudit: [
      'Decode KV/State Memory: constant O(d_k * d_v) per layer regardless of sequence length (100x+ smaller than Softmax at 1M context)',
      'Pure DeltaNet outperforms Mamba-2 on MQAR & state tracking, yet still drops behind 3:1 Hybrid when distinct KV pairs exceed head dimension',
      'Chunkwise Triton kernels (FLA library) match FlashAttention prefill throughput beyond L ~ 4K–8K'
    ],
    openGaps: [
      'Exact theoretical capacity scaling of nonlinear Titans/TTT memory vs 3:1 Hybrid Softmax layers at 1M+ tokens.',
      'Interoperability with post-training Long-CoT RL and Speculative Decoding (rolling back recurrent state S_t on rejected tokens requires state snapshots or reversible recomputation!).'
    ],
    linkedSessions: [3, 33]
  },
  {
    id: 'nsa-moba',
    name: 'Native Sparse Attention (NSA) & MoBA',
    org: 'DeepSeek-AI / Moonshot AI',
    year: 2025,
    category: 'Breakthrough Sparse Attention',
    url: 'https://arxiv.org/abs/2502.11089',
    summary: 'Solves the mismatch between theoretical token sparsity and real GPU speed by making block-level sparse attention natively trainable end-to-end and aligned with GQA head-group SRAM tiles.',
    architectureDiff: [
      'Replaces dense Softmax Attention with a learnable 3-branch sum: (1) Compressed coarse-grained blocks, (2) Top-k selected fine-grained blocks, (3) Local sliding window.',
      'Crucial hardware constraint: all query heads inside a GQA group share identical selected KV block indices so one SRAM tile load serves H/G queries simultaneously.',
      'Gate weights modulate the 3 branches per head cleanly through standard backpropagation.'
    ],
    coDesignBottleneck: 'Previous sparse methods (H2O, Quest) worked only post-hoc at inference or picked scattered single tokens that broke GPU coalesced memory loads; NSA aligns sparsity strictly to contiguous 32–64 token GQA blocks so Tensor Cores run at full speed during BOTH training and decoding.',
    dataAndRlRecipe: 'Pretrained and fine-tuned end-to-end (no post-hoc approximation gap) on 64K long-context benchmarks.',
    quantitativeAudit: [
      'Matches or beats full Softmax Attention across general, reasoning, and 64K Needle-in-a-Haystack tasks',
      'Real wall-clock speedups at 64K: ~9.0x forward, ~6.0x backward, ~11.6x decode vs FlashAttention-2',
      'GQA-group block sharing cuts HBM KV reads proportionally to block sparsity ratio'
    ],
    openGaps: [
      'Extending NSA cleanly onto MLA absorbed decode (where latent c_t^{KV} already compresses per-token bytes, raising the crossover context length where block sparsity pays off).',
      'Adaptive per-layer / per-query sparsity budget k(x) rather than fixed Top-k blocks.'
    ],
    linkedSessions: [15, 31, 33]
  },
  {
    id: 'llada-latent',
    name: 'LLaDA (Diffusion LMs) & Recurrent-Depth Latent Reasoning',
    org: 'GSAI Renmin / UMD / Meta FAIR',
    year: 2025,
    category: 'Non-Autoregressive & Latent Frontiers',
    url: 'https://arxiv.org/abs/2502.09992',
    summary: 'Challenges left-to-right token-by-token generation from two orthogonal angles: Masked Discrete Diffusion (LLaDA) enables bidirectional planning without Reversal Curse, while Recurrent-Depth / COCONUT scales test-time compute in continuous latent space.',
    architectureDiff: [
      'LLaDA: full bidirectional Transformer (no causal mask!) trained via continuous-time random masking t ~ U(0,1) optimizing weighted cross-entropy ELBO (1/t) on masked positions.',
      'Recurrent-Depth (Geiping et al.) / COCONUT: loops a shared core Transformer block R times (with input injection) or recycles hidden states continuously before projecting to discrete vocabulary.',
      'Decouples reasoning computation steps R from output token length and KV-cache expansion.'
    ],
    coDesignBottleneck: 'Standard autoregressive models suffer from Reversal Curse, lack parallel multi-token generation without external draft models, and force latent thought into verbose discrete English; non-AR diffusion sacrifices KV-cache reuse (requiring block-diffusion hybrids for fast serving), while latent loops sacrifice human-readable CoT interpretability.',
    dataAndRlRecipe: 'LLaDA: pretrain with variable random masking ratio t in (0,1] + SFT masking only response tokens, decoded via low-confidence remasking; Recurrent-Depth: randomized training loop depth R ~ Poisson/LogNormal to allow OOD depth extrapolation at inference.',
    quantitativeAudit: [
      'LLaDA-8B matches Llama3-8B across general tasks while dramatically beating AR models on Reversal Curse benchmarks',
      'Recurrent-Depth 3.5B scales smoothly across R=1..32 latent steps on math/coding benchmarks with constant KV footprint',
      'Key bottleneck for pure MDLM: bidirectional attention breaks standard prefix KV caching unless converted to semi-autoregressive Block Diffusion'
    ],
    openGaps: [
      'Integrating RLVR (GRPO) cleanly onto Masked Diffusion LMs where exact sequence log-likelihood is intractable and requires ELBO/trajectory approximations.',
      'Optimal hybrid boundary: when should a model think silently in continuous latent loops vs emit explicit verifiable CoT or tool calls?'
    ],
    linkedSessions: [28, 34]
  }
];
