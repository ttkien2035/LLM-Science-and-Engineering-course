'use strict';

const PILLARS = [
  {
    id: 1,
    code: 'P1',
    title: 'Foundation Architecture & Pretraining Data Spine',
    weeks: 'Weeks 1–3 · S01–S06',
    color: '#0D8A91',
    summary: 'Information-theoretic language modeling, byte-level BPE, Qwen-compatible SequenceMixer architecture, RoPE/YaRN extrapolation, MinHash/LSH deduplication, and data mixing laws.',
    focusBridge: 'Establishes the unified SequenceMixer interface and frozen data_v1 corpus used throughout Act I.'
  },
  {
    id: 2,
    code: 'P2',
    title: 'Large Model Science: Optimization, Frontier Blocks, Scaling & Interpretability',
    weeks: 'Weeks 4–7 · S07–S14',
    color: '#0f766e',
    summary: 'AdamW & Muon matrix steepest descent, WSD schedules, MLA & Aux-loss-free MoE ablations, IsoFLOPs scaling laws, μP hyperparameter transfer, induction circuits, and TopK SAEs.',
    focusBridge: 'Produces LMSE-120M-Base checkpoint trajectories and dissects their internal circuits and scaling behavior.'
  },
  {
    id: 3,
    code: 'P3',
    title: 'GPU Systems, Distributed Training & Inference Internals',
    weeks: 'Weeks 8–12 · S15–S20',
    color: '#C26D1F',
    summary: 'Dedicated single-session sprints on Triton FlashAttention Fwd/Bwd, Mini-FSDP & Megatron TP/FP8, followed by the HF Weight Bridge, PagedAttention, AWQ, and Speculative Decoding.',
    focusBridge: 'Executes the Strategic Bridge (HF Weight Bridge) loading Qwen2.5/Qwen3 Base into lmse/model/ and builds serving_engine_v1.'
  },
  {
    id: 4,
    code: 'P4',
    title: 'Post-Training, Reasoning & Agent Learning',
    weeks: 'Weeks 13–19 · S21–S30',
    color: '#C43E6E',
    summary: 'Base→Instruct SFT packing & LoRA/DoRA forgetting, Bradley-Terry RMs & DPO/SimPO failure modes, dedicated PPO/GRPO/DAPO RLVR sprints, Monte-Carlo PRMs, and multi-turn Agentic RL.',
    focusBridge: 'Directly transforms industrial Agentic AI / RAG / MCP engineering expertise into trained reasoning and tool-use agents.'
  },
  {
    id: 5,
    code: 'P5',
    title: 'Frontier Model Autopsies & Breakthrough Mechanisms',
    weeks: 'Weeks 20–21 · S31–S34',
    color: '#1D6FA5',
    summary: 'Systems–algorithm co-design autopsies of DeepSeek-V3, DeepSeek-R1, Qwen3, Gemma-3, and Kimi k1.5; implementing Gated DeltaNet/TTT, Native Sparse Attention, MTP, Latent Reasoning, and Diffusion LMs.',
    focusBridge: 'Maps the live 2025–2026 research frontier and surfaces concrete open gaps right before Capstone selection.'
  },
  {
    id: 6,
    code: 'P6',
    title: 'Independent Research Capstone & Conference Defense',
    weeks: 'Weeks 22–24 · S35–S40',
    color: '#1A3644',
    summary: 'Falsifiable gap formulation, pre-registered proposal, multi-seed controlled ablations, negative-result forensics, 6–8 page ICLR/NeurIPS paper, 1-command reproducibility, and adversarial rebuttal.',
    focusBridge: 'Synthesizes the full 24-week (6-month) pipeline into an independent, peer-review-grade research artifact.'
  }
];

const WEEKS = [
  { week: 1, pillar: 1, act: 'Act I', title: 'Information Theory of LM, Output Heads & Tokenization', summary: 'Cross-entropy decomposition, softmax Jacobian, z-loss stability, byte-level BPE merges, and bits-per-byte parity.', sessions: [1, 2] },
  { week: 2, pillar: 1, act: 'Act I', title: 'Attention Geometry, RoPE/YaRN & Qwen-Compatible Decoder', summary: 'Entropy collapse, QK-Norm, Pre-Norm residuals, RoPE complex algebra, NTK/YaRN extrapolation, and SequenceMixer interface.', sessions: [3, 4] },
  { week: 3, pillar: 1, act: 'Act I', title: 'Pretraining Data Science, MinHash/LSH & Mixing Laws', summary: 'Empirical risk under duplication, MinHash/LSH S-curves, contamination audits, quality filtering bias, and DoReMi/RegMix.', sessions: [5, 6] },
  { week: 4, pillar: 2, act: 'Act I', title: 'Optimization Geometry, Muon, WSD & Training Forensics', summary: 'AdamW decoupling, critical batch size, WSD annealing, Newton-Schulz Muon, resumable state, and loss-spike diagnostics.', sessions: [7, 8] },
  { week: 5, pillar: 2, act: 'Act I', title: 'Frontier Sparse & Compressed Blocks: MLA & MoE', summary: 'KV-cache bandwidth ceilings, Multi-Head Latent Attention matrix absorption, and auxiliary-loss-free sparse MoE routing.', sessions: [9, 10] },
  { week: 6, pillar: 2, act: 'Act I', title: 'Scaling Laws & Maximal Update Parametrization (μP)', summary: 'IsoFLOPs fitting, Chinchilla vs data-constrained & inference-optimal regimes, μP coordinate checks, and LMSE-120M-Base.', sessions: [11, 12] },
  { week: 7, pillar: 2, act: 'Act I', title: 'Mechanistic Interpretability & Science of Generalization', summary: 'Residual stream circuits, Logit Lens, activation patching, induction head phase changes, grokking, and TopK SAEs. → Qualifying Gate 1.', sessions: [13, 14] },
  { week: 8, pillar: 3, act: 'Act I', title: 'Systems Sprint 1: GPU Roofline & Triton FlashAttention Forward', summary: 'Dedicated 1-session sprint: HBM vs SRAM IO complexity, online softmax invariants, and causal Triton FlashAttention Forward kernel.', sessions: [15] },
  { week: 9, pillar: 3, act: 'Act I', title: 'Systems Sprint 2: Triton FlashAttention Backward & Model Integration', summary: 'Dedicated 1-session sprint: Backward recomputation (D_i, dK/dV, dQ), torch.autograd.Function gradcheck parity, and LMSE-120M speedup.', sessions: [16] },
  { week: 10, pillar: 3, act: 'Act I', title: 'Systems Sprint 3: Distributed Training — Bucketed DDP & Mini-FSDP', summary: 'Dedicated 1-session sprint: Collective communication bounds, post-accumulate grad hooks, and ZeRO-1/Mini-FSDP sharding on gloo/nccl.', sessions: [17] },
  { week: 11, pillar: 3, act: 'Act I', title: 'Systems Sprint 4: Megatron Tensor Parallelism, 3D Sim & FP8', summary: 'Dedicated 1-session sprint: Column/Row Parallel Linear TP=2 parity, 3D/4D parallelism simulator, and E4M3 blockwise FP8 error audit.', sessions: [18] },
  { week: 12, pillar: 3, act: 'Bridge', title: 'HF Weight Bridge, PagedAttention, AWQ & Speculative Decoding', summary: 'Load Qwen-Base into lmse/model/, build KV page tables + continuous batching, AWQ quantization, and lossless speculative decoding. → Qualifying Gate 2.', sessions: [19, 20] },
  { week: 13, pillar: 4, act: 'Act II', title: 'Base→Instruct SFT Mechanics & LoRA/DoRA Subspace Dynamics', summary: 'Sequence packing, block-diagonal causal masks, response-only loss, SVD update geometry, and catastrophic forgetting KL drift.', sessions: [21, 22] },
  { week: 14, pillar: 4, act: 'Act II', title: 'Reward Modeling, Goodhart’s Law & DPO/SimPO Failure Modes', summary: 'Bradley-Terry calibration, reward overoptimization curves, DPO partition cancellation, and reproducing likelihood displacement.', sessions: [23, 24] },
  { week: 15, pillar: 4, act: 'Act II', title: 'RL Sprint 1: Online Policy Gradients — PPO vs GRPO Mechanics', summary: 'Dedicated 1-session sprint: Policy gradient variance, PPO critic bottlenecks, k3 KL estimator, and group-relative advantage normalization.', sessions: [25] },
  { week: 16, pillar: 4, act: 'Act II', title: 'RL Sprint 2: DAPO, Dr. GRPO & Hardened Verifiable RLVR', summary: 'Dedicated 1-session sprint: Anti-hacking math/code verifiers, Clip-Higher + token-level loss, and training ckpt_reasoner with serving_engine_v1.', sessions: [26] },
  { week: 17, pillar: 4, act: 'Act II', title: 'Reasoning Models, PRMs & Test-Time Compute Scaling', summary: 'R1-Zero vs Cold-Start distillation, unbiased pass@k/maj@k, Monte-Carlo PRM training, and adaptive test-time compute allocation.', sessions: [27, 28] },
  { week: 18, pillar: 4, act: 'Act II', title: 'Agent Sprint 1: Sandboxed Tool/MCP POMDP & Rejection Sampling (RFT)', summary: 'Dedicated 1-session sprint: Deterministic multi-hop Search/Python/MCP environment with fault injection, abstention cases, and RFT baseline.', sessions: [29] },
  { week: 19, pillar: 4, act: 'Act II', title: 'Agent Sprint 2: Multi-Turn Agentic GRPO & Credit Assignment', summary: 'Dedicated 1-session sprint: Observation token masking, success-gated efficiency reward, and ckpt_agent vs Prompted ReAct ablation. → Qualifying Gate 3.', sessions: [30] },
  { week: 20, pillar: 5, act: 'Act II', title: 'Frontier Model Autopsies: Pretraining & Post-Training Stacks', summary: 'DeepSeek-V3 vs Qwen3 vs Gemma-3 hardware/algorithm co-design; DeepSeek-R1 vs Kimi k1.5 & async stale-policy GRPO stress tests.', sessions: [31, 32] },
  { week: 21, pillar: 5, act: 'Act II', title: 'Breakthrough Research Mechanisms: Beyond Softmax & Autoregression', summary: 'Gated DeltaNet/TTT/Titans neural memory, Native Sparse Attention, Multi-Token Prediction, Recurrent-Depth, and Diffusion LMs.', sessions: [33, 34] },
  { week: 22, pillar: 6, act: 'Capstone', title: 'Research Gap Audit & Pre-Registered Proposal', summary: 'Systematic literature gap audit, falsifiable hypothesis framing, strongest baseline selection, and pre-registered ablation plan.', sessions: [35, 36] },
  { week: 23, pillar: 6, act: 'Capstone', title: 'Controlled Execution, Multi-Seed Variance & Negative Forensics', summary: 'Paired multi-seed execution, bootstrap confidence intervals, compute-matched ablations, and failure-regime boundary mapping.', sessions: [37, 38] },
  { week: 24, pillar: 6, act: 'Capstone', title: 'Conference Paper, 1-Command Repro & Adversarial Defense', summary: '6–8 page ICLR/NeurIPS technical paper, reproducible artifact bundle, Reviewer #2 adversarial rebuttal, and transfer test.', sessions: [39, 40] }
];

// Realistic 6-month (24-week) pacing metadata:
// Distinguishes "Foundation Build" (focus Stages 1-4 + pytest green; Stages 5-7 optional Honors)
// from "Research & Experiment" (full 7-stage scientific loop with ablations & Reviewer #2 audit).
const SESSION_PACING = {
  1:  { type: 'Foundation Build',      coreHours: 5,  honorsHours: 2, focusStages: 'Stages 1–4 core (pytest green); Stages 5–7 optional' },
  2:  { type: 'Foundation Build',      coreHours: 5,  honorsHours: 2, focusStages: 'Stages 1–4 core (BPE + BPB parity); Stages 5–7 optional' },
  3:  { type: 'Foundation Build',      coreHours: 6,  honorsHours: 2, focusStages: 'Stages 1–4 core (Attention + QK-Norm); Stages 5–7 optional' },
  4:  { type: 'Foundation Build',      coreHours: 6,  honorsHours: 3, focusStages: 'Stages 1–4 core (TransformerLM + RoPE/YaRN); Stages 5–7 optional' },
  5:  { type: 'Foundation Build',      coreHours: 5,  honorsHours: 2, focusStages: 'Stages 1–4 core (MinHash/LSH dedup); Stages 5–7 optional' },
  6:  { type: 'Foundation Build',      coreHours: 6,  honorsHours: 3, focusStages: 'Stages 1–4 core (Freeze data_v1 shards); Stages 5–7 optional' },
  7:  { type: 'Foundation Build',      coreHours: 6,  honorsHours: 2, focusStages: 'Stages 1–4 core (AdamW + WSD from scratch); Stages 5–7 optional' },
  8:  { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Muon vs AdamW controlled ablation)' },
  9:  { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (MLA absorption & KV-cache ablation)' },
  10: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Aux-loss-free MoE routing ablation)' },
  11: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (IsoFLOPs scaling law fit + CI)' },
  12: { type: 'Research & Experiment', coreHours: 7,  honorsHours: 3, focusStages: 'Full 7-stage loop (μP coordinate check + LMSE-120M-Base)' },
  13: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Logit Lens, induction & patching)' },
  14: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Grokking + TopK SAE on Layer 6)' },
  15: { type: 'Foundation Build',      coreHours: 10, honorsHours: 4, focusStages: 'Full-week Systems Sprint: Stages 1–5 (Triton FlashAttn Fwd)' },
  16: { type: 'Foundation Build',      coreHours: 11, honorsHours: 4, focusStages: 'Full-week Systems Sprint: Stages 1–5 (Triton FlashAttn Bwd + gradcheck)' },
  17: { type: 'Foundation Build',      coreHours: 10, honorsHours: 4, focusStages: 'Full-week Systems Sprint: Stages 1–5 (Bucketed DDP + Mini-FSDP)' },
  18: { type: 'Foundation Build',      coreHours: 10, honorsHours: 4, focusStages: 'Full-week Systems Sprint: Stages 1–5 (Megatron TP=2 + 3D/FP8 Sim)' },
  19: { type: 'Foundation Build',      coreHours: 7,  honorsHours: 3, focusStages: 'Stages 1–4 core (HF Weight Bridge + PagedKV + AWQ)' },
  20: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Lossless SpecDec parity & goodput)' },
  21: { type: 'Foundation Build',      coreHours: 5,  honorsHours: 2, focusStages: 'Stages 1–4 core (Packed block-diagonal SFT); Stages 5–7 optional' },
  22: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Full-FT vs LoRA/DoRA forgetting & SVD)' },
  23: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Bradley-Terry RM + Best-of-N Goodhart)' },
  24: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (DPO/SimPO likelihood displacement audit)' },
  25: { type: 'Research & Experiment', coreHours: 10, honorsHours: 4, focusStages: 'Full-week RL Sprint: PPO vs GRPO math, k3 KL & stability' },
  26: { type: 'Research & Experiment', coreHours: 11, honorsHours: 4, focusStages: 'Full-week RL Sprint: Verifier hardening, DAPO & ckpt_reasoner' },
  27: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (R1-Zero vs Cold-Start, unbiased pass@k)' },
  28: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Monte-Carlo PRM + iso-FLOP test-time search)' },
  29: { type: 'Foundation Build',      coreHours: 10, honorsHours: 4, focusStages: 'Full-week Agent Sprint: Sandboxed Tool/MCP POMDP + RFT baseline' },
  30: { type: 'Research & Experiment', coreHours: 11, honorsHours: 4, focusStages: 'Full-week Agent Sprint: Multi-Turn GRPO ckpt_agent vs ReAct' },
  31: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (DeepSeek-V3/Qwen3/Gemma-3 forensic calculator)' },
  32: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Full 7-stage loop (Async staleness Δ stress test + TIS/CISPO)' },
  33: { type: 'Research & Experiment', coreHours: 7,  honorsHours: 3, focusStages: 'Full 7-stage loop (Gated DeltaNet/TTT SequenceMixer on MQAR)' },
  34: { type: 'Research & Experiment', coreHours: 7,  honorsHours: 3, focusStages: 'Full 7-stage loop (MTP self-SpecDec or Recurrent-Depth TTC)' },
  35: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Capstone: Systematic literature gap & failure taxonomy' },
  36: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Capstone: Pre-registered hypothesis, baseline lock & power budget' },
  37: { type: 'Research & Experiment', coreHours: 7,  honorsHours: 4, focusStages: 'Capstone: Paired multi-seed runs & 95% bootstrap CIs' },
  38: { type: 'Research & Experiment', coreHours: 7,  honorsHours: 3, focusStages: 'Capstone: Negative-result forensics & failure boundary map' },
  39: { type: 'Research & Experiment', coreHours: 7,  honorsHours: 4, focusStages: 'Capstone: 6–8 page ICLR/NeurIPS manuscript & 1-cmd repro' },
  40: { type: 'Research & Experiment', coreHours: 6,  honorsHours: 3, focusStages: 'Capstone: External Reviewer #2 rebuttal & cross-domain transfer' }
};

const QUALIFYING_GATES = [
  {
    id: 'gate1',
    afterWeek: 7,
    pillar: 2,
    code: 'GATE 1 · End of Week 7',
    title: 'Pretraining Science, μP & Mechanistic Audit',
    targetArtifact: 'LMSE-120M-Base + data_v1 + ckpt_sae',
    criteria: [
      'pytest green on loss, BPE/BPB parity, causal attention, RoPE/YaRN, MinHash LSH, Muon, MLA absorption, and MoE balance.',
      'μP coordinate check plot is flat across widths [128, 256, 512, 1024] with zero width-dependent activation drift.',
      'LMSE-120M-Base trained cleanly on frozen data_v1 with saved step trajectory {0, 200, 500, 1000, 2000, final} and documented induction head phase change + Layer-6 TopK SAE.'
    ]
  },
  {
    id: 'gate2',
    afterWeek: 12,
    pillar: 3,
    code: 'GATE 2 · End of Week 12',
    title: 'Systems Parity, HF Weight Bridge & Serving Engine',
    targetArtifact: 'triton_flash_attn + dist_engine + HF Bridge + serving_engine_v1',
    criteria: [
      'Triton FlashAttention Forward + Backward passes PyTorch SDPA parity (max diff < 1e-2 BF16, gradcheck verified) and accelerates LMSE-120M-Base.',
      'Mini-FSDP and Megatron TP=2 reproduce single-GPU gradients/outputs to numerical tolerance on gloo/nccl.',
      'HF Weight Bridge loads Qwen2.5/Qwen3-Base into lmse/model/TransformerLM with 0 missing keys and max logit diff < 1e-4; SpecDec acceptance passes lossless distribution test.'
    ]
  },
  {
    id: 'gate3',
    afterWeek: 19,
    pillar: 4,
    code: 'GATE 3 · End of Week 19',
    title: 'Post-Training, Verifiable Reasoning & Agentic RL',
    targetArtifact: 'ckpt_sft → ckpt_reasoner → ckpt_agent',
    criteria: [
      'SFT packed block-diagonal mask verified leak-free; DPO likelihood displacement & RM Goodhart overoptimization reproduced with controlled curves.',
      'GRPO/DAPO verifier suite resists adversarial formatting/padding hacks; ckpt_reasoner beats SFT on held-out locked test split with unbiased pass@k & bootstrap CIs.',
      'ckpt_agent trained with strict observation-token masking outperforms Prompted ReAct baseline on multi-turn tool/MCP accuracy and abstention calibration.'
    ]
  }
];

const NOTATION_ROSETTA = [
  { concept: 'Model / hidden dimension', cs336: 'd_model', deepmind: 'D', pku: 'd', deepseek: 'd', notes: 'Residual stream width per token.' },
  { concept: 'Attention heads (Q / KV)', cs336: 'num_heads, num_kv_heads', deepmind: 'N, K', pku: 'H, H_kv', deepseek: 'n_h (MLA latent d_c)', notes: 'GQA sets H_kv < H; MLA compresses KV into d_c ≪ n_h d_h.' },
  { concept: 'Head dimension', cs336: 'd_k = d_model / H', deepmind: 'H (careful!)', pku: 'd_h', deepseek: 'd_h (+ d_h^R for decoupled RoPE)', notes: 'DeepMind Scaling Book uses H for head dim and N for num heads!' },
  { concept: 'FFN intermediate width', cs336: 'd_ff (≈ 8/3 d_model)', deepmind: 'F', pku: 'd_ff', deepseek: 'd_ff (routed + shared experts)', notes: 'SwiGLU uses 3 matrices (W_gate, W_up, W_down), so 8/3 d matches 2×4d params.' },
  { concept: 'Sequence / context length', cs336: 'T or S', deepmind: 'S (or L)', pku: 'T or N', deepseek: 'L', notes: 'Watch out: L is layers in some papers and context length in others.' },
  { concept: 'Transformer layers', cs336: 'num_layers (L)', deepmind: 'L', pku: 'L', deepseek: 'n_layers', notes: 'In lmse-lab/ interfaces.py, always use n_layers and seq_len explicitly.' },
  { concept: 'Training tokens / dataset size', cs336: 'D', deepmind: 'T_tokens', pku: 'D', deepseek: 'T (14.8T)', notes: 'Compute C ≈ 6 N D for dense non-embedding params N.' },
  { concept: 'Non-embedding parameters', cs336: 'N', deepmind: 'P', pku: 'N', deepseek: 'N_active / N_total', notes: 'For MoE, compute scales with N_active while memory scales with N_total.' },
  { concept: 'KL divergence estimator (RL)', cs336: 'D_KL(π_θ ‖ π_ref)', deepmind: 'KL(π ‖ π_0)', pku: 'k1 / k3', deepseek: 'k3 = r - log r - 1 ≥ 0', notes: 'r = π_ref(a|s)/π_θ(a|s). Always verify ratio direction (ref/curr) for k3!' }
];

const WEEK0_READINESS = [
  { area: 'Linear Algebra & Matrix Calculus', check: 'Can derive ∂L/∂W for Y = XW^T, explain SVD/spectral norm vs Frobenius norm, and verify einsum tensor shapes without guessing.', refresher: 'Matrix Cookbook + Stanford CS336 Lecture 1' },
  { area: 'Probability & Information Theory', check: 'Comfortable with cross-entropy H(P,Q) = H(P) + D_KL(P‖Q), log-sum-exp stability, importance sampling ratios, and bootstrap CIs.', refresher: 'MIT 18.05 Lecture 24 + Jurafsky & Martin Ch. 3' },
  { area: 'PyTorch & Autograd Fluency', check: 'Can write custom torch.autograd.Function, read memory snapshots, use torch.no_grad / detach accurately, and write pytest invariants.', refresher: 'PyTorch Profiler Recipe + lmse-lab/tests/test_invariants.py' },
  { area: 'GPU Hardware & Compute Budget', check: 'Local 1× 24GB GPU (or CPU/MPS for unit tests) for W1–W7 & W12, plus cloud burst plan (1× A100/H100, ~$150–$300 total) for W8–W11 & W15–W23.', refresher: 'lmse-lab/README.md + DeepMind Scaling Book Ch. 1–2' }
];

const EXTERNAL_REVIEWER_PROMPT = `You are Reviewer #2 at ICLR/NeurIPS (strict, skeptical, quantitative). Audit my LMSE experiment below and try to falsify every claim.

Do NOT praise or soften feedback. Return:
1. Top 3 Threats to Internal Validity (confounds, data/prompt leakage, untuned baselines, FLOP/token mismatch, seed cherry-picking).
2. Statistical Audit (are effect sizes larger than seed/bootstrap CI noise? Are pass@k / BPB / KL metrics computed cleanly?).
3. Missing Control Experiment (name the single cheapest ablation that would break my claim if it fails).
4. Verdict & Required Revisions before this result can enter a 6–8 page conference manuscript.

--- PASTE MY RAW CONFIG, HYPOTHESIS, JSONL LOGS, AND RESULTS TABLE BELOW ---
Hypothesis:
Baselines & Compute Budget:
Raw Metrics / Seed Table:
Observed Failure Cases:`;

const UNIVERSITY = {
  cs336: { name: 'Stanford CS336 · Language Modeling from Scratch', url: 'https://cs336.stanford.edu/', kind: 'Course' },
  cs336_s1: { name: 'Stanford CS336 · Assignment 1 (Basics)', url: 'https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf', kind: 'Assignment' },
  cs336_s2: { name: 'Stanford CS336 · Assignment 2 (Systems)', url: 'https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf', kind: 'Assignment' },
  cs336_s3: { name: 'Stanford CS336 · Assignment 3 (Scaling Laws)', url: 'https://github.com/stanford-cs336/assignment3-scaling/blob/main/cs336_assignment3_scaling.pdf', kind: 'Assignment' },
  cs336_s4: { name: 'Stanford CS336 · Assignment 4 (Data)', url: 'https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf', kind: 'Assignment' },
  cs336_s5: { name: 'Stanford CS336 · Assignment 5 (Alignment & RL)', url: 'https://github.com/stanford-cs336/assignment5-alignment', kind: 'Assignment' },
  pku_llm: { name: 'Peking University · Foundation Models (Kun Yuan)', url: 'https://kunyuan827.github.io/llm2026/', kind: 'Course' },
  pku_hw1: { name: 'PKU · HW1: BPE, Transformer & LoRA', url: 'https://pku-llm.ai/course/25spring/homework1/', kind: 'Assignment' },
  pku_hw2: { name: 'PKU · HW2: Preference Data & DPO', url: 'https://pku-llm.ai/course/25spring/homework2/', kind: 'Assignment' },
  thu_llm: { name: 'Tsinghua IIIS · LLMs from Scratch (Kaifeng Lyu)', url: 'https://kaifeng.ac/llms-from-scratch/2025/', kind: 'Course' },
  mit_65940: { name: 'MIT 6.5940 · TinyML & Efficient Deep Learning', url: 'https://hanlab.mit.edu/courses/2024-fall-65940', kind: 'Course' },
  mit_6172: { name: 'MIT 6.172 · Performance Engineering (Timing)', url: 'https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/resources/mit6_172f18_lec10/', kind: 'Course' },
  mit_1805: { name: 'MIT 18.05 · Bootstrap Confidence Intervals', url: 'https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/resources/mit18_05_s22_lec24_pdf/', kind: 'Course' },
  cs224n: { name: 'Stanford CS224N · Final Project Report Guidelines', url: 'https://web.stanford.edu/class/cs224n/project/CS224N_Final_Project_Report_Instructions_2025.pdf', kind: 'Docs' },
  jurafsky: { name: 'Jurafsky & Martin · SLP3 Ch. 3 Language Modeling', url: 'https://web.stanford.edu/~jurafsky/slp3/3.pdf', kind: 'Course' },
  triton_tut: { name: 'Triton · Fused Attention Tutorial', url: 'https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html', kind: 'Docs' },
  pytorch_prof: { name: 'PyTorch · Profiler & Memory Snapshot', url: 'https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html', kind: 'Docs' },
  deepseek_v3: { name: 'DeepSeek-AI · DeepSeek-V3 Technical Report', url: 'https://arxiv.org/abs/2412.19437', kind: 'Tech Report' },
  deepseek_r1: { name: 'DeepSeek-AI · DeepSeek-R1 Technical Report', url: 'https://arxiv.org/abs/2501.12948', kind: 'Tech Report' },
  qwen3_tech: { name: 'Qwen Team · Qwen3 Technical Report', url: 'https://arxiv.org/abs/2505.09388', kind: 'Tech Report' },
  gemma3_tech: { name: 'Google DeepMind · Gemma 3 Technical Report', url: 'https://arxiv.org/abs/2503.19786', kind: 'Tech Report' },
  anthropic_interp: { name: 'Anthropic · Transformer Circuits & Monosemanticity', url: 'https://transformer-circuits.pub/', kind: 'Tech Report' },
  vllm_docs: { name: 'vLLM · PagedAttention & Serving Engine Docs', url: 'https://docs.vllm.ai/en/stable/', kind: 'Docs' },
  fineweb_edu: { name: 'HuggingFaceFW · FineWeb-Edu Dataset Card', url: 'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu', kind: 'Docs' }
};

const EVAL_SUITES = [
  {
    id: 'Eval-Pretrain',
    title: 'Eval-Pretrain Suite',
    modulePath: 'lmse/eval/pretrain_eval.py',
    weeks: 'W1–W7, W21',
    metrics: ['Bits-per-Byte (BPB)', 'Validation NLL / PPL', 'MQAR Associative Recall', 'Induction / ICL Prefix Probe'],
    invariant: 'Token-count & vocabulary-independent BPB comparison across distinct tokenizers and architectures.'
  },
  {
    id: 'Eval-Systems',
    title: 'Eval-Systems Suite',
    modulePath: 'lmse/eval/systems_eval.py',
    weeks: 'W8–W12, W20',
    metrics: ['CUDA-Event Kernel Latency', 'Peak Allocated VRAM', 'Model FLOPs Utilization (MFU)', 'TTFT / TPOT / Goodput / SpecDec α'],
    invariant: 'Hardware-warmed median timings with explicit sync boundaries and logit equivalence tolerances.'
  },
  {
    id: 'Eval-PostTrain',
    title: 'Eval-PostTrain Suite',
    modulePath: 'lmse/eval/posttrain_eval.py',
    weeks: 'W13–W20, W22–W24',
    metrics: ['Unbiased pass@k & maj@k', 'Pretraining KL-Drift', 'Blinded A/B + Order-Swap Consistency', 'Agent Task Success & Tool Efficiency'],
    invariant: 'Strict contamination separation, matched decoding temperatures, and non-leaking verifier boundaries.'
  }
];

const PIPELINE_ACTS = [
  {
    id: 'act1',
    badge: 'ACT I · Weeks 1–11',
    title: 'Build, Scale, Dissect & Accelerate Your Own Model',
    description: 'Every module builds sequentially on top of the previous week’s frozen output — zero throwaway code and zero dependency inversions.',
    nodes: [
      { id: 'toy_ckpt', label: 'toy_ckpt + bpe_tokenizer', week: 1, sessions: [1, 2], module: 'lmse/model/loss.py · lmse/tokenizer/bpe.py', detail: 'Numerically stable CE/z-loss mini-trainer & byte-level BPE with BPB verification.' },
      { id: 'ckpt_v0', label: 'ckpt_v0 (SequenceMixer)', week: 2, sessions: [3, 4], module: 'lmse/model/attention.py · transformer.py', detail: 'Qwen-compatible Dense Decoder with pluggable SequenceMixer, QK-Norm, RoPE & YaRN.' },
      { id: 'data_v1', label: 'data_v1 (Frozen Corpus)', week: 3, sessions: [5, 6], module: 'lmse/data/dedup.py · mixer.py', detail: 'MinHash/LSH deduplicated, quality-filtered, mixed shards locked for all Act I runs.' },
      { id: 'trainer_v1', label: 'trainer_v1 + ckpt_dense', week: 4, sessions: [7, 8], module: 'lmse/optim/adamw_wsd.py · muon.py', detail: 'Resumable AdamW/Muon + WSD trainer with RNG/data cursors and spike forensics.' },
      { id: 'ckpt_mla_moe', label: 'ckpt_mla & ckpt_moe', week: 5, sessions: [9, 10], module: 'lmse/model/mla.py · moe.py', detail: 'Compute-matched ablations plugging MLA & Aux-loss-free MoE into SequenceMixer on data_v1.' },
      { id: 'lmse_120m', label: 'LMSE-120M-Base (Trajectory)', week: 6, sessions: [11, 12], module: 'lmse/eval/scaling_fit.py · lmse/optim/mup.py', detail: 'IsoFLOPs scaling law fit + μP coordinate-checked 120M model with saved step checkpoints.' },
      { id: 'ckpt_sae', label: 'Circuits + ckpt_sae (Gate 1)', week: 7, sessions: [13, 14], module: 'lmse/interp/circuits.py · sae.py', detail: 'Dissects LMSE-120M-Base checkpoints via Logit Lens, induction curves, and TopK SAEs.' },
      { id: 'triton_fa_fwd', label: 'triton_flash_attn (Fwd)', week: 8, sessions: [15], module: 'lmse/kernels/flash_fwd.py', detail: 'Dedicated sprint: Online-softmax tiled Triton FlashAttention Forward kernel.' },
      { id: 'triton_fa_bwd', label: 'triton_flash_attn (Bwd)', week: 9, sessions: [16], module: 'lmse/kernels/flash_bwd.py', detail: 'Dedicated sprint: Recomputed backward pass + autograd parity accelerating LMSE-120M.' },
      { id: 'dist_fsdp', label: 'Bucketed DDP + Mini-FSDP', week: 10, sessions: [17], module: 'lmse/dist/fsdp_mini.py', detail: 'Dedicated sprint: Sharded optimizer/params via reduce_scatter + all_gather on gloo/nccl.' },
      { id: 'dist_tp', label: 'Megatron TP + 3D/FP8 Sim', week: 11, sessions: [18], module: 'lmse/dist/tp_megatron.py', detail: 'Dedicated sprint: Column/Row Tensor Parallelism parity + 3D comm & FP8 simulator.' }
    ]
  },
  {
    id: 'bridge',
    badge: 'STRATEGIC BRIDGE · Week 12 (Gate 2)',
    title: 'HF Weight Bridge (Zero Codebase Abandonment)',
    description: 'Instead of throwing away lmse/model/ for HuggingFace/TRL wrappers, map pretrained Qwen2.5/Qwen3-Base (0.5B + 1.5B/3B) weights directly into your own SequenceMixer decoder.',
    nodes: [
      { id: 'hf_bridge', label: 'HF Weight Bridge (max_diff < 1e-4)', week: 12, sessions: [19], module: 'lmse/model/hf_bridge.py', detail: 'Exact state_dict mapping & logit equivalence test bringing Qwen-Base into lmse-lab/.' }
    ]
  },
  {
    id: 'act2',
    badge: 'ACT II · Weeks 12–21',
    title: 'Serve, Align, Reason, Train Agents & Probe the Frontier',
    description: 'Your own serving_engine_v1 accelerates GRPO, Test-Time Compute, and Multi-Turn Agentic RL; Frontier blocks plug right back into SequenceMixer and data_v1.',
    nodes: [
      { id: 'serving_v1', label: 'serving_engine_v1 (Paged+AWQ+SpecDec)', week: 12, sessions: [19, 20], module: 'lmse/serving/paged_kv.py · spec_decode.py', detail: 'Block-table KV engine + continuous batching + lossless speculative decoding rollout engine.' },
      { id: 'ckpt_sft', label: 'ckpt_sft (Base→Instruct)', week: 13, sessions: [21, 22], module: 'lmse/posttrain/sft.py · lora.py', detail: 'Packed block-diagonal SFT & LoRA/DoRA vs Full-FT forgetting audit on Qwen-Base.' },
      { id: 'ckpt_dpo', label: 'ckpt_rm & ckpt_dpo', week: 14, sessions: [23, 24], module: 'lmse/posttrain/reward_model.py · dpo.py', detail: 'Bradley-Terry RM overoptimization audit + DPO/SimPO likelihood displacement study.' },
      { id: 'grpo_core', label: 'PPO vs GRPO Core Engine', week: 15, sessions: [25], module: 'lmse/posttrain/grpo.py', detail: 'Dedicated sprint: Group-relative advantages, k3 KL penalty, and clip diagnostics.' },
      { id: 'ckpt_reasoner', label: 'ckpt_reasoner (DAPO / RLVR)', week: 16, sessions: [26], module: 'lmse/posttrain/verifiers.py', detail: 'Dedicated sprint: Anti-hacking verifiers + Dr. GRPO/DAPO powered by serving_engine_v1.' },
      { id: 'ckpt_prm', label: 'ckpt_prm & TTC Router', week: 17, sessions: [27, 28], module: 'lmse/eval/reasoning_eval.py · prm_search.py', detail: 'Unbiased pass@k/maj@k, Monte-Carlo PRM, and difficulty-adaptive test-time search.' },
      { id: 'agent_env', label: 'AgentEnv (Tool/MCP) + RFT', week: 18, sessions: [29], module: 'lmse/agent_rl/env.py', detail: 'Dedicated sprint: Sandboxed multi-hop Search/Python/MCP POMDP with fault injection.' },
      { id: 'ckpt_agent', label: 'ckpt_agent (Multi-Turn RL · Gate 3)', week: 19, sessions: [30], module: 'lmse/agent_rl/multiturn_grpo.py', detail: 'Dedicated sprint: Observation masking & multi-turn GRPO beating Prompted ReAct.' },
      { id: 'autopsy_suite', label: 'autopsy_suite + Stale GRPO', week: 20, sessions: [31, 32], module: 'lmse/eval/autopsy_calculator.py · async_staleness.py', detail: 'Forensic verification of DeepSeek-V3/R1/Qwen3 + async rollout staleness stress test.' },
      { id: 'frontier_blocks', label: 'frontier_blocks (DeltaNet/TTT/MTP)', week: 21, sessions: [33, 34], module: 'lmse/model/deltanet_ttt.py · mtp_recurrent.py', detail: 'Plugs GatedDeltaNet/TTT into SequenceMixer (W2) and MTP/Recurrent-Depth into SpecDec/TTC.' }
    ]
  },
  {
    id: 'capstone',
    badge: 'CAPSTONE · Weeks 22–24',
    title: 'Independent Research Execution & Conference Defense',
    description: 'Formulate an original research gap on top of lmse-lab/, execute multi-seed controlled ablations, and defend a reproducible 6–8 page paper.',
    nodes: [
      { id: 'capstone_prop', label: 'Pre-Registered Proposal', week: 22, sessions: [35, 36], module: 'experiments/capstone/proposal.md', detail: 'Falsifiable claim, strongest baseline lock, and power/compute budget.' },
      { id: 'capstone_res', label: 'Ablations & Failure Forensics', week: 23, sessions: [37, 38], module: 'experiments/capstone/ablation_analysis.py', detail: 'Paired multi-seed runs, 95% bootstrap CIs, and negative-result boundary map.' },
      { id: 'capstone_paper', label: 'capstone_paper + 1-Cmd Repro', week: 24, sessions: [39, 40], module: 'experiments/capstone/reproduce.sh', detail: '6–8 page ICLR/NeurIPS manuscript, Reviewer #2 rebuttal, and cross-domain transfer test.' }
    ]
  }
];

const SESSIONS = [];
