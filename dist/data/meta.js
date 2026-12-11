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
    weeks: 'Weeks 8–10 · S15–S20',
    color: '#C26D1F',
    summary: 'Roofline analysis, Triton FlashAttention Forward + Backward, ZeRO/FSDP-mini, Megatron Tensor Parallelism, FP8 simulation, HF Weight Bridge, PagedAttention, AWQ, and Speculative Decoding.',
    focusBridge: 'Executes the Strategic Bridge (HF Weight Bridge) loading Qwen2.5/Qwen3 Base into lmse/model/ and builds serving_engine_v1.'
  },
  {
    id: 4,
    code: 'P4',
    title: 'Post-Training, Reasoning & Agent Learning',
    weeks: 'Weeks 11–15 · S21–S30',
    color: '#C43E6E',
    summary: 'Base→Instruct SFT packing & LoRA/DoRA forgetting, Bradley-Terry RMs & DPO/SimPO failure modes, PPO vs GRPO/DAPO/RLVR, Monte-Carlo PRMs & test-time compute, and multi-turn Agentic RL.',
    focusBridge: 'Directly transforms industrial Agentic AI / RAG / MCP engineering expertise into trained reasoning and tool-use agents.'
  },
  {
    id: 5,
    code: 'P5',
    title: 'Frontier Model Autopsies & Breakthrough Mechanisms',
    weeks: 'Weeks 16–17 · S31–S34',
    color: '#1D6FA5',
    summary: 'Systems–algorithm co-design autopsies of DeepSeek-V3, DeepSeek-R1, Qwen3, Gemma-3, and Kimi k1.5; implementing Gated DeltaNet/TTT, Native Sparse Attention, MTP, Latent Reasoning, and Diffusion LMs.',
    focusBridge: 'Maps the live 2025–2026 research frontier and surfaces concrete open gaps right before Capstone selection.'
  },
  {
    id: 6,
    code: 'P6',
    title: 'Independent Research Capstone & Conference Defense',
    weeks: 'Weeks 18–20 · S35–S40',
    color: '#1A3644',
    summary: 'Falsifiable gap formulation, pre-registered proposal, multi-seed controlled ablations, negative-result forensics, 6–8 page ICLR/NeurIPS paper, 1-command reproducibility, and adversarial rebuttal.',
    focusBridge: 'Synthesizes the full 20-week pipeline into an independent, peer-review-grade research artifact.'
  }
];

const WEEKS = [
  { week: 1, pillar: 1, act: 'Act I', title: 'Information Theory of LM, Output Heads & Tokenization', summary: 'Cross-entropy decomposition, softmax Jacobian, z-loss stability, byte-level BPE merges, and bits-per-byte parity.', sessions: [1, 2] },
  { week: 2, pillar: 1, act: 'Act I', title: 'Attention Geometry, RoPE/YaRN & Qwen-Compatible Decoder', summary: 'Entropy collapse, QK-Norm, Pre-Norm residuals, RoPE complex algebra, NTK/YaRN extrapolation, and SequenceMixer interface.', sessions: [3, 4] },
  { week: 3, pillar: 1, act: 'Act I', title: 'Pretraining Data Science, MinHash/LSH & Mixing Laws', summary: 'Empirical risk under duplication, MinHash/LSH S-curves, contamination audits, quality filtering bias, and DoReMi/RegMix.', sessions: [5, 6] },
  { week: 4, pillar: 2, act: 'Act I', title: 'Optimization Geometry, Muon, WSD & Training Forensics', summary: 'AdamW decoupling, critical batch size, WSD annealing, Newton-Schulz Muon, resumable state, and loss-spike diagnostics.', sessions: [7, 8] },
  { week: 5, pillar: 2, act: 'Act I', title: 'Frontier Sparse & Compressed Blocks: MLA & MoE', summary: 'KV-cache bandwidth ceilings, Multi-Head Latent Attention matrix absorption, and auxiliary-loss-free sparse MoE routing.', sessions: [9, 10] },
  { week: 6, pillar: 2, act: 'Act I', title: 'Scaling Laws & Maximal Update Parametrization (μP)', summary: 'IsoFLOPs fitting, Chinchilla vs data-constrained & inference-optimal regimes, μP coordinate checks, and LMSE-120M-Base.', sessions: [11, 12] },
  { week: 7, pillar: 2, act: 'Act I', title: 'Mechanistic Interpretability & Science of Generalization', summary: 'Residual stream circuits, Logit Lens, activation patching, induction head phase changes, grokking, and TopK SAEs.', sessions: [13, 14] },
  { week: 8, pillar: 3, act: 'Act I', title: 'GPU Roofline & Triton FlashAttention Forward + Backward', summary: 'HBM vs SRAM IO complexity, online softmax invariants, FlashAttention backward recomputation, and drop-in model speedup.', sessions: [15, 16] },
  { week: 9, pillar: 3, act: 'Act I', title: 'Distributed Training: ZeRO/FSDP, Megatron TP, PP & FP8', summary: 'Collective communication bounds, ZeRO-1/2/3, Column/Row Tensor Parallelism, 1F1B/Zero-Bubble PP, and FP8 blockwise scaling.', sessions: [17, 18] },
  { week: 10, pillar: 3, act: 'Bridge', title: 'HF Weight Bridge, PagedAttention, AWQ & Speculative Decoding', summary: 'Load Qwen-Base into lmse/model/, build KV page tables + continuous batching, AWQ quantization, and lossless speculative decoding.', sessions: [19, 20] },
  { week: 11, pillar: 4, act: 'Act II', title: 'Base→Instruct SFT Mechanics & LoRA/DoRA Subspace Dynamics', summary: 'Sequence packing, block-diagonal causal masks, response-only loss, SVD update geometry, and catastrophic forgetting KL drift.', sessions: [21, 22] },
  { week: 12, pillar: 4, act: 'Act II', title: 'Reward Modeling, Goodhart’s Law & DPO/SimPO Failure Modes', summary: 'Bradley-Terry calibration, reward overoptimization curves, DPO partition cancellation, and reproducing likelihood displacement.', sessions: [23, 24] },
  { week: 13, pillar: 4, act: 'Act II', title: 'Online RL for LLMs: PPO, GRPO, DAPO & Verifiable Environments', summary: 'Policy gradient variance, PPO critic bottlenecks, group-relative normalization, Dr. GRPO/DAPO bias fixes, and verifier anti-hacking.', sessions: [25, 26] },
  { week: 14, pillar: 4, act: 'Act II', title: 'Reasoning Models, PRMs & Test-Time Compute Scaling', summary: 'R1-Zero vs Cold-Start distillation, unbiased pass@k/maj@k, Monte-Carlo PRM training, and adaptive test-time compute allocation.', sessions: [27, 28] },
  { week: 15, pillar: 4, act: 'Act II', title: 'Agent Learning: Multi-Turn POMDPs, Tool/Search & Agentic RL', summary: 'Sandboxed tool/MCP environments, STaR/RFT trajectories, observation token masking, and multi-turn GRPO credit assignment.', sessions: [29, 30] },
  { week: 16, pillar: 5, act: 'Act II', title: 'Frontier Model Autopsies: Pretraining & Post-Training Stacks', summary: 'DeepSeek-V3 vs Qwen3 vs Gemma-3 hardware/algorithm co-design; DeepSeek-R1 vs Kimi k1.5 & async stale-policy GRPO stress tests.', sessions: [31, 32] },
  { week: 17, pillar: 5, act: 'Act II', title: 'Breakthrough Research Mechanisms: Beyond Softmax & Autoregression', summary: 'Gated DeltaNet/TTT/Titans neural memory, Native Sparse Attention, Multi-Token Prediction, Recurrent-Depth, and Diffusion LMs.', sessions: [33, 34] },
  { week: 18, pillar: 6, act: 'Capstone', title: 'Research Gap Audit & Pre-Registered Proposal', summary: 'Systematic literature gap audit, falsifiable hypothesis framing, strongest baseline selection, and pre-registered ablation plan.', sessions: [35, 36] },
  { week: 19, pillar: 6, act: 'Capstone', title: 'Controlled Execution, Multi-Seed Variance & Negative Forensics', summary: 'Paired multi-seed execution, bootstrap confidence intervals, compute-matched ablations, and failure-regime boundary mapping.', sessions: [37, 38] },
  { week: 20, pillar: 6, act: 'Capstone', title: 'Conference Paper, 1-Command Repro & Adversarial Defense', summary: '6–8 page ICLR/NeurIPS technical paper, reproducible artifact bundle, Reviewer #2 adversarial rebuttal, and transfer test.', sessions: [39, 40] }
];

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
    weeks: 'W1–W7, W17',
    metrics: ['Bits-per-Byte (BPB)', 'Validation NLL / PPL', 'MQAR Associative Recall', 'Induction / ICL Prefix Probe'],
    invariant: 'Token-count & vocabulary-independent BPB comparison across distinct tokenizers and architectures.'
  },
  {
    id: 'Eval-Systems',
    title: 'Eval-Systems Suite',
    modulePath: 'lmse/eval/systems_eval.py',
    weeks: 'W8–W10, W16',
    metrics: ['CUDA-Event Kernel Latency', 'Peak Allocated VRAM', 'Model FLOPs Utilization (MFU)', 'TTFT / TPOT / Goodput / SpecDec α'],
    invariant: 'Hardware-warmed median timings with explicit sync boundaries and logit equivalence tolerances.'
  },
  {
    id: 'Eval-PostTrain',
    title: 'Eval-PostTrain Suite',
    modulePath: 'lmse/eval/posttrain_eval.py',
    weeks: 'W11–W16, W18–W20',
    metrics: ['Unbiased pass@k & maj@k', 'Pretraining KL-Drift', 'Blinded A/B + Order-Swap Consistency', 'Agent Task Success & Tool Efficiency'],
    invariant: 'Strict contamination separation, matched decoding temperatures, and non-leaking verifier boundaries.'
  }
];

const PIPELINE_ACTS = [
  {
    id: 'act1',
    badge: 'ACT I · Weeks 1–9',
    title: 'Build, Scale, Dissect & Accelerate Your Own Model',
    description: 'Every module builds sequentially on top of the previous week’s frozen output — zero throwaway code and zero dependency inversions.',
    nodes: [
      { id: 'toy_ckpt', label: 'toy_ckpt + bpe_tokenizer', week: 1, sessions: [1, 2], module: 'lmse/model/loss.py · lmse/tokenizer/bpe.py', detail: 'Numerically stable CE/z-loss mini-trainer & byte-level BPE with BPB verification.' },
      { id: 'ckpt_v0', label: 'ckpt_v0 (SequenceMixer)', week: 2, sessions: [3, 4], module: 'lmse/model/attention.py · transformer.py', detail: 'Qwen-compatible Dense Decoder with pluggable SequenceMixer, QK-Norm, RoPE & YaRN.' },
      { id: 'data_v1', label: 'data_v1 (Frozen Corpus)', week: 3, sessions: [5, 6], module: 'lmse/data/dedup.py · mixer.py', detail: 'MinHash/LSH deduplicated, quality-filtered, mixed shards locked for all Act I runs.' },
      { id: 'trainer_v1', label: 'trainer_v1 + ckpt_dense', week: 4, sessions: [7, 8], module: 'lmse/optim/muon.py · lmse/train/trainer.py', detail: 'Resumable AdamW/Muon + WSD trainer with RNG/data cursors and spike forensics.' },
      { id: 'ckpt_mla_moe', label: 'ckpt_mla & ckpt_moe', week: 5, sessions: [9, 10], module: 'lmse/model/mla.py · moe.py', detail: 'Compute-matched ablations plugging MLA & Aux-loss-free MoE into SequenceMixer on data_v1.' },
      { id: 'lmse_120m', label: 'LMSE-120M-Base (Trajectory)', week: 6, sessions: [11, 12], module: 'lmse/eval/scaling_fit.py · lmse/optim/mup.py', detail: 'IsoFLOPs scaling law fit + μP coordinate-checked 120M model with saved step checkpoints.' },
      { id: 'ckpt_sae', label: 'Circuits + ckpt_sae', week: 7, sessions: [13, 14], module: 'lmse/interp/circuits.py · sae.py', detail: 'Dissects LMSE-120M-Base checkpoints via Logit Lens, induction curves, and TopK SAEs.' },
      { id: 'triton_fa', label: 'triton_flash_attn (Fwd+Bwd)', week: 8, sessions: [15, 16], module: 'lmse/kernels/flash_fwd.py · flash_bwd.py', detail: 'Drop-in Triton FlashAttention accelerating LMSE-120M-Base with gradcheck parity.' },
      { id: 'dist_engine', label: 'dist_engine (FSDP + TP + FP8)', week: 9, sessions: [17, 18], module: 'lmse/dist/fsdp_mini.py · tp_megatron.py', detail: 'Wraps LMSE-120M/500M in mini-FSDP, Megatron Column/Row TP, and 3D/FP8 simulator.' }
    ]
  },
  {
    id: 'bridge',
    badge: 'STRATEGIC BRIDGE · Start of Week 10',
    title: 'HF Weight Bridge (Zero Codebase Abandonment)',
    description: 'Instead of throwing away lmse/model/ for HuggingFace/TRL wrappers, map pretrained Qwen2.5/Qwen3-Base (0.5B + 1.5B/3B) weights directly into your own SequenceMixer decoder.',
    nodes: [
      { id: 'hf_bridge', label: 'HF Weight Bridge (max_diff < 1e-4)', week: 10, sessions: [19], module: 'lmse/model/hf_bridge.py', detail: 'Exact state_dict mapping & logit equivalence test bringing Qwen-Base into lmse-lab/.' }
    ]
  },
  {
    id: 'act2',
    badge: 'ACT II · Weeks 10–17',
    title: 'Serve, Align, Reason, Train Agents & Probe the Frontier',
    description: 'Your own serving_engine_v1 accelerates GRPO, Test-Time Compute, and Multi-Turn Agentic RL; Frontier blocks plug right back into SequenceMixer and data_v1.',
    nodes: [
      { id: 'serving_v1', label: 'serving_engine_v1 (Paged+AWQ+SpecDec)', week: 10, sessions: [19, 20], module: 'lmse/serving/paged_kv.py · spec_decode.py', detail: 'Block-table KV engine + continuous batching + lossless speculative decoding rollout engine.' },
      { id: 'ckpt_sft', label: 'ckpt_sft (Base→Instruct)', week: 11, sessions: [21, 22], module: 'lmse/posttrain/sft.py · lora.py', detail: 'Packed block-diagonal SFT & LoRA/DoRA vs Full-FT forgetting audit on Qwen-Base.' },
      { id: 'ckpt_dpo', label: 'ckpt_rm & ckpt_dpo', week: 12, sessions: [23, 24], module: 'lmse/posttrain/reward_model.py · dpo.py', detail: 'Bradley-Terry RM overoptimization audit + DPO/SimPO likelihood displacement study.' },
      { id: 'ckpt_reasoner', label: 'ckpt_reasoner (GRPO / DAPO)', week: 13, sessions: [25, 26], module: 'lmse/posttrain/grpo.py · verifiers.py', detail: 'Online verifiable RL powered by serving_engine_v1 rollouts and Dr. GRPO bias fixes.' },
      { id: 'ckpt_prm', label: 'ckpt_prm & TTC Router', week: 14, sessions: [27, 28], module: 'lmse/eval/reasoning_eval.py · prm_search.py', detail: 'Unbiased pass@k/maj@k, Monte-Carlo PRM, and difficulty-adaptive test-time search.' },
      { id: 'ckpt_agent', label: 'ckpt_agent (Multi-Turn RL)', week: 15, sessions: [29, 30], module: 'lmse/agent_rl/env.py · multiturn_grpo.py', detail: 'Sandboxed Search/Python/MCP POMDP with observation masking & multi-turn credit assignment.' },
      { id: 'autopsy_suite', label: 'autopsy_suite + Stale GRPO', week: 16, sessions: [31, 32], module: 'lmse/eval/autopsy_calculator.py · async_staleness.py', detail: 'Forensic verification of DeepSeek-V3/R1/Qwen3 + async rollout staleness stress test.' },
      { id: 'frontier_blocks', label: 'frontier_blocks (DeltaNet/TTT/MTP)', week: 17, sessions: [33, 34], module: 'lmse/model/deltanet_ttt.py · mtp_recurrent.py', detail: 'Plugs GatedDeltaNet/TTT into SequenceMixer (W2) and MTP/Recurrent-Depth into SpecDec/TTC.' }
    ]
  },
  {
    id: 'capstone',
    badge: 'CAPSTONE · Weeks 18–20',
    title: 'Independent Research Execution & Conference Defense',
    description: 'Formulate an original research gap on top of lmse-lab/, execute multi-seed controlled ablations, and defend a reproducible 6–8 page paper.',
    nodes: [
      { id: 'capstone_prop', label: 'Pre-Registered Proposal', week: 18, sessions: [35, 36], module: 'experiments/capstone/proposal.md', detail: 'Falsifiable claim, strongest baseline lock, and power/compute budget.' },
      { id: 'capstone_res', label: 'Ablations & Failure Forensics', week: 19, sessions: [37, 38], module: 'experiments/capstone/ablation_analysis.py', detail: 'Paired multi-seed runs, 95% bootstrap CIs, and negative-result boundary map.' },
      { id: 'capstone_paper', label: 'capstone_paper + 1-Cmd Repro', week: 20, sessions: [39, 40], module: 'experiments/capstone/reproduce.sh', detail: '6–8 page ICLR/NeurIPS manuscript, Reviewer #2 rebuttal, and cross-domain transfer test.' }
    ]
  }
];

const SESSIONS = [];
