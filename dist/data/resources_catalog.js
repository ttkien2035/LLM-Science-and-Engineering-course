'use strict';

const SESSION_DEEP = {};

const DEEP_RESOURCES = {
  // PKU Kun Yuan Direct Lecture PDFs
  pku_pdf_transformer: {
    name: 'PKU Lecture · Transformer Architecture (Kun Yuan)',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/04_transformer.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_memory: {
    name: 'PKU Lecture · Memory Accounting & Activation Sizing',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/12_memory_analysis.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_mixed: {
    name: 'PKU Lecture · Mixed Precision Training (FP16/BF16)',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/13_mixed.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_backprop: {
    name: 'PKU Lecture · Forward & Backward Propagation (LLM2026)',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2026/FBP_v2.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_adaptive: {
    name: 'PKU Lecture · Adaptive SGD & AdamW Geometry',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/11_Adaptive_SGD.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_flash: {
    name: 'PKU Lecture · FlashAttention & IO-Aware Tiling',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/22_FlashAttention.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_parallel: {
    name: 'PKU Lecture · 3D Distributed Parallelism',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/19_Parallesm.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_dataprep: {
    name: 'PKU Lecture · Pretraining Data Preparation & Dedup',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/DataPrep.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_lora: {
    name: 'PKU Lecture · Parameter-Efficient Fine-Tuning & LoRA',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/fine_tune.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_infer: {
    name: 'PKU Lecture · LLM Inference, KV Cache & Serving',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/24_infer_lecture.pdf',
    kind: 'Slide PDF'
  },
  pku_pdf_align: {
    name: 'PKU Lecture · SFT, RLHF & Alignment Dynamics',
    url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/Alignment.pdf',
    kind: 'Slide PDF'
  },

  // Stanford CS336 Videos, Playlists, Executable Lectures & Partner University Portals
  cs336_playlist_2025: {
    name: 'Stanford CS336 · Official Spring 2025 YouTube Lecture Playlist (L1–L17)',
    url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
    kind: 'Video'
  },
  cs336_playlist_2026: {
    name: 'Stanford CS336 · Official Spring 2026 YouTube Playlist (Attention Alts & RLVR)',
    url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
    kind: 'Video'
  },
  cs336_exec_lectures: {
    name: 'Stanford CS336 · Executable Python Lectures & Slides (spring2025-lectures)',
    url: 'https://github.com/stanford-cs336/spring2025-lectures',
    kind: 'Codebase'
  },
  cs336_vid_tok: {
    name: 'Stanford CS336 Video · Lecture 1: Overview & Tokenization',
    url: 'https://www.youtube.com/watch?v=JuoVZkPBiKk',
    kind: 'Video'
  },
  cs336_vid_pytorch: {
    name: 'Stanford CS336 Video · Lecture 2: PyTorch & Resource Accounting',
    url: 'https://www.youtube.com/watch?v=zR3jY2mQkXY',
    kind: 'Video'
  },
  cs336_vid_arch: {
    name: 'Stanford CS336 Video · Lecture 3: Transformer Architectures',
    url: 'https://www.youtube.com/watch?v=lVynu4bo1rY',
    kind: 'Video'
  },
  cs336_vid_parallel: {
    name: 'Stanford CS336 Video · Lecture 7: Parallelism & Distributed Training',
    url: 'https://www.youtube.com/watch?v=SzpOcwdIL0Y',
    kind: 'Video'
  },
  cs336_vid_infer: {
    name: 'Stanford CS336 Video · Lecture 10: LLM Inference & KV Caching',
    url: 'https://www.youtube.com/watch?v=EfM546A79aM',
    kind: 'Video'
  },
  cs336_vid_data: {
    name: 'Stanford CS336 Video · Lecture 13: Pretraining Data Filtering & Dedup',
    url: 'https://www.youtube.com/watch?v=5sxHosTLPF8',
    kind: 'Video'
  },
  cs336_vid_triton: {
    name: 'Stanford CS336 Video · Lecture 6: GPU Architecture, Kernels & Triton',
    url: 'https://www.youtube.com/watch?v=xnDHaNUvHBg',
    kind: 'Video'
  },
  cs336_vid_align: {
    name: 'Stanford CS336 Video · Lecture 15: SFT, RLHF & Post-Training',
    url: 'https://www.youtube.com/watch?v=Dfu7vC9jo4w',
    kind: 'Video'
  },
  cs224r_vid_l9: {
    name: 'Stanford CS224R Video · Lecture 9: RL for LLMs & Preference Opt (Archit Sharma)',
    url: 'https://www.youtube.com/watch?v=EvHRQhMX7_w',
    kind: 'Video'
  },
  cs336_file_l01: {
    name: 'Stanford CS336 · Executable Lecture 01 (lecture_01.py)',
    url: 'https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_01.py',
    kind: 'Codebase'
  },
  cs336_file_l06: {
    name: 'Stanford CS336 · Executable Lecture 06 (lecture_06.py — GPU & Triton)',
    url: 'https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_06.py',
    kind: 'Codebase'
  },
  cs336_file_l10: {
    name: 'Stanford CS336 · Executable Lecture 10 (lecture_10.py — Inference)',
    url: 'https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_10.py',
    kind: 'Codebase'
  },
  cs336_file_l11: {
    name: 'Stanford CS336 · Executable Lecture 11 (lecture_11.py — Scaling Laws)',
    url: 'https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_11.py',
    kind: 'Codebase'
  },
  cs224r_site: {
    name: 'Stanford CS224R · Deep Reinforcement Learning (Chelsea Finn, Spring 2025)',
    url: 'https://cs224r.stanford.edu/',
    kind: 'Course'
  },
  cs224r_playlist: {
    name: 'Stanford CS224R · Official YouTube Playlist (L9 Preference Opt & L10 LLM Reasoning)',
    url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL',
    kind: 'Video'
  },
  berkeley_agents: {
    name: 'UC Berkeley CS294/194-196 · Large Language Model Agents (Dawn Song & Xinyun Chen)',
    url: 'https://llmagents-learning.org/',
    kind: 'Course'
  },
  mit_han_youtube: {
    name: 'MIT 6.5940 · HAN Lab YouTube Archive (Quantization, LLM Serving & Distributed)',
    url: 'https://www.youtube.com/@MITHANLab',
    kind: 'Video'
  },
  jax_rooflines: {
    name: 'DeepMind Scaling Book · Part 1: Intro to Rooflines & Arithmetic Intensity',
    url: 'https://jax-ml.github.io/scaling-book/rooflines/',
    kind: 'Monograph'
  },
  jax_sharding: {
    name: 'DeepMind Scaling Book · Part 3: Sharded Matrices & Collective Communication',
    url: 'https://jax-ml.github.io/scaling-book/sharding/',
    kind: 'Monograph'
  },
  jax_transformers: {
    name: 'DeepMind Scaling Book · Part 4: All the Transformer Math You Need to Know',
    url: 'https://jax-ml.github.io/scaling-book/transformers/',
    kind: 'Monograph'
  },
  jax_training: {
    name: 'DeepMind Scaling Book · Part 5: Parallelizing Transformer Training (FSDP/TP/PP)',
    url: 'https://jax-ml.github.io/scaling-book/training/',
    kind: 'Monograph'
  },
  jax_training_llama: {
    name: 'DeepMind Scaling Book · Part 6: Training LLaMA 3 at Scale',
    url: 'https://jax-ml.github.io/scaling-book/training-llama/',
    kind: 'Monograph'
  },
  jax_inference: {
    name: 'DeepMind Scaling Book · Part 7: All About Transformer Inference & KV Caching',
    url: 'https://jax-ml.github.io/scaling-book/inference/',
    kind: 'Monograph'
  },
  jax_serving_llama: {
    name: 'DeepMind Scaling Book · Part 8: Serving LLaMA (Continuous Batching & Prefix Cache)',
    url: 'https://jax-ml.github.io/scaling-book/serving-llama/',
    kind: 'Monograph'
  },
  jax_gpus: {
    name: 'DeepMind Scaling Book · Part 12: How to Think About GPUs (H100/B200, TP/EP/PP)',
    url: 'https://jax-ml.github.io/scaling-book/gpus/',
    kind: 'Monograph'
  },
  thu_a1a: {
    name: 'Tsinghua IIIS · Assignment 1A (Qwen3 Inference & Architecture)',
    url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf',
    kind: 'Assignment'
  },
  thu_a1b: {
    name: 'Tsinghua IIIS · Assignment 1B (Triton Attention Kernel)',
    url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1B.pdf',
    kind: 'Assignment'
  },
  thu_a2: {
    name: 'Tsinghua IIIS · Assignment 2 (Pretraining & Systems)',
    url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment2.pdf',
    kind: 'Assignment'
  },
  thu_a3: {
    name: 'Tsinghua IIIS · Assignment 3 (Post-Training & Alignment)',
    url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment3.pdf',
    kind: 'Assignment'
  },
  mit_1805_studio: {
    name: 'MIT 18.05 · Studio 10: Bootstrap Confidence Intervals',
    url: 'https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_studio10-instructions.pdf',
    kind: 'Assignment'
  },
  cs224n_proposal: {
    name: 'Stanford CS224N · Research Proposal Instructions',
    url: 'https://web.stanford.edu/class/cs224n/project/project-proposal-instructions-spr2024-updated.pdf',
    kind: 'Docs'
  },
  cs224n_milestone: {
    name: 'Stanford CS224N · Project Milestone & Ablation Guide',
    url: 'https://web.stanford.edu/class/cs224n/project/Project_Milestone_Instructions.pdf',
    kind: 'Docs'
  },

  // Canonical Monographs, Playbooks & Deep Technical Surveys
  jax_scaling_book: {
    name: 'Google DeepMind · How to Scale Your Model (JAX Scaling Book)',
    url: 'https://jax-ml.github.io/scaling-book/',
    kind: 'Monograph'
  },
  hf_ultrascale: {
    name: 'HuggingFace · The Ultra-Scale Playbook (5D Parallelism & GPU Clusters)',
    url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
    kind: 'Monograph'
  },
  horace_brrr: {
    name: 'Horace He · Making Deep Learning Go Brrrr From First Principles',
    url: 'https://horace.io/brrr_intro.html',
    kind: 'Monograph'
  },
  efficientml_mit: {
    name: 'MIT 6.5940 · EfficientML.ai (Quantization, Pruning & Serving)',
    url: 'https://efficientml.ai/',
    kind: 'Course'
  },
  lilian_transformer: {
    name: 'Lilian Weng · The Transformer Family v2 (Attention, RoPE, Long-Context)',
    url: 'https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/',
    kind: 'Monograph'
  },
  lilian_inference: {
    name: 'Lilian Weng · Large Transformer Model Inference Optimization',
    url: 'https://lilianweng.github.io/posts/2023-01-10-inference-optimization/',
    kind: 'Monograph'
  },
  lilian_agents: {
    name: 'Lilian Weng · LLM Powered Autonomous Agents',
    url: 'https://lilianweng.github.io/posts/2023-06-23-agent/',
    kind: 'Monograph'
  },
  lilian_reward_hack: {
    name: 'Lilian Weng · Reward Hacking in Reinforcement Learning',
    url: 'https://lilianweng.github.io/posts/2024-11-28-reward-hacking/',
    kind: 'Monograph'
  },
  anthropic_framework: {
    name: 'Anthropic · A Mathematical Framework for Transformer Circuits',
    url: 'https://transformer-circuits.pub/2021/framework/index.html',
    kind: 'Monograph'
  },
  anthropic_superposition: {
    name: 'Anthropic · Toy Models of Superposition',
    url: 'https://transformer-circuits.pub/2022/toy_model/index.html',
    kind: 'Monograph'
  },
  anthropic_monosemantic: {
    name: 'Anthropic · Scaling Monosemanticity (Sparse Autoencoders)',
    url: 'https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html',
    kind: 'Monograph'
  },

  // Canonical Open-Source Production Reference Codebases
  repo_minbpe: {
    name: 'GitHub · karpathy/minbpe (Byte-Level BPE Reference)',
    url: 'https://github.com/karpathy/minbpe',
    kind: 'Codebase'
  },
  repo_nanogpt: {
    name: 'GitHub · karpathy/nanoGPT (Clean Pretraining Reference)',
    url: 'https://github.com/karpathy/nanoGPT',
    kind: 'Codebase'
  },
  repo_modded_nanogpt: {
    name: 'GitHub · KellerJordan/modded-nanogpt (Muon, QK-Norm, Speedruns)',
    url: 'https://github.com/KellerJordan/modded-nanogpt',
    kind: 'Codebase'
  },
  repo_mup: {
    name: 'GitHub · microsoft/mup (Coordinate Check & μP Library)',
    url: 'https://github.com/microsoft/mup',
    kind: 'Codebase'
  },
  repo_transformer_lens: {
    name: 'GitHub · TransformerLensOrg/TransformerLens (Hooks & Patching)',
    url: 'https://github.com/TransformerLensOrg/TransformerLens',
    kind: 'Codebase'
  },
  repo_openai_sae: {
    name: 'GitHub · openai/sparse_autoencoder (TopK SAE Reference)',
    url: 'https://github.com/openai/sparse_autoencoder',
    kind: 'Codebase'
  },
  repo_flash_attn: {
    name: 'GitHub · Dao-AILab/flash-attention (FA2 & FA3 Kernels)',
    url: 'https://github.com/Dao-AILab/flash-attention',
    kind: 'Codebase'
  },
  repo_flash_mla: {
    name: 'GitHub · deepseek-ai/FlashMLA (Hopper MLA Decoding Kernel)',
    url: 'https://github.com/deepseek-ai/FlashMLA',
    kind: 'Codebase'
  },
  repo_deepep: {
    name: 'GitHub · deepseek-ai/DeepEP (MoE Expert Parallelism All-to-All)',
    url: 'https://github.com/deepseek-ai/DeepEP',
    kind: 'Codebase'
  },
  repo_deepgemm: {
    name: 'GitHub · deepseek-ai/DeepGEMM (Fine-Grained FP8 Blockwise GEMM)',
    url: 'https://github.com/deepseek-ai/DeepGEMM',
    kind: 'Codebase'
  },
  repo_torchtitan: {
    name: 'GitHub · pytorch/torchtitan (FSDP2, TP, PP, CP, Float8)',
    url: 'https://github.com/pytorch/torchtitan',
    kind: 'Codebase'
  },
  repo_megatron: {
    name: 'GitHub · NVIDIA/Megatron-LM (Megatron-Core 3D/5D Parallelism)',
    url: 'https://github.com/NVIDIA/Megatron-LM',
    kind: 'Codebase'
  },
  repo_vllm: {
    name: 'GitHub · vllm-project/vllm (PagedAttention, Chunked Prefill, SpecDec)',
    url: 'https://github.com/vllm-project/vllm',
    kind: 'Codebase'
  },
  repo_awq: {
    name: 'GitHub · mit-han-lab/llm-awq (Activation-Aware Quantization)',
    url: 'https://github.com/mit-han-lab/llm-awq',
    kind: 'Codebase'
  },
  repo_trl: {
    name: 'GitHub · huggingface/trl (SFT, RM, DPO, PPO, GRPO Trainers)',
    url: 'https://github.com/huggingface/trl',
    kind: 'Codebase'
  },
  repo_verl: {
    name: 'GitHub · volcengine/verl (HybridEngine GRPO/DAPO RLVR Framework)',
    url: 'https://github.com/volcengine/verl',
    kind: 'Codebase'
  },
  repo_openrlhf: {
    name: 'GitHub · OpenRLHF/OpenRLHF (Ray-Based Async RLHF/GRPO Engine)',
    url: 'https://github.com/OpenRLHF/OpenRLHF',
    kind: 'Codebase'
  },
  repo_search_r1: {
    name: 'GitHub · PeterGriffinJin/Search-R1 (Multi-Turn Search Agentic RL)',
    url: 'https://github.com/PeterGriffinJin/Search-R1',
    kind: 'Codebase'
  },
  repo_fla: {
    name: 'GitHub · fla-org/flash-linear-attention (DeltaNet, Mamba-2, NSA, TTT)',
    url: 'https://github.com/fla-org/flash-linear-attention',
    kind: 'Codebase'
  },
  repo_mamba: {
    name: 'GitHub · state-spaces/mamba (Mamba & Mamba-2 SSD Official Repo)',
    url: 'https://github.com/state-spaces/mamba',
    kind: 'Codebase'
  },
  repo_llada: {
    name: 'GitHub · ML-GSAI/LLaDA (Masked Discrete Diffusion LM)',
    url: 'https://github.com/ML-GSAI/LLaDA',
    kind: 'Codebase'
  }
};

function resolveResource(key) {
  if (DEEP_RESOURCES[key]) return DEEP_RESOURCES[key];
  if (typeof UNIVERSITY !== 'undefined' && UNIVERSITY[key]) return UNIVERSITY[key];
  return null;
}
