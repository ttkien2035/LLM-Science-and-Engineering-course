'use strict';

const COURSE_UNITS = {
  1: {
    badge: 'Stanford CS336 L2 · PKU L6 · Stanford SLP3',
    universities: ['Stanford CS336', 'Peking University', 'Stanford SLP3'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 2: PyTorch, Resource Accounting & LM Objectives',
      instructor: 'Percy Liang & Tatsu Hashimoto (Stanford)',
      url: 'https://www.youtube.com/watch?v=zR3jY2mQkXY',
      youtubeId: 'zR3jY2mQkXY',
      watchDirective: 'Watch the full lecture directly: focus on PyTorch tensor/memory accounting, cross-entropy numerical stability, and backward pass FLOPs.'
    },
    primaryReadings: [
      {
        title: 'Jurafsky & Martin · SLP3 Chapter 3: N-gram & Language Modeling',
        source: 'Stanford University',
        kind: 'Textbook PDF',
        url: 'https://web.stanford.edu/~jurafsky/slp3/3.pdf',
        scope: 'Read §3.1–3.5: Chain rule factorization, perplexity, cross-entropy, and KL divergence.'
      },
      {
        title: 'PKU LLM2026 · Lecture 6: Forward & Backward Propagation (FBP_v2.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2026/FBP_v2.pdf',
        scope: 'Work through the exact matrix calculus derivation of softmax + cross-entropy gradients.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 1 (Basics) — Cross-Entropy & LM Training Loop',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment1-basics',
      scope: 'Complete §5.1 (numerically stable cross_entropy + z-loss extension) and verify against CS336 unit tests inside lmse/model/loss.py.'
    }
  },
  2: {
    badge: 'Stanford CS336 L1 · PKU HW1',
    universities: ['Stanford CS336', 'Peking University'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 1: Overview and Tokenization (Byte-Level BPE)',
      instructor: 'Percy Liang (Stanford)',
      url: 'https://www.youtube.com/watch?v=JuoVZkPBiKk',
      youtubeId: 'JuoVZkPBiKk',
      watchDirective: 'Watch the complete Lecture 1 recording covering UTF-8 byte encoding, regex pre-tokenization, BPE merge ordering, and compression trade-offs.'
    },
    primaryReadings: [
      {
        title: 'Stanford CS336 · Executable Lecture 1 (lecture_01.py)',
        source: 'Stanford CS336',
        kind: 'Executable Lecture',
        url: 'https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_01.py',
        scope: 'Step directly through lecture_01.py to inspect UTF-8 byte encoding, regex pre-tokenization, and BPE merges.'
      },
      {
        title: 'PKU LLM Course · Homework 1: BPE Tokenizer Specification',
        source: 'Peking University',
        kind: 'Course Notes',
        url: 'https://pku-llm.ai/course/25spring/homework1/',
        scope: 'Compare frequency tie-breaking and round-trip Unicode/emoji/CJK decoding constraints.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 1 (§2: Byte-Level BPE Tokenizer)',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment1-basics',
      scope: 'Implement train_bpe, encode, decode, and special-token isolation (§2.1–2.7); benchmark Bits-per-Byte across EN/VI/Code in lmse/tokenizer/bpe.py.'
    }
  },
  3: {
    badge: 'Stanford CS336 L3 · PKU L3 · DeepMind Part 4',
    universities: ['Stanford CS336', 'Peking University', 'Google DeepMind'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 3: Transformer Architectures & Hyperparameters',
      instructor: 'Tatsu Hashimoto (Stanford)',
      url: 'https://www.youtube.com/watch?v=lVynu4bo1rY',
      youtubeId: 'lVynu4bo1rY',
      watchDirective: 'Watch Lecture 3 directly: focus on Pre-Norm vs Post-Norm, RMSNorm, QK-Norm, attention scaling, and modern architectural consensus.'
    },
    primaryReadings: [
      {
        title: 'PKU DLOpt · Lecture 3: Transformer Architecture (04_transformer.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/04_transformer.pdf',
        scope: 'Study all attention dimension diagrams, multi-head projections, and causal mask geometry.'
      },
      {
        title: 'DeepMind Scaling Book · Part 4: All the Transformer Math You Need to Know',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/transformers/',
        scope: 'Read parameter, activation, and FLOP accounting tables for every sub-operation inside a Transformer block.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 1 (§3: RMSNorm, Causal Attention & MHA)',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment1-basics',
      scope: 'Implement RMSNorm, scaled_dot_product_attention, and SequenceMixer interface + QK-Norm in lmse/model/attention.py.'
    }
  },
  4: {
    badge: 'Stanford CS336 L3 · Tsinghua IIIS L4–5 & A1A',
    universities: ['Stanford CS336', 'Tsinghua IIIS'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 3 (RoPE, SwiGLU & Decoder Assembly)',
      instructor: 'Tatsu Hashimoto (Stanford)',
      url: 'https://www.youtube.com/watch?v=lVynu4bo1rY',
      youtubeId: 'lVynu4bo1rY',
      watchDirective: 'Focus on the second half of Lecture 3 covering SwiGLU parameter parity, Rotary Position Embeddings (RoPE), and decoder stacking.'
    },
    primaryReadings: [
      {
        title: 'Tsinghua IIIS · LLMs from Scratch Lectures 4–5 (GPU-Friendly Architectures)',
        source: 'Tsinghua University (Prof. Kaifeng Lyu)',
        kind: 'Course Notes',
        url: 'https://kaifeng.ac/llms-from-scratch/2025/',
        scope: 'Study Lectures 4–5 on Qwen-style decoder blocks, split-half RoPE, and residual highways.'
      },
      {
        title: 'Tsinghua IIIS · Assignment 1A Specification (Qwen3 Decoder & RoPE)',
        source: 'Tsinghua University',
        kind: 'Slide PDF',
        url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf',
        scope: 'Review exact tensor conventions and split-half RoPE indexing matching Qwen checkpoints.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 Assignment 1 (§3.4–3.6) + Tsinghua Assignment 1A',
      source: 'Stanford CS336 · Tsinghua IIIS',
      url: 'https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf',
      repoUrl: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment',
      scope: 'Assemble Qwen-compatible TransformerLM with RoPE + YaRN extrapolation and KV cache parity in lmse/model/transformer.py.'
    }
  },
  5: {
    badge: 'Stanford CS336 L13 · PKU L16 · CS336 A4',
    universities: ['Stanford CS336', 'Peking University'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 13: Pretraining Data Curation & Deduplication',
      instructor: 'Percy Liang (Stanford)',
      url: 'https://www.youtube.com/watch?v=5sxHosTLPF8',
      youtubeId: '5sxHosTLPF8',
      watchDirective: 'Watch Lecture 13 directly: focus on CommonCrawl extraction, exact & MinHash/LSH deduplication, and benchmark decontamination.'
    },
    primaryReadings: [
      {
        title: 'PKU LLM · Lecture 16: Pretraining Data Preparation (DataPrep.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/DataPrep.pdf',
        scope: 'Study exact vs fuzzy deduplication pipelines, shingle sizing, and cluster splitting.'
      },
      {
        title: 'HuggingFaceFW · FineWeb-Edu Technical Dataset Card',
        source: 'HuggingFace Science',
        kind: 'Docs',
        url: 'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu',
        scope: 'Inspect snapshot revisions, educational classifier scoring histograms, and dedup methodology.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 4 (Data) — §3.1 Exact Dedup & §3.2 MinHash/LSH',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment4-data',
      scope: 'Complete Assignment 4 deduplication & decontamination sections directly into lmse/data/dedup.py.'
    }
  },
  6: {
    badge: 'Stanford CS336 L13–14 · Tsinghua L11–12 · CS336 A4',
    universities: ['Stanford CS336', 'Tsinghua IIIS'],
    primaryLecture: {
      title: 'Stanford CS336 · Lectures 13–14: Data Filtering, Mixing & Mid-Training',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistId: 'PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistIndex: 14,
      watchDirective: 'Watch Lecture 14 directly via the inline CS336 playlist player (model-based quality filtering, DoReMi/RegMix data mixing, and annealing).'
    },
    primaryReadings: [
      {
        title: 'Stanford CS336 · Executable Data Lectures (spring2025-lectures)',
        source: 'Stanford CS336',
        kind: 'Executable Lecture',
        url: 'https://github.com/stanford-cs336/spring2025-lectures',
        scope: 'Read Lectures 13–14 notebooks/slides on classifier filtering bias and domain reweighting.'
      },
      {
        title: 'Tsinghua IIIS · Lectures 11–12: How to Curate Pretraining Data',
        source: 'Tsinghua University (Prof. Kaifeng Lyu)',
        kind: 'Course Notes',
        url: 'https://kaifeng.ac/llms-from-scratch/2025/',
        scope: 'Review two-stage pretraining + high-quality annealing curriculum design.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 4 (Data) — Quality Filtering & Packed Shards',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment4-data',
      scope: 'Implement quality classifier filtering, RegMix simplex proxy fit, and freeze multi-domain data_v1 in lmse/data/mixer.py.'
    }
  },
  7: {
    badge: 'PKU L9 · Tsinghua L10 · CS336 A1',
    universities: ['Peking University', 'Tsinghua IIIS', 'Stanford CS336'],
    primaryLecture: {
      title: 'Stanford CS336 · Optimization & Training Dynamics (Spring 2025 Playlist)',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistId: 'PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistIndex: 5,
      watchDirective: 'Watch the Optimization / Training Dynamics lecture in the inline CS336 playlist player covering AdamW, schedules, and batch-size scaling.'
    },
    primaryReadings: [
      {
        title: 'PKU DLOpt · Lecture 9: Adaptive SGD & AdamW (11_Adaptive_SGD.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/11_Adaptive_SGD.pdf',
        scope: 'Work through full convergence & decoupled weight decay proofs comparing SGD, Adam, and AdamW.'
      },
      {
        title: 'Tsinghua IIIS · Lecture 10: Understand the Optimizers',
        source: 'Tsinghua University (Prof. Kaifeng Lyu)',
        kind: 'Course Notes',
        url: 'https://kaifeng.ac/llms-from-scratch/2025/',
        scope: 'Study scale-invariant layer dynamics, effective LR equilibrium, and WSD schedules.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 1 (§4: AdamW, LR Schedule & Gradient Clipping)',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment1-basics',
      scope: 'Implement AdamW from scratch + WSD scheduler + global norm clipping in lmse/optim/adamw_wsd.py.'
    }
  },
  8: {
    badge: 'Tsinghua L10 & A2 · PKU L11 · CS336 A1',
    universities: ['Tsinghua IIIS', 'Peking University', 'Stanford CS336'],
    primaryLecture: {
      title: 'Stanford CS336 · Training Stability & Modern Optimizers (Spring 2026 Playlist)',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistId: 'PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistIndex: 5,
      watchDirective: 'Watch the Optimization & Stability lecture inline covering spectral-norm optimizers (Muon), BF16 precision, and loss spike mitigation.'
    },
    primaryReadings: [
      {
        title: 'PKU DLOpt · Lecture 11: Mixed Precision Training (13_mixed.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/13_mixed.pdf',
        scope: 'Study FP16/BF16 mantissa/exponent ranges, master weights, and numerical underflow.'
      },
      {
        title: 'KellerJordan/modded-nanogpt · Live Muon & Stability Research Log',
        source: 'Open LLM Optimization Community',
        kind: 'Codebase',
        url: 'https://github.com/KellerJordan/modded-nanogpt',
        scope: 'Inspect the exact Newton-Schulz 5-step BF16 Muon kernel and parameter group split.'
      }
    ],
    primaryAssignment: {
      title: 'Tsinghua IIIS · Assignment 2 (Pretraining a 100M Model) + CS336 Checkpointing',
      source: 'Tsinghua IIIS · Stanford CS336',
      url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment2.pdf',
      repoUrl: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment',
      scope: 'Build deterministic resumable trainer_v1 + Muon + spike forensics in lmse/optim/muon.py & lmse/train/trainer.py.'
    }
  },
  9: {
    badge: 'Stanford CS336 L4 · PKU L18 · DeepMind Part 4 & 7',
    universities: ['Stanford CS336', 'Peking University', 'Google DeepMind'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 4: Attention Alternatives & KV Compression (Spring 2026)',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistId: 'PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistIndex: 4,
      watchDirective: 'Watch Lecture 4 (Attention Alternatives) inline covering GQA, MQA, and Multi-Head Latent Attention (MLA).'
    },
    primaryReadings: [
      {
        title: 'DeepMind Scaling Book · Part 4 & Part 7: Transformer & Inference KV Math',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/inference/',
        scope: 'Study exact KV-cache arithmetic intensity and why decode is memory-bandwidth limited.'
      },
      {
        title: 'PKU LLM2025 · Lecture 18: Inference & KV Cache (24_infer_lecture.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/24_infer_lecture.pdf',
        scope: 'Review GQA/MQA cache accounting formulas before deriving DeepSeek MLA absorption.'
      }
    ],
    primaryAssignment: {
      title: 'DeepSeek-V3 §2.1 & FlashMLA Spec — Absorbed MLA Implementation',
      source: 'DeepSeek-AI · LMSE Lab',
      url: 'https://arxiv.org/abs/2412.19437',
      repoUrl: 'https://github.com/deepseek-ai/FlashMLA',
      scope: 'Implement MultiHeadLatentAttention (materialized prefill + absorbed decode) plugged into SequenceMixer in lmse/model/mla.py.'
    }
  },
  10: {
    badge: 'Stanford CS336 L4 (MoE) · DeepMind Part 12 · DeepSeek-V3',
    universities: ['Stanford CS336', 'Google DeepMind', 'DeepSeek-AI'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 4 (Spring 2025): Mixture of Experts (MoE)',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistId: 'PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistIndex: 4,
      watchDirective: 'Watch Lecture 4 (Mixture of Experts) inline covering sparse routing, capacity factors, and load balancing.'
    },
    primaryReadings: [
      {
        title: 'DeepSeek-V3 Technical Report · §2.2 DeepSeekMoE & Aux-Loss-Free Balancing',
        source: 'DeepSeek-AI',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2412.19437',
        scope: 'Read §2.2 in full: fine-grained routed + shared experts, sigmoid affinity, and dynamic bias b_e updates.'
      },
      {
        title: 'DeepMind Scaling Book · Part 12: GPUs & Expert Parallelism',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/gpus/',
        scope: 'Study All-to-All communication scaling for MoE expert dispatch on GPU clusters.'
      }
    ],
    primaryAssignment: {
      title: 'CS336 Lecture 4 MoE Lab + DeepEP Architecture Study',
      source: 'Stanford CS336 · DeepSeek-AI',
      url: 'https://github.com/stanford-cs336/spring2025-lectures',
      repoUrl: 'https://github.com/deepseek-ai/DeepEP',
      scope: 'Implement SparseMoELayer with {none, aux_loss, aux_free} modes and run active-FLOP matched ablation on data_v1 in lmse/model/moe.py.'
    }
  },
  11: {
    badge: 'Stanford CS336 L11 & A3 · Tsinghua L6–9',
    universities: ['Stanford CS336', 'Tsinghua IIIS'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 11: Scaling Laws (Kaplan, Chinchilla & Beyond)',
      instructor: 'Tatsu Hashimoto (Stanford)',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistId: 'PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistIndex: 11,
      watchDirective: 'Watch Lecture 11 (Scaling Laws) directly via the inline player: IsoFLOPs fitting, Lagrange optimality, and extrapolation pitfalls.'
    },
    primaryReadings: [
      {
        title: 'Stanford CS336 · Executable Lecture 11 (lecture_11.py)',
        source: 'Stanford CS336',
        kind: 'Executable Lecture',
        url: 'https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_11.py',
        scope: 'Walk directly through lecture_11.py Chinchilla IsoFLOPs and parametric loss-fitting code traces.'
      },
      {
        title: 'Tsinghua IIIS · Lectures 6–9: How to Tune and Scale Hyperparameters',
        source: 'Tsinghua University (Prof. Kaifeng Lyu)',
        kind: 'Course Notes',
        url: 'https://kaifeng.ac/llms-from-scratch/2025/',
        scope: 'Study compute-optimal vs inference-optimal scaling regimes.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 3 (Scaling Laws — Full Spec)',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment3-scaling/blob/main/cs336_assignment3_scaling.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment3-scaling',
      scope: 'Fit IsoFLOPs parabolas & Huber parametric Chinchilla laws across WSD-decayed runs in lmse/eval/scaling_fit.py.'
    }
  },
  12: {
    badge: 'Tsinghua IIIS L6–9 · Stanford CS336 L11–12 · Microsoft μP',
    universities: ['Tsinghua IIIS', 'Stanford CS336'],
    primaryLecture: {
      title: 'Stanford CS336 · Scaling Laws Part 2 & Hyperparameter Transfer (μP)',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistId: 'PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistIndex: 12,
      watchDirective: 'Watch Lecture 11–12 inline covering Maximal Update Parametrization (μP), width scaling, and zero-shot LR transfer.'
    },
    primaryReadings: [
      {
        title: 'Tsinghua IIIS · Lectures 6–9: Theory & Practice of μP Hyperparameter Transfer',
        source: 'Tsinghua University (Prof. Kaifeng Lyu)',
        kind: 'Course Notes',
        url: 'https://kaifeng.ac/llms-from-scratch/2025/',
        scope: 'Study Prof. Kaifeng Lyu’s derivation of abc-parametrization and width-invariant feature updates.'
      },
      {
        title: 'Microsoft Research · Official μP Library & Coordinate Check Guide',
        source: 'Microsoft Research (Greg Yang)',
        kind: 'Codebase',
        url: 'https://github.com/microsoft/mup',
        scope: 'Read README + coordinate check walkthrough showing how SP fans out while μP stays flat.'
      }
    ],
    primaryAssignment: {
      title: 'CS336 Assignment 3 + Tsinghua Assignment 2 (100M/120M Pretraining)',
      source: 'Stanford CS336 · Tsinghua IIIS',
      url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment2.pdf',
      repoUrl: 'https://github.com/microsoft/mup',
      scope: 'Pass 10-step μP Coordinate Check across widths 128..1024 and train LMSE-120M-Base saving trajectory checkpoints in lmse/optim/mup.py.'
    }
  },
  13: {
    badge: 'Anthropic Circuits Monograph · TransformerLens',
    universities: ['Anthropic Research', 'Stanford CS336'],
    primaryLecture: {
      title: 'Anthropic · A Mathematical Framework for Transformer Circuits (Primary Text)',
      instructor: 'Nelson Elhage, Neel Nanda, Chris Olah (Anthropic)',
      url: 'https://transformer-circuits.pub/2021/framework/index.html',
      watchDirective: 'Study the interactive circuits monograph directly: trace residual stream paths, QK/OV circuit decompositions, and 2-layer induction composition.'
    },
    primaryReadings: [
      {
        title: 'Anthropic · In-Context Learning and Induction Heads',
        source: 'Anthropic Research',
        kind: 'Monograph',
        url: 'https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html',
        scope: 'Read the full 6-argument causal evidence chain linking induction head phase changes to ICL.'
      },
      {
        title: 'TransformerLens · Official Mechanistic Interpretability Tutorials',
        source: 'Neel Nanda / TransformerLens',
        kind: 'Codebase',
        url: 'https://github.com/TransformerLensOrg/TransformerLens',
        scope: 'Inspect HookedTransformer design, Logit Lens, and Resample/Mean Activation Patching demos.'
      }
    ],
    primaryAssignment: {
      title: 'Circuit & Causal Patching Audit on Your Own LMSE-120M-Base Trajectory',
      source: 'Anthropic Circuits · LMSE Lab',
      url: 'https://arxiv.org/abs/2309.16042',
      repoUrl: 'https://github.com/TransformerLensOrg/TransformerLens',
      scope: 'Instrument LMSE-120M-Base checkpoints [0..final] with HookedLMSE, plot induction phase transition, and run activation patching in lmse/interp/circuits.py.'
    }
  },
  14: {
    badge: 'Anthropic Superposition & SAEs · OpenAI SAE',
    universities: ['Anthropic Research', 'OpenAI Research'],
    primaryLecture: {
      title: 'Anthropic · Toy Models of Superposition & Scaling Monosemanticity',
      instructor: 'Anthropic Interpretability Team',
      url: 'https://transformer-circuits.pub/2022/toy_model/index.html',
      watchDirective: 'Study the interactive phase-diagram monograph on superposition geometry before reading Scaling Monosemanticity.'
    },
    primaryReadings: [
      {
        title: 'Anthropic · Scaling Monosemanticity: Extracting Interpretable Features',
        source: 'Anthropic Research',
        kind: 'Monograph',
        url: 'https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html',
        scope: 'Study SAE training diagnostics, dead features, feature splitting, and causal steering evaluations.'
      },
      {
        title: 'OpenAI · Official TopK Sparse Autoencoder Reference Repo',
        source: 'OpenAI Research',
        kind: 'Codebase',
        url: 'https://github.com/openai/sparse_autoencoder',
        scope: 'Inspect TopK activation, AuxK dead-latent revival loss, and unit-norm decoder gradient projection.'
      }
    ],
    primaryAssignment: {
      title: 'Modular Addition Grokking + Layer-6 TopK SAE on LMSE-120M-Base',
      source: 'OpenAI SAE · LMSE Lab',
      url: 'https://arxiv.org/abs/2406.04093',
      repoUrl: 'https://github.com/openai/sparse_autoencoder',
      scope: 'Reproduce Grokking Fourier circuits and train an 8x TopK SAE hitting >85% CE Recovered on LMSE-120M-Base in lmse/interp/sae.py.'
    }
  },
  15: {
    badge: 'Stanford CS336 L5–6 · PKU L10 · Tsinghua A1B · DeepMind Part 1',
    universities: ['Stanford CS336', 'Peking University', 'Tsinghua IIIS', 'Google DeepMind'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 6: GPU Architecture, Kernels & Triton',
      instructor: 'Percy Liang (Stanford)',
      url: 'https://www.youtube.com/watch?v=xnDHaNUvHBg',
      youtubeId: 'xnDHaNUvHBg',
      watchDirective: 'Watch Lecture 6 directly: GPU SM/SRAM/HBM hierarchy, roofline analysis, kernel fusion, and live Triton kernel authoring.'
    },
    primaryReadings: [
      {
        title: 'PKU DLOpt · Lecture 10: FlashAttention & IO-Awareness (22_FlashAttention.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/22_FlashAttention.pdf',
        scope: 'Study HBM vs SRAM IO complexity proof and online softmax tiled recurrences.'
      },
      {
        title: 'DeepMind Scaling Book · Part 1: Intro to Rooflines & Arithmetic Intensity',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/rooflines/',
        scope: 'Work through all visual roofline exercises separating compute-bound and bandwidth-bound ops.'
      },
      {
        title: 'Stanford CS336 · Executable Lecture 06 (lecture_06.py — GPU & Triton)',
        source: 'Stanford CS336',
        kind: 'Executable Lecture',
        url: 'https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_06.py',
        scope: 'Step directly through lecture_06.py benchmarking, profiling, and Triton kernel examples.'
      },
      {
        title: 'Triton Official · Tutorial 06: Fused FlashAttention',
        source: 'OpenAI Triton',
        kind: 'Docs',
        url: 'https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html',
        scope: 'Read the forward block-pointer kernel, causal block skipping, and autotuning grid.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 Assignment 2 (§4) + Tsinghua Assignment 1B (Triton Attention)',
      source: 'Stanford CS336 · Tsinghua IIIS',
      url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1B.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment2-systems',
      scope: 'Implement Triton FlashAttention Forward supporting unaligned T & causal masking in lmse/kernels/flash_fwd.py.'
    }
  },
  16: {
    badge: 'Stanford CS336 L6 & A2 · PKU L4 & L10 · MIT 6.172',
    universities: ['Stanford CS336', 'Peking University', 'MIT 6.172'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 6 (Triton Backward & GPU Profiling)',
      instructor: 'Percy Liang (Stanford)',
      url: 'https://www.youtube.com/watch?v=xnDHaNUvHBg',
      youtubeId: 'xnDHaNUvHBg',
      watchDirective: 'Review profiling, async CUDA timing, and FlashAttention backward recomputation mechanics.'
    },
    primaryReadings: [
      {
        title: 'PKU DLOpt · Lecture 4: Memory Accounting (12_memory_analysis.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/12_memory_analysis.pdf',
        scope: 'Trace activation memory lifetimes during forward/backward and activation checkpointing savings.'
      },
      {
        title: 'Horace He · Making Deep Learning Go Brrrr From First Principles',
        source: 'PyTorch Core / Meta',
        kind: 'Monograph',
        url: 'https://horace.io/brrr_intro.html',
        scope: 'Study the 3 performance regimes (Compute, Memory Bandwidth, Overhead) and GPU operator fusion.'
      },
      {
        title: 'MIT 6.172 · Lecture 10: Measurement and Timing',
        source: 'MIT OpenCourseWare',
        kind: 'Course Notes',
        url: 'https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/resources/mit6_172f18_lec10/',
        scope: 'Apply rigorous warm-up, variance control, and timing boundary discipline to kernel benchmarks.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 2 (Systems) — FlashAttention Backward + Profiling',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment2-systems',
      scope: 'Implement Triton FlashAttention Backward (D_i, dS_ij, dQ, dK, dV) and drop-in accelerate LMSE-120M-Base in lmse/kernels/flash_bwd.py.'
    }
  },
  17: {
    badge: 'Stanford CS336 L7 & A2 · PKU L12 · DeepMind Part 3 & 5',
    universities: ['Stanford CS336', 'Peking University', 'Google DeepMind'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 7: Parallelism Basics (DDP, Collectives & ZeRO/FSDP)',
      instructor: 'Tatsu Hashimoto (Stanford)',
      url: 'https://www.youtube.com/watch?v=SzpOcwdIL0Y',
      youtubeId: 'SzpOcwdIL0Y',
      watchDirective: 'Watch CS336 Lecture 7 directly inline covering Ring All-Reduce, Reduce-Scatter, All-Gather, and ZeRO-1/2/3.'
    },
    primaryReadings: [
      {
        title: 'DeepMind Scaling Book · Part 3 (Sharding) & Part 5 (Parallelizing Training)',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/training/',
        scope: 'Master exact collective bandwidth equations and FSDP prefetch overlap conditions.'
      },
      {
        title: 'PKU DLOpt · Lecture 12: Distributed Parallelism (19_Parallesm.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/19_Parallesm.pdf',
        scope: 'Work through DDP gradient bucketing and ZeRO stage memory breakdowns.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 2 (§5 & §8.2: Bucketed DDP & Optimizer Sharding)',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf',
      repoUrl: 'https://github.com/stanford-cs336/assignment2-systems',
      scope: 'Implement BucketedDDP and MiniZero1/MiniFSDP with multi-rank gloo/nccl parity in lmse/dist/fsdp_mini.py.'
    }
  },
  18: {
    badge: 'Stanford CS336 L8 · MIT 6.5940 · HF Ultra-Scale Playbook',
    universities: ['Stanford CS336', 'MIT 6.5940', 'HuggingFace Science'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 8: Parallelism 2 (TP, PP, 3D Parallelism & FP8)',
      instructor: 'Tatsu Hashimoto (Stanford)',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistId: 'PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_',
      playlistIndex: 8,
      watchDirective: 'Watch Lecture 8 (Parallelism 2) inline covering Megatron Tensor Parallelism, 1F1B/Zero-Bubble PP, and 3D topology.'
    },
    primaryReadings: [
      {
        title: 'HuggingFace · The Ultra-Scale Playbook: Training LLMs on GPU Clusters',
        source: 'HuggingFace Nanotron Team',
        kind: 'Monograph',
        url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
        scope: 'Read the full 5D Parallelism chapters (TP + Sequence Parallel, 1F1B vs Zero-Bubble PP, Context Parallelism, FP8).'
      },
      {
        title: 'DeepMind Scaling Book · Part 12: How to Think About GPUs (NVLink vs IB)',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/gpus/',
        scope: 'Compare intra-node NVLink TP domains against inter-node InfiniBand PP/DP boundaries.'
      },
      {
        title: 'MIT 6.5940 · Distributed Training Lectures (efficientml.ai)',
        source: 'MIT (Prof. Song Han)',
        kind: 'Course Notes',
        url: 'https://efficientml.ai/',
        scope: 'Cross-check communication-computation overlap diagrams and FP8 mixed-precision scaling.'
      }
    ],
    primaryAssignment: {
      title: 'Megatron TP=2 Implementation + 3D/FP8 Simulator (torch/torchtitan & DeepGEMM)',
      source: 'PyTorch TorchTitan · DeepSeek-AI',
      url: 'https://github.com/pytorch/torchtitan',
      repoUrl: 'https://github.com/deepseek-ai/DeepGEMM',
      scope: 'Implement Column/Row TP Linear parity + 3D/FP8 blockwise simulator in lmse/dist/tp_megatron.py & sim_3d.py.'
    }
  },
  19: {
    badge: 'MIT 6.5940 (Quant) · Tsinghua A1A · CS336 L10 · PKU L18',
    universities: ['MIT 6.5940', 'Tsinghua IIIS', 'Stanford CS336', 'Peking University'],
    primaryLecture: {
      title: 'MIT 6.5940 · Quantization & Efficient LLM Inference (Prof. Song Han)',
      instructor: 'Song Han (MIT HAN Lab)',
      url: 'https://www.youtube.com/@MITHANLab',
      watchDirective: 'Watch MIT 6.5940 Quantization Parts I–II and Efficient LLM Serving lectures on the MIT HAN Lab channel (paired with CS336 Lecture 10).'
    },
    primaryReadings: [
      {
        title: 'MIT 6.5940 · Quantization & AWQ/SmoothQuant Slides (efficientml.ai)',
        source: 'MIT (Prof. Song Han)',
        kind: 'Course Notes',
        url: 'https://efficientml.ai/',
        scope: 'Study activation outliers, SmoothQuant migration, and AWQ activation-aware scaling derivations.'
      },
      {
        title: 'Tsinghua IIIS · Assignment 1A (Qwen3 Weight Loading & Inference)',
        source: 'Tsinghua University (Prof. Kaifeng Lyu)',
        kind: 'Slide PDF',
        url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf',
        scope: 'Follow exact weight mapping and numerical parity validation for loading Qwen checkpoints natively.'
      },
      {
        title: 'DeepMind Scaling Book · Part 8: Serving LLaMA (Paged KV & Continuous Batching)',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/serving-llama/',
        scope: 'Study KV block tables, Copy-on-Write prefix caching, and continuous batching queues.'
      }
    ],
    primaryAssignment: {
      title: 'Tsinghua Assignment 1A (HF Weight Bridge) + MIT 6.5940 AWQ + Mini-PagedKV',
      source: 'Tsinghua IIIS · MIT 6.5940',
      url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf',
      repoUrl: 'https://github.com/mit-han-lab/llm-awq',
      scope: 'Load Qwen2.5/Qwen3-Base into lmse/model/hf_bridge.py (max_diff < 1e-4), then build paged_kv.py + quant.py.'
    }
  },
  20: {
    badge: 'Stanford CS336 L10 · DeepMind Part 7–8 · MIT 6.172',
    universities: ['Stanford CS336', 'Google DeepMind', 'MIT 6.172'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 10: Inference, Speculative Decoding & Serving Systems',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/watch?v=EfM546A79aM',
      youtubeId: 'EfM546A79aM',
      watchDirective: 'Watch CS336 Lecture 10 directly inline covering decode bandwidth walls, speculative decoding rejection sampling, and goodput.'
    },
    primaryReadings: [
      {
        title: 'Stanford CS336 · Executable Lecture 10 (lecture_10.py — Inference)',
        source: 'Stanford CS336',
        kind: 'Executable Lecture',
        url: 'https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_10.py',
        scope: 'Step directly through lecture_10.py KV-caching, speculative decoding, and serving math traces.'
      },
      {
        title: 'DeepMind Scaling Book · Part 7: All About Transformer Inference',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/inference/',
        scope: 'Study prefill vs decode arithmetic intensity crossovers and batch-size latency curves.'
      },
      {
        title: 'DistServe · OSDI 2024 Paper & Official Conference Talk',
        source: 'USENIX OSDI 2024',
        kind: 'Tech Report',
        url: 'https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin',
        scope: 'Watch the OSDI talk and study TTFT/TPOT SLA targets, goodput denominators, and prefill-decode disaggregation.'
      }
    ],
    primaryAssignment: {
      title: 'Speculative Decoding Engine + Open-Loop Goodput Benchmark (vLLM Docs)',
      source: 'Stanford CS336 · vLLM',
      url: 'https://docs.vllm.ai/en/stable/',
      repoUrl: 'https://github.com/vllm-project/vllm',
      scope: 'Implement lossless SpeculativeDecoder with KV rollback & chi-squared test, assembling serving_engine_v1 in lmse/serving/spec_decode.py.'
    }
  },
  21: {
    badge: 'Stanford CS336 L15 & A5 · PKU L19 · Tsinghua A3',
    universities: ['Stanford CS336', 'Peking University', 'Tsinghua IIIS'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 15: Alignment — SFT & Post-Training Foundations',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/watch?v=Dfu7vC9jo4w',
      youtubeId: 'Dfu7vC9jo4w',
      watchDirective: 'Watch Lecture 15 directly: Base→Instruct transformation, chat templates, response loss masking, and post-training data quality.'
    },
    primaryReadings: [
      {
        title: 'PKU LLM · Lecture 19: SFT & RLHF Alignment (Alignment.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/Alignment.pdf',
        scope: 'Study SFT conditional likelihood formulation, prompt masking, and EOS boundary handling.'
      },
      {
        title: 'Tsinghua IIIS · Assignment 3: Post-Training & Conversational SFT',
        source: 'Tsinghua University (Prof. Kaifeng Lyu)',
        kind: 'Slide PDF',
        url: 'https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment3.pdf',
        scope: 'Review Base→Instruct SFT training recipes and evaluation pitfalls.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 5 (Alignment) — SFT & Packing Section',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment5-alignment',
      repoUrl: 'https://github.com/stanford-cs336/assignment5-alignment',
      scope: 'Implement PackedSFTDataset (block-diagonal causal mask + pos_ids reset + EOS supervision) on Qwen-Base in lmse/posttrain/sft.py.'
    }
  },
  22: {
    badge: 'PKU L17 & HW1 · MIT 6.5940 · HuggingFace TRL',
    universities: ['Peking University', 'MIT 6.5940'],
    primaryLecture: {
      title: 'MIT 6.5940 · Parameter-Efficient Fine-Tuning (LoRA / QLoRA / DoRA)',
      instructor: 'Song Han (MIT HAN Lab)',
      url: 'https://www.youtube.com/@MITHANLab',
      watchDirective: 'Watch the MIT 6.5940 Fine-Tuning & LoRA lecture covering low-rank subspace updates, adapter merging, and memory accounting.'
    },
    primaryReadings: [
      {
        title: 'PKU LLM2025 · Lecture 17: Parameter-Efficient Fine-Tuning & LoRA (fine_tune.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/fine_tune.pdf',
        scope: 'Study LoRA rank-r geometry, α/r scaling, initialization dynamics, and optimizer-state memory savings.'
      },
      {
        title: 'PKU LLM Course · Homework 1 Part 3 (LoRA Implementation)',
        source: 'Peking University',
        kind: 'Course Notes',
        url: 'https://pku-llm.ai/course/25spring/homework1/',
        scope: 'Review trainable parameter counting and target-module selection across attention + MLP.'
      }
    ],
    primaryAssignment: {
      title: 'PKU HW1 Part 3 + Full-FT vs LoRA/DoRA Forgetting Frontier Audit',
      source: 'Peking University · LMSE Lab',
      url: 'https://pku-llm.ai/course/25spring/homework1/',
      repoUrl: 'https://github.com/huggingface/trl',
      scope: 'Implement LoRALinear & DoRALinear with merge_and_unload(), plot Target Gain vs data_v1 KL drift, and freeze ckpt_sft in lmse/posttrain/lora.py.'
    }
  },
  23: {
    badge: 'Stanford CS224R L9 · PKU L19 & HW2 · Lilian Weng',
    universities: ['Stanford CS224R', 'Peking University'],
    primaryLecture: {
      title: 'Stanford CS224R · Lecture 9: RL for LLMs & Preference Optimization (Archit Sharma)',
      instructor: 'Archit Sharma (Guest — DPO Lead Author) & Chelsea Finn (Stanford)',
      url: 'https://www.youtube.com/watch?v=EvHRQhMX7_w',
      youtubeId: 'EvHRQhMX7_w',
      watchDirective: 'Watch Stanford CS224R Lecture 9 directly inline: Bradley-Terry reward modeling, RLHF KL regularization, and Goodhart overoptimization.'
    },
    primaryReadings: [
      {
        title: 'PKU LLM · Lecture 19: Reward Modeling & RLHF (Alignment.pdf)',
        source: 'Peking University (Prof. Kun Yuan)',
        kind: 'Slide PDF',
        url: 'https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/Alignment.pdf',
        scope: 'Study Bradley-Terry MLE derivation, prompt-group splitting, and reward calibration.'
      },
      {
        title: 'Lilian Weng · Reward Hacking in Reinforcement Learning',
        source: 'Lilian Weng Research Survey',
        kind: 'Monograph',
        url: 'https://lilianweng.github.io/posts/2024-11-28-reward-hacking/',
        scope: 'Study Goodhart’s Law taxonomy, length exploitation, and Best-of-N KL overoptimization scaling.'
      }
    ],
    primaryAssignment: {
      title: 'PKU Homework 2 (Part 1: Preference Data Audit & Reward Model)',
      source: 'Peking University',
      url: 'https://pku-llm.ai/course/25spring/homework2/',
      repoUrl: 'https://github.com/huggingface/trl',
      scope: 'Train ckpt_rm with length-inverted slice audit and run Best-of-N (N=1..32) Goodhart curve in lmse/posttrain/reward_model.py.'
    }
  },
  24: {
    badge: 'Stanford CS224R L9 · Stanford CS336 L15 · PKU HW2',
    universities: ['Stanford CS224R', 'Stanford CS336', 'Peking University'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 15 (RLHF & DPO) + CS224R Lecture 9 (Archit Sharma)',
      instructor: 'Stanford CS336 & Archit Sharma (CS224R)',
      url: 'https://www.youtube.com/watch?v=Dfu7vC9jo4w',
      youtubeId: 'Dfu7vC9jo4w',
      watchDirective: 'Watch CS336 Lecture 15 (second half on DPO) paired with CS224R Lecture 9 directly from DPO’s lead author.'
    },
    primaryReadings: [
      {
        title: 'Stanford CS224R · Course Portal & Lecture 9 Slides (Preference Optimization)',
        source: 'Stanford University',
        kind: 'Course Notes',
        url: 'https://cs224r.stanford.edu/',
        scope: 'Follow the closed-form KL-RLHF inversion cancelling Z(x) and off-policy distribution shift limits.'
      },
      {
        title: 'PKU LLM Course · Homework 2 Part 2: DPO Implementation & Blinded Eval',
        source: 'Peking University',
        kind: 'Course Notes',
        url: 'https://pku-llm.ai/course/25spring/homework2/',
        scope: 'Check answer-only log-prob masking, ln(2) initial loss sanity check, and blinded 3-way evaluation.'
      }
    ],
    primaryAssignment: {
      title: 'PKU Homework 2 (Part 2: DPO) + CS336 Assignment 5 (DPO/SimPO)',
      source: 'Peking University · Stanford CS336',
      url: 'https://pku-llm.ai/course/25spring/homework2/',
      repoUrl: 'https://github.com/stanford-cs336/assignment5-alignment',
      scope: 'Implement DPO & SimPO from ckpt_sft, reproduce Likelihood Displacement, and run blinded order-swapped eval in lmse/posttrain/dpo.py.'
    }
  },
  25: {
    badge: 'Stanford CS336 L16 · Stanford CS224R L10 · CS336 A5',
    universities: ['Stanford CS336', 'Stanford CS224R'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 16: Post-Training — Online RL & GRPO/RLVR',
      instructor: 'Stanford CS336 Faculty (Spring 2026)',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistId: 'PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistIndex: 16,
      watchDirective: 'Watch Lecture 16 (Post-Training - RLVR) inline covering PPO vs GRPO, critic removal, and k3 KL.'
    },
    primaryReadings: [
      {
        title: 'Stanford CS224R · Lecture 10: RL for LLM Reasoning (Prof. Aviral Kumar)',
        source: 'Stanford / CMU',
        kind: 'Course Notes',
        url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL',
        scope: 'Watch Lecture 10 in the CS224R playlist on policy gradient variance, baselines, and outcome RL.'
      },
      {
        title: 'Volcengine verl · Official HybridEngine GRPO/PPO Codebase',
        source: 'ByteDance / Tsinghua',
        kind: 'Codebase',
        url: 'https://github.com/volcengine/verl',
        scope: 'Inspect core_algos.py for production GRPO group advantage normalization and k3 KL.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 5 (Alignment & RL — GRPO Implementation)',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment5-alignment',
      repoUrl: 'https://github.com/stanford-cs336/assignment5-alignment',
      scope: 'Implement GRPOTrainer wired to serving_engine_v1 + PPO Value Head memory comparison in lmse/posttrain/grpo.py.'
    }
  },
  26: {
    badge: 'Stanford CS336 L16 & A5 · DeepSeek-R1 · DAPO/verl',
    universities: ['Stanford CS336', 'Stanford CS224R', 'DeepSeek-AI'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 16 (RLVR) + CS224R Lecture 10 (Verifiable RL)',
      instructor: 'Stanford CS336 & Aviral Kumar (CS224R)',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistId: 'PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistIndex: 16,
      watchDirective: 'Watch CS336 L16 (RLVR) inline focusing on verifiable reward design, entropy collapse, and length/difficulty bias.'
    },
    primaryReadings: [
      {
        title: 'DAPO Technical Report · Open-Source LLM RL at Scale (Clip-Higher & Dynamic Sampling)',
        source: 'ByteDance / Tsinghua AIR',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2503.14476',
        scope: 'Read §2–3 dissecting the 4 fixes to vanilla GRPO and token-level policy gradient loss.'
      },
      {
        title: 'Lilian Weng · Reward Hacking & Verifier Specification Gaming',
        source: 'Lilian Weng Research Survey',
        kind: 'Monograph',
        url: 'https://lilianweng.github.io/posts/2024-11-28-reward-hacking/',
        scope: 'Audit real-world verifier loopholes in code/math RLVR environments.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS336 · Assignment 5 (Countdown / Math / Code RLVR)',
      source: 'Stanford CS336',
      url: 'https://github.com/stanford-cs336/assignment5-alignment',
      repoUrl: 'https://github.com/volcengine/verl',
      scope: 'Build hardened VerifiableEnv + Dr. GRPO/DAPO upgrades, demonstrate and patch a verifier hack, and train ckpt_reasoner in lmse/posttrain/verifiers.py.'
    }
  },
  27: {
    badge: 'Stanford CS224R L10 · DeepSeek-R1 · Qwen3 Tech Report',
    universities: ['Stanford CS224R', 'DeepSeek-AI'],
    primaryLecture: {
      title: 'Stanford CS224R · Lecture 10: RL for LLM Reasoning (Prof. Aviral Kumar)',
      instructor: 'Aviral Kumar (CMU, Guest at Stanford CS224R)',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL',
      playlistId: 'PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL',
      playlistIndex: 10,
      watchDirective: 'Watch Stanford CS224R Lecture 10 directly inline: emergent CoT exploration vs probability sharpening, pass@1 vs pass@k, and distillation.'
    },
    primaryReadings: [
      {
        title: 'DeepSeek-R1 Technical Report · §2–3 (R1-Zero, Cold-Start & Distillation)',
        source: 'DeepSeek-AI',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2501.12948',
        scope: 'Read §2.2–2.4 & §3.2 comparing R1-Zero pure RL vs 1.5B/7B strong-to-weak distillation.'
      },
      {
        title: 'Qwen3 Technical Report · On-Policy Strong-to-Weak Distillation',
        source: 'Qwen Team',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2505.09388',
        scope: 'Contrast off-policy SFT distillation against on-policy student-rollout KL distillation.'
      }
    ],
    primaryAssignment: {
      title: 'Reasoning Evaluation Harness: Unbiased pass@k, maj@k & Backtracking Audit',
      source: 'Stanford CS224R · LMSE Lab',
      url: 'https://arxiv.org/abs/2107.03374',
      repoUrl: 'https://github.com/stanford-cs336/assignment5-alignment',
      scope: 'Implement numerically stable unbiased pass@k + canonical SymPy maj@k and compare Base vs R1-Zero vs Cold-Start+RL in lmse/eval/reasoning_eval.py.'
    }
  },
  28: {
    badge: 'Stanford CS224R L10 · DeepSeek-R1 §4 · Snell et al.',
    universities: ['Stanford CS224R', 'UC Berkeley / DeepMind'],
    primaryLecture: {
      title: 'Stanford CS224R · Lecture 10: Verifiers, PRMs & Test-Time Compute Scaling',
      instructor: 'Aviral Kumar (Stanford CS224R)',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL',
      playlistId: 'PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL',
      playlistIndex: 10,
      watchDirective: 'Watch the second half of CS224R Lecture 10 inline covering Process Reward Models (PRMs), Beam Search, and test-time scaling.'
    },
    primaryReadings: [
      {
        title: 'Snell et al. (ICLR 2025) · Scaling LLM Test-Time Compute Optimally',
        source: 'UC Berkeley & Google DeepMind',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2408.03314',
        scope: 'Study §3–5 on difficulty binning, PRM beam search vs Best-of-N, and train-vs-test FLOP parity.'
      },
      {
        title: 'DeepSeek-R1 Technical Report · §4 Unsuccessful Attempts (PRM & MCTS)',
        source: 'DeepSeek-AI',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2501.12948',
        scope: 'Read §4 critically to understand why PRMs and MCTS hit reward-hacking walls at 671B scale.'
      }
    ],
    primaryAssignment: {
      title: 'Monte-Carlo PRM + Token-Accounted Step Beam Search in serving_engine_v1',
      source: 'Stanford CS224R · LMSE Lab',
      url: 'https://arxiv.org/abs/2305.20050',
      repoUrl: 'https://github.com/volcengine/verl',
      scope: 'Train ckpt_prm via MC rollouts from ckpt_reasoner and plot difficulty-stratified Accuracy vs Total Test Tokens in lmse/posttrain/prm_search.py.'
    }
  },
  29: {
    badge: 'UC Berkeley CS294-196 (LLM Agents) · SWE-bench',
    universities: ['UC Berkeley CS294-196', 'Princeton NLP'],
    primaryLecture: {
      title: 'UC Berkeley CS294/194-196 · Large Language Model Agents (Tool Use & Coding Agents)',
      instructor: 'Dawn Song (UC Berkeley) & Xinyun Chen (Google DeepMind)',
      url: 'https://llmagents-learning.org/',
      watchDirective: 'Watch the Agent Foundations, Tool-Use/Planning, and SWE/Coding Agent lectures on the UC Berkeley CS294-196 course hub.'
    },
    primaryReadings: [
      {
        title: 'Lilian Weng · LLM Powered Autonomous Agents',
        source: 'Lilian Weng Research Survey',
        kind: 'Monograph',
        url: 'https://lilianweng.github.io/posts/2023-06-23-agent/',
        scope: 'Study agent planning, memory, tool-use interfaces, and common multi-turn failure modes.'
      },
      {
        title: 'SWE-bench (ICLR 2024) · Sandboxed Verifiable Agent Evaluation',
        source: 'Princeton NLP',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2310.06770',
        scope: 'Study execution-based FAIL_TO_PASS / PASS_TO_PASS environment design and contamination guards.'
      }
    ],
    primaryAssignment: {
      title: 'UC Berkeley LLM Agents Lab — Sandboxed Multi-Turn POMDP & STaR/RFT',
      source: 'UC Berkeley CS294-196 · LMSE Lab',
      url: 'https://llmagents-learning.org/',
      repoUrl: 'https://github.com/PeterGriffinJin/Search-R1',
      scope: 'Build sandboxed Search+Python AgentEnv with exact BPE-safe <obs> token masking and run 2-round RFT in lmse/agent_rl/env.py & rft.py.'
    }
  },
  30: {
    badge: 'UC Berkeley CS294-196 · Stanford CS336 L16 · Search-R1',
    universities: ['UC Berkeley CS294-196', 'Stanford CS336'],
    primaryLecture: {
      title: 'UC Berkeley CS294-196 · Agent Learning, Reasoning & Multi-Turn RL',
      instructor: 'UC Berkeley RDI Faculty & Guest Speakers',
      url: 'https://llmagents-learning.org/',
      watchDirective: 'Study the Agent RL & Search-Interleaved Reasoning lectures on the Berkeley CS294-196 hub paired with Search-R1 codebase.'
    },
    primaryReadings: [
      {
        title: 'Search-R1 (2025) · Official Paper & Multi-Turn Retrieved-Token Masking Repo',
        source: 'UIUC / Search-R1 Authors',
        kind: 'Codebase',
        url: 'https://github.com/PeterGriffinJin/Search-R1',
        scope: 'Read exact retrieved-token masking inside both policy gradient AND KL loss plus multi-turn rollout engine.'
      },
      {
        title: 'ToolRL (2025) · Verifiable Tool-Use Reward Design',
        source: 'ToolRL Authors',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2504.13958',
        scope: 'Study format + tool-efficiency reward shaping and anti-lazy-collapse design.'
      }
    ],
    primaryAssignment: {
      title: 'Multi-Turn Agentic GRPO vs Prompted ReAct & RFT Benchmark',
      source: 'UC Berkeley CS294-196 · Search-R1',
      url: 'https://arxiv.org/abs/2503.09516',
      repoUrl: 'https://github.com/PeterGriffinJin/Search-R1',
      scope: 'Train ckpt_agent with observation masking + success-gated efficiency + fault-injection recovery in lmse/agent_rl/multiturn_grpo.py.'
    }
  },
  31: {
    badge: 'Tsinghua IIIS L13 · DeepMind Part 6 & 12 · DeepSeek-V3 / Qwen3',
    universities: ['Tsinghua IIIS', 'Google DeepMind'],
    primaryLecture: {
      title: 'Tsinghua IIIS · Lecture 13: How Are Frontier Models (Qwen / DeepSeek) Built?',
      instructor: 'Kaifeng Lyu (Tsinghua IIIS)',
      url: 'https://kaifeng.ac/llms-from-scratch/2025/',
      watchDirective: 'Study Tsinghua Lecture 13 alongside DeepSeek-V3, Qwen3, and Gemma-3 technical reports as a full-stack co-design seminar.'
    },
    primaryReadings: [
      {
        title: 'DeepSeek-V3 Technical Report (Full Architecture + Systems Co-Design)',
        source: 'DeepSeek-AI',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2412.19437',
        scope: 'Audit §§2–3: MLA, DeepSeekMoE, MTP, FP8 blockwise scaling, DualPipe, and H800 GPU-hour MFU.'
      },
      {
        title: 'Qwen3 & Gemma-3 Technical Reports (Design-Space Contrast)',
        source: 'Qwen Team · Google DeepMind',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2505.09388',
        scope: 'Contrast Qwen3 GQA+QK-Norm & 36T tokens vs Gemma-3 5:1 local-global sliding window attention.'
      },
      {
        title: 'DeepMind Scaling Book · Part 6: Training LLaMA 3 at Scale',
        source: 'Google DeepMind',
        kind: 'Textbook Chapter',
        url: 'https://jax-ml.github.io/scaling-book/training-llama/',
        scope: 'Cross-check end-to-end MFU, memory, and cluster topology forensic calculations.'
      }
    ],
    primaryAssignment: {
      title: 'Technical Report Forensics: Back-of-the-Envelope MFU & Co-Design Audit',
      source: 'Tsinghua IIIS · DeepMind Scaling Book',
      url: 'https://arxiv.org/abs/2412.19437',
      repoUrl: 'https://github.com/deepseek-ai/FlashMLA',
      scope: 'Build autopsy_calculator.py auditing DeepSeek-V3 vs Qwen3 vs Gemma-3 active params, 128K KV bytes, EP comm, and implied MFU.'
    }
  },
  32: {
    badge: 'Tsinghua IIIS L14 · DeepSeek-R1 · Kimi k1.5 · OpenRLHF',
    universities: ['Tsinghua IIIS', 'DeepSeek-AI', 'Moonshot AI'],
    primaryLecture: {
      title: 'Tsinghua IIIS · Lecture 14: System Designs for Post-Training & Async RL',
      instructor: 'Kaifeng Lyu (Tsinghua IIIS)',
      url: 'https://kaifeng.ac/llms-from-scratch/2025/',
      watchDirective: 'Study Tsinghua Lecture 14 on decoupled rollout–learner RL systems, weight sync, and straggler mitigation.'
    },
    primaryReadings: [
      {
        title: 'Kimi k1.5 Technical Report · Long-Context RL & Online Policy Mirror Descent',
        source: 'Moonshot AI',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2501.12599',
        scope: 'Study per-group normalized length penalties, long-to-short transfer, and distributed RL engine design.'
      },
      {
        title: 'OpenRLHF & verl · Production Async RLHF / GRPO Architecture Repos',
        source: 'OpenRLHF · ByteDance verl',
        kind: 'Codebase',
        url: 'https://github.com/OpenRLHF/OpenRLHF',
        scope: 'Inspect Ray actor–learner placement, vLLM weight broadcast, and importance sampling clipping.'
      }
    ],
    primaryAssignment: {
      title: 'Async Stale-Policy GRPO Stress Test & CISPO/TIS Mitigation',
      source: 'Tsinghua IIIS · OpenRLHF',
      url: 'https://arxiv.org/abs/2501.12599',
      repoUrl: 'https://github.com/volcengine/verl',
      scope: 'Inject Δ=0..8 rollout staleness lag into your W13/W15 GRPO trainer and benchmark Truncated IS in lmse/agent_rl/async_staleness.py.'
    }
  },
  33: {
    badge: 'Stanford CS336 L4 (2026) · FLA · Mamba-2 · NSA',
    universities: ['Stanford CS336', 'MIT / NVIDIA / DeepSeek'],
    primaryLecture: {
      title: 'Stanford CS336 · Lecture 4 (Spring 2026): Attention Alternatives (SSMs, Linear & Sparse)',
      instructor: 'Stanford CS336 Faculty',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistId: 'PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistIndex: 4,
      watchDirective: 'Watch CS336 Spring 2026 Lecture 4 inline covering Mamba-2 SSD, DeltaNet, hybrid layers, and sparse attention.'
    },
    primaryReadings: [
      {
        title: 'Gated DeltaNet (ICLR 2025) & Titans (2025) Primary Papers',
        source: 'MIT / NVIDIA / Google Research',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2412.06464',
        scope: 'Derive the Gated Delta Rule as 1 step of online gradient descent and inspect MQAR state-capacity cliffs.'
      },
      {
        title: 'fla-org/flash-linear-attention · Production Triton Kernels (DeltaNet, Mamba-2, NSA)',
        source: 'Flash Linear Attention Org',
        kind: 'Codebase',
        url: 'https://github.com/fla-org/flash-linear-attention',
        scope: 'Inspect chunkwise WY-transform parallel kernels for Gated DeltaNet and hardware-aligned NSA.'
      }
    ],
    primaryAssignment: {
      title: 'SequenceMixer Shootout: GatedDeltaNet vs Softmax vs 3:1 Hybrid on MQAR & data_v1',
      source: 'Stanford CS336 · FLA',
      url: 'https://arxiv.org/abs/2502.11089',
      repoUrl: 'https://github.com/fla-org/flash-linear-attention',
      scope: 'Implement GatedDeltaNetMixer(SequenceMixer) and map the exact MQAR state-capacity breakdown vs 3:1 Hybrid in lmse/model/deltanet_ttt.py.'
    }
  },
  34: {
    badge: 'Stanford CS336 Frontier · DeepSeek MTP · LLaDA · Recurrent-Depth',
    universities: ['Stanford CS336', 'UMD / Renmin / Meta FAIR'],
    primaryLecture: {
      title: 'Stanford CS336 · Frontier Architectures & Post-Autoregressive Seminars',
      instructor: 'Stanford CS336 Faculty (2025/2026)',
      url: 'https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistId: 'PLoROMvodv4rMqXOcazWaTUHhq-yembLCV',
      playlistIndex: 17,
      watchDirective: 'Watch the CS336 frontier lectures inline alongside DeepSeek-V3 §2.4 (MTP) and LLaDA/Recurrent-Depth papers.'
    },
    primaryReadings: [
      {
        title: 'LLaDA (2025) · Large Language Diffusion Models Paper & Official Repo',
        source: 'GSAI Renmin University',
        kind: 'Codebase',
        url: 'https://github.com/ML-GSAI/LLaDA',
        scope: 'Study continuous-time masked diffusion ELBO (1/t weighting), bidirectional Reversal Curse recovery, and remasking.'
      },
      {
        title: 'Geiping et al. (2025) · Scaling Test-Time Compute with Recurrent-Depth Latent Reasoning',
        source: 'UMD / ELLIS / Lawrence Livermore',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2502.05171',
        scope: 'Study Prelude–RecurrentCore–Coda architecture, randomized training loop depth R, and input injection.'
      }
    ],
    primaryAssignment: {
      title: 'Frontier Prototype: MTP Self-Speculative Head OR Recurrent-Depth Latent Loop',
      source: 'LMSE Frontier Seminar',
      url: 'https://arxiv.org/abs/2404.19737',
      repoUrl: 'https://github.com/ML-GSAI/LLaDA',
      scope: 'Implement MTP k=2 head (wired to serving_engine_v1) or RecurrentDepthBlock (R=1..12 TTC curve) in lmse/model/mtp_recurrent.py.'
    }
  },
  35: {
    badge: 'Stanford CS224N Research · MIT 18.05',
    universities: ['Stanford CS224N', 'MIT 18.05'],
    primaryLecture: {
      title: 'Stanford CS224N · Research Problem Formulation & Gap Audit Guidelines',
      instructor: 'Stanford NLP Faculty',
      url: 'https://web.stanford.edu/class/cs224n/project/project-proposal-instructions-spr2024-updated.pdf',
      watchDirective: 'Read the official Stanford CS224N Proposal Instructions directly: separate engineering mashups from crisp, falsifiable scientific claims.'
    },
    primaryReadings: [
      {
        title: 'MIT 18.05 · Class 24: Bootstrap Confidence Intervals & Statistical Power',
        source: 'MIT OpenCourseWare',
        kind: 'Slide PDF',
        url: 'https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/resources/mit18_05_s22_lec24_pdf/',
        scope: 'Compute Minimum Detectable Effect (MDE) and paired seed power before locking your Capstone scope.'
      },
      {
        title: 'Shumailov et al. (Nature 2024) & DeepSeek-R1 §4 (Exemplars of Negative/Limit Framing)',
        source: 'Oxford / DeepSeek-AI',
        kind: 'Tech Report',
        url: 'https://www.nature.com/articles/s41586-024-07566-y',
        scope: 'Study how leading papers turn theoretical boundaries and failed approaches into high-impact science.'
      }
    ],
    primaryAssignment: {
      title: 'Stanford CS224N Capstone Stage 1 — Empirical Gap Audit & MDE Power Check',
      source: 'Stanford CS224N · MIT 18.05',
      url: 'https://web.stanford.edu/class/cs224n/project/project-proposal-instructions-spr2024-updated.pdf',
      scope: 'Audit 3 gaps observed in your W1–W17 lmse-lab/ logs, compute MDE, and lock 1 Capstone question in experiments/capstone/gap_audit.md.'
    }
  },
  36: {
    badge: 'Stanford CS224N Proposal · MIT 18.05 Studio 10',
    universities: ['Stanford CS224N', 'MIT 18.05'],
    primaryLecture: {
      title: 'Stanford CS224N · Pre-Registered Research Proposal & Equal-Budget Baselines',
      instructor: 'Stanford NLP Faculty',
      url: 'https://web.stanford.edu/class/cs224n/project/project-proposal-instructions-spr2024-updated.pdf',
      watchDirective: 'Follow the CS224N proposal structure verbatim: Research Question, Falsifiable Hypothesis, Baselines, Ablation Matrix, and Disproof Trigger.'
    },
    primaryReadings: [
      {
        title: 'MIT 18.05 · Studio 10: Bootstrap Resampling Exercises',
        source: 'MIT OpenCourseWare',
        kind: 'Slide PDF',
        url: 'https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_studio10-instructions.pdf',
        scope: 'Adapt independent-unit bootstrap resampling directly to your Capstone test prompt/trace units.'
      }
    ],
    primaryAssignment: {
      title: '2-Page Pre-Registered Proposal + SHA-256 Hash-Locked Test Split',
      source: 'Stanford CS224N',
      url: 'https://web.stanford.edu/class/cs224n/project/project-proposal-instructions-spr2024-updated.pdf',
      scope: 'Complete equal-budget Dev tuning (<=6 trials/method), hash-lock held-out test split, and tag experiments/capstone/proposal.md.'
    }
  },
  37: {
    badge: 'MIT 18.05 · MIT 6.172 · Stanford CS224N Milestone',
    universities: ['MIT 18.05', 'MIT 6.172', 'Stanford CS224N'],
    primaryLecture: {
      title: 'MIT 6.172 · Lecture 10: Experimental Rigor, Run-Order Control & Variance',
      instructor: 'Charles Leiserson & Julian Shun (MIT)',
      url: 'https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/resources/mit6_172f18_lec10/',
      watchDirective: 'Study MIT 6.172 Lecture 10 on counterbalancing run order, eliminating thermal/cache confounds, and logging raw manifests.'
    },
    primaryReadings: [
      {
        title: 'Stanford CS224N · Project Milestone Instructions (Preliminary Results & Controls)',
        source: 'Stanford University',
        kind: 'Docs',
        url: 'https://web.stanford.edu/class/cs224n/project/Project_Milestone_Instructions.pdf',
        scope: 'Follow milestone reporting rules: paired multi-seed tables, compute accounting, and zero silent drops.'
      }
    ],
    primaryAssignment: {
      title: 'Multi-Seed Paired Execution Harness & Raw JSONL Manifest Archive',
      source: 'MIT 6.172 · MIT 18.05',
      url: 'https://web.stanford.edu/class/cs224n/project/Project_Milestone_Instructions.pdf',
      scope: 'Execute 3 paired seeds on locked configs and compute paired bootstrap 95% CIs + McNemar tests in experiments/capstone/run_matrix.py.'
    }
  },
  38: {
    badge: 'Stanford CS224N Milestone · PyTorch Profiler',
    universities: ['Stanford CS224N', 'PyTorch Core'],
    primaryLecture: {
      title: 'Stanford CS224N · Quantitative Ablations, Confound Controls & Error Taxonomy',
      instructor: 'Stanford NLP Faculty',
      url: 'https://web.stanford.edu/class/cs224n/project/Project_Milestone_Instructions.pdf',
      watchDirective: 'Apply the CS224N analysis rubric: leave-one-out component ablations, length/FLOP confound controls, and 20-case failure inspection.'
    },
    primaryReadings: [
      {
        title: 'Dr. GRPO (2025) & LoRA Forgets Less (2024) — Confound-Busting Exemplars',
        source: 'Sea AI Lab · Databricks Mosaic',
        kind: 'Tech Report',
        url: 'https://arxiv.org/abs/2503.20783',
        scope: 'Study how both papers construct a single decisive control experiment that refutes a naive explanation.'
      },
      {
        title: 'PyTorch Profiler Official Recipe (Hardware/Runtime Evidence)',
        source: 'PyTorch Docs',
        kind: 'Docs',
        url: 'https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html',
        scope: 'Attach profiler traces for any latency/VRAM ablation claim rather than rough host wall-clock timers.'
      }
    ],
    primaryAssignment: {
      title: 'Leave-One-Out Ablation Matrix & Failure Boundary Forensics Script',
      source: 'Stanford CS224N',
      url: 'https://web.stanford.edu/class/cs224n/project/Project_Milestone_Instructions.pdf',
      scope: 'Run component ablations + 1 confound control + boundary breaking-point test in experiments/capstone/ablation_analysis.py.'
    }
  },
  39: {
    badge: 'Stanford CS224N Final Report · Tsinghua IIIS Standards',
    universities: ['Stanford CS224N', 'Tsinghua IIIS'],
    primaryLecture: {
      title: 'Stanford CS224N · Final Project Report Guidelines (ICLR/NeurIPS Standard)',
      instructor: 'Stanford NLP Faculty',
      url: 'https://web.stanford.edu/class/cs224n/project/CS224N_Final_Project_Report_Instructions_2025.pdf',
      watchDirective: 'Read the complete 2025 CS224N Final Report Instructions: claim-to-table traceability, self-contained captions, and honest Limitations.'
    },
    primaryReadings: [
      {
        title: 'Tsinghua IIIS · Course Project Artifact & Reproducibility Guidelines',
        source: 'Tsinghua University (Prof. Kaifeng Lyu)',
        kind: 'Course Notes',
        url: 'https://kaifeng.ac/llms-from-scratch/2025/',
        scope: 'Verify clean-environment 1-command reproduction and log-to-table checksum traceability.'
      }
    ],
    primaryAssignment: {
      title: '6–8 Page Conference Technical Paper + 1-Command reproduce.sh',
      source: 'Stanford CS224N · Tsinghua IIIS',
      url: 'https://web.stanford.edu/class/cs224n/project/CS224N_Final_Project_Report_Instructions_2025.pdf',
      scope: 'Draft 6–8 page paper with programmatically exported tables/figures and verified reproduce.sh in experiments/capstone/paper/.'
    }
  },
  40: {
    badge: 'Tsinghua IIIS L15 (Defense) · Stanford CS224N · ICLR Rubric',
    universities: ['Tsinghua IIIS', 'Stanford CS224N'],
    primaryLecture: {
      title: 'Tsinghua IIIS · Lecture 15: Individual Research Defense & Transfer Audit',
      instructor: 'Kaifeng Lyu (Tsinghua IIIS)',
      url: 'https://kaifeng.ac/llms-from-scratch/2025/',
      watchDirective: 'Prepare your 10-minute presentation + 15-minute adversarial Q&A defense following Tsinghua Lecture 15 and ICLR peer-review standards.'
    },
    primaryReadings: [
      {
        title: 'Stanford CS224N · Evaluation & Defense Rubric (Final Report Instructions)',
        source: 'Stanford University',
        kind: 'Docs',
        url: 'https://web.stanford.edu/class/cs224n/project/CS224N_Final_Project_Report_Instructions_2025.pdf',
        scope: 'Score your own paper mercilessly across Soundness, Experimental Fairness, Statistical Rigor, and Significance.'
      }
    ],
    primaryAssignment: {
      title: 'Adversarial Reviewer #2 Rebuttal (with 1 Executed Control Run) & Transfer Plan',
      source: 'Tsinghua IIIS · Stanford CS224N',
      url: 'https://kaifeng.ac/llms-from-scratch/2025/',
      scope: 'Write 2 adversarial reviews, execute 1 rebuttal micro-control experiment, and draft Cross-Domain Transfer Plan in experiments/capstone/rebuttal.md.'
    }
  }
};
