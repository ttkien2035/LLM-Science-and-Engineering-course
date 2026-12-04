const PAPERS = [
  [
    "attention",
    "Attention Is All You Need",
    2017,
    2,
    3,
    "Architecture",
    "https://arxiv.org/abs/1706.03762",
    "Read Section 3.2 and the architecture diagram. How does scaling by the square root of head dimension affect the softmax distribution?",
    "Hold Q and K fixed, vary the scaling factor, and plot attention entropy. State which part of the proposed mechanism this small test examines."
  ],
  [
    "gqa",
    "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints",
    2023,
    3,
    5,
    "Architecture",
    "https://arxiv.org/abs/2305.13245",
    "Compare the three attention variants in the paper’s diagram. How might sharing KV heads affect cache size and model quality through different mechanisms?",
    "Keep query heads and dimensions fixed. Measure cache bytes with two KV-head counts and compare with your prediction."
  ],
  [
    "dedup",
    "Deduplicating Training Data Makes Language Models Better",
    2022,
    4,
    7,
    "Pretraining data",
    "https://aclanthology.org/2022.acl-long.577/",
    "Distinguish duplication within training from overlap between training and validation. Which measurement does each distort?",
    "Create a corpus with controlled duplicates. Measure overlap before and after processing and compare with your week-six loss curves."
  ],
  [
    "compute",
    "Training Compute-Optimal Large Language Models",
    2022,
    6,
    12,
    "Pretraining data",
    "https://arxiv.org/abs/2203.15556",
    "How do the authors allocate compute between parameters and tokens? Which quantities change when you hold only the step count fixed?",
    "Estimate compute for two small configurations before running them. Explain why two points cannot establish a scaling law."
  ],
  [
    "flash",
    "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
    2022,
    8,
    15,
    "Training systems",
    "https://arxiv.org/abs/2205.14135",
    "Follow the score matrix through tiled attention. Which transfers between on-chip and off-chip memory does the algorithm avoid?",
    "Compare outputs, peak memory, and time at matched dtype and mask. Report a shape where your own kernel is slow."
  ],
  [
    "paged",
    "Efficient Memory Management for Large Language Model Serving with PagedAttention",
    2023,
    10,
    19,
    "Serving",
    "https://arxiv.org/abs/2309.06180",
    "How does the paper define wasted KV-cache memory? How does the benefit depend on request lengths?",
    "Using lengths from your benchmark, calculate unused space in the last block for two block sizes and compare with reserving the maximum length."
  ],
  [
    "distserve",
    "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving",
    2024,
    11,
    21,
    "Serving",
    "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin",
    "Read the latency targets and baseline selection. When can high throughput coexist with low goodput?",
    "Recompute goodput from a single-GPU log at two latency thresholds. Identify which claims in the paper require multi-GPU infrastructure."
  ],
  [
    "lora",
    "LoRA: Low-Rank Adaptation of Large Language Models",
    2021,
    12,
    23,
    "Post-training",
    "https://arxiv.org/abs/2106.09685",
    "Which weights stay frozen? How does adapter rank affect the number of trainable parameters?",
    "Calculate adapter parameters for one layer and compare against code. Try two ranks under the same token budget."
  ],
  [
    "dpo",
    "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    2023,
    13,
    25,
    "Post-training",
    "https://arxiv.org/abs/2305.18290",
    "Trace the roles of policy, reference, and beta in the objective. When does the preference margin equal zero?",
    "Calculate one pair’s loss by hand, compare with PyTorch, and inspect gradient direction after swapping the responses."
  ],
  [
    "rlve",
    "RLVE: Scaling Up Reinforcement Learning for Language Models with Adaptive Verifiable Environments",
    2026,
    13,
    26,
    "Further reading",
    "https://proceedings.mlr.press/v306/zeng26j.html",
    "Connect DPO to RL with verifiable rewards. Who generates tasks, who supplies rewards, and how does difficulty adapt?",
    "Design a small automatically graded task, write a counterexample for the verifier, and explain how to hold out test problems."
  ]
].map(([id,title,year,week,lesson,topic,url,question,trial])=>({id,title,year,week,lesson,topic,url,question,trial}));
