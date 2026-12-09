const UNIVERSITY = {
  "book": [
    "Jurafsky & Martin · Ch. 3, N-gram language models",
    "https://web.stanford.edu/~jurafsky/slp3/3.pdf"
  ],
  "pk": [
    "Peking University · Foundation Models 2026",
    "https://kunyuan827.github.io/llm2026/"
  ],
  "thu": [
    "Tsinghua IIIS · LLMs from Scratch 2025",
    "https://kaifeng.ac/llms-from-scratch/2025/"
  ],
  "cs": [
    "Stanford CS336 · Spring 2026",
    "https://cs336.stanford.edu/"
  ],
  "hw1": [
    "PKU · HW1 (Chinese)",
    "https://pku-llm.ai/course/25spring/homework1/"
  ],
  "hw2": [
    "PKU · HW2 (Chinese)",
    "https://pku-llm.ai/course/25spring/homework2/"
  ],
  "timing": [
    "MIT 6.172 · Lecture 10, Measurement and Timing",
    "https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/resources/mit6_172f18_lec10/"
  ],
  "boot": [
    "MIT 18.05 · Class 24, Bootstrap Confidence Intervals",
    "https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/resources/mit18_05_s22_lec24_pdf/"
  ],
  "studio": [
    "MIT 18.05 · Studio 10, Bootstrap intervals",
    "https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_studio10-instructions.pdf"
  ],
  "proposal": [
    "Stanford CS224N · Proposal instructions",
    "https://web.stanford.edu/class/cs224n/project/project-proposal-instructions-spr2024-updated.pdf"
  ],
  "mid": [
    "Stanford CS224N · Project milestone",
    "https://web.stanford.edu/class/cs224n/project/Project_Milestone_Instructions.pdf"
  ],
  "report": [
    "Stanford CS224N · Report guidelines",
    "https://web.stanford.edu/class/cs224n/project/CS224N_Final_Project_Report_Instructions_2025.pdf"
  ],
  "t1A": [
    "Tsinghua IIIS · Assignment 1A",
    "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf"
  ],
  "t1B": [
    "Tsinghua IIIS · Assignment 1B",
    "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1B.pdf"
  ],
  "t2": [
    "Tsinghua IIIS · Assignment 2",
    "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment2.pdf"
  ],
  "t3": [
    "Tsinghua IIIS · Assignment 3",
    "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment3.pdf"
  ],
  "s1": [
    "Stanford CS336 · Assignment 1",
    "https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf"
  ],
  "s2": [
    "Stanford CS336 · Assignment 2",
    "https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf"
  ],
  "s3": [
    "Stanford CS336 · Assignment 3",
    "https://github.com/stanford-cs336/assignment3-scaling/blob/main/cs336_assignment3_scaling.pdf"
  ],
  "s4": [
    "Stanford CS336 · Assignment 4",
    "https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf"
  ]
};
const FOUNDATIONS = [
  {
    "title": "Why does next-token prediction learn a distribution?",
    "start": "Imagine a corpus in which “the sky is” continues with blue three times and gray once. A model that always chooses blue has 75% accuracy whether it gives blue probability 0.75 or 0.999. How can training distinguish calibrated confidence from a risky guess?",
    "derive": "Represent text as a sequence of token IDs. An embedding table turns each index into a vector. A causal network combines the prefix into a hidden state h. The output projection z = Wh + b assigns a real score to every possible next token. Exponentiating and dividing by the total gives probabilities that sum to one. Subtracting the same number from every score leaves each probability unchanged because the common exponential factor cancels.",
    "formula": "p(x₁,…,xₜ) = ∏ᵢ p(xᵢ | x₁,…,xᵢ₋₁)\np(j | prefix) = exp(zⱼ − max z) / Σₖ exp(zₖ − max z)\nL = −(1/N) Σᵢ ln p(yᵢ | prefixᵢ)",
    "example": "With input [BOS, sky, is] and labels [sky, is, blue], the three observed tokens have conditional probabilities 0.5, 0.8 and 0.25. The sequence probability is 0.1. Its total loss is −ln(0.1) = 2.303 nats. Dividing by three gives 0.768 nats per token and perplexity exp(0.768) ≈ 2.154. The last position needs the next token outside the input slice. Supply it from a longer slice, insert EOS at a real boundary, or exclude that position from the mean.",
    "question": "Why is the best probability of blue 0.75? What breaks if the model can see its target?",
    "answer": "Write the mean loss as −0.75 ln q − 0.25 ln(1−q). Its derivative is (q−0.75)/(q(1−q)). The sign changes from negative to positive at 0.75. Seeing the label enables copying, so even near-zero training loss would tell us little about prediction from the prefix alone.",
    "ref": "bengio",
    "prompt": "Read the introduction and model formulation. Which parameters let related contexts share evidence? Contrast that with counting the exact phrase “the sky is” in isolation.",
    "source": [
      "book",
      "Chain rule, likelihood, and perplexity. Derive the probability of a three-token string.",
      "s1",
      "unicode1, unicode2 and cross_entropy. Trace one short sequence by hand first."
    ]
  },
  {
    "title": "What does a merge actually optimize?",
    "start": "The same text can be encoded with different token inventories. Each extra vocabulary entry costs parameters but may shorten the sequence. Start with the quantity the merge procedure can measure directly.",
    "derive": "Given a sequence of symbols, count adjacent pairs inside each permitted segment. Replace one selected pair in a left-to-right pass. Each non-overlapping replacement saves one symbol. Overlapping occurrences complicate the relation between raw frequency and realized savings. Training fixes the order of merges. At inference, learned priority resolves competing splits.",
    "formula": "new length = old length − replacements\nextra embedding parameters = added IDs × hidden width",
    "example": "In aaaa there are three adjacent aa pairs but only two disjoint replacements. Merging aa into X gives XX. Adding X to a tied embedding table of width 512 adds 512 parameters. A byte-level base alphabet can represent unseen UTF-8 text if all bytes remain available and normalization preserves the input.",
    "question": "Can a tokenizer with fewer tokens have higher loss per token and still encode better?",
    "answer": "Yes. For the same 100 source bytes, 50 tokens at 1 nat cost 50 nats. Thirty tokens at 1.5 nats cost 45. Compare total nats divided by the same byte count and ln 2 to get bits per byte. Match normalization and boundary rules.",
    "ref": "bpe",
    "prompt": "Read the subword construction. Identify the initial units in the original method and explain what changes when you initialize with bytes.",
    "source": [
      "cs",
      "Lecture 1, tokenization. Follow the byte representation through a merge.",
      "t1A",
      "Task 1, BPE tokenizer. Start with a small corpus and retain its merge table."
    ]
  },
  {
    "title": "Why scale the dot product before masking?",
    "start": "Attention retrieves a weighted combination of value vectors. The scale of the query–key score determines how strongly one key can dominate. Derive the scale before writing the kernel.",
    "derive": "Assume independent, zero-mean, unit-variance query and key components, with independent products across coordinates. Each product has variance one. Summing d products gives variance d. Dividing by √d brings variance back to one. Causality then restricts each row to keys j ≤ i by assigning negative infinity to future positions before normalization.",
    "formula": "sᵢⱼ = qᵢᵀkⱼ / √d + maskᵢⱼ\nhᵢ = Σⱼ softmax(sᵢ)ⱼ vⱼ",
    "example": "For d = 4 and raw scores [2, 0, 8] at position two, masking gives [1, 0, −∞]. The weights are [0.731, 0.269, 0]. With scalar values [3, 7, 100] the result is about 4.076.",
    "question": "What fails if future probabilities are zeroed after softmax?",
    "answer": "The future score still contributes to the denominator. The surviving weights sum to less than one and can expose information about the future. Renormalizing valid weights restores the ideal result when their sum is positive, though severe underflow can make this unstable.",
    "ref": "attention",
    "prompt": "Inspect scaled dot-product attention and the decoder mask. Which independence assumptions in the variance argument may fail after training?",
    "source": [
      "pk",
      "Lecture 3, attention and Transformer. Follow the dimensions of Q, K and V.",
      "s1",
      "scaled_dot_product_attention and multihead_self_attention. Add a future-token test."
    ]
  },
  {
    "title": "How can a rotation encode relative position?",
    "start": "A decoder needs position information while preserving a path through which signals and gradients can travel across layers. Distinguish the roles of rotary position, normalization, and the residual path.",
    "derive": "For each coordinate pair let R(m) be rotation by mθ. Rotation preserves norm. Moving the query rotation across the dot product transposes it, equivalent to reversing its angle. Composition then leaves only n−m. In a pre-norm block the branch consumes normalized input while the skip connection carries the original representation.",
    "formula": "(R(m)q)ᵀR(n)k = qᵀR(n−m)k\ny = x + Attention(RMSNorm(x))\nz = y + MLP(RMSNorm(y))",
    "example": "Let q = k = [1, 0], θ = π/6 and positions be 2 and 4. The dot product is cos(π/3) = 0.5. Moving both positions forward five steps preserves it. RMSNorm divides by the root mean square plus a numerical safeguard and applies learned channel weights.",
    "question": "Does the rotation identity guarantee identical predictions for a shifted passage?",
    "answer": "Only the pairwise score with fixed underlying q and k is invariant under the shared shift. Changing preceding tokens can change hidden states, available keys, and later scores. Test rotation algebra separately from full-model behavior.",
    "ref": "rope",
    "prompt": "Trace the rotation matrix derivation. Identify where a cache implementation must supply absolute positions for the relative score to hold.",
    "source": [
      "thu",
      "Lectures 4–5, attention and architecture. Trace a residual path.",
      "s1",
      "rmsnorm, rope and transformer_block. Compare one block before stacking layers."
    ]
  },
  {
    "title": "What does grouped-query attention share?",
    "start": "Decode reuses past keys and values because causality fixes earlier hidden states as the prefix grows. Each extra cached scalar occupies memory and may need to be read for the next token.",
    "derive": "If H query heads use G evenly sized groups, H/G queries address the same key and value head. Each query still forms its own weights. Count stored elements by multiplying the independent axes, then multiply by two for K and V. Model weights and temporary buffers are separate costs.",
    "formula": "KV bytes = 2 × layers × batch × tokens × G × head width × bytes per scalar",
    "example": "For 24 layers, batch 2, 2,048 tokens, 8 KV heads, head width 64 and FP16, the cache is 192 MiB. At 32 KV heads it becomes 768 MiB. The number of query heads can stay at 32 in both cases.",
    "question": "Does a fourfold smaller cache imply fourfold faster decode?",
    "answer": "No. Even if cache traffic fell by that ratio, other costs remain. If cache reads were 60% of runtime, the ideal speedup under those assumptions is 1/(0.4 + 0.6/4) ≈ 1.82.",
    "ref": "gqa",
    "prompt": "Locate a quality comparison and a throughput result. Explain why a byte count alone cannot establish either.",
    "source": [
      "pk",
      "Lectures 4 and 18, memory costs and KV cache. Derive the storage equation.",
      "t1A",
      "Qwen3 inference. Isolate the effect of KV grouping in your own comparison."
    ]
  },
  {
    "title": "Under which conditions is cached decoding equivalent?",
    "start": "The full forward pass recomputes an old prefix each time a new token arrives. Caching is valid when appending a suffix cannot change any stored prefix representation.",
    "derive": "Prove it by induction over layers. Initial embeddings at old positions remain fixed. A causal attention row reads only current and earlier positions. Positionwise normalization and MLPs preserve that independence. Thus old projected keys and values remain valid with fixed weights, positions and evaluation settings.",
    "formula": "Kₜ = concat(Kₜ₋₁, kₜ)   ·   Vₜ = concat(Vₜ₋₁, vₜ)\nnew attention row = softmax(qₜ Kₜᵀ / √d) Vₜ",
    "example": "For prefixes of lengths 3, 4 and 5, recomputation projects 12 token positions per layer. A prefill of three followed by two single-token updates projects five. The two decode queries still inspect four and five keys respectively.",
    "question": "Why can identical math produce different sampled text?",
    "answer": "Floating-point reduction order may perturb close logits. Different sampling draws can amplify tiny differences. Feed identical prefixes to both paths, inspect maximum logit error before sampling, and find the earliest divergent layer.",
    "ref": "paged",
    "prompt": "Separate the semantics of a cache from the physical layout used to store it. Which equivalence tests should survive paging?",
    "source": [
      "cs",
      "Lecture 10, inference. Separate prompt processing from incremental decoding.",
      "t1A",
      "Compare your inference implementation against a Qwen3 reference on fixed token IDs."
    ]
  },
  {
    "title": "How does duplication change the learning objective?",
    "start": "A uniform sample of documents gives each stored copy one vote. Repeating a document therefore changes the empirical distribution seen by the learner.",
    "derive": "Suppose document i occurs mᵢ times and has length nᵢ. In a token-averaged loss, its weight is proportional to mᵢnᵢ. Deduplication changes that weighting. Splitting first can also put equivalent passages in training and validation, making it hard to distinguish memorization from generalization.",
    "formula": "weightᵢ = mᵢnᵢ / Σⱼ mⱼnⱼ",
    "example": "Two 100-token documents A and B occur nine times and once. A has 90% of the token weight. Collapsing exact copies gives each 50%. The two training sets now differ in both repetition and mixture.",
    "question": "How would you isolate repetition from subject mix?",
    "answer": "Group duplicates before splitting. Within each topic, replace selected unique documents with repeated ones of comparable length while preserving per-topic token counts. Measure residual shifts in length and difficulty.",
    "ref": "dedup",
    "prompt": "Compare exact-substring and near-duplicate detection. Which kind of contamination can your planned split still miss?",
    "source": [
      "pk",
      "Lecture 16, data preparation. Contrast exact and approximate matches.",
      "s4",
      "Sections 3.1 and 3.2, exact line matching and MinHash. Use a small sample and audit split leakage."
    ]
  },
  {
    "title": "Why does cross-entropy yield the gradient p − y?",
    "start": "Training updates model parameters using errors in score space. Start with the negative log probability assigned to the observed class k and expand the softmax denominator.",
    "derive": "The derivative of −zₖ is −1 at k and zero elsewhere. Differentiating log-sum-exp gives the normalized exponential of each score. Their sum produces the prediction error. For a linear output head z = Wh, the chain rule forms an outer product with h.",
    "formula": "ℓ = ln Σⱼ exp(zⱼ) − zₖ\n∂ℓ/∂zⱼ = pⱼ − 1[j = k]   ·   ∂ℓ/∂W = (p − y)hᵀ",
    "example": "With probabilities [0.7, 0.2, 0.1] and target index two in one-based indexing, the loss is 1.609 and the gradient is [0.7, −0.8, 0.1]. Its components sum to zero because adding the same scalar to all logits preserves softmax.",
    "question": "Why can averaging the losses of two microbatches bias a gradient?",
    "answer": "If one microbatch contains 2 valid tokens and another 8, equal averaging gives each group half the weight. Use weights 0.2 and 0.8, or accumulate summed losses and divide by 10.",
    "ref": "bengio",
    "prompt": "Identify the normalized prediction layer in the model. Which gradients reach an input embedding through the shared hidden representation?",
    "source": [
      "pk",
      "Lecture 6, forward and backward propagation. Trace the output projection.",
      "s1",
      "cross_entropy and training_together. Derive one gradient and overfit a tiny batch."
    ]
  },
  {
    "title": "Why separate weight decay from Adam’s gradient?",
    "start": "A parameter penalty adds λθ to the gradient. Adam scales different coordinates using estimates of their past squared gradients. This interaction changes the strength of regularization across coordinates.",
    "derive": "For ordinary SGD, adding λθ to the gradient gives uniform multiplicative shrinkage. With a diagonal preconditioner D, the penalty becomes Dλθ. AdamW separates shrinkage from the moment-based gradient update. Here m̂ and v̂ are bias-corrected first and second moments.",
    "formula": "θ′ = (1 − ηλ)θ − η m̂ / (√v̂ + ε)",
    "example": "Set θ = [1,1], η = 0.01 and λ = 0.1. A fixed preconditioner diag(1,10) would turn a coupled penalty into decrements [0.001,0.01]. Decoupled shrinkage gives [0.001,0.001] before the adaptive step.",
    "question": "If tokens are fixed and the batch doubles, what changes in decay?",
    "answer": "The number of updates roughly halves. At constant learning rate the accumulated multiplier changes from (1−ηλ)ⁿ to roughly (1−ηλ)^(n/2). Record the update schedule alongside token counts.",
    "ref": "adam",
    "prompt": "Follow the authors’ argument about equivalence under SGD. State exactly which step fails with adaptive preconditioning.",
    "source": [
      "pk",
      "Lectures 8–9, SGD and adaptive updates. Identify the role of moment estimates.",
      "s1",
      "adamw, learning_rate_schedule and gradient_clipping. Fix a token budget."
    ]
  },
  {
    "title": "What state defines a training trajectory?",
    "start": "Treat training as repeated transitions of a stateful system. A reproducible restart must restore everything that influences the next transition.",
    "derive": "At each step, the sampler selects a batch, stochastic layers consume random draws, and the optimizer updates moment estimates. Even when model weights agree, a different data cursor or momentum buffer changes the next gradient or step. Save checkpoints at a well-defined optimizer boundary.",
    "formula": "Sₜ₊₁ = F(Sₜ, batchₜ, random drawsₜ)\nmₜ₊₁ = β mₜ + (1−β)gₜ₊₁",
    "example": "With β = 0.9, old momentum 2 and next gradient 1, the new moment is 1.9. Reset the buffer and the same gradient gives 0.1. Both runs can have identical loss immediately after loading.",
    "question": "What is missing if you save halfway through accumulation?",
    "answer": "The partially accumulated gradients and microstep index, plus data and RNG state. Save after a completed update for a simpler restart contract. Compare the next batch IDs before comparing losses.",
    "ref": "adam",
    "prompt": "Use the optimizer pseudocode to enumerate history-dependent values that a weights-only file would omit.",
    "source": [
      "thu",
      "Pretraining pipeline. Identify state that changes after each optimizer update.",
      "s1",
      "checkpointing and data_loading. Extend the checkpoint to reproduce the data order."
    ]
  },
  {
    "title": "Which budget makes a comparison fair?",
    "start": "Data efficiency depends on which resource is scarce. Equal epochs can give different token counts after deduplication. Equal token counts can expose different numbers of unique examples.",
    "derive": "For dense linear layers, a multiply-add counts as two floating-point operations. Forward costs about 2N operations per token for N active matrix weights. Two backward matrix products add about 4N. The resulting approximation omits attention’s sequence-dependent work and hardware utilization.",
    "formula": "training FLOPs ≈ 6ND   ·   D = processed tokens",
    "example": "A 10M-weight dense model trained on 20M tokens costs roughly 1.2 × 10¹⁵ FLOPs. A 20M model on 10M tokens matches this estimate but receives half as many examples at fixed sequence length.",
    "question": "Why can equal FLOPs give different elapsed time?",
    "answer": "Matrix dimensions, memory bandwidth, padding and accelerator utilization change throughput. Report processed tokens, estimated FLOPs and elapsed time separately, then tie the claim to the chosen budget.",
    "ref": "compute",
    "prompt": "Inspect how the paper constructs equal-compute comparisons. Identify which variables you hold fixed in the deduplication experiment.",
    "source": [
      "pk",
      "Lectures 14 and 16, compute scaling and data composition.",
      "s4",
      "filter_data, inspect_filtered_data and train_model. Compare two corpus variants at equal token counts."
    ]
  },
  {
    "title": "What is an independent replication?",
    "start": "Many tokens from a single trained model give precise information about that run. A claim about the training procedure also depends on variation across initializations and data order.",
    "derive": "Pair each data variant with a shared seed and evaluation set, then compute a within-pair difference. Variation across pairs estimates sensitivity to training randomness. Sampling held-out documents answers a separate question about the evaluation population.",
    "formula": "Δₛ = lossₛ(B) − lossₛ(A)\nSE(mean Δ) = sample SD(Δ) / √n for independent pairs",
    "example": "Loss differences of −0.08, +0.01 and −0.02 give a mean of −0.03 and a standard error around 0.026. With just three pairs, the sign of the effect is uncertain. Show all three observations.",
    "question": "Could thousands of validation windows compensate for one training run?",
    "answer": "They can refine the conditional score for that model. They cannot identify variation across training runs. If windows overlap, sample whole documents or larger independent units when estimating evaluation uncertainty.",
    "ref": "dedup",
    "prompt": "Choose one reported comparison and name its unit of analysis. Describe what a second seed and a second corpus would each tell you.",
    "source": [
      "boot",
      "Resampling and uncertainty. Distinguish seed variation from document variation.",
      "studio",
      "Adapt the resampling exercise to independent runs. Explain why three seeds warrant caution."
    ]
  },
  {
    "title": "Where does training memory go?",
    "start": "A model can fit for inference yet exhaust memory during training. Separate persistent state from tensors retained for differentiation and temporary workspaces.",
    "derive": "Count bytes per parameter for the actual implementation. One mixed-precision arrangement stores a 2-byte weight, 2-byte gradient, 4-byte master weight and two 4-byte Adam moments. Activations depend on batch, length and the execution graph. Allocator reservations may exceed live tensor storage.",
    "formula": "persistent bytes ≈ N × (2 + 2 + 4 + 4 + 4)\npeak live bytes = max over time of simultaneous allocations",
    "example": "For 100M parameters this layout costs about 1.6 GB before activations. One dense FP16 score tensor for batch 2, 16 heads and 4,096 positions costs another 1 GiB. Doubling length quadruples that score tensor.",
    "question": "Which memory term does activation checkpointing reduce?",
    "answer": "It discards selected forward intermediates and recomputes them during backward. Optimizer state is still resident. Verify actual dtypes and which attention backend materializes scores before applying the estimate.",
    "ref": "precision",
    "prompt": "Identify why the authors keep higher-precision state. Explain how loss scaling addresses underflow and where overflow must be detected.",
    "source": [
      "pk",
      "Lectures 4 and 11, model memory and mixed precision.",
      "s2",
      "Section 2.1, memory_profiling and mixed_precision_accumulation. Predict storage before profiling."
    ]
  },
  {
    "title": "Which hardware resource limits a kernel?",
    "start": "A kernel consumes both arithmetic operations and data transfers. Each resource imposes a lower bound on time. The larger bound gives a prediction to compare with the trace.",
    "derive": "Let F be FLOPs, Q bytes transferred at the memory level of interest, P peak compute and B peak bandwidth. Dividing work by the corresponding rate gives two ideal times. Expressing throughput in terms of F/Q yields a roofline bound.",
    "formula": "time ≥ max(F/P, Q/B)\nthroughput ≤ min(P, B × F/Q)",
    "example": "A device with 100 TFLOP/s and 1 TB/s has a ridge point at 100 FLOP/byte. At 20 FLOP/byte the bandwidth ceiling is 20 TFLOP/s. A measurement of 8 TFLOP/s leaves room for launch overhead or poor utilization.",
    "question": "Why can summing kernel times exceed wall-clock time?",
    "answer": "Kernels on different streams can overlap. Report critical-path elapsed time separately from aggregate device work. Compare warmed-up runs and inspect synchronization gaps.",
    "ref": "flash",
    "prompt": "Trace the memory hierarchy assumed by the IO analysis. Which profiler counters could distinguish reduced transfers from faster arithmetic?",
    "source": [
      "timing",
      "Identify the timing boundary, warm-up costs and run-to-run variation.",
      "s2",
      "Section 2.1, benchmarking_script and nsys_profile. Record a trace with the available profiler."
    ]
  },
  {
    "title": "How can softmax run without storing every score?",
    "start": "Each new block can contain a larger maximum. To reuse partial sums, express old and new values in the same exponential scale.",
    "derive": "Store the running max m, denominator l and unnormalized weighted sum u. For a block with scores s and values v, choose m′ as the larger maximum. Multiply the old contributions by exp(m−m′), then add the new shifted exponentials. Divide once at the end.",
    "formula": "l′ = exp(m−m′)l + Σ exp(sᵢ−m′)\nu′ = exp(m−m′)u + Σ exp(sᵢ−m′)vᵢ\noutput = u′/l′",
    "example": "For scores [0, ln 3] and values [2, 6], the first block gives m=0, l=1, u=2. The second rescales old terms by 1/3. The final ratio is (2/3+6)/(1/3+1)=5.",
    "question": "How should an entirely masked initial tile be handled?",
    "answer": "Skip rows with no valid keys in that tile or explicitly track empty state. Subtracting −∞ from −∞ can produce NaN. Define a separate contract for a fully masked row.",
    "ref": "online",
    "prompt": "Find the invariant preserved by each update. Extend the scalar normalizer to the vector numerator needed by attention.",
    "source": [
      "pk",
      "Lecture 10, FlashAttention and memory access. Trace a single query block.",
      "s2",
      "Section 4, flash_forward. Prove the recurrence and implement a blockwise reference first."
    ]
  },
  {
    "title": "Which program owns an output row?",
    "start": "A tiled kernel must compute each query row against every permitted key without conflicting writes. Ownership of the output and validity of each score are separate design choices.",
    "derive": "Assign a query tile to one program. Iterate through key tiles inside that program, keeping a running maximum, normalizer, and accumulator. Memory masks guard addresses. A score mask prevents invalid keys from entering softmax. Loading zero for an invalid key can still give it nonzero probability.",
    "formula": "valid(i,j) = (i < T) ∧ (j < T) ∧ (j ≤ i)\nprograms per head = ceil(T / query tile height)",
    "example": "For length 129 and tile height 64, three programs own the rows. Only one query row in the final program is valid. That row must still attend to all 129 valid keys.",
    "question": "Why does zero-padding keys change the result?",
    "answer": "A padded zero key gives score zero and contributes exp(0)=1 to the denominator. Mask its score before normalization, and guard invalid stores separately.",
    "ref": "flash2",
    "prompt": "Look at how work is partitioned among warps. Predict which intermediate values need communicating in your proposed layout.",
    "source": [
      "cs",
      "Lecture 6, kernels and Triton. Identify programs, tiles and memory masks.",
      "t1B",
      "Triton tutorial and attention implementation. Limit your first pass to forward computation."
    ]
  },
  {
    "title": "Why can fewer memory transfers still run slower?",
    "start": "Blocking changes both memory traffic and on-chip resource use. A tile that improves reuse can reduce the number of concurrent blocks available to hide latency.",
    "derive": "Estimate storage for a query tile and an FP32 output accumulator. Increase tile height and track register demand, spill traffic and achieved occupancy. Keep launch overhead separate because it is a larger fraction of runtime for small inputs.",
    "formula": "accumulator bytes per tile = query rows × head width × 4",
    "example": "For width 128, increasing rows from 64 to 128 doubles the logical accumulator from 32 to 64 KiB. The actual register allocation depends on work partitioning and compiler decisions. Inspect generated resource counts before blaming spills.",
    "question": "How could you falsify the register-pressure explanation?",
    "answer": "Compare measured register counts, local-memory traffic and active warps across shapes. If those stay steady while the runtime gap vanishes for longer sequences, investigate fixed overhead and tail utilization.",
    "ref": "flash2",
    "prompt": "Find a change in parallelism that leaves attention mathematically equivalent. Predict the sequence lengths where it should help.",
    "source": [
      "thu",
      "Lectures 2–4, GPU memory and the roofline model.",
      "s2",
      "pytorch_attention and flash_benchmarking. Compare matched shapes and account for warm-up."
    ]
  },
  {
    "title": "What does data parallelism communicate?",
    "start": "Each rank evaluates loss on a local shard. Reconstructing the global mean requires weighting gradients by the number of valid training positions. Then consider the communication needed to obtain it.",
    "derive": "For equal sizes, averaging local means gives the global mean. A ring all-reduce partitions S bytes into R chunks, first reducing and scattering them, then gathering the complete result. Each phase sends R−1 chunks per rank. The estimate counts outgoing traffic only.",
    "formula": "global gradient = Σᵣ nᵣgᵣ / Σᵣ nᵣ\nsent bytes per rank ≈ 2(R−1)S/R",
    "example": "For four ranks and a 400 MB gradient, each sends about 600 MB. At 50 GB/s the ideal transfer takes 12 ms before startup costs. Overlap can hide only the part that coincides with independent computation.",
    "question": "What if two ranks have 2 and 8 valid tokens?",
    "answer": "Their local means need weights 0.2 and 0.8. If the framework averages across two ranks, scale the local means by 0.4 and 1.6 before averaging. Verify with a single-rank reference.",
    "ref": "ddp",
    "prompt": "Identify the trade-off behind gradient bucketing. When does waiting to fill a bucket expose communication on the critical path?",
    "source": [
      "pk",
      "Lecture 12, 3D parallelism. Separate data, tensor and pipeline parallelism.",
      "s2",
      "Sections 5 and 8.2, naive_ddp and data_parallel_calcs. Use measured communication if hardware permits."
    ]
  },
  {
    "title": "What counts as a useful completion?",
    "start": "Interactive generation has two distinct latency targets. A prompt may wait in a queue before prefill, then share decode iterations with other requests. Aggregate token throughput hides both effects.",
    "derive": "Use arrival time a, first-token time f and last-token time e for a response of length L. Set a joint pass condition per request. A request must finish successfully and satisfy both limits. Count passes over a declared observation window.",
    "formula": "TTFT = f − a   ·   TPOT = (e − f)/(L − 1) for L > 1\ngoodput = successful on-time requests / elapsed seconds",
    "example": "A five-token response starts at 0.20 s and ends at 0.52 s after arrival. Its TPOT is 80 ms. It passes a 250 ms first-token target and fails a 60 ms decode target. Define single-token handling in advance.",
    "question": "Can two 95% marginal pass rates guarantee 95% joint compliance?",
    "answer": "The overlap can be as low as 90% if the two failure sets are disjoint. Score each request jointly using its paired timestamps.",
    "ref": "distserve",
    "prompt": "Compare the paper’s target request rate under service constraints with your empirical count of qualifying completions per second. Specify which quantity your chart reports.",
    "source": [
      "pk",
      "Lecture 18, inference and paged attention. Follow the lifetime of one request.",
      "s2",
      "Adapt benchmarking_script to request timestamps. Use the linked systems paper for the service targets."
    ]
  },
  {
    "title": "Why does the arrival process matter?",
    "start": "Closed-loop clients wait for responses before sending more work. When the server slows, offered load then falls. An open-loop replay schedules arrivals independently and can expose queue buildup.",
    "derive": "For a stable system, Little’s law relates average in-flight requests L, completed rate λ and mean time in system W. Use the same population and measurement boundaries. During overload the queue may grow continually, invalidating a steady-state interpretation.",
    "formula": "L = λW   ·   backlog change = arrivals − departures",
    "example": "At 20 completed requests per second and mean residence time 0.4 seconds, expect eight requests in flight on average. If 30 arrive and 20 leave each second for ten seconds, the queue plus active work grows by 100.",
    "question": "What is lost if you report only completed requests at the cutoff?",
    "answer": "Slow outstanding requests are censored. Record offered load, unfinished requests and a drain policy. For an arrival cohort, follow every request to completion or a declared timeout.",
    "ref": "paged",
    "prompt": "Study the request-length distributions in the evaluation. Which workload properties would disappear if every prompt had the same length?",
    "source": [
      "timing",
      "Define which delays your benchmark includes and how you handle warm-up.",
      "s2",
      "Extend the benchmarking methodology to an open-loop vLLM workload. See the paper for workload design."
    ]
  },
  {
    "title": "How does batching trade waiting for throughput?",
    "start": "Adding work to a batch amortizes weight reads and launch cost. A long prefill can also delay the next decode step for requests already in the system.",
    "derive": "Approximate a batch of b requests by fixed startup a plus incremental cost cb. Throughput approaches 1/c as b grows. This excludes time spent forming the batch and variations in sequence length. Compare that simplification against measured latency tails.",
    "formula": "service time ≈ a + cb   ·   throughput ≈ b/(a + cb)",
    "example": "With a=8 ms and c=2 ms, a batch of four takes 16 ms and yields 250 requests/s. A batch of eight takes 24 ms and yields about 333/s. A 20 ms service deadline reverses the preference even before including queueing.",
    "question": "Can you select a fixed policy separately for each test trace?",
    "answer": "That estimates an oracle with access to the test workload. Select the fixed policy on development traces using the declared aggregation rule, then apply it unchanged to the test set.",
    "ref": "sarathi",
    "prompt": "Examine the motivation for chunking prefill. Identify one metric that could improve while another worsens.",
    "source": [
      "cs",
      "Lecture 10, inference. Trace batch formation, KV allocation and decode iterations.",
      "mid",
      "Use the milestone format to report a fixed baseline on development traces and justify the chosen metric."
    ]
  },
  {
    "title": "What precisely would disprove your proposal?",
    "start": "Define a deployable decision rule before comparing outcomes. It must map information available at the decision time to a feasible configuration. Actual future output lengths and later arrivals create leakage.",
    "derive": "Choose a target population of traces, a primary metric, and a practical threshold δ. The comparison is paired because both policies see each trace. Set the weighting of traces in advance. Equal trace weights and pooled request counts can target different populations.",
    "formula": "Δ = mean over traces of (goodput_rule − goodput_fixed)\nclaim of practical benefit requires evidence that Δ exceeds δ",
    "example": "For two traces with gains +3 and −1 requests/s, the equal-trace mean is +1. Weight the first trace 10% and the second 90% and the mean becomes −0.6. Decide which use case you intend to represent.",
    "question": "What if an interval spans both zero and δ?",
    "answer": "The data are inconclusive about practical superiority. Specify a separate criterion if you want to test equivalence. Keep exploratory changes out of the locked comparison.",
    "ref": "distserve",
    "prompt": "Extract one system assumption the original evaluation relies on. Write the narrower claim that your available hardware lets you test.",
    "source": [
      "cs",
      "Lecture 12, evaluation. Identify what information is available at test time.",
      "proposal",
      "Adapt the proposal structure to a serving policy. Specify a falsifiable claim and a frozen test set."
    ]
  },
  {
    "title": "What restriction does a low-rank update impose?",
    "start": "A dense layer maps d inputs to m outputs. Fine-tuning all md weights allows changes in every matrix direction. A rank-r factorization restricts the learned change to a lower-dimensional subspace.",
    "derive": "For a frozen W, learn A with shape r × d and B with shape m × r. Every output correction lies in the column space of B. That space is learned jointly with A. Multiplying by α/r controls scale. Training only the factors reduces optimizer state for the layer.",
    "formula": "y = Wx + (α/r)BAx\nrank(BA) ≤ r   ·   trainable parameters = r(d + m)",
    "example": "For d=m=4096 and r=8, the adapter has 65,536 weights versus 16,777,216 in the dense layer, about 0.39%. Activations and the frozen weights still consume memory.",
    "question": "If B starts at zero, why can learning proceed?",
    "answer": "The gradient of A contains Bᵀ, so it is zero initially. The gradient of B contains Ax, which can be nonzero when A is randomized. Initializing both factors to zero would block both gradients.",
    "ref": "lora",
    "prompt": "Find which projections were adapted in one experiment. Predict how changing the target modules changes the comparison at a fixed parameter budget.",
    "source": [
      "pk",
      "Lecture 17, parameter-efficient fine-tuning. Work through the low-rank factor shapes.",
      "hw1",
      "Part 3, LoRA fine-tuning. Count trainable parameters and inspect label masking."
    ]
  },
  {
    "title": "What exactly does instruction tuning reward?",
    "start": "Teacher forcing evaluates the response using the correct prefix at each step. The target is conditional likelihood of the response given the prompt. The mask decides which terms count.",
    "derive": "Shift once so each score predicts the next token. Set the loss mask for response positions and a deliberate EOS policy. Prompt tokens can influence gradients through attention even when their own predictions carry zero loss. A token average gives longer responses greater aggregate weight.",
    "formula": "L = −Σᵢ mᵢ ln p(yᵢ | prefixᵢ) / Σᵢ mᵢ",
    "example": "For per-position losses [5, 3, 0.4, 0.8] with mask [0,0,1,1], the training mean is 0.6. Averaging over all four positions after zeroing the first two gives 0.3 and changes the effective gradient scale.",
    "question": "What can go wrong if EOS is used as the padding ID?",
    "answer": "Masking by ID can remove real end-of-sequence labels. Construct the mask from actual lengths and response boundaries. Test a sequence whose last real token is EOS.",
    "ref": "instruct",
    "prompt": "In the supervised stage, trace the source of demonstration data. Which parts of the later human-feedback procedure lie outside your SFT comparison?",
    "source": [
      "cs",
      "Lecture 15, SFT and RLHF. Identify the training distribution for demonstrations.",
      "t3",
      "Task 3, post-training. Use a small existing checkpoint and report the change in scope."
    ]
  },
  {
    "title": "How do preferences become a log-likelihood objective?",
    "start": "For one prompt, suppose the chance of preferring a response is a sigmoid of the reward difference. Under a KL-regularized reward objective, the optimal policy is proportional to the reference policy times exp(reward/β).",
    "derive": "Solve that proportionality for reward. A prompt-dependent log normalizer appears in both responses and cancels in the difference. Substitute the remaining log ratios into the preference model. Each response log probability sums its answer-token log probabilities under teacher forcing.",
    "formula": "r̂(y) = β[ln π(y|x) − ln πref(y|x)]\ns = r̂(chosen) − r̂(rejected)   ·   L = ln(1 + exp(−s))",
    "example": "If the chosen log ratio is 2 and the rejected ratio is −1, β=0.2 gives s=0.6. Preference probability is about 0.646 and loss about 0.437. Swapping the pair raises loss to about 1.037.",
    "question": "Can DPO loss fall while the chosen response becomes less likely?",
    "answer": "Yes. If its log probability drops by 1 and the rejected one drops by 3, the relative margin grows by 2β for a fixed reference. Track both components separately.",
    "ref": "dpo",
    "prompt": "Reconstruct the cancellation of the partition function. Explain why comparing responses to different prompts would invalidate that step.",
    "source": [
      "pk",
      "Lecture 19, alignment. Use the original DPO paper below for the preference-loss derivation.",
      "hw2",
      "Part 2, DPO. Verify the reference and loss on one pair before training."
    ]
  },
  {
    "title": "How do you tell a better answer from a preferred style?",
    "start": "A preference judgment can mix factual correctness, detail, fluency and length. A checkpoint comparison needs an explicit target outcome and a defensible unit of analysis.",
    "derive": "Score each prompt under all three checkpoints. For a binary correctness comparison, concordant outcomes cancel. Count the prompts where only one checkpoint succeeds. Use independent prompt families for uncertainty if variants share a common template.",
    "formula": "paired accuracy change = (new-only wins − old-only wins) / number of prompts",
    "example": "On 100 prompts, 13 change from wrong to right and 8 from right to wrong. The gain is 5 percentage points. A preference win rate of 70% on the same examples would measure a different outcome.",
    "question": "How could an apparent win be driven by response order?",
    "answer": "Repeat a blinded subset with A and B reversed. Count decisions that flip while the content stays fixed. Report ties and order sensitivity alongside the original outcomes.",
    "ref": "instruct",
    "prompt": "Compare human preference evaluation and benchmark performance. Choose a behavioral regression your held-out prompts are capable of detecting.",
    "source": [
      "cs",
      "Lecture 12, evaluation, and Lecture 15, post-training. Distinguish preference from correctness.",
      "hw2",
      "Part 2, DPO evaluation. Extend to the initial, SFT and DPO checkpoints with a blinded comparison."
    ]
  },
  {
    "title": "What makes a baseline defensible?",
    "start": "A fixed batching policy still needs tuning. Searching more configurations increases the chance of selecting a lucky estimate. Compare decision procedures with the same information and a declared tuning budget.",
    "derive": "For each candidate, average performance on development traces. Select one baseline and freeze it before viewing test outcomes. Selecting the best measured policy separately on each test trace gives an optimistic oracle. The maximum of noisy measurements tends to be upward biased.",
    "formula": "fixed policy = argmax over c of mean_dev g(c, trace)\noracle = mean_test max over c of g(c, trace)",
    "example": "Two configurations yield [12,6] and [8,12] on two equally weighted development traces. Their means are 9 and 10. The fixed baseline chooses the second. Per-trace selection yields 12, but requires knowing the outcome of both choices.",
    "question": "Should the oracle be shown?",
    "answer": "It can illustrate headroom if labeled clearly and evaluated on the same feasible choices. A deployable policy must still compete against a frozen baseline using only information available at selection time.",
    "ref": "distserve",
    "prompt": "Extract the original paper’s controls for resources and service targets. Explain which ones you can match and which you can only approximate.",
    "source": [
      "timing",
      "Review timing bias and measurement boundaries before selecting the baseline.",
      "mid",
      "Adapt the baseline and preliminary results requirements. Reproduce the strongest fixed policy."
    ]
  },
  {
    "title": "When is switching worth the cost?",
    "start": "An adaptive controller trades a possible future throughput gain for a transition cost paid immediately. Estimate that cost in the same units as the objective.",
    "derive": "Assume a window lasts W seconds, changing configuration stalls service for s seconds, and useful rates are g₀ and g₁. Compare successful completions over the entire window. This model assumes stationary rates and no backlog spillover. Test how violations change the conclusion.",
    "formula": "switch when (W − s)g₁ > Wg₀\nfor g₁ > g₀, break-even W = sg₁ / (g₁ − g₀)",
    "example": "At 10 versus 12 on-time requests/s and a 2-second stall, break-even is 12 seconds. A 10-second window gives 96 versus 100 completions. A 30-second window gives 336 versus 300.",
    "question": "How can noisy predictions make repeated switching harmful?",
    "answer": "An estimate near the boundary can oscillate. A margin or minimum dwell time can suppress unnecessary changes. Choose it on development traces and count actual transitions on test traces.",
    "ref": "sarathi",
    "prompt": "Which scheduling costs are modeled in the paper? Contrast token-level scheduling with your slower window-level choices.",
    "source": [
      "cs",
      "Lecture 10, inference. Analyze how scheduling changes the service rate.",
      "mid",
      "Document the method and preliminary experiment. The switching policy is the studio project."
    ]
  },
  {
    "title": "How should repeated benchmark runs be paired?",
    "start": "Pair policies on the same underlying request stream. This controls workload difficulty but leaves variation from machine state, order and cache reuse. Define an independent unit before calculating an interval.",
    "derive": "Average repeats within each independent trace, then compute trace-level differences. To bootstrap the mean, sample whole paired trace differences with replacement and recompute the mean. Percentiles summarize uncertainty for the sampled workload population. Very few independent traces make intervals unstable.",
    "formula": "Δᵢ = mean repeats of (ruleᵢ − fixedᵢ)\nbootstrap draw = mean of n resampled Δᵢ values",
    "example": "For differences [−2,1,4,5], the observed mean is 2 requests/s. One bootstrap draw [1,1,5,−2] gives 1.25. Repeating one trace a thousand times cannot sample new workload shapes.",
    "question": "Why rotate execution order if the trace is identical?",
    "answer": "The second run may inherit warmed caches or thermal throttling. Counterbalance the order, record it, and check whether paired differences depend on which policy ran first.",
    "ref": "distserve",
    "prompt": "Identify what counts as a workload in the evaluation. Design one additional trace family that tests external validity.",
    "source": [
      "boot",
      "Review the bootstrap distribution. Decide which unit can be resampled independently.",
      "studio",
      "Adapt the bootstrap simulation to paired trace-level differences. Retain all failures."
    ]
  },
  {
    "title": "Which mechanism explains a performance gain?",
    "start": "Prompt length and arrival rate can interact. Changing both at once leaves their separate effects unidentified. Use a two-factor design with controlled conditions to test an explanation.",
    "derive": "Measure the policy advantage in four cells defined by low/high arrival rate and short/long prompts. A difference of differences measures whether changing length modifies the rate effect. Keep output length, hardware and response quality constraints fixed.",
    "formula": "interaction = (high,long − low,long) − (high,short − low,short)",
    "example": "Suppose gains for short prompts are 1 and 2 at low and high rate. For long prompts they are 0 and 6. The interaction is (6−0)−(2−1)=5 requests/s. The aggregate mean hides this dependence.",
    "question": "Does an interaction prove memory bandwidth is the bottleneck?",
    "answer": "It identifies a pattern in the outcomes. Test the mechanism using bandwidth counters, queue times or a controlled intervention. If the mechanism was chosen after seeing the results, validate it on fresh traces.",
    "ref": "paged",
    "prompt": "Select one ablation from the paper. Identify which subsystem changed and one possible confound in a smaller reproduction.",
    "source": [
      "timing",
      "Consider alternative explanations for a timing change. Design a controlled intervention.",
      "report",
      "Use the experimental analysis guidance to frame an ablation and distinguish exploratory evidence."
    ]
  },
  {
    "title": "What makes a reported result reproducible?",
    "start": "A reported metric is a function of raw events, exclusion rules and aggregation. State each operation precisely enough that another reader can reconstruct the estimate.",
    "derive": "A pooled rate weights longer runs more heavily. Averaging per-trace rates gives each trace equal weight. Both answer useful questions. Match the formula to the population defined in the proposal and preserve failures in the raw record.",
    "formula": "pooled rate = Σ successes / Σ duration\nmacro rate = meanᵢ(successesᵢ / durationᵢ)",
    "example": "Trace A has 90 timely completions in 10 seconds. Trace B has 100 in 100 seconds. The equal-trace mean is 5 requests/s. The pooled rate is 190/110 ≈ 1.73 requests/s.",
    "question": "What must accompany a chart for an independent audit?",
    "answer": "Provide the trace ID, time units, observation boundary, failure policy, revision, aggregation script, run manifest and source log. Regenerate a plotted value by hand to check the script.",
    "ref": "distserve",
    "prompt": "Choose one published figure. List the inputs you would request from its authors to reconstruct a single point.",
    "source": [
      "cs",
      "Lecture 12, evaluation. Reconstruct each metric from raw events.",
      "report",
      "Follow the report structure for experiments, results and analysis. Add one command to regenerate a figure."
    ]
  },
  {
    "title": "How far can a result generalize?",
    "start": "A held-out estimate describes the distribution from which test workloads were drawn. Transferring the conclusion requires assumptions about new request types, hardware, and changes in traffic mix.",
    "derive": "Partition traces into regimes. If the conditional gain in each regime stays stable, reweight the measured gains using the target regime frequencies. If a new regime has no support in your measurements, its effect cannot be estimated by reweighting alone.",
    "formula": "target gain = Σᵣ target frequency(r) × conditional gain(r)",
    "example": "Suppose the policy gains 4 requests/s on steady workloads and loses 6 on bursts. With 20% bursts the average is +2. With 60% bursts it is −2. The break-even burst share is 40%.",
    "question": "What would you defend if the new system uses different hardware?",
    "answer": "Defend the measured result for the original setup and state the mechanism as a hypothesis. Measure the critical resource on the new hardware and repeat a controlled paired comparison before extending the claim.",
    "ref": "distserve",
    "prompt": "Identify one architecture assumption behind a reported speedup. Write a falsifiable prediction for a machine where that assumption changes.",
    "source": [
      "thu",
      "Lecture 15, group project presentations. Prepare an individual defense of one claim.",
      "report",
      "Use the report criteria to audit evidence and limitations. Extend the written report with an oral defense."
    ]
  }
];
