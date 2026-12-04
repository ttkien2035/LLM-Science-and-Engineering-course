const COURSE = [
  {
    "title": "Tokenization and the language modeling objective",
    "lessons": [
      {
        "id": 1,
        "title": "From text to token probabilities",
        "body": "Trace a short sentence from bytes to tokens, embeddings, and logits. Draw the input and target tensors after shifting by one position. Build a toy dataset containing Vietnamese, English, whitespace, and repeated characters.",
        "check": "Calculate the loss at two positions by hand. Compare it with library cross-entropy and explain how you handle the last token in a training window.",
        "resources": [
          {
            "title": "Lecture 3 · Transformer architecture",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/04_transformer.pdf"
          },
          {
            "title": "Stanford video · Tokenization",
            "url": "https://www.youtube.com/watch?v=JuoVZkPBiKk"
          }
        ],
        "concept": "At position t, the model sees tokens through t and predicts token t+1. Assigning probability 0.8 to the correct token gives a loss of −ln(0.8), about 0.223. Locate the corresponding input–target pair in your batch."
      },
      {
        "id": 2,
        "title": "Build a BPE tokenizer",
        "body": "Work through the tokenization section of PKU Homework 1. Count adjacent byte pairs, merge the most frequent pair, save the merge table, and implement encode and decode. Define how you break frequency ties.",
        "check": "Show a merge table small enough to check by hand. Verify round-trip decoding on accented text, emoji, and whitespace.",
        "resources": [
          {
            "title": "Peking University · HW1: BPE, Transformer, and LoRA",
            "url": "https://pku-llm.ai/course/25spring/homework1/"
          }
        ],
        "concept": "BPE starts with base units and repeatedly merges common adjacent pairs. The ordered merge table is part of the tokenizer. Reusing that order determines how new strings split into tokens."
      }
    ]
  },
  {
    "title": "Attention and the Transformer",
    "lessons": [
      {
        "id": 3,
        "title": "Causal attention",
        "body": "Implement Q, K, V projections, multi-head attention, and a causal mask. Begin with a small FP32 batch. Match the weights, inputs, and mask of a reference implementation.",
        "check": "Report output differences by head. Change the final token and verify that earlier logits stay within your chosen tolerance.",
        "resources": [
          {
            "title": "Lecture 3 · Transformer architecture",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/04_transformer.pdf"
          },
          {
            "title": "Tsinghua · Inference assignment 1A",
            "url": "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf"
          }
        ],
        "concept": "Scale query–key scores by the square root of head dimension before softmax. A causal mask hides future positions. Changing the last token can reveal a transposed mask."
      },
      {
        "id": 4,
        "title": "Assemble a decoder block",
        "body": "Connect RMSNorm, RoPE, attention, residuals, and an MLP. Record tensor shapes and compare one block against a reference with identical weights.",
        "check": "Deliberately rotate along the wrong RoPE axis. Find the first divergent intermediate tensor, restore the correct implementation, and repeat the test.",
        "resources": [
          {
            "title": "Tsinghua · Inference assignment 1A",
            "url": "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf"
          },
          {
            "title": "Lecture 3 · Transformer architecture",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/04_transformer.pdf"
          }
        ],
        "concept": "Residual connections add the branch input back to its output. A discrepancy early in the network can propagate to every later block. Compare intermediate tensors in execution order."
      }
    ]
  },
  {
    "title": "Inference and the KV cache",
    "lessons": [
      {
        "id": 5,
        "title": "Grouped-query attention and the KV cache",
        "body": "Separate prompt prefill from single-token decoding. Predict cache bytes from layer count, batch size, sequence length, KV heads, head dimension, and dtype. Test two lengths.",
        "check": "Compare predicted bytes with the combined size of K and V tensors. Explain the gap between that value and total process VRAM.",
        "resources": [
          {
            "title": "Lecture 18 · Inference",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/24_infer_lecture.pdf"
          },
          {
            "title": "Lecture 4 · Memory accounting",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/12_memory_analysis.pdf"
          },
          {
            "title": "Tsinghua · Inference assignment 1A",
            "url": "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf"
          }
        ],
        "concept": "For a fixed configuration, cache bytes equal 2 × layers × batch × sequence length × KV heads × head dimension × bytes per element. The factor of two accounts for keys and values."
      },
      {
        "id": 6,
        "title": "Validate end-to-end inference",
        "body": "Load weights as in the Tsinghua assignment, or use a small Qwen configuration with fixed random weights. Use the matching tokenizer for a pretrained checkpoint. Compare cached decoding with recomputing each full prefix in evaluation mode.",
        "check": "Test logits for several positions, two prompt lengths, and multiple decoding steps. Separate numerical discrepancies from differences caused by sampling.",
        "resources": [
          {
            "title": "Tsinghua · Inference assignment 1A",
            "url": "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment/blob/main/assignment1A.pdf"
          },
          {
            "title": "Lecture 18 · Inference",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/24_infer_lecture.pdf"
          }
        ],
        "concept": "Prefill populates the cache for an entire prompt. Each decode step appends one position. Match RoPE positions and input token IDs when comparing logits."
      }
    ]
  },
  {
    "title": "Pretraining data",
    "lessons": [
      {
        "id": 7,
        "title": "Split and deduplicate a corpus",
        "body": "Take a reproducible sample of FineWeb-Edu. Save its revision and document IDs. Group exact duplicates before splitting training and validation. Build two training variants with different amounts of repetition.",
        "check": "Report document counts, token counts, and overlap between splits. Specify the unit used for deduplication and which near-duplicates remain undetected.",
        "resources": [
          {
            "title": "Lecture 16 · Data preparation",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/DataPrep.pdf"
          },
          {
            "title": "FineWeb-Edu · Dataset card",
            "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
          },
          {
            "title": "Stanford video · Pretraining data",
            "url": "https://www.youtube.com/watch?v=5sxHosTLPF8"
          }
        ],
        "concept": "Splitting documents before creating token windows helps prevent adjacent text from crossing into validation. Exact matching finds identical copies and can miss paraphrases."
      },
      {
        "id": 8,
        "title": "Training loop and gradients",
        "body": "Implement next-token training. Derive the gradient of cross-entropy with respect to logits. Check one element using finite differences in FP64, then train on one fixed batch.",
        "check": "Overfit the small batch. Compare analytical gradients, autograd, and finite differences using a justified tolerance.",
        "resources": [
          {
            "title": "Lecture 6 · Backpropagation",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2026/FBP_v2.pdf"
          },
          {
            "title": "Peking University · HW1: BPE, Transformer, and LoRA",
            "url": "https://pku-llm.ai/course/25spring/homework1/"
          }
        ],
        "concept": "For one example with a one-hot target, the gradient with respect to logits is p − y. Mean reduction also divides by the number of valid positions."
      }
    ]
  },
  {
    "title": "Resumable pretraining",
    "lessons": [
      {
        "id": 9,
        "title": "Optimizer and token budget",
        "body": "Add AdamW, a learning-rate schedule, and gradient clipping. Measure tokens per second after warm-up. Select model size, token budget, and GPU time, then freeze the configuration for both data variants.",
        "check": "Save the configuration, time estimate, and initial logs. Explain how accumulation changes effective batch size and update count.",
        "resources": [
          {
            "title": "Lecture 9 · Adaptive SGD",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/11_Adaptive_SGD.pdf"
          },
          {
            "title": "Tsinghua · Syllabus and course project",
            "url": "https://kaifeng.ac/llms-from-scratch/2025/"
          }
        ],
        "concept": "Effective batch size depends on examples per device, device count, and accumulation steps. Recalculate the number of optimizer updates when one changes under a fixed token budget."
      },
      {
        "id": 10,
        "title": "Resume from a checkpoint",
        "body": "Save weights, optimizer and scheduler state, step count, RNG state, and data position. Compare an uninterrupted run with an interrupted run under a reproducible configuration.",
        "check": "Verify matching next-batch IDs. Compare learning rate, loss, and parameters after resumption and account for numerical tolerance.",
        "resources": [
          {
            "title": "Tsinghua · Assignments and starter code",
            "url": "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment"
          },
          {
            "title": "Peking University · HW1: BPE, Transformer, and LoRA",
            "url": "https://pku-llm.ai/course/25spring/homework1/"
          }
        ],
        "concept": "Weights restore prediction behavior. Resuming a learning trajectory also requires the optimizer, scheduler, RNG, and data cursor."
      }
    ]
  },
  {
    "title": "An experiment in data quality",
    "lessons": [
      {
        "id": 11,
        "title": "Run a compute-matched comparison",
        "body": "Predict how repetition will affect validation loss. Train both variants from the same initialization using the same tokenizer, token count, and optimizer schedule. Keep validation fixed.",
        "check": "Log actual tokens processed, throughput, and both validation curves. List any remaining differences beyond data repetition.",
        "resources": [
          {
            "title": "Lecture 16 · Data preparation",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/DataPrep.pdf"
          },
          {
            "title": "FineWeb-Edu · Dataset card",
            "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
          }
        ],
        "concept": "Matching token counts controls one major part of compute. Repetition changes how many distinct examples the model sees within that budget."
      },
      {
        "id": 12,
        "title": "Interpret and challenge the result",
        "body": "Repeat with another seed if affordable, or replicate at a smaller budget. Inspect cases where the variants diverge most. Design a test that separates memorization from corpus composition.",
        "check": "Write one page covering the original hypothesis, evidence, uncertainty, and the population your conclusion applies to.",
        "resources": [
          {
            "title": "Lecture 16 · Data preparation",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/DataPrep.pdf"
          },
          {
            "title": "Lecture 9 · Adaptive SGD",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/11_Adaptive_SGD.pdf"
          }
        ],
        "concept": "One seed describes one run. More seeds help estimate variability. Inspecting corpus composition can reveal difficulty shifts between variants."
      }
    ]
  },
  {
    "title": "GPU performance measurement",
    "lessons": [
      {
        "id": 13,
        "title": "Memory, precision, and cost",
        "body": "Estimate bytes used by weights, gradients, Adam state, and activations for your week-five model. Change dtype and sequence length, then predict which configuration will exhaust VRAM first.",
        "check": "Compare two predictions with peak allocated memory. Explain at least one discrepancy in terms of tensor lifetime or temporary workspace.",
        "resources": [
          {
            "title": "Lecture 4 · Memory accounting",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/12_memory_analysis.pdf"
          },
          {
            "title": "Lecture 11 · Mixed precision",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/13_mixed.pdf"
          }
        ],
        "concept": "Parameter and optimizer storage exclude temporary activations. Peak memory depends on which tensors are alive simultaneously."
      },
      {
        "id": 14,
        "title": "Capture a reliable GPU trace",
        "body": "Time reference attention using a profiler and GPU events after warm-up. Separate compilation, data copies, and kernel execution. Compare short and long prompts.",
        "check": "Save a trace and median timings from repeated runs. Identify the operation that dominates your measured workload.",
        "resources": [
          {
            "title": "PyTorch · Profiler",
            "url": "https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html"
          },
          {
            "title": "Lecture 10 · FlashAttention",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/22_FlashAttention.pdf"
          },
          {
            "title": "Stanford video · Kernels and Triton",
            "url": "https://www.youtube.com/watch?v=xnDHaNUvHBg"
          }
        ],
        "concept": "GPU execution is asynchronous. Timing only the host call can miss execution time. Warm-up and CUDA events or explicit synchronization give a meaningful timing boundary."
      }
    ]
  },
  {
    "title": "Implementing an attention kernel",
    "lessons": [
      {
        "id": 15,
        "title": "Tiling and online softmax",
        "body": "Derive the running maximum and normalized exponential sum as each new score block arrives. Implement a PyTorch simulation before writing Triton.",
        "check": "Compare blockwise results with full-row FP32 softmax, including large logits and a causal mask.",
        "resources": [
          {
            "title": "Lecture 10 · FlashAttention",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/22_FlashAttention.pdf"
          },
          {
            "title": "Triton · Fused Attention",
            "url": "https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html"
          }
        ],
        "concept": "Online softmax keeps a running maximum and exponential sum. When the maximum increases, rescale the old sum before adding the new block."
      },
      {
        "id": 16,
        "title": "Write a Triton forward kernel",
        "body": "Implement the forward pass for a fixed head dimension and dtype. Test causal masks, strides, and block boundaries over the shapes you claim to support.",
        "check": "Compare with PyTorch at multiple lengths. Include aligned and unaligned lengths or explicitly reject shapes outside your supported range.",
        "resources": [
          {
            "title": "Triton · Fused Attention",
            "url": "https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html"
          },
          {
            "title": "Tsinghua · Assignments and starter code",
            "url": "https://github.com/vfleaking/llms-from-scratch-fall-2025-assignment"
          }
        ],
        "concept": "A tile-based kernel has to handle partial tiles. Try a sequence exactly one tile long, then add one token to expose the boundary case."
      }
    ]
  },
  {
    "title": "Profiling and distributed training",
    "lessons": [
      {
        "id": 17,
        "title": "Explain a slow kernel",
        "body": "Benchmark your kernel against straightforward PyTorch attention and an available optimized path on the same GPU, dtype, mask, and shape. Predict the effect of one tiling change before measuring.",
        "check": "Plot time and memory versus sequence length. Explain a slow point using evidence from the profiler.",
        "resources": [
          {
            "title": "PyTorch · Profiler",
            "url": "https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html"
          },
          {
            "title": "Triton · Fused Attention",
            "url": "https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html"
          }
        ],
        "concept": "Reducing memory traffic can save time. Oversized tiles can raise register pressure and reduce occupancy. A trace helps separate these effects."
      },
      {
        "id": 18,
        "title": "Data parallelism",
        "body": "Trace one optimizer step from forward pass through gradient synchronization. Calculate gradient bytes per rank and estimate ring all-reduce traffic. If two GPUs are available, measure scaling at fixed global batch size.",
        "check": "Report measurements and estimates separately. Explain when communication can overlap backward computation and why two GPUs may give less than twice the throughput.",
        "resources": [
          {
            "title": "Lecture 12 · Parallelism",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/19_Parallesm.pdf"
          },
          {
            "title": "Lecture 4 · Memory accounting",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/DLOpt2024/12_memory_analysis.pdf"
          }
        ],
        "concept": "Data parallelism replicates weights across ranks and synchronizes gradients. At fixed global batch size, rank count changes both communication and compute per rank."
      }
    ]
  },
  {
    "title": "Measuring serving performance",
    "lessons": [
      {
        "id": 19,
        "title": "Prefill, decode, and queueing",
        "body": "Read the introduction and evaluation design of DistServe. Draw a request timeline. Define time to first token (TTFT), time per output token (TPOT), and goodput under two latency constraints.",
        "check": "Compute the three metrics from a small timing table. Define how you handle single-token outputs and set thresholds before viewing results.",
        "resources": [
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          },
          {
            "title": "Lecture 18 · Inference",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/24_infer_lecture.pdf"
          }
        ],
        "concept": "TTFT includes the delay before the first token arrives. TPOT describes subsequent generation. Count a request toward goodput only when it meets both latency targets."
      },
      {
        "id": 20,
        "title": "Build a vLLM benchmark",
        "body": "Generate one workload with long prompts and short outputs and another with short prompts and long outputs. Save actual lengths, arrival times, model revision, and commands. Run warm-up separately.",
        "check": "Replay the same trace and verify successes, failures, token counts, and latency percentiles. Check that the load generator keeps up.",
        "resources": [
          {
            "title": "vLLM · bench serve",
            "url": "https://docs.vllm.ai/en/stable/cli/bench/serve/"
          },
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          }
        ],
        "concept": "Equal token counts can still produce very different queueing delays. Save the arrival process and the distributions of both input and output lengths."
      }
    ]
  },
  {
    "title": "Batching and research design",
    "lessons": [
      {
        "id": 21,
        "title": "Benchmark fixed batching policies",
        "body": "Compare two or three batching configurations across several arrival rates on development data. Hold GPU, precision, sampling, and latency thresholds constant. Record p50/p95 TTFT and TPOT alongside goodput.",
        "check": "Select the strongest fixed policy using your declared metric. Explain why the ranking by tokens per second can differ.",
        "resources": [
          {
            "title": "vLLM · bench serve",
            "url": "https://docs.vllm.ai/en/stable/cli/bench/serve/"
          },
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          }
        ],
        "concept": "A larger batch can increase tokens per second while more requests miss their deadlines. Goodput reflects how many requests meet the service target."
      },
      {
        "id": 22,
        "title": "Freeze the proposal and held-out workload",
        "body": "Write a hypothesis for choosing a configuration in each workload window. Use only prompt lengths and arrival rates available at decision time. Separate development and final traces.",
        "check": "Produce a one-page proposal with a baseline, repeats, latency thresholds, switching costs, and rejection criterion. Freeze the final trace generation rule.",
        "resources": [
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          },
          {
            "title": "vLLM · bench serve",
            "url": "https://docs.vllm.ai/en/stable/cli/bench/serve/"
          }
        ],
        "concept": "An online policy can only use information already available. Actual output length is usually known after completion and can leak future information."
      }
    ]
  },
  {
    "title": "SFT and LoRA",
    "lessons": [
      {
        "id": 23,
        "title": "Instruction data and LoRA",
        "body": "Use a small open checkpoint and prompt–response data. You may use the chosen responses from preference pairs for SFT. Split by prompt group before formatting. Inspect the answer-token loss mask.",
        "check": "Trace an example from chat template to loss. Record trainable parameter count, adapter settings, and correct masking for padding and prompt tokens.",
        "resources": [
          {
            "title": "Lecture 17 · LoRA",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/fine_tune.pdf"
          },
          {
            "title": "Peking University · HW1: BPE, Transformer, and LoRA",
            "url": "https://pku-llm.ai/course/25spring/homework1/"
          },
          {
            "title": "Stanford video · SFT and RLHF",
            "url": "https://www.youtube.com/watch?v=Dfu7vC9jo4w"
          }
        ],
        "concept": "LoRA represents a weight update as a product of low-rank matrices. During SFT, the label mask determines which tokens contribute to the response loss."
      },
      {
        "id": 24,
        "title": "Run and evaluate SFT",
        "body": "Evaluate the initial checkpoint, fit a small adapter, and rerun the same validation prompts with the same decoding and grader. Keep a separate final set for session 26.",
        "check": "Report before/after validation results and examples of improved or degraded content. Distinguish formatting improvements from correctness.",
        "resources": [
          {
            "title": "Peking University · HW1: BPE, Transformer, and LoRA",
            "url": "https://pku-llm.ai/course/25spring/homework1/"
          },
          {
            "title": "Lecture 19 · SFT and RLHF",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM/Alignment.pdf"
          },
          {
            "title": "Qwen2.5-0.5B-Instruct · Model card",
            "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
          }
        ],
        "concept": "Matched prompts and decoding isolate changes from post-training. Read individual examples to see whether a more fluent response is actually better."
      }
    ]
  },
  {
    "title": "DPO and behavioral evaluation",
    "lessons": [
      {
        "id": 25,
        "title": "From preference pairs to DPO loss",
        "body": "Follow the DPO section of PKU Homework 2. Initialize policy and reference from SFT, freeze the reference, and compute answer-only log probabilities for chosen and rejected responses on a toy batch.",
        "check": "With identical policy and reference, the initial mean loss should be approximately ln(2). Check gradient direction, pair order, and masks before training.",
        "resources": [
          {
            "title": "Peking University · HW2: Preference data and DPO",
            "url": "https://pku-llm.ai/course/25spring/homework2/"
          }
        ],
        "concept": "DPO compares the policy’s chosen–rejected log-probability difference with the same difference under a reference. When the models match, the sigmoid argument is zero."
      },
      {
        "id": 26,
        "title": "Compare three checkpoints",
        "body": "Run a small DPO experiment. Evaluate the initial, SFT, and DPO checkpoints on the same held-out set with identical decoding. Hide model names and randomize answer order in human grading.",
        "check": "Report task-group scores and sample counts. Include cases where preference and correctness diverge if observed, and identify underpowered comparisons.",
        "resources": [
          {
            "title": "Peking University · HW2: Preference data and DPO",
            "url": "https://pku-llm.ai/course/25spring/homework2/"
          },
          {
            "title": "Qwen2.5-0.5B-Instruct · Model card",
            "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
          }
        ],
        "concept": "Preference and correctness measure distinct outcomes. Keep separate columns and blind the checkpoint identity for manual review."
      }
    ]
  },
  {
    "title": "Batching policy research project",
    "lessons": [
      {
        "id": 27,
        "title": "Audit the baseline",
        "body": "Revisit DistServe’s evaluation and your session-22 proposal. Check trace generation, seeds, and the goodput denominator. Reproduce the chosen baseline on development data.",
        "check": "Save one reproducible command and configuration. Specify the smallest practically meaningful gain on your hardware.",
        "resources": [
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          },
          {
            "title": "vLLM · bench serve",
            "url": "https://docs.vllm.ai/en/stable/cli/bench/serve/"
          }
        ],
        "concept": "Select the strongest fixed baseline on development data under the same objective. Selecting it after seeing the test results changes the interpretation of generalization."
      },
      {
        "id": 28,
        "title": "Implement a batching decision rule",
        "body": "Choose configurations by workload window. Fit decision thresholds on development traces. If using offline replay, state which assumptions turn replay into a performance estimate.",
        "check": "Log each decision with information available at the time. Provide a measured or modeled switching cost and identify assumptions.",
        "resources": [
          {
            "title": "vLLM · bench serve",
            "url": "https://docs.vllm.ai/en/stable/cli/bench/serve/"
          },
          {
            "title": "Lecture 18 · Inference",
            "url": "https://raw.githubusercontent.com/kunyuan827/kunyuan827.github.io/master/teaching/LLM2025/24_infer_lecture.pdf"
          }
        ],
        "concept": "A policy only helps if its gains exceed reconfiguration overhead. Offline replay conclusions depend on how that overhead is modeled."
      }
    ]
  },
  {
    "title": "Testing on unseen workloads",
    "lessons": [
      {
        "id": 29,
        "title": "Run the held-out evaluation",
        "body": "Freeze the baseline and decision rule. Pair runs on identical traces and rotate run order. Retain failed requests and timeouts.",
        "check": "Report per-trace goodput, TTFT, TPOT, errors, and run-to-run variation. Trace every table row back to raw logs.",
        "resources": [
          {
            "title": "vLLM · bench serve",
            "url": "https://docs.vllm.ai/en/stable/cli/bench/serve/"
          },
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          }
        ],
        "concept": "Paired runs reduce workload variation. Rotating run order helps expose temperature, warm-up, and system state effects."
      },
      {
        "id": 30,
        "title": "Test competing explanations",
        "body": "Separate the effects of prompt length and arrival rate. Profile one unexpected case. Test whether switching cost reverses your conclusion.",
        "check": "Plot the regimes in which the policy helps or loses its advantage. Label the initial held-out result separately from later exploratory analysis.",
        "resources": [
          {
            "title": "PyTorch · Profiler",
            "url": "https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html"
          },
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          }
        ],
        "concept": "Post-hoc analysis can suggest a mechanism. Test a new explanation on another controlled comparison or a fresh trace."
      }
    ]
  },
  {
    "title": "Reproduction and oral defense",
    "lessons": [
      {
        "id": 31,
        "title": "Write the technical report",
        "body": "Write four to six pages covering question, method, baseline, hardware, measurements, costs, and limitations. Provide a README for reproducing one main result from a clean environment.",
        "check": "Regenerate a table or figure from logs with the documented command. Explain how workload or hardware changes could affect your conclusion.",
        "resources": [
          {
            "title": "Tsinghua · Syllabus and course project",
            "url": "https://kaifeng.ac/llms-from-scratch/2025/"
          },
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          }
        ],
        "concept": "A reproducible table needs input logs, code revision, metric definitions, and the aggregation command. Including failures lets readers verify denominators."
      },
      {
        "id": 32,
        "title": "Defend the result and test transfer",
        "body": "Prepare a ten-minute presentation and fifteen minutes of questions. Consider a new scenario such as bursty arrivals. Predict the outcome and design a follow-up test.",
        "check": "An evaluator should be able to trace every main claim to evidence. Record one open question and a test plan for a new workload.",
        "resources": [
          {
            "title": "DistServe · OSDI paper and talk",
            "url": "https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin"
          },
          {
            "title": "Tsinghua · Syllabus and course project",
            "url": "https://kaifeng.ac/llms-from-scratch/2025/"
          }
        ],
        "concept": "Hardware, workload distribution, and latency targets bound an empirical conclusion. Changing one and making a prediction is a practical test of transfer."
      }
    ]
  }
];
