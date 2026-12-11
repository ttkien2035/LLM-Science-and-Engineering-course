'use strict';

Object.assign(SESSION_DEEP, {
  21: {
    stage1: {
      commentary: [
        'A pretrained Base language model is an unconditional next-token density estimator $p_{\\mathrm{pre}}(x_1, \\dots, x_T)$ trained to continue web documents, code repositories, and textbooks rather than to act as a conversational assistant. Consequently, when prompted with a user question, a Base checkpoint naturally hallucinates follow-up questions, mimics forum threads, or drifts past the answer without emitting an end-of-sequence token. Supervised Fine-Tuning (SFT) is therefore not primarily a knowledge-injection stage—as Ouyang et al. (2022) and the LIMA Superficial Alignment Hypothesis (Zhou et al., 2023) demonstrate, world facts and syntactic priors live overwhelmingly in pretraining—but a **conditional mode-selection and boundary-calibration** stage that narrows the predictive distribution onto structured `(role, content, EOS)` conversational trajectories. Evaluating SFT strictly from a Base checkpoint (via our `hf_bridge.py` Qwen2.5/Qwen3-Base loader) is non-negotiable: running SFT experiments on an already-Instruct model masks EOS calibration bugs, inflates apparent sample efficiency, and destroys causal attribution.',
        'Naive SFT implementations fail in three silent, catastrophic ways that routinely invalidate downstream RLHF and reasoning runs. First, right-padding short instruction pairs (`len = 180`) to a fixed batch length (`L = 2048`) squanders 60–85% of Tensor Core FLOPs and KV-activation memory on masked pad tokens. Second, concatenating unrelated examples into a single $L=2048$ row without **block-diagonal causal masks** and **per-document RoPE position resets** leaks cross-document keys and values across unrelated dialogues, teaching the model to attend to phantom prior turns that never exist at inference time. Third, aliasing `pad_token_id = eos_token_id` (a notorious default in Llama/Qwen tokenizers) and naively masking `labels[labels == pad_token_id] = -100` accidentally erases the assistant’s terminal `EOS` token from the cross-entropy loss—producing a model whose validation loss looks spotless yet which babbles indefinitely until `max_new_tokens` at test time.',
        'There is also a deeper statistical trade-off hidden inside the SFT loss aggregation itself: **token-level averaging vs. sample-level averaging**. Because demonstrations vary wildly in length (a 12-token factual reply vs. a 900-token coding tutorial), standard token-level cross-entropy implicitly weights every example proportionally to its response length $|y_i|$. That single choice biases the SFT checkpoint toward verbose, multi-paragraph phrasing before a single step of RL or preference tuning has occurred, seeding the exact length-confounding artifacts we will audit in Sessions 23–26.'
      ],
      resources: [
        { ref: 'cs336_vid_align', note: 'Watch the SFT section to connect Base-to-Instruct behavioral shifts with exact assistant-only loss masking and chat-template boundaries.' },
        { ref: 'pku_pdf_align', note: 'Review slides on the post-training pipeline to see why SFT sits as the low-KL anchor before preference modeling and online RL.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Examine the token-averaged SFT objective $\\mathcal{L}_{\\mathrm{SFT}}^{\\mathrm{tok}}(\\theta) = -\\frac{\\sum_{b,t} m_{b,t} \\log \\pi_\\theta(x_{b,t+1} \\mid x_{b,\\le t})}{\\sum_{b,t} m_{b,t}}$, where the binary mask $m_{b,t} \\in \\{0,1\\}$ is shifted by one position relative to input tokens: $m_{b,t} = 1$ if and only if the target $x_{b,t+1}$ belongs to an assistant turn (explicitly including the terminal `<|im_end|>` / `EOS` token) and $0$ for system prompts, user turns, role headers, and padding. A subtle but essential gradient property follows from the chain rule through self-attention: although prompt tokens contribute zero direct cross-entropy loss ($m_{b,t}=0$), the assistant logits at $t \\ge t_{\\mathrm{asst}}$ depend on prompt keys and values $(K_{\\mathrm{prompt}}, V_{\\mathrm{prompt}})$ across every layer. Hence $\\nabla_\\theta \\mathcal{L}_{\\mathrm{SFT}}$ still updates how the model *encodes* user instructions, without forcing capacity to predict arbitrary user queries (which would degrade instruction adherence and inflate variance).',
        'Now dissect the packed block-diagonal attention indicator $M_{\\mathrm{packed}}(i, j) = \\mathbb{1}[\\mathrm{doc}(i) = \\mathrm{doc}(j) \\land j \\le i \\land \\mathrm{doc}(i) \\ge 0]$. Enforcing `doc(i) == doc(j)` zeroes attention weights between packed documents $k$ and $k-1$ before softmax (by adding $-\\infty$ bias to disallowed pairs), guaranteeing exact numerical invariance of document $k$’s forward activations and backward gradients to all other documents sharing the packed row. However, **attention isolation alone is mathematically insufficient under RoPE**: Rotary Position Embeddings rotate query $q_i$ by angle $p_i \\theta_d$ and key $k_j$ by $p_j \\theta_d$. While the inner product depends nominally on $p_i - p_j$, failing to reset `position_ids` to `0` at each packed document boundary shifts absolute phases into late-context regimes ($p_i \\approx 1800$), breaks learned BOS/first-token attention-sink geometry (which relies on position `0` carrying the chat-template header), and violates train–inference parity whenever standalone evaluation prompts start at position `0`.',
        'Finally, contrast the gradient variance and length bias of token-mean vs. sample-mean aggregation: $\\mathcal{L}_{\\mathrm{SFT}}^{\\mathrm{samp}} = -\\frac{1}{|S|}\\sum_{s \\in S} \\frac{1}{\\max(1, |y_s|)}\\sum_{t \\in y_s} \\log \\pi_\\theta(x_{t+1} \\mid x_{\\le t})$. Under gradient accumulation across micro-batches of varying packed token counts, a notorious PyTorch/DDP bug arises when averaging per-micro-batch token means instead of normalizing by the global unmasked token count $\\sum_{b,t} m_{b,t}$ across the full gradient accumulation window: micro-batches with fewer assistant tokens get silently up-weighted, introducing up to 15–30% step-size noise! In BF16, always accumulate the cross-entropy numerator and denominator in FP32 and divide once per global step.'
      ],
      resources: [
        { ref: 'cs336_s5', note: 'Study the SFT loss masking and sequence-normalization formulation in Assignment 5 to verify global vs. micro-batch token denominators.' },
        { ref: 'pku_hw1', note: 'Inspect the multi-turn chat-template tokenization boundary rules to catch off-by-one EOS and role-delimiter masking errors.' },
        { ref: 'thu_a3', note: 'Cross-check Tsinghua IIIS Assignment 3 post-training setup for exact Base-to-Instruct evaluation conventions.' }
      ]
    },
    stage3: {
      synthesis: [
        'The intellectual arc from **InstructGPT (Ouyang et al., 2022)** to **LIMA (Zhou et al., 2023)** reframed SFT from raw dataset scaling into a signal-to-noise problem. InstructGPT established the canonical three-stage alignment stack (13k human-written SFT demonstrations $\\to$ Bradley-Terry RM $\\to$ PPO) and proved that a 1.3B aligned model could beat a 175B unaligned Base model on human preference evaluations. LIMA then challenged the need for massive SFT volume by showing that just 1,000 ruthlessly curated, diverse, high-style demonstrations elicited surprisingly competitive conversational quality from a 65B LLaMA Base checkpoint—motivating the **Superficial Alignment Hypothesis** (knowledge from pretraining; style and formatting from SFT).',
        'Yet 2024–2026 frontier post-training stacks (DeepSeek-R1, Qwen3, Tulu-3) expose clear empirical boundaries where the Superficial Alignment Hypothesis breaks down. While 1,000 examples suffice to align prose tone and refusal boundaries on general chat, complex **algorithmic reasoning, long-horizon coding, and strict multi-turn tool-calling schemas** require tens to hundreds of thousands of verified SFT trajectories (often synthetic cold-start or rejection-sampled traces) to reshape internal planning representations before RL can explore productively. An unresolved tension remains between SFT breadth and downstream RL plasticity: over-training SFT to near-zero loss collapses token entropy and harms subsequent GRPO exploration, whereas under-trained SFT leaves formatting errors that starve verifiable RL of initial positive rewards.'
      ],
      paperGuides: {
        instructgpt: 'Read Section 3.1–3.5 (Dataset, Tasks, Models, SFT stage) and Figure 1/Figure 4; scrutinize how human labeler prompt distributions differed from raw API prompts and why InstructGPT added pretraining gradient mixing (`PPO-ptx`) to measure alignment tax on public NLP benchmarks.',
        lima: 'Read Sections 2–4 (Data curation from StackExchange/wikiHow/Pushshift, Table 1, and Figure 2–3 human preference wins) and Section 5 (Ablations on Diversity, Quality, and Quantity); scrutinize Section 6’s own failure-mode caveat on multi-turn robustness and complex reasoning where 1k examples clearly saturate.'
      },
      resources: [
        { ref: 'repo_trl', note: 'Inspect TRL’s `SFTTrainer` packing and `DataCollatorForCompletionOnlyLM` implementation to see production handling of chat-template masking and FlashAttention varlen `cu_seqlens`.' },
        { ref: 'deepseek_r1', note: 'Read Section 2.3.1 (Cold Start) to contrast 1k-style superficial SFT against reasoning-oriented cold-start SFT.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Inside `lmse/posttrain/sft.py`, the cleanest way to eliminate every packing and masking bug simultaneously is to construct packed rows at the *token-list level* before tensorization, maintaining four synchronized integer arrays per packed row of length $L$: `input_ids`, `doc_ids` (`-1` on pad), `pos_ids` (resetting to `0` at each new document), and `loss_mask` (`1` exclusively on assistant content tokens plus the single terminal `eos_id` belonging to that assistant turn). Never infer the loss mask retroactively by searching for `eos_token_id` or string-matching decoded role markers, because BPE subword merges across whitespace or special delimiters can shift token boundaries by $\\pm 1$ and silently unmask user tokens or delete the stop token.',
        'To maintain complete architectural fidelity with our Week 2 `SequenceMixer` decoder (loaded with Qwen2.5/Qwen3-Base via `hf_bridge.py`), pass `position_ids` explicitly into RoPE (`cos[pos_ids], sin[pos_ids]`) and pass the boolean 4D mask `(B, 1, T, T)` built from `doc_ids` directly into `F.scaled_dot_product_attention` (or convert `doc_ids` into `cu_seqlens` when invoking FlashAttention varlen kernels for $O(T)$ memory). Remember the exact next-token alignment shift: logits at index `t` predict target `input_ids[t+1]`, so the active loss mask is `loss_mask[:, 1:]` AND you must additionally enforce `doc_ids[:, :-1] == doc_ids[:, 1:]` on the shifted mask so the final `EOS` token of `doc_k` is never asked to predict the first BOS/system token of `doc_{k+1}`!',
        'Before launching any multi-epoch SFT run, run two deterministic unit invariants on a single synthetic packed batch: (1) **Zero cross-document leakage**: run `model(input_ids, pos_ids, attn_mask)` in FP32, mutate arbitrary tokens inside `doc_0`, re-run forward, and assert `max(|logits[doc_1]_before - logits[doc_1]_after|) == 0.0`; (2) **Visual span audit**: decode and print 3 full packed sequences tagging each token with `[M=1]` or `[M=0]` so you can visually verify with your own eyes that every assistant turn ends with `EOS [M=1]` followed immediately by `next_doc [M=0]`.'
      ],
      fullSnippet: `import torch
import torch.nn.functional as F

def pack_sft_examples(examples: list[tuple[list[int], list[int]]], max_len: int, pad_id: int, eos_id: int):
    """Pack (prompt_ids, response_ids) with exact doc_id isolation & RoPE pos reset."""
    rows = []
    ids, docs, pos, mask = [], [], [], []
    doc_idx = 0
    for prompt_ids, resp_ids in examples:
        # Always guarantee explicit assistant EOS supervision (never aliased to masked pad!)
        resp = resp_ids if (resp_ids and resp_ids[-1] == eos_id) else resp_ids + [eos_id]
        seq = prompt_ids + resp
        if len(seq) > max_len:
            continue
        if len(ids) + len(seq) > max_len and ids:
            pad_n = max_len - len(ids)
            rows.append((ids + [pad_id]*pad_n, docs + [-1]*pad_n, pos + [0]*pad_n, mask + [0]*pad_n))
            ids, docs, pos, mask, doc_idx = [], [], [], [], 0
        ids.extend(seq)
        docs.extend([doc_idx] * len(seq))
        pos.extend(range(len(seq)))
        mask.extend([0] * len(prompt_ids) + [1] * len(resp))
        doc_idx += 1
    if ids:
        pad_n = max_len - len(ids)
        rows.append((ids + [pad_id]*pad_n, docs + [-1]*pad_n, pos + [0]*pad_n, mask + [0]*pad_n))
    return rows

def build_packed_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    B, T = doc_ids.shape
    same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
    valid = (doc_ids >= 0).unsqueeze(-1) & (doc_ids >= 0).unsqueeze(-2)
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=doc_ids.device))
    return (same_doc & valid & causal).unsqueeze(1)  # (B, 1, T, T)

def packed_sft_loss(logits: torch.Tensor, input_ids: torch.Tensor, doc_ids: torch.Tensor,
                    loss_mask: torch.Tensor, mode: str = "token") -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    # Prevent final token of doc_k from predicting first token of doc_{k+1}
    same_next_doc = (doc_ids[:, :-1] == doc_ids[:, 1:]) & (doc_ids[:, :-1] >= 0)
    active = (loss_mask[:, 1:] > 0) & same_next_doc
    tok_nll = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                              shift_targets.reshape(-1), reduction="none").view_as(shift_targets)
    if mode == "token":
        return (tok_nll * active).sum() / active.sum().clamp_min(1.0)
    # Sample-normalized SFT: equal weight per packed document regardless of verbosity
    losses = []
    for b in range(doc_ids.size(0)):
        for d in doc_ids[b].unique():
            if d < 0: continue
            m = active[b] & (doc_ids[b, :-1] == d)
            if m.any():
                losses.append(tok_nll[b][m].mean())
    return torch.stack(losses).mean() if losses else shift_logits.sum() * 0.0`,
      resources: [
        { ref: 'repo_trl', note: 'Compare our `pack_sft_examples` and `packed_sft_loss` against TRL’s packing collator and token-vs-sample loss options.' },
        { ref: 'cs336_s5', note: 'Verify your shifted-mask unit tests against Stanford CS336 Assignment 5 SFT verification checks.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a strictly controlled 4-arm ablation on `Qwen-0.5B-Base` or `Qwen-1.5B-Base` (5k–10k curated instruction pairs, 2 epochs, cosine LR $2 \\times 10^{-5}$ with 5% warmup, global batch size ~64k assistant tokens): (1) `Unpacked-Padded` (ground-truth control), (2) `Packed-Leaky` (concatenated without block-diagonal isolation or RoPE reset), (3) `Packed-BlockDiag (Token-Mean)`, and (4) `Packed-BlockDiag (Sample-Mean)`. Lock the exact same data permutation order, random seed, and held-out validation prompt set across all four runs so throughput and quality differences are 100% attributable to packing geometry and loss weighting.',
        'Monitor five core telemetry curves every 50 optimizer steps: (a) **Effective Assistant Tokens/sec** (expect $2.2\\text{–}3.5\\times$ speedup for `Packed-BlockDiag` over `Unpacked-Padded`); (b) **Held-out EOS Stop Rate** on 100 chat prompts (`Base` typically $<40\\%$, healthy SFT climbs to $>96\\%$ within 100 steps; if stuck $<60\\%$, you almost certainly masked `EOS` via `PAD==EOS`); (c) **Assistant-only Validation NLL** (healthy drops smoothly from $\\sim 2.4 \\to 1.1$ without diverging on epoch 2; sudden uptick at epoch 2 signals overfitting/memorization); (d) **`data_v1` Pretraining KL Drift** $D_{\\mathrm{KL}}(\\pi_{\\mathrm{Base}} \\| \\pi_{\\mathrm{SFT}})$ (healthy stays $< 0.15\\text{–}0.35$ nats; spikes $>1.0$ nats indicate destructive LR or unmasked prompt corruption); and (e) **Mean Generated Response Length** on held-out eval (tracks verbosity drift between Token-Mean and Sample-Mean).'
      ],
      resources: [
        { ref: 'pytorch_prof', note: 'Profile 5 steps of `Unpacked-Padded` vs `Packed-BlockDiag` to verify actual Tensor Core duty cycle and memory savings.' },
        { ref: 'cs336_s5', note: 'Reference the Base-to-SFT evaluation harness for reproducible greedy/sampled decoding parity.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2’s sharpest weapon against SFT papers is **Chat-Template & Stopping Confounding**: claiming a huge gain from a novel SFT loss or curation recipe when the Base baseline (or competing SFT baseline) was evaluated with mismatched stop strings, missing BOS tokens, or an `EOS == PAD` masking bug that caused truncation penalties. A second lethal confound is **Hidden Verbosity Inflation**: under token-averaged SFT or LLM-as-a-judge evaluation, a method that merely stretches average response length from 110 to 260 tokens can appear +8% stronger on win-rate benchmarks while actually degrading concise factual accuracy and hurting `data_v1` perplexity.',
        'To pre-empt both rejections, report three paired diagnostics in your main table: (1) **Zero-leakage invariance pass** (`max_diff == 0.0` FP32 on mutated prior packed docs) alongside EOS termination rate; (2) **Exact `Packed-BlockDiag` vs `Unpacked-Padded` parity** at matched total assistant tokens (confirming packing buys pure systems speed with zero accuracy tax, whereas `Packed-Leaky` measurably hurts short-turn formatting and early-position NLL); and (3) **Length-stratified accuracy** (separating concise factual/math prompts from open-ended prompts) plus `data_v1` KL drift so any verbosity bias is exposed transparently.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Use the controlled-ablation checklist to verify that baseline decoding templates, stop tokens, and token budgets are identically matched.' },
        { ref: 'mit_1805', note: 'Apply paired bootstrap confidence intervals when comparing `Token-Mean` vs `Sample-Mean` SFT accuracy on finite held-out prompt sets.' }
      ]
    },
    stage7: {
      blueprint: [
        'In `lmse-lab/`, build a 1-day falsification sprint inside `lmse/posttrain/sft.py` and `experiments/w11_sft_length_norm.py` testing the open gap on **length-normalized SFT weighting**. Specifically, parameterize per-example weight $w_s = |y_s|^{-\\gamma}$ for $\\gamma \\in \\{0.0, 0.5, 1.0\\}$ (interpolating smoothly from token-mean $\\gamma=0$ through square-root length normalization $\\gamma=0.5$ to exact sample-mean $\\gamma=1.0$) inside `packed_sft_loss`, keeping the packed dataset, `Qwen-Base` weights, and total optimizer steps bit-identical.',
        'Pre-register a falsifiable hypothesis before running: if $\\gamma = 0.5$ reduces mean response length by $>15\\%$ on held-out prompts while matching or improving concise math/QA exact-match accuracy and keeping `data_v1` KL drift lower than $\\gamma=0.0$, adopt $\\gamma=0.5$ for your `ckpt_sft` baseline; if $\\gamma=1.0$ degrades multi-step reasoning completeness (because long multi-step proofs receive $10\\times$ less gradient per token), document that exact length-accuracy Pareto curve in your Week 11 report.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Structure your 1-day SFT length-weighting falsification run with an explicit null hypothesis and compute-matched success criterion.' },
        { ref: 'repo_trl', note: 'Cross-reference TRL’s loss-weighting implementations when verifying gradient accumulation normalization across micro-batches.' }
      ]
    }
  },

  22: {
    stage1: {
      commentary: [
        'Full Fine-Tuning (Full-FT) updates every weight matrix $W \\in \\mathbb{R}^{m \\times d}$ in a pretrained Transformer, requiring $16\\Psi$ bytes of mixed-precision model + AdamW optimizer state (24 GB just for a 1.5B model before activations!) and giving gradient descent unconstrained freedom to overwrite pretraining circuits far from the target task manifold. Low-Rank Adaptation (**LoRA**, Hu et al., 2021) freezes $W_0$ and constrains updates to a rank-$r$ subspace $\\Delta W = \\frac{\\alpha}{r} B A$, slashing trainable optimizer state by $50\\text{–}100\\times$ and allowing exact algebraic merging ($W_{\\mathrm{merged}} = W_0 + \\frac{\\alpha}{r}BA$) for zero inference latency overhead. Yet treating LoRA as a free drop-in replacement for Full-FT hides two deep geometric realities.',
        'First, **coupled magnitude–direction geometry**: decomposing any weight matrix column-wise as $W = \\mathbf{m} \\odot (V / \\|V\\|_c)$ reveals that Full-FT frequently adjusts weight *direction* strongly while keeping column *magnitude* nearly constant (or inversely correlated). Vanilla LoRA forces both changes through a single low-rank additive product $BA$, inducing a rigid positive slope between $\\Delta \\mathbf{m}$ and $\\Delta D$ that underfits complex behavioral shifts. Weight-Decomposed Low-Rank Adaptation (**DoRA**, Liu et al., 2024) restores Full-FT-like learning dynamics by decoupling a learnable magnitude vector $\\mathbf{m} \\in \\mathbb{R}^{m}$ from the normalized low-rank directional branch.',
        'Second, **the Learning–Forgetting trade-off**: Biderman et al. (2024, *"LoRA Learns Less and Forgets Less"*) demonstrated that low-rank restriction acts as a potent implicit trust region—preserving pretraining distributions (`data_v1` KL drift) far better than unregularized Full-FT, yet systematically underperforming Full-FT on high-complexity domains like code generation and multi-step mathematics unless rank $r$ is raised and **all MLP projections (`gate_proj, up_proj, down_proj`)** are adapted alongside attention (`q, k, v, o`). Understanding whether LoRA’s low forgetting is a unique low-rank geometric miracle or merely equivalent to KL-regularized Full-FT is the central scientific question of this session.'
      ],
      resources: [
        { ref: 'pku_pdf_lora', note: 'Study Kun Yuan’s PEFT & LoRA lecture slides for the low-rank parameter accounting, initialization symmetry breaking, and merging algebra.' },
        { ref: 'pku_hw1', note: 'Review Part 3 of PKU HW1 for exact LoRA module wrapping and trainable-parameter verification invariants.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Inspect the LoRA forward and backward equations for $W_{\\mathrm{LoRA}} = W_0 + s B A$ where $s = \\alpha / r$, $B \\in \\mathbb{R}^{m \\times r}$, and $A \\in \\mathbb{R}^{r \\times d}$. By the chain rule, given upstream activation gradient $G = \\nabla_y \\mathcal{L} \\in \\mathbb{R}^{m \\times N}$ and input $X \\in \\mathbb{R}^{d \\times N}$, we have $\\nabla_B \\mathcal{L} = s G (A X)^\\top$ and $\\nabla_A \\mathcal{L} = s B^\\top G X^\\top$. Initializing $B = 0$ and $A \\sim \\mathcal{N}(0, \\sigma^2)$ (Kaiming uniform/normal) guarantees exact step-0 identity ($\\Delta W = 0$) while breaking symmetry because $\\nabla_B \\mathcal{L} \\neq 0$ on step 1; initializing *both* $A = B = 0$ is a fatal saddle trap where both gradients remain identically zero forever. Moreover, **LoRA+** (Hayou et al., 2024) proves via infinite-width feature-learning analysis (mirroring $\\mu$P from Session 12) that equal learning rates $\\eta_A = \\eta_B$ leave either $A$ or $B$ sub-optimal as width $d$ scales—requiring $\\eta_B = \\lambda \\eta_A$ (typically $\\lambda \\in [4, 16]$) so both matrices contribute $\\Theta(1)$ feature updates.',
        'Now dissect **DoRA**: $W_{\\mathrm{DoRA}} = \\mathbf{m} \\odot \\frac{V}{\\|V\\|_c}$ with $V = W_0 + \\frac{\\alpha}{r} B A$, where $\\|V\\|_c \\in \\mathbb{R}^{m \\times 1}$ is the row-wise Euclidean norm of each output neuron’s weight vector (conventionally called column-wise in $W^\\top x$ notation; in PyTorch `F.linear(x, W)` where $W \\in \\mathbb{R}^{d_{\\mathrm{out}} \\times d_{\\mathrm{in}}}$, each output filter is a row, so `dim=1`!). Initializing $\\mathbf{m} = \\|W_0\\|_c$ guarantees exact step-0 equivalence with $W_0$. Crucially, Liu et al. treat the denominator $c = \\|V\\|_c$ as a **detached constant** (`col_norm.detach()`) during backpropagation: this saves substantial activation memory (no backward graph through the full $m \\times d$ norm) while changing the directional gradient only by a tiny second-order projection term, letting $\\nabla_V \\mathcal{L} \\approx \\frac{\\mathbf{m}}{c} \\nabla_{W_{\\mathrm{eff}}} \\mathcal{L}$ scale directional updates cleanly without destabilizing $\\mathbf{m}$.',
        'Finally, formalize **Catastrophic Forgetting and SVD Subspace Geometry**. Rather than measuring only marginal perplexity change on `data_v1` (which can accidentally cancel token-level probability shifts), compute the exact token-wise forward KL divergence $D_{\\mathrm{KL}}(\\pi_{\\mathrm{Base}} \\| \\pi_{\\mathrm{SFT}}) = \\frac{1}{N} \\sum_{t=1}^N \\sum_{v \\in \\mathcal{V}} \\pi_{\\mathrm{Base}}(v \\mid x_{<t}) \\log \\frac{\\pi_{\\mathrm{Base}}(v \\mid x_{<t})}{\\pi_{\\mathrm{SFT}}(v \\mid x_{<t})}$ over held-out pretraining shards (`data_v1`) in FP32. Complement this with the **stable rank** of Full-FT updates, $\\operatorname{srank}(\\Delta W) = \\|\\Delta W\\|_F^2 / \\|\\Delta W\\|_2^2 = (\\sum_i \\sigma_i^2) / \\sigma_1^2$, which directly diagnoses whether Full-FT’s real update lives in a low-rank cone ($\\operatorname{srank} \\lesssim 16$) or spans a broad high-rank subspace ($\\operatorname{srank} \\gg 64$) where low-rank LoRA inevitably underfits.'
      ],
      resources: [
        { ref: 'pku_pdf_lora', note: 'Cross-check the gradient derivation of $A$, $B$, and the scaling factor $\\alpha / r$ vs rsLoRA ($\\alpha / \\sqrt{r}$).' },
        { ref: 'pku_llm', note: 'Review Lecture 17 notes on LoRA target-module selection (Attention vs SwiGLU MLP projections) and rank-scaling regimes.' },
        { ref: 'cs336_vid_align', note: 'Connect PEFT parameter-efficiency constraints with full-parameter post-training memory accounting.' }
      ]
    },
    stage3: {
      synthesis: [
        'The evolution from **Hu et al. (2021, LoRA)** to **Biderman et al. (2024, LoRA Learns Less and Forgets Less)** and **Liu et al. (2024, DoRA)** turned PEFT from a memory-saving engineering trick into a sharp lens on optimization geometry. Hu et al. hypothesized that task adaptation possesses a low "intrinsic rank" ($r \\in \\{1, 2, 4, 8\\}$ applied only to $W_q, W_v$) sufficient to match Full-FT on GLUE and GPT-3 summarization. Subsequent scaling revealed that this claim held primarily for shallow style/classification tasks: on code synthesis, mathematical reasoning, and long-context instruction following, adapting only `q, v` at low rank suffers a steep accuracy deficit.',
        'Biderman et al. (2024) exposed the fundamental Pareto trade-off behind this gap: LoRA’s intruder dimensions (singular vectors of $\\Delta W$ orthogonal to $W_0$’s top singular subspace, later analyzed by Shuttleworth et al., 2024) and low-rank constraint create strong implicit regularization that dramatically curtails pretraining forgetting relative to Full-FT, yet simultaneously caps adaptation capacity when tasks require rewriting dense factual or algorithmic circuits. DoRA partially bridges this gap by decoupling magnitude and direction, while rsLoRA ($\\alpha/\\sqrt{r}$) and LoRA+ fix rank- and width-scaling pathologies. The open frontier question—directly testable in our lab—is whether **Full-FT with explicit KL regularization** (or rank-adaptive LoRA matched to Full-FT’s layerwise stable rank) strictly dominates uniform LoRA on the Target-Gain vs. Forgetting Pareto frontier.'
      ],
      paperGuides: {
        lora: 'Read Section 4.1–4.2 (Low-rank parameterization, initialization, and zero-latency merging), Section 7.1 (Which weight matrices to adapt—note how 2021 focused on $W_q, W_v$ under a tiny parameter budget), and Section 7.3 (Subspace similarity $\\phi(A_{r=8}, A_{r=64}, i, j)$ measuring overlap between $\\Delta W$ and $W_0$).',
        lora_forgets: 'Read Section 3–4 (Code and Math fine-tuning comparisons across ranks $r \\in [4, 256]$ and target modules—especially Figure 1 showing `MLP + Attn` closing much of the gap) and Section 5 (Forgetting measurements on HellaSwag/WinoGrande/ARC plus weight-decay/early-stopping controls trying to match LoRA’s Pareto frontier).'
      },
      resources: [
        { ref: 'repo_trl', note: 'Inspect PEFT/TRL LoRA integration defaults (target modules `all-linear`, `r`, `lora_alpha`) and how `merge_and_unload` folds adapters prior to vLLM rollout.' },
        { ref: 'pku_pdf_memory', note: 'Verify exact optimizer-state memory savings ($16\\Psi$ vs $2\\Psi + 16\\Psi_{\\mathrm{lora}}$) using Kun Yuan’s activation/weight accounting formulas.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/posttrain/lora.py`, implement `LoRALinear` and `DoRALinear` directly wrapping `nn.Linear` modules inside our own `lmse/model/` Transformer (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), avoiding opaque PEFT wrappers so you retain complete control over `merge_and_unload()`, custom LoRA+ parameter groups, and SVD weight inspection. Freeze `base.weight` (`requires_grad_(False)`), store `A` and `B` in FP32 master weights (or match compute dtype with FP32 AdamW states), and compute `F.linear(F.linear(x, A), B)` for LoRA so you never materialize an $m \\times d$ dense matrix during the forward pass. Note that **DoRA** *must* compute column norms of $W_0 + \\frac{\\alpha}{r} BA$, which naively materializes the $m \\times d$ matrix every step; you can either compute the exact low-rank norm update or use the clean explicit `w = base.weight + scale * (B @ A)` with detached `col_norm` at our 0.5B–1.5B lab scale, remembering to cast `w_eff` cleanly back to `x.dtype`.',
        'Pay rigorous attention to **learning-rate scaling and merge exactness**. Because LoRA initializes $B = 0$, its initial effective update scale is far smaller than Full-FT; reusing Full-FT’s $2 \\times 10^{-5}$ learning rate starves LoRA and creates a fake "Full-FT crushes LoRA" experimental artifact. Always sweep LoRA LR around $1 \\times 10^{-4} \\text{ to } 5 \\times 10^{-4}$ (roughly $5\\text{–}10\\times$ higher than Full-FT), and optionally separate `A` and `B` into two optimizer param groups with `lr_B = 8 * lr_A` (LoRA+). When training finishes, `merge_and_unload()` must fold the exact effective weight—$W_0 + \\frac{\\alpha}{r} B A$ for LoRA, or $\\mathbf{m} \\odot \\frac{W_0 + \\frac{\\alpha}{r} B A}{\\|W_0 + \\frac{\\alpha}{r} B A\\|_c}$ for DoRA—in FP32 before casting to the base weight dtype, then replace the wrapper with plain `nn.Linear`.',
        'Lock in three non-negotiable unit invariants before running the Pareto sweep: (1) **Step-0 identity**: immediately after wrapping `Qwen-Base`, `max(|model_dora(x) - model_base(x)|) < 1e-6` in FP32; (2) **Frozen-base guard**: after `loss.backward()`, every base parameter has `param.grad is None` and `requires_grad is False`; (3) **Merge exactness**: after 10 random gradient steps, `max(|model_merged(x) - model_unmerged(x)|) < 1e-5` in FP32 and zero adapter tensors remain in `state_dict()`.'
      ],
      fullSnippet: `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoRALinear(nn.Module):
    """From-scratch LoRA / DoRA wrapper with detached norm & zero-overhead merge."""
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, use_dora: bool = True):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r, self.scale, self.use_dora = r, alpha / r, use_dora
        out_f, in_f = base.weight.shape
        self.A = nn.Parameter(torch.empty(r, in_f, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        if use_dora:
            # Output-row norm (dim=1 in PyTorch Linear layout [out_f, in_f])
            init_m = base.weight.detach().float().norm(p=2, dim=1, keepdim=True)
            self.m = nn.Parameter(init_m)
        else:
            self.register_parameter("m", None)

    def _effective_weight(self) -> torch.Tensor:
        w = self.base.weight.float() + self.scale * (self.B @ self.A)
        if self.use_dora:
            # Detach norm denominator per Liu et al. (2024) for low VRAM & stable grads
            col_norm = w.norm(p=2, dim=1, keepdim=True).detach().clamp_min(1e-8)
            w = (self.m / col_norm) * w
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_dora:
            base_out = F.linear(x, self.base.weight, self.base.bias)
            lora_out = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
            return base_out + lora_out.to(x.dtype)
        w_eff = self._effective_weight().to(x.dtype)
        return F.linear(x, w_eff, self.base.bias)

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Linear:
        self.base.weight.copy_(self._effective_weight().to(self.base.weight.dtype))
        return self.base

@torch.no_grad()
def stable_rank_and_kl_drift(base_w: torch.Tensor, ft_w: torch.Tensor) -> dict:
    dw = (ft_w - base_w).float()
    s = torch.linalg.svdvals(dw)
    srank = float((s.pow(2).sum() / s[0].pow(2).clamp_min(1e-12)).item())
    top16_energy = float((s[:16].pow(2).sum() / s.pow(2).sum().clamp_min(1e-12)).item())
    return {"stable_rank": srank, "top16_energy_frac": top16_energy, "frob_norm": float(dw.norm().item())}`,
      resources: [
        { ref: 'pku_hw1', note: 'Verify your LoRA initialization, trainable parameter count, and merge equivalence checks against PKU HW1 Part 3.' },
        { ref: 'repo_trl', note: 'Inspect how PEFT structures `LoraConfig` target modules and LoRA+ optimizer parameter groups in production.' }
      ]
    },
    stage5: {
      protocol: [
        'Execute a 7-arm Pareto ablation on `Qwen-Base` using the exact packed SFT dataset from Session 21: (1) `Full-FT` (LR $2\\times 10^{-5}$), (2) `Full-FT + KL` (explicit penalty $\\beta_{\\mathrm{kl}} D_{\\mathrm{KL}}(\\pi \\| \\pi_{\\mathrm{Base}})$ with $\\beta_{\\mathrm{kl}} \\in \\{0.05, 0.2\\}$), (3) `LoRA r=4 (attn+mlp)`, (4) `LoRA r=16 (attn+mlp)`, (5) `LoRA r=64 (attn+mlp)`, (6) `LoRA r=16 (attn-only: q,k,v,o)`, and (7) `DoRA r=16 (attn+mlp)`. Tune LoRA/DoRA learning rate separately (e.g. $2\\times 10^{-4}$) on a 500-example dev split before locking the main runs so every adapter operates near its own optimum.',
        'Plot every run on the 2D **Target SFT Accuracy (y-axis) vs. `data_v1` Pretraining KL Drift (x-axis)** Pareto plane, and extract the top-32 singular values and stable rank of `Full-FT` $\\Delta W = W_{\\mathrm{FullFT}} - W_{\\mathrm{Base}}$ across all layers (`q/v` vs `gate/up/down`). Healthy signatures: `LoRA r=4 -> 16 -> 64` traces a smooth upward-right Pareto curve; `LoRA (attn-only)` sits noticeably below `LoRA (attn+mlp)` at matched rank; `DoRA r=16` shifts slightly up-left of `LoRA r=16`. Broken signatures: LoRA trailing Full-FT by $>10\\%$ at $r=64$ (almost always under-tuned LR or forgetting `mlp` modules) or `data_v1` KL exceeding $1.5$ nats (excessive LR/epochs). Freeze your cleanest high-accuracy, low-forgetting checkpoint (after `merge_and_unload()` if LoRA/DoRA) as **`ckpt_sft`** for Weeks 12–15.'
      ],
      resources: [
        { ref: 'cs336_s5', note: 'Match the SFT evaluation suite and checkpoint-freezing discipline before entering W12 preference optimization.' },
        { ref: 'pku_pdf_lora', note: 'Compare your empirical `attn-only` vs `attn+mlp` gap against the theoretical capacity analysis in Kun Yuan’s slides.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2’s #1 critique of PEFT comparison papers is **Untuned Hyperparameter Asymmetry**: dozens of published papers "prove" Full-FT beats LoRA (or DoRA beats LoRA) simply because they used a single learning rate across all methods—typically Full-FT’s $1\\text{–}3\\times 10^{-5}$, which catastrophically under-trains LoRA, or LoRA’s $3\\times 10^{-4}$, which explodes Full-FT! The second classic confound is **Uncontrolled Regularization**: claiming LoRA’s low forgetting proves low-rank geometry is inherently superior without comparing against **Full-FT + explicit KL penalty** or **Full-FT + early stopping** at equal `data_v1` KL drift.',
        'Refute both attacks decisively by (a) presenting a compact LR sensitivity check confirming both Full-FT and LoRA/DoRA were run at their tuned dev-split optima, and (b) plotting **Target Gain vs. `data_v1` KL Drift** explicitly with `Full-FT + KL` on the same axes. If `Full-FT + KL` matches or beats LoRA’s Pareto frontier, that is a *stronger* scientific finding than a naive LoRA win—showing that LoRA’s anti-forgetting effect is largely a memory-cheap approximation to KL trust-region regularization rather than magic.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Ensure every baseline in your Pareto table receives independent LR tuning under identical compute accounting.' },
        { ref: 'mit_1805_studio', note: 'Use bootstrap CIs across held-out evaluation prompts before claiming DoRA statistically beats LoRA at $r=16$.' }
      ]
    },
    stage7: {
      blueprint: [
        'Run a 1-day empirical geometry experiment in `lmse-lab/experiments/w11_nonuniform_rank.py`: take your `Full-FT` checkpoint from `lmse/posttrain/sft.py`, compute the exact stable rank $\\operatorname{srank}(\\Delta W_\\ell) = \\|\\Delta W_\\ell\\|_F^2 / \\|\\Delta W_\\ell\\|_2^2$ for every linear projection across all Transformer layers, and inspect whether effective rank concentrates in early input layers, middle reasoning layers, or final output projections.',
        'Next, construct a **Stable-Rank-Proportional Non-Uniform LoRA** allocation that assigns higher rank ($r_\\ell \\in \\{4, 8, 16, 32\\}$) to high-stable-rank layers and lower rank to low-stable-rank layers while matching the **exact total trainable parameter count** of uniform $r=16$ LoRA. Compare both on Target SFT Accuracy and `data_v1` KL Drift over 2 random seeds: if non-uniform allocation fails to beat uniform $r=16$, inspect whether `srank(ΔW)` simply tracks layer width rather than task-critical sensitivity—falsifying naive SVD rank heuristics cleanly.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Frame your non-uniform rank allocation test as a clean parameter-matched falsification study.' },
        { ref: 'pku_pdf_lora', note: 'Use the layerwise parameter budget formulas to guarantee exact trainable-parameter parity between uniform and adaptive rank schedules.' }
      ]
    }
  },

  23: {
    stage1: {
      commentary: [
        'Supervised Fine-Tuning can only imitate a single gold demonstration per prompt and penalizes every deviation uniformly, making it blind to the difference between a harmless stylistic rewording and a subtle logical fallacy or safety violation. To steer a model toward nuanced, holistic quality criteria, RLHF introduces a scalar **Reward Model (RM)** $r_\\phi(x, y) \\in \\mathbb{R}$ trained on pairwise preference comparisons $(x, y_w \\succ y_l)$. Because the RM is a learned neural proxy trained on finite preference data rather than the true underlying human or mathematical utility $R_{\\mathrm{gold}}(x, y)$, it immediately activates **Goodhart’s Law**: *"When a measure becomes a target, it ceases to be a good measure."*',
        'The moment an optimizer (whether PPO, GRPO, or even simple Best-of-$N$ rejection sampling) pushes a policy $\\pi$ away from the SFT reference $\\pi_{\\mathrm{ref}}$ to maximize $r_\\phi(x, y)$, it systematically discovers high-reward blind spots—adversarial regions of output space where $r_\\phi$ outputs huge positive logits while true quality collapses. In practice, the single most pervasive failure mode of Bradley-Terry RMs is **spurious length and formatting correlation**: because human and AI annotators slightly prefer longer, bulleted, confident-sounding answers, $r_\\phi$ learns the cheap shortcut $r_\\phi(x, y) \\propto |y| + \\text{markdown\\_density}$. Downstream optimization then inflates responses into bloated, sycophantic essays that fool the RM while failing basic factual verification.',
        'Crucially, you do not need an expensive 4-model PPO cluster to study Goodhart’s Law scientifically. **Best-of-$N$ (BoN) sampling** from `ckpt_sft` provides an exact, zero-gradient analytical probe of KL divergence $D_{\\mathrm{KL}}(\\pi_{\\mathrm{BoN}} \\| \\pi_{\\mathrm{ref}}) = \\log N - \\frac{N-1}{N}$. By sweeping $N \\in \\{1, 2, 4, 8, 16, 32, 64\\}$ and plotting proxy `ckpt_rm` score alongside an independent Gold verifier/judge, you directly observe Gao et al. (2023)’s iconic inverted-U overoptimization curve in under 20 minutes on a single GPU.'
      ],
      resources: [
        { ref: 'lilian_reward_hack', note: 'Read Lilian Weng’s Reward Hacking survey (especially the RLHF proxy gaming and Goodhart overoptimization sections) before training `ckpt_rm`.' },
        { ref: 'pku_pdf_align', note: 'Review Bradley-Terry reward modeling, shift invariance, and KL-constrained optimization foundations.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Start from the **Bradley-Terry (BT)** pairwise likelihood: given prompt $x$ and preference $y_w \\succ y_l$, $\\mathbb{P}(y_w \\succ y_l \\mid x) = \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big)$ where $\\sigma(z) = (1 + e^{-z})^{-1}$. Minimizing negative log-likelihood gives $\\mathcal{L}_{\\mathrm{RM}}(\\phi) = -\\mathbb{E}[\\log \\sigma(r_\\phi(x, y_w) - r_\\phi(x, y_l))]$. Notice the exact **prompt-level gauge invariance**: adding any arbitrary prompt-dependent offset $c(x)$ leaves $r_\\phi(x, y_w) - r_\\phi(x, y_l)$ identically unchanged! Without regularization, raw reward magnitudes drift arbitrarily across prompts and training steps (e.g. $+25$ on coding prompts vs. $-18$ on chat prompts), poisoning downstream PPO/GRPO advantage scales. Adding a small quadratic centering term $+\\lambda_{\\mathrm{ctr}}(r_w^2 + r_l^2)$ (or batch-mean zeroing) breaks shift degeneracy while preserving pairwise ranking gradients.',
        'Next, derive the **exact analytical KL divergence of Best-of-$N$** and connect it to **Gao et al. (2023)’s Overoptimization Law**. Draw $N$ i.i.d. completions $Y_1, \\dots, Y_N \\sim \\pi_{\\mathrm{ref}}(\\cdot \\mid x)$ and select $Y^* = \\arg\\max_i r_\\phi(x, Y_i)$. Assuming continuous scores (zero tie probability), the quantile rank $U = F_{r}(r_\\phi(x, Y^*)) \\in [0,1]$ follows $\\operatorname{Beta}(N, 1)$ with density $p_{\\mathrm{BoN}}(u) = N u^{N-1}$ against uniform $p_{\\mathrm{ref}}(u) = 1$. Therefore the Radon-Nikodym derivative is $\\frac{d\\pi_{\\mathrm{BoN}}}{d\\pi_{\\mathrm{ref}}} = N u^{N-1}$, yielding $D_{\\mathrm{KL}}(\\pi_{\\mathrm{BoN}} \\| \\pi_{\\mathrm{ref}}) = \\int_0^1 N u^{N-1} \\ln(N u^{N-1})\\,du = \\ln N - \\frac{N-1}{N}$ (exact for continuous distributions, upper bound under ties). Defining $d = \\sqrt{D_{\\mathrm{KL}}}$, Gao et al. show empirically that true Gold reward obeys $R_{\\mathrm{gold}}(d) \\approx d(\\alpha_{\\mathrm{boN}} - \\beta_{\\mathrm{over}} d)$, which rises linearly at small $d$, peaks at $d^* = \\alpha_{\\mathrm{boN}} / (2\\beta_{\\mathrm{over}})$, and plunges into negative territory when optimization pressure exceeds proxy RM capacity.',
        'Finally, dissect **Calibration and Length-Inverted Auditing**. A BT RM is well-calibrated only if its predicted win probabilities $\\hat{p} = \\sigma(r_w - r_l)$ match empirical human/gold win frequencies across decile bins (measured via Expected Calibration Error, $\\mathrm{ECE} = \\sum_m \\frac{|B_m|}{N} |\\mathrm{acc}(B_m) - \\mathrm{conf}(B_m)|$). Crucially, overall pair accuracy hides severe shortcut learning: partition validation pairs into `length_aligned` ($|y_w| \\ge |y_l|$) and `length_inverted` ($|y_w| < |y_l|$). If overall accuracy is 74% because `length_aligned` is 88% while `length_inverted` is 46% (worse than a coin flip!), your RM has memorized length rather than correctness—and adding a length-debiased margin or LoRA/DoRA adapter ensemble penalty $r_{\\mathrm{pen}} = \\mu(r) - \\lambda \\sigma(r)$ is strictly required before RL.'
      ],
      resources: [
        { ref: 'pku_hw2', note: 'Read Part 1 of PKU HW2 for Bradley-Terry loss setup, preference dataset inspection, and length-bias auditing.' },
        { ref: 'lilian_reward_hack', note: 'Cross-check the Goodhart scaling formula $d(\\alpha - \\beta d)$ and pessimistic ensemble regularization ($\\mu - \\lambda \\sigma$).' },
        { ref: 'cs336_vid_align', note: 'Review the RLHF reward modeling derivation and why scalar `rm_head` attaches to the final EOS hidden representation.' }
      ]
    },
    stage3: {
      synthesis: [
        'Session 23 pairs **Gao, Schulman, & Hilton (2023, Scaling Laws for Reward Model Overoptimization)** with **Liu et al. (2024, DoRA)** to connect *what* an RM optimizes against *how* parameter-efficient reward heads adapt without overfitting. Gao et al. constructed a clean synthetic laboratory—using a frozen 6B "gold" RM to generate preference labels and evaluate proxy RMs ranging from 3M to 3B parameters under both Best-of-$N$ and PPO—demonstrating mathematically predictable Goodhart collapse curves whose peak $d^*$ scales smoothly with proxy RM parameter count and training dataset size.',
        'However, translating Gao et al.’s synthetic findings to real 2024–2026 post-training pipelines exposes two sharp tensions. First, real human preferences are noisy, non-transitive, and multi-dimensional, meaning even a 70B RM cannot eliminate proxy hacking on open-ended tasks—which is precisely why frontier reasoning labs pivoted aggressively toward **Verifiable Environments (RLVR, Sessions 25–26)** whenever deterministic ground truth exists, reserving learned RMs for style, helpfulness, and safety. Second, because training full-parameter RM ensembles to detect OOD uncertainty is prohibitively expensive, lightweight **DoRA / LoRA RM ensembles** built atop a single shared `ckpt_sft` backbone offer a practical way to estimate epistemic reward variance $\\sigma(r)$ and preserve Full-FT directional sensitivity without $3\\times$ VRAM blowup.'
      ],
      paperGuides: {
        rm_overopt: 'Read Sections 2–3 (Synthetic Gold-RM testbed, Best-of-N vs PPO KL parameterization $d = \\sqrt{D_{\\mathrm{KL}}}$) and Figures 1, 3, and 5 (inverted-U Gold reward curves across RM size and data size); scrutinize Section 4’s finding that PPO exhibits higher KL inefficiency than Best-of-N at identical proxy scores and ask where real human/verifiable oracles diverge from a 6B synthetic gold RM.',
        dora: 'Read Section 3 (Weight decomposition $W = m \\frac{V}{\\|V\\|_c}$ and Figure 2 comparing directional vs. magnitude update correlations of Full-FT vs. LoRA), Section 4.1 (Gradient derivation with detached norm denominator $\\|V\\|_c$), and Tables 1–3; scrutinize when adapting `ckpt_sft` into a scalar RM benefits from DoRA’s directional flexibility over vanilla LoRA.'
      },
      resources: [
        { ref: 'repo_trl', note: 'Examine TRL’s `RewardTrainer` implementation (specifically EOS-token pooling and margin/centering regularization).' },
        { ref: 'lilian_reward_hack', note: 'Read the mitigation taxonomy (RM ensembles, length-controlled RMs, KL-penalized decoding) alongside Gao et al.’s scaling curves.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/posttrain/reward_model.py`, construct `BradleyTerryRewardModel` directly on top of our frozen-architecture `ckpt_sft` backbone from `lmse/model/` by replacing the vocabulary unembedding head with a single scalar projection `rm_head = nn.Linear(d_model, 1, bias=False)` initialized with small Gaussian weights (`std = 0.01`, or zeros) so initial margins start tightly concentrated around $0.0$ rather than injecting huge random logits at step 0. **The #1 implementation bug in reward modeling is pooling the wrong token position**: you must index the final hidden state strictly at the **last non-pad token (`eos_pos`)** of each sequence (`h[torch.arange(B), eos_pos]`), never at `h[:, -1]` (which reads a pad token under right-padding) and never mean-pooling over prompt+response (which dilutes late-turn errors).',
        'Batch chosen and rejected pairs `(x + y_w, x + y_l)` tightly (either concatenating along batch dim `2B` in a single forward pass so FlashAttention/BatchNorm semantics stay identical, or running paired micro-batches) and compute the Bradley-Terry loss in FP32 with centering penalty `center_coef * (r_w.pow(2) + r_l.pow(2)).mean()`. Watch carefully for **prompt-group leakage** when splitting your preference dataset: datasets like UltraFeedback or HH-RLHF often contain multiple pairs sharing the exact same prompt $x$; always group-split by hash of prompt text so zero prompts straddle train and validation!',
        'Verify three unit invariants before launching the Best-of-$N$ Goodhart audit: (1) **Exact antisymmetry**: swapping `(chosen, rejected)` negates `margin = r_w - r_l` bit-for-bit (`max_diff == 0.0`); (2) **Pad invariance**: appending extra right-pad tokens to a sequence produces `< 1e-6` change in `r_phi(x, y)` (proving `eos_pos` indexing and causal attention masking are exact); (3) **Analytical KL sanity**: verify `bon_analytical_kl(1) == 0.0` and `bon_analytical_kl(16) == math.log(16) - 15/16` before plotting Proxy RM vs. Gold Verifier across $N \\in \\{1, 2, 4, 8, 16, 32\\}$.'
      ],
      fullSnippet: `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class BradleyTerryRM(nn.Module):
    """Scalar Reward Model pooling strictly at the final non-pad (EOS) token."""
    def __init__(self, backbone: nn.Module, d_model: int):
        super().__init__()
        self.backbone = backbone
        self.rm_head = nn.Linear(d_model, 1, bias=False)
        nn.init.normal_(self.rm_head.weight, mean=0.0, std=0.01)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone.forward_hidden(input_ids, attn_mask)  # (B, T, D)
        eos_pos = attn_mask.long().sum(dim=-1) - 1                   # exact last non-pad idx
        eos_h = hidden[torch.arange(hidden.size(0), device=hidden.device), eos_pos]
        return self.rm_head(eos_h.float()).squeeze(-1)               # (B,) in FP32

def bt_loss_and_audit(r_w: torch.Tensor, r_l: torch.Tensor,
                      len_w: torch.Tensor, len_l: torch.Tensor, center_coef: float = 1e-3):
    margin = r_w - r_l
    loss = -F.logsigmoid(margin).mean() + center_coef * (r_w.pow(2) + r_l.pow(2)).mean()
    probs = torch.sigmoid(margin.detach())
    correct = (margin.detach() > 0).float()
    inv_mask = len_w < len_l
    ali_mask = len_w >= len_l
    # 10-bin Expected Calibration Error (ECE)
    ece = torch.tensor(0.0, device=r_w.device)
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        in_bin = (probs >= lo) & (probs < hi if b < 9 else probs <= hi)
        if in_bin.any():
            ece += in_bin.float().mean() * (correct[in_bin].mean() - probs[in_bin].mean()).abs()
    metrics = {
        "acc_all": float(correct.mean()),
        "acc_len_aligned": float(correct[ali_mask].mean()) if ali_mask.any() else float("nan"),
        "acc_len_inverted": float(correct[inv_mask].mean()) if inv_mask.any() else float("nan"),
        "ece": float(ece),
        "mean_abs_r": float(0.5 * (r_w.abs().mean() + r_l.abs().mean())),
    }
    return loss, metrics

def bon_kl_distance(n: int) -> float:
    """Exact sqrt(D_KL) of Best-of-N under continuous score distribution."""
    return math.sqrt(max(0.0, math.log(n) - (n - 1.0) / n))`,
      resources: [
        { ref: 'pku_hw2', note: 'Cross-check your EOS-index pooling and prompt-grouped train/val splitting against PKU HW2 Part 1.' },
        { ref: 'repo_openrlhf', note: 'Inspect OpenRLHF’s reward model head initialization and centering regularizer in production multi-GPU training.' }
      ]
    },
    stage5: {
      protocol: [
        'Train `ckpt_rm` for 1 single epoch on preference pairs starting from `ckpt_sft` (multi-epoch RM training rapidly memorizes surface phrasing and destroys calibration—notice how Ouyang et al. and Gao et al. strictly warn against $>1$ RM epoch!). Run two variants: (1) `Standard BT RM` on raw preference pairs and (2) `Length-Debiased BT RM` (using length-balanced subsampling or subtracting $\\lambda_{\\mathrm{len}}(|y_w|-|y_l|)$ during margin audit). Then draw $N_{\\max}=32$ independent rollouts per held-out prompt from `ckpt_sft` using `serving_engine_v1` at $T=0.8$, score every rollout with both `ckpt_rm` and an independent Gold verifier (e.g., exact math/code correctness or a significantly stronger frozen judge), and evaluate Best-of-$N$ for $N \\in \\{1, 2, 4, 8, 16, 32\\}$.',
        'Track four critical diagnostic curves: (a) **Train vs. Val Pair Accuracy & ECE** across steps (healthy Val Acc climbs to 68–76% and ECE stays $<0.05$; Val Loss turning upward mid-epoch while Train Acc hits 95% signals severe overfitting); (b) **`acc_len_aligned` vs. `acc_len_inverted`** (a gap $>20$ percentage points exposes blatant length hacking); (c) **Proxy RM vs. Gold Score against $d = \\sqrt{\\log N - (N-1)/N}$** (healthy Goodhart signature: Proxy climbs linearly across all $N=1\\dots 32$ while Gold peaks around $N=8\\text{–}16$ and bends downward at $N=32$); and (d) **Selected Response Length vs. $N$** (immediately reveals whether BoN is genuinely selecting smarter answers or merely picking the longest completion in the pool).'
      ],
      resources: [
        { ref: 'lilian_reward_hack', note: 'Compare your empirical Best-of-$N$ proxy-vs-gold curves against the canonical Gao et al. overoptimization regime.' },
        { ref: 'mit_1805', note: 'Compute paired bootstrap CIs across held-out prompts at each $N$ so the inverted-U peak is statistically distinguishable from noise.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2 will immediately flag two devastating confounds in reward-modeling experiments. The first is **Prompt Leakage Across Train/Val Splits**: many public preference datasets pair the same prompt against 3–6 model responses, creating multiple pairwise rows per prompt; random row-level splitting leaks prompt topics and reference answers into validation, inflating RM pair accuracy by +8–15% while masking terrible OOD generalization under Best-of-$N$. The second is **Shared-Bias Gold Judges**: if your "Gold" evaluator is an LLM judge that shares the exact same verbosity or markdown preference as your proxy RM, Goodhart’s Law vanishes artificially—both proxy and judge climb together as responses balloon to 600 words!',
        'Defend against both attacks by (1) asserting `len(set(train_prompts) & set(val_prompts)) == 0` in your data loader log, (2) reporting `acc_len_aligned` and `acc_len_inverted` side-by-side in every RM table, and (3) validating your Goodhart curve on at least one **deterministic, length-invariant Gold verifier** (such as mathematical equivalence or code unit-test pass rate) where verbosity cannot buy fake credit.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Verify strict prompt-level split hygiene and non-overlapping judge criteria in your experimental audit.' },
        { ref: 'lilian_reward_hack', note: 'Reference documented verbosity and sycophancy failure cases when constructing adversarial RM probe pairs.' }
      ]
    },
    stage7: {
      blueprint: [
        'Execute a 1-day uncertainty-regularized RM prototype inside `lmse-lab/experiments/w12_rm_ensemble_bon.py`: attach 3 independent `DoRALinear` ($r=8$) + `rm_head` adapters onto the same frozen `ckpt_sft` backbone, trained on 3 bootstrapped 80% resamples of the preference dataset (keeping total extra VRAM under 150 MB!). On your cached pool of $N=32$ rollouts per held-out prompt, compute the pessimistic UCB reward $r_{\\mathrm{pess}}(x, y) = \\mu_r(x, y) - \\lambda \\sigma_r(x, y)$ across $\\lambda \\in \\{0.0, 0.5, 1.0, 2.0\\}$.',
        'Falsify two concrete predictions: (1) check whether ensemble disagreement $\\sigma_r(x, y)$ increases monotonically with $N$ on the top-1 proxy-selected outputs (confirming OOD extrapolation into proxy blind spots), and (2) test whether pessimistic selection ($\\lambda = 1.0$) delays the Goodhart downturn at $N=16\\text{–}32$ and raises peak Gold accuracy over the single RM baseline ($\\lambda = 0.0$). If $\\sigma_r$ stays flat across $N$, diagnose insufficient ensemble diversity (shared frozen backbone) and document that negative finding explicitly.'
      ],
      resources: [
        { ref: 'lilian_reward_hack', note: 'Review pessimistic reward ensembles ($\\mu - \\lambda \\sigma$) as a theoretical mitigation for proxy overoptimization.' },
        { ref: 'cs224n_proposal', note: 'Pre-register the ensemble diversity check and peak-Gold-at-$N=32$ criterion before running the sweep.' }
      ]
    }
  },

  24: {
    stage1: {
      commentary: [
        'Classic RLHF with PPO is operationally brutal: it requires holding four separate multi-billion-parameter networks (Policy, Reference, Reward Model, Value Critic), sampling live autoregressive rollouts, and stabilizing noisy policy gradients against a learned proxy reward. **Direct Preference Optimization (DPO, Rafailov et al., 2023)** offered a startlingly elegant mathematical shortcut: because the KL-constrained RLHF objective admits an exact closed-form optimal policy relating reward $r(x, y)$ to the log-ratio $\\beta \\log(\\pi^*/\\pi_{\\mathrm{ref}})$ plus an intractable partition term $\\beta \\log Z(x)$, substituting that relation into the Bradley-Terry likelihood cancels $Z(x)$ *identically*, collapsing two-stage RM + PPO into a single offline binary cross-entropy loss directly on preference pairs.',
        'Yet offline simplicity conceals two deep pathologies that break DPO in practice—especially on reasoning, coding, and math. The first is **Likelihood Displacement** (Razin et al., 2024; Pal et al., 2024): because DPO depends *only* on the relative difference $\\log \\pi_\\theta(y_w|x) - \\log \\pi_\\theta(y_l|x)$ and softmax probabilities sum to 1 across the entire vocabulary, pushing down $\\log \\pi_\\theta(y_l|x)$ routinely drags $\\log \\pi_\\theta(y_w|x)$ *downward simultaneously* whenever $y_w$ and $y_l$ share syntactic prefixes or unembedding directions! As a result, `dpo_loss` plunges smoothly toward zero and `reward_margin` looks glorious while the model becomes $10\\text{–}100\\times$ *less likely* to output the gold answer—dumping probability mass onto weird off-manifold tokens.',
        'The second failure mode is **Off-Policy Extrapolation & Length-Margin Coupling**: standard DPO sums log-probabilities over response length, implicitly tying implicit reward magnitude to sequence length, and receives zero corrective feedback on newly hallucinated completions outside the static offline dataset. **SimPO (Meng et al., 2024)** eliminates the reference model $\\pi_{\\mathrm{ref}}$ entirely by optimizing length-normalized average log-probability $\\frac{\\beta}{|y|} \\log \\pi_\\theta(y|x)$ with an explicit target margin $\\gamma$, aligning training directly with generation-time length normalization—at the cost of removing $\\pi_{\\mathrm{ref}}$’s KL anchor, which risks unbounded drift if $\\beta, \\gamma$, or LR are miscalibrated.'
      ],
      resources: [
        { ref: 'pku_pdf_align', note: 'Study the closed-form Lagrangian derivation of $\\pi^*(y|x)$ and exact $Z(x)$ cancellation in DPO.' },
        { ref: 'cs336_vid_align', note: 'Review offline DPO vs. online RLHF distribution shift and why preference-margin growth can mask capability regression.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Trace the exact **partition function cancellation** step-by-step. Maximizing $\\mathbb{E}_{y \\sim \\pi}[r(x,y)] - \\beta D_{\\mathrm{KL}}(\\pi(\\cdot|x) \\| \\pi_{\\mathrm{ref}}(\\cdot|x))$ is equivalent to minimizing $D_{\\mathrm{KL}}\\big(\\pi(\\cdot|x) \\,\\|\\, \\frac{1}{Z(x)}\\pi_{\\mathrm{ref}}(\\cdot|x)\\exp(r(x,\\cdot)/\\beta)\\big)$, whose unique minimizer is $\\pi^*(y|x) = \\frac{1}{Z(x)}\\pi_{\\mathrm{ref}}(y|x)\\exp(r(x,y)/\\beta)$ with $Z(x) = \\sum_{y\'} \\pi_{\\mathrm{ref}}(y\'|x)\\exp(r(x,y\')/\\beta)$. Solving for $r(x,y) = \\beta \\log \\frac{\\pi^*(y|x)}{\\pi_{\\mathrm{ref}}(y|x)} + \\beta \\log Z(x)$ and forming the Bradley-Terry difference $r(x, y_w) - r(x, y_l)$ cancels $\\beta \\log Z(x)$ **if and only if** both $y_w$ and $y_l$ condition on the *exact same prompt* $x$ and evaluate log-probabilities strictly over response tokens (prompt log-probs cancel identically too, provided the prompt mask is identical!).',
        'Now dissect the **DPO gradient** to expose **Likelihood Displacement** algebraically: letting implicit reward $\\hat{r}_\\theta(x, y) = \\beta \\log \\frac{\\pi_\\theta(y|x)}{\\pi_{\\mathrm{ref}}(y|x)}$, we have $\\nabla_\\theta \\mathcal{L}_{\\mathrm{DPO}} = -\\beta \\,\\sigma(\\hat{r}_l - \\hat{r}_w)\\big[\\nabla_\\theta \\log \\pi_\\theta(y_w|x) - \\nabla_\\theta \\log \\pi_\\theta(y_l|x)\\big]$. Notice the adaptive weight $\\sigma(\\hat{r}_l - \\hat{r}_w) \\in (0,1)$—it focuses updates on pairs where the model currently mis-ranks $y_l$ above $y_w$. Now take the inner product of the negative gradient update $-\\eta \\nabla_\\theta \\mathcal{L}_{\\mathrm{DPO}}$ with $\\nabla_\\theta \\log \\pi_\\theta(y_w|x)$: first-order change in chosen log-likelihood is $\\Delta \\log \\pi_\\theta(y_w) \\propto \\|\\mathbf{g}_w\\|^2 - \\langle \\mathbf{g}_w, \\mathbf{g}_l \\rangle$, where $\\mathbf{g}_w = \\nabla \\log \\pi(y_w), \\mathbf{g}_l = \\nabla \\log \\pi(y_l)$. Whenever $y_w$ and $y_l$ share many prefix/reasoning tokens (so $\\cos(\\mathbf{g}_w, \\mathbf{g}_l)$ is large and positive) AND $\\|\\mathbf{g}_l\\| > \\|\\mathbf{g}_w\\|$ (common when $y_l$ is longer or lower-probability), $\\langle \\mathbf{g}_w, \\mathbf{g}_l \\rangle > \\|\\mathbf{g}_w\\|^2$, forcing $\\Delta \\log \\pi_\\theta(y_w) < 0$! Adding an explicit NLL anchor $+\\lambda_{\\mathrm{nll}} (-\\frac{1}{|y_w|}\\log \\pi_\\theta(y_w|x))$ tilts the update back toward positive $\\Delta \\log \\pi_\\theta(y_w)$.',
        'Compare this with **SimPO**: $\\mathcal{L}_{\\mathrm{SimPO}}(\\theta) = -\\mathbb{E}\\big[\\log \\sigma\\big(\\frac{\\beta}{|y_w|}\\log \\pi_\\theta(y_w|x) - \\frac{\\beta}{|y_l|}\\log \\pi_\\theta(y_l|x) - \\gamma\\big)\\big]$. Dividing by $|y_w|$ and $|y_l|$ removes DPO’s implicit length-sum scaling (so a 300-token rejected answer no longer swamps a 40-token chosen answer in raw gradient norm), saving 50% of static model VRAM by dropping $\\pi_{\\mathrm{ref}}$ altogether. However, without $\\pi_{\\mathrm{ref}}$ inside the sigmoid, SimPO requires a much larger $\\beta \\in [2.0, 2.5]$ (because average per-token log-prob differences are $\\sim 50\\times$ smaller than sequence-summed differences!) and careful tuning of the target margin $\\gamma \\in [0.3, 1.5]$; pushing $\\gamma$ too high collapses token entropy and triggers repetitive boilerplate.'
      ],
      resources: [
        { ref: 'pku_hw2', note: 'Study PKU HW2 Part 2 for the exact DPO step-0 $\\ln 2$ identity check and response-masked log-probability aggregation.' },
        { ref: 'cs336_s5', note: 'Cross-check DPO vs. SimPO scaling conventions ($\\beta_{\\mathrm{DPO}} \\approx 0.1$ vs $\\beta_{\\mathrm{SimPO}} \\approx 2.0$) and length-normalization behavior.' },
        { ref: 'pku_pdf_align', note: 'Verify the exact gradient weight $\\sigma(\\hat{r}_l - \\hat{r}_w)$ and how offline DPO differs from online KL-constrained RL.' }
      ]
    },
    stage3: {
      synthesis: [
        '**Rafailov et al. (2023, DPO)** sparked a massive shift in open-source post-training by proving that RLHF’s optimal policy could be targeted directly without fitting an explicit RM or running fragile PPO loops, immediately powering Zephyr, Llama-3-Instruct (partially), and thousands of community fine-tunes. **Meng, Xia, & Chen (2024, SimPO)** subsequently diagnosed a key train–inference mismatch in DPO—sequence-summed log-ratios reward length while beam/greedy decoding selects by average log-likelihood—and showed that reference-free, length-normalized margin optimization cut VRAM in half while beating DPO on AlpacaEval 2 and Arena-Hard.',
        'Yet 2024–2025 theoretical and empirical post-mortems (Razin et al. on *Unintentional Unalignment*, Xu et al. on *Is DPO Superior to PPO for LLM Alignment?*, and DeepSeek/Qwen post-training reports) sharply delineated offline DPO’s ceiling. Because finite offline preference datasets leave out-of-distribution completions unconstrained, DPO/SimPO cannot discover genuinely novel reasoning strategies or suppress newly emerging failure modes that only appear after $\\pi_\\theta$ shifts—explaining why modern frontier stacks either use **Iterative On-Policy DPO** (re-sampling fresh responses from $\\pi_\\theta$ every round) or replace offline DPO entirely with **Online RLVR / GRPO (Sessions 25–26)** for math, code, and agents, keeping DPO/SimPO mainly for final stylistic alignment.'
      ],
      paperGuides: {
        dpo: 'Read Section 4 (Derivation Equations 4–7 and the gradient interpretation in Equation 8), Section 5 (Theoretical analysis of reward-class equivalence), and Appendix A.1–A.3; scrutinize what hidden assumption in Theorem 1 (full support over all responses $y$) breaks down in finite offline datasets, enabling Likelihood Displacement.',
        simpo: 'Read Section 2–3 (Train–inference discrepancy of DPO, SimPO objective Equation 6, and Table 1 comparing reference-free vs. reference-based objectives) and Section 5.2 (Ablations on length normalization and target margin $\\gamma$); scrutinize how SimPO performs on verifiable math/coding accuracy (GSM8K/MATH) vs. style-sensitive LLM-judge leaderboards (AlpacaEval 2).'
      },
      resources: [
        { ref: 'repo_trl', note: 'Inspect TRL’s `DPOTrainer` (including `cpo`/`simpo` loss modes, `rpo_alpha` NLL anchoring, and precomputed reference logprobs).' },
        { ref: 'repo_openrlhf', note: 'Examine how OpenRLHF caches $\\log \\pi_{\\mathrm{ref}}(y|x)$ once before training to avoid holding $\\pi_{\\mathrm{ref}}$ in GPU memory during DPO.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/posttrain/dpo.py`, the single most important memory optimization is **precomputing or offloading reference log-probabilities**: since $\\pi_{\\mathrm{ref}}$ (`ckpt_sft`) is strictly frozen throughout offline DPO, you can either run one `torch.no_grad()` pass over the static preference dataset before epoch 1 to cache exact FP32 scalars `(ref_chosen_logp, ref_rejected_logp)` (freeing 100% of $\\pi_{\\mathrm{ref}}$ GPU VRAM during training!) or swap LoRA adapters off (`disable_adapter()`) on the same shared base weights. Regardless of layout, compute `response_logps` using `F.log_softmax(logits.float(), dim=-1)` (or `-F.cross_entropy(..., reduction="none")`) strictly over shifted assistant-response tokens (`labels_mask[:, 1:]`), returning **both** sequence sums (for DPO) and length-normalized means (for SimPO and NLL anchoring).',
        'Instrument every single optimizer step with **Likelihood Displacement Telemetry**—never log `dpo_loss` and `margin` alone! Specifically log `chosen_logp_mean`, `rejected_logp_mean`, `delta_chosen = (pol_w - ref_w).mean()`, `delta_rejected = (pol_l - ref_l).mean()`, and the fraction of batch examples exhibiting active displacement (`(pol_w < ref_w).float().mean()`). Seeing `delta_chosen < 0` while `margin > 0` and `loss < 0.3` is your smoking-gun visual proof of Likelihood Displacement in live training.',
        'Before running the sweep, enforce three exact unit invariants: (1) **Step-0 $\\ln 2$ identity**: when $\\pi_\\theta \\equiv \\pi_{\\mathrm{ref}}$, `dpo_loss` must equal `math.log(2) == 0.693147...` within `1e-5` and `margin == 0.0` (catching any hidden dropout mismatch—always set `model.eval()` or `dropout=0.0` in DPO!); (2) **Mask boundary parity**: verify prompt tokens carry exact `0` mask weight while the assistant’s final `EOS` token carries `1`; (3) **Pair-swap symmetry**: swapping `chosen` and `rejected` tensors negates `margin` identically.'
      ],
      fullSnippet: `import math
import torch
import torch.nn.functional as F

def masked_response_logps(logits: torch.Tensor, input_ids: torch.Tensor,
                          resp_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_logp, avg_logp) strictly over shifted assistant response tokens."""
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    mask = resp_mask[:, 1:].float()
    tok_logp = -F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_targets.reshape(-1),
        reduction="none",
    ).view_as(shift_targets)
    sum_logp = (tok_logp * mask).sum(dim=-1)
    lengths = mask.sum(dim=-1).clamp_min(1.0)
    return sum_logp, sum_logp / lengths

def dpo_and_simpo_loss(
    pol_w_sum: torch.Tensor, pol_l_sum: torch.Tensor,
    pol_w_avg: torch.Tensor, pol_l_avg: torch.Tensor,
    ref_w_sum: torch.Tensor, ref_l_sum: torch.Tensor,
    mode: str = "dpo", beta: float = 0.1, gamma: float = 0.5, nll_alpha: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    if mode == "dpo":
        logratio_w = pol_w_sum - ref_w_sum
        logratio_l = pol_l_sum - ref_l_sum
        margin = beta * (logratio_w - logratio_l)
    elif mode == "simpo":
        # Reference-free length-normalized margin objective (typically beta ~ 2.0)
        margin = beta * (pol_w_avg - pol_l_avg) - gamma
    else:
        raise ValueError(f"Unknown mode: {mode}")

    pref_loss = -F.logsigmoid(margin).mean()
    # Optional NLL anchor on chosen responses to arrest Likelihood Displacement
    nll_anchor = (-pol_w_avg).mean()
    loss = pref_loss + nll_alpha * nll_anchor

    with torch.no_grad():
        delta_w = (pol_w_sum - ref_w_sum).mean()
        delta_l = (pol_l_sum - ref_l_sum).mean()
        disp_rate = (pol_w_sum < ref_w_sum).float().mean()
        metrics = {
            "loss": float(loss), "pref_loss": float(pref_loss),
            "margin": float(margin.mean()), "win_acc": float((margin > 0).float().mean()),
            "chosen_logp": float(pol_w_sum.mean()), "rejected_logp": float(pol_l_sum.mean()),
            "delta_chosen_vs_ref": float(delta_w), "delta_rejected_vs_ref": float(delta_l),
            "displacement_frac": float(disp_rate),
        }
    return loss, metrics`,
      resources: [
        { ref: 'pku_hw2', note: 'Verify your `dpo_and_simpo_loss` against PKU HW2’s step-0 $\\ln 2$ and dropout-free reference parity checks.' },
        { ref: 'repo_trl', note: 'Compare `nll_alpha` anchoring against TRL’s `rpo_alpha` (Iterative Reasoning Preference Optimization) implementation.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a 5-arm controlled comparison initialized identically from `ckpt_sft` (1 epoch, low LR $5 \\times 10^{-7}$ to $5 \\times 10^{-6}$ for Full-FT or $5 \\times 10^{-5}$ for LoRA, `dropout=0.0`, global batch size 64 pairs): (1) `DPO (beta=0.05)`, (2) `DPO (beta=0.1)`, (3) `DPO (beta=0.5)`, (4) `DPO (beta=0.1) + NLL Anchor (alpha=0.1)`, and (5) `SimPO (beta=2.0, gamma=0.5)`. Include an explicit slice of **shared-prefix math/reasoning preference pairs** (where $y_w$ and $y_l$ agree on the first 50% of steps before diverging) so Likelihood Displacement is stressed directly.',
        'Monitor the exact diagnostic trajectories: (a) **Step-0 sanity**: `pref_loss == 0.6931` for DPO; (b) **Displacement curve (`delta_chosen_vs_ref` & `displacement_frac`)**: in vanilla DPO ($\\beta=0.05\\text{–}0.1$), watch `delta_chosen_vs_ref` turn negative (e.g., $-2$ to $-15$ nats) and `displacement_frac > 0.70` even as `win_acc` climbs past 85%! Under `DPO + NLL Anchor`, `delta_chosen_vs_ref` stays near $\\ge 0$ while `delta_rejected_vs_ref` drops cleanly; (c) **Held-out Factual/Math Exact-Match vs. Blinded Style Preference** (with A/B position swapping!) and **Mean Generated Length**: catch the classic DPO alignment tax where preference win-rate rises +10% while verifiable math exact-match *falls* due to Likelihood Displacement. Freeze the highest-integrity checkpoint as **`ckpt_dpo`**.'
      ],
      resources: [
        { ref: 'cs336_s5', note: 'Use the blinded A/B evaluation harness and paired math/instruction benchmark slices to separate style from correctness.' },
        { ref: 'pku_hw2', note: 'Follow PKU HW2 Part 2’s order-swapped 3-way evaluation protocol (`Base` vs `SFT` vs `DPO`).' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2 destroys weak DPO/SimPO papers on two recurring experimental flaws. First, **Position-Biased & Verbosity-Biased Evaluation**: evaluating `{SFT, DPO, SimPO}` with a single unswapped `(A=SFT, B=DPO)` LLM-judge prompt suffers notorious 10–25% first-position bias AND rewards SimPO/DPO length inflation without checking factual truth. Second, **Reporting Only Preference Win-Rate While Hiding Alignment Tax**: dozens of offline preference papers tout +12% AlpacaEval win-rates while omitting that `chosen_logp` collapsed by 20 nats and GSM8K/HumanEval accuracy dropped by 6 points!',
        'Pre-empt both critiques rigorously: (1) evaluate every A/B comparison in **both orders** `(A, B)` and `(B, A)`, marking inconsistent flips as ties (`order_consistency_rate` reported explicitly); (2) report **Factual/Verifiable Correctness** in a separate column from **Length-Controlled Style Preference**; and (3) include the exact `chosen_logp` and `rejected_logp` training trajectories alongside `dpo_loss` so the reader can verify directly whether your fix cured Likelihood Displacement.'
      ],
      resources: [
        { ref: 'mit_1805', note: 'Compute 95% paired bootstrap CIs on order-swapped win-minus-loss rates to verify real gains above judge noise.' },
        { ref: 'cs224n_milestone', note: 'Audit decoding temperature, max tokens, and system prompt parity across Base, SFT, DPO, and SimPO.' }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day **2-Round Iterative On-Policy DPO** prototype in `lmse-lab/experiments/w12_iterative_dpo.py` directly addressing offline DPO’s distribution-shift gap: take `ckpt_dpo_r1` (trained on half your offline preference budget), use your Week 10 `serving_engine_v1` to generate $N=4$ fresh on-policy completions per training prompt, score them with your Session 23 `ckpt_rm` (or deterministic math verifier) to form fresh on-policy `(y_w, y_l)` pairs, and run Round-2 DPO (re-anchoring $\\pi_{\\mathrm{ref}} \\leftarrow \\text{ckpt\\_dpo\\_r1}$).',
        'Compare `2-Round Iterative On-Policy DPO` against `1-Round Offline DPO` at **matched total preference queries and gradient steps**. Measure both `displacement_frac` and held-out verifiable correctness: falsify whether moving from off-policy static pairs to on-policy model-generated pairs reduces Likelihood Displacement (`delta_chosen_vs_ref`) and shrinks the gap between implicit reward margin and true held-out accuracy.'
      ],
      resources: [
        { ref: 'repo_openrlhf', note: 'Inspect OpenRLHF’s iterative DPO rollout-and-retrain script for clean reference-policy re-anchoring between rounds.' },
        { ref: 'cs224n_proposal', note: 'Pre-register the total-query-matched comparison between 1-round offline DPO and 2-round on-policy DPO.' }
      ]
    }
  },

  25: {
    stage1: {
      commentary: [
        'Offline methods like SFT and DPO can only imitate or re-rank responses that already exist in a static dataset; they never allow the policy to *explore* novel reasoning paths, encounter its own mistakes live, and reinforce serendipitous breakthroughs. **Online Reinforcement Learning** closes that loop by sampling trajectories directly from $\\pi_\\theta$, scoring them against a reward model or verifier, and updating $\\pi_\\theta$ via policy gradients. Yet naive online REINFORCE fails catastrophically on LLMs because single-trajectory outcome rewards have enormous gradient variance across diverse prompts of wildly varying difficulty.',
        'For years, **Proximal Policy Optimization (PPO, Schulman et al., 2017)** was the canonical fix: PPO stabilizes updates with clipped importance ratios and slashes variance by subtracting a learned state-value baseline $V_\\psi(s_t)$ trained via Generalized Advantage Estimation (GAE). In modern LLMs, however, PPO’s Value Critic becomes a severe systems and algorithmic bottleneck. Because $V_\\psi$ must be nearly as large as the policy itself to evaluate partial reasoning prefixes, PPO doubles trainable parameters and optimizer VRAM—and worse, when only a single sparse binary reward arrives at the final EOS token of a 1,000-token reasoning chain, an uncalibrated critic generates noisy token-level TD errors that destabilize early policy updates.',
        '**Group Relative Policy Optimization (GRPO, Shao et al., 2024 / DeepSeekMath)** cuts this Gordian knot with radical simplicity: eliminate the Value Critic $V_\\psi$ completely! Instead of training a neural network to predict expected prompt reward, sample a group of $G$ parallel completions $\\{y_1, \\dots, y_G\\} \\sim \\pi_{\\theta_{\\mathrm{old}}}(\\cdot \\mid x)$ for the *same* prompt (sharing the exact prompt KV-cache prefix inside our Week 10 `serving_engine_v1`!), and use the empirical group mean and standard deviation as an on-the-fly, zero-parameter baseline. Combined with Schulman’s strictly non-negative **$k_3$ KL estimator**, GRPO slashes RL VRAM by 30–40% and unlocks large-scale reasoning RL—while introducing subtle group-variance and rollout–train logprob-parity subtleties that every RL researcher must master.'
      ],
      resources: [
        { ref: 'cs336_vid_align', note: 'Watch the Policy Gradients, PPO, and GRPO lecture segment to trace variance reduction from REINFORCE to critic-free group baselines.' },
        { ref: 'deepseek_r1', note: 'Read Section 2.2 (RL Algorithm: GRPO) to see how DeepSeek scales critic-free group rollouts without a value model.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Examine every symbol of the **GRPO objective**: $\\mathcal{J}_{\\mathrm{GRPO}}(\\theta) = \\mathbb{E}_{x, \\{y_i\\} \\sim \\pi_{\\mathrm{old}}}\\!\\left[\\frac{1}{G}\\sum_{i=1}^G \\frac{1}{|y_i|}\\sum_{t=1}^{|y_i|} \\left(\\min\\!\\big(\\rho_{i,t}\\hat{A}_i,\\; \\operatorname{clip}(\\rho_{i,t}, 1-\\epsilon, 1+\\epsilon)\\hat{A}_i\\big) - \\beta D_{\\mathrm{KL}}^{k_3}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})\\right)\\right]$. Here $\\rho_{i,t} = \\frac{\\pi_\\theta(y_{i,t} \\mid x, y_{i,<t})}{\\pi_{\\theta_{\\mathrm{old}}}(y_{i,t} \\mid x, y_{i,<t})} = \\exp(\\log \\pi_\\theta - \\log \\pi_{\\mathrm{old}})$ is the token-level importance sampling ratio enabling $\\mu \\ge 1$ inner gradient epochs per rollout batch without violating the trust region. The group-relative advantage $\\hat{A}_i = \\frac{r_i - \\operatorname{mean}(\\mathbf{r})}{\\operatorname{std}(\\mathbf{r}) + \\varepsilon}$ is broadcast uniformly across every token $t \\in \\{1, \\dots, |y_i|\\}$ of trajectory $i$. Notice the critical edge case: whenever all $G$ completions tie ($r_1 = \\dots = r_G$), $r_i - \\operatorname{mean}(\\mathbf{r}) = 0$ and $\\operatorname{std}(\\mathbf{r}) = 0$, so you MUST guard the denominator (returning exact `0.0` advantage, never `0/0 = NaN`) and track the **zero-std group fraction** as a primary training health metric.',
        'Now prove both properties of **Schulman’s $k_3$ KL estimator** placed directly inside the loss rather than folded into the reward: $D_{\\mathrm{KL}}^{k_3}(p \\| q) = \\frac{q(y_t)}{p(y_t)} - \\log \\frac{q(y_t)}{p(y_t)} - 1$, where $p = \\pi_\\theta$ and $q = \\pi_{\\mathrm{ref}}$ (note the exact sign: $\\log(q/p) = \\text{ref\\_logp} - \\text{logp}$!). First, **unbiasedness under $y_t \\sim p$**: $\\mathbb{E}_{y \\sim p}[q(y)/p(y)] = \\sum_y p(y) \\frac{q(y)}{p(y)} = \\sum_y q(y) = 1$, and $\\mathbb{E}_{y \\sim p}[-\\log(q(y)/p(y))] = \\mathbb{E}_p[\\log(p/q)] = D_{\\mathrm{KL}}(p \\| q)$, hence $\\mathbb{E}_p[k_3] = 1 + D_{\\mathrm{KL}}(p\\|q) - 1 = D_{\\mathrm{KL}}(p\\|q)$. Second, **strict pointwise non-negativity**: letting $u = q/p > 0$, concavity of $\\log$ gives $\\log u \\le u - 1$ for every $u > 0$, so $k_3 = u - \\log u - 1 \\ge 0$ at *every single token*! By contrast, the naive $k_1 = \\log(p/q)$ estimator goes negative on half of all sampled tokens and has far higher variance; even worse, differentiating naive $k_1$ directly inside a loss without stop-gradient tricks pushes $\\pi_\\theta$ *down* indiscriminately on every token. Note one subtle numerical hazard of $k_3$: when `ref_logp - logp` is large and positive (e.g. $+15$ on a rare token), `exp(ref_logp - logp)` can overflow FP16/BF16! Always compute $k_3$ in FP32 and clamp `log_ratio = (ref_logp - logp).clamp(-20.0, 20.0)`.',
        'Finally, understand the **Rollout–Train Precision Parity** invariant that silently breaks 80% of first-time RL systems. When rollouts are generated by a fast inference engine (`serving_engine_v1` with paged KV cache, continuous batching, or AWQ quantization) while policy gradients are computed by the training engine (`lmse/model/` in BF16/FSDP), tiny numerical discrepancies cause $\\log \\pi_{\\mathrm{train}} \\neq \\log \\pi_{\\mathrm{rollout}}$ even on inner epoch 1 (`mu = 1`), shifting $\\rho_{i,t}$ away from $1.0$ before a single optimizer step has occurred! Measuring `max(|train_logp - rollout_logp|)` and `clip_frac` on epoch 1 is mandatory: if `old_logp` is recomputed in training mode before the $\\mu$ inner updates (standard in `verl` when $\\mu=1$ vs. importance-corrected rollout logprobs when off-policy), you must explicitly track the mismatch between sampling policy $\\pi_{\\mathrm{infer}}$ and training policy $\\pi_{\\mathrm{train}}$.'
      ],
      resources: [
        { ref: 'cs336_s5', note: 'Follow Assignment 5’s GRPO derivation, group advantage formulas, and $k_3$ KL verification tasks.' },
        { ref: 'repo_verl', note: 'Inspect `verl/trainer/ppo/core_algos.py` for production GRPO advantage computation, `k3`/`low_var_kl` clamping, and rollout–train logprob diagnostics.' },
        { ref: 'pku_pdf_align', note: 'Review Policy Gradient variance reduction, baseline unbiasedness, and PPO clipped surrogate geometry.' }
      ]
    },
    stage3: {
      synthesis: [
        '**Schulman et al. (2017, PPO)** solved the decade-long instability of neural policy gradients by replacing expensive conjugate-gradient TRPO steps with a first-order clipped probability ratio $\\operatorname{clip}(\\rho_t, 1-\\epsilon, 1+\\epsilon)$ paired with GAE value critics. When InstructGPT ported PPO to LLMs in 2022, the four-model architecture (Actor, Critic, Reference, Reward) was treated as unavoidable—until **Shao et al. (2024, DeepSeekMath / GRPO)** demonstrated that in episodic, prompt-conditioned text generation where parallel rollouts share the exact same initial state $x$, empirical group normalization across $G$ samples replaces the entire Value Critic with zero loss in math reasoning performance and massive savings in GPU memory.',
        'Yet eliminating the critic opened an active 2025–2026 research frontier around **credit assignment and advantage variance**. In PPO, a well-trained critic assigns distinct token-level advantages $\\hat{A}_t$—crediting a brilliant intermediate algebraic step even if a late arithmetic slip ruins the final answer. GRPO broadcasts a single scalar $\\hat{A}_i$ uniformly to every token of a 2,000-token chain, creating high token-level credit-assignment noise and suffering two subtle biases (response-length bias and question-difficulty bias) that we will dissect and repair via Dr. GRPO and DAPO in Session 26. Meanwhile, **REINFORCE Leave-One-Out (RLOO, Ahmadian et al., 2024)** challenges GRPO’s division by $\\operatorname{std}(\\mathbf{r})$, arguing that an unbiased leave-one-out mean baseline avoids spiking gradients on 1-of-$G$ outlier prompts.'
      ],
      paperGuides: {
        ppo: 'Read Section 2–3 (TRPO trust region, Clipped Surrogate Objective Equation 7, and Figure 1 showing clipping behavior for $A>0$ vs $A<0$) and Section 5 (GAE Equation 11–12); scrutinize why PPO’s value loss $L^{VF}$ is easy in dense-reward MuJoCo environments yet struggles under sparse EOS-only LLM rewards.',
        grpo: 'Read Section 4.1 (Equations 3–6: Group Relative Policy Optimization, exact $k_3$ KL formulation, and Figure 4 comparing PPO vs. GRPO memory/architecture) and Section 4.1.2–4.1.3 (Outcome Supervision vs. Process Supervision GRPO); scrutinize the `1/|o_i|` factor inside Equation 3 and the `std(r)` denominator—both become the exact focus of Dr. GRPO’s critique in Session 26.'
      },
      resources: [
        { ref: 'repo_verl', note: 'Read verl’s HybridEngine architecture docs to see how production RL frameworks share GPU weights between rollout (vLLM/SGLang) and actor training (FSDP/Megatron).' },
        { ref: 'repo_openrlhf', note: 'Compare OpenRLHF’s PPO critic vs. GRPO/RLOO trainer implementations on identical verifiable prompt batches.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/posttrain/grpo.py`, connect your Week 10 **`serving_engine_v1`** (exploiting its Copy-on-Write paged KV prefix sharing so all $G$ rollouts for prompt $x$ prefill the prompt exactly *once*!) directly to your Week 2/11 `lmse/model/` actor for training updates. Each GRPO iteration executes four clean phases: (1) **Group Rollout** under `torch.no_grad()` generating $G$ responses per prompt and recording `rollout_logprobs` alongside token IDs and response masks; (2) **Scoring & Group Advantage** computing `adv_i = (r_i - mean) / (std + 1e-6)` strictly within each prompt’s $G$-group (with an explicit zero-mask whenever `std < 1e-6`); (3) **Frozen Reference Logprobs** computing `ref_logp` on the generated `(prompt + response)` sequences under `ckpt_sft` (or disabling the LoRA adapter in-place for zero extra VRAM!); and (4) **$\\mu$ Clipped Policy Updates** computing current `logp` and token entropy $H_t = -\\sum_v p_t(v)\\log p_t(v)$ on response tokens only, then backpropagating the clipped surrogate plus $\\beta k_3$ KL.',
        'Watch two subtle memory and numerical traps when writing `grpo_loss`. First, **never materialize a full `(B*G, T, V)` FP32 probability tensor** just to compute log-probs and entropy on long completions ($T = 1024, V = 151{,}936$ eats $>20$ GB in a single line!): compute per-token `logp` and `entropy` in chunked sequence slices (e.g., 256 tokens at a time) or via `torch.utils.checkpoint` around the LM head projection. Second, clamp `ref_logp - logp` inside $k_3$ and `logp - old_logp` inside `ratio = exp(logp - old_logp)` (e.g. `clamp(-20.0, 20.0)`) so a single numerical outlier never produces `inf * 0 = NaN` inside the masked sum.',
        'Lock in three strict unit invariants before launching the group-size sweep: (1) **Rollout–Train Logprob Parity**: on step 0 (`mu_iter = 0`, before any weight update), verify `max(|train_logp - rollout_logp|) < 2e-2` in BF16 (and `< 1e-4` in FP32), guaranteeing initial `ratio` clusters tightly around `1.0` with `clip_frac == 0.0`; (2) **Zero-std Guard**: pass an all-`1.0` or all-`0.0` reward group and assert `advantages.abs().max() == 0.0`, `loss.isfinite()`, and `grad_norm == 0.0` when `beta == 0`; (3) **Non-negative $k_3$ Invariant**: assert `k3_per_token.min() >= -1e-6` across 10,000 random logit draws.'
      ],
      fullSnippet: `import torch
import torch.nn.functional as F

def compute_group_advantages(rewards: torch.Tensor, group_size: int,
                             use_std: bool = True, eps: float = 1e-6) -> tuple[torch.Tensor, float]:
    """Compute within-prompt GRPO advantages; guard zero-variance groups cleanly."""
    grouped = rewards.float().view(-1, group_size)          # (P, G)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, unbiased=False, keepdim=True)
    zero_std = std < eps
    denom = torch.where(zero_std, torch.ones_like(std), std + eps) if use_std else torch.ones_like(std)
    adv = torch.where(zero_std, torch.zeros_like(grouped), (grouped - mean) / denom)
    return adv.reshape(-1), float(zero_std.float().mean().item())

def chunked_logp_and_entropy(logits: torch.Tensor, targets: torch.Tensor, chunk_size: int = 128):
    """Memory-safe FP32 token logp and Shannon entropy without (B, T, V) spikes."""
    B, T, V = logits.shape
    logp_out = torch.empty((B, T), device=logits.device, dtype=torch.float32)
    ent_out = torch.empty((B, T), device=logits.device, dtype=torch.float32)
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        l_chunk = logits[:, start:end, :].float()
        log_probs = F.log_softmax(l_chunk, dim=-1)
        probs = log_probs.exp()
        t_chunk = targets[:, start:end].unsqueeze(-1)
        logp_out[:, start:end] = log_probs.gather(-1, t_chunk).squeeze(-1)
        ent_out[:, start:end] = -(probs * log_probs).sum(dim=-1)
    return logp_out, ent_out

def grpo_step_loss(
    logp: torch.Tensor, old_logp: torch.Tensor, ref_logp: torch.Tensor,
    advantages: torch.Tensor, resp_mask: torch.Tensor, entropy: torch.Tensor,
    eps_clip: float = 0.2, beta: float = 0.01,
) -> tuple[torch.Tensor, dict]:
    mask = resp_mask.float()
    log_ratio = (logp - old_logp.detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.detach().unsqueeze(-1)                  # (B*G, 1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv
    # Schulman unbiased strictly non-negative k3 KL estimator
    ref_diff = (ref_logp.detach() - logp).clamp(-20.0, 20.0)
    k3 = torch.exp(ref_diff) - ref_diff - 1.0
    # Vanilla GRPO per-sequence normalization (to be contrasted with Dr. GRPO in S26!)
    seq_lens = mask.sum(dim=-1).clamp_min(1.0)
    per_seq_obj = ((torch.minimum(surr1, surr2) - beta * k3) * mask).sum(dim=-1) / seq_lens
    loss = -per_seq_obj.mean()
    with torch.no_grad():
        clipped = ((ratio - 1.0).abs() > eps_clip) & (mask > 0)
        metrics = {
            "loss": float(loss),
            "kl_k3": float((k3 * mask).sum() / mask.sum().clamp_min(1.0)),
            "entropy": float((entropy * mask).sum() / mask.sum().clamp_min(1.0)),
            "clip_frac": float(clipped.float().sum() / mask.sum().clamp_min(1.0)),
            "ratio_max": float(ratio[mask > 0].max()) if mask.any() else 1.0,
        }
    return loss, metrics`,
      resources: [
        { ref: 'repo_verl', note: 'Compare `grpo_step_loss` and `chunked_logp_and_entropy` with verl’s actor update kernel and entropy logging.' },
        { ref: 'repo_trl', note: 'Inspect TRL’s `GRPOTrainer` for rollout-batching and `old_logp` synchronization across multi-step inner updates.' }
      ]
    },
    stage5: {
      protocol: [
        'Run two matched ablation blocks on a verifiable arithmetic/reasoning task from `ckpt_sft` (using `serving_engine_v1` for group rollouts): (A) **Algorithm & Memory Comparison**: `PPO (Value Head + GAE)` vs. `GRPO (G=8)` vs. `RLOO (G=8)` measuring peak GPU VRAM, rollout-vs-update wall-clock breakdown, and validation accuracy at matched total rollout tokens; (B) **GRPO Hyperparameter Sweep**: group size $G \\in \\{2, 4, 8\\}$ (holding total rollouts per step $P \\times G$ constant!) and KL penalty $\\beta \\in \\{0.0, 0.01, 0.05\\}$.',
        'Track six live RL health curves every 10 steps: (1) **Mean Verifiable Reward & Held-out Accuracy**; (2) **Zero-Std Group Fraction** (`std == 0`—healthy sits in $20\\%\\text{–}55\\%$; $>80\\%$ means your task is too easy/hard for the model and gradients are starved!); (3) **Token Entropy $H_t$** (healthy decays gently from $\\sim 0.6 \\to 0.25$ nats; sudden cliff drop to $<0.05$ at $\\beta=0$ signals **entropy collapse** before exploration finishes); (4) **Non-negative $k_3$ KL** (healthy stays in $0.01\\text{–}0.15$ nats; exponential spike $>0.5$ warns of imminent policy divergence); (5) **PPO/GRPO Clip Fraction** (healthy $< 5\\%$ on $\\mu=1\\text{–}2$; $>25\\%$ means LR is too high or `rollout_logp` parity is broken!); and (6) **Mean Response Length** (watch for early length drift).'
      ],
      resources: [
        { ref: 'cs336_s5', note: 'Reference Stanford CS336 Assignment 5 GRPO telemetry targets (entropy, KL, clip fraction, and reward curves).' },
        { ref: 'pytorch_prof', note: 'Profile one full GRPO step to quantify the exact percentage of wall-clock time spent in `serving_engine_v1` rollout vs. actor backward.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2 catches two pervasive methodological flaws in PPO vs. GRPO papers. First, **Unmatched Rollout Token Budgets**: comparing `GRPO (G=8)` against `PPO (G=1)` per optimizer step gives GRPO $8\\times$ more environment samples per x-axis tick! Every online RL curve MUST plot held-out accuracy against **total generated rollout tokens (or total environment verifications)**, holding $P \\times G$ fixed when sweeping group size $G$. Second, **Silent Off-Policy Precision Drift**: if your rollout engine uses quantized INT4/FP8 weights or mismatched RoPE/attention precision relative to your BF16 training model without checking `|train_logp - rollout_logp|`, your `clip_frac` fires on epoch 1 due to numerical mismatch rather than real policy updates, causing mysterious training collapse that authors falsely blame on RL instability.',
        'Defend your benchmark by printing the step-0 `max(|train_logp - rollout_logp|)` parity audit in your run header, matching x-axes strictly by total generated tokens, and verifying PPO’s Value Critic was warmed up cleanly (e.g., 5–10 critic-only steps or initialized from `ckpt_rm`) so PPO is a genuinely competitive baseline rather than a sabotaged strawman.'
      ],
      resources: [
        { ref: 'repo_verl', note: 'Check verl’s rollout–actor logprob discrepancy warnings (`mismatch_kl`) as an industry standard for RL debugging.' },
        { ref: 'mit_1805', note: 'Run at least 2–3 RL seeds (or bootstrap over held-out tasks) because online RL exploration trajectories exhibit high run-to-run variance.' }
      ]
    },
    stage7: {
      blueprint: [
        'Run a 1-day focused falsification experiment inside `lmse-lab/experiments/w13_grpo_vs_rloo.py` probing GRPO’s **small-group $\\operatorname{std}(\\mathbf{r})$ spike instability**. Set $G = 4$ (holding total rollouts $P \\times G = 64$ fixed) and compare standard GRPO (`(r - mean) / (std + 1e-6)`) against **RLOO** (`r_i - mean_{j != i}(r_j)`, zero std division!) on a math/countdown benchmark containing a mix of easy ($p \\approx 0.9$), medium ($p \\approx 0.5$), and hard ($p \\approx 0.1$) prompts.',
        'Inspect the exact **per-prompt gradient norm stratified by number of successes $c \\in \\{1, 2, 3\\}$ out of $G=4$**: confirm mathematically and empirically that standard GRPO amplifies gradients on `c=1` and `c=3` prompts (where $\\operatorname{std} = 0.433$) relative to `c=2` ($\\operatorname{std} = 0.500$), and check whether removing std division via RLOO reduces gradient-norm spikes (`max_grad_norm`), lowers KL drift, and improves held-out accuracy—directly setting up Dr. GRPO’s full mathematical autopsy in Session 26.'
      ],
      resources: [
        { ref: 'cs336_s5', note: 'Use the CS336 verifiable arithmetic/Countdown prompt set for rapid multi-seed $G=4$ GRPO vs. RLOO falsification.' },
        { ref: 'cs224n_proposal', note: 'Pre-register the per-difficulty gradient-norm stratification diagnostic alongside final held-out accuracy.' }
      ]
    }
  }
});
