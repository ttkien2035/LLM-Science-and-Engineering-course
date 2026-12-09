'use strict';

SESSIONS.push(
  {
    id: 1,
    week: 1,
    pillar: 1,
    hours: 5,
    title: 'Information Theory of Language Modeling, Softmax Jacobian & Z-Loss',
    artifactIn: ['Raw multilingual text stream (EN/VI/Code)'],
    artifactOut: 'toy_ckpt + lmse/model/loss.py',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Next-token prediction optimizes calibrated probability distributions over exponentially large sequence spaces rather than point accuracy. Why does accuracy stop distinguishing models long before log-likelihood saturates, and why do unnormalized output logits drift toward numerical instability at scale?',
      failureOfPrior: 'Count-based n-gram models suffer exponential sparsity ($O(|V|^n)$ parameters) and zero-probability collapse on unseen prefixes, while naive cross-entropy implementations without log-sum-exp shifting or z-loss regularization allow logit norms $\\|z\\|_\\infty$ to diverge in BF16/FP16.'
    },
    deepTheory: {
      derivation: [
        'By the probability chain rule, any joint distribution over a token sequence $x_{1:T}$ factorizes identically without approximation as $p(x_{1:T}) = \\prod_{t=1}^T p(x_t \\mid x_{<t})$. Maximizing sequence log-likelihood under empirical data distribution $P$ minimizes cross-entropy $H(P, Q) = -\\mathbb{E}_{P}[\\log Q(x_t \\mid x_{<t})] = H(P) + D_{\\mathrm{KL}}(P \\| Q)$, where $H(P)$ is the irreducible entropy of language and $D_{\\mathrm{KL}} \\ge 0$ vanishes iff $Q = P$ everywhere on $\\operatorname{supp}(P)$.',
        'Given hidden state $h_t \\in \\mathbb{R}^d$ and output head $z_t = W_u h_t \\in \\mathbb{R}^{|V|}$, softmax probabilities $p_j = \\frac{e^{z_j - m}}{Z}$ (with $m = \\max_k z_k$ and $Z = \\sum_k e^{z_k - m}$) are invariant to uniform shifts $z \\mapsto z + c\\mathbf{1}$. Differentiating $\\ell_t = \\log Z - z_{y_t} + m$ gives the exact logit gradient $\\frac{\\partial \\ell_t}{\\partial z} = p - e_{y_t}$, and differentiating $p$ yields the rank-deficient symmetric Jacobian $J_p = \\operatorname{diag}(p) - pp^\\top$ whose nullspace is spanned by $\\mathbf{1}$.',
        'Because shifting all logits by $+c$ leaves $p$ and $\\partial \\ell / \\partial z$ invariant, optimizer noise and weight decay asymmetry can cause $\\log Z$ to drift toward very large positive or negative magnitudes in low precision. Adding PaLM/Chameleon-style auxiliary **z-loss** $\\mathcal{L}_z = \\alpha (\\log \\sum_k e^{z_k})^2$ (commonly $\\alpha = 10^{-4}$) breaks shift invariance gently, pinning $\\log Z \\approx 0$ without biasing the optimal relative logit differences.'
      ],
      equations: '$$\\mathcal{L}_{\\mathrm{CE}} = -\\frac{1}{N_{\\mathrm{valid}}} \\sum_{t=1}^T m_t \\left( z_{t, y_t} - \\log \\sum_{k=1}^{|V|} e^{z_{t,k}} \\right), \\qquad \\frac{\\partial \\mathcal{L}_{\\mathrm{CE}}}{\\partial z_t} = \\frac{m_t}{N_{\\mathrm{valid}}}(p_t - e_{y_t})$$\n$$J_{\\mathrm{softmax}}(z) = \\operatorname{diag}(p) - pp^\\top, \\qquad \\mathcal{L}_{\\mathrm{total}} = \\mathcal{L}_{\\mathrm{CE}} + \\alpha \\cdot \\frac{1}{N_{\\mathrm{valid}}} \\sum_{t=1}^T m_t \\left(\\log \\sum_k e^{z_{t,k}}\\right)^2$$',
      assumptions: [
        { assumption: 'Every valid target token $y_t$ is independent of future inputs $x_{>t}$ inside the model receptive field.', breaksWhen: 'Padding/masking bugs or off-by-one target alignment let position $t$ peek at $y_t$, driving loss near zero while destroying generative generalization.' },
        { assumption: 'Gradient reduction divides by total valid tokens $N_{\\mathrm{valid}}$ across all microbatches in an update step.', breaksWhen: 'Gradient accumulation averages microbatch means equally when sequence lengths or mask counts vary across microbatches, over-weighting shorter sequences.' },
        { assumption: 'Logit magnitudes remain within the dynamic range of the working dtype before $\\exp(\\cdot)$.', breaksWhen: 'Without max-subtraction or z-loss, BF16/FP16 logit drift overflows $\\exp(z)$ ($\\text{FP16 max} \\approx 65504$, $\\exp(11.1) > 65504$) causing NaN gradients.' }
      ],
      workedExample: 'Suppose $|V|=3$, logits $z = [2.0, 1.0, 0.0]$, and target $y=0$. Max-shift gives $z - 2 = [0, -1, -2]$, exponentials $[1, 0.3679, 0.1353]$, $Z = 1.5032$, so $p = [0.6652, 0.2447, 0.0900]$. Loss is $-\\ln(0.6652) = 0.4076$ nats. Logit gradient is $p - [1,0,0] = [-0.3348, 0.2447, 0.0900]$, which sums strictly to $0$. With unshifted $\\log\\sum e^z = 2 + \\ln(1.5032) = 2.4076$ and $\\alpha=10^{-4}$, z-loss adds $10^{-4}\\times (2.4076)^2 = 5.8\\times 10^{-4}$ while pulling $\\log Z$ toward zero.',
      checkQuestion: 'Show why the Hessian of cross-entropy loss with respect to logits equals $J_{\\mathrm{softmax}}(z) = \\operatorname{diag}(p) - pp^\\top$, prove it is positive semidefinite, and identify its exact zero eigenvalue eigenvector.',
      checkAnswer: 'Since $\\partial \\ell / \\partial z = p(z) - y$ and $y$ is constant in $z$, $\\nabla_z^2 \\ell = \\partial p / \\partial z = \\operatorname{diag}(p) - pp^\\top$. For any $v \\in \\mathbb{R}^{|V|}$, $v^\\top (\\operatorname{diag}(p) - pp^\\top) v = \\sum_j p_j v_j^2 - (\\sum_j p_j v_j)^2 = \\mathrm{Var}_{j \\sim p}(v_j) \\ge 0$, proving convexity in $z$. Equality holds iff $v_j$ is constant on $\\operatorname{supp}(p)$, so $v = \\mathbf{1}$ always spans the nullspace (when $p_j > 0 \\; \\forall j$).'
    },
    research: {
      papers: ['bengio', 'palm_zloss'],
      critiquePrompt: 'Bengio et al. (2003) solved n-gram sparsity via distributed embeddings, while Chowdhery et al. (2022) introduced z-loss for 540B-scale stability. Identify which assumptions in Bengio’s MLP language model break at long context and whether z-loss fixes logit explosion caused by weight growth vs. activation explosion.',
      sourceRefs: [
        { key: 'jurafsky', guide: 'Review chain-rule probability decomposition and perplexity invariance properties.' },
        { key: 'cs336_s1', guide: 'Implement numerically stable cross_entropy and verify against naive log(softmax) overflow cases.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/model/loss.py',
      spec: 'Implement `stable_cross_entropy_with_z_loss(logits, targets, mask, z_loss_coef=1e-4)` supporting arbitrary leading batch/seq dims `(B, T, V)`, FP32 accumulation even when inputs are BF16/FP16, and exact token-weighted reduction. Include a minimal single-file trainer script to produce `toy_ckpt` on a small multilingual byte/token corpus.',
      invariants: [
        'Shift invariance of CE: `CE(z + 1000.0, y) == CE(z, y)` within `1e-6` in FP32 and zero NaNs.',
        'Analytical vs FP64 finite-difference gradient check: `max(|grad_analytical - grad_fd|) < 1e-7`.',
        'Microbatch equivalence: sum-reduction divided by global `N_valid` matches single-batch loss across unequal-length microbatches.'
      ],
      snippet: `def stable_cross_entropy_with_z_loss(
    logits: torch.Tensor,  # (B, T, V)
    targets: torch.Tensor, # (B, T)
    mask: torch.Tensor,    # (B, T) bool/float
    z_loss_coef: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # Cast to fp32 for log-sum-exp stability; return ce_loss + z_loss, metrics`
    },
    experimentation: {
      hypothesis: 'Under BF16 training at elevated learning rates, adding z-loss ($\\alpha = 10^{-4}$) prevents $\\max|z|$ drift without degrading validation perplexity compared to pure cross-entropy.',
      baselines: ['Pure Cross-Entropy (FP32)', 'Pure Cross-Entropy (BF16)'],
      ablationMatrix: 'Vary $\\alpha \\in \\{0, 10^{-5}, 10^{-4}, 10^{-2}\\}$ on a 2-layer causal toy model (`toy_ckpt`) over 2,000 steps; log validation CE, $\\log Z$ variance, and $\\max_t \\|z_t\\|_\\infty$.',
      computeBudget: '1× CPU or single GPU (< 15 min); 3 random seeds.'
    },
    criticalEval: {
      checklist: [
        'Did you separate CE loss from total loss when reporting validation perplexity (never include z-loss inside PPL)?',
        'Did you verify that overly strong z-loss ($\\alpha=10^{-2}$) does not distort entropy on rare tokens?',
        'Did your finite-difference check run in FP64 with central difference $\\epsilon = 10^{-6}$?'
      ],
      deliverable: 'Gradient verification report + BF16 logit-norm stability plot + saved `toy_ckpt`.'
    },
    innovation: {
      openGap: 'Fixed global z-loss coefficients penalize $\\log^2 Z$ uniformly across all tokens regardless of predictive entropy or head norm.',
      microHypotheses: [
        'Test an asymmetric hinge z-loss $\\alpha \\max(0, |\\log Z| - \\tau)^2$ that applies zero penalty inside a safe numerical band $|\\log Z| \\le 5$.',
        'Compare z-loss against explicit output logit soft-capping $z_{\\mathrm{cap}} \\tanh(z / z_{\\mathrm{cap}})$ (Gemma-2 style) on calibration.'
      ],
      predictionPrompt: 'Predict before running: between hinge z-loss and $\\tanh$ soft-capping, which one preserves tail calibration for top-1 vs top-100 tokens better, and where could soft-capping clip true confidence?'
    }
  },
  {
    id: 2,
    week: 1,
    pillar: 1,
    hours: 5,
    title: 'Byte-Level BPE Compression, Merge Dynamics & Bits-per-Byte',
    artifactIn: ['Raw multilingual text stream (EN/VI/Code)'],
    artifactOut: 'bpe_tokenizer (lmse/tokenizer/bpe.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Tokenization defines the discrete coordinate system of a language model: too coarse explodes the embedding matrix and softmax cost ($O(|V|d)$); too fine stretches sequence length $L$, blowing up quadratic attention $O(L^2)$ and diluting semantic chunking.',
      failureOfPrior: 'Word-level vocabularies fail catastrophically on open-vocabulary morphology, code, and multilingual text via `<unk>` collapse; naive character-level models eliminate OOV but force attention to bridge 4–5× longer sequences.'
    },
    deepTheory: {
      derivation: [
        'Byte-Level BPE initializes the base alphabet with the 256 raw UTF-8 byte values $\\Sigma_0 = \\{0, \\dots, 255\\}$, guaranteeing zero `<unk>` tokens for any valid or malformed byte stream. At step $k$, BPE greedily merges the most frequent adjacent pair $(a, b) = \\arg\\max_{(u,v)} \\operatorname{count}(u,v)$ inside pre-tokenized boundaries (preventing merges across whitespace/punctuation categories unless permitted).',
        'Because non-overlapping replacement of $(a, b) \\to w_k$ reduces sequence length by the number of disjoint occurrences, a vocabulary of size $|V| = 256 + M$ trades embedding/unembedding table size $|V|\\cdot d$ (or $2|V|\\cdot d$ untied) and softmax compute against sequence compression ratio $R = \\frac{\\text{UTF-8 bytes}}{\\text{tokens}}$.',
        'Crucially, raw cross-entropy per token $\\mathcal{L}_{\\text{tok}}$ **cannot** compare two models with different tokenizers: coarser tokenizers pack more information per token and therefore yield *higher* per-token loss even when compressing better. The tokenizer-invariant metric is **Bits-per-Byte (BPB)**: $\\mathrm{BPB} = \\frac{\\sum_{t} \\mathcal{L}_{\\text{tok}, t}}{B_{\\text{raw}} \\cdot \\ln 2}$, which measures exact total cross-entropy normalized by raw UTF-8 byte length.'
      ],
      equations: '$$\\mathrm{BPB} = \\frac{N_{\\mathrm{tokens}}}{B_{\\mathrm{UTF8}}} \\cdot \\frac{\\mathcal{L}_{\\mathrm{tok}}}{\\ln 2} = \\frac{-\\sum_{t=1}^{N_{\\mathrm{tokens}}} \\ln p(x_t \\mid x_{<t})}{B_{\\mathrm{UTF8}} \\ln 2}$$\n$$\\text{Parameter cost (tied)} = |V| \\cdot d, \\qquad \\text{Softmax FLOPs/token} \\approx 2 |V| d$$',
      assumptions: [
        { assumption: 'Pre-tokenization regex splits text safely without distorting UTF-8 multi-byte boundaries or numbers.', breaksWhen: 'Merging arbitrary byte runs without digit/whitespace boundaries creates brittle multi-digit tokens (e.g., `123` vs `124`) that wreck arithmetic generalization, or leaves partial UTF-8 sequences that decode with replacement characters `U+FFFD`.' },
        { assumption: 'Frequency-based greedy merges maximize downstream LM compression efficiency.', breaksWhen: 'Domain mismatch between tokenizer training corpus (English-heavy) and target text (Vietnamese diacritics or Python indentation) causes 3–6× token inflation ("tokenization tax") and unequal compute per byte.' }
      ],
      workedExample: 'Compare two tokenizers on the same 1,000-byte Vietnamese + English paragraph. Tokenizer A (English-centric) yields $N_A = 450$ tokens with $\\mathcal{L}_A = 1.40$ nats/token: total $= 630$ nats, $\\mathrm{BPB}_A = 630 / (1000 \\ln 2) = 0.909$ bits/byte. Tokenizer B (balanced) yields $N_B = 280$ tokens with higher per-token loss $\\mathcal{L}_B = 1.95$ nats/token: total $= 546$ nats, $\\mathrm{BPB}_B = 546 / (1000 \\ln 2) = 0.788$ bits/byte — Tokenizer B is strictly superior despite having higher per-token loss!',
      checkQuestion: 'In the string `aaaa`, adjacent pair `(a, a)` appears 3 times if counted naively, yet merging `aa -> X` only yields `XX` (2 replacements, length reduction 2). Explain why a naive incremental pair counter drifts unless overlap corrections are handled carefully during BPE training.',
      checkAnswer: 'Naive sliding-window counting counts `(0,1)`, `(1,2)`, `(2,3)` = 3 pairs, whereas left-to-right greedy substitution consumes indices `(0,1)` and `(2,3)`, reducing length by 2 (`XX`). In general, a run of $k$ identical symbols contributes $k-1$ naive overlaps but only $\\lfloor k/2 \\rfloor$ disjoint merges. Fast BPE trainers (like HuggingFace/tiktoken/minbpe) update counts strictly around merged positions or pre-aggregate unique pre-token word counts with exact left-to-right rewrite rules.'
    },
    research: {
      papers: ['bpe', 'blt'],
      critiquePrompt: 'Sennrich et al. (2016) introduced subword BPE for NMT, while Pagnoni et al. (2024, Byte Latent Transformer) propose eliminating static tokenizers altogether via entropy-based dynamic byte patches. Evaluate where static BPE still dominates BLT in FLOPs-per-byte efficiency and where dynamic patching solves BPE’s fundamental inductive bias flaws.',
      sourceRefs: [
        { key: 'cs336', guide: 'Lecture 1: Tokenization — follow UTF-8 byte encoding, regex pre-tokenization, and special-token isolation.' },
        { key: 'cs336_s1', guide: 'Build byte-level BPE with priority-queue/pretoken optimization and benchmark encoding throughput.' },
        { key: 'pku_hw1', guide: 'Compare tie-breaking conventions and round-trip decode correctness on CJK/Vietnamese/emoji edge cases.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/tokenizer/bpe.py',
      spec: 'Implement `ByteBPETokenizer` with `train(texts, vocab_size, special_tokens)`, `encode(text, allowed_special)`, `decode(ids)`, and `save/load`. Use regex pre-tokenization (GPT-4 style splitting digits/whitespace/letters), incremental pair-index updates or pre-token frequency tables for speed, and deterministic lexicographic tie-breaking.',
      invariants: [
        'Lossless round-trip: `decode(encode(s)) == s` on arbitrary Unicode (Vietnamese diacritics, NFD vs NFC, emoji ZWJ sequences, whitespace runs, binary-like symbols).',
        'Special token isolation: `<|endoftext|>` is never merged across boundaries and always encodes to its exact single ID.',
        'Speed benchmark: trains a 16k vocab on a 10MB slice in < 30s in pure Python/regex.'
      ],
      snippet: `class ByteBPETokenizer:
    def train(self, corpus_iter, vocab_size: int, special_tokens: list[str]) -> None: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    def bits_per_byte(self, total_nll_nats: float, raw_utf8_bytes: int) -> float:
        return total_nll_nats / (raw_utf8_bytes * math.log(2.0))`
    },
    experimentation: {
      hypothesis: 'On a mixed EN + VI + Python corpus, increasing $|V|$ from 4k to 32k lowers BPB at fixed *training FLOPs* up to an inflection point where embedding/unembedding FLOPs outweigh sequence-length savings.',
      baselines: ['$|V|=4096$ BPE', '$|V|=16384$ BPE', '$|V|=32768$ BPE'],
      ablationMatrix: 'Train 3 small models (`toy_ckpt` architecture) matched on *total training FLOPs* (not steps!) across $|V| \\in \\{4\\text{k}, 16\\text{k}, 32\\text{k}\\}$; compare English BPB, Vietnamese BPB, and Python BPB.',
      computeBudget: '3 short runs × 10M tokens (~20 min on single GPU).'
    },
    criticalEval: {
      checklist: [
        'Did you adjust hidden width or step count so all 3 vocab sizes spend the exact same total FLOPs (including $2|V|d$ unembedding FLOPs)?',
        'Did you report BPB on held-out text normalized by the exact same raw UTF-8 byte count across all tokenizers?',
        'Did you check whether digit-merging hurts synthetic multi-digit arithmetic vs single-digit splitting?'
      ],
      deliverable: 'Tokenization tax table (tokens/byte across EN/VI/Code) + FLOP-matched BPB curve + `bpe_tokenizer` artifact.'
    },
    innovation: {
      openGap: 'Standard BPE merges strictly by raw corpus frequency, ignoring entropy reduction per added embedding parameter and creating asymmetric tokenization taxes across languages.',
      microHypotheses: [
        'Implement a vocabulary-balanced merge objective (up-weighting underrepresented language shards during pair counting) and measure VI/EN BPB parity without hurting EN BPB.',
        'Test SuperBPE-style curriculum (allowing cross-whitespace merges only in the final 20% of merges) and measure sequence-length reduction vs downstream arithmetic accuracy.'
      ],
      predictionPrompt: 'Before running: if cross-whitespace merges shrink sequence length by 15%, what happens to next-token prediction difficulty at phrase boundaries and to BPB?'
    }
  },
  {
    id: 3,
    week: 2,
    pillar: 1,
    hours: 5,
    title: 'Scaled Dot-Product Geometry, Entropy Collapse, QK-Norm & Pre-Norm Residuals',
    artifactIn: ['bpe_tokenizer', 'toy_ckpt'],
    artifactOut: 'SequenceMixer interface (lmse/model/attention.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Self-attention must route information across arbitrary token distances while keeping logit variance $O(1)$ and gradient magnitudes bounded through dozens of residual layers.',
      failureOfPrior: 'Post-Norm Transformers require fragile LR warmup because gradients attenuate or explode through LayerNorm at depth; unscaled or unbounded $QK^\\top$ dot products suffer attention entropy collapse where softmax saturates to one-hot spikes and kills attention gradients.'
    },
    deepTheory: {
      derivation: [
        'If query and key coordinates $q_r, k_r$ are independent with mean $0$ and variance $1$, then $q^\\top k = \\sum_{r=1}^{d_k} q_r k_r$ has mean $0$ and variance $d_k$. Dividing by $\\sqrt{d_k}$ restores unit variance prior to softmax, preventing extreme scores whose softmax Jacobian $J_p = \\operatorname{diag}(p) - pp^\\top$ vanishes toward $0$ as $p \\to e_{i^*}$.',
        'During long training or high learning rates, however, weight norm growth causes $\\|q\\|\\|k\\|$ to exceed the independence assumption, shrinking attention entropy $H(p_i) = -\\sum_j p_{ij} \\log p_{ij} \\to 0$ (entropy collapse). Applying **QK-Norm** ($\\tilde{q} = \\mathrm{RMSNorm}(q)$, $\\tilde{k} = \\mathrm{RMSNorm}(k)$) bounds $q^\\top k / \\sqrt{d_k}$ geometrically onto a sphere of fixed scale regardless of projection weight growth.',
        'In a Pre-Norm block $x_{\\ell+1} = x_\\ell + F_\\ell(\\mathrm{RMSNorm}(x_\\ell))$, the residual stream forms an identity highway: $\\frac{\\partial x_L}{\\partial x_0} = I + \\sum_{\\ell} \\dots$, preserving gradient flow at initialization without warmup. Yet Pre-Norm incurs **residual stream variance growth** ($\\mathrm{Var}(x_L) \\propto L$) and representation collapse in deep layers unless residual outputs are scaled or normalized carefully (e.g., Sandwich-Norm / Peri-LN).'
      ],
      equations: '$$\\mathrm{Attn}(Q, K, V) = \\operatorname{softmax}\\!\\left(\\frac{\\mathrm{RMSNorm}_Q(Q)\\,\\mathrm{RMSNorm}_K(K)^\\top}{\\sqrt{d_k}} + M_{\\mathrm{causal}}\\right) V$$\n$$x_{\\ell+1} = x_\\ell + \\mathrm{Attn}(\\mathrm{RMSNorm}(x_\\ell)), \\qquad \\mathrm{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^d x_i^2 + \\varepsilon}} \\odot \\gamma$$',
      assumptions: [
        { assumption: 'Causal mask $M_{ij} = -\\infty$ for $j > i$ is applied strictly *before* softmax normalization.', breaksWhen: 'Zeroing probabilities after softmax leaks future token magnitudes into the softmax denominator $Z_i$, violating causality.' },
        { assumption: 'QK-Norm preserves the directional expressivity required for sharp induction/retrieval heads.', breaksWhen: 'If learnable QK-Norm gain $\\gamma$ is frozen or over-regularized to 1.0, heads may struggle to form ultra-sharp single-token retrieval spikes in very long contexts unless a learnable temperature/gain exists.' }
      ],
      workedExample: 'Let $d_k = 64$. Suppose after weight growth $\\operatorname{std}(q_r) = \\operatorname{std}(k_r) = 3.0$. Then $\\operatorname{Var}(q^\\top k / \\sqrt{64}) = 3^4 = 81$ ($\\operatorname{std} = 9.0$). Two keys differing by $1\\sigma$ produce logits differing by $9$, giving softmax ratio $e^9 \\approx 8103:1$ and Jacobian entries $\\sim 10^{-4}$ (gradient death). Adding RMSNorm with $\\gamma=1$ resets $\\operatorname{std}(q_r) = 1$, restoring $\\operatorname{Var}(q^\\top k / \\sqrt{d_k}) \\approx 1$ regardless of weight norm.',
      checkQuestion: 'Why does Pre-Norm make early layers easier to train than Post-Norm, yet cause later layers in very deep networks (e.g. 48+ layers) to contribute progressively less marginal transformation unless compensated?',
      checkAnswer: 'In Pre-Norm, $x_\\ell$ grows in norm roughly as $\\sqrt{\\ell}$ because each residual branch adds variance $\\approx \\sigma^2$. Since the sublayer applies $\\mathrm{RMSNorm}(x_\\ell)$, its output remains $\\Theta(1)$ while the skip connection $x_\\ell$ is $\\Theta(\\sqrt{\\ell})$. Hence the relative perturbation $\\|F_\\ell(\\mathrm{RMSNorm}(x_\\ell))\\| / \\|x_\\ell\\| \\propto 1/\\sqrt{\\ell}$ shrinks with depth ("representation collapse"). Post-Norm renormalizes the *sum* $x_\\ell + F_\\ell(x_\\ell)$ after every block, keeping each layer’s relative contribution $\\Theta(1)$ at the cost of attenuating the identity gradient highway.'
    },
    research: {
      papers: ['attention', 'qknorm_vit'],
      critiquePrompt: 'Vaswani et al. (2017) used Post-Norm LayerNorm without QK-Norm, whereas modern frontier models (Qwen3, Gemma-3, ViT-22B) standardize on Pre-Norm RMSNorm + QK-Norm. Audit what empirical evidence Dehghani et al. (2023) provide for attention logit growth and identify what hyperparameters still must be tuned even with QK-Norm.',
      sourceRefs: [
        { key: 'pku_llm', guide: 'Lecture 3: Transformer architecture — trace tensor dimensions (B, H, T, d_k) and causal masking.' },
        { key: 'cs336_s1', guide: 'Implement RMSNorm, scaled_dot_product_attention, and multihead_self_attention.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/model/attention.py',
      spec: 'Define the abstract `SequenceMixer(nn.Module)` base interface (`forward(x, cos_sin, kv_cache, mask) -> (out, new_cache)`) that will be reused unchanged in W5 (MLA) and W17 (GatedDeltaNet/TTT). Implement `CausalSelfAttention(SequenceMixer)` with optional `qk_norm=True` and `RMSNorm` in FP32-cast accumulation.',
      invariants: [
        'Strict causality: perturbing token $t=T-1$ produces `max_abs_diff == 0.0` (exact FP32) on logits at all positions $t < T-1$.',
        'Batch/pad independence: padded positions do not leak into non-padded queries when an explicit attention mask is passed.',
        'RMSNorm precision: internal mean-square computed in `torch.float32` even under `torch.bfloat16` autocast.'
      ],
      snippet: `class SequenceMixer(nn.Module, ABC):
    @abstractmethod
    def forward(
        self, x: torch.Tensor, pos_ids: torch.Tensor, kv_cache=None
    ) -> tuple[torch.Tensor, Any]: ...`
    },
    experimentation: {
      hypothesis: 'Adding QK-Norm to a 12-layer Pre-Norm decoder allows stable training at 2–3× higher peak learning rate without attention entropy collapse.',
      baselines: ['Post-Norm', 'Pre-Norm (no QK-Norm)', 'Pre-Norm + QK-Norm'],
      ablationMatrix: 'Sweep peak LR $\\eta \\in \\{3\\times 10^{-4}, 10^{-3}, 3\\times 10^{-3}\\}$ across the 3 normalization variants for 2,000 steps; track layerwise attention entropy, gradient norms, and validation BPB.',
      computeBudget: 'Single GPU (~30 min total across 9 short runs).'
    },
    criticalEval: {
      checklist: [
        'Did you log *minimum* attention entropy across heads (mean entropy hides 1–2 collapsed heads)?',
        'Did you verify that `RMSNorm` inside QK-Norm normalizes over `d_k` per head (not across all `H * d_k` channels)?',
        'Did you compare Post-Norm with and without LR warmup so the baseline is not artificially crippled?'
      ],
      deliverable: 'Layerwise gradient norm & attention entropy phase diagram + verified `SequenceMixer` interface.'
    },
    innovation: {
      openGap: 'Standard Pre-Norm suffers deep-layer dilution ($\\|F_\\ell\\|/\\|x_\\ell\\| \\to 0$), while Post-Norm suffers gradient instability at initialization.',
      microHypotheses: [
        'Test Peri-LN (normalizing *both* input and output of each residual sublayer: $x + \\mathrm{RMSNorm}(F(\\mathrm{RMSNorm}(x)))$) vs standard Pre-Norm at depth 16.',
        'Test learnable per-head scalar temperature on QK-Norm vs fixed $1/\\sqrt{d_k}$ scaling on retrieval-heavy prefixes.'
      ],
      predictionPrompt: 'Predict how Peri-LN changes the ratio $\\|\\Delta h_\\ell\\| / \\|h_\\ell\\|$ across layers $1\\dots 16$ compared to Pre-Norm, and whether it raises or lowers optimal LR.'
    }
  },
  {
    id: 4,
    week: 2,
    pillar: 1,
    hours: 5,
    title: 'RoPE Complex Algebra, Long-Context Extrapolation (NTK/YaRN) & Dense Decoder',
    artifactIn: ['SequenceMixer interface (lmse/model/attention.py)'],
    artifactOut: 'ckpt_v0 (Qwen-compatible lmse/model/transformer.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Attention scores should depend on relative token offset $n-m$ without materializing $O(L^2)$ relative bias matrices or losing absolute position awareness inside cached KV tensors.',
      failureOfPrior: 'Learned absolute positional embeddings cannot extrapolate 1 token beyond training length $L_{\\mathrm{train}}$; sinusoidal additive embeddings mix position into value/residual streams linearly rather than multiplicatively controlling attention inner products.'
    },
    deepTheory: {
      derivation: [
        'Split each $d_k$-dimensional query/key into $d_k/2$ complex pairs $q^{(j)} = q_{2j} + i q_{2j+1} \\in \\mathbb{C}$. RoPE rotates pair $j$ at token position $m$ by angle $m\\theta_j$ via multiplication by $e^{i m \\theta_j}$ where $\\theta_j = \\theta_{\\mathrm{base}}^{-2j/d_k}$. The real inner product equals $\\operatorname{Re}\\sum_j (q^{(j)} e^{i m\\theta_j}) \\overline{(k^{(j)} e^{i n\\theta_j})} = \\operatorname{Re}\\sum_j q^{(j)}\\bar{k}^{(j)} e^{i(m-n)\\theta_j}$, proving exact relative-offset dependence while preserving vector norm $\\|R_m q\\|_2 = \\|q\\|_2$.',
        'Why does raw RoPE break when context length $L_{\\mathrm{test}} > L_{\\mathrm{train}}$? High-frequency pairs ($j \\approx 0$, wavelength $2\\pi$) complete many full rotations inside $L_{\\mathrm{train}}$, whereas low-frequency pairs ($j \\approx d_k/2$, wavelength $2\\pi \\theta_{\\mathrm{base}}$) rotate less than $2\\pi$ during training — so extrapolation enters unseen phase angles! Linear Position Interpolation (PI) compresses $m \\mapsto m/s$, crowding high frequencies and blurring local resolution.',
        '**NTK-aware & YaRN scaling** solve this by partitioning frequency bands via wavelength ratio $r_j = L_{\\mathrm{train}} / \\lambda_j$: high-frequency dimensions ($r_j > \\beta$) remain unscaled to preserve local syntax/token sharpness, low-frequency dimensions ($r_j < \\alpha$) are linearly interpolated by $1/s$, and intermediate bands blend smoothly — paired with attention temperature scaling $\\sqrt{1/t} \\approx 0.1 \\ln s + 1$ to counter entropy rise.'
      ],
      equations: '$$\\langle R_m q, R_n k \\rangle = \\operatorname{Re}\\sum_{j=0}^{d_k/2 - 1} q^{(j)}\\bar{k}^{(j)} e^{i(m-n)\\theta_j}, \\qquad \\theta_j = \\theta_{\\mathrm{base}}^{-2j/d_k}$$\n$$\\text{YaRN ramp } \\gamma(r_j) = \\operatorname{clamp}\\!\\left(\\frac{r_j - \\alpha}{\\beta - \\alpha},\\, 0,\\, 1\\right), \\qquad \\theta_j^{\\mathrm{YaRN}} = (1 - \\gamma)\\frac{\\theta_j}{s} + \\gamma\\,\\theta_j$$',
      assumptions: [
        { assumption: 'KV cache stores *post-RoPE* keys $R_n k_n$ (or applies $R_n$ strictly using absolute token index $n$) so cached decoding matches full-prefix recomputation.', breaksWhen: 'Caching pre-RoPE keys without tracking absolute indices, or resetting position IDs to `0..len(suffix)` during decode, destroys relative offset $n-m$ and corrupts generation immediately after step 1.' },
        { assumption: 'Rotating adjacent $(2j, 2j+1)$ vs split-half $(j, j + d_k/2)$ channels matches the target checkpoint weight convention.', breaksWhen: 'HuggingFace Qwen/Llama checkpoints use split-half pairing `(x[..., :d/2], x[..., d/2:])` whereas RoFormer paper wrote interleaved `(2j, 2j+1)` — mismatching them breaks the Week 10 HF Weight Bridge!' }
      ],
      workedExample: 'Take $d_k=4$, $\\theta_{\\mathrm{base}}=10000$, so $\\theta_0 = 1$, $\\theta_1 = 10^{-2}$. At $L_{\\mathrm{train}}=512$, pair $0$ has wavelength $2\\pi \\approx 6.28$ ($r_0 \\approx 81.5$ full cycles seen), while pair $1$ has wavelength $628.3$ ($r_1 \\approx 0.81 < 1$ cycle seen). Extending to $L_{\\mathrm{test}}=2048$ ($s=4$) with YaRN bounds $(\\alpha=1, \\beta=32)$ leaves pair $0$ unscaled ($\\gamma=1$, keeping exact local attention) and interpolates pair $1$ ($\\gamma=0$, $\\theta_1^{\\mathrm{YaRN}} = 0.0025$), preventing unseen phase angles at distance $1500$.',
      checkQuestion: 'Does the RoPE identity $\\langle R_m q, R_n k \\rangle = q^\\top R_{n-m} k$ imply that shifting an entire document forward by $+100$ positions (e.g., prepending 100 tokens or changing `pos_ids`) guarantees identical next-token probabilities for the shifted passage?',
      checkAnswer: 'No! First, the causal mask restricts earlier tokens to attend to the new prefix $0\\dots 99$, altering the hidden states $h$ (and therefore $q, k, v$ themselves) at every layer. Second, even with an attention sink or isolated mask, floating-point rounding and low-frequency RoPE phase differences with any shared prefix tokens change attention weights. Only the pairwise dot product for *fixed* $q, k$ vectors is shift-invariant.'
    },
    research: {
      papers: ['rope', 'yarn'],
      critiquePrompt: 'Compare Su et al. (2021, RoFormer) with Peng et al. (2024, YaRN). Critically evaluate YaRN’s heuristic ramp boundaries $(\\alpha, \\beta)$ and temperature scaling formula: is there first-principles derivation for $0.1 \\ln s + 1$, or is it an empirically fitted constant specific to Llama-2’s $\\theta_{\\mathrm{base}}=10000$?',
      sourceRefs: [
        { key: 'thu_llm', guide: 'Lectures 4–5: Transformer decoder block, SwiGLU MLP ($d_{ff} \\approx \\frac{8}{3}d$), and residual connections.' },
        { key: 'cs336_s1', guide: 'Implement RoPE, SwiGLU, TransformerBlock, and full TransformerLM; match Qwen-compatible split-half RoPE layout.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/model/transformer.py',
      spec: 'Build the complete Qwen-compatible `TransformerLM` (`Embedding -> N × TransformerBlock(RMSNorm + SequenceMixer + RMSNorm + SwiGLU) -> RMSNorm -> LMHead`) plus `RotaryEmbedding` supporting `mode in {"rope", "pi", "ntk", "yarn"}` and KV-cache support. Train a tiny sanity checkpoint `ckpt_v0` to verify end-to-end forward/backward/generate.',
      invariants: [
        'RoPE norm & shift invariance: `||rotate(q, m)|| == ||q||` within `1e-6`, and `<rotate(q, m), rotate(k, n)> == <rotate(q, m+c), rotate(k, n+c)>` within `1e-5`.',
        'Prefill + KV-cache decode parity: `max(|logits_cached_step - logits_full_prefix[:, -1]|) < 1e-5` in FP32 across prompt lengths `T=7` and `T=65`.',
        'SwiGLU parity: verifies `SiLU(x W_gate) * (x W_up)` parameter count vs standard `2 d * 4d` MLP when $d_{ff} = \\operatorname{round}(\\frac{8}{3}d)$.'
      ],
      snippet: `def apply_rope_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), split-half layout matching Qwen/Llama HF Bridge in W10
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)`
    },
    experimentation: {
      hypothesis: 'A model trained at $L_{\\mathrm{train}}=512$ suffers catastrophic perplexity explosion at $L=2048$ under raw RoPE, whereas YaRN recovers low perplexity with zero or minimal short-context degradation compared to Linear PI.',
      baselines: ['Raw RoPE (extrapolation)', 'Linear PI ($s=4$)', 'NTK-aware base scaling'],
      ablationMatrix: 'Train `ckpt_v0` (~25M params) at $L=512$, then evaluate zero-shot and after 200-step fine-tuning at $L \\in \\{512, 1024, 2048\\}$ across `{Raw, PI, NTK, YaRN}`.',
      computeBudget: '1 training run (~30 min) + 4 short context-extension evals/fine-tunes (~20 min).'
    },
    criticalEval: {
      checklist: [
        'Did you evaluate sliding-window / position-binned perplexity (tokens `1536..2048` separately) rather than averaging over `0..2048` which hides late-position collapse?',
        'Did you test Passkey Retrieval (exact recall) in addition to perplexity — since PPL often looks fine while long-range retrieval fails?',
        'Did you verify that `ckpt_v0` uses split-half RoPE and separate `q, k, v, o` / `gate, up, down` naming compatible with Week 10 HF Bridge?'
      ],
      deliverable: 'Context-length PPL & Passkey Retrieval table (512→2048) + verified `ckpt_v0`.'
    },
    innovation: {
      openGap: 'Every layer in standard Transformers uses identical RoPE frequencies, even though lower layers attend locally while upper layers perform long-range retrieval.',
      microHypotheses: [
        'Test **NoPE / iRoPE interleaving** (removing RoPE on every 4th global layer, inspired by Llama-4) vs uniform YaRN on long-context recall.',
        'Test layer-wise progressive $\\theta_{\\mathrm{base}}$ (smaller $\\theta$ in bottom layers, larger $\\theta$ in top layers) on passkey retrieval.'
      ],
      predictionPrompt: 'Predict whether removing RoPE in every 4th layer hurts local syntax (PPL at $L \\le 512$) or improves long-range needle retrieval at $L=2048$.'
    }
  },
  {
    id: 5,
    week: 3,
    pillar: 1,
    hours: 5,
    title: 'Document Deduplication Theory, MinHash/LSH Collision Curves & Contamination Audits',
    artifactIn: ['Raw multilingual corpus + FineWeb-Edu sample'],
    artifactOut: 'dedup_shards (lmse/data/dedup.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Uniform document sampling weights each copy equally; therefore, web-scale boilerplate and duplicated passages silently reweight the empirical risk objective, trigger double-descent/memorization plateaus, and invalidate evaluation whenever train–validation leakage goes undetected.',
      failureOfPrior: 'Naive exact-string hashing misses near-duplicates that differ by a timestamp, header, or single word; conversely, $O(N^2)$ pairwise Jaccard comparison is computationally impossible beyond $10^5$ documents.'
    },
    deepTheory: {
      derivation: [
        'Let document $i$ appear $m_i$ times with token length $n_i$. Under standard token-averaged cross-entropy over epoch 1, its effective weight in the empirical gradient is $w_i = \\frac{m_i n_i}{\\sum_j m_j n_j}$. Exact deduplication collapses $m_i \\mapsto 1$, fundamentally shifting both repetition frequency *and* topic mixture (boilerplate/SEO spam shrinks drastically).',
        'To detect near-duplicates in $O(N)$ time, represent each document as its set of character/word $k$-shingles $S(d)$. Using $M = b \\cdot r$ independent MinHash signatures $h_m(S) = \\min_{x \\in S} \\pi_m(x)$, the fundamental MinHash identity states $\\mathbb{P}[h_m(A) = h_m(B)] = J(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}$.',
        'Partitioning the signature into $b$ bands of $r$ rows each and flagging any pair colliding identically in $\\ge 1$ band produces the LSH collision probability $P_{\\mathrm{cand}}(J) = 1 - (1 - J^r)^b$, an S-shaped threshold function whose inflection threshold is approximately $t^* \\approx (1/b)^{1/r}$. Importantly, **split train/validation/benchmark decontamination MUST run at the document-cluster level after deduplication**, never on raw overlapping token windows.'
      ],
      equations: '$$w_i = \\frac{m_i n_i}{\\sum_j m_j n_j}, \\qquad \\mathbb{P}[h(A) = h(B)] = J(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}$$\n$$P_{\\mathrm{LSH}}(J; b, r) = 1 - \\left(1 - J^r\\right)^b, \\qquad t^* \\approx \\left(\\frac{1}{b}\\right)^{1/r}$$',
      assumptions: [
        { assumption: 'Hash functions $\\pi_m$ behave as uniform random permutations across shingle space.', breaksWhen: 'Poor hash seeds or correlated rolling hashes bias bucket collisions, inflating false positives or creating giant connected components ("snowball clustering") in Union-Find.' },
        { assumption: 'Evaluating Jaccard similarity on 5-grams or 13-grams captures meaningful semantic duplication.', breaksWhen: 'Paraphrased translations, synthetic rewrites, or template-filled math/eval benchmarks have low $n$-gram Jaccard yet high semantic leakage; conversely, short documents (< 50 tokens) yield noisy shingle intersections.' }
      ],
      workedExample: 'Suppose we want an LSH threshold near $J \\approx 0.8$ using $M = 100$ signatures: choosing $b = 20$ bands of $r = 5$ rows gives $t^* \\approx (1/20)^{1/5} = 0.549$ (too permissive: $P(0.5)=0.54$, $P(0.8)=0.999$). Switching to $b = 10$ bands of $r = 10$ rows raises $t^* \\approx (0.1)^{0.1} = 0.794$: at $J=0.5$, $P = 1 - (1 - 0.5^{10})^{10} = 0.97\\%$; at $J=0.8$, $P = 1 - (1 - 0.8^{10})^{10} = 67.3\\%$; at $J=0.9$, $P = 98.3\\%$. Adding a final exact-Jaccard verification step on candidate pairs eliminates false positives.',
      checkQuestion: 'Why can deduplicating a corpus *without* controlling document topic and length make a deduplicated training run look *worse* on a validation set at fixed token count — and how do you separate repetition effects from distribution-shift effects?',
      checkAnswer: 'If duplicates are concentrated in easy boilerplate/templates or specific domains (e.g., news headers), removing them shifts the remaining corpus toward harder, denser, or different-domain documents. Furthermore, if validation was split *before* deduplication, leakage artificially lowers the non-deduplicated model’s validation loss! To isolate pure repetition, cluster near-duplicates first, split clusters strictly into train/val, and construct a matched-topic control where unique documents are replaced with repeated ones of equal domain/length.'
    },
    research: {
      papers: ['dedup', 'fineweb'],
      critiquePrompt: 'Lee et al. (2022) measured exact substring and MinHash deduplication on C4/Pile, while Penedo et al. (2024, FineWeb) found that global deduplication can actually *hurt* compared to per-dump deduplication when combined with quality filtering. Analyze why aggressive global dedup might discard high-value canonical texts and propose how to measure that threshold.',
      sourceRefs: [
        { key: 'pku_llm', guide: 'Lecture 16: Data Preparation — exact vs fuzzy dedup and contamination pipelines.' },
        { key: 'cs336_s4', guide: 'Sections 3.1–3.2: Exact line/doc dedup, MinHash + LSH, and split-leakage auditing.' },
        { key: 'fineweb_edu', guide: 'Inspect FineWeb-Edu schema, score fields, and reproducible snapshot revisions.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/data/dedup.py',
      spec: 'Implement from scratch: (1) `exact_hash_dedup`, (2) `minhash_lsh_dedup(docs, num_perm=128, bands=16, rows=8, jaccard_thresh=0.8)` using vectorized NumPy/uint64 universal hashing + Union-Find cluster pruning + candidate verification, and (3) `audit_contamination(train_docs, eval_benchmarks, n=13)` reporting exact & fuzzy overlap.',
      invariants: [
        'Theoretical LSH match: empirical collision probability on synthetic document pairs with controlled Jaccard $J \\in \\{0.2, 0.5, 0.8, 0.95\\}$ matches $1 - (1 - J^r)^b$ within Monte-Carlo sampling error.',
        'Zero cross-split cluster leakage: `len(clusters(train) & clusters(val)) == 0`.',
        'Idempotence: running `minhash_lsh_dedup` twice removes 0 additional documents on the second pass (up to verification threshold).'
      ],
      snippet: `def lsh_collision_prob(jaccard: float, bands: int, rows: int) -> float:
    return 1.0 - (1.0 - (jaccard ** rows)) ** bands

def minhash_lsh_dedup(docs: list[str], bands: int = 16, rows: int = 8, jaccard_thresh: float = 0.8):
    # 1) 5-gram shingling -> 2) vectorized uint64 MinHash -> 3) LSH buckets -> 4) Exact Jaccard verify -> Union-Find`
    },
    experimentation: {
      hypothesis: 'Controlled injection of 10× document repetition degrades held-out non-overlapping validation BPB at matched token budget (6M–20M tokens) even when leakage into validation is strictly zero.',
      baselines: ['Clean deduplicated split (`1x`)', 'Controlled 5×/10× topic-matched repetition', 'Uncontrolled raw split'],
      ablationMatrix: 'Sweep LSH parameters $(b, r) \\in \\{(32,4), (16,8), (8,16)\\}$ on a 50k-doc FineWeb-Edu slice; measure precision/recall vs brute-force Jaccard, cluster sizes, and downstream `ckpt_v0` val BPB.',
      computeBudget: 'CPU data pipeline (~10 min) + 2–3 short 15M-token `ckpt_v0` runs (~30 min GPU).'
    },
    criticalEval: {
      checklist: [
        'Did you guard against "giant connected components" in Union-Find (chaining A~B, B~C merging dissimilar A and C)?',
        'Did you keep `train/val` split strictly at the *cluster* boundary rather than splitting documents first?',
        'Did you report false-positive and false-negative rates of LSH against exact Jaccard on a 1,000-doc ground-truth sample?'
      ],
      deliverable: 'Empirical vs theoretical LSH S-curve plot + contamination report + `dedup_shards`.'
    },
    innovation: {
      openGap: 'Uniform deduplication treats low-value spam duplicates and high-value textbook/proof repetition identically, erasing multi-epoch benefits on rare high-quality facts.',
      microHypotheses: [
        'Test **Soft-Dedup / Frequency-Damped Sampling** ($w_i \\propto m_i^{0.25}$ instead of collapsing $m_i \\to 1$) on FineWeb-Edu + Code.',
        'Use deduplicated cluster multiplicity $m_i$ combined with quality score to selectively retain up to 2–3× weight only on top-decile educational clusters.'
      ],
      predictionPrompt: 'Predict the regime (token-rich vs data-constrained) where $w_i \\propto m_i^{0.25}$ beats hard $m_i \\to 1$ deduplication on held-out BPB.'
    }
  },
  {
    id: 6,
    week: 3,
    pillar: 1,
    hours: 5,
    title: 'Quality Filtering Bias, Data Mixing Laws (DoReMi/RegMix) & Mid-Training Annealing',
    artifactIn: ['dedup_shards (lmse/data/dedup.py)'],
    artifactOut: 'data_v1 (Frozen multi-domain corpus via lmse/data/mixer.py)',
    evalSuite: 'Eval-Pretrain',
    firstPrinciples: {
      hook: 'Model capabilities are bounded as much by *what* tokens and *in what proportion* the model sees as by parameter count. Ad-hoc heuristics ("filter everything with perplexity < X") silently amputate whole knowledge domains, while static uniform mixtures misallocate compute across domains with different scaling exponents.',
      failureOfPrior: 'Heuristic blocklists and rigid perplexity thresholds exhibit severe demographic, language, and domain bias (e.g., throwing out code, math symbols, or conversational text); guessing domain weights manually by intuition cannot predict optimal mixtures at 10–100× larger compute.'
    },
    deepTheory: {
      derivation: [
        'Model multi-domain pretraining loss over $K$ domains with mixture weights $\\mathbf{w} \\in \\Delta^{K-1}$ ($\sum_k w_k = 1, w_k \\ge 0$). Under **DoReMi** (Distributionally Robust Optimization), a small proxy model $\\theta$ competes with a frozen reference model $\\theta_{\\mathrm{ref}}$ to maximize *excess loss* $\\ell_\\theta(x) - \\ell_{\\mathrm{ref}}(x)$, up-weighting domains where scaling/training currently improves the proxy fastest without wasting capacity on irreducible noise $H(P_k)$.',
        'Under **RegMix** (Regression-based Mixing), one runs ~10–30 tiny proxy models at varied random Dirichlet mixtures $\\mathbf{w}^{(m)}$, fits a regression surrogate $\\hat{L}_\\text{target}(\\mathbf{w})$ (e.g., LightGBM or quadratic simplex model) predicting target benchmark/val loss as a function of mixture $\\mathbf{w}$, and optimizes $\\mathbf{w}^* = \\arg\\min_{\\mathbf{w} \\in \\Delta^{K-1}} \\hat{L}_{\\mathrm{target}}(\\mathbf{w})$.',
        '**Mid-training & Annealing**: Because late-stage learning rate decay sharpens the final basin, shifting the data mixture during the final 5–10% of tokens (decay phase) toward ultra-high-quality Web, Math, Code, and Long-Context examples yields disproportionate downstream gains per FLOP compared to mixing them uniformly from step 0.'
      ],
      equations: '$$\\text{Excess Loss (DoReMi): } \\min_{\\theta} \\max_{\\mathbf{w} \\in \\Delta^{K-1}} \\sum_{k=1}^K w_k \\,\\mathbb{E}_{x \\sim D_k}\\!\\left[\\ell_{\\theta}(x) - \\ell_{\\mathrm{ref}}(x)\\right]$$\n$$\\text{RegMix Surrogate: } \\mathbf{w}^* = \\arg\\min_{\\mathbf{w} \\in \\Delta^{K-1}} \\hat{f}(\\mathbf{w}; \\mathcal{D}_{\\mathrm{proxy}}), \\qquad D_t = \\begin{cases} \\mathbf{w}^*_{\\mathrm{pretrain}}, & t < 0.9T \\\\ \\mathbf{w}^*_{\\mathrm{anneal}}, & t \\ge 0.9T \\end{cases}$$',
      assumptions: [
        { assumption: 'Domain ranking of optimal mixture $\\mathbf{w}^*$ is approximately rank-preserving from tiny proxy models (e.g. 5M–15M) to larger target models.', breaksWhen: 'Emergent abilities (like multi-step code synthesis or complex math) have zero signal above random noise in a 5M proxy, causing RegMix/DoReMi to under-weight code/math!' },
        { assumption: 'Quality classifiers (e.g., FineWeb-Edu / FastText) accurately separate signal from noise without leaking evaluation benchmarks.', breaksWhen: 'Training a quality classifier using positive samples drawn from Wikipedia/textbooks biases the corpus toward encyclopedic prose and suppresses dialog, tools, and code.' }
      ],
      workedExample: 'Suppose 3 domains (Web, Code, Math) have irreducible entropies $H = [1.8, 0.9, 1.1]$ nats and proxy excess losses $\\Delta \\ell = [0.25, 0.45, 0.30]$. Raw-loss upweighting would dump compute onto Web ($1.8+0.25=2.05$, mostly irreducible entropy!). Excess-loss (DoReMi) focuses weight onto Code ($0.45$) and Math ($0.30$) where the model actually learns reducible structure.',
      checkQuestion: 'Why does maximizing raw domain loss $\\ell_\\theta(D_k)$ (standard DRO) fail catastrophically on noisy web data, whereas maximizing *excess loss* $\\ell_\\theta(D_k) - \\ell_{\\mathrm{ref}}(D_k)$ avoids that trap?',
      checkAnswer: 'Raw loss includes irreducible entropy $H(P_k)$ (random hashes, OCR garbage, ungrammatical text). Standard DRO assigns $\\approx 100\\%$ weight to the noisiest garbage domain because its loss remains highest forever. Subtracting a trained reference model’s loss $\\ell_{\\mathrm{ref}}(D_k)$ cancels out $H(P_k)$ (since neither model can compress pure noise), leaving only learnable headroom.'
    },
    research: {
      papers: ['doremi', 'regmix'],
      critiquePrompt: 'Compare Xie et al. (2023, DoReMi) against Liu et al. (2024, RegMix). Critique DoReMi’s computational overhead (training both reference and proxy models) and evaluate RegMix’s vulnerability when target downstream benchmarks require emergent capabilities absent at proxy scale.',
      sourceRefs: [
        { key: 'cs336_s4', guide: 'Build FastText/heuristic quality filter, inspect filtered rejections, and assemble multi-domain packed token shards.' },
        { key: 'pku_llm', guide: 'Lecture 16: Domain mixing and mid-training curriculum design.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/data/mixer.py',
      spec: 'Implement `DataQualityFilter` (heuristic + lightweight classifier scoring) and `TokenShardMixer` producing deterministic packed `.bin` uint16/uint32 token shards with explicit `<|endoftext|>` document boundaries, mixture weights $\\mathbf{w}$, and a stage-2 annealing schedule. Freeze the exact output as **`data_v1`** (Web/FineWeb-Edu + Code + Math + held-out validation splits) for all remaining Act I experiments.',
      invariants: [
        'Exact mixture fidelity: empirical token fractions over 1M sampled tokens match target $\\mathbf{w}$ within $\\pm 0.5\\%$.',
        'Document boundary integrity: packed sequences preserve `<|endoftext|>` delimiters and optional boundary-mask metadata.',
        'Deterministic replay: given `(seed, step_cursor)`, `TokenShardMixer` yields bit-identical batches across restarts.'
      ],
      snippet: `class TokenShardMixer:
    def __init__(self, shards: dict[str, np.memmap], weights: dict[str, float], seq_len: int, seed: int): ...
    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]: ...
    def state_dict(self) -> dict: ... # cursor positions + RNG state for W4 resumability`
    },
    experimentation: {
      hypothesis: 'A RegMix-tuned mixture over {FineWeb-Edu, Code, Math} plus a 15% high-quality annealing phase achieves lower combined validation BPB than a uniform 1/3–1/3–1/3 mixture at fixed token budget.',
      baselines: ['Uniform (1/3, 1/3, 1/3) mixture', 'Unfiltered FineWeb baseline'],
      ablationMatrix: 'Run 8 small 10M-token proxy mixes on `ckpt_v0` with Dirichlet weights; fit a ridge/quadratic surrogate to predict held-out `{Web, Code, Math}` average BPB; validate predicted $\\mathbf{w}^*$ vs uniform at 30M tokens; freeze `data_v1`.',
      computeBudget: '8 tiny proxy runs (~20 min total) + 2 validation runs (~20 min) on 1 GPU.'
    },
    criticalEval: {
      checklist: [
        'Did you inspect 20 randomly sampled *rejected* documents from your quality filter to verify you did not systematically delete valid non-English or code files?',
        'Did you evaluate mixture weights on an *unseen* held-out validation split rather than the proxy regression fit set?',
        'Is `data_v1` now completely frozen (checksum + split IDs) so W4, W5, W6, and W17 compare apples-to-apples?'
      ],
      deliverable: 'Quality filter rejection audit + RegMix simplex contour + frozen `data_v1` artifact.'
    },
    innovation: {
      openGap: 'Static RegMix optimizes a single time-invariant mixture, ignoring that optimal curriculum weights shift from syntax/general text early to dense reasoning/code late.',
      microHypotheses: [
        'Compare a two-stage mixture (broad early + high-density STEM/Code annealing in the final 15%) against the best single static RegMix mixture at matched FLOPs.',
        'Test dynamic excess-loss reweighting computed cheaply every 500 steps using a frozen `ckpt_v0` checkpoint as reference.'
      ],
      predictionPrompt: 'Predict which domain (Web, Code, or Math) gains most from late-stage annealing vs uniform exposure from step 0.'
    }
  }
);
