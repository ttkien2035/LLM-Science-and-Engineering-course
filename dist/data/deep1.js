'use strict';

Object.assign(SESSION_DEEP, {
  1: {
    stage1: {
      commentary: [
        'Autoregressive language modeling is fundamentally a density-estimation problem over the discrete sequence space $\\mathcal{V}^T$, not a sequence of independent top-1 classification problems. Because $|\\mathcal{V}|^T$ exceeds $10^{5000}$ even for a 1,000-token window over a 50k vocabulary, any tractable estimator must exploit the exact chain-rule factorization $p(x_{1:T}) = \\prod_{t=1}^T p(x_t \\mid x_{<t})$. Maximizing log-likelihood under empirical sequences drawn from the true data-generating process $P$ is mathematically identical to minimizing the cross-entropy $H(P, Q) = H(P) + D_{\\mathrm{KL}}(P \\| Q)$. Because cross-entropy is a strictly proper scoring rule, the model is penalized logarithmically for overconfident errors ($-\\log q(y_t) \\to \\infty$ as $q(y_t) \\to 0$): even after top-1 accuracy plateaus on predictable syntax, reducing $D_{\\mathrm{KL}}$ across long-tail continuations continues to sharpen factual calibration, world-model uncertainty, and downstream sampling coherence.',
        'Historically, count-based $n$-gram models (Kneser–Ney smoothing) hit an insurmountable statistical wall: the number of distinct $(n-1)$-gram contexts scales exponentially as $|\\mathcal{V}|^{n-1}$, so almost every novel context in held-out text has zero observed counts and requires ad-hoc backoff interpolation. Bengio et al. (2003) broke the curse of dimensionality by embedding discrete tokens into a continuous Euclidean manifold $\\mathbb{R}^d$, forcing semantically similar contexts to share statistical mass through smooth function approximation. Yet moving to continuous logit vectors $z_t = W_u h_t \\in \\mathbb{R}^{|V|}$ introduces a subtler numerical pathology at modern frontier scale: because $\\operatorname{softmax}(z + c\\mathbf{1}) = \\operatorname{softmax}(z)$, the scalar log-partition function $\\log Z_t = \\log \\sum_k e^{z_{t,k}}$ lives in a flat gauge direction with zero cross-entropy gradient.',
        'Why do naive fixes fail when training 1B–500B models in BF16 or FP16? Subtracting $m_t = \\max_k z_{t,k}$ inside the log-sum-exp kernel prevents immediate $\\exp(z)$ overflow during the forward pass, but it does *not* stop the unshifted logits $z_t$ themselves from drifting in magnitude under optimizer momentum, decoupled weight decay asymmetry, and BF16 rounding bias (BF16 has only 7 mantissa bits, so once $|z_t| \\sim 10^2$, small logit differences lose precision and the ULP gap widens to $0.5$–$1.0$). Likewise, brute-force gradient clipping treats the symptom after logits have already entered a saturated regime where $\\operatorname{softmax}$ probabilities collapse to exact $0.0$ or $1.0$. PaLM’s auxiliary z-loss $\\mathcal{L}_z = \\alpha (\\log Z_t)^2$ directly breaks the shift gauge by imposing a gentle quadratic restoring force on $\\log Z_t$ toward zero without altering the relative logit differences $z_{t,i} - z_{t,j}$ at the optimum.'
      ],
      resources: [
        {
          ref: 'jurafsky',
          note: 'Read Ch. 3 Sections 3.1–3.4 to contrast count-based n-gram sparsity and Kneser–Ney smoothing against perplexity’s chain-rule invariance.'
        },
        {
          ref: 'pku_pdf_mixed',
          note: 'Review the FP16 vs BF16 exponent/mantissa bit-layout slides to see why exp(11.1) overflows FP16 and why large logit offsets destroy BF16 mantissa resolution.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Decompose the masked cross-entropy objective $\\mathcal{L}_{\\mathrm{CE}} = -\\frac{1}{N_{\\mathrm{valid}}} \\sum_{t=1}^T m_t \\left(z_{t,y_t} - \\log \\sum_{k=1}^{|V|} e^{z_{t,k}}\\right)$. The linear term $-z_{t,y_t}$ pulls the ground-truth logit upward, while the convex log-sum-exp term $\\operatorname{LSE}(z_t) = m_t^* + \\log \\sum_k e^{z_{t,k} - m_t^*}$ acts as a smooth maximum over all $|V|$ competitors, pushing every competing logit downward in proportion to its current probability $p_{t,k}$. The binary mask $m_t \\in \\{0, 1\\}$ and global normalizer $N_{\\mathrm{valid}} = \\sum_{b,t} m_{b,t}$ ensure that gradient magnitude is strictly invariant to sequence packing density or variable padding across microbatches—a critical invariant whenever loss is accumulated across uneven document lengths.',
        'Differentiating $\\ell_t(z_t) = \\operatorname{LSE}(z_t) - z_{t,y_t}$ yields $\\nabla_{z_t} \\ell_t = p_t - e_{y_t}$, whose entries sum identically to zero ($\\mathbf{1}^\\top (p_t - e_{y_t}) = 1 - 1 = 0$) and whose $\\ell_1$ norm is bounded by $2(1 - p_{t,y_t})$. The second derivative is the softmax Jacobian $J_{\\mathrm{softmax}}(z_t) = \\nabla_{z_t}^2 \\ell_t = \\operatorname{diag}(p_t) - p_t p_t^\\top$. Geometrically, $J_{\\mathrm{softmax}}$ is the covariance matrix of a categorical one-hot random vector under $p_t$: for any perturbation $v \\in \\mathbb{R}^{|V|}$, $v^\\top J_{\\mathrm{softmax}} v = \\operatorname{Var}_{k \\sim p_t}(v_k) \\ge 0$. Thus $\\ell_t$ is globally convex in $z_t$, strictly convex on the subspace orthogonal to $\\mathbf{1}$, and has its maximum curvature $0.25$ at uniform uncertainty while flattening to $0$ (gradient death) when $p_t$ saturates near a simplex vertex.',
        'Adding z-loss $\\mathcal{L}_z = \\frac{\\alpha}{N_{\\mathrm{valid}}} \\sum_t m_t (\\operatorname{LSE}(z_t))^2$ modifies the logit gradient to $\\frac{m_t}{N_{\\mathrm{valid}}} \\big[(p_t - e_{y_t}) + 2\\alpha \\operatorname{LSE}(z_t) p_t\\big]$. Observe the exact geometry: the extra gradient $2\\alpha \\operatorname{LSE}(z_t) p_t$ has a nonzero sum $2\\alpha \\operatorname{LSE}(z_t)$ along $\\mathbf{1}$, directly restoring the gauge direction while remaining proportional to $p_t$ so rare tokens with $p_{t,k} \\approx 0$ are barely perturbed. Numerically, logits arrive from the unembedding projection $W_u h_t$ in BF16/FP16 (`O(B T V)` memory, often the single largest activation tensor in an LLM—e.g. `B=8, T=2048, V=128k` in FP32 occupies 8.4 GB!). You must upcast the log-sum-exp reduction and target subtraction to FP32 (or fuse them in online-softmax chunked cross-entropy) to avoid FP16 overflow at $z > 11.09$ and BF16 catastrophic cancellation when subtracting $z_{t,y_t}$ from $\\operatorname{LSE}(z_t)$. Time complexity is $O(B T V)$ FLOPs, strictly memory-bandwidth bound on modern GPUs because arithmetic intensity is only $\\sim 3$ FLOPs/element.'
      ],
      resources: [
        {
          ref: 'pku_pdf_backprop',
          note: 'Work through the vector-Jacobian product (VJP) derivation for softmax cross-entropy and verify how fused backward passes avoid materializing the V×V Jacobian.'
        },
        {
          ref: 'cs336_s1',
          note: 'Consult Section 3 (Cross-Entropy & Numerical Stability) for exact max-shift stability invariants and FP32 accumulation requirements.'
        },
        {
          ref: 'pku_pdf_memory',
          note: 'Check the activation-memory breakdown table to calculate how the (B, T, V) logit tensor dominates peak VRAM relative to hidden-state activations.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'The intellectual arc from Bengio et al. (2003) to Chowdhery et al. (2022, PaLM) and 2024–2026 frontier models (Chameleon, Gemma-2/3, OLMo-2) reveals a shift from *statistical generalization* bottlenecks to *numerical geometry* bottlenecks at the output head. Bengio solved the statistical curse of dimensionality with shared dense embeddings and an MLP context encoder, yet immediately confronted the $O(|V|d)$ softmax normalization wall—proposing importance sampling and hierarchical factorizations to survive $|V| \\approx 17{,}000$. Two decades later, hardware tensor cores made exact full-vocabulary softmax over $|V| = 128\\text{k}$–$256\\text{k}$ routine, only for BF16 scale-up to expose an entirely new pathology: gauge drift in $\\log Z$ and unembedding norm explosion during multi-trillion-token runs.',
        'An unresolved tension remains between soft regularization of the partition function (PaLM z-loss), hard nonlinear saturation of logits (Gemma-2/3 logit soft-capping $z_{\\mathrm{cap}} \\tanh(z / z_{\\mathrm{cap}})$), and fused memory-efficient heads (Cut Cross-Entropy / Liger-Kernel). Z-loss preserves exact unbounded dynamic range for ultra-confident tokens (e.g., deterministic code syntax) while gently pinning $\\log Z \\approx 0$, whereas $\\tanh$ soft-capping guarantees a strict upper bound $|z_k| < z_{\\mathrm{cap}}$ (e.g., $30.0$) at the cost of attenuating gradients on genuinely high-confidence continuations and complicating temperature calibration during RL post-training. Meanwhile, unifying z-loss cleanly inside tiled online cross-entropy kernels without re-materializing `(B, T, V)` in FP32 remains a key systems–numerics co-design trade-off.'
      ],
      paperGuides: {
        bengio: 'Read Section 2 (A Neural Model, Eqs. 1–4) for the exact embedding lookup + affine + tanh + softmax formulation, Section 4.1 (Table 1–3) comparing neural perplexity against interpolated trigram/Kneser–Ney baselines, and Section 5 on why computing the $|V|$-way softmax dominates total FLOPs. Scrutinize how the fixed window size $n-1$ still forces parameter count in the hidden projection to scale linearly with context length.',
        palm_zloss: 'Read Section 2 (Model Architecture) and Section 5 (Training Instability) plus Appendix B on Adafactor/BF16 dynamics. Focus closely on the exact z-loss term $10^{-4} \\log^2 Z$ introduced to curb late-stage logit drift and loss spikes at 540B scale, and scrutinize whether the paper isolates z-loss’s effect independently of gradient-skip restarts and batch-size warmups.'
      },
      resources: [
        {
          ref: 'gemma3_tech',
          note: 'Compare PaLM’s z-loss against Gemma-2/3’s final logit soft-capping design choice in the architecture overview section.'
        },
        {
          ref: 'repo_nanogpt',
          note: 'Inspect `model.py` (`F.cross_entropy` call and weight tying between `wte` and `lm_head`) to see the minimal baseline before adding z-loss and token-weighted masking.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/model/loss.py`, logits enter with shape `(B, T, V)`, targets with shape `(B, T)` (`torch.long`), and valid-token mask with shape `(B, T)` (`torch.bool` or `{0.0, 1.0}` float). Never flatten with `.view(-1, V)` without calling `.reshape(-1, V)` or checking contiguity, because sliced causal inputs (`logits[:, :-1, :]`) are non-contiguous views with stride `(T*V, V, 1)` rather than `((T-1)*V, V, 1)`. Calling `.contiguous()` on `(B, T-1, V)` in FP32 immediately allocates a multi-gigabyte copy; instead, compute on the reshaped/flattened view per microbatch or chunk over the `B*T` token axis so peak temporary memory stays bounded while keeping the last dimension (`V`, stride `1`) contiguous for coalesced warp reductions.',
        'Three silent autograd and numerical traps ruin naive implementations. First, if `targets` contains an ignore index such as `-100` at masked positions, `torch.gather` will throw a CUDA device-side assert (which corrupts the entire CUDA context asynchronously!) unless you sanitize indices via `safe_targets = targets.masked_fill(~mask_bool, 0)` *before* gathering. Second, computing `torch.log(torch.softmax(logits, dim=-1))` underflows to `-inf` whenever a logit lies more than ~88 below the maximum in FP32 (or ~11 in FP16), yielding `NaN` in `0.0 * (-inf)` for masked positions! Always compute `lse = torch.logsumexp(logits_f32, dim=-1)` and evaluate `ce = lse - target_logits` directly, then multiply by `mask_f32` via `torch.where(mask_bool, per_tok_loss, 0.0)` so `NaN` gradients never propagate through masked slots.',
        'Third, for gradient accumulation across $K$ microbatches with unequal valid token counts $N_1, \\dots, N_K$, averaging microbatch means $\\frac{1}{K}\\sum_k \\bar{\\ell}_k$ introduces severe sequence-length bias (over-weighting sparse/short microbatches). Return both the exact token-summed loss and `n_valid`, or divide each microbatch sum by the *global* $N_{\\mathrm{valid}}$ before calling `.backward()`. Debug any custom loss by running `torch.autograd.gradcheck` in `torch.float64` on a small `(2, 4, 7)` tensor containing extreme offsets (`+1e4`, `-1e4`) and masked padding entries (`-100`), verifying both exact shift invariance of CE and analytical-vs-finite-difference agreement to `< 1e-7`.'
      ],
      fullSnippet: `import torch
import torch.nn.functional as F


def stable_cross_entropy_with_z_loss(
    logits: torch.Tensor,          # (B, T, V), BF16/FP16/FP32
    targets: torch.Tensor,         # (B, T), int64 (may contain ignore_index)
    mask: torch.Tensor | None = None,  # (B, T) bool/float, optional
    z_loss_coef: float = 1e-4,
    ignore_index: int = -100,
    reduction: str = "mean",       # "mean" or "sum" (for exact grad-accum)
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # Upcast to FP32 (or keep FP64 for gradcheck) to prevent LSE overflow/cancellation
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    z = logits.to(compute_dtype)

    valid = targets.ne(ignore_index)
    if mask is not None:
        valid = valid & mask.to(torch.bool)

    # Sanitize targets before gather to avoid CUDA out-of-bounds assert on -100
    safe_targets = targets.masked_fill(~valid, 0).unsqueeze(-1)  # (B, T, 1)

    # Numerically stable log-sum-exp: m + log(sum(exp(z - m)))
    m = z.amax(dim=-1, keepdim=True)                             # (B, T, 1)
    lse = m.squeeze(-1) + torch.log(torch.exp(z - m).sum(dim=-1))  # (B, T)
    target_logits = z.gather(dim=-1, index=safe_targets).squeeze(-1)

    # Zero out masked positions via torch.where (safe against 0 * inf = NaN)
    zero = torch.zeros_like(lse)
    ce_tok = torch.where(valid, lse - target_logits, zero)
    z_tok = torch.where(valid, lse.square(), zero)

    n_valid = valid.sum().to(compute_dtype)
    denom = n_valid.clamp_min(1.0) if reduction == "mean" else torch.ones_like(n_valid)
    ce_loss = ce_tok.sum() / denom
    z_loss = z_loss_coef * (z_tok.sum() / denom)
    total_loss = ce_loss + z_loss

    with torch.no_grad():
        max_abs_logit = z.abs().amax() if z.numel() > 0 else zero.sum()
        mean_lse = (torch.where(valid, lse, zero).sum() / n_valid.clamp_min(1.0))
        metrics = {
            "ce_loss": ce_loss.detach(),
            "z_loss": z_loss.detach(),
            "n_valid": n_valid.detach(),
            "mean_lse": mean_lse.detach(),
            "max_abs_logit": max_abs_logit.detach(),
        }
    return total_loss, metrics`,
      resources: [
        {
          ref: 'cs336_s1',
          note: 'Cross-check your implementation against the Assignment 1 unit-test suite for `cross_entropy`, especially large-logit shift tests and non-contiguous input views.'
        },
        {
          ref: 'pku_pdf_mixed',
          note: 'Review the mixed-precision loss scaling and FP32 master-accumulation slides to ensure your loss cast matches autocast semantics.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant across all runs: the 2-layer causal toy architecture (`d=256, H=4, L=2, T=256`, tied or untied embedding documented explicitly), exact batch token count (`16,384` tokens/step), AdamW hyperparameters (`beta1=0.9, beta2=0.95, wd=0.1, grad_clip=1.0`), identical data stream seed, and 3 random initialization seeds per condition. Execute in strict order: (1) FP64 `gradcheck` and `+1000.0` shift-invariance unit tests on CPU; (2) FP32 pure CE baseline (`alpha=0`) at nominal LR (`1e-3`) and stressed LR (`5e-3`); (3) BF16 pure CE (`alpha=0`) at stressed LR to intentionally trigger logit drift; (4) BF16 z-loss sweep $\\alpha \\in \\{10^{-5}, 10^{-4}, 10^{-2}\\}$ at the exact same stressed LR.',
        'Monitor step-50 telemetry closely: on a healthy 256-byte or 4k-BPE corpus, initial CE starts at $\\ln |V|$ ($\\approx 5.545$ for bytes, $\\approx 8.318$ for 4k BPE) and drops cleanly by $1.0$–$2.0$ nats within 50 steps; `grad_norm` stabilizes in `[0.5, 3.0]`, `mean_lse` hovers within `[-2.0, +2.0]`, and `max_abs_logit` stays below `15.0`. In the broken high-LR BF16 (`alpha=0`) run, expect `mean_lse` to drift monotonically beyond `|10|` and `max_abs_logit` to surge past `30–60` within steps 200–1,000, preceding either abrupt validation CE spikes or FP16 `NaN`s. Conversely, in the over-penalized $\\alpha=10^{-2}$ run, `mean_lse` locks tightly near `0.0` (`|mean_lse| < 0.05`) while validation CE lags the healthy $\\alpha=10^{-4}$ run by `0.03–0.15` nats because the quadratic penalty distorts probability mass on confident tokens.'
      ],
      resources: [
        {
          ref: 'mit_1805',
          note: 'Use Lecture 24’s bootstrap procedure across your 3 seeds to verify that CE differences between alpha=1e-4 and alpha=1e-2 exceed seed variance.'
        },
        {
          ref: 'pytorch_prof',
          note: 'Profile the forward+backward loss step to confirm your FP32 upcast does not accidentally retain extra `(B, T, V)` tensors on the autograd tape.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in auxiliary loss papers (including z-loss, label smoothing, and entropy bonuses) is **objective leakage into evaluation metrics combined with un-tuned baseline learning rates**. Authors frequently compare an auxiliary-regularized run against an unregularized baseline at a single elevated learning rate chosen *for* the regularized method, or worse, report total training loss (which includes $\\mathcal{L}_z$) or tune the LR only for $\\alpha=10^{-4}$ while leaving $\\alpha=0$ to diverge. An ICLR or NeurIPS reviewer immediately flags two questions: (1) At each method’s *own* optimal learning rate, does z-loss actually achieve lower held-out pure cross-entropy, or does it merely widen the stable LR window? (2) Is the validation perplexity strictly computed from pure `ce_loss` with zero z-loss term included?',
        'A second subtle statistical confound is **effective microbatch reweighting under uneven sequence masks**. When comparing two loss implementations across packed vs padded batches, averaging per-microbatch means instead of normalizing by global $N_{\\mathrm{valid}}$ changes the effective gradient variance and down-weights long documents—creating phantom 0.01–0.03 nat validation differences that have nothing to do with z-loss. A rigorous reviewer demands: (a) a per-method LR sweep table showing best pure validation CE alongside peak stable LR, (b) an explicit token-weight equivalence unit test proving identical gradients across 1×full-batch vs 4×unequal-microbatch accumulation, and (c) calibration diagnostics (Expected Calibration Error or top-1 vs tail NLL breakdown) confirming that $\\alpha$ does not silently distort tail probabilities.'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Check the ablation discipline checklist for isolating hyperparameter sweeps (tuning each baseline’s LR independently) before claiming stability wins.'
        },
        {
          ref: 'mit_1805_studio',
          note: 'Follow Studio 10 to compute paired percentile bootstrap intervals on per-document NLL differences between pure CE and z-loss checkpoints.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day falsification prototype inside `lmse-lab/` comparing three output-head stabilization mechanisms under identical compute: (A) standard PaLM z-loss $\\alpha (\\log Z)^2$, (B) **dead-band hinge z-loss** $\\alpha \\max(0, |\\log Z| - \\tau)^2$ with $\\tau = 4.0$ (zero gradient bias inside the safe numerical band), and (C) Gemma-2/3 **logit soft-capping** $z_{\\mathrm{cap}} \\tanh(z / z_{\\mathrm{cap}})$ with $z_{\\mathrm{cap}} = 30.0$. Implement variants (B) and (C) as clean flags inside `lmse/model/loss.py` (`stabilizer in {"none", "z_loss", "hinge_z_loss", "softcap"}`), add unit tests verifying zero gradient distortion for hinge z-loss when $|\\log Z| < \\tau$, and run a 2-hour ablation on `toy_ckpt` sweeping peak LR $\\in \\{1\\text{e-}3, 3\\text{e-}3, 1\\text{e-}2\\}$ in BF16 across 3 seeds.',
        'Pre-register a sharp falsification criterion before executing: hinge z-loss wins if and only if it matches standard z-loss’s maximum stable LR ($\\ge 3\\times$ higher than pure CE) *and* lowers validation NLL on the top-5% most confident tokens (or matches overall CE within `0.002` nats while eliminating tail calibration bias), whereas soft-capping is falsified as a calibration-neutral stabilizer if it degrades NLL on deterministic code-syntax tokens whose true probability exceeds $1 - e^{-30}$ or compresses top-1 vs top-10 log-odds. Log per-bucket calibration curves (binned by predicted probability decile) and `max_abs_logit` trajectories into `experiments/s01_logit_stability/` so the artifact cleanly feeds into Week 2’s QK-Norm study.'
      ],
      resources: [
        {
          ref: 'gemma3_tech',
          note: 'Verify the exact soft-cap value and placement (attention logits vs final output logits) before coding variant (C) in `lmse/model/loss.py`.'
        },
        {
          ref: 'cs224n_proposal',
          note: 'Use the falsifiable hypothesis template to write a 5-line pre-registration block in `experiments/s01_logit_stability/README.md` prior to running the sweep.'
        }
      ]
    }
  },

  2: {
    stage1: {
      commentary: [
        'Tokenization is the discrete coordinate transformation that maps raw byte streams into the sequence lattice processed by a Transformer, and it quietly dictates three coupled system budgets: embedding/unembedding parameter memory $O(|V|d)$, output softmax FLOPs $O(T|V|d)$, and quadratic attention FLOPs $O(T^2 d)$ via the sequence compression ratio $R = B_{\\mathrm{UTF8}} / N_{\\mathrm{tokens}}$. Too small a vocabulary (e.g., raw 256 bytes) leaves sequence length $4\\times$–$5\\times$ longer, inflating quadratic attention cost by $16\\times$–$25\\times$ and forcing early layers to waste capacity re-assembling morphemes; too large a vocabulary ($|V| > 256\\text{k}$) balloons the unembedding matrix, fragments training counts across rare subwords ("under-trained tokens"), and turns the final linear projection into a memory-bandwidth bottleneck.',
        'Early NLP systems tried word-level vocabularies capped at the top 50k–100k types, collapsing every unseen inflected word, identifier, or typo into a single `<unk>` sink that irreversibly destroyed information. Character-level models solved open-vocabulary coverage only to trigger massive sequence bloat and brittle cross-script handling across Unicode’s 150,000+ code points. Byte-Level BPE (popularized by GPT-2 and standardized in GPT-4, Llama-3, and Qwen3) elegantly resolves this dilemma by fixing the base alphabet to the 256 raw UTF-8 byte values: every possible file, emoji, Vietnamese diacritic, or corrupted binary snippet is losslessly representable with zero `<unk>` tokens, while greedy frequency merges compress high-frequency byte sequences into dense subwords.',
        'Why do naive BPE implementations fail catastrophically in real multilingual and coding workloads? First, merging across whitespace and punctuation without a regex pre-tokenizer produces pathological composite tokens (e.g., `dog.`, `dog,`, `dog!`, `dog?`) that splinter lexical statistics and break in-context generalization. Second, unconstrained digit merging creates arbitrary 1-, 2-, and 3-digit token boundaries (`1234` vs `123`+`4`), destroying right-to-left carry alignment in arithmetic. Third, training BPE greedily on an English-dominated corpus allocates most of the merge budget to English words while shattering Vietnamese UTF-8 multi-byte diacritics or Python indentation into 2–5× more tokens per byte—imposing a severe, silent "tokenization tax" on both context window capacity and compute-per-byte.'
      ],
      resources: [
        {
          ref: 'cs336_vid_tok',
          note: 'Watch the Byte-Level BPE lecture segment on UTF-8 byte encoding, GPT-4 regex pre-tokenization, and why raw character vocabularies fail across scripts.'
        },
        {
          ref: 'repo_minbpe',
          note: 'Read `minbpe/regex.py` end-to-end to see how GPT-4 pre-tokenization patterns isolate digits, contractions, and whitespace before byte-pair merging.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Examine the tokenizer-invariant evaluation metric $\\mathrm{BPB} = \\frac{N_{\\mathrm{tokens}}}{B_{\\mathrm{UTF8}}} \\cdot \\frac{\\mathcal{L}_{\\mathrm{tok}}}{\\ln 2} = \\frac{-\\sum_{t=1}^{N_{\\mathrm{tokens}}} \\ln p(x_t \\mid x_{<t})}{B_{\\mathrm{UTF8}} \\ln 2}$. The numerator $-\\sum_t \\ln p(x_t \\mid x_{<t})$ is the total negative log-likelihood in nats assigned to the entire held-out document—by Shannon’s source coding theorem, dividing by $\\ln 2$ gives the exact optimal arithmetic-coding bitstream length in bits required to compress that document using the LM’s predictive distribution. Dividing by the raw UTF-8 byte count $B_{\\mathrm{UTF8}}$ (a physical property of the text, completely independent of the tokenizer!) converts total bits into Bits-per-Byte. Notice the algebraic trap in the factored form: increasing $|V|$ shrinks $N_{\\mathrm{tokens}} / B_{\\mathrm{UTF8}}$ (fewer tokens per byte), which almost always *increases* per-token cross-entropy $\\mathcal{L}_{\\mathrm{tok}}$ because each token carries more entropy—so comparing $\\mathcal{L}_{\\mathrm{tok}}$ or token perplexity across different vocabularies is mathematically invalid!',
        'Now trace the compute and parameter terms: with tied input/output embeddings, the vocabulary table holds $|V| d$ parameters (`2|V|d` untied), and computing output logits $z_t = W_u h_t$ requires $2 |V| d$ FLOPs per token in the forward pass ($6 |V| d$ FLOPs/token across forward + backward). Compare this against the per-token Transformer backbone cost $C_{\\mathrm{body}} \\approx 6 N_{\\mathrm{non\\text{-}emb}} + 12 n_l d T$. At small model scale ($d=512, N_{\\mathrm{non\\text{-}emb}}=30\\text{M}$), expanding $|V|$ from 4k to 128k adds $65\\text{M}$ untied parameters—more than *double* the entire Transformer body! At frontier scale ($d=8192, N=70\\text{B}$), the same 128k vocab is $< 3\\%$ of parameters while slashing $T$ by 25–40% on multilingual/code text, dramatically saving both training attention FLOPs and inference KV-cache bytes.',
        'Precision and complexity of BPE training itself are equally revealing: a naive BPE trainer scanning the full corpus of length $M$ bytes for every merge step takes $O(M \\cdot |V|)$ time—completely intractable beyond a few megabytes. Pre-tokenizing into a dictionary of $U$ unique pre-tokens with multiplicities (`Counter[bytes]`, where $U \\ll M$ by Zipf’s law) plus an inverted index mapping each adjacent symbol pair `(a, b)` to the set of pre-tokens containing it—paired with a max-heap over pair counts—reduces training complexity to roughly $O(M + |V| \\log U + \\text{total affected occurrences})$. Deterministic tie-breaking (e.g., lexicographically largest byte tuple on equal frequency) is essential so two training runs on the same corpus produce bit-identical merge tables regardless of Python dict iteration order.'
      ],
      resources: [
        {
          ref: 'cs336_s1',
          note: 'Study Section 2 (Byte-Pair Encoding Tokenizer) for the exact incremental pair-count update rules, special-token handling, and BPB normalization formula.'
        },
        {
          ref: 'pku_hw1',
          note: 'Review the HW1 BPE specification on UTF-8 byte round-trip decoding (`errors="replace"` pitfalls) and deterministic lexicographic tie-breaking.'
        },
        {
          ref: 'jax_scaling_book',
          note: 'Check the Transformer FLOPs accounting chapter to verify how $6|V|d$ embedding/unembedding FLOPs trade off against sequence compression ratio $R$.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'Sennrich et al. (2016) adapted Gage’s 1994 compression heuristic into subword BPE to solve open-vocabulary neural machine translation, launching a decade in which static frequency-driven tokenization became an unchallenged front-end assumption of virtually every LLM. Yet static BPE imposes a rigid, context-blind compute allocation: it spends the exact same Transformer forward FLOPs on a completely predictable word suffix (`ing`) as on an information-dense variable name or logical pivot, while creating notorious boundary artifacts (trailing-space sensitivity, broken spelling/character arithmetic, and cross-lingual fertility skew).',
        'Pagnoni et al. (2024, Byte Latent Transformer / BLT) challenge this paradigm by eliminating static vocabularies altogether: a tiny byte-level entropy model segments the raw UTF-8 stream dynamically whenever next-byte entropy crosses a threshold, packing low-entropy runs into long patches and allocating fine-grained compute to high-entropy transitions, matched to BPE at 8B scale on FLOP-controlled scaling curves. The unresolved research tension is systems vs. algorithmic flexibility: static BPE maps trivially onto dense GPU batching, KV-cache page tables, and speculative decoding, whereas dynamic entropy patching introduces variable patch cadences, auxiliary byte-encoder/decoder latency, and harder batched serving—leaving hybrid approaches (like SuperBPE multi-word merges or byte-fallback patches) hotly contested in 2025–2026.'
      ],
      paperGuides: {
        bpe: 'Read Section 2.2 (Byte Pair Encoding) and Algorithm 1 for the original character-level merge loop with end-of-word boundary marker `</w>`, then examine Tables 1–2 (WMT15 EN→DE / EN→RU) to see why subword BPE beat rare-word dictionary backoff. Scrutinize how Sennrich’s original formulation operated over Unicode characters rather than raw UTF-8 bytes—and why byte-level initialization is needed to eliminate `<unk>` completely.',
        blt: 'Read Section 2 (Patching: Strided vs Space vs Entropy Patching, Eqs. 1–3), Section 3 (BLT Local Encoder/Decoder + Latent Global Transformer architecture), and Section 4.1 (Figure 3–4 FLOP-matched scaling laws against Llama-3 BPE). Scrutinize Table 2 and Section 4.3 closely: check where BLT’s advantage comes from larger *average* patch sizes (fewer global Transformer steps per byte) versus genuine dynamic entropy reallocation, and examine the extra latency of the small byte-level entropy model during autoregressive decoding.'
      },
      resources: [
        {
          ref: 'cs336_vid_tok',
          note: 'Review the final 15 minutes discussing tokenizer-free byte architectures (MegaByte, BLT) and why static BPE remains dominant in production serving.'
        },
        {
          ref: 'repo_minbpe',
          note: 'Compare `BasicTokenizer` vs `RegexTokenizer` in `minbpe/` to inspect how pre-tokenization eliminates cross-category merge artifacts.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'A fast, bug-free `ByteBPETokenizer` in `lmse/tokenizer/bpe.py` never operates on one flat list of millions of integer IDs during training. Instead, step 1 splits raw text strictly around `special_tokens` (so `<|endoftext|>` is *never* fragmented or merged with adjacent text), step 2 applies a GPT-4-style regex pre-tokenizer (using the `regex` package for Unicode categories `\\p{L}`, `\\p{N}`) to each non-special span, and step 3 aggregates identical UTF-8 byte chunks into a compact frequency table `word_freqs: dict[tuple[int, ...], int]`. Each merge step maintains `pair_counts[(a, b)]` and an inverted map `pair_to_words[(a, b)] -> set[int]` of word IDs containing that pair.',
        'The classic algorithmic trap during training is **repeated-symbol overlap drift** (e.g., `aaaa` = `(97, 97, 97, 97)`): a naive sliding window counts 3 adjacent `(97, 97)` pairs, whereas greedy left-to-right merging produces `(new_id, new_id)` (only 2 replacements!). If you naively decrement `pair_counts` around merged sites without accounting for overlapping identical symbols, `pair_counts` becomes negative or diverges from true counts, silently corrupting merge order! The cleanest invariant-preserving pattern is: for each affected word ID in `pair_to_words[best_pair]`, subtract *all* adjacent pair contributions of the old symbol tuple (weighted by `freq`), rewrite the tuple strictly left-to-right replacing disjoint occurrences of `best_pair`, and add *all* adjacent pair contributions of the new symbol tuple.',
        'At inference (`encode`), never scan all `vocab_size` merges linearly per pre-token ($O(|V| \\cdot L)$); instead look up the *lowest merge rank* among pairs currently present in the pre-token (`min(pairs, key=lambda p: self.merges.get(p, inf))`), which scales with pre-token length rather than vocabulary size, and memoize hot pre-tokens with an LRU cache. At `decode`, concatenate the raw `bytes` values for all token IDs first and call `.decode("utf-8", errors="replace")` *once* at the end—decoding token-by-token corrupts multi-byte UTF-8 sequences (like Vietnamese `ệ` or 4-byte emoji) that were split across two BPE tokens! Debug with property-based round-trip tests on NFD/NFC Vietnamese text, ZWJ emoji, mixed CRLF/tabs, and adjacent special tokens.'
      ],
      fullSnippet: `import math
from collections import Counter, defaultdict
import regex as re

GPT4_PAT = re.compile(
    r"""'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"""
)


def _merge_tuple(seq: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out, i, n = [], 0, len(seq)
    a, b = pair
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class ByteBPETokenizer:
    def __init__(self, special_tokens: list[str] | None = None):
        self.special_tokens: dict[str, int] = {}
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._init_specials = list(special_tokens or [])

    def train(self, texts, vocab_size: int) -> None:
        assert vocab_size >= 256 + len(self._init_specials)
        num_merges = vocab_size - 256 - len(self._init_specials)
        word_counts: Counter[tuple[int, ...]] = Counter()
        for doc in texts:
            for chunk in GPT4_PAT.findall(doc):
                word_counts[tuple(chunk.encode("utf-8"))] += 1

        words = list(word_counts.keys())
        freqs = [word_counts[w] for w in words]
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wid, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                pair_words[p].add(wid)

        for step in range(num_merges):
            if not pair_counts:
                break
            # Deterministic tie-break: highest count, then lexicographically largest byte pair
            best = max(pair_counts.items(), key=lambda kv: (kv[1], self.vocab[kv[0][0]], self.vocab[kv[0][1]]))[0]
            if pair_counts[best] <= 0:
                break
            new_id = 256 + step
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            for wid in list(pair_words.pop(best, ())):
                old_w, f = words[wid], freqs[wid]
                for p in zip(old_w, old_w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    pair_words[p].discard(wid)
                new_w = _merge_tuple(old_w, best, new_id)
                words[wid] = new_w
                for p in zip(new_w, new_w[1:]):
                    pair_counts[p] += f
                    pair_words[p].add(wid)

        for idx, tok in enumerate(self._init_specials):
            tid = 256 + len(self.merges) + idx
            self.special_tokens[tok] = tid
            self.vocab[tid] = tok.encode("utf-8")

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    @staticmethod
    def bits_per_byte(total_nll_nats: float, raw_utf8_bytes: int) -> float:
        return total_nll_nats / (raw_utf8_bytes * math.log(2.0))`,
      resources: [
        {
          ref: 'cs336_s1',
          note: 'Benchmark your trainer against Assignment 1’s timing and merge-order reference fixtures on TinyStories and OpenWebText slices.'
        },
        {
          ref: 'repo_minbpe',
          note: 'Compare your `encode` lowest-rank merge loop against `RegexTokenizer._encode_chunk` for exact merge-priority correctness.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant across the $|V| \\in \\{4\\text{k}, 16\\text{k}, 32\\text{k}\\}$ ablation: the exact raw UTF-8 byte corpus (train and held-out EN, VI, and Python validation splits), the exact **total training FLOPs** $C = \\sum_{\\mathrm{steps}} B_{\\mathrm{tok}} \\cdot (6 N_{\\mathrm{non\\text{-}emb}} + 6 |V| d_{\\mathrm{eff}} + 12 n_l d T)$ (adjusting total optimizer steps—*not* holding steps constant!—so larger vocabularies pay for their extra unembedding FLOPs while benefiting from fewer tokens per byte), batch size in bytes (approximate token count scaled by compression ratio $R$), and identical AdamW/LR schedule.',
        'Run in sequence: (1) train all three BPE tokenizers on the identical mixed EN/VI/Code train slice and measure fertility (tokens/UTF-8 byte) per language; (2) run round-trip and special-token isolation assertions; (3) train the three FLOP-matched models for the exact compute budget. Check step-50 telemetry: confirm initial per-token CE matches $\\ln |V|$ (`8.32`, `9.70`, `10.40` nats for 4k/16k/32k) while initial **BPB** immediately reveals compression differences; verify that every token ID in `0..|V|-1` is in-bounds and that held-out evaluation accumulates exact `sum(ce_tok)` divided by the exact same `raw_utf8_bytes` constant across all three runs. Healthy convergence shows EN BPB `< 1.4` and VI/Code BPB dropping steadily; a broken run shows VI BPB stagnating 20–40% above EN due to English-only tokenizer training or an inverted BPB trend caused by normalizing by token count instead of byte count.'
      ],
      resources: [
        {
          ref: 'pku_pdf_dataprep',
          note: 'Check the tokenization fertility and multilingual compression-ratio slides to establish expected EN vs CJK/VI tokens-per-byte targets.'
        },
        {
          ref: 'thu_a1a',
          note: 'Review Qwen3’s 151k vocabulary setup in Assignment 1A to see how modern multilingual tokenizers size `vocab_size` relative to model width.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in tokenization papers is **matching token count instead of raw byte/FLOP budget**. Suppose Tokenizer B compresses text 1.4× better than Tokenizer A. If an author trains both models for "10M tokens," Model B actually sees 1.4× more unique training bytes of text *and* pays higher unembedding FLOPs per token, completely confounding data exposure with architectural compression efficiency! Conversely, if an author holds validation perplexity per token as the metric, the coarser tokenizer looks artificially worse even when its true compression (BPB) is strictly superior. An ACL/ICLR reviewer immediately checks two equations: were all models matched on *total training FLOPs including the $6|V|d$ embedding/unembedding term*, and were all held-out losses normalized by the exact same raw UTF-8 byte count?',
        'A second frequent confound is **context-window leakage across tokenizers**: fixing sequence length at `T = 512` tokens gives the higher-fertility (coarser) tokenizer a 1.4× longer effective character/byte context window during evaluation, which unfairly lowers its BPB on long-range dependencies even if the underlying representations are identical! To survive adversarial review, a tokenization study must report: (1) FLOP-matched training curves with exact embedding/softmax FLOPs included, (2) byte-length-matched evaluation windows (or sliding-window BPB with fixed byte stride), and (3) a downstream diagnostic (such as 4-digit addition or code indentation completion) proving that higher compression did not silently destroy fine-grained symbol manipulation.'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Consult the controlled-baseline guidelines on matching compute and evaluation context budgets when comparing discrete preprocessing pipelines.'
        },
        {
          ref: 'mit_1805',
          note: 'Apply paired per-document bootstrap testing on byte-normalized NLL differences so multilingual BPB gains are verified with 95% confidence intervals.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day tokenizer fairness and compression prototype inside `lmse-lab/` testing **temperature-reweighted multilingual BPE** against standard frequency BPE and **SuperBPE-style cross-whitespace curriculum** (allowing cross-whitespace merges only for the final 20% of merges). Add a `domain_weights` parameter to `ByteBPETokenizer.train()` in `lmse/tokenizer/bpe.py` that scales pre-token counts by $p_k^{\\tau - 1}$ (e.g., $\\tau = 0.5$ square-root smoothing across EN/VI/Python shards) and a `superbpe_fraction` flag that switches regex boundary rules after 80% of merges.',
        'Pre-register your falsification criterion in `experiments/s02_tokenizer_parity/README.md`: temperature-reweighted BPE succeeds if it cuts Vietnamese tokens-per-byte by $\\ge 20\\%$ and lowers FLOP-matched Vietnamese BPB by $\\ge 0.04$ bits/byte while degrading English BPB by $\\le 0.01$ bits/byte; SuperBPE succeeds if its sequence-length reduction translates into lower FLOP-matched held-out BPB *without* dropping synthetic 3-digit addition accuracy by more than 5%. Run the 3-way FLOP-matched comparison on `toy_ckpt` (3 seeds, ~45 min total) and save the winning multilingual tokenizer as the frozen `bpe_tokenizer` artifact for Week 2.'
      ],
      resources: [
        {
          ref: 'cs336_vid_tok',
          note: 'Revisit the BPE pitfalls segment (trailing whitespace, numbers, cross-lingual fertility) to select diagnostic stress prompts for your falsification suite.'
        },
        {
          ref: 'pku_hw1',
          note: 'Reuse HW1’s multilingual edge-case test strings to validate lossless decoding across your modified BPE variants.'
        }
      ]
    }
  },

  3: {
    stage1: {
      commentary: [
        'Self-attention replaces recurrent sequential state propagation with direct $O(1)$ path-length routing between any pair of tokens, but that architectural freedom comes with two coupled dynamical instabilities: **attention entropy collapse** inside each head and **residual variance/gradient imbalance** across depth. Inside scaled dot-product attention, dividing $Q K^\\top$ by $\\sqrt{d_k}$ only stabilizes logit variance at initialization under the i.i.d. unit-variance assumption. Once optimization begins, gradient steps align $W_Q$ and $W_K$ along high-signal semantic directions and inflate their spectral norms; $q_i^\\top k_j / \\sqrt{d_k}$ grows quadratically with weight scale, pushing softmax distributions into near-one-hot spikes whose entropy $H(p_i) \\to 0$ and whose Jacobian $\\operatorname{diag}(p_i) - p_i p_i^\\top$ collapses toward zero.',
        'Across depth, the original Transformer (Vaswani et al., 2017) used **Post-Norm** ($x_{\\ell+1} = \\mathrm{LN}(x_\\ell + F_\\ell(x_\\ell))$). Differentiating through $L$ sequential LayerNorms multiplies backward gradients by $L$ projection Jacobians that attenuate the identity skip path; near initialization, top-layer gradients are $O(1)$ while bottom-layer gradients explode or vanish unless carefully nursed by a long learning-rate warmup. Switching to **Pre-Norm** ($x_{\\ell+1} = x_\\ell + F_\\ell(\\mathrm{RMSNorm}(x_\\ell))$) restores a clean additive identity highway $\\frac{\\partial x_L}{\\partial x_0} = I + \\sum_\\ell \\frac{\\partial F_\\ell}{\\partial x_\\ell}$, making 32–128 layer models trainable out of the box—yet Pre-Norm introduces its own pathology: because every block adds an $O(1)$ residual update onto the skip stream, $\\|x_\\ell\\|_2$ grows roughly as $\\sqrt{\\ell}$, diluting the relative contribution $\\|F_\\ell(\\mathrm{RMSNorm}(x_\\ell))\\| / \\|x_\\ell\\| \\propto 1/\\sqrt{\\ell}$ in deep layers ("deep representation collapse").',
        'Why do naive stabilizers fail? Simply lowering the learning rate or cranking up weight decay slows convergence across the entire network to rescue just 1–2 runaway attention heads. Adding LayerNorm *before* attention (`Pre-Norm`) normalizes the *input* $x_\\ell$ to unit RMS, NOT the projected queries $Q = x_\\ell W_Q$ and keys $K = x_\\ell W_K$—so $W_Q$ and $W_K$ can still grow unboundedly and trigger entropy collapse! **QK-Norm** (Dehghani et al., 2023; adopted in Qwen3, Gemma-3, OLMo-2) normalizes $Q$ and $K$ directly per head *after* projection, constraining attention logits geometrically onto a bounded hypersphere independent of weight-norm drift while preserving the identity gradient highway.'
      ],
      resources: [
        {
          ref: 'pku_pdf_transformer',
          note: 'Study the Pre-Norm vs Post-Norm gradient-flow derivation and multi-head projection shapes in Kun Yuan’s Transformer lecture slides.'
        },
        {
          ref: 'lilian_transformer',
          note: 'Read the Attention Stability & Normalization section comparing Post-LN, Pre-LN, RMSNorm, and QK-Norm across modern LLM families.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Inspect the QK-Norm causal attention operator $\\mathrm{Attn}(Q, K, V) = \\operatorname{softmax}\\!\\left(\\frac{\\mathrm{RMSNorm}_Q(Q)\\,\\mathrm{RMSNorm}_K(K)^\\top}{\\sqrt{d_k}} + M_{\\mathrm{causal}}\\right) V$. Each head maps $x \\in \\mathbb{R}^{T \\times d}$ into $Q, K, V \\in \\mathbb{R}^{T \\times d_k}$. Applying $\\mathrm{RMSNorm}(u) = \\frac{u}{\\sqrt{\\frac{1}{d_k}\\sum_{r=1}^{d_k} u_r^2 + \\varepsilon}} \\odot \\gamma$ *per head* along the final `d_k` dimension pins $\\|\\tilde{q}_i\\|_2 \\approx \\|\\gamma_Q\\|_2$ and $\\|\\tilde{k}_j\\|_2 \\approx \\|\\gamma_K\\|_2$. By Cauchy–Schwarz, the pre-softmax attention logit is strictly bounded by $|\\tilde{q}_i^\\top \\tilde{k}_j| / \\sqrt{d_k} \\le \\frac{\\|\\gamma_Q\\|_2 \\|\\gamma_K\\|_2}{\\sqrt{d_k}}$. Geometrically, QK-Norm replaces unbounded Euclidean dot products with learnable-temperature **cosine similarity** on the $d_k$-sphere; note that if $\\gamma_Q, \\gamma_K$ are initialized to $\\mathbf{1}$, the worst-case maximum logit is $\\sqrt{d_k}$ (e.g., $8.0$ for $d_k=64$, $11.3$ for $d_k=128$)—high enough for sharp retrieval yet immune to runaway weight norms.',
        'Trace the causal mask $M_{\\mathrm{causal}}$ ($0$ for $j \\le i$, $-\\infty$ for $j > i$): adding $M_{\\mathrm{causal}}$ strictly *before* softmax sets $e^{-\\infty} = 0$ so future keys contribute zero mass to both the numerator and the partition denominator $Z_i = \\sum_{j \\le i} e^{s_{ij}}$. Compute complexity is $O(B H T^2 d_k)$ FLOPs for the $Q K^\\top$ and $P V$ GEMMs plus $O(B T d^2)$ for the four linear projections ($W_Q, W_K, W_V, W_O$), with naive materialized attention matrix memory $O(B H T^2)$—which becomes the dominant VRAM bottleneck at $T \\ge 4096$ (motivating Week 8’s FlashAttention tiling).',
        'Precision details in `RMSNorm` and attention softmax are decisive in BF16/FP16. Computing `x.pow(2).mean(-1)` directly in FP16 overflows whenever $|x_i| > 256$ ($256^2 = 65536 > \\text{FP16 max}$), and even in BF16 summing $d=4096$ squared terms loses low-order bits via mantissa truncation, introducing noisy backward variance gradients. Always upcast `x` to `torch.float32` inside `RMSNorm` before squaring and taking `torch.rsqrt(mean_sq + eps)`, multiply by the FP32 gain $\\gamma$, and cast back to the residual dtype. Similarly, compute attention softmax in FP32 (`logits.float().softmax(-1).to(v.dtype)`) so small attention weights across long contexts do not round prematurely to zero.'
      ],
      resources: [
        {
          ref: 'pku_pdf_mixed',
          note: 'Review the normalization-in-FP32 slides detailing why variance/RMS reductions must never accumulate in FP16 or BF16.'
        },
        {
          ref: 'cs336_s1',
          note: 'Check the exact `RMSNorm` and `scaled_dot_product_attention` equations and FP32 upcasting tests in Assignment 1.'
        },
        {
          ref: 'qwen3_tech',
          note: 'Inspect Qwen3’s architecture section confirming per-head QK-Norm (`RMSNorm` over `head_dim`) and removal of QKV biases.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'Vaswani et al. (2017) established the Multi-Head Self-Attention block with $1/\\sqrt{d_k}$ scaling and Post-Norm LayerNorm, implicitly assuming that small-scale models ($L=6, d=512$) trained with careful warmup would keep attention scores well-conditioned. As models scaled 1000× in depth and width, Xiong et al. (2020) proved Pre-Norm stabilizes initialization gradients, while Dehghani et al. (2023, ViT-22B) diagnosed a distinct failure mode that Pre-Norm could not fix: attention logit growth driving entropy collapse and training divergence. Introducing QK-Norm unlocked 22B vision Transformers and quickly migrated into frontier LLMs—becoming standard in Gemma-2/3, OLMo-2, and Qwen3.',
        'Yet a subtle 2025–2026 debate persists around **what QK-Norm trades away at ultra-long context** and how to fix Pre-Norm’s deep-layer dilution simultaneously. Because QK-Norm bounds maximum cosine similarity by $\\sqrt{d_k}$ (times learned $\\gamma$ scale), a needle-in-a-haystack head trying to pick 1 token out of $10^6$ distractors needs log-odds $\\ge \\ln(10^6) \\approx 13.8$: if weight decay shrinks $\\gamma_Q, \\gamma_K$ or $d_k=64$ ($\sqrt{d_k}=8$), the head mathematically *cannot* focus sharply without inflating $\\gamma$! Meanwhile, OLMo-2 and Gemma-3 adopt **Peri-LN / Sandwich-Norm** (adding a second RMSNorm on sublayer outputs before adding back to the residual stream) to curb Pre-Norm’s $\\sqrt{\\ell}$ variance growth without losing the skip highway.'
      ],
      paperGuides: {
        attention: 'Read Section 3.2.1 (Scaled Dot-Product Attention, Eq. 1 and Footnote 4 on the $\\sqrt{d_k}$ variance argument) and Section 3.2.2 (Multi-Head Attention). Scrutinize Footnote 4’s independence assumption ($q_r, k_r$ independent, mean 0, var 1): ask exactly what happens after 1,000 steps of AdamW when $q$ and $k$ become positively correlated and their norms triple.',
        qknorm_vit: 'Read Section 2.1 (QK-Normalization) and Figure 2–3 showing attention-entropy collapse immediately preceding training loss divergence at 22B scale. Scrutinize how ViT-22B applies LayerNorm across `d_k` per head (before RoPE/dot-product) and evaluate whether QK-Norm alone fixes instability or still depends on removing bias terms and tuning Adam $\\beta_2$.'
      },
      resources: [
        {
          ref: 'repo_modded_nanogpt',
          note: 'Inspect `train_gpt.py` to see real-world QK-Norm (`F.rms_norm(q, (q.size(-1),))`) and value-residual patterns that dramatically speed up GPT-2 pretraining.'
        },
        {
          ref: 'thu_a1a',
          note: 'Review Qwen3’s `Qwen3Attention` specification in Assignment 1A confirming exact placement of QK-Norm *before* RoPE.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'Design `SequenceMixer` in `lmse/model/attention.py` as the permanent pluggable abstraction for the entire curriculum: every sequence-mixing block—dense GQA/MHA now, MLA in Week 5, and Gated DeltaNet/TTT in Week 17—implements `forward(x, pos_ids, kv_cache=None, attn_mask=None) -> tuple[torch.Tensor, Any]`. Inside `CausalSelfAttention`, input `x` has shape `(B, T, d_model)`. Separate linear projections `q_proj`, `k_proj`, `v_proj` (matching HuggingFace Qwen2.5/Qwen3 naming so the Week 10 HF Weight Bridge maps cleanly with zero weight slicing headaches!) produce `(B, T, H*d_k)` and `(B, T, H_kv*d_k)`, which reshape and transpose to `(B, H, T, d_k)` and `(B, H_kv, T, d_k)`.',
        'Observe the **per-head QK-Norm ordering invariant**: `RMSNorm(head_dim)` MUST normalize over the last dimension `d_k` of `(B, H, T, d_k)` (or `(B, T, H, d_k)`), *never* over the flattened `H * d_k` hidden dimension—otherwise a single high-norm head suppresses all other heads’ logits! Furthermore, QK-Norm commutes with orthogonal RoPE rotations ($\\|R_m q\\|_2 = \\|q\\|_2$) only when $\\gamma = \\mathbf{1}$; with learnable elementwise gain $\\gamma$, standard Qwen3/Gemma-3 applies `q_norm` and `k_norm` strictly **before** RoPE so $\\gamma$ acts in the canonical feature basis rather than a position-rotated basis.',
        'Two subtle memory and causality bugs appear frequently in custom attention code. First, when using GQA (`H_kv < H`), expanding `k, v` via `repeat_interleave` allocates a full `(B, H, T, d_k)` copy in HBM; prefer `expand` over a broadcast group axis `(B, H_kv, 1, T, d_k)` or pass `enable_gqa=True` in `F.scaled_dot_product_attention` when benchmarking. Second, never construct a `float("-inf")` mask and add it to padded rows where *every* key is masked (`all(-inf)` causes `softmax` to return `NaN`, poisoning the whole batch via backward pass!). Verify causality with a strict adversarial unit test: perturb `x[:, -1, :]` by `+100.0` and assert `(out_orig[:, :-1, :] - out_pert[:, :-1, :]).abs().max() == 0.0` in FP32.'
      ],
      fullSnippet: `from abc import ABC, abstractmethod
from typing import Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms * self.weight.float()).to(x.dtype)


class SequenceMixer(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,                      # (B, T, D)
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_cache: Any = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any]:
        ...


class CausalSelfAttention(SequenceMixer):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None, qk_norm: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        assert d_model % n_heads == 0 and n_heads % self.n_kv_heads == 0
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()

    def forward(self, x, cos_sin=None, kv_cache=None, attn_mask=None):
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if cos_sin is not None:
            cos, sin = cos_sin  # broadcastable to (1, 1, T, head_dim // 2)
            q1, q2 = q.chunk(2, dim=-1); q = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
            k1, k2 = k.chunk(2, dim=-1); k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        if kv_cache is not None:
            k, v = torch.cat([kv_cache[0], k], dim=2), torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        Tk = k.size(2)
        if attn_mask is not None:
            scores = scores + attn_mask
        elif T > 1:
            causal = torch.triu(torch.ones(T, Tk, device=x.device, dtype=torch.bool), diagonal=Tk - T + 1)
            scores = scores.masked_fill(causal, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v.float()).to(x.dtype).transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out), new_cache`,
      resources: [
        {
          ref: 'thu_a1a',
          note: 'Verify your `q_proj/k_proj/v_proj/o_proj` and `q_norm/k_norm` module naming against Assignment 1A’s Qwen3 decoder skeleton.'
        },
        {
          ref: 'cs336_s1',
          note: 'Run the causality perturbation test and RMSNorm FP32-precision invariance checks specified in Assignment 1.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant across the 9 runs (3 architectures × 3 peak LRs): a 12-layer causal decoder (`d=384, H=6, d_k=64`, ~22M params), frozen `bpe_tokenizer`, identical corpus shard and seed, `2,000` optimizer steps (`16,384` tokens/step = 32.8M tokens), 100-step linear warmup + cosine decay, `weight_decay=0.1` excluded on 1D norms, and `z_loss_coef=1e-4`. Compare `{Post-Norm, Pre-Norm (no QK-Norm), Pre-Norm + QK-Norm}` across peak learning rates $\\eta \\in \\{3\\times 10^{-4}, 10^{-3}, 3\\times 10^{-3}\\}$, and run a fourth quick sanity check of Post-Norm *without* warmup to verify its initialization gradient trap directly.',
        'At step 50, record layerwise telemetry for layers $\\ell \\in \\{0, 5, 11\\}$: `grad_norm(layer_l)`, residual stream RMS `rms(x_l)`, relative update ratio `rms(F_l) / rms(x_l)`, `max_attn_logit`, and **minimum** head entropy $\\min_h H(p_h) = \\min_h \\mathbb{E}_i[-\\sum_j p_{ij} \\log p_{ij}]$ (measured at token positions $i \\ge 64$ so early-position low entropy $H \\le \\ln i$ does not pollute the metric!). Healthy Pre-Norm + QK-Norm at $\\eta=3\\times 10^{-3}$ keeps `max_attn_logit < 12.0`, `min_head_entropy > 0.8` nats, and balanced layerwise gradient norms; broken Pre-Norm without QK-Norm at $\\eta=3\\times 10^{-3}$ typically shows `max_attn_logit` surging past `25–50` on 1–2 heads and `min_head_entropy` crashing below `0.15` nats before loss spikes, while Post-Norm shows a $5\\times$–$10\\times$ gradient attenuation between layer 11 and layer 0 early in training.'
      ],
      resources: [
        {
          ref: 'pku_pdf_transformer',
          note: 'Compare your empirical layerwise gradient-norm ratio (`grad_l0 / grad_l11`) against the theoretical Pre-Norm vs Post-Norm plots in Kun Yuan’s slides.'
        },
        {
          ref: 'repo_modded_nanogpt',
          note: 'Check how the speedrun repo logs attention logit scales and residual stream norms to detect instability early.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in normalization-scheme comparisons (Post-Norm vs Pre-Norm vs QK-Norm vs Peri-LN) is **asymmetric hyperparameter tuning and un-normalized entropy reporting**. Papers routinely disable LR warmup (crippling Post-Norm unfairly) or evaluate all methods at a single aggressive LR chosen to break Pre-Norm, then claim QK-Norm "improves perplexity by 0.15" when in reality Pre-Norm at its own optimal LR matches QK-Norm! Worse, reporting *mean* attention entropy averaged across all layers and heads completely masks entropy collapse, because 1 collapsed head (`H = 0.02`) averaged with 71 healthy heads (`H = 2.8`) barely nudges the mean from `2.80` to `2.76` even though that single head triggers catastrophic gradient spikes.',
        'An ICLR/NeurIPS reviewer will also probe **weight-decay interaction with QK-Norm gains $\\gamma_Q, \\gamma_K$** and **initialization scale parity**. Applying decoupled weight decay to `q_norm.weight` shrinks $\\|\\gamma\\|$ toward zero, artificially capping attention sharpness and crippling long-range copy/induction heads; conversely, omitting `1/sqrt(2L)` output-projection residual scaling hurts Pre-Norm depth stability at $L \\ge 16$. A bullet-proof evaluation reports: (1) the full LR-vs-BPB sensitivity curve for every variant (showing both peak stable LR and best achievable BPB), (2) the 1st-percentile / minimum head attention entropy evaluated strictly at positions $i \\ge 64$, and (3) a synthetic associative-recall (MQAR) probe verifying that QK-Norm did not sacrifice sharp retrieval.'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Use the baseline-fairness rubric to audit whether Post-Norm received proper warmup and independent LR tuning.'
        },
        {
          ref: 'anthropic_framework',
          note: 'Check how induction heads rely on sharp single-token attention spikes, motivating an MQAR/induction check alongside perplexity when evaluating QK-Norm.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day depth-stability prototype inside `lmse-lab/` testing **Peri-LN** ($x_{\\ell+1} = x_\\ell + \\mathrm{RMSNorm}_{\\mathrm{post}}(F_\\ell(\\mathrm{RMSNorm}_{\\mathrm{pre}}(x_\\ell)))$, inspired by OLMo-2 / Gemma-3) plus **learnable per-head attention temperature** $\\tau_h$ on QK-Norm (`scores = tau_h * q_hat @ k_hat.T`) inside a 16-layer `TransformerLM` (`d=256, H=4, L=16`). Implement `norm_style in {"pre_ln", "peri_ln"}` and `learnable_qk_temp: bool` as clean config switches on `CausalSelfAttention` and `TransformerBlock` without breaking the `SequenceMixer` signature.',
        'Pre-register two falsifiable predictions in `experiments/s03_norm_geometry/README.md`: (1) Peri-LN flattens the layerwise relative-update curve $\\|\\Delta h_\\ell\\|_2 / \\|h_\\ell\\|_2$ across layers $1 \\dots 16$ (preventing the $1/\\sqrt{\\ell}$ decay seen in Pre-LN) and reduces final validation BPB at equal peak LR; (2) learnable per-head temperature $\\tau_h$ recovers sharp attention on a 512-token Multi-Query Associative Recall (MQAR) synthetic probe whenever fixed $\\gamma=1$ QK-Norm hits its $\\sqrt{d_k}$ logit ceiling, while still preventing divergence at $\\eta=3\\times 10^{-3}$. Run 3 seeds (~40 min on 1 GPU) and record layerwise $\\|\\Delta h_\\ell\\|/\\|h_\\ell\\|$ and MQAR accuracy curves.'
      ],
      resources: [
        {
          ref: 'gemma3_tech',
          note: 'Verify Gemma-3’s exact Pre+Post sublayer RMSNorm placement (4 norms per block) before implementing `peri_ln`.'
        },
        {
          ref: 'repo_modded_nanogpt',
          note: 'Inspect scalar residual-mix and QK-scale patterns for clean PyTorch implementation idioms with zero extra kernel overhead.'
        }
      ]
    }
  },

  4: {
    stage1: {
      commentary: [
        'Attention is inherently a set operation: permuting the input tokens permutes the outputs identically unless positional geometry is injected. Ideally, the attention score between query position $m$ and key position $n$ should depend *only* on relative displacement $m - n$ (translation equivariance of local syntax and induction patterns), while never materializing an $O(L^2)$ relative-bias matrix and remaining seamlessly compatible with cached autoregressive key-value states. Learned absolute positional embeddings fail at token $L_{\\mathrm{train}} + 1$ because no embedding vector even exists beyond the training window; additive sinusoidal embeddings pollute value representations with positional noise and break pure relative dot-product structure once mixed through nonlinear MLP layers.',
        'Rotary Position Embedding (RoPE, Su et al., 2021) solves this by acting *multiplicatively* on $Q$ and $K$ through an orthogonal block-diagonal rotation matrix $R_m \\in SO(d_k)$ composed of $d_k / 2$ planar 2D rotations with geometrically spaced angular frequencies $\\theta_j = \\theta_{\\mathrm{base}}^{-2j/d_k}$. Because orthogonal matrices satisfy $R_m^\\top R_n = R_{n-m}$, the inner product $\\langle R_m q, R_n k \\rangle$ depends purely on $n - m$ while preserving exact Euclidean norms $\\|R_m q\\|_2 = \\|q\\|_2$—and because $R_n k_n$ depends only on token $n$’s own absolute index, post-RoPE keys can be stored once in the KV cache and reused across all future decoding steps without recomputation.',
        'Yet raw RoPE fails dramatically when extrapolating past $L_{\\mathrm{train}}$ (perplexity explodes from $\\sim 15$ to $> 1000$ within a few hundred extra tokens). The physical reason is a multi-scale Fourier phase mismatch: high-frequency pairs ($j \\approx 0$, wavelength $\\lambda_0 = 2\\pi \\approx 6.3$ tokens) complete hundreds of full cycles inside $L_{\\mathrm{train}}$, so their phases are thoroughly observed, whereas low-frequency pairs ($j \\approx d_k/2$, wavelength $\\lambda \\approx 2\\pi \\theta_{\\mathrm{base}} \\approx 62{,}832$) sweep only a tiny arc during training—stepping beyond $L_{\\mathrm{train}}$ rotates them into completely unseen phase quadrants where learned $Q, K$ weights produce wild spurious dot products! Naive Linear Position Interpolation (PI, $m \\mapsto m/s$) fixes low frequencies only by squashing high frequencies by $1/s$, blurring adjacent-token discrimination. NTK-aware scaling and **YaRN** (Peng et al., 2024) resolve this by leaving high-frequency dimensions untouched while smoothly interpolating only the low-frequency dimensions whose wavelengths exceed $L_{\\mathrm{train}}$.'
      ],
      resources: [
        {
          ref: 'lilian_transformer',
          note: 'Read the Rotary Position Embedding (RoPE) and Long-Context Extrapolation sections for the geometric intuition behind 2D frequency planes and NTK scaling.'
        },
        {
          ref: 'pku_pdf_transformer',
          note: 'Review the positional-encoding comparison slides (Absolute vs Relative/ALiBi vs RoPE) and the SwiGLU FFN dimension ratio $d_{ff} \\approx \\frac{8}{3}d$.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Verify the complex-plane identity $\\langle R_m q, R_n k \\rangle = \\operatorname{Re} \\sum_{j=0}^{d_k/2 - 1} q^{(j)} \\bar{k}^{(j)} e^{i(m-n)\\theta_j}$ where $q^{(j)} = q_{a_j} + i q_{b_j} \\in \\mathbb{C}$ and $\\theta_j = \\theta_{\\mathrm{base}}^{-2j/d_k}$. Each frequency index $j$ acts like a clock hand spinning at angular velocity $\\theta_j$ radians per token, with spatial wavelength $\\lambda_j = 2\\pi / \\theta_j$. Note an essential architectural subtlety: whether you pair adjacent coordinates $(2j, 2j+1)$ (interleaved, as in the RoFormer paper) or split-half coordinates $(j, j + d_k/2)$ (as in HuggingFace Llama/Qwen) is an *orthogonal basis permutation*—mathematically identical when training from scratch, **but completely incompatible when loading pretrained weights**! Using split-half pairing `(x[..., :d/2], x[..., d/2:])` now guarantees seamless weight transfer in Week 10’s HF Weight Bridge.',
        'Now dissect every term in the YaRN frequency ramp: for context extension factor $s = L_{\\mathrm{test}} / L_{\\mathrm{train}}$, compute the number of full rotations completed during pretraining $r_j = L_{\\mathrm{train}} / \\lambda_j = \\frac{L_{\\mathrm{train}} \\theta_j}{2\\pi}$. The piecewise-linear ramp $\\gamma(r_j) = \\operatorname{clamp}\\!\\left(\\frac{r_j - \\alpha}{\\beta - \\alpha}, 0, 1\\right)$ (typically $\\alpha=1, \\beta=32$) partitions the $d_k/2$ frequency planes into three physical regimes: (1) $r_j \\ge \\beta$ ($\\gamma=1$): high-frequency local clocks keep raw $\\theta_j$, preserving crisp 1-token syntactic resolution; (2) $r_j \\le \\alpha$ ($\\gamma=0$): slow global clocks that never completed even 1 cycle in training are linearly scaled to $\\theta_j / s$, keeping all angles inside the trained arc; (3) $\\alpha < r_j < \\beta$: smooth linear interpolation avoids spectral discontinuities. Finally, YaRN scales pre-softmax attention logits by $1/t$ via $\\sqrt{1/t} = 0.1 \\ln s + 1$ (equivalently multiplying $q, k$ by $\\sqrt{1/t}$) to compensate for the $\\ln s$ entropy dilution caused by attending over $s\\times$ more keys.',
        'Precision and runtime complexity matter acutely for RoPE at long context ($L \\ge 32\\text{k}$). Computing `inv_freq = 1.0 / (theta_base ** (torch.arange(0, d_k, 2) / d_k))` and outer product `freqs = pos[:, None] * inv_freq[None, :]` in BF16 or FP16 is a notorious silent bug: at $m = 32{,}768$, BF16 has ULP $= 256$, which wraps `cos(m * theta_0)` into pure garbage! Always compute `inv_freq`, `freqs`, `cos`, and `sin` strictly in `torch.float32` (or `float64` before casting tables to `float32`), apply the rotation in FP32 (or cast `cos/sin` only at the final multiply after verifying FP32 angle precision), and cache the `(max_seq_len, d_k/2)` `cos/sin` buffers as non-persistent `register_buffer` tensors. Complexity is $O(B H T d_k)$ elementwise FLOPs—negligible compute, purely bandwidth-bound and trivially fusible.'
      ],
      resources: [
        {
          ref: 'cs336_s1',
          note: 'Review the RoPE, SwiGLU (`d_ff = round(8/3 d)` rounded to a multiple of 64), and full `TransformerLM` assembly specs in Assignment 1.'
        },
        {
          ref: 'thu_a1a',
          note: 'Check Assignment 1A’s exact split-half RoPE indexing and `rope_theta = 1_000_000` configuration used in Qwen3.'
        },
        {
          ref: 'pku_pdf_transformer',
          note: 'Cross-check parameter-count parity between standard `4d` GELU MLP ($8d^2$ params) and `8/3 d` SwiGLU MLP ($3 \\times \\frac{8}{3} d^2 = 8d^2$ params).'
        }
      ]
    },
    stage3: {
      synthesis: [
        'Su et al. (2021, RoFormer) gave Transformers an algebraically clean relative position mechanism that immediately displaced sinusoidal and learned absolute embeddings across Llama, PaLM, Qwen, and DeepSeek. Yet RoPE’s Achilles’ heel—catastrophic zero-shot failure beyond $L_{\\mathrm{train}}$—sparked a rapid 2023–2025 wave of frequency-engineering methods: Chen et al.’s Linear Position Interpolation (PI), bloc97’s NTK-aware base rescaling, Peng et al.’s YaRN (2024), and ABF (Adjusted Base Frequency, raising $\\theta_{\\mathrm{base}}$ from $10^4$ to $5\\times 10^5$ or $10^6$ during mid-training, as in Llama-3 and Qwen3).',
        'A deep conceptual tension now divides the 2025–2026 long-context frontier: **tuning RoPE’s spectrum vs. selectively removing RoPE altogether**. Peng et al.’s YaRN relies on empirically calibrated thresholds $(\\alpha=1, \\beta=32)$ and an empirical temperature formula $\\sqrt{1/t} = 0.1 \\ln s + 1$ fit to Llama-2’s $\\theta_{\\mathrm{base}}=10{,}000$; meanwhile, theoretical analyses show that even with YaRN or $\\theta_{\\mathrm{base}}=10^6$, high-frequency channels experience destructive interference at long range, forcing long-range retrieval heads to rely almost entirely on a handful of lowest-frequency dimensions. Consequently, frontier architectures like Llama-4 (iRoPE) and Gemma-3 (5:1 local-sliding-window vs. global attention with distinct RoPE bases) decouple local positional precision from global retrieval—suggesting uniform RoPE across all layers is an artificial bottleneck.'
      ],
      paperGuides: {
        rope: 'Read Section 3.2 (Formulation, Eqs. 11–15) for the 2D complex rotation derivation, Section 3.4.3 on RoPE’s long-term decay upper bound via Abel summation, and verify Eq. 15’s interleaved `(2j, 2j+1)` matrix structure vs. HuggingFace’s split-half permutation. Scrutinize Section 3.4.3 closely: the decay bound assumes bounded query-key differences and does *not* guarantee monotone decay for learned retrieval heads.',
        yarn: 'Read Section 3.1 (NTK-by-parts interpolation, Eqs. 16–21 defining $r(d)$, $\\gamma(r)$, and $\\theta^{\\prime}$), Section 3.2 (attention temperature $\\sqrt{1/t} = 0.1 \\ln s + 1$), and Tables 1–3 (Proof-pile / GovReport PPL + Passkey Retrieval at 64k–128k). Scrutinize Section 3.2’s temperature constant `0.1`: note that it is empirically fitted on Llama-2 rather than derived from first principles, and inspect Table 3 to see how zero-shot YaRN compares against 400-step fine-tuned YaRN.'
      },
      resources: [
        {
          ref: 'gemma3_tech',
          note: 'Inspect Gemma-3’s dual RoPE base design (`10k` for local sliding-window layers vs `1M` for global layers) as a modern evolution beyond uniform YaRN.'
        },
        {
          ref: 'qwen3_tech',
          note: 'Review Qwen3’s ABF (`theta_base = 1,000,000`) + YaRN long-context extension recipe for 32k→128k context windows.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/model/transformer.py`, build `RotaryEmbedding` alongside `SwiGLU`, `TransformerBlock`, and `TransformerLM` so `ckpt_v0` matches Qwen2.5/Qwen3’s exact module hierarchy (`embed_tokens`, `layers[i].input_layernorm`, `layers[i].self_attn`, `layers[i].post_attention_layernorm`, `layers[i].mlp.{gate_proj, up_proj, down_proj}`, `norm`, `lm_head`). Keeping these exact parameter names and split-half RoPE conventions eliminates translation debt when we build `lmse/model/hf_bridge.py` in Week 10. For `SwiGLU`, compute `d_ff = int(round((8 / 3) * d_model / 64) * 64)` (or accept explicit `intermediate_size`) so parameter count matches a classical `4 * d_model` two-matrix MLP ($3 \\times \\frac{8}{3} d^2 = 8 d^2$).',
        'Trace tensor shapes and KV-cache indexing during autoregressive decode carefully: during prefill on prompt length $T_p$, `pos_ids` is `torch.arange(0, T_p)`, producing `cos, sin` of shape `(1, 1, T_p, head_dim // 2)`. During decode step $s$ (generating 1 token at a time, $T = 1$), `past_len = kv_cache[0].size(2)` so `pos_ids` MUST be `[past_len]`, *not* `[0]`! Caching keys *after* RoPE (`R_n k_n`) means each historical key already carries its true absolute rotation $R_n$, and rotating only the newly arriving query/key by $R_{\\mathrm{past\\_len}}$ preserves exact relative angle $R_{\\mathrm{past\\_len} - n}$ against every cached key $n < \\mathrm{past\\_len}$.',
        'Watch for two subtle YaRN implementation traps. First, YaRN’s temperature factor `mscale = 0.1 * math.log(scale) + 1.0` (for `scale > 1.0`) multiplies *both* `cos` and `sin` by `mscale`—because `apply_rope` is linear in `(cos, sin)`, scaling `(cos, sin)` by $\\sqrt{1/t}$ scales both `q` and `k` by $\\sqrt{1/t}$, automatically multiplying $q^\\top k$ by $1/t$ with zero extra kernel calls inside attention! Second, remember to compute `inv_freq` and the YaRN ramp strictly in FP64/FP32 and verify two mandatory unit invariants: (a) `||R_m q||_2 == ||q||_2` (when `mscale == 1.0`) and `<R_{m+c} q, R_{n+c} k> == <R_m q, R_n k>` to `< 1e-5`, and (b) exact prefill-plus-cached-decode parity against full-sequence recomputation (`max_abs_diff < 1e-5` in FP32).'
      ],
      fullSnippet: `import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        orig_max_pos: int = 512,
        scale: float = 1.0,
        mode: str = "rope",      # "rope" | "pi" | "ntk" | "yarn"
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ):
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        self.mode = mode
        self.scale = float(scale)
        idx = torch.arange(0, head_dim, 2, dtype=torch.float64)

        if mode == "ntk" and scale > 1.0:
            eff_base = base * (scale ** (head_dim / (head_dim - 2)))
            inv_freq = 1.0 / (eff_base ** (idx / head_dim))
            mscale = 1.0
        elif mode == "pi" and scale > 1.0:
            inv_freq = (1.0 / (base ** (idx / head_dim))) / scale
            mscale = 1.0
        elif mode == "yarn" and scale > 1.0:
            base_freq = 1.0 / (base ** (idx / head_dim))
            wavelengths = 2.0 * math.pi / base_freq
            r = orig_max_pos / wavelengths  # cycles completed during pretraining
            gamma = torch.clamp((r - beta_slow) / (beta_fast - beta_slow), 0.0, 1.0)
            inv_freq = (1.0 - gamma) * (base_freq / scale) + gamma * base_freq
            mscale = 0.1 * math.log(scale) + 1.0
        else:
            inv_freq = 1.0 / (base ** (idx / head_dim))
            mscale = 1.0

        self.register_buffer("inv_freq", inv_freq.to(torch.float32), persistent=False)
        self.mscale = float(mscale)

    def forward(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pos_ids: (T,) or (B, T) -> returns cos, sin in FP32 scaled by mscale
        freqs = pos_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq  # (..., T, D/2)
        cos = torch.cos(freqs) * self.mscale
        sin = torch.sin(freqs) * self.mscale
        if cos.ndim == 2:
            cos, sin = cos[None, None, :, :], sin[None, None, :, :]
        else:
            cos, sin = cos[:, None, :, :], sin[:, None, :, :]
        return cos, sin


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))`,
      resources: [
        {
          ref: 'thu_a1a',
          note: 'Cross-check `SwiGLU` projection names (`gate_proj`, `up_proj`, `down_proj`) and `RotaryEmbedding` output shapes against Assignment 1A.'
        },
        {
          ref: 'cs336_s1',
          note: 'Run the RoPE shift-invariance and KV-cache decode parity tests before training `ckpt_v0`.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant: the `ckpt_v0` decoder (`~25M` params, `L=8, d=512, H=8, d_k=64`, Pre-Norm + QK-Norm, `theta_base=10000`), frozen `bpe_tokenizer`, and identical `L_train = 512` pretraining checkpoint. Run in exact order: (1) verify RoPE unit norm, shift invariance, and cached-decode parity on random weights; (2) train `ckpt_v0` at `L_train = 512` to clean convergence (~30M tokens); (3) evaluate **zero-shot** (`0` fine-tuning steps) at $L \\in \\{512, 1024, 2048\\}$ across `{Raw RoPE, Linear PI (s=4), NTK (s=4), YaRN (s=4)}`; (4) run an identical 200-step long-context adaptation fine-tune at `L = 2048` (same LR `1e-4`, same batches) for PI, NTK, and YaRN, then re-evaluate both position-binned BPB and synthetic Passkey Retrieval.',
        'Inspect step-50 pretraining telemetry to verify `ckpt_v0` health (`ce_loss` falling smoothly, `max_abs_logit < 15`, cached vs uncached logits `< 1e-5`), then inspect **position-binned** evaluation metrics at `L = 2048`: report BPB separately for bins `[0..512)`, `[512..1024)`, `[1024..1536)`, and `[1536..2048)`. Healthy zero-shot Raw RoPE maintains low BPB on `[0..512)` then explodes $3\\times$–$10\\times$ on `[1024..2048)`; zero-shot Linear PI degrades `[0..512)` noticeably due to high-frequency compression; zero-shot YaRN preserves `[0..512)` nearly intact while holding `[1536..2048)` finite and recovering to near-`512` BPB plus `> 85%` Passkey Retrieval accuracy after 200 adaptation steps. If zero-shot PI beats YaRN on `[0..512)`, you likely inverted `gamma` and `1 - gamma` in the YaRN ramp!'
      ],
      resources: [
        {
          ref: 'lilian_transformer',
          note: 'Compare your zero-shot vs fine-tuned perplexity curve shapes against the reference PI / NTK / YaRN extrapolation plots.'
        },
        {
          ref: 'qwen3_tech',
          note: 'Check how Qwen3 reports long-context RULER / Passkey retrieval separately from short-context perplexity to detect short-context regression.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in long-context extension papers is **averaging perplexity over the entire sequence `[0..L]` and relying on perplexity alone as a proxy for long-range retrieval**. Because autoregressive perplexity on natural prose is overwhelmingly dominated by local 100-token syntax, a model whose attention completely ignores tokens more than 512 steps back (effectively sliding-window collapse) can still post a respectable average perplexity at $L=2048$ or $32\\text{k}$! Worse, averaging `[0..2048]` dilutes catastrophic divergence on the final quartile `[1536..2048)` with healthy scores from `[0..512)`. An ICLR/NeurIPS reviewer immediately demands: (1) position-bucketed NLL/BPB curves showing the *tail* bucket `[0.75L..L]` independently, and (2) an exact long-distance retrieval benchmark (Passkey or needle-in-a-haystack across multiple needle depths) where local context provides zero signal.',
        'A second major confound is **short-context degradation hidden by omitting $L \\le L_{\\mathrm{train}}$ regression tests**. Many interpolation methods (especially aggressive Linear PI or un-tuned NTK base changes) improve $L=2048$ perplexity while quietly hurting $L=512$ accuracy by 1–3% because they blur high-frequency local attention. Similarly, comparing a 200-step fine-tuned YaRN model against a 0-step Raw RoPE baseline confounds *frequency geometry* with *extra training tokens at length 2048*. Always match adaptation tokens across PI, NTK, and YaRN, evaluate every extended model back at $L=512$, and check whether the same 200-step fine-tune on Raw RoPE fails to recover.'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Apply the evaluation-confound checklist to ensure zero-shot and fine-tuned extension regimes are never compared in the same table row.'
        },
        {
          ref: 'mit_1805',
          note: 'Compute binomial/bootstrap confidence intervals on Passkey Retrieval accuracy (e.g., 100 needle trials per depth) rather than reporting noisy 10-trial percentages.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day long-context architecture experiment inside `lmse-lab/` testing **iRoPE / NoPE interleaving** (inspired by Llama-4: disabling RoPE on every 4th layer—layers 3 and 7 of your 8-layer `ckpt_v0`) and **layer-progressive $\\theta_{\\mathrm{base}}$** (`base_l = 1000 * 10^(l / 2)`, giving bottom layers sharp local clocks and top layers ultra-long wavelengths) against uniform `theta_base=10000` + YaRN. Implement both as 10-line config switches in `lmse/model/transformer.py` (`rope_layer_schedule in {"uniform", "interleaved_nope", "progressive_base"}`).',
        'Pre-register your falsification criterion in `experiments/s04_rope_layers/README.md`: interleaved NoPE or progressive base beats uniform YaRN if it achieves higher zero-shot Passkey Retrieval at $L=2048$ (after training strictly at $L=512$) *and* matches uniform RoPE’s short-context `L=512` BPB within `0.005` bits/byte; it is falsified if removing RoPE on 25% of layers degrades `L=512` BPB by `> 0.02` or causes attention entropy spikes on global layers. Train 3 matched 25M-param models (~60 min total on 1 GPU) and plot depth-by-position Passkey heatmaps across `L=512, 1024, 2048`.'
      ],
      resources: [
        {
          ref: 'gemma3_tech',
          note: 'Review the ablation comparing 1:1 vs 5:1 local-to-global attention/RoPE layer ratios to inform your interleaved layer cadence.'
        },
        {
          ref: 'cs224n_proposal',
          note: 'Draft a compact pre-registered claim + failure-mode grid before launching the 3 comparative runs.'
        }
      ]
    }
  },

  5: {
    stage1: {
      commentary: [
        'Pretraining on raw web crawls is never sampling from the idealized distribution of human knowledge; it is sampling from an adversarial power-law duplication distribution where syndicated news templates, SEO boilerplate, cookie banners, license headers, and scraped forum footers repeat thousands of times. Under standard token-averaged cross-entropy, a document appearing $m_i$ times silently receives $m_i\\times$ gradient weight in empirical risk minimization. That distortion triggers three cascading pathologies: (1) **capacity waste & verbatim memorization**, where model weights memorize repeated boilerplate instead of learning generalizable abstractions (and suffer sharp double-descent / overfitting plateaus once effective epochs exceed $\\sim 4$); (2) **mixture corruption**, where noisy duplicated domains crowd out unique high-density STEM and code tokens; and (3) **train–evaluation contamination**, where near-duplicate paragraphs spanning train and validation/benchmark splits invalidate every scaling law and ablation claim.',
        'Why do naive deduplication fixes fail at web scale? Exact SHA-256 document hashing only catches byte-for-byte clones, missing 60–80% of real web duplicates that differ by a timestamp, URL breadcrumb, ad slot, or single whitespace edit. Conversely, computing exact pairwise Jaccard similarity over document $k$-shingles requires $O(N^2)$ comparisons—$5 \\times 10^{11}$ pairs for just $10^6$ documents, completely infeasible on CPU or GPU clusters. **MinHash + Locality-Sensitive Hashing (LSH)** resolves this scaling cliff in $O(N)$ expected time by hashing each document’s shingle set into a compact $M$-integer signature whose coordinate-wise collision probability equals exact Jaccard similarity, then banding those signatures into $b$ hash tables of $r$ rows to turn a smooth linear probability into a sharp S-curve threshold filter.',
        'Yet even textbook MinHash + LSH carries subtle failure modes discovered in 2024 web-scale curation (FineWeb, Dolma, DCLM). First, chaining pairwise LSH collisions via naive Union-Find creates **"snowball" giant connected components** where `A ~ B` and `B ~ C` transitively merge thousands of unrelated documents via generic template headers. Second, Penedo et al. (2024, FineWeb) demonstrated empirically that aggressive *global* deduplication across 100 CommonCrawl dumps can actually *underperform* per-dump deduplication when combined with educational quality filtering—because naturally recurring canonical texts (classic tutorials, standard definitions) carry higher average quality than one-off noisy web pages, so erasing all cross-dump multiplicity shifts the residual corpus toward lower-quality unique junk unless quality filtering compensates!'
      ],
      resources: [
        {
          ref: 'cs336_vid_data',
          note: 'Watch the Stanford CS336 Data lecture covering exact vs fuzzy MinHash/LSH deduplication, Bloom filters, and benchmark contamination audits.'
        },
        {
          ref: 'pku_pdf_dataprep',
          note: 'Study the CommonCrawl deduplication pipeline slides comparing exact line/doc dedup, MinHash LSH, and suffix-array substring dedup.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Begin with the empirical risk reweighting equation $w_i = \\frac{m_i n_i}{\\sum_j m_j n_j}$, where document $i$ has token length $n_i$ and corpus multiplicity $m_i$. Notice that duplication acts multiplicatively with document length: a 2,000-token boilerplate legal disclaimer repeated 50 times exerts $1{,}000\\times$ the gradient pull of a unique 100-token math proof! Hard deduplication sets $m_i \\mapsto 1$, while frequency-damped soft deduplication maps $m_i \\mapsto m_i^\\gamma$ ($\\gamma \\in (0, 1)$), smoothly interpolating between raw empirical frequency ($\\gamma=1$) and uniform unique-document weighting ($\\gamma=0$).',
        'Next, unpack the MinHash identity $\\mathbb{P}[h_m(A) = h_m(B)] = J(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}$ where $h_m(S) = \\min_{x \\in S} \\pi_m(x)$. Under a uniform random permutation $\\pi_m$ over the universe of $k$-shingles, the minimum element of $A \\cup B$ is equally likely to be any element in $A \\cup B$; it equals both $\\min \\pi_m(A)$ and $\\min \\pi_m(B)$ if and only if that global minimum happens to fall inside the intersection $A \\cap B$, which occurs with exact probability $|A \\cap B| / |A \\cup B|$. In practice we approximate $\\pi_m$ via universal linear hashing $h_m(x) = ((a_m x + b_m) \\bmod p) \\bmod 2^{64}$ using Mersenne prime $p = 2^{61} - 1$ (or `uint64` multiply-shift hashing), taking $O(M |S|)$ integer operations per document—vectorizable in NumPy/SIMD at $> 50\\text{k}$ docs/min per core.',
        'Finally, interpret the LSH band-and-row S-curve $P_{\\mathrm{LSH}}(J; b, r) = 1 - (1 - J^r)^b$ with approximate inflection point $t^* \\approx (1/b)^{1/r}$. Within a single band of $r$ independent MinHash rows, two documents collide on *all* $r$ rows with probability $J^r$ (an AND-amplification that crushes low-Jaccard noise). Across $b$ independent bands, they collide in *at least one* band with probability $1 - (1 - J^r)^b$ (an OR-amplification that boosts high-Jaccard recall). Increasing total signatures $M = b \\cdot r$ steepens the S-curve slope $\\left.\\frac{dP}{dJ}\\right|_{t^*} \\propto r \\cdot t^{*\\,-1}$, narrowing the false-positive/false-negative transition band at linear memory cost $8M$ bytes/doc. Crucially, LSH is only a **candidate generator**: always run an exact Jaccard verification pass on candidate pairs (or band-hash buckets capped at max bucket size) before merging clusters in Union-Find.'
      ],
      resources: [
        {
          ref: 'cs336_s4',
          note: 'Work through Sections 3.1–3.2 of Assignment 4 for exact MinHash signature construction, $(b, r)$ S-curve tuning, and `n`-gram decontamination specs.'
        },
        {
          ref: 'fineweb_edu',
          note: 'Inspect the FineWeb-Edu dataset card to verify how per-dump MinHash parameters (`5-grams`, `14 bands × 8 rows`, `t* ≈ 0.72`) were chosen at 15T-token scale.'
        },
        {
          ref: 'pku_pdf_dataprep',
          note: 'Check the complexity comparison between MinHash LSH ($O(N M)$ document-level) and Suffix Arrays ($O(L \\log L)$ exact substring-level) dedup.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'Lee et al. (2022) provided the first rigorous controlled evidence that deduplicating web pretraining corpora (via both exact suffix-array substring removal and MinHash LSH) simultaneously cuts verbatim memorization by up to $10\\times$, eliminates silent validation leakage, and improves perplexity per training FLOP—making global deduplication a universal dogma for 2022–2023 LLM pipelines (GPT-NeoX, Pythia, RedPajama). However, Penedo et al. (2024, FineWeb) shattered the assumption that "more global dedup is always better": across 96 CommonCrawl snapshots, global MinHash deduplication *degraded* downstream MMLU/HellaSwag scores compared to deduplicating strictly *within* each snapshot when paired with educational quality classifiers.',
        'This tension exposes a fundamental theoretical gap in pretraining data science: **deduplication conflates two orthogonal quantities—harmful verbatim redundancy and informative corpus consensus**. A webpage copied identically across 12 independent crawls over 5 years is far more likely to be a durable reference document than a transient spam page crawled once, yet hard global dedup treats both equally as $m_i = 1$. Meanwhile, exact $n$-gram decontamination (13-grams) catches literal benchmark copies but remains blind to paraphrased, translated, or synthetically reworded eval leaks—leaving semantic embedding deduplication (SemDeDup) and soft frequency-damped sampling as active 2025–2026 research frontiers.'
      ],
      paperGuides: {
        dedup: 'Read Section 3 (Exact Substring vs Approximate MinHash Deduplication), Section 4.1 (Table 2 showing 10%+ duplicate fractions in C4 and Wiki-40B), and Section 5 (memorization & validation-loss impact, Figure 4). Scrutinize how Lee et al. distinguish *within-train* duplication from *train–validation* overlap: note that removing train–val overlap initially *raises* reported validation perplexity while making the model genuinely better on unseen text!',
        fineweb: 'Read Section 2.2 (Deduplication: Global vs Per-Dump MinHash, Figure 5) and Section 3 (FineWeb-Edu classifier construction and ablations, Figure 11). Scrutinize Figure 5 carefully: trace *why* global dedup hurt as crawl count increased, and check whether the same penalty holds when high-quality educational filtering is applied *before* vs *after* global deduplication.'
      },
      resources: [
        {
          ref: 'fineweb_edu',
          note: 'Review the FineWeb-Edu ablations and reproduction scripts linked from the dataset card to match industry-standard MinHash settings.'
        },
        {
          ref: 'cs336_vid_data',
          note: 'Watch the FineWeb case-study segment contrasting per-dump vs global deduplication and discussing contamination pitfalls.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/data/dedup.py`, normalize raw text deterministically before shingling (lowercase, collapse runs of whitespace, strip control punctuation) so trivial formatting edits do not evade detection, while preserving the original unnormalized text for downstream tokenization! Represent each document as its set of word 5-grams (or character 13-grams for code/Vietnamese without whitespace-only word boundaries), hash every shingle to a 64-bit integer via `blake2b(digest_size=8)` (never Python’s salted `hash()`, which changes across processes!), and compute all $M = b \\cdot r$ MinHash coordinates in one vectorized NumPy broadcast: `((a[:, None] * shingle_hashes[None, :] + b[:, None]) % MERSENNE_P).min(axis=1)`. This yields a contiguous `(N, M)` `uint64` signature matrix.',
        'For LSH bucketing, reshape the signature matrix to `(N, bands, rows)` and hash each `(doc_id, band_idx)` row-slice of length `rows` into a band-specific dictionary `buckets[band][band_key].append(doc_id)`. Two critical systems guards prevent memory blowup and snowball chaining: (1) cap bucket fanout (e.g., if a single boilerplate bucket holds $> 500$ docs, compare against the bucket representative rather than enumerating all $\\binom{500}{2}$ pairs), and (2) verify every candidate pair `(u, v)` against **exact Jaccard** (or MinHash agreement $\\ge \\tau$) *before* unioning, and prefer star-clustering / max-diameter checks over unconstrained transitive Union-Find so `A~B` and `B~C` never collapse dissimilar `A` and `C` into one giant component.',
        'Finally, enforce the **cluster-first split invariant**: run deduplication and Union-Find clustering *first* over the entire pool, keep at most one representative per cluster (or assign entire clusters atomically to either `train` or `val`), and run `audit_contamination(train_docs, eval_benchmarks, n=13)` using a hash set of all 13-gram shingles from every held-out benchmark. Assert three invariants before writing `dedup_shards`: (a) empirical collision rate on synthetic Jaccard-controlled pairs matches $1 - (1 - J^r)^b$ within $\\pm 3\\sigma$ binomial error, (b) zero shared clusters or 13-gram benchmark leaks between `train` and `val`, and (c) running `minhash_lsh_dedup` a second time removes 0 additional documents.'
      ],
      fullSnippet: `import hashlib
from collections import defaultdict
import numpy as np

MERSENNE_P = (1 << 31) - 1  # (2^31 - 1)^2 < 2^62, strictly overflow-free in uint64


def shingle_hashes(text: str, k: int = 5) -> np.ndarray:
    tokens = " ".join(text.lower().split()).split(" ")
    if len(tokens) < k:
        grams = [" ".join(tokens)]
    else:
        grams = [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
    uniq = {
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little") % MERSENNE_P
        for g in grams
    }
    return np.fromiter(uniq, dtype=np.uint64, count=len(uniq))


def minhash_lsh_dedup(
    docs: list[str],
    bands: int = 16,
    rows: int = 8,
    jaccard_thresh: float = 0.8,
    k: int = 5,
    seed: int = 42,
) -> tuple[list[int], list[list[int]]]:
    num_perm = bands * rows
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MERSENNE_P, size=(num_perm, 1), dtype=np.uint64)
    b = rng.integers(0, MERSENNE_P, size=(num_perm, 1), dtype=np.uint64)

    shingles = [shingle_hashes(d, k=k) for d in docs]
    sigs = np.empty((len(docs), num_perm), dtype=np.uint64)
    for i, sh in enumerate(shingles):
        # Exact universal hash over GF(2^31 - 1) inside uint64 (no 64-bit wraparound)
        vals = (a * sh[None, :] + b) % MERSENNE_P
        sigs[i] = vals.min(axis=1)

    parent = list(range(len(docs)))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # LSH candidate generation + exact Jaccard verification (guards against false positives)
    checked: set[tuple[int, int]] = set()
    for band_idx in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        lo, hi = band_idx * rows, (band_idx + 1) * rows
        for doc_id in range(len(docs)):
            buckets[sigs[doc_id, lo:hi].tobytes()].append(doc_id)
        for members in buckets.values():
            if len(members) < 2:
                continue
            anchor = members[0]
            for other in members[1:]:
                pair = (anchor, other) if anchor < other else (other, anchor)
                if pair in checked:
                    continue
                checked.add(pair)
                s1, s2 = shingles[pair[0]], shingles[pair[1]]
                inter = np.intersect1d(s1, s2, assume_unique=True).size
                jac = inter / max(1, s1.size + s2.size - inter)
                if jac >= jaccard_thresh:
                    r1, r2 = find(pair[0]), find(pair[1])
                    if r1 != r2:
                        parent[max(r1, r2)] = min(r1, r2)

    clusters: dict[int, list[int]] = defaultdict(list)
    for doc_id in range(len(docs)):
        clusters[find(doc_id)].append(doc_id)
    kept_ids = sorted(min(c) for c in clusters.values())
    return kept_ids, list(clusters.values())`,
      resources: [
        {
          ref: 'cs336_s4',
          note: 'Verify your LSH candidate generation, normalization rules, and exact Jaccard verification against Assignment 4’s reference test cases.'
        },
        {
          ref: 'pku_pdf_dataprep',
          note: 'Check the exact `uint64` overflow note when multiplying random `a * x` modulo $2^{61}-1$ (if `a` exceeds $2^{32}$, use 64-bit split-multiply or 32-bit shingle hashes so `a * sh` never wraps mod $2^{64}$).'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant across the downstream training ablation: the `ckpt_v0` model architecture (`~25M` params), frozen `bpe_tokenizer`, exact training token budget (`15M` tokens), LR schedule, and an **absolutely leak-free held-out validation set** constructed strictly *after* cluster-level deduplication (and verified to have 0 shared 13-grams with all training splits). Execute in order: (1) validate the LSH S-curve mathematically on 1,000 synthetic pairs at controlled Jaccard $J \\in \\{0.2, 0.5, 0.8, 0.95\\}$ across $(b, r) \\in \\{(32,4), (16,8), (8,16)\\}$; (2) benchmark false-positive/false-negative rates against brute-force exact Jaccard on a 1,000-doc FineWeb-Edu subsample; (3) run 3 matched `ckpt_v0` training jobs: Clean Deduplicated (`1x`), Controlled Topic-Matched Repetition (`10x` synthetic duplication of 10% of unique train docs so topic distribution stays identical!), and Raw Uncontrolled Web Slice.',
        'At step 50 of training, verify that initial validation BPB is identical across all 3 runs and that training loss vs. validation loss gap (`val_bpb - train_bpb`) stays near `0.0` for `1x` clean data. By 10M–15M tokens, healthy `1x` deduplicated data exhibits steady parallel descent of train and val BPB (`gap < 0.05` bits/byte), whereas the controlled `10x` repetition run exhibits a telltale divergence: train BPB plunges artificially low (memorizing repeated documents) while leak-free validation BPB stalls `0.03–0.08` bits/byte worse! If the Raw Uncontrolled run mysteriously achieves *lower* validation BPB than the Clean Deduplicated run, check immediately for either (a) train–val split leakage prior to deduplication, or (b) accidental deletion of high-quality long documents by snowball Union-Find clustering.'
      ],
      resources: [
        {
          ref: 'fineweb_edu',
          note: 'Pull a reproducible 50k-document slice pinned by commit hash from FineWeb-Edu so all LSH precision/recall numbers remain reproducible.'
        },
        {
          ref: 'mit_1805',
          note: 'Use binomial confidence intervals to verify that empirical LSH collision probabilities match the theoretical $1 - (1 - J^r)^b$ curve.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in deduplication studies is **conflating repetition removal with topic/quality distribution shift—plus pre-dedup train/validation leakage**. On raw web data, duplicated documents are NOT an i.i.d. sample of the corpus: boilerplate spam, templates, and high-authority reference texts duplicate at wildly different rates. Removing duplicates therefore simultaneously changes *repetition count* ($m_i$) and *domain/quality composition* ($P(x)$). If you simply compare "raw crawl" vs "deduped crawl" on a validation set, you cannot tell whether any gain came from lower repetition or from deleting spammy domains—and if the validation set was split *before* deduplication, the raw model cheats via near-duplicate overlap and looks artificially stronger!',
        'A rigorous NeurIPS Datasets & Benchmarks reviewer catches this instantly and asks for two controls: (1) a **topic-matched controlled repetition ablation**, where you start from a cleanly deduplicated, cluster-split corpus and synthetically inject $5\\times / 10\\times$ repetition on a random subset of unique documents (holding domain distribution strictly constant) to measure pure memorization harm; and (2) a **cluster-size distribution audit** (reporting max cluster size, 99th-percentile cluster size, and manual inspection of the 5 largest merged clusters) to prove Union-Find did not snowball unrelated documents into a single discarded megacluster.'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Check the data-hygiene and split-contamination guidelines before locking your train/validation cluster split.'
        },
        {
          ref: 'cs336_s4',
          note: 'Apply Assignment 4’s contamination audit script to verify exact and fuzzy overlap against every downstream eval benchmark.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day soft-deduplication prototype inside `lmse-lab/` testing **Quality-Aware Frequency-Damped Sampling** ($w_i \\propto m_i^{\\gamma}$ for $\\gamma \\in \\{0.0, 0.25, 0.5\\}$, capped at max effective weight $3\\times$ only for top-decile FineWeb-Edu quality clusters) against hard global deduplication ($m_i \\mapsto 1$) and raw multiplicity ($m_i$). Modify `lmse/data/dedup.py` to return `(cluster_representative_id, cluster_multiplicity, edu_score)` for every deduplicated cluster, and feed those exact cluster weights into a deterministic weighted sampler.',
        'Pre-register your falsification criterion in `experiments/s05_soft_dedup/README.md`: quality-gated soft dedup ($\\gamma = 0.25$) is supported if it beats hard global dedup ($\\gamma = 0.0$) on held-out leak-free validation BPB across both token-rich (1 epoch) and data-constrained (4-epoch) regimes while keeping verbatim 50-token prefix memorization rate within $1.2\\times$ of hard dedup; it is falsified if hard global dedup dominates at matched quality distribution (confirming that FineWeb’s per-dump advantage is purely a proxy for missing quality filters). Save the cleanly deduplicated, cluster-split shards as `dedup_shards` ready for Session 6’s `data_v1` mixer.'
      ],
      resources: [
        {
          ref: 'fineweb_edu',
          note: 'Use the `int_score` educational quality field already present in FineWeb-Edu metadata to stratify cluster multiplicity cleanly.'
        },
        {
          ref: 'pku_pdf_dataprep',
          note: 'Review the multi-epoch repetition decay discussion to set your 1-epoch vs 4-epoch test regimes.'
        }
      ]
    }
  }
});
