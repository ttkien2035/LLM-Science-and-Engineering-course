'use strict';

Object.assign(SESSION_DEEP, {
  11: {
    stage1: {
      commentary: [
        'Scaling laws turn pretraining from folklore into predictive physics: before burning millions of GPU-hours on a frontier run, we want a quantitative map from small-scale pilot trajectories ($10^{15}\\text{–}10^{18}$ FLOPs) to the optimal model size $N^*$ and token horizon $D^*$ at target compute $C$. Historically, Kaplan et al. (2020) concluded that compute should go predominantly into model parameters ($N_{\\mathrm{opt}} \\propto C^{0.73}, D_{\\mathrm{opt}} \\propto C^{0.27}$), creating a generation of severely under-trained giants such as GPT-3 175B (300B tokens, $D/N \\approx 1.7$) and Gopher 280B (300B tokens). That allocation was not wrong because Transformer math changed—it was an artifact of reading intermediate checkpoints off a single fixed-horizon cosine schedule and omitting embedding FLOPs in small models where $N_{\\mathrm{emb}}$ is non-negligible.',
        'Hoffmann et al. (2022, Chinchilla) corrected both confounds by matching every $(N, D)$ point to a full cosine decay ending exactly at $D$ tokens, proving that $N$ and $D$ should scale nearly symmetrically ($a \\approx 0.45\\text{–}0.50, b \\approx 0.50\\text{–}0.55$, or roughly $D \\approx 20N$ tokens per parameter for pure pretraining compute optimality). Yet treating $D = 20N$ as a rigid law is the second historical trap: modern labs operate under two broken Chinchilla assumptions. First, high-quality unique web tokens $U$ are finite; once $D > 4U$, multi-epoch repetition suffers exponentially decaying marginal utility (Muennighoff et al., 2023). Second, Chinchilla minimizes *training* FLOPs $C_{\\mathrm{train}} = 6ND$ while ignoring *deployment* FLOPs $C_{\\mathrm{inf}} \\approx 2N D_{\\mathrm{inf}}$ across billions of user queries.',
        'From a systems perspective, compute accounting links architecture choices directly to wall-clock cost: every non-embedding linear parameter executes $2$ FLOPs (one multiply-add) in forward and $4$ FLOPs in backward ($2$ for input gradient $dX = dY W$, $2$ for weight gradient $dW = dY^\\top X$), giving $6N$ FLOPs per token, while self-attention contributes $12 n_l d L^2$ FLOPs per sequence ($12 n_l d L$ per token, or half with causal masking—typically quoted as $6 n_l d L$ causal FLOPs/token). At short pretraining context ($L = 512\\text{–}2048$), linear projections dominate; at $L = 32\\text{k}\\text{–}128\\text{k}$, the quadratic attention term bends the IsoFLOPs frontier and alters optimal aspect ratio and batch sizing.'
      ],
      resources: [
        { ref: 'jax_scaling_book', note: 'Read Chapters 1–2 on Roofline FLOPs accounting ($6ND$ vs attention $O(L^2)$ crossover) and how hardware utilization couples to scaling curves.' },
        { ref: 'pku_pdf_memory', note: 'Cross-check slide formulas for parameter counts ($12 n_l d^2$ vs SwiGLU $3 d d_{\\mathrm{ff}}$) so your non-embedding $N$ matches exact GEMM FLOPs.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the Chinchilla parametric loss surface $L(N, D) = E + A N^{-\\alpha} + B D^{-\\beta}$ term by term. The floor $E$ is the irreducible cross-entropy of natural language under the chosen tokenizer (typically $1.5\\text{–}1.8$ nats for English web text; strictly vocabulary-dependent unless converted to bits-per-byte via $\\mathrm{BPB} = L / (\\ln 2 \\cdot \\text{bytes/tok})$). The finite-capacity excess risk $A N^{-\\alpha}$ captures approximation error due to finite parameter count $N$, while the finite-sample excess risk $B D^{-\\beta}$ captures estimation/optimization error over $D$ training tokens. Taking the Lagrangian $\\mathcal{J}(N, D, \\lambda) = E + A N^{-\\alpha} + B D^{-\\beta} + \\lambda (6ND - C)$ and setting $\\partial_N \\mathcal{J} = \\partial_D \\mathcal{J} = 0$ forces $\\alpha A N^{-\\alpha} = \\beta B D^{-\\beta}$, immediately yielding $N_{\\mathrm{opt}}(C) = G (C/6)^a$ and $D_{\\mathrm{opt}}(C) = G^{-1} (C/6)^b$ with $a = \\beta / (\\alpha + \\beta)$, $b = \\alpha / (\\alpha + \\beta)$, and $G = (\\alpha A / (\\beta B))^{1/(\\alpha+\\beta)}$.',
        'Notice the subtle numerical conditioning in fitting $(E, A, B, \\alpha, \\beta)$: direct nonlinear least squares on $E + A N^{-\\alpha} + B D^{-\\beta}$ suffers severe collinearity between $E$ and $(\\alpha, \\beta)$ and gets hijacked by high-loss tiny runs. Following Hoffmann et al. Appendix D (Approach 3), parameterize in log-space via $a_0 = \\ln A, b_0 = \\ln B, e_0 = \\ln E$, compute $\\ln \\hat{L}(N, D) = \\operatorname{logsumexp}(e_0, a_0 - \\alpha \\ln N, b_0 - \\beta \\ln D)$, and minimize Huber loss $\\sum_i \\mathcal{H}_\\delta(\\ln \\hat{L}_i - \\ln L_i)$ (with $\\delta = 10^{-3}$) across a grid of L-BFGS initializations. Because $\\operatorname{logsumexp}$ is smooth and strictly positive, it eliminates negative-$E$ pathologies while weighting relative percentage error evenly across compute orders of magnitude.',
        'Now incorporate the two 2024–2026 extensions into the constraint equation. Under data-constrained scaling (Muennighoff et al.), repeating $U$ unique tokens for $R_D = D/U - 1$ extra epochs yields effective tokens $D\' = U + U R_D^* (1 - e^{-R_D / R_D^*})$ with empirical half-life $R_D^* \\approx 15$ (meaning epochs 1–4 are nearly lossless, whereas epochs $>10$ asymptote toward a fixed ceiling). Under inference-optimal scaling (Sardana et al., 2024), total lifecycle compute is $C_{\\mathrm{total}} = 6ND_{\\mathrm{train}} + 2N D_{\\mathrm{inf}}$ (assuming batched compute-bound inference, or weighted by hardware $/\\text{token}$ cost under bandwidth-bound decode). Solving the first-order condition adds a penalty proportional to $D_{\\mathrm{inf}}$ on $N$, pushing optimal models $3\\text{–}10\\times$ smaller and trained to $D/N \\in [100, 1500]$—precisely explaining Llama-3 8B (15T tokens) and Qwen3-0.6B/1.7B (36T tokens).'
      ],
      resources: [
        { ref: 'cs336_s3', note: 'Study the exact IsoFLOPs API budget rules and Approach 2 vs Approach 3 fitting instructions in Stanford CS336 Assignment 3.' },
        { ref: 'cs336', note: 'Review the Scaling Laws lecture slides on exact attention FLOPs accounting and Besiroglu et al. (2024) re-analysis of Chinchilla Approach 3.' },
        { ref: 'pku_llm', note: 'Check PKU Lecture 14 notes deriving the Lagrange multiplier solution for $N_{\\mathrm{opt}}(C)$ and inference-optimal overtraining.' }
      ]
    },
    stage3: {
      synthesis: [
        'The arc from Hoffmann et al. (2022) to Muennighoff et al. (2023) and 2024–2026 scaling science reflects a shift from idealized infinite-data pretraining toward resource-bounded industrial reality. Chinchilla established the gold standard of IsoFLOPs experimentation—varying $N$ at fixed $C$ with matched decay schedules—yet Besiroglu et al. (2024) later showed that Chinchilla’s published Approach 3 parameters $(E=1.69, A=406.4, B=410.7, \\alpha=0.34, \\beta=0.28)$ did not even match the digitized plots due to L-BFGS initialization sensitivity, proving how fragile unconstrained 5-parameter power-law fits are without bootstrap uncertainty quantification.',
        'The live frontier tension lies in *downstream emergence vs cross-entropy smoothness* and *architecture/optimizer dependence*. While Muennighoff et al. quantified token-repetition saturation and modern WSD schedules (MiniCPM, Qwen3) unlocked cheap branch-and-decay IsoFLOPs sweeps from a single plateau trajectory, cross-entropy scaling laws still struggle to predict sharp task thresholds (e.g., multi-step coding or math reasoning) and shift their optimal $D/N$ ratio when switching from AdamW to Muon or from dense FFNs to sparse MoE (where active parameters $N_{\\mathrm{act}}$ govern compute while total parameters $N_{\\mathrm{tot}}$ govern memory and capacity).'
      ],
      paperGuides: {
        chinchilla: 'Focus on Section 3 (Approaches 1, 2, and 3), Table 2 (fitted exponents across all three methods), Figure 2 (IsoFLOPs parabolas), and Appendix D (the exact Huber + logsumexp L-BFGS objective). Scrutinize why Approach 2 (fitting quadratics in $\\log N$ per IsoFLOP slice) gives $a \\approx 0.49$ while Approach 3’s reported table implies $a = 0.45$, and check how embedding parameters are counted in Appendix F.',
        data_constrained: 'Read Section 3 (Equations 1–3 defining effective data $D\'$ and effective parameters $N\'$ under repetition), Figure 3 (multi-epoch validation loss curves showing near-zero degradation up to 4 epochs), and Section 4 (code vs natural language repetition decay). Scrutinize whether synthetic/paraphrased tokens escape the $R_D^*$ decay constant or merely shift $U$ by a small constant factor.'
      },
      resources: [
        { ref: 'mit_1805_studio', note: 'Use the nonparametric bootstrap resampling workflow to put 95% confidence bands around extrapolated $N_{\\mathrm{opt}}(C)$ and $L^*(C)$.' },
        { ref: 'thu_a2', note: 'Compare Tsinghua IIIS Assignment 2 pretraining FLOPs accounting tables against your `count_exact_flops` implementation.' }
      ]
    },
    stage4: {
      walkthrough: [
        'A reliable `lmse/eval/scaling_fit.py` separates three concerns cleanly: exact FLOPs accounting, IsoFLOPs parabola fitting (Approach 2), and parametric Huber log-sum-exp fitting with bootstrap uncertainty (Approach 3). In `count_exact_flops`, never rely blindly on $6 N_{\\mathrm{total}} D$: explicitly exclude input embedding lookups (which are sparse gather operations costing $0$ GEMM FLOPs, though the tied LM head projection $d \\to |V|$ DOES cost $6 d |V|$ FLOPs per token!) and include the causal attention term $6 n_l d L$ per token (since lower-triangular causal attention executes half of the $12 n_l d L$ full-matrix $QK^\\top$ and $PV$ FLOPs). At $N = 10\\text{M}$ and $|V| = 32\\text{k}$, omitting the LM head or conflating $N_{\\mathrm{emb}}$ with $N_{\\mathrm{non\\text{-}emb}}$ shifts computed FLOPs by $>35\\%$ and warps your fitted $\\alpha$.',
        'In `fit_chinchilla_parametric`, the critical implementation detail is numerical stability and multi-start global optimization. Initializing `scipy.optimize.minimize(..., method="L-BFGS-B")` from a single guess frequently traps the solver in a flat valley where $E \\to 0$ and $\\alpha, \\beta$ drift toward $0.1$. Running a deterministic $3 \\times 3 \\times 3$ grid over $(\\alpha_0, \\beta_0, E_0)$ with sensible physical bounds ($\\alpha, \\beta \\in [0.05, 1.5]$, $E \\in [0.1, \\min(L) - 10^{-4}]$) guarantees convergence to the global Huber minimum. Computing residuals in $\\log L$ space via `scipy.special.logsumexp` prevents overflow/underflow even when $N \\sim 10^{11}$ and $D \\sim 10^{13}$.',
        'To turn point estimates into conference-grade scientific predictions, wrap the fitter in a pairs bootstrap (`n_boot=200`) resampling $(N_i, D_i, L_i)$ with replacement. When bootstrapping IsoFLOPs parabolas (Approach 2), stratify resampling *within* each IsoFLOPs slice so no slice loses its curvature endpoints; if a resampled slice produces a downward-opening parabola ($c_2 \\le 0$), flag it as an ill-conditioned budget slice rather than silently clamping the vertex.'
      ],
      fullSnippet: `import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

def huber_loss(r: np.ndarray, delta: float = 1e-3) -> float:
    abs_r = np.abs(r)
    quad = 0.5 * abs_r ** 2
    lin = delta * (abs_r - 0.5 * delta)
    return float(np.sum(np.where(abs_r <= delta, quad, lin)))

def fit_chinchilla_parametric(
    N: np.ndarray, D: np.ndarray, L: np.ndarray, delta: float = 1e-3, n_boot: int = 200, seed: int = 0
) -> dict:
    """Chinchilla Approach 3: log-sum-exp Huber fit + bootstrap prediction intervals."""
    log_N, log_D, log_L = np.log(N), np.log(D), np.log(L)
    bounds = [(-5.0, np.log(L.min() * 0.99)), (-5.0, 20.0), (-5.0, 20.0), (0.05, 1.5), (0.05, 1.5)]

    def _fit_once(lN, lD, lL):
        best_res = None
        for e0 in (np.log(lL.min() * 0.6), np.log(lL.min() * 0.85)):
            for a0, b0 in ((0.30, 0.30), (0.45, 0.25), (0.25, 0.45)):
                x0 = np.array([e0, 4.0, 4.0, a0, b0])
                def obj(theta):
                    le, la, lb, alpha, beta = theta
                    terms = np.vstack([np.full_like(lN, le), la - alpha * lN, lb - beta * lD])
                    pred_log_L = logsumexp(terms, axis=0)
                    return huber_loss(pred_log_L - lL, delta=delta)
                res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
                if best_res is None or res.fun < best_res.fun:
                    best_res = res
        return best_res.x

    theta_hat = _fit_once(log_N, log_D, log_L)
    le, la, lb, alpha, beta = theta_hat
    E, A, B = np.exp(le), np.exp(la), np.exp(lb)
    a_exp, b_exp = beta / (alpha + beta), alpha / (alpha + beta)
    G = (alpha * A / (beta * B)) ** (1.0 / (alpha + beta))

    rng = np.random.default_rng(seed)
    boot_thetas = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(N), size=len(N))
        boot_thetas.append(_fit_once(log_N[idx], log_D[idx], log_L[idx]))
    boot_thetas = np.asarray(boot_thetas)

    def predict_opt(C: float) -> dict:
        N_opt = G * (C / 6.0) ** a_exp
        D_opt = (1.0 / G) * (C / 6.0) ** b_exp
        L_opt = E + A * N_opt ** (-alpha) + B * D_opt ** (-beta)
        N_boots = [
            ((t[3] * np.exp(t[1]) / (t[4] * np.exp(t[2]))) ** (1.0 / (t[3] + t[4])))
            * (C / 6.0) ** (t[4] / (t[3] + t[4]))
            for t in boot_thetas
        ]
        return {"N_opt": N_opt, "D_opt": D_opt, "L_opt": L_opt, "N_opt_ci95": np.percentile(N_boots, [2.5, 97.5])}

    return {"E": E, "A": A, "B": B, "alpha": alpha, "beta": beta, "a": a_exp, "b": b_exp, "predict_opt": predict_opt}`,
      resources: [
        { ref: 'cs336_s3', note: 'Validate your Huber fitter against the synthetic unit test and IsoFLOPs slices in Assignment 3.' },
        { ref: 'repo_nanogpt', note: 'Reference `estimate_mfu` in `model.py` to double-check exact forward+backward FLOPs counting against your `count_exact_flops`.' }
      ]
    },
    stage5: {
      protocol: [
        'Lock `data_v1`, tokenizer, batch size $B$ (strictly below $B_{\\mathrm{crit}}$ so optimization noise does not confound token efficiency), and architecture aspect ratio ($d/L \\approx 64$). Select three IsoFLOPs budgets spaced geometrically by $3\\times$ (e.g., $C_1 = 3\\times 10^{15}, C_2 = 9\\times 10^{15}, C_3 = 2.7\\times 10^{16}$ FLOPs) with 5 model sizes per slice spanning $D/N \\in [5, 80]$ so each slice cleanly brackets the U-shaped minimum. Exploit WSD schedules from Session 07: train each model size along a single stable plateau and branch short $15\\%$ $1 - \\sqrt{t}$ decays at the exact token counts needed by multiple IsoFLOPs slices—cutting total compute by $\\approx 2.5\\times$ while guaranteeing every point is fully decayed.',
        'Healthy scaling telemetry displays smooth, convex parabolas in $(\\log N, L)$ at each $C_k$, monotonically shifting minima rightward with $a \\in [0.42, 0.55]$ and $b \\in [0.45, 0.58]$, residual RMSE $< 0.005$ nats, and held-out $C_{\\mathrm{holdout}} = 3 C_3$ validation BPB predicted within $\\pm 0.015\\text{–}0.020$ BPB (and inside the 95% bootstrap CI). Broken telemetry signatures include: (a) monotonic L-shaped slices with no minimum (model grid too narrow or LR not tuned/transferred across $N$—fixed by $\\mu$P in Session 12); (b) $a > 0.65$ (classic Kaplan artifact from un-decayed checkpoints or uncounted LM-head FLOPs); or (c) flattened curves at large $D$ (silent multi-epoch data exhaustion on a small `data_v1` shard).'
      ],
      resources: [
        { ref: 'jax_scaling_book', note: 'Compare your empirical $B_{\\mathrm{crit}}$ check and token/FLOPs accounting against the book’s pretraining efficiency tables.' },
        { ref: 'mit_1805', note: 'Verify that your held-out prediction interval uses percentile/BCa bootstrap rather than Gaussian asymptotic SEs on skewed $N_{\\mathrm{opt}}$ ratios.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 confound an ICLR/NeurIPS reviewer catches in small-scale scaling law papers is **hyperparameter mis-scaling across model sizes combined with fixed-horizon schedule leakage**. If a lab sweeps models from $N = 4\\text{M}$ to $40\\text{M}$ at a single fixed learning rate $\\eta$ under Standard Parametrization, larger models operate too close to instability (or small models under-train), artificially distorting the curvature of every IsoFLOPs parabola. Worse, when comparing two architectures or optimizers (e.g., Muon vs AdamW or MoE vs Dense), claiming an "improved scaling exponent $\\alpha$" from only 2–3 compute decades is almost always statistical noise: small perturbations in $E$ trade off strongly against $(\\alpha, \\beta)$, turning a true constant-factor shift ($A\' < A$) into a spurious exponent claim.',
        'A rigorous reviewer refutes weak scaling claims with three diagnostics: (1) inspect the **log-log residual plot** of $L - \\hat{E}$ vs $N$ and $D$—systematic curvature reveals finite-size embedding distortion or batch-size saturation; (2) demand **out-of-distribution compute extrapolation** (fit strictly on $\\{C_1, C_2, C_3\\}$, report error on unseen $C_4 \\ge 3 C_3$) rather than in-sample $R^2$; and (3) test whether the claimed gain survives when **every model uses tuned or $\\mu$P-transferred LR and matched WSD decay fraction** and when all losses are reported in vocabulary-invariant **bits-per-byte (BPB)**.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Use the error-analysis and ablation discipline checklist to separate true scaling exponent shifts from constant-factor offsets.' },
        { ref: 'cs336_s3', note: 'Review the Assignment 3 grading rubric on held-out extrapolation error and IsoFLOPs experimental controls.' }
      ]
    },
    stage7: {
      blueprint: [
        'Inside `lmse-lab/`, execute a 1-day domain-specific scaling falsification study on `data_v1`: using your existing WSD checkpoint branches across $N \\in \\{4\\text{M}, 8\\text{M}, 16\\text{M}, 32\\text{M}\\}$ (15 runs total, ~75 min on 1 GPU), log validation BPB separately on three disjoint held-out validation splits—**Web prose**, **Python Code**, and **Math/Reasoning**—and run `lmse/eval/scaling_fit.py` independently on each split. Record fitted $(\\alpha_{\\mathrm{dom}}, \\beta_{\\mathrm{dom}}, E_{\\mathrm{dom}})$ and the implied compute-optimal ratio $(D/N)^*_{\\mathrm{dom}}$ with 95% bootstrap CIs.',
        'Falsification criterion: your hypothesis is that Code and Math exhibit a higher capacity exponent $\\alpha$ (or steeper $D/N$ preference) than general Web prose—meaning a single global Chinchilla $20N$ ratio systematically mis-allocates capacity for specialized reasoning models. The hypothesis is **falsified** if the 95% bootstrap CIs for $a_{\\mathrm{code}}, a_{\\mathrm{math}}, a_{\\mathrm{web}}$ overlap completely across all three domains and optimal $N^*$ shifts by $<15\\%$. As a second fast check (~20 min), add the Sardana inference-cost term $2N D_{\\mathrm{inf}}$ into `scaling_fit.py` and plot the Pareto crossover where an overtrained `LMSE-35M` beats a Chinchilla-optimal `LMSE-120M` over $D_{\\mathrm{inf}} = 10^{12}$ served tokens.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Structure your 1-day domain-scaling micro-study with an explicit falsifiable hypothesis and pre-registered metric before running.' },
        { ref: 'fineweb_edu', note: 'Reference how educational web filtering shifts irreducible entropy $E$ vs slope $\\beta$ when interpreting your Web vs Code/Math fits.' }
      ]
    }
  },

  12: {
    stage1: {
      commentary: [
        'In Standard Parametrization (SP, PyTorch defaults), every hyperparameter search you perform on a cheap 5M-parameter proxy model is invalid at 120M or 7B parameters: as hidden width $d$ grows, the optimal AdamW learning rate shifts downward by an order of magnitude, initialization scales drift, and a configuration that converged smoothly at $d=128$ diverges violently at $d=768$. The underlying physical cause is not merely "bigger models need smaller steps"—it is a mismatch in how matrix-vector products sum $d$ correlated terms vs $d$ independent random terms as $d \\to \\infty$.',
        'At initialization ($t = 0$), weight entries $W_{ij} \\sim \\mathcal{N}(0, \\sigma^2)$ are independent of activations $h_{\\mathrm{in}}$, so by the Central Limit Theorem $h_{\\mathrm{out}} = W h_{\\mathrm{in}}$ sums $d$ zero-mean uncorrelated terms and scales as $\\Theta(\\sigma \\sqrt{d})$—which is why He/Xavier initialization sets $\\sigma \\propto 1/\\sqrt{d}$. The fatal mistake of SP is assuming the *same* $1/\\sqrt{d}$ scaling governs the weight *update* $\\Delta W h_{\\mathrm{in}}$ at step $t \\ge 1$! Once one gradient step has occurred, $\\Delta W$ is no longer independent of $h_{\\mathrm{in}}$; in fact, $\\Delta W \\propto -g h_{\\mathrm{in}}^\\top$ is aligned with $h_{\\mathrm{in}}$, so by the Law of Large Numbers the dot product $\\Delta W h_{\\mathrm{in}}$ sums $d$ *coherently aligned* terms and scales as $\\Theta(d \\cdot \\text{entrywise } |\\Delta W|)$ rather than $\\Theta(\\sqrt{d})$.',
        'Maximal Update Parametrization ($\\mu$P, Yang et al., 2022) resolves this dichotomy uniquely across all three tensor roles—input embeddings, hidden linear layers, and output unembedding head—so that every activation $h_\\ell$, pre-activation, logit, and per-step feature change $\\Delta h_\\ell$ remains strictly $\\Theta(1)$ coordinate-wise at every width $d \\to \\infty$. Unlike the Neural Tangent Kernel (NTK) limit where features freeze ($\\Delta h_\\ell = \\Theta(1/\\sqrt{d}) \\to 0$), $\\mu$P preserves genuine $O(1)$ feature learning while collapsing optimal learning rates across widths onto a single vertical line, letting us tune once at $d=128$ (5M) and transfer zero-shot to `LMSE-120M-Base` ($d=768$).'
      ],
      resources: [
        { ref: 'repo_mup', note: 'Inspect the `mup/coord_check.py` reference diagrams showing SP activation explosion/collapse vs flat $\\mu$P coordinate check curves.' },
        { ref: 'pku_pdf_transformer', note: 'Review Transformer residual variance and linear projection scaling slides before deriving width scaling across QKV and SwiGLU blocks.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Derive every factor in the AdamW $\\mu$P rule $\\eta_{\\mathrm{embed}} = \\eta_0$, $\\eta_{\\mathrm{hidden}} = \\eta_0 / m$, $\\sigma_{\\mathrm{hidden}} = \\sigma_0 / \\sqrt{m}$, $z = \\frac{1}{m} W_u h_L$ (with width multiplier $m = d / d_{\\mathrm{base}}$). Under AdamW, normalizing momentum by $\\sqrt{\\hat{v}_t} + \\varepsilon$ makes every coordinate of the update step have magnitude $|\\Delta W_{ij}| \\approx \\eta$ (independent of gradient scale, provided $\\varepsilon$ is small enough not to dominate $\\sqrt{\\hat{v}_t}$!). For a **hidden matrix** $W \\in \\mathbb{R}^{d \\times d}$, initialization $\\sigma \\propto d^{-1/2}$ keeps $W_0 h = \\Theta(1)$, while the aligned update $\\Delta W h$ sums $d$ terms of size $\\eta \\cdot \\Theta(1)$, giving $\\Delta h = \\Theta(\\eta d)$. Setting $\\Delta h = \\Theta(1)$ uniquely forces $\\eta_{\\mathrm{hidden}} \\propto 1/d = \\eta_0 / m$.',
        'Now trace the two boundaries where fan-in or fan-out stays $O(1)$ rather than growing with $d$. For **input embeddings** $W_e \\in \\mathbb{R}^{|V| \\times d}$ (or 1D RMSNorm gains $\\gamma \\in \\mathbb{R}^d$), each lookup indexes a single row rather than summing $d$ coordinates, so $h_0 = W_e[x]$ has $\\Delta h_0 = \\Delta W_e[x] = \\Theta(\\eta_{\\mathrm{embed}})$, forcing $\\eta_{\\mathrm{embed}} = \\Theta(1)$ and $\\sigma_{\\mathrm{embed}} = \\Theta(1)$. For the **output unembedding head** $W_u \\in \\mathbb{R}^{|V| \\times d}$, logits $z = W_u h_L$ sum $d$ coordinates into fixed $|V|$ classes. Initializing $W_u = 0$ (or $\\sigma_u \\propto 1/d$) and multiplying logits by $1/m$ (equivalent to $\\eta_{\\mathrm{head}} = \\eta_0 / m$ and $\\sigma_{\\mathrm{head}} \\propto 1/m$) keeps both initial logits $\\Theta(1)$ and logit updates $\\Delta z = \\frac{1}{m} (\\Delta W_u h_L + W_u \\Delta h_L) = \\Theta(1)$.',
        'Two subtle precision and hyperparameter traps break naive $\\mu$P implementations. First, **attention score scaling**: if you scale width by adding heads ($H \\propto m$) at fixed head dimension $d_k = 64$, then $q^\\top k / \\sqrt{d_k}$ stays $\\Theta(1)$; if instead you scale $d_k$ itself, correlated $Q, K$ updates make $q^\\top k$ grow as $\\Theta(d_k)$, requiring **$1/d_k$** scaling rather than $1/\\sqrt{d_k}$! Second, **independent weight decay** and **Adam $\\varepsilon$**: shrinking $\\eta_{\\mathrm{hidden}} = \\eta_0 / m$ while keeping PyTorch’s coupled `weight_decay` $\\lambda$ constant cuts per-step multiplicative decay $\\eta \\lambda$ by $1/m$—you must scale $\\lambda_{\\mathrm{hidden}} = \\lambda_0 \\cdot m$ (fixing $\\eta\\lambda$ constant, i.e., independent weight decay) and verify that hidden gradient RMS $\\gg \\varepsilon$ (often lowering $\\varepsilon$ to $10^{-10}$ or using FP32 master states) so $\\varepsilon$ does not silently damp updates at large $m$.'
      ],
      resources: [
        { ref: 'cs336', note: 'Study the $\\mu$P abc-parametrization table comparing SGD vs AdamW scaling exponents $(a, b, c)$ for input, hidden, and output weights.' },
        { ref: 'pku_pdf_adaptive', note: 'Review AdamW diagonal preconditioning and $\\varepsilon$-floor dynamics so you recognize when $\\varepsilon$ breaks $\\mu$P update invariance.' },
        { ref: 'repo_modded_nanogpt', note: 'Inspect how modern speedrun codebases pair $\\mu$P-like output logit scaling and Muon spectral-norm updates across layer shapes.' }
      ]
    },
    stage3: {
      synthesis: [
        'Yang et al. (2022, Tensor Programs V / $\\mu$P) solved width-invariant hyperparameter transfer theoretically, yet industrial adoption from 2023–2026 exposed two critical extensions: *depth transfer* (CompleteP / Depth-$\\mu$P, scaling residual branches by $1/\\sqrt{L}$ so cumulative residual variance stays $\\Theta(1)$ across depth $L$ as well as width $d$) and *horizon/inference-optimal transfer*. Sardana et al. (2024) demonstrated that because real deployments serve trillions of tokens, modern models like Qwen3 and Llama-3 train $10\\text{–}50\\times$ beyond Chinchilla’s $20N$ ratio—raising the live question of whether $\\mu$P’s optimal $\\eta_0^*$ tuned on short proxy runs remains invariant across massive token-horizon extensions.',
        'Empirically, Bjorck et al. (2024) and the MiniCPM/Qwen teams found that while $\\mu$P transfers optimal peak LR cleanly across widths at matched token-to-parameter ratio, extending horizon $D$ by $10\\times$ interacts with weight-decay half-life $\\tau_{\\mathrm{wd}} = (\\eta \\lambda B)^{-1}$ and WSD plateau dynamics. Meanwhile, spectral-norm optimizers like **Muon** (Session 08) naturally satisfy a matrix-operator version of $\\mu$P (`sqrt(max(1, m/n))` RMS-to-RMS scaling), unifying modern optimizer geometry with maximal-update scaling theory.'
      ],
      paperGuides: {
        mup: 'Focus on Table 3 (the exact $\\mu$P AdamW scaling rules across input, hidden, output, and attention $1/d_k$), Section 4 (Coordinate Check protocol and Figure 4 visual diagnostics), and Appendix J (practical checklist covering tied vs untied embeddings, LayerNorm/RMSNorm gains, and bias terms). Scrutinize why tied input/output embeddings violate strict $\\mu$P unless a scalar logit multiplier $1/m$ is applied explicitly at the head.',
        inf_optimal: 'Read Section 3 (Formulation of Inference-Adjusted Scaling Law minimizing $C_{\\mathrm{train}} + C_{\\mathrm{inf}}$), Figure 1 & Figure 4 (how optimal model size shifts downward as lifetime inference demand $D_{\\mathrm{inf}}$ grows from $10^{11}$ to $10^{15}$ tokens), and Section 5 (cost-per-token hardware efficiency factors). Scrutinize their assumption that inference cost scales purely linearly with $N$ rather than KV-cache memory bandwidth under long contexts.'
      },
      resources: [
        { ref: 'repo_mup', note: 'Read the `README.md` section "How to verify your $\\mu$P implementation with a Coordinate Check" and check the untied-head caveats.' },
        { ref: 'jax_scaling_book', note: 'Read the inference cost vs training cost modeling section to connect Sardana et al. to real serving hardware economics.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Implementing `lmse/optim/mup.py` cleanly requires touching three places in `TransformerLM` without polluting the architecture: (1) initialization (`apply_mup_init`), (2) parameter-group construction (`build_mup_param_groups`), and (3) a width-scaling multiplier `output_mult = 1.0 / width_mult` applied to final logits (plus optional `attn_scale = 1.0 / d_k` if scaling $d_k$ rather than head count $H$). A classic bug when adapting a Qwen-compatible decoder is **weight tying**: if `lm_head.weight` shares storage with `embed_tokens.weight`, you cannot give the same tensor two different learning rates ($\\eta_0$ for embed vs $\\eta_0/m$ for head)! The cleanest $\\mu$P practice—used in Qwen3-1.7B+ and `LMSE-120M-Base`—is untying `lm_head` (initializing it to zeros or $\\mathcal{N}(0, \\sigma_0^2 / m^2)$) or, if tied, keeping $\\eta_{\\mathrm{embed}} = \\eta_0$ and multiplying forward logits by `1.0 / width_mult`.',
        'Never launch a 120M-parameter training run before passing `run_coordinate_check`. The coordinate check instantiates models at widths $d \\in \\{128, 256, 512, 1024\\}$ (holding depth $L$ and head dim $d_k$ fixed), attaches PyTorch forward hooks to `embed`, `attn_out`, `mlp_out`, and `logits`, and runs 10 steps on a fixed deterministic batch. At each step $t \\in \\{1, 2, 5, 10\\}$, it records both the mean absolute activation $\\mathbb{E}[|h_\\ell^{(t)}|]$ and the mean absolute update $\\mathbb{E}[|h_\\ell^{(t)} - h_\\ell^{(t-1)}|]$ (evaluated on the *same* fixed input batch so $\\Delta h$ isolates weight updates rather than batch noise!).',
        'Reading the coordinate check debugs every bug in seconds: if `logits` slopes upward as $\\propto m$, you forgot the $1/m$ readout multiplier; if `attn_out` and `mlp_out` slope upward as $\\propto m$ starting at step 2 (flat at step 0, blowing up at step 2!), you forgot the $1/m$ AdamW hidden LR scaling; if `embed` slopes downward as $1/m$, you mistakenly put embeddings into the hidden-layer param group. Once flat (`log-spread < 0.35` across $8\\times$ width), train `LMSE-120M-Base` ($d=768, L=12, H=12, d_k=64$) with zero-shot transferred $\\eta_0^*$ and save exact trajectory checkpoints `{0, 200, 500, 1000, 2000, final}` for Weeks 7–9.'
      ],
      fullSnippet: `import math
import torch
import torch.nn as nn

def build_mup_param_groups(model: nn.Module, d_base: int, d_model: int, base_lr: float, base_wd: float):
    """Assign muP AdamW LR & independent weight decay across embed/hidden/head/1D groups."""
    m = d_model / float(d_base)
    embed_p, hidden_p, head_p, norm_p = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed" in name:
            embed_p.append(p)
        elif "lm_head" in name:
            head_p.append(p)
        elif p.ndim < 2 or "norm" in name:
            norm_p.append(p)
        else:
            hidden_p.append(p)
    # Independent WD keeps (lr * wd) width-invariant for hidden 2D matrices
    return [
        {"params": embed_p,  "lr": base_lr,     "weight_decay": 0.0,           "group": "embed"},
        {"params": norm_p,   "lr": base_lr,     "weight_decay": 0.0,           "group": "norm_1d"},
        {"params": hidden_p, "lr": base_lr / m, "weight_decay": base_wd * m,   "group": "hidden"},
        {"params": head_p,   "lr": base_lr / m, "weight_decay": base_wd * m,   "group": "lm_head"},
    ]

def run_coordinate_check(build_model_fn, batch_ids, widths=(128, 256, 512, 1024), d_base=128, base_lr=3e-3, steps=10):
    """Track mean |h| and |Delta h| on a fixed probe batch across widths (flat => valid muP)."""
    records = {w: {} for w in widths}
    x, y = batch_ids[:, :-1], batch_ids[:, 1:]
    for w in widths:
        torch.manual_seed(42)
        model = build_model_fn(d_model=w, d_base=d_base).cuda()
        opt = torch.optim.AdamW(build_mup_param_groups(model, d_base, w, base_lr, base_wd=0.1), eps=1e-10)
        cache, prev = {}, {}
        hooks = [
            model.tok_emb.register_forward_hook(lambda _, __, o: cache.__setitem__("embed", o.detach().float())),
            model.blocks[0].attn.register_forward_hook(lambda _, __, o: cache.__setitem__("attn0", o.detach().float())),
            model.blocks[0].mlp.register_forward_hook(lambda _, __, o: cache.__setitem__("mlp0", o.detach().float())),
        ]
        for step in range(steps + 1):
            with torch.no_grad():
                logits = model(x)
                cache["logits"] = logits.detach().float()
            if step in (1, 2, 5, steps):
                records[w][step] = {
                    k: (cache[k].abs().mean().item(), (cache[k] - prev[k]).abs().mean().item())
                    for k in ("embed", "attn0", "mlp0", "logits")
                }
            prev = {k: v.clone() for k, v in cache.items()}
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x).reshape(-1, model.vocab_size), y.reshape(-1))
            loss.backward()
            opt.step()
        for h in hooks:
            h.remove()
    return records`,
      resources: [
        { ref: 'repo_mup', note: 'Compare your hook placement and `prev` probe-batch differencing against `mup/coord_check.py`.' },
        { ref: 'cs336_s3', note: 'Integrate `LMSE-120M-Base` checkpoint trajectory logging with the scaling-law evaluation harness.' }
      ]
    },
    stage5: {
      protocol: [
        'Execute a two-phase validation protocol. Phase A (Coordinate Check, <3 min): run `run_coordinate_check` over $d \\in \\{128, 256, 512, 1024\\}$ for both SP (control) and $\\mu$P on an identical `data_v1` probe batch; require $\\max_w \\ln |\\Delta h_\\ell| - \\min_w \\ln |\\Delta h_\\ell| < 0.35$ across all four probes (`embed`, `attn0`, `mlp0`, `logits`) at step 5 in $\\mu$P, while confirming SP diverges by $>3\\times$ ($\\Delta \\ln > 1.1$). Phase B (LR-Transfer U-Curve, ~25 min): sweep 5 log-spaced base learning rates $\\eta_0 \\in \\{3\\times 10^{-4}, 10^{-3}, 3\\times 10^{-3}, 10^{-2}, 3\\times 10^{-2}\\}$ at $d=128$ (5M) and $d=384$ (35M) for 20M tokens each under SP vs $\\mu$P.',
        'Healthy transfer telemetry shows the U-shaped validation BPB minima at $d=128$ and $d=384$ aligning at the exact same $\\eta_0^*$ under $\\mu$P (typically $\\eta_0^* \\approx 3\\times 10^{-3}\\text{–}6\\times 10^{-3}$ at $d_{\\mathrm{base}}=128$), whereas SP’s optimum shifts left by $\\sim 3\\times$ and diverges at the proxy optimum. Once verified, launch `LMSE-120M-Base` ($d=768, L=12, m=6$) zero-shot at $\\eta_0^*$ using `trainer_v1` (WSD schedule), logging `grad_norm`, `max_attn_logit`, `weight_rms`, and persisting full resumable checkpoints at steps `{0, 200, 500, 1000, 2000, final}` (achieving smooth val BPB convergence with zero loss spikes).'
      ],
      resources: [
        { ref: 'pku_pdf_mixed', note: 'Verify BF16 master-weight & AdamW $\\varepsilon$ precision behavior when $\\eta_{\\mathrm{hidden}} = \\eta_0 / m$ becomes small at $d=768$.' },
        { ref: 'cs336', note: 'Cross-check expected SP vs $\\mu$P LR-transfer U-curve shapes from the CS336 Scaling & $\\mu$P lecture.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'An ICLR reviewer auditing a $\\mu$P transfer claim immediately checks for **false transfer caused by an overly flat LR U-curve or insufficient width span**. If a proxy sweep only tests widths $d \\in \\{256, 384\\}$ ($1.5\\times$ ratio) for too few steps, almost any parametrization looks "transferable" because the optimum barely shifts across $1.5\\times$ width and sits inside a wide flat basin. Equally treacherous is **forgetting to scale AdamW’s $\\varepsilon$ or gradient clipping threshold $\\tau$**: a fixed global L2 gradient clip $\\tau = 1.0$ clips proportionally harder as parameter count grows by $m^2$ (since $\\|g\\|_2 \\propto \\sqrt{\\text{params}}$ if unnormalized), silently turning $\\mu$P into a clipped-LR regime that breaks coordinate invariance!',
        'To survive peer review, you must (1) span at least a **$6\\times\\text{–}8\\times$ width ratio** ($d=128 \\to 768$ or $1024$) in the coordinate check and $\\ge 3\\times$ in the full LR sweep, (2) verify whether **global grad clipping triggers at different rates** across widths (log `clip_fraction` per width!), and (3) include the **SP control run at the proxy-optimal LR** to prove that SP genuinely degrades or diverges at target width $d=768$ where $\\mu$P succeeds.'
      ],
      resources: [
        { ref: 'repo_mup', note: 'Check the paper’s Appendix on gradient clipping, Adam $\\varepsilon$, and warm-up interaction with coordinate-check flatness.' },
        { ref: 'cs224n_milestone', note: 'Follow controlled ablation reporting standards: always display the failing SP control alongside the transferring $\\mu$P curve.' }
      ]
    },
    stage7: {
      blueprint: [
        'Execute a crisp 1-day **Muon-$\\mu$P Coordinate Check** experiment inside `lmse-lab/` combining `lmse/optim/muon.py` (Session 08) and `lmse/optim/mup.py` (Session 12). Theoretically, for a square hidden weight $W \\in \\mathbb{R}^{d \\times d}$, Muon’s polar factor $\\Delta W = -\\eta U V^\\top$ has spectral norm $\\eta$ (all singular values $= \\eta$), whereas an input activation $h \\in \\mathbb{R}^d$ with $\\Theta(1)$ coordinates has Euclidean norm $\\|h\\|_2 = \\Theta(\\sqrt{d})$. Because $\\|\\Delta W h\\|_2 \\le \\|\\Delta W\\|_2 \\|h\\|_2 = \\eta \\sqrt{d}$, the *RMS* coordinate magnitude of $\\Delta h$ is $\\|\\Delta W h\\|_2 / \\sqrt{d} = \\Theta(\\eta)$—predicting that unlike AdamW ($\\eta_{\\mathrm{hidden}} \\propto 1/d$), **Muon’s square-matrix hidden LR should remain $\\Theta(1)$ (constant!) across widths**, while rectangular $m_{\\mathrm{out}} \\times n_{\\mathrm{in}}$ matrices require $\\sqrt{m_{\\mathrm{out}} / n_{\\mathrm{in}}}$ scaling!',
        'Test this exact prediction in 30 minutes by running `run_coordinate_check` across $d \\in \\{128, 256, 512, 1024\\}$ with Muon under three candidate rules: (i) constant $\\eta$, (ii) $\\eta \\propto 1/\\sqrt{m}$, and (iii) $\\eta \\propto 1/m$, plus a 2-width LR sweep ($d=128 \\to 512$). Falsification criterion: if constant-$\\eta$ Muon keeps `log-spread(|Delta h|) < 0.35` and aligns optimal LR at $d=128$ and $d=512$ while $1/m$ Muon collapses feature updates as $1/m$, you have experimentally verified spectral-norm width invariance; if constant $\\eta$ still drifts, inspect whether the 5-step Newton-Schulz polynomial leaves residual singular-value spread scaling with $d$.'
      ],
      resources: [
        { ref: 'repo_modded_nanogpt', note: 'Inspect the exact Muon aspect-ratio LR scaling factor used in practice and compare with your coordinate-check slopes.' },
        { ref: 'repo_mup', note: 'Reuse the coordinate-check plotting conventions so your Muon vs AdamW width plots are directly comparable.' }
      ]
    }
  },

  13: {
    stage1: {
      commentary: [
        'Validation loss is a macroscopic thermodynamic average: it tells you *that* `LMSE-120M-Base` improved from step 200 to step 1000, never *what internal algorithm* crystallized inside its weights. Mechanistic interpretability treats a Pre-Norm Transformer not as a black-box stack of layers, but as a shared linear **Residual Stream** $h_L = h_0 + \\sum_{\\ell, h} \\mathrm{Head}_{\\ell,h}(h_{\\ell-1}) + \\sum_\\ell \\mathrm{MLP}_\\ell(h\'_{\\ell-1})$ that serves as a communication bus: every attention head and MLP reads a low-dimensional subspace from the stream and adds its computed result back into the stream.',
        'That additive decomposition exposes why **In-Context Learning (ICL)** emerges via a sudden phase transition rather than smoothly from step 0. A single attention layer can only compute functions of the *current* token and *individual* past tokens; it cannot recognize that past token $B$ immediately followed a prior occurrence of current token $A$. Forming a general, unseen-token **Induction Head** ($[A][B]\\dots[A] \\to [B]$) strictly requires **K-composition across two layers**: a Layer-$\\ell_1$ *Previous-Token Head* attends from position $j$ to $j-1$ and writes "$A$ preceded me" into $B$’s residual stream; a Layer-$\\ell_2$ ($\\ell_2 > \\ell_1$) *Induction Head* queries with current $A$, matches $B$’s Layer-$\\ell_1$-enriched key via its QK circuit, and copies $B$ to the output logits via its OV circuit.',
        'Crucially, naive observational methods like **linear probing** or inspecting raw attention weights fail to establish causality: an attention head can attend strongly to token $B$ while its OV matrix $W_O W_V$ writes near-zero logits, or a probe can decode a feature that the downstream circuit completely ignores. **Causal Activation Patching** (interchange intervention) closes this gap by overwriting specific activations from a clean forward pass into a corrupted forward pass and measuring how much of the behavioral logit difference is restored—isolating components that are both *necessary* and *sufficient*.'
      ],
      resources: [
        { ref: 'anthropic_framework', note: 'Read the "Residual Stream as a Communication Channel" and "QK / OV Circuits & Composition" sections to ground the linear algebra.' },
        { ref: 'repo_transformer_lens', note: 'Inspect `HookPoint` naming conventions (`blocks.{l}.attn.hook_z`, `hook_resid_post`) before structuring `lmse/interp/circuits.py`.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Factorize a single attention head $\\mathrm{Attn}_h(X) = A_h X W_V^h W_O^h$ where $A_h = \\operatorname{softmax}\\!\\left(\\frac{1}{\\sqrt{d_k}} X W_Q^h (W_K^h)^\\top X^\\top + M\\right)$. Notice that $A_h$ depends *only* on the bilinear **QK circuit** $W_{QK}^h = W_Q^h (W_K^h)^\\top \\in \\mathbb{R}^{d \\times d}$ (modulated by RoPE rotation $R_{m-n}$), while the content moved from source position $j$ to destination position $i$ depends *only* on the low-rank **OV circuit** $W_{OV}^h = W_V^h W_O^h \\in \\mathbb{R}^{d \\times d}$ (rank $\\le d_k$). A pure copying induction head therefore exhibits positive eigenvalues in its full token-to-token OV matrix $W_E W_{OV}^h W_U$—meaning when it attends to token $B$, it boosts the logit of token $B$ itself!',
        'Examine the two diagnostic operators in `circuits.py`. First, **Logit Lens** projects intermediate residual states $h_{\\ell, t}$ through the final layer’s RMSNorm and unembedding matrix: $\\mathrm{LogitLens}(\\ell, t) = \\operatorname{softmax}(W_u \\operatorname{RMSNorm}_{\\mathrm{final}}(h_{\\ell, t}))$. Because `RMSNorm` rescales by $1/\\mathrm{RMS}(h_{\\ell, t})$, skipping `RMSNorm_final` causes massive entropy artifacts in shallow layers whose norm is $5\\times$ smaller than $h_L$; even with `RMSNorm`, early layers sometimes operate in rotated subspaces (corrected by a learned affine Tuned Lens). Second, **Activation Patching** defines the clean logit difference $\\Delta_{\\mathrm{clean}} = z_{\\mathrm{clean}}(y_+) - z_{\\mathrm{clean}}(y_-)$ and corrupted logit difference $\\Delta_{\\mathrm{corr}} = z_{\\mathrm{corr}}(y_+) - z_{\\mathrm{corr}}(y_-)$. Patching component $c$ yields normalized recovery $\\mathrm{PatchScore}(c) = (\\Delta_{\\mathrm{patch}}(c) - \\Delta_{\\mathrm{corr}}) / (\\Delta_{\\mathrm{clean}} - \\Delta_{\\mathrm{corr}})$.',
        'Why is **logit difference** strictly superior to target probability $p(y_+)$ or accuracy as a patching metric? Because softmax is nonlinear and saturates exponentially: when clean logits differ by $+8$ nats ($p(y_+) = 0.9997$), knocking out a critical head that reduces the logit gap from $+8$ to $+4$ barely moves probability ($0.9997 \\to 0.982$, looking like a tiny $1.8\\%$ effect!), whereas logit difference is *linear* in the additive residual-stream contributions ($z(y_+) - z(y_-) = (W_{u, y_+} - W_{u, y_-})^\\top h_L$ up to final RMSNorm scale), directly measuring each head’s linear causal share!'
      ],
      resources: [
        { ref: 'anthropic_interp', note: 'Study the exact definitions of prefix-matching score, copying score (OV eigenvalues), and per-token ICL score ($L_{500} - L_{50}$).' },
        { ref: 'pku_pdf_transformer', note: 'Cross-check Pre-Norm residual stream equations and how final RMSNorm couples to unembedding projection $W_u$.' }
      ]
    },
    stage3: {
      synthesis: [
        'Olsson et al. (2022) launched empirical mechanistic science by showing that across small-to-medium Transformers, a distinct bump in training loss coincides chronologically with the emergence of induction heads—and ablating those heads collapses in-context learning. However, follow-up studies from 2023–2026 revealed that real circuits are rarely single-head modules: they exhibit the **Hydra / Backup Head effect** (Wang et al., 2023, IOI circuit), where ablating a primary head triggers dormant secondary heads to activate via LayerNorm/residual compensation, masking true necessity under naive single-site ablation.',
        'Zhang & Nanda (2024, ICLR) formalized activation patching methodology to resolve conflicting circuit claims across the literature. Their central finding is that experimental choices once treated as boilerplate—**Gaussian noise corruption vs symmetric token resampling**, **denoising (corrupt $\\to$ clean) vs noising (clean $\\to$ corrupt)**, and **metric choice (logit diff vs probability)**—can completely invert which layers appear causally responsible. Modern circuit discovery pairs activation patching with **path patching** (patching only the direct edge from Head A to Head B’s key input) to prove K-composition directly.'
      ],
      paperGuides: {
        induction_heads: 'Read the "Six Lines of Evidence" overview, the "Phase Change" section (comparing 1-layer vs 2-layer vs multi-layer training curves), and the formal definition of the **Prefix-Matching Score** on repeated random token sequences. Scrutinize their causal claim in Argument 3 (knocking out induction heads at test time): ask whether zero-ablation vs mean-ablation confounds the measured drop in ICL score.',
        activation_patching: 'Focus on Section 3 (Corruption Methods: why Gaussian noise breaks LayerNorm scales and overestimates early-layer MLP importance compared to symmetric token-swap resampling), Section 4 (Metrics: logit diff vs probability vs KL divergence), and Section 5 (Denoising vs Noising asymmetry for AND-gates vs OR-gates). Scrutinize their Table 1 recommendations and adopt symmetric token resampling in `circuits.py`.'
      },
      resources: [
        { ref: 'anthropic_framework', note: 'Revisit the K-composition mathematical derivation to design a targeted path-patching verification test.' },
        { ref: 'repo_transformer_lens', note: 'Inspect `activation_patching.py` utilities for clean vs corrupt caching and batched head-level patching loops.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Structure `lmse/interp/circuits.py` as a zero-overhead PyTorch hook wrapper (`HookedLMSE`) around your existing `TransformerLM` from Week 2—never fork or duplicate model weights, so every checkpoint of `LMSE-120M-Base` (and `ckpt_mla` / `ckpt_moe`) plugs in verbatim. The critical hook location for per-head patching is **right before the output projection $W_O$** (tensor shape `(B, T, H, d_k)`), where individual heads are still separated before summation into the residual stream. If you hook after `W_O`, all heads are already summed and you can only patch full layers.',
        'To measure **prefix-matching scores** cleanly without memorization confounds, synthesize a batch of purely uniform random token IDs `[r_0, ..., r_{P-1}]` (excluding special BOS/EOS tokens, period $P = 50$) repeated twice (`[R, R]`, length $2P = 100$). For every query position $i \\in [P+1, 2P-1]$, the token at $i-1$ matches the earlier token at $i - P - 1$, so a true induction head attends specifically to the token *immediately following* that earlier match: key position $j = i - P$! Notice the off-by-one trap: attending to $i - P - 1$ is a *duplicate-token* head (attending to the same token $A$), whereas attending to $i - P$ (the token $B$ *after* the earlier $A$) is an **induction head**!',
        'For **causal activation patching**, always run a two-pass caching pattern: first execute `clean_tokens` inside `torch.no_grad()` while recording each layer’s pre-$W_O$ head tensor `clean_z[l]` of shape `(B, T, H, d_k)`. Then, for each `(layer, head)` pair, register a temporary forward hook on the `corrupt_tokens` forward pass that clones the activation and overwrites `z[:, :, h, :] = clean_z[l][:, :, h, :]` (never mutate in-place across reused buffers, and always remove hooks inside a `try ... finally` block so an exception never leaves zombie hooks contaminating subsequent evaluations!).'
      ],
      fullSnippet: `import torch
import torch.nn.functional as F

@torch.no_grad()
def prefix_matching_score(attn_probs: torch.Tensor, period: int) -> torch.Tensor:
    """Compute per-head induction prefix-matching score on repeated random [R, R].
    attn_probs: (B, H, 2*period, 2*period). Query i >= period+1 matches key (i - period)."""
    B, H, T, _ = attn_probs.shape
    assert T >= 2 * period, "Sequence length must cover at least two full repeats"
    q_idx = torch.arange(period + 1, 2 * period, device=attn_probs.device)
    k_idx = q_idx - period  # Position B immediately after prior occurrence of A
    scores = attn_probs[:, :, q_idx, k_idx]  # (B, H, period - 1)
    return scores.mean(dim=(0, 2))  # (H,) in [0, 1]

@torch.no_grad()
def patch_attention_heads(
    model, clean_ids: torch.Tensor, corrupt_ids: torch.Tensor, target_pos: int, pos_id: int, neg_id: int
) -> torch.Tensor:
    """Denoising activation patching across all (layer, head) pairs using logit diff."""
    n_layers = len(model.blocks)
    n_heads = model.cfg.n_heads
    clean_z = {}

    def _logit_diff(logits):
        return (logits[:, target_pos, pos_id] - logits[:, target_pos, neg_id]).mean().item()

    # 1) Cache clean per-head pre-W_O activations: expects block.attn.o_proj input (B, T, H*d_k)
    rec_hooks = []
    for l, blk in enumerate(model.blocks):
        def _make_rec(layer_idx):
            def _hook(_mod, inp):
                x = inp[0].detach()
                clean_z[layer_idx] = x.view(x.size(0), x.size(1), n_heads, -1).clone()
            return _hook
        rec_hooks.append(blk.attn.o_proj.register_forward_pre_hook(_make_rec(l)))
    try:
        clean_ld = _logit_diff(model(clean_ids))
    finally:
        for h in rec_hooks:
            h.remove()

    corrupt_ld = _logit_diff(model(corrupt_ids))
    denom = (clean_ld - corrupt_ld) if abs(clean_ld - corrupt_ld) > 1e-6 else 1e-6
    patch_map = torch.zeros(n_layers, n_heads)

    # 2) Patch one (layer, head) at a time into corrupted forward pass
    for l, blk in enumerate(model.blocks):
        for head in range(n_heads):
            def _make_patch(layer_idx, h_idx):
                def _hook(_mod, inp):
                    x = inp[0].clone()
                    view = x.view(x.size(0), x.size(1), n_heads, -1)
                    view[:, :, h_idx, :] = clean_z[layer_idx][:, :, h_idx, :]
                    return (view.reshape_as(x),)
                return _hook
            handle = blk.attn.o_proj.register_forward_pre_hook(_make_patch(l, head))
            try:
                patched_ld = _logit_diff(model(corrupt_ids))
            finally:
                handle.remove()
            patch_map[l, head] = (patched_ld - corrupt_ld) / denom
    return patch_map`,
      resources: [
        { ref: 'repo_transformer_lens', note: 'Cross-check `register_forward_pre_hook` on `o_proj` vs hooking inside attention for clean per-head isolation.' },
        { ref: 'cs336', note: 'Review model diagnostics hook hygiene (context managers / `try..finally` cleanup) to guarantee zero-perturbation invariance.' }
      ]
    },
    stage5: {
      protocol: [
        'Run your hook suite across every saved checkpoint of `LMSE-120M-Base` (`steps = {0, 200, 500, 1000, 2000, final}`). First verify the two mandatory sanity checks: (1) identity-hook forward pass matches raw `LMSE-120M-Base` to `max_diff == 0.0`; (2) patching *all* heads simultaneously from clean into corrupted recovers `100.0%` (`1.000 ± 1e-5`) of $\\Delta_{\\mathrm{clean}} - \\Delta_{\\mathrm{corr}}$. Evaluate three metrics per checkpoint: (a) per-head prefix-matching score on 64 random-repeat sequences ($P=50$), (b) In-Context Learning score $\\mathrm{ICL} = \\bar{L}_{t \\in [400, 450]} - \\bar{L}_{t \\in [30, 80]}$ on held-out `data_v1` documents, and (c) symmetric-swap activation patching on a 64-pair few-shot induction/copying prompt set.',
        'Healthy phase-transition telemetry shows prefix-matching scores hovering near random uniform chance ($\\approx 0.01\\text{–}0.03$) at steps `0` and `200`, followed by a sharp jump in 2–6 middle-layer heads (typically layers 4–8 in a 12-layer model) to $>0.55\\text{–}0.85$ during the phase-change window (`steps 400–1500`), coinciding tightly with ICL score dropping from $\\approx 0.0$ to $-0.35\\text{–}-0.60$ nats. Mean-ablating those top-3 induction heads should collapse random-repeat accuracy by $>60\\%$ while mean-ablating 3 random non-induction heads degrades it by $<10\\%$. Broken telemetry (all heads $<0.10$ even at final step, or `PatchScore` negative/noisy across every head) usually diagnoses an off-by-one key index (`i - period - 1` vs `i - period`) or out-of-distribution zero-ablation.'
      ],
      resources: [
        { ref: 'anthropic_interp', note: 'Compare your `LMSE-120M-Base` phase-transition curves against Anthropic’s checkpoint-vs-ICL scatterplots.' },
        { ref: 'mit_1805_studio', note: 'Compute bootstrap CIs across prompt pairs for top-3 induction head ablation vs random-head ablation.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 confound an ICLR mechanistic-interpretability reviewer immediately targets is **out-of-distribution (OOD) ablation distortion and cherry-picked prompt templates**. Zero-ablating a head (`z[:, :, h, :] = 0`) pushes the residual stream off the training manifold—shifting downstream RMSNorm denominators and causing unrelated MLPs to misfire, which inflates the apparent causal importance of *any* high-norm head even if it plays no algorithmic role in the task! Similarly, Gaussian-noise corruption on input embeddings breaks norm geometry and falsely highlights Layer 0 MLPs as "task-critical" simply because they try to denoise OOD embeddings.',
        'A second subtle confound is **backup-head masking (the Hydra effect)** combined with **memorized $n$-gram leakage**: if your induction prompts use common English phrases ("The capital of France is Paris"), MLP factual memory fires alongside attention, muddying head attribution; conversely, if knocking out Head A shows only $15\\%$ drop, Head B may have silently compensated. Refute both confounds by (1) testing on **uniformly random unseen token sequences** alongside natural text, (2) using **symmetric token-swap resampling** and **dataset-mean ablation** (never zero-ablation), and (3) reporting both **denoising (sufficiency)** and **noising (necessity)** patching maps plus cumulative top-$k$ head knockout curves.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Apply the negative-control rubric: always pair your targeted head ablation with a matched-norm random-head ablation control.' },
        { ref: 'anthropic_framework', note: 'Review the OV copying-eigenvalue check as a weight-level corroboration independent of prompt-level patching.' }
      ]
    },
    stage7: {
      blueprint: [
        'Run a high-signal 1-day cross-architecture mechanistic study inside `lmse-lab/`: apply your exact `lmse/interp/circuits.py` pipeline to compare **`ckpt_dense` (Session 08)** vs **`ckpt_mla` (Session 09, compressed low-rank KV latent $c_t^{KV}$ + decoupled RoPE)** trained on identical `data_v1` tokens. Measure (1) the number and concentration (Gini/entropy) of induction heads across layers, and (2) perform a **subspace ablation inside MLA**—separately mean-ablating the absorbed content channel $c_t^{KV}$ vs the decoupled RoPE channel $k_t^R$ during the random-repeat induction test!',
        'Falsification criterion: theoretically, because MLA isolates positional geometry inside the narrow $d_r$-dimensional decoupled RoPE key $k_t^R$ while forcing all heads to share a compressed $d_c$-dimensional content latent $c_t^{KV}$, you hypothesize that **previous-token heads depend critically on $k_t^R$** (ablating $k_t^R$ collapses Layer-1 previous-token attention and destroys downstream induction), whereas **Layer-2 induction matching depends primarily on content $c_t^{KV}$**. The hypothesis is **falsified** if ablating $k_t^R$ leaves induction intact (meaning position leaks via causal boundary/content shortcuts) or if MLA distributes induction indistinguishably from MHA across heads.'
      ],
      resources: [
        { ref: 'deepseek_v3', note: 'Cross-check MLA’s decoupled RoPE equations (Section 2.1) to place your content-vs-RoPE ablation hook at the exact concatenation boundary.' },
        { ref: 'repo_transformer_lens', note: 'Reference how custom sequence-mixer hooks expose attention probabilities cleanly for prefix-matching analysis.' }
      ]
    }
  },

  14: {
    stage1: {
      commentary: [
        'Two seemingly separate mysteries sit at the heart of deep learning generalization: *why* neural networks can suddenly leap from pure memorization to perfect algorithmic generalization long after training loss hits zero (**grokking**), and *why* individual Transformer neurons respond to bizarre mixtures of unrelated concepts (Python indentation, Arabic script, and DNA codons simultaneously—**polysemanticity**). Both phenomena share a single geometric root: neural networks compress structure into low-norm, overcomplete linear subspaces governed by the interplay of regularization, sparsity, and high-dimensional geometry.',
        'In **grokking** on modular addition $(a + b) \\bmod p$, the model initially minimizes cross-entropy rapidly via a high-norm memorization lookup table ($100\\%$ train accuracy, $0\\%$ test accuracy). Crucially, training is *not* finished when train loss hits $\\approx 0$: decoupled weight decay $\\lambda \\|W\\|_F^2$ continues exerting steady downward pressure on parameter norm. A compact **discrete Fourier algorithm** computing $\\cos(\\omega_k(a+b)) = \\cos(\\omega_k a)\\cos(\\omega_k b) - \\sin(\\omega_k a)\\sin(\\omega_k b)$ achieves the same zero training loss at a strictly lower weight norm—so weight decay slowly erodes the memorization circuit while amplifying the generalizing Fourier circuit until test accuracy snaps to $100\\%$.',
        'In real language models like `LMSE-120M-Base` ($d = 768$), the world contains millions of sparse concepts ($M \\gg d$). By the Johnson–Lindenstrauss lemma, a $d$-dimensional Euclidean space can pack exponentially many ($e^{\\Omega(\\epsilon^2 d)}$) nearly orthogonal unit vectors with pairwise coherence $|\\langle \\mathbf{d}_i, \\mathbf{d}_j \\rangle| \\le \\epsilon$. Because individual concepts fire sparsely ($k \\ll d$ active per token), Transformers exploit **Superposition**—representing $M \\gg d$ features linearly across $d$ dimensions and tolerating tiny $O(\\epsilon)$ interference noise. PCA fails completely here because it only extracts $d$ orthogonal directions; **Sparse Autoencoders (SAEs)** invert superposition by learning an overcomplete sparse dictionary $W_{\\mathrm{dec}} \\in \\mathbb{R}^{d \\times M}$ that disentangles polysemantic activations into monosemantic latents.'
      ],
      resources: [
        { ref: 'anthropic_superposition', note: 'Read the "Superposition as a Phase Diagram" and "Geometry of Superposition" sections explaining how sparsity triggers polytope packing.' },
        { ref: 'anthropic_monosemantic', note: 'Study how SAEs scale to production models and how feature steering validates causal feature identity.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Unpack every component of the **TopK Sparse Autoencoder** $\\hat{h}(h) = W_{\\mathrm{dec}} \\operatorname{TopK}\\!\\left(\\operatorname{ReLU}(W_{\\mathrm{enc}}(h - b_{\\mathrm{dec}}) + b_{\\mathrm{enc}}), k\\right) + b_{\\mathrm{dec}}$. First, the **pre-encoder centering** $(h - b_{\\mathrm{dec}})$ subtracts the empirical mean offset of the residual stream so that sparse feature directions radiate cleanly from the origin rather than wasting latents reconstructing a constant bias vector. Second, the **TopK nonlinearity** keeps strictly the $k$ largest positive pre-activations and zeros all other $M - k$ latents. Why does TopK beat classical $L_1$ SAEs ($\\|h - \\hat{h}\\|_2^2 + \\lambda \\|f\\|_1$)? Because the $L_1$ penalty shrinks *every* active feature amplitude $f_i$ uniformly toward zero (**shrinkage bias**), forcing the decoder to underestimate residual-stream norms and degrading downstream cross-entropy unless you add a separate debiasing step or JumpReLU threshold.',
        'Third, examine the **unit-norm decoder constraint** $\\|W_{\\mathrm{dec}, :, i}\\|_2 = 1$ and the **parallel gradient projection trick**: after computing $\\nabla_{W_{\\mathrm{dec}}} \\mathcal{L}$, project out the component parallel to each decoder column via $g_i \\leftarrow g_i - \\langle g_i, d_i \\rangle d_i$ *before* the AdamW step, then re-normalize $d_i \\leftarrow d_i / \\|d_i\\|_2$ after the step. Without removing the radial gradient component, Adam’s momentum accumulates stale radial drift that fights post-step normalization and destabilizes feature directions. Fourth, inspect the **AuxK dead-latent loss** $\\alpha_{\\mathrm{aux}} \\|e - \\hat{e}_{\\mathrm{dead}}\\|_2^2$: if a latent fails to enter the Top-$k$ for $N_{\\mathrm{dead}}$ tokens (e.g., $10^5$ tokens), its gradient becomes identically zero forever! Computing the reconstruction residual $e = h - \\hat{h}$ and projecting it onto the Top-$k_{\\mathrm{aux}}$ *dead* latents ($\\hat{e}_{\\mathrm{dead}} = W_{\\mathrm{dec}, \\mathrm{dead}} \\operatorname{TopK}(z_{\\mathrm{dead}}, k_{\\mathrm{aux}})$) routes clean error-driven gradients exclusively to inactive dictionary atoms.',
        'Finally, normalize metrics carefully so comparisons across layers and models are meaningful: report **Fraction of Variance Unexplained (FVU)** $= \\mathbb{E}\\|h - \\hat{h}\\|_2^2 / \\mathbb{E}\\|h - \\bar{h}\\|_2^2$ (so predicting the mean gives $\\mathrm{FVU}=1.0$, never raw unnormalized MSE!), **Dead Latent Fraction**, and **CE Recovered** $= (L_{\\mathrm{mean\\text{-}ablate}} - L_{\\mathrm{SAE\\text{-}splice}}) / (L_{\\mathrm{mean\\text{-}ablate}} - L_{\\mathrm{clean}})$, which directly measures whether reconstructed activations preserve the language model’s actual next-token predictions.'
      ],
      resources: [
        { ref: 'repo_openai_sae', note: 'Inspect `sparse_autoencoder/model.py` for exact TopK activation, AuxK dead-latent tracking, and unit-norm decoder gradient projection.' },
        { ref: 'anthropic_superposition', note: 'Review the bottleneck dimension vs sparsity scaling law explaining why $\\|h - \\hat{h}\\|_2^2$ obeys a power law in dictionary size $M$.' }
      ]
    },
    stage3: {
      synthesis: [
        'Power et al. (2022) discovered grokking as an empirical anomaly on modular arithmetic, and Nanda et al. (2023) reverse-engineered its exact trigonometric Fourier mechanism—proving that seemingly abrupt behavioral "emergence" can arise from continuous, smooth progress metrics (weight norm decay and Fourier energy concentration) hidden beneath a thresholded accuracy metric. That insight connects directly to LLM scaling science: apparent phase transitions often conceal smooth internal circuit formation measurable via mechanistic probes.',
        'In parallel, Gao et al. (2024, OpenAI) industrialized SAEs by replacing finicky $L_1$ sweeps with **TopK SAEs + AuxK**, establishing clean scaling laws relating dictionary size $M$, active sparsity $k$, and reconstruction MSE. Yet 2025–2026 interpretability critiques exposed deep failure modes of vanilla SAEs: **feature splitting** (increasing $M$ shatters one clean concept into redundant sub-features), **feature absorption** (a specific feature like "starts with letter L" gets absorbed into a high-frequency token feature "London", causing false negatives), and **reconstruction error dark matter** (even $R^2 = 0.95$ can miss subtle low-norm causal steering directions). Emerging fixes include **Matryoshka SAEs** (nested multi-scale TopK losses) and **Cross-Layer Transcoders** mapping MLP inputs directly to outputs.'
      ],
      paperGuides: {
        grokking: 'Read Section 2 (Experimental setup on binary operations $\\bmod 97$), Figure 1 (train vs validation accuracy curves across training fraction), and Section 3.2 (weight decay ablation showing $\\lambda$ controls grokking onset time by orders of magnitude). Scrutinize why AdamW with $\\lambda = 0$ fails to grok within reasonable steps, and check how training-data fraction $f_{\\mathrm{train}}$ defines a sharp phase boundary.',
        topk_sae: 'Focus on Section 2.2 (TopK activation & why it eliminates $L_1$ shrinkage), Section 2.4 (AuxK dead-latent loss and exact dead-token threshold), Section 3 (Scaling laws in $M, k$, and compute), and Section 4 (Downstream evaluation metrics: CE Recovered, sparse probing, and ablation sparsity). Scrutinize Figure 5: compare TopK vs $L_1$ Pareto frontiers at matched $L_0$ sparsity and notice where MSE and CE Recovered diverge.'
      },
      resources: [
        { ref: 'anthropic_monosemantic', note: 'Cross-check Gao et al.’s TopK evaluation suite against Anthropic’s automated interpretability & steering specificity checks.' },
        { ref: 'repo_openai_sae', note: 'Study the activation-buffer shuffling logic in OpenAI’s repo—training SAEs on unshuffled contiguous tokens causes severe correlation collapse.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Two engineering pitfalls ruin 90% of first-time SAE implementations on `LMSE-120M-Base` activations. First, **activation buffer shuffling**: residual-stream vectors $h_{\\ell, t}$ from adjacent tokens in the same document are strongly correlated; training `TopKSAE` sequentially on raw forward batches causes oscillating dead latents and poor dictionary coverage. Always collect activations from `LMSE-120M-Base` Layer 6 into a rolling activation buffer (e.g., 512k–2M token vectors in RAM/VRAM), randomly permute rows, and draw iid minibatches of 4,096 tokens. Second, **decoder initialization & tying**: initialize $W_{\\mathrm{dec}}$ with unit-norm columns and set $W_{\\mathrm{enc}} = W_{\\mathrm{dec}}^\\top$ at step 0 (untied afterward), and initialize $b_{\\mathrm{dec}}$ to the geometric median or empirical mean of the first batch so initial reconstruction error starts low.',
        'Inside `TopKSAE`, pay close attention to `project_decoder_grads_()` and `normalize_decoder_()`. You must call `project_decoder_grads_()` *after* `loss.backward()` and *before* `opt.step()`, and call `normalize_decoder_()` *immediately after* `opt.step()`. In the AuxK branch, maintain a per-latent counter `steps_since_active` incremented by 1 every step and reset to 0 whenever a latent fires in the batch; mask pre-activations to only dead latents (`steps_since_active > dead_steps`), select the top `k_aux` (typically `min(512, 4 * k)`), reconstruct the detached main residual `e = (h - h_hat).detach()`, and add `aux_alpha * F.mse_loss(e_hat_dead, e)` (typically `aux_alpha = 1/32`). Detaching `e` prevents AuxK gradients from corrupting the live features’ reconstruction!',
        'For the companion `grokking_mod_add(p=97)` experiment, use a clean 2-layer decoder/attention model trained on $50\\%$ of the $97^2 = 9{,}409$ pairs $(a, b) \\mapsto (a + b) \\bmod 97$ with full-batch AdamW (`lr=1e-3`, `weight_decay=1.0`, `betas=(0.9, 0.98)`). Computing the 1D discrete Fourier transform of the token embedding matrix `torch.fft.rfft(W_emb[:p], dim=0).abs().pow(2).sum(dim=1)` every 200 steps reveals 3–6 razor-sharp frequency spikes emerging precisely as test accuracy leaps from $1\\%$ to $100\\%$.'
      ],
      fullSnippet: `import torch
import torch.nn as nn
import torch.nn.functional as F

class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder with unit-norm decoder & AuxK dead-latent revival."""
    def __init__(self, d_in: int, n_latents: int, k: int = 32, k_aux: int = 128, dead_steps: int = 200):
        super().__init__()
        self.d_in, self.n_latents, self.k, self.k_aux, self.dead_steps = d_in, n_latents, k, k_aux, dead_steps
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.W_dec = nn.Parameter(F.normalize(torch.randn(d_in, n_latents), dim=0))
        self.W_enc = nn.Parameter(self.W_dec.data.T.clone())  # (n_latents, d_in) -> transposed in matmul
        self.register_buffer("steps_since_active", torch.zeros(n_latents, dtype=torch.long))

    @torch.no_grad()
    def project_decoder_grads_(self):
        if self.W_dec.grad is None:
            return
        # Remove radial component parallel to each unit decoder column
        dot = (self.W_dec.grad * self.W_dec.data).sum(dim=0, keepdim=True)
        self.W_dec.grad.sub_(dot * self.W_dec.data)

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.data.copy_(F.normalize(self.W_dec.data, dim=0))

    def forward(self, h: torch.Tensor, aux_alpha: float = 1.0 / 32.0):
        pre = F.relu((h - self.b_dec) @ self.W_enc.T + self.b_enc)
        vals, idx = torch.topk(pre, self.k, dim=-1)
        f = torch.zeros_like(pre).scatter_(-1, idx, vals)
        h_hat = f @ self.W_dec.T + self.b_dec
        mse_loss = F.mse_loss(h_hat, h)

        # Track dead latents & compute AuxK revival loss on detached residual
        active = (f > 0).any(dim=0)
        self.steps_since_active = torch.where(active, torch.zeros_like(self.steps_since_active), self.steps_since_active + 1)
        dead_mask = self.steps_since_active >= self.dead_steps
        aux_loss = h.new_zeros(())
        if dead_mask.any():
            dead_pre = pre.masked_fill(~dead_mask, 0.0)
            ka = min(self.k_aux, int(dead_mask.sum().item()))
            d_vals, d_idx = torch.topk(dead_pre, ka, dim=-1)
            f_dead = torch.zeros_like(pre).scatter_(-1, d_idx, d_vals)
            e_hat = f_dead @ self.W_dec.T
            aux_loss = F.mse_loss(e_hat, (h - h_hat).detach())
        return h_hat, f, mse_loss + aux_alpha * aux_loss, {"mse": mse_loss.item(), "dead_frac": dead_mask.float().mean().item()}`,
      resources: [
        { ref: 'repo_openai_sae', note: 'Verify your `aux_alpha`, dead-latent counter update, and pre-bias initialization against the OpenAI TopK reference.' },
        { ref: 'repo_transformer_lens', note: 'Use a clean forward hook on `blocks[6]` to splice `h_hat` live into `LMSE-120M-Base` for CE Recovered measurement.' }
      ]
    },
    stage5: {
      protocol: [
        'Run two tightly controlled suites. Suite 1 (Grokking on $(a+b) \\bmod 97$, ~10 min): sweep weight decay $\\lambda \\in \\{0.0, 0.1, 1.0\\}$ at fixed $50\\%$ train split for 10,000 full-batch steps, logging train/test accuracy, total weight L2 norm $\\|W\\|_F$, and top-6 Fourier energy concentration of the embedding table. Healthy grokking shows $\\lambda=1.0$ hitting $100\\%$ train acc by step ~400 while test acc stays $<5\\%$ until step ~2,500–5,000, where weight norm visibly bends downward and test acc jumps to $>99\\%$ while $\\lambda=0.0$ remains stuck at memorization.',
        'Suite 2 (TopK SAE on `LMSE-120M-Base` Layer 6, ~35 min): cache 10M–20M shuffled Layer-6 residual activations from `data_v1` (excluding BOS token, which acts as a massive attention-sink norm outlier that wrecks MSE!), normalize by RMS scale, and compare **PCA ($k=32$)**, **$L_1$ SAE** (tuned to average $L_0 \\approx 32$), and **TopK SAE** across $M \\in \\{1536, 3072, 6144\\}$ ($2d, 4d, 8d$) at $k=32$. Healthy $8\\times$ TopK SAE telemetry reaches **FVU $< 0.12$**, **Dead Latents $< 2\\%$** (vs $>30\\%$ without AuxK!), and **CE Recovered $> 85\\%\\text{–}92\\%$** on held-out `data_v1` batches—strictly dominating both PCA-32 (which lacks sparse overcompleteness) and $L_1$ SAE at matched $L_0$ (which suffers shrinkage bias).'
      ],
      resources: [
        { ref: 'anthropic_monosemantic', note: 'Follow the BOS-token exclusion and activation-normalization guidelines so norm outliers do not distort FVU.' },
        { ref: 'cs336', note: 'Cross-check your CE Recovered formula against the mean-ablation baseline (not zero-ablation!).' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'An ICLR interpretability reviewer immediately dismantles naive SAE papers on two fronts: **cherry-picked max-activating examples** and **missing PCA/linear baselines**. Showing 5 clean top-10 activating snippets for a latent proves almost nothing about monosemanticity: even random directions in $d$-dimensional space have coherent top-10 outliers in a 10M-token corpus! Worse, reporting only offline MSE or $R^2$ without **live model CE Recovered** hides the fact that an SAE can explain $95\\%$ of residual variance while dropping the tiny $5\\%$ steering subspace that actually controls factual or syntactic next-token predictions.',
        'To pass adversarial review, you must (1) sample firing contexts across **deciles of activation strength** (e.g., 10th, 50th, 90th, and 99th percentiles, not just the top-10 max!), revealing whether mid-range firings are polysemantic noise; (2) benchmark strictly against **PCA-$k$** and an **$L_0$-matched $L_1$ SAE** on both FVU and live **CE Recovered**; and (3) exclude BOS/first-position sink tokens consistently across *every* baseline so your TopK SAE does not win merely by dedicating 1 latent to the BOS outlier.'
      ],
      resources: [
        { ref: 'anthropic_monosemantic', note: 'Use the stratified activation-quantile inspection methodology to audit false monosemanticity in your feature atlas.' },
        { ref: 'cs224n_milestone', note: 'Document negative findings transparently—include at least 2 messy/absorbed latents alongside your cleanest features.' }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day **Matryoshka TopK SAE** prototype inside `lmse/interp/sae.py` to test whether nested multi-scale sparsity suppresses feature splitting at $M = 6144$ on `LMSE-120M-Base` Layer 6. Modify the loss by just 6 lines: compute reconstruction losses simultaneously on nested prefixes of the dictionary—e.g., the first $M_1 = 768$ latents (with $k_1 = 8$), first $M_2 = 2048$ latents ($k_2 = 16$), and full $M_3 = 6144$ latents ($k_3 = 32$)—summing $\\mathcal{L}_{\\mathrm{mat}} = \\frac{1}{3}(\\mathrm{MSE}_{768} + \\mathrm{MSE}_{2048} + \\mathrm{MSE}_{6144}) + \\alpha_{\\mathrm{aux}} \\mathcal{L}_{\\mathrm{aux}}$. Because the coarse prefix $M_1$ must reconstruct high-level concepts alone, general features stay anchored in $M_1$ while fine-grained refinements populate $M_2 \\setminus M_1$ and $M_3 \\setminus M_2$.',
        'Run a head-to-head comparison against your standard `TopKSAE(M=6144, k=32)` (~30 min training) and evaluate both (a) full-dictionary CE Recovered and (b) **feature absorption / steering specificity**: pick a broad concept present in `data_v1` (e.g., Python code keywords or digits), find the best single latent in each SAE, and measure causal steering gain vs unintended KL divergence on non-target prose tokens. Falsification criterion: Matryoshka TopK is **falsified** if its nested coarse latents fail to achieve higher single-feature recall or better steering-vs-KL Pareto trade-off than standard TopK, or if full-dictionary CE Recovered drops by $>3\\%$ due to prefix capacity overhead.'
      ],
      resources: [
        { ref: 'repo_openai_sae', note: 'Fork the TopK forward pass cleanly to slice `W_enc[:M_i]` and `W_dec[:, :M_i]` for nested Matryoshka prefixes.' },
        { ref: 'anthropic_interp', note: 'Reference recent 2025 feature-splitting & absorption metrics to score single-feature recall cleanly.' }
      ]
    }
  },

  15: {
    stage1: {
      commentary: [
        'Every modern GPU is a Ferrari engine bolted to a garden hose: an NVIDIA A100 delivers $312$ TFLOP/s of BF16 Tensor Core compute (H100 reaches $989$ TFLOP/s) yet streams data from off-chip HBM at only $2.0\\text{–}3.35$ TB/s. Dividing peak compute by memory bandwidth defines the hardware **ridge point** $I^* = P_{\\mathrm{peak}} / B_{\\mathrm{HBM}} \\approx 156\\text{–}295$ FLOPs/byte. Any kernel that performs fewer than $I^*$ floating-point operations per byte moved from HBM is **memory-bandwidth bound**—meaning your Tensor Cores sit idle waiting on memory loads regardless of how fast they execute matrix multiplications.',
        'Standard eager PyTorch attention ($QK^\\top \\to \\text{causal mask} \\to \\text{softmax} \\to PV$) commits the cardinal sin of GPU systems engineering: it materializes the $O(N^2)$ attention score and probability matrices in slow HBM across four separate kernel launches. At $N = 4096$, a single head’s score matrix occupies $32$ MiB in BF16 (multiplied by $B \\cdot H$, tens of gigabytes!), forcing $\\Theta(N^2)$ HBM reads/writes for $\\Theta(N^2 d)$ FLOPs and crashing arithmetic intensity far below the ridge point—while blowing up peak activation VRAM quadratically.',
        '**FlashAttention** (Dao et al., 2022/2023) achieves *mathematically exact* attention in $O(N)$ HBM memory by exploiting the GPU memory hierarchy: each Streaming Multiprocessor (SM) has $\\sim 100\\text{–}228$ KB of blazing-fast on-chip **SRAM / shared memory** ($\\sim 20$ TB/s). By tiling $Q$ into blocks $Q_i \\in \\mathbb{R}^{B_r \\times d}$ and streaming blocks $(K_j, V_j) \\in \\mathbb{R}^{B_c \\times d}$ through SRAM, **Online Softmax** computes exact attention row-by-row on the fly—never writing a single entry of $S$ or $P$ to HBM, cutting HBM traffic by $\\sim 10\\times$, and pushing arithmetic intensity above $2{,}000$ FLOP/byte straight into the compute-bound Tensor Core ceiling!'
      ],
      resources: [
        { ref: 'horace_brrr', note: 'Read Sections 1–3 on compute vs bandwidth vs overhead bottlenecks and operator fusion before writing a single line of Triton.' },
        { ref: 'cs336_vid_triton', note: 'Watch the GPU memory hierarchy, warp scheduling, and Triton block-programming walkthrough.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Analyze the Roofline and IO-complexity bounds first. Total forward attention FLOPs per head are $4 N^2 d$ ($2 N^2 d$ for $QK^\\top$, $2 N^2 d$ for $PV$, or $2 N^2 d$ with causal half-skipping). With SRAM capacity $M$ (holding $Q_i, K_j, V_j, O_i$ with tile size $B_c \\approx M / (4d)$), loading $Q_i$ once and streaming $K, V$ across $T_r = N / B_r$ outer query blocks incurs HBM traffic $Q_{\\mathrm{HBM}} = \\Theta\\!\\left(Nd + \\frac{N^2 d^2}{M}\\right)$ bytes—strictly lower than standard attention’s $\\Theta(Nd + N^2)$ whenever $d^2 < M$ (for $d=128$, $d^2 = 16\\text{k} \\ll M \\approx 100\\text{k}$ elements!). Thus arithmetic intensity climbs from $O(d)$ across 4 fragmented passes to $I \\approx \\Theta(M / d) \\gg I^*$.',
        'Now verify the exact algebraic invariant of **Online Softmax** across KV tiles $j = 0, 1, \\dots$. Suppose after tiles $0 \\dots j-1$, SRAM holds running row max $m$, running unnormalized denominator $l = \\sum_{t < j} \\sum_c e^{S_{tc} - m}$, and unnormalized output accumulator $u = \\sum_{t < j} \\sum_c e^{S_{tc} - m} V_{tc}$ (note FlashAttention-2’s crucial optimization: we *defer* dividing by $l$ until the single epilogue $O_i = u / l$, avoiding redundant rescaling divisions every inner step!). Upon loading tile $j$, we compute $S_{ij} = Q_i K_j^\\top / \\sqrt{d}$ in FP32, apply causal & sequence-length masks ($-\\infty$), compute $m_{\\mathrm{new}} = \\max(m, \\operatorname{rowmax}(S_{ij}))$, correction factor $\\alpha = e^{m - m_{\\mathrm{new}}}$, and tile weights $\\tilde{P}_{ij} = e^{S_{ij} - m_{\\mathrm{new}}}$. Updating $l \\leftarrow \\alpha l + \\operatorname{rowsum}(\\tilde{P}_{ij})$ and $u \\leftarrow \\alpha u + \\tilde{P}_{ij} V_j$ preserves the exact loop invariant $u / l = \\operatorname{softmax}(S_{i, 0:j}) V_{0:j}$ at every step!',
        'Precision and edge-case numerics are where naive Triton kernels silently fail: (1) always keep $m, l, u$ and `tl.dot(q, k.T)` accumulation in **`tl.float32`** while casting $\\tilde{P}_{ij}$ to `q.dtype` (`bf16`/`fp16`) right before `tl.dot(p_cast, v, acc=u)` so Tensor Cores execute at full BF16/FP16 throughput with FP32 accumulation; (2) use base-2 exponentials `tl.math.exp2` with pre-scaled `sm_scale * 1.44269504` (`1 / ln 2`) because NVIDIA SFUs implement `EX2` natively in 1 instruction (whereas `exp` compiles to multiply + `EX2`); (3) guard fully masked rows where $m_{\\mathrm{new}} = -\\infty$ (or initialize $m = -\\infty$ and compute `alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp2(m - m_new))`) to prevent $(-\\infty) - (-\\infty) = \\mathrm{NaN}$!'
      ],
      resources: [
        { ref: 'pku_pdf_flash', note: 'Walk through the FlashAttention-1 vs FlashAttention-2 IO-complexity proof and online softmax rescaling derivation slide by slide.' },
        { ref: 'triton_tut', note: 'Study Triton Tutorial 06’s `exp2` scaling trick, pointer strides, and causal loop split (full off-diagonal blocks vs masked diagonal block).' },
        { ref: 'jax_scaling_book', note: 'Check Chapter 1’s A100/H100 hardware Roofline numbers to compute exact achieved % of peak TFLOP/s.' }
      ]
    },
    stage3: {
      synthesis: [
        'FlashAttention-1 (Dao et al., 2022) proved that IO-awareness unlocks $2\\text{–}4\\times$ wall-clock speedups and $O(N)$ memory, yet it only achieved $25\\text{–}40\\%$ of A100 peak TFLOP/s. FlashAttention-2 (Dao, 2023) diagnosed why: FA1 placed KV tiles in the *outer* loop and Q tiles in the *inner* loop (forcing every query block to read/write intermediate $O_i, l_i, m_i$ to HBM repeatedly and starving SM occupancy when $B \\cdot H$ is small), spent too many cycles on non-matmul scalar ops (`exp`, division by $l_i$ inside the inner loop), and split warps across $K/V$ instead of $Q$ (requiring costly shared-memory reductions across warps).',
        'Flipping forward parallelization to **outer loop over $(B, H, Q_i)$** (each threadblock owns $O_i$ permanently in registers and writes HBM *once*!), deferring `acc / l_i` to the epilogue, and skipping all upper-triangular causal blocks ($j > i$) lifted FA2 to $\\sim 70\\%$ of A100 peak FLOP/s. On Hopper (H100), however, even FA2 stalls around $35\\%$ peak because synchronous load-compute-store loops leave TMA engines and WGMMA Tensor Cores un-overlapped—motivating FlashAttention-3’s warp-specialized producer/consumer pipelines in Session 16.'
      ],
      paperGuides: {
        flash1: 'Read Section 2 (GPU memory hierarchy & Table 1 Roofline analysis), Section 3.1 (Algorithm 1 tiled forward), and Section 3.2 (Theorem 2 IO-complexity bound $\\Theta(N^2 d^2 M^{-1})$). Scrutinize why Theorem 2 assumes $M \\ge d^2$ for maximum savings and what happens when $d = 256$ shrinks tile size $B_c$.',
        flash2: 'Focus on Section 3.1 (Algorithm 1 showing deferred $1/l_i$ division and reduced non-matmul FLOPs), Section 3.2 (Parallelizing over sequence length $Q_i$ across threadblocks), and Section 3.3 (Figure 2: split-$Q$ vs split-$K$ warp partitioning avoiding shared-memory cross-warp reductions). Scrutinize Figure 5 to compare non-causal vs causal TFLOP/s scaling at $d=64$ vs $d=128$.'
      },
      resources: [
        { ref: 'repo_flash_attn', note: 'Inspect the FA2 forward kernel launch grid and causal block-range bounds (`end_n = min(N, (start_m + 1) * BLOCK_M)`).' },
        { ref: 'thu_a1b', note: 'Compare Tsinghua IIIS Assignment 1B’s Triton attention grading invariants (unaligned $T$, BF16/FP32 tolerances) against your test suite.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/kernels/flash_fwd.py`, launch a 2D Triton grid `(triton.cdiv(T, BLOCK_M), B * H)`: each program instance owns a single `(batch, head, query_block)` slice, keeping `q`, `m_i`, `l_i`, and `acc` live in SRAM/registers for its entire lifetime and writing `Out` and `L = m_i + tl.log(l_i)` to HBM strictly once at the epilogue. Notice how we compute base pointers using explicit strides (`stride_qz, stride_qh, stride_qm, stride_qk`) rather than assuming contiguous tensors—this guarantees your kernel works seamlessly on sliced QKV views from `lmse/model/attention.py` without silent stride corruption!',
        'The single most common Triton bug on unaligned sequence lengths (e.g., $T = 129, B_c = 64$) is confusing **memory-load masks** with **attention-score masks**. Passing `mask=offs_n[:, None] < T, other=0.0` to `tl.load(k_ptrs, ...)` safely prevents out-of-bounds GPU segfaults, but it loads literal zeros into SRAM, producing dot product $s_{ij} = 0.0$ and softmax weight $e^{0.0} = 1.0 > 0$! You *must* explicitly mask out-of-bounds columns (`offs_n[None, :] < T`) AND upper-triangular causal entries (`offs_m[:, None] >= offs_n[None, :]`) to `-float("inf")` before taking `tl.max` and `tl.exp2`. Also note that for causal attention, the inner loop stops early at `hi = tl.minimum(T, (pid_m + 1) * BLOCK_M)`—cutting total FLOPs and HBM loads in half automatically!',
        'Watch out for **register spilling and shared-memory occupancy**: Triton’s `@triton.autotune` sweeps `(BLOCK_M, BLOCK_N, num_warps, num_stages)`. At $d = 128$, choosing `(128, 128)` with `num_stages=4` overflows SM shared memory/registers, forcing the compiler to spill registers into local HBM memory and cratering throughput by $3\\times$. Starting from `(64, 64, num_warps=4, num_stages=2)` and `(128, 64, num_warps=4, num_stages=3)` hits the sweet spot on both RTX 4090 and A100/H100.'
      ],
      fullSnippet: `import math
import torch
import triton
import triton.language as tl

@triton.jit
def _flash_fwd_kernel(
    Q, K, V, Out, L,
    sq_b, sq_h, sq_m, sq_k, sk_b, sk_h, sk_n, sk_k, sv_b, sv_h, sv_n, sv_k, so_b, so_h, so_m, so_k,
    H, T, sm_scale, CAUSAL: tl.constexpr, D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m, pid_bh = tl.program_id(0), tl.program_id(1)
    b, h = pid_bh // H, pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D_HEAD)
    q_ptrs = Q + b * sq_b + h * sq_h + offs_m[:, None] * sq_m + offs_d[None, :] * sq_k
    q = tl.load(q_ptrs, mask=offs_m[:, None] < T, other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D_HEAD], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634  # 1 / ln(2) for fast SFU exp2
    hi = tl.minimum(T, (pid_m + 1) * BLOCK_M) if CAUSAL else T

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = K + b * sk_b + h * sk_h + offs_n[:, None] * sk_n + offs_d[None, :] * sk_k
        v_ptrs = V + b * sv_b + h * sv_h + offs_n[:, None] * sv_n + offs_d[None, :] * sv_k
        k = tl.load(k_ptrs, mask=offs_n[:, None] < T, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < T, other=0.0)

        qk = tl.dot(q, tl.trans(k)) * qk_scale
        valid = offs_n[None, :] < T
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= offs_n[None, :])
        qk = tl.where(valid, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.where(m_new == -float("inf"), 1.0, tl.math.exp2(m_i - m_new))
        p = tl.where(valid, tl.math.exp2(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    o_ptrs = Out + b * so_b + h * so_h + offs_m[:, None] * so_m + offs_d[None, :] * so_k
    tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=offs_m[:, None] < T)
    # Save natural-log LSE for Session 16 backward recomputation
    lse = m_i * 0.6931471805599453 + tl.log(tl.where(l_i > 0, l_i, 1.0))
    tl.store(L + pid_bh * T + offs_m, lse, mask=offs_m < T)`,
      resources: [
        { ref: 'triton_tut', note: 'Compare this explicit-pointer kernel against Triton Tutorial 06’s `tl.make_block_ptr` version and note `num_stages` tuning.' },
        { ref: 'cs336_s2', note: 'Verify your LSE buffer shape `(B*H, T)` and natural-log conversion against the backward pre-pass expectations in Assignment 2.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a strict three-tier verification and benchmarking protocol on `lmse/kernels/flash_fwd.py`. Tier 1 (Correctness & Edge Shapes): test $T \\in \\{1, 63, 64, 65, 129, 1025\\}$ and $d \\in \\{64, 128\\}$ in both `causal=True` and `causal=False`, verifying `max_abs_diff < 1e-2` (BF16) and `< 1e-5` (FP32) against an explicit FP64/FP32 PyTorch reference AND verifying saved `L` matches `torch.logsumexp(S, dim=-1)` to `< 1e-4` (vital for Session 16!). Tier 2 (VRAM Scaling): measure `torch.cuda.max_memory_allocated()` across $N \\in \\{512, 1024, 2048, 4096, 8192\\}$ comparing Eager PyTorch vs your Triton kernel vs `F.scaled_dot_product_attention`.',
        'Tier 3 (Roofline Timing Discipline): warm up 20 iterations, clear L2 cache (`torch.empty(int(256e6 // 4), dtype=torch.int, device="cuda").zero_()`), record 50 runs via `torch.cuda.Event(enable_timing=True)` with `torch.cuda.synchronize()`, and compute achieved TFLOP/s $= 2 B H N^2 d / (t_{\\mathrm{sec}} \\cdot 10^{12})$ (causal). Healthy telemetry at $B=4, H=16, d=128, N=4096$ on A100/RTX 4090 shows peak VRAM dropping $>10\\times$ (from multi-GB OOM in Eager to $<200$ MB), achieving $\\sim 50\\text{–}65\\%$ of BF16 peak TFLOP/s (within $1.1\\text{–}1.4\\times$ of cuDNN/FA2 SDPA), whereas oversized `(128, 128)` tiles visibly drop throughput due to register pressure.'
      ],
      resources: [
        { ref: 'mit_6172', note: 'Follow MIT 6.172 timing rigor: report median & IQR over warmed runs, guard against thermal GPU clock throttling, and flush L2 cache.' },
        { ref: 'pytorch_prof', note: 'Capture a Chrome trace / `nsys` view to verify your Triton kernel executes as 1 fused kernel instead of 4 eager launches.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 systems benchmarking blunder an OSDI/MLSys reviewer catches immediately is **timing asynchronous CUDA kernel launches with `time.perf_counter()` without synchronization, or benchmarking on hot L2-cached inputs without warmup**. Because PyTorch queues CUDA kernels asynchronously onto a stream, `time.perf_counter()` measures CPU dispatch overhead (~5–20 $\\mu$s) rather than GPU execution time—producing absurd "$2000$ TFLOP/s" plots! A second classic mistake is **counting causal attention FLOPs as $4 N^2 d$ instead of $2 N^2 d$**, which inflates reported TFLOP/s and MFU by an exact factor of $2\\times$ relative to the Roofline ceiling.',
        'Reviewers also audit **short-sequence Amdahl traps and baseline fairness**: comparing a fused BF16 Triton kernel against an uncompiled FP32 Eager attention baseline exaggerates speedups by $4\\text{–}8\\times$, while ignoring PyTorch’s built-in `F.scaled_dot_product_attention` (which dispatches FlashAttention-2 / cuDNN). Always report both Eager BF16 and SDPA baselines, explicitly state the FLOP formula ($2 B H N^2 d$ for causal, $4 B H N^2 d$ for non-causal), and verify non-power-of-two lengths ($T = 129$) where naive masking silently corrupts softmax weights.'
      ],
      resources: [
        { ref: 'horace_brrr', note: 'Review the "Overhead vs Bandwidth vs Compute" taxonomy to diagnose why $N=256$ is launch-overhead bound while $N=4096$ is compute-bound.' },
        { ref: 'mit_6172', note: 'Check Lecture 10 guidelines on avoiding microbenchmark measurement bias and reporting full variance distributions.' }
      ]
    },
    stage7: {
      blueprint: [
        'Turn your Triton kernel into a research-grade **Fused Sliding-Window + Gemma-Style Logit Soft-Capping** kernel inside `lmse/kernels/flash_fwd.py` (~1 day). Standard `F.scaled_dot_product_attention` cannot fuse arbitrary score nonlinearities like $S\' = c \\tanh(S / c)$ ($c = 50.0$, used in Gemma-2/3 to prevent logit spikes without QK-Norm) together with a sliding window of width $W = 512$, forcing eager PyTorch to fall back to $O(N^2)$ HBM materialization. Inside `_flash_fwd_kernel`, add just 4 lines: change the inner loop start from `0` to `lo = tl.maximum(0, pid_m * BLOCK_M - WINDOW_SIZE)`, extend the validity mask with `(offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE`, and apply `qk = CAP * tl.math.tanh((qk * sm_scale) / CAP) * 1.44269504` before online softmax!',
        'Benchmark at $N = 4096, W = 512, d = 128$ against both eager PyTorch (soft-cap + window mask) and full-context SDPA. Falsification criterion: because window skipping reduces FLOPs by $\\approx N / (2W) = 4\\times$ while keeping SRAM fusion intact, your fused Triton kernel must achieve **$>3\\times$ lower latency than full-context SDPA** and **$>10\\times$ lower VRAM than eager PyTorch** with `max_abs_diff < 1e-2` (BF16). If speedup is $<2\\times$, profile `tl.math.tanh` SFU bottlenecking vs a fast rational Pade approximation of $\\tanh$.'
      ],
      resources: [
        { ref: 'gemma3_tech', note: 'Check Gemma-3’s sliding-window width ($W=1024$) and logit soft-capping constants to match production hyperparameters.' },
        { ref: 'repo_flash_attn', note: 'Inspect how FA2 implements `window_size_left` loop bounds to verify your `lo` / `hi` tile-skipping indices.' }
      ]
    }
  }
});
