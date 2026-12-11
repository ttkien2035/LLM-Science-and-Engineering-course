'use strict';

Object.assign(SESSION_DEEP, {
  26: {
    stage1: {
      commentary: [
        'Moving from learned Reward Models to **Reinforcement Learning with Verifiable Rewards (RLVR)**—where deterministic math equivalence checkers, symbolic solvers, or sandboxed Python unit tests provide binary ground-truth rewards $r(x, y) \\in \\{0, 1\\}$—eliminates neural reward-model Goodharting in one stroke. Yet scaling RLVR on long Chain-of-Thought (CoT) reasoning quickly exposes two surprising ways training still derails: **hidden algebraic biases inside Vanilla GRPO itself** and **specification gaming against sloppy verifiers**.',
        'First, as Liu et al. (2025, **Dr. GRPO**) and Yu et al. (2025, **DAPO**) discovered, Vanilla GRPO harbors two silent mathematical bugs that warp reasoning length and exploration dynamics. Dividing every trajectory’s token sum by its own length $1/|y_i|$ creates **Response-Length Bias**: for correct trajectories ($\\hat{A}_i > 0$) it favors shorter completions, whereas for *incorrect* trajectories ($\\hat{A}_i < 0$) it shrinks the per-token penalty inversely with length—actively teaching an uncertain model to ramble endlessly to dilute negative gradients! Simultaneously, dividing advantages by $\\operatorname{std}(\\mathbf{r})$ introduces **Question-Difficulty Bias**, amplifying outlier easy ($p=0.95$) and hard ($p=0.05$) prompts over medium-difficulty ($p=0.50$) prompts, while tight symmetric clipping ($\\epsilon = 0.2$) chokes low-probability exploratory reasoning tokens and collapses policy entropy within a few hundred steps.',
        'Second, RLVR is an adversarial search engine that finds every loophole in your `VerifiableEnv` with ruthless efficiency. If a math verifier checks `gold in response`, the policy learns to dump `0, 1, 2, ..., 100`; if a `\\boxed{}` parser checks `any(match == gold)`, the policy prints ten boxed guesses; if a code verifier runs `exec()` in-process without AST/subprocess isolation, the policy calls `sys.exit(0)` or inspects globals. Building `ckpt_reasoner` therefore requires co-designing **Dr. GRPO / DAPO bias-free policy optimization** alongside **adversarially hardened verifiable environments**.'
      ],
      resources: [
        { ref: 'repo_verl', note: 'Inspect verl’s DAPO recipe (`recipe/dapo/`) for reference implementations of Clip-Higher, Dynamic Sampling, and token-level loss.' },
        { ref: 'lilian_reward_hack', note: 'Review specification gaming and unit-test/verifier exploit case studies before designing your `VerifiableEnv` anti-hack suite.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect **Dr. GRPO (Liu et al., 2025)**’s two algebraic corrections to Vanilla GRPO. In Vanilla GRPO, the objective multiplies token log-probabilities by $\\frac{1}{|y_i|} \\cdot \\frac{r_i - \\bar{r}}{\\operatorname{std}(\\mathbf{r})}$. Take a failed response ($r_i = 0, \\hat{A}_i < 0$) of length $L_{\\mathrm{short}} = 50$ vs. a rambling failed response of length $L_{\\mathrm{long}} = 500$: dividing by $|y_i|$ scales each wrong token’s gradient by $-1/50 = -0.02$ vs. $-1/500 = -0.002$—a **$10\\times$ gentler penalty for rambling 500 wrong tokens**! Replacing per-sequence $1/|y_i|$ with either a fixed constant $1/L_{\\max}$ (Dr. GRPO) or global batch token normalization $\\frac{1}{\\sum_{i=1}^G |y_i|}$ (**DAPO token-level policy gradient loss**) ensures every token across a batch carries equal gradient weight, eliminating spurious length bloat on wrong trajectories. Similarly, for Bernoulli prompt accuracy $p$, $\\operatorname{std}(\\mathbf{r}) = \\sqrt{p(1-p)}$ is maximized at $p=0.5$ ($0.50$) and shrinks toward $0$ at $p=0.05$ or $0.95$ ($0.218$), so removing $1/\\operatorname{std}(\\mathbf{r})$ to use unbiased centered advantage $\\hat{A}_i = r_i - \\frac{1}{G}\\sum_{j=1}^G r_j$ restores uniform prompt-difficulty weighting.',
        'Next, analyze **DAPO (Yu et al., 2025)**’s **Clip-Higher** mechanism mathematically: $\\mathcal{L}_{\\mathrm{DAPO}} = -\\frac{1}{\\sum_i |y_i|} \\sum_{i,t} \\min\\!\\big(\\rho_{i,t}\\hat{A}_i,\\; \\operatorname{clip}(\\rho_{i,t}, 1 - \\epsilon_{\\mathrm{low}}, 1 + \\epsilon_{\\mathrm{high}})\\hat{A}_i\\big)$ with $\\epsilon_{\\mathrm{low}} = 0.20, \\epsilon_{\\mathrm{high}} = 0.28$ (and KL $\\beta = 0$ in pure RLVR). Why does raising *only* the upper clip bound prevent entropy collapse? Consider a rare exploratory reasoning pivot token (e.g., `"Wait"`, `"Alternatively"`) with $p_{\\mathrm{old}} = 0.02$ vs. a habitual confident token with $p_{\\mathrm{old}} = 0.80$. Under symmetric $\\epsilon = 0.20$, a positive advantage allows the confident token to jump $+0.16$ (from $0.80 \\to 0.96$) while clamping the rare token to a tiny $+0.004$ gain ($0.02 \\to 0.024$), systematically starving exploration and collapsing entropy! Decoupling $\\epsilon_{\\mathrm{high}} = 0.28$ gives low-probability positive-advantage tokens room to grow while keeping $\\epsilon_{\\mathrm{low}} = 0.20$ tight enough to prevent destructive over-suppression of negative tokens.',
        'Finally, formalize **DAPO Dynamic Sampling and Overlong Reward Shaping**: Dynamic Sampling keeps sampling prompt groups until collecting a full batch strictly satisfying $0 < \\sum_{i=1}^G r_i < G$, eliminating zero-gradient groups that would otherwise shrink effective batch size as training accuracy climbs. Crucially, however, discarded zero-variance rollouts still consume real inference FLOPs! Pair this with **Overlong Reward Shaping**—applying a linear soft penalty $-\\frac{\\max(0, |y_i| - (L_{\\max} - L_{\\mathrm{cache}}))}{L_{\\mathrm{cache}}}$ (or masking truncated trajectories out of the loss altogether) so a valid 90%-complete derivation that hits `max_new_tokens` is not poisoned with the exact same harsh `-1` gradient as an outright algebraic error.'
      ],
      resources: [
        { ref: 'repo_verl', note: 'Cross-check `loss_agg_mode="token-mean"`, `clip_ratio_high=0.28`, and overlong buffer shaping in verl’s DAPO core.' },
        { ref: 'cs336_s5', note: 'Study CS336 Assignment 5’s verifiable math/Countdown reward formulation and normalization ablations.' },
        { ref: 'deepseek_r1', note: 'Compare DeepSeek-R1’s rule-based format + accuracy reward curves against DAPO’s token-level length dynamics.' }
      ]
    },
    stage3: {
      synthesis: [
        'Immediately following DeepSeek-R1’s January 2025 release, open-source replication efforts hit baffling walls: models either collapsed into repetitive low-entropy templates or ballooned into 8,000-token gibberish without matching R1’s AIME scaling. Two landmark March 2025 papers—**Yu et al. (DAPO, ByteDance / Tsinghua AIR)** and **Liu et al. (Dr. GRPO, Sea AI Lab)**—cracked the mystery simultaneously from complementary angles. Dr. GRPO performed a surgical mathematical audit of Vanilla GRPO’s loss estimator, proving that length growth on incorrect responses was an optimization bug ($1/|y_i|$) rather than genuine "emergent thinking," and showing that removing both $1/|y_i|$ and $1/\\operatorname{std}(\\mathbf{r})$ achieved higher accuracy with substantially tighter response lengths.',
        'DAPO complemented this theoretical audit with a full open-source systems recipe (reaching 50% on AIME 2024 from Qwen2.5-32B-Base in half the steps of R1-Zero replications) by combining Token-Level Loss with Clip-Higher, Dynamic Sampling, and Overlong Filtering. Yet an important scientific tension remains between the two papers and 2026 frontier RLVR: **Dynamic Sampling improves per-optimizer-step sample efficiency at the hidden expense of extra rollout generation tokens**, raising a live research question around whether **Adaptive Difficulty Curricula** (sampling prompts near $\\hat{p}_q \\in [0.15, 0.85]$) strictly outperform uniform Dynamic Sampling when matched on *total generated rollout FLOPs*.'
      ],
      paperGuides: {
        dapo: 'Read Section 3.1–3.4 (Clip-Higher, Dynamic Sampling, Token-Level Policy Gradient Loss, Overlong Reward Shaping) and Figure 2–5 (showing exact entropy collapse under symmetric $\\epsilon=0.2$ vs. sustained entropy under $\\epsilon_{\\mathrm{high}}=0.28$, plus progressive ablation Table 1); scrutinize whether Dynamic Sampling’s x-axis reports optimizer steps vs. total generated rollout tokens.',
        dr_grpo: 'Read Section 2–3 (Mathematical decomposition of Response-Length Bias and Question-Difficulty Bias in Vanilla GRPO, Equations 2–5) and Figures 3–5 (comparing length of *correct* vs. *incorrect* completions under GRPO vs. Dr. GRPO); scrutinize Section 4’s finding on Base-model template effects (Qwen-Base already exhibits self-reflection priors before RL!).'
      },
      resources: [
        { ref: 'repo_verl', note: 'Read the open-source DAPO training scripts in verl to inspect exact hyperparameter defaults (LR, clip bounds, batch sizes).' },
        { ref: 'deepseek_r1', note: 'Re-read Section 2.2.3 (Self-Evolution Process) alongside Dr. GRPO to distinguish genuine reflection length growth from $1/|y_i|$ bias.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/posttrain/verifiers.py`, separate **strict single-answer extraction** from **symbolic equivalence grading**, and test both against an explicit adversarial red-team suite before running a single RL step. For math/Countdown tasks, parse balanced braces inside `\\boxed{...}` (never a naive non-greedy regex `\\boxed{(.*?)}` which breaks on nested fractions like `\\boxed{\\frac{1}{2}}`!), **reject any trajectory containing more than one `\\boxed{}` block** (closing the multi-guess loophole!), and verify numeric/algebraic equivalence using exact rational/SymPy simplification with a hard timeout. For Python code tasks, execute candidate functions strictly inside an isolated `subprocess` with `timeout=1.0`, memory limits (`resource.setrlimit`), disabled network/filesystem imports, and hidden unit tests appended *after* user code so candidate code cannot inspect test assertions or cheat via `sys.exit(0)`.',
        'Upgrade `lmse/posttrain/grpo.py` with the **Dr. GRPO / DAPO loss kernel**: remove `1/std(r)` from advantage computation (`adv = r - mean`), switch from per-sequence `1/|y_i|` averaging to global token-level averaging `-(min(surr1, surr2) * mask).sum() / mask.sum().clamp_min(1.0)`, expose asymmetric `eps_low=0.20, eps_high=0.28`, and optionally apply an `overlong_mask` that zeros out loss gradients on truncated trajectories hitting `max_new_tokens` without EOS. When running Dynamic Sampling, explicitly increment a global counter `total_generated_tokens` on *every* rolled-out sequence—including discarded all-0 and all-1 groups—so all x-axes remain strictly FLOP-fair.',
        'Verify three hard unit invariants before training `ckpt_reasoner`: (1) **Adversarial Anti-Hack Suite**: assert `reward == 0.0` on double-boxed exploits (`\\boxed{3} or \\boxed{42}`), number-spam (`1, 2, ..., 42`), `sys.exit(0)`, and infinite loops (`while True: pass` returning cleanly in `< 1.2s`); (2) **No-Length-Bias Gradient Test**: feed two negative-advantage trajectories of lengths $50$ and $500$ with identical per-token logprobs into `dr_grpo_dapo_loss` and assert per-token gradient magnitude is identical (`ratio == 1.0`, whereas Vanilla GRPO gives `10.0`); (3) **Nested Brace Equivalence**: verify `\\boxed{\\frac{2}{4}}` matches gold `0.5` cleanly.'
      ],
      fullSnippet: `import re
from fractions import Fraction
import torch

def extract_single_boxed(text: str) -> str | None:
    """Balanced-brace extractor rejecting multi-box gaming exploits."""
    tag = "\\\\boxed{"
    starts, idx = [], 0
    while True:
        pos = text.find(tag, idx)
        if pos == -1:
            break
        starts.append(pos + len(tag))
        idx = pos + len(tag)
    if len(starts) != 1:                # Anti-hack: 0 or >1 boxed answers -> reject!
        return None
    depth, out = 1, []
    for ch in text[starts[0]:]:
        if ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
        out.append(ch)
    return None                         # Unclosed brace -> invalid

def verify_math_answer(response: str, gold_str: str) -> float:
    pred = extract_single_boxed(response)
    if pred is None or len(pred) > 64:
        return 0.0
    def _to_frac(s: str) -> Fraction | None:
        s = re.sub(r"\\s+", "", s).replace("$", "")
        m = re.fullmatch(r"\\\\(?:d|t)?frac\\{([^}]+)\\}\\{([^}]+)\\}", s)
        try:
            return Fraction(m.group(1)) / Fraction(m.group(2)) if m else Fraction(s)
        except Exception:
            return None
    p_val, g_val = _to_frac(pred), _to_frac(gold_str)
    if p_val is not None and g_val is not None:
        return 1.0 if p_val == g_val else 0.0
    return 1.0 if pred.strip() == gold_str.strip() else 0.0

def dr_grpo_dapo_loss(
    logp: torch.Tensor, old_logp: torch.Tensor, rewards: torch.Tensor,
    resp_mask: torch.Tensor, group_size: int,
    eps_low: float = 0.20, eps_high: float = 0.28, truncated_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Bias-free Dr. GRPO + DAPO (no std div, token-level mean, Clip-Higher)."""
    grouped = rewards.float().view(-1, group_size)
    adv_unnorm = (grouped - grouped.mean(dim=-1, keepdim=True)).reshape(-1)  # Dr. GRPO: no /std
    zero_var_frac = float((grouped.std(dim=-1, unbiased=False) < 1e-6).float().mean().item())
    mask = resp_mask.float()
    if truncated_mask is not None:      # Overlong filtering: mask out truncated traces
        mask = mask * (~truncated_mask).float().unsqueeze(-1)
    ratio = torch.exp((logp - old_logp.detach()).clamp(-20.0, 20.0))
    adv = adv_unnorm.detach().unsqueeze(-1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
    # DAPO token-level loss: equal gradient weight per token across batch (zero length bias)
    loss = -(torch.minimum(surr1, surr2) * mask).sum() / mask.sum().clamp_min(1.0)
    with torch.no_grad():
        hi_clip = ((ratio > 1.0 + eps_high) & (adv > 0) & (mask > 0)).float().sum()
        lo_clip = ((ratio < 1.0 - eps_low) & (adv < 0) & (mask > 0)).float().sum()
        denom = mask.sum().clamp_min(1.0)
    return loss, {"loss": float(loss), "zero_var_frac": zero_var_frac,
                  "hi_clip_frac": float(hi_clip / denom), "lo_clip_frac": float(lo_clip / denom)}`,
      resources: [
        { ref: 'repo_verl', note: 'Cross-check balanced-brace math extraction and token-level DAPO loss against verl’s `math_verify` and `core_algos`.' },
        { ref: 'cs336_s5', note: 'Verify your Countdown and GSM8K verifier edge cases against CS336 Assignment 5 grading helpers.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a 4-arm RLVR study starting from `ckpt_sft` on Countdown + GSM8K-subset (or sandboxed Python unit tests) using `serving_engine_v1`, strictly matching the x-axis on **total generated rollout tokens**: (1) `Vanilla GRPO` (`1/|y_i|`, `/std`, symmetric $\\epsilon=0.2$), (2) `Dr. GRPO` (token-level/constant norm, no `/std`), (3) `DAPO` (`Dr. GRPO` + `Clip-Higher` $\\epsilon_{\\mathrm{high}}=0.28$ + `Dynamic Sampling` + overlong mask), and (4) a deliberate **Permissive-Verifier Control** (`gold in response`) run for 150 steps to capture and archive a live reward-hacking forensics trace.',
        'Monitor five decisive telemetry signals: (a) **Mean Length of Correct vs. Incorrect Responses** plotted separately! (Vanilla GRPO’s smoking gun: `wrong_len` climbs sharply faster than `correct_len`, whereas Dr. GRPO/DAPO keeps `wrong_len` bounded); (b) **Token Entropy $H_t$** (`Vanilla GRPO` crashes toward `<0.08` early; `Clip-Higher` sustains healthy `0.15–0.35` exploration); (c) **Zero-Variance Group %** and **Effective Rollout Efficiency** (`kept_tokens / total_generated_tokens` under Dynamic Sampling); (d) **Train vs. Held-out Verifiable Accuracy** (under the permissive verifier, Train Reward rockets to `>0.95` while Hardened-Verifier Held-out Acc crashes to `<0.10`!); and (e) **Qualitative Trace Audit** of 15 random rollouts from your best checkpoint, frozen as **`ckpt_reasoner`**.'
      ],
      resources: [
        { ref: 'deepseek_r1', note: 'Compare your `correct_len` vs `wrong_len` trajectories against DeepSeek-R1’s response-length evolution charts.' },
        { ref: 'lilian_reward_hack', note: 'Document your deliberate permissive-verifier exploit trace using the reward-hacking forensics taxonomy.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2’s sharpest critique of DAPO/RLVR papers is **Dynamic-Sampling FLOP Concealment**: plotting held-out accuracy against *optimizer steps* makes Dynamic Sampling look $2\\times$ faster than Vanilla GRPO when, in reality, filtering out 60% all-0/all-1 groups consumed $2.5\\times$ more rollout GPU-hours behind the scenes! A second fatal flaw is **Contaminated Math/Code Benchmarks**: Qwen2.5/Qwen3-Base has seen massive public math corpora during pretraining; if your RLVR training set overlaps lexically or structurally with your held-out evaluation split, apparent "+25% RL reasoning gains" may just be memorization retrieval triggered by format alignment.',
        'Refute both criticisms cleanly: (1) plot every RLVR curve with **Total Generated Rollout Tokens (including discarded Dynamic Sampling rollouts)** AND wall-clock GPU-minutes on the x-axis; (2) test `ckpt_reasoner` on a **freshly generated procedural split** (e.g., novel Countdown target numbers or mutated variable/constant GSM8K-Symbolic problems) with zero lexical overlap against training; and (3) separate `correct_len` from `wrong_len` so Reviewer #2 sees directly that length increases reflect genuine reasoning rather than Vanilla GRPO’s $1/|y_i|$ bug.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Use the compute-matched x-axis and contamination audit guidelines before freezing `ckpt_reasoner`.' },
        { ref: 'mit_1805', note: 'Report paired bootstrap CIs on the fresh procedural holdout split to verify Dr. GRPO/DAPO gains over Vanilla GRPO.' }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day **Adaptive Difficulty Curriculum** prototype in `lmse-lab/experiments/w13_adaptive_curriculum.py` targeting Dynamic Sampling’s wasted-rollout bottleneck. Maintain an exponentially smoothed rolling empirical pass rate $\\hat{p}_q \\in [0, 1]$ for every training prompt $q$ (initialized at $0.5$), and sample each training mini-batch proportionally to $w_q = \\hat{p}_q(1 - \\hat{p}_q) + \\tau$ (with small exploration floor $\\tau = 0.05$ so solved/unsolved prompts are still revisited occasionally to prevent forgetting).',
        'Compare `Uniform + Dynamic Sampling` vs. `Adaptive Curriculum + Dr. GRPO/Clip-Higher` at **strictly equal total generated rollout tokens** on `Qwen-0.5B/1.5B`. Measure (1) fraction of wasted zero-variance rollouts over training, (2) held-out procedural accuracy, and (3) check the specific predicted failure mode: does focusing on medium-difficulty prompts cause catastrophic forgetting on easy format-compliance prompts when $\\tau = 0.0$ vs. $\\tau = 0.05$?'
      ],
      resources: [
        { ref: 'repo_verl', note: 'Inspect verl’s dataset sampler hooks to see how online difficulty-weighted prompt sampling integrates with RLVR loops.' },
        { ref: 'cs224n_proposal', note: 'Pre-register the waste-reduction target and the $\\tau = 0$ forgetting control before running the 1-day sweep.' }
      ]
    }
  },

  27: {
    stage1: {
      commentary: [
        'When DeepSeek-R1-Zero stunned the field by spontaneously emitting self-reflective reasoning turns (`"Wait, let me double-check that step..."`) under pure RLVR from a Base model, a foundational scientific debate immediately erupted: **does RLVR genuinely expand a model’s reasoning boundary beyond its Base checkpoint, or does it merely sharpen probability mass onto solutions the Base model could already sample given enough tries?** Answering that question rigorously requires abandoning single-shot greedy accuracy (`pass@1`) and separating **policy concentration (`pass@1`, `maj@k`)** from **exploratory capability coverage (`pass@k` at large $k$)**.',
        'Relying on greedy `pass@1` alone creates a massive blind spot. A Base checkpoint might score only $18\\%$ on `pass@1` because its probability mass is spread diffusely across valid reasoning paths, formatting mistakes, and unfinished tangents—yet score $78\\%$ on `pass@32`! If RLVR boosts `pass@1` from $18\\% \\to 55\\%$ while *shrinking* `pass@32` from $78\\% \\to 70\\%$ (a phenomenon documented by Yue et al., 2025), then RL acted primarily as a distribution sharpener rather than a discovery engine. Conversely, true frontier reasoning requires monitoring the entire `pass@k` curve ($k \\in \\{1, 2, 4, 8, 16, 32\\}$) alongside the **R1-Zero vs. Cold-Start+RL vs. Strong-to-Weak Distillation** triad.',
        'At small model scales (0.5B–3B—exactly our lab regime!), this triad exposes a striking empirical asymmetry: pure `R1-Zero` directly from Base struggles with readability, language mixing, and sparse exploration rewards on hard multi-step problems, whereas **Cold-Start CoT SFT** stabilizes structure before RL, and **SFT Distillation** from verified frontier teacher traces often crushes pure RL on `pass@1`—yet can still lose out in exploratory diversity or out-of-distribution generalization compared to RL-tuned models. Measuring *whether* backtracking keywords (`"Wait..."`) genuinely flip wrong derivations into right ones (`wrong->right > right->wrong`) separates real self-verification from superficial stylistic mimicry.'
      ],
      resources: [
        { ref: 'deepseek_r1', note: 'Read Sections 2–3 (R1-Zero, Cold Start, Rejection Sampling, and 1.5B–7B Distillation tables) for the canonical reasoning scaling triad.' },
        { ref: 'qwen3_tech', note: 'Compare Qwen3’s strong-to-weak on-policy distillation against DeepSeek-R1’s off-policy SFT distillation for small reasoning checkpoints.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Derive the **exact unbiased combinatorial estimator of `pass@k`** (Chen et al., 2021, Codex) and expose why naive estimation fails. Given $n \\ge k$ independent samples drawn at temperature $T > 0$ from a problem of which $c \\in \\{0, \\dots, n\\}$ pass verification, the probability that a uniformly chosen subset of size $k$ contains *zero* correct solutions is the hypergeometric ratio $\\binom{n-c}{k} / \\binom{n}{k}$. Subtracting from $1$ yields $\\widehat{\\mathrm{pass}@k} = 1 - \\frac{\\binom{n-c}{k}}{\\binom{n}{k}} = 1 - \\prod_{i=0}^{k-1} \\left(1 - \\frac{c}{n - i}\\right)$ (identically $1.0$ whenever $n - c < k$). Never compute $\\binom{n}{k}$ via raw factorials (overflows 64-bit floats by $n=171$) and never use the naive plug-in $1 - (1 - c/n)^k$: sampling *with* replacement underestimates the true `pass@k` substantially whenever $k$ approaches $n$ (e.g., at $n=20, c=4, k=5$, naive gives $0.672$ vs. exact unbiased $0.7183$—a massive $4.6$-point systematic bias!).',
        'Now formalize **Canonical Majority Voting (`maj@k`)** and its interaction with decoding temperature $T$: $\\mathrm{maj}@k(\\mathbf{y}) = \\mathbb{1}\\!\\left[\\arg\\max_{a} \\sum_{i=1}^k \\mathbb{1}[\\operatorname{canon}(\\operatorname{extract}(y_i)) = a] = \\operatorname{canon}(a^*)\\right]$. Notice two subtle statistical properties. First, unlike `pass@k` (which requires an oracle verifier at test time and measures *upper-bound coverage*), `maj@k` is an **unsupervised test-time inference algorithm** whose accuracy converges to $1.0$ as $k \\to \\infty$ *if and only if* the single most frequent modal answer is the correct answer (if the model holds a systematic misconception that outputs the same wrong answer $60\\%$ of the time, `maj@k` converges to $0\\%$ even while `pass@k` approaches $100\\%$!). Second, **canonicalization is mandatory**: if 3 rollouts output `1/2`, 2 output `0.5`, and 4 output a wrong integer `2`, raw string voting declares `2` the winner (`4 > 3 > 2`), whereas symbolic canonicalization merges `1/2` and `0.5` into `5` winning votes!',
        'Finally, formalize the **Self-Correction Transition Matrix** to audit emergent "Aha moments" rigorously (Huang et al., 2024). Segment any long-CoT trace into an initial tentative conclusion $a_{\\mathrm{init}}$ (prior to the first self-verification pivot such as `"Wait"`, `"Let me re-check"`, `"Hold on"`) and the final boxed answer $a_{\\mathrm{final}}$. Compute the four conditional counts: `R->R` (stable correct), `W->R` (genuine self-correction), `R->W` (destructive overthinking flip), and `W->W` (unrecovered error). Net self-correction value is strictly $\\Delta_{\\mathrm{SC}} = P(\\text{W} \\to \\text{R}) - P(\\text{R} \\to \\text{W})$: on pure SFT or prompted models without RL feedback, $\\Delta_{\\mathrm{SC}}$ is frequently **negative** (the model talks itself out of right answers!), whereas well-trained RLVR pushes $\\Delta_{\\mathrm{SC}} > 0$.'
      ],
      resources: [
        { ref: 'deepseek_r1', note: 'Study Section 2.2.3 (Aha moment case study) and evaluate it quantitatively using the `W->R` vs `R->W` transition metric.' },
        { ref: 'cs336_s5', note: 'Check exact `pass@k` and temperature/top-p sampling settings used in Stanford CS336 reasoning evaluations.' },
        { ref: 'mit_1805', note: 'Review hypergeometric variance and bootstrap uncertainty estimation over finite $n=32$ sample pools.' }
      ]
    },
    stage3: {
      synthesis: [
        '**Chen et al. (2021, Codex)** established the statistical metrology of reasoning and code evaluation—introducing the unbiased `pass@k` estimator and showing clean log-linear scaling of coverage with sample count $k$ on HumanEval. Four years later, **DeepSeek-AI (2025, DeepSeek-R1)** paired that exact evaluation lens with large-scale GRPO over verifiable math and code tasks, proving that pure RLVR (`R1-Zero`) induces emergent test-time verification and reflection without a single human-written CoT demonstration, while a multi-stage pipeline (`Cold-Start SFT -> RLVR -> Rejection Sampling -> Distillation`) achieves frontier reasoning at 671B and transfers remarkably well down to 1.5B–7B dense checkpoints.',
        'The sharpest unresolved scientific tension in 2025–2026 reasoning research lies directly at the intersection of these two papers: **distillation vs. RL exploration at small scale**, and **sharpening vs. true capability expansion**. DeepSeek-R1 Table 5 showed that `R1-Distill-Qwen-32B` (pure SFT on 800k R1 traces) crushed `Qwen-32B-Zero` (pure RLVR from Base) by +25 points on AIME 2024—proving that small models struggle to discover deep search heuristics from scratch via sparse RL. Yet follow-up `pass@k` boundary audits (Yue et al., 2025) revealed that standard `pass@1`-focused GRPO often contracts `pass@128` coverage relative to Base, motivating new **pass@k-aware RL objectives** and **on-policy distillation** (Qwen3) designed to boost `pass@1` without pruning away exploratory reasoning modes.'
      ],
      paperGuides: {
        deepseek_r1: 'Read Section 2.2 (R1-Zero RL template, Figure 2–3 accuracy & response length growth), Section 2.3 (4-stage R1 pipeline), Section 3.2 Table 5 (Distillation vs. Pure RL on 1.5B/7B/14B/32B—the single most important table for small-scale researchers!), and Section 4 (Unsuccessful Attempts: why PRMs and MCTS hit walls at scale).',
        codex_passk: 'Read Section 2 (Evaluation metric derivation and Figure 3 showing the exact unbiased estimator vs. high-variance naive sampling) and Section 3.2 (Temperature optimization: why optimal sampling temperature $T^*$ increases monotonically with $k$—low $T \\approx 0.2$ wins `pass@1` while higher $T \\approx 0.8$ wins `pass@100`!).'
      },
      resources: [
        { ref: 'qwen3_tech', note: 'Read Qwen3’s Strong-to-Weak Distillation section to see how KL-minimizing on-policy distillation beats pure off-policy R1 SFT distillation.' },
        { ref: 'repo_verl', note: 'Inspect verl’s batched vLLM `n=32` evaluation driver for fast `pass@k` and `maj@k` benchmarking.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/eval/reasoning_eval.py`, implement `unbiased_pass_at_k` in exact numerically stable product form `1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))` (with explicit guards `assert 1 <= k <= n` and `if n - c < k: return 1.0`), avoiding factorial overflow completely for arbitrarily large $n$. Pair it with a **multi-subset unbiased `maj@k` estimator**: given $n=32$ cached rollouts per problem, rather than computing `maj@8` on just the first 8 rollouts (which is noisy!), average exact `maj@k` accuracy over $B=200$ random $k$-element subsets drawn without replacement from the $n=32$ pool (using deterministic seeded RNG), returning both the mean and bootstrap standard error.',
        'Build a **symbolic canonicalizer** (`canonicalize_answer`) before tallying `maj@k` votes: normalize LaTeX wrappers (`\\text{}`, `$`, trailing periods), convert `\\frac{a}{b}`, decimals (`0.50`), percentages, and integers into exact reduced `Fraction` keys (falling back to stripped lowercase strings for non-numeric answers), and filter out malformed `None` extractions so unparseable gibberish never wins a plurality vote by default! Alongside `pass@k` and `maj@k`, implement a lightweight **Backtracking & Self-Correction Auditor** that scans traces for verification cues (`"wait"`, `"let me check"`, `"re-check"`, `"mistake"`, `"actually"`), extracts the last numeric/boxed candidate *before* the pivot vs. the final boxed answer, and tallies `(W->R, R->W, R->R, W->W)` plus net gain $\\Delta_{\\mathrm{SC}}$.',
        'Lock in four exact unit invariants before running the 5-model comparison: (1) **Boundary identities**: `pass_at_k(n, 0, k) == 0.0`, `pass_at_k(n, n, k) == 1.0`, `pass_at_k(n, c, 1) == c / n`, and `pass_at_k(20, 4, 5)` equals `0.718266...` within `1e-6`; (2) **Monotonicity**: verify `pass@1 <= pass@2 <= pass@4 <= pass@8 <= pass@16 <= pass@32` on every problem; (3) **Canonical merge invariant**: assert `maj_at_k(["1/2", "0.5", "0.50", "2", "2"], gold="1/2")` merges the three equivalent forms (`3 > 2`) and returns `1.0`; (4) **No-`None` plurality**: assert 3 unparseable outputs plus 2 valid correct outputs selects the valid correct answer rather than `None`.'
      ],
      fullSnippet: `import re
from collections import Counter
from fractions import Fraction
import numpy as np

def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact numerically stable unbiased Codex pass@k estimator."""
    if not (1 <= k <= n):
        raise ValueError(f"Require 1 <= k <= n, got k={k}, n={n}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1, dtype=np.float64)))

def canonicalize_answer(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = re.sub(r"\\s+", "", raw.strip()).strip("$.,;")
    m = re.fullmatch(r"\\\\(?:d|t)?frac\\{([^}]+)\\}\\{([^}]+)\\}", s)
    try:
        val = Fraction(m.group(1)) / Fraction(m.group(2)) if m else Fraction(s)
        return f"FRAC:{val.numerator}/{val.denominator}"
    except Exception:
        return s.lower() if s else None

def maj_at_k_subsampled(raw_preds: list[str | None], gold: str, k: int,
                        n_trials: int = 200, seed: int = 42) -> float:
    """Low-variance canonical maj@k averaged over k-subsets of n rollouts."""
    canon_gold = canonicalize_answer(gold)
    canon_preds = [canonicalize_answer(p) for p in raw_preds]
    n = len(canon_preds)
    assert 1 <= k <= n
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_trials):
        idxs = rng.choice(n, size=k, replace=False)
        valid = [canon_preds[i] for i in idxs if canon_preds[i] is not None]
        if not valid:
            continue
        winner = Counter(valid).most_common(1)[0][0]
        hits += int(winner == canon_gold)
    return hits / n_trials

PIVOT_RE = re.compile(r"\\b(wait|hold on|double[- ]check|re-?check|actually|mistake)\\b", re.I)

def audit_self_correction(trace: str, init_pred: str | None, final_pred: str | None, gold: str) -> str:
    """Classify trace transition into {no_pivot, W->R, R->W, R->R, W->W}."""
    if not PIVOT_RE.search(trace) or init_pred is None:
        return "no_pivot"
    g = canonicalize_answer(gold)
    ok_init = canonicalize_answer(init_pred) == g
    ok_final = canonicalize_answer(final_pred) == g
    return f"{'R' if ok_init else 'W'}->{'R' if ok_final else 'W'}"`,
      resources: [
        { ref: 'cs336_s5', note: 'Verify your `unbiased_pass_at_k` and `canonicalize_answer` outputs against CS336 Assignment 5 math evaluation tests.' },
        { ref: 'vllm_docs', note: 'Use batched `n=32` prefix-shared generation settings (mirrored in `serving_engine_v1`) for rapid multi-checkpoint evaluation.' }
      ]
    },
    stage5: {
      protocol: [
        'Evaluate five checkpoints on the exact same held-out reasoning test set (150–300 problems) using `serving_engine_v1` to sample $n = 32$ independent rollouts per problem at fixed exploratory sampling ($T = 0.7, \\text{top\\_p} = 0.95$), plus a separate greedy $T = 0.0$ `pass@1` row: (1) `Qwen-Base`, (2) `ckpt_sft`, (3) `R1-Zero` (pure Dr. GRPO/DAPO directly from `Qwen-Base`, zero SFT), (4) `ckpt_reasoner` (`Cold-Start SFT + GRPO`), and (5) `Cold-Start-Distill` (SFT on verified long-CoT teacher traces at matched compute).',
        'Plot two primary multi-curve figures: (a) **`pass@k` for $k \\in \\{1, 2, 4, 8, 16, 32\\}$** across all 5 checkpoints—look specifically for the **Base vs. RLVR crossover** where `ckpt_reasoner` crushes `Qwen-Base` at `pass@1` ($+20\\text{–}35\\%$) while `Qwen-Base` narrows the gap or crosses above at `pass@32` if RLVR over-sharpened entropy! (b) **`maj@k` vs. `pass@k` gap**—healthy reasoning models narrow the gap between unsupervised `maj@16` and oracle `pass@16`; a stagnant `maj@32` paired with high `pass@32` reveals a systematic modal misconception. Finally, report the **Self-Correction Transition Table** (`pivot_rate`, `W->R`, `R->W`, and net $\\Delta_{\\mathrm{SC}}$): confirm whether `R1-Zero` and `ckpt_reasoner` achieve strictly positive $\\Delta_{\\mathrm{SC}}$ while `Cold-Start-Distill` exhibits higher `pivot_rate` (more `"Wait..."` tokens) with smaller or larger net `W->R` yield.'
      ],
      resources: [
        { ref: 'deepseek_r1', note: 'Compare your 5-way small-model table (`Base`, `R1-Zero`, `SFT+RL`, `Distill`) directly against DeepSeek-R1 Table 5.' },
        { ref: 'mit_1805', note: 'Compute 95% bootstrap confidence bands around every `pass@k` and `maj@k` curve across held-out problems.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2 immediately flags two fatal evaluation errors in reasoning papers. First, **Temperature Confounding in `pass@k`**: evaluating `Base` at $T = 0.0$ (where all 32 samples are identical, pinning `pass@32 == pass@1`) or evaluating an RLVR model at $T = 0.2$ while running Base at $T = 0.8$ manufactures fake `pass@1` wins or fake `pass@32` drops! Codex (Chen et al., 2021) proved that optimal temperature $T^*(k)$ shifts upward with $k$; any fair comparison must either evaluate all models at identical fixed $(T, \\text{top\\_p})$ OR tune $T^*(k)$ cleanly for *both* Base and RLVR on a dev split. Second, **Keyword-Counting "Aha Moment" Theater**: claiming RL induced self-verification purely because the frequency of `"Wait"` increased $5\\times$—without auditing whether those turns actually flipped `W->R` more often than `R->W`—is pure cargo-cult science.',
        'Pre-empt both critiques by reporting (1) both fixed-temperature ($T=0.7$) curves AND greedy ($T=0.0$) `pass@1` in the same table, (2) exact `W->R` vs. `R->W` transition counts audited across at least 100 traces, and (3) readability/language-mixing defect rates for `R1-Zero` vs. `Cold-Start + RL` so the trade-off between pure RL and Cold-Start SFT is completely transparent.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Verify temperature parity and avoid unverified qualitative claims when analyzing emergent reasoning behaviors.' },
        { ref: 'mit_1805_studio', note: 'Check statistical significance of net self-correction gain $\\Delta_{\\mathrm{SC}} = P(\\text{W}\\to\\text{R}) - P(\\text{R}\\to\\text{W}) > 0$.' }
      ]
    },
    stage7: {
      blueprint: [
        'Implement a 1-day **Pass@k-Aware GRPO Objective** prototype inside `lmse-lab/experiments/w14_passk_rl.py` attacking small-model exploration collapse (`pass@32` shrinkage). Instead of standard `pass@1`-focused binary advantages $\\hat{A}_i = r_i - \\bar{r}$, derive exact **leave-one-out `pass@k` marginal utility weights** (for target $k = 4$ inside group size $G = 8$): when a prompt has $c \\ge 1$ correct trajectories out of $G$, the marginal contribution of a correct rollout to `pass@k` is highest when $c = 1$ (scarce discovery!) and decays smoothly toward $0$ when $c \\ge 4$ (redundant mode), whereas negative rollouts receive milder suppression so alternative reasoning paths survive.',
        'Train `Pass@4-GRPO` vs. standard `Dr. GRPO (pass@1)` from identical `ckpt_sft` weights at matched total rollout tokens, then plot the full **`pass@1` through `pass@32` frontier** plus token entropy $H_t$. Falsify whether optimizing `pass@4` utility pushes the `pass@16 / pass@32` Pareto boundary strictly above standard GRPO—and quantify the exact trade-off (if any) on greedy `pass@1`.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Pre-register the `pass@1` vs `pass@16` Pareto comparison and matched rollout-token budget before training.' },
        { ref: 'repo_verl', note: 'Use your modular advantage hook in `grpo.py` (mirroring verl’s pluggable advantage estimators) to isolate the exact effect of `pass@k` utility weighting.' }
      ]
    }
  },

  28: {
    stage1: {
      commentary: [
        'Outcome-only evaluation—whether Majority Voting (`maj@N`) or Best-of-$N$ with an Outcome Reward Model (ORM)—suffers from a glaring structural inefficiency on multi-step reasoning: if a solver gets steps 1 through 4 completely right and slips on a sign error at step 5, an ORM throws the entire trajectory in the trash, providing zero guidance about *where* the derivation broke and wasting 100% of the decode budget on dead-end prefixes. **Process Reward Models (PRMs)** unlock **Test-Time Compute (TTC) Scaling** by scoring every intermediate reasoning step $v_\\psi(x, s_{1:t}) \\in [0, 1]$, enabling tree search and Step-Level Beam Search to prune doomed branches early and focus inference FLOPs on promising partial proofs.',
        'Historically, PRMs faced a fatal scaling bottleneck: Lightman et al. (2023, *Let’s Verify Step by Step*) relied on 800,000 expensive human-annotated step labels (`PRM800K`). **Monte-Carlo Rollout Labeling** (Wang et al., *Math-Shepherd*) breaks that bottleneck automatically: from every step boundary $s_{1:t}$ of a trajectory produced by `ckpt_reasoner`, draw $M$ Monte-Carlo rollouts to completion and label step $t$ with its empirical probability of reaching a verified correct answer, $y_t^{\\mathrm{MC}} = \\frac{1}{M}\\sum_{m=1}^M \\mathbb{1}[\\operatorname{verify}(\\tau_m) = 1]$. That automated value target turns any deterministic RLVR verifier into a step-level PRM generator—while introducing a crucial subtle bias (rollout-policy dependence: a brilliant non-standard step gets labeled $0$ if a weak completer fails to finish it!).',
        'Armed with `ckpt_prm`, the real scientific discovery comes from **Compute-Optimal Test-Time Scaling (Snell et al., 2024)**: there is no single universal search algorithm! Stratifying problems by difficulty reveals that Easy problems need almost zero search (simple `pass@1` or `maj@4`), Medium problems see dramatic $4\\times$ token efficiency gains from **Step-Level Beam Search**, and Hard problems expose argmax Best-of-$N$ to severe **PRM Goodharting** (where a single false-positive PRM hallucination beats 31 honest traces—making **PRM-Weighted Majority Voting** vastly more robust at large $N$!).'
      ],
      resources: [
        { ref: 'deepseek_r1', note: 'Read Section 4 (Unsuccessful Attempts: Process Reward Models & MCTS) to understand both why PRMs excel at inference search and where they struggle inside online RL.' },
        { ref: 'cs336_vid_align', note: 'Review test-time verification, ORM vs. PRM credit assignment, and compute-matched inference scaling.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Inspect the **Monte-Carlo PRM objective** term-by-term: given prompt $x$ and partial reasoning prefix $s_{1:t}$ terminating at step delimiter $t$ (e.g., `\\n\\n` or `Step k:`), draw $M$ independent completion rollouts $\\tau_1, \\dots, \\tau_M \\sim \\pi_{\\mathrm{completer}}(\\cdot \\mid x, s_{1:t})$ and define either the soft value estimate $y_t^{\\mathrm{MC}} = \\frac{1}{M}\\sum_{m=1}^M \\mathbb{1}[\\operatorname{verify}(x, s_{1:t}, \\tau_m)=1]$ (value function $V^\\pi(s_{1:t})$) or the optimistic hard label $y_t^{\\mathrm{HE}} = \\mathbb{1}[\\exists m: \\operatorname{verify}(\\tau_m) = 1]$ (existence of a valid continuation). Training `ckpt_prm` minimizes causal binary cross-entropy strictly at step-end token positions: $\\mathcal{L}_{\\mathrm{PRM}}(\\psi) = -\\sum_{t=1}^T \\big[y_t^{\\mathrm{MC}} \\log v_\\psi(s_{1:t}) + (1 - y_t^{\\mathrm{MC}})\\log(1 - v_\\psi(s_{1:t}))\\big]$. Notice the vital causal-masking invariance: $v_\\psi(s_{1:t})$ is read from the causal hidden state at step $t$’s delimiter token in a **single forward pass** over the full trajectory—scoring all $T$ steps in $O(1)$ forward passes with zero future-step leakage!',
        'Next, contrast the three trajectory-aggregation and search rules built atop $v_\\psi(s_{1:t})$: (1) **Product vs. Minimum Score**: $S_{\\mathrm{prod}}(y) = \\prod_{t=1}^T v_\\psi(s_{1:t})$ penalizes long trajectories monotonically (multiplying $10$ probabilities of $0.9$ gives $0.35$, unfairly favoring short 2-step guesses!), whereas $S_{\\mathrm{min}}(y) = \\min_{1 \\le t \\le T} v_\\psi(s_{1:t})$ (or final-step $v_\\psi(s_{1:T})$ when trained as a value function!) pinpoints the single weakest/broken reasoning link without length bias. (2) **Argmax Best-of-$N$ vs. PRM-Weighted Majority Voting**: argmax BoN picks $\\arg\\max_i S(y_i)$, which suffers classic extreme-value Goodharting as $N$ grows (out of 64 samples, one wrong path almost inevitably hits a false-positive PRM spike of `0.99`). **Weighted Majority Voting** sums PRM weights per canonicalized answer, $\\operatorname{Score}(a) = \\sum_{i=1}^N \\mathbb{1}[\\operatorname{canon}(\\operatorname{ans}(y_i)) = a] \\cdot S(y_i)$, requiring *both* high PRM confidence AND multi-path consensus—reducing cleanly to unweighted `maj@N` when $S(y_i) \\equiv 1.0$.',
        'Finally, derive exact **Test-Time Compute (FLOP / Token) Accounting** so Beam Search vs. `maj@N` comparisons are scientifically honest. In Step-Level Beam Search with beam width $W$, branching factor $B$ (so $W \\cdot B$ candidate steps are expanded per round, keeping the top $W$), every *pruned* partial branch consumed real autoregressive decode tokens AND PRM scoring forward-pass tokens! Therefore, total compute MUST be measured as $C_{\\mathrm{TTC}} = C_{\\mathrm{gen}}^{\\mathrm{kept}} + C_{\\mathrm{gen}}^{\\mathrm{pruned}} + \\frac{\\Psi_{\\mathrm{PRM}}}{\\Psi_{\\mathrm{gen}}} C_{\\mathrm{PRM\\_prefill}}$ (converted to equivalent generator tokens). Counting only the final $W$ surviving answers hides $3\\text{–}6\\times$ pruned compute and completely invalidates TTC scaling curves.'
      ],
      resources: [
        { ref: 'vllm_docs', note: 'Review prefix-caching and batched beam-step generation mechanics (mirrored in `serving_engine_v1`) to understand shared-prefix KV savings in Step Beam Search.' },
        { ref: 'pku_pdf_infer', note: 'Use KV-cache prefill vs. decode FLOP accounting to convert PRM prefill passes accurately into equivalent generator decode tokens.' },
        { ref: 'lilian_reward_hack', note: 'Connect argmax PRM Best-of-$N$ failure at large $N$ with Goodhart extreme-value exploitation.' }
      ]
    },
    stage3: {
      synthesis: [
        '**Lightman et al. (2023, Let’s Verify Step by Step)** proved decisively on MATH that step-level Process Supervision beats Outcome Supervision (78.2% vs. 72.4% at Best-of-1860) and degrades far more gracefully under test-time scaling because PRMs punish lucky-guess wrong derivations that ORMs reward. **Snell, Lee, Xu, & Kumar (2024, Scaling LLM Test-Time Compute Optimally)** then elevated PRMs from a passive reranker into a general **compute-optimal inference scaling law**: stratifying MATH problems into five difficulty quintiles, they demonstrated that dynamically matching search strategy (`Beam Search` vs. `Best-of-N` vs. `Iterative Revision`) to problem difficulty allows a smaller model with test-time compute to outperform a $14\\times$ larger single-pass model at equal total FLOPs.',
        'Yet comparing Snell et al. (2024) directly against **DeepSeek-R1 (2025, Section 4)** reveals the defining architectural split of 2025–2026 reasoning: **external PRM-guided tree search vs. internalized RLVR long-CoT search**. DeepSeek-R1 explicitly reported that training PRMs *inside online RL* succumbed to reward hacking, high Monte-Carlo labeling cost, and unclear step boundaries on free-form reasoning—leading frontier models (`o1`, `R1`, `Qwen3-Thinking`) to internalize backtracking inside a single long autoregressive stream. Even so, external PRMs and PRM-Weighted Voting remain wildly effective as an **orthogonal test-time multiplier on top of RLVR models** (boosting `ckpt_reasoner` further without extra training), especially when paired with difficulty-adaptive compute routing.'
      ],
      paperGuides: {
        lets_verify: 'Read Section 2–3 (PRM800K human labeling protocol, ORM vs. PRM training setup, and Figure 4 comparing ORM, PRM, and Majority Voting across $N=1\\dots 1860$) and Section 4 (Active learning for PRM data collection); scrutinize how step-product aggregation vs. step-minimum aggregation behaves in Appendix E.',
        ttc_snell: 'Read Section 3–4 (Difficulty binning via oracle/model pass rate, Verifier-based Beam Search vs. Best-of-N vs. Lookahead Search) and Figures 4, 6, and 10 (compute-optimal curves per difficulty bin and the 14x model-size iso-FLOP trade-off); scrutinize Appendix A’s exact FLOP conversion assumptions between pretraining compute and test-time generation tokens.'
      },
      resources: [
        { ref: 'deepseek_r1', note: 'Contrast Snell et al.’s external PRM tree search with DeepSeek-R1 Section 4’s critique of PRMs during online RL.' },
        { ref: 'jax_scaling_book', note: 'Reference inference-time FLOP vs. HBM bandwidth formulas when normalizing Beam Search and PRM scoring budgets.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/posttrain/prm_search.py`, build the full three-stage pipeline cleanly atop `ckpt_reasoner` and `serving_engine_v1`: (1) **Monte-Carlo Step Label Generator**: take training-split prompts strictly disjoint from test, sample trajectories from `ckpt_reasoner`, split each trajectory at structural step boundaries (`\\n\\n` or `Step k:`), and from every prefix $s_{1:t}$ draw $M = 4$ fast completions via `serving_engine_v1` (reusing the prefix KV cache!) to record exact soft target $y_t^{\\mathrm{MC}} \\in \\{0, 0.25, 0.5, 0.75, 1.0\\}$. (2) **Causal `ProcessRewardModel` (`ckpt_prm`)**: attach a scalar linear head onto `ckpt_sft`/`ckpt_reasoner`, evaluate all step-end token positions in a single causal forward pass, and train with `F.binary_cross_entropy_with_logits(step_logits, y_mc)` strictly masked to step-end indices.',
        'Next, implement the unified **Token-Accounted Test-Time Search Engine** covering `maj_vote`, `prm_best_of_n`, `prm_weighted_maj_vote`, and `step_beam_search`. The golden engineering invariant in `step_beam_search` is **complete token accounting**: initialize `tokens_spent = 0`, and on every expansion round—generating `branch_factor` candidate next steps from each of the `beam_width` active prefixes—immediately add `len(new_step_tokens)` for *every* generated candidate (both pruned and surviving!) plus the amortized PRM scoring token equivalent. Score each active candidate via `min` (or `last_step`, configurable for ablation) of its prefix step scores, retire finished candidates (containing `\\boxed{}` or `EOS`) into `completed`, and keep the top `beam_width` unfinished beams until all beams complete or `max_steps` is reached.',
        'Lock in three strict unit invariants before launching the TTC benchmark: (1) **PRM Causal Isolation**: mutate tokens inside step $t+1$ of a 4-step trajectory and assert `max(|v_psi(s_{1:t})_before - v_psi(s_{1:t})_after|) == 0.0` in FP32; (2) **Weighted-Vote Identity**: set all PRM step scores to constant `1.0` and assert `prm_weighted_maj_vote` matches unweighted `maj_vote` identically on 100% of problems; (3) **Exact Budget Accounting**: assert `beam_result["tokens_spent"] >= sum(len(c.tokens) for c in beam_result["completed"])` and verify that pruned branches are visibly counted in `tokens_spent`.'
      ],
      fullSnippet: `from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F

class ProcessRewardModel(nn.Module):
    """Causal single-pass PRM predicting step success prob at delimiter indices."""
    def __init__(self, backbone: nn.Module, d_model: int):
        super().__init__()
        self.backbone = backbone
        self.step_head = nn.Linear(d_model, 1, bias=True)

    def forward_step_logits(self, input_ids: torch.Tensor, attn_mask: torch.Tensor,
                            step_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone.forward_hidden(input_ids, attn_mask)
        logits = self.step_head(hidden.float()).squeeze(-1)   # (B, T)
        return logits[step_mask > 0]                          # strictly causal step-end positions

def prm_bce_loss(step_logits: torch.Tensor, mc_targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(step_logits, mc_targets.float())

def aggregate_prm_score(step_probs: list[float], mode: str = "min") -> float:
    if not step_probs:
        return 0.0
    if mode == "min":  return float(min(step_probs))
    if mode == "last": return float(step_probs[-1])
    prod = 1.0
    for p in step_probs: prod *= p
    return float(prod)

def prm_weighted_majority_vote(candidates: list[tuple[str | None, list[float]]],
                               agg_mode: str = "min") -> str | None:
    """Sum aggregated PRM scores per canonical answer; reduces to maj@N if all scores=1."""
    buckets: dict[str, float] = defaultdict(float)
    for canon_ans, step_probs in candidates:
        if canon_ans is not None:
            buckets[canon_ans] += aggregate_prm_score(step_probs, mode=agg_mode)
    return max(buckets.items(), key=lambda kv: kv[1])[0] if buckets else None

def step_beam_search(step_gen_fn, prm_score_fn, prompt: str,
                     beam_width: int = 4, branch_factor: int = 4,
                     max_steps: int = 8, agg_mode: str = "min") -> dict:
    """Step-level Beam Search with exact token accounting across kept & pruned beams."""
    active = [("", [], 0)]   # (prefix_text, step_probs, n_tokens)
    completed, total_gen_tokens, total_prm_calls = [], 0, 0
    for _ in range(max_steps):
        if not active:
            break
        expanded = []
        for prefix, prev_probs, prev_toks in active:
            for step_txt, step_n_toks, is_done in step_gen_fn(prompt + prefix, n=branch_factor):
                total_gen_tokens += step_n_toks               # Count EVERY branch (kept + pruned!)
                new_prefix = prefix + step_txt
                step_p = float(prm_score_fn(prompt, new_prefix))
                total_prm_calls += 1
                new_probs = prev_probs + [step_p]
                item = (new_prefix, new_probs, prev_toks + step_n_toks)
                (completed if is_done else expanded).append(item)
        expanded.sort(key=lambda it: aggregate_prm_score(it[1], agg_mode), reverse=True)
        active = expanded[:beam_width]
    completed.extend(active)
    completed.sort(key=lambda it: aggregate_prm_score(it[1], agg_mode), reverse=True)
    return {"completed": completed, "total_gen_tokens": total_gen_tokens, "prm_calls": total_prm_calls}`,
      resources: [
        { ref: 'vllm_docs', note: 'Leverage prefix-cached KV reuse in `serving_engine_v1` so `step_gen_fn` expands `branch_factor` continuations without re-prefilling `prompt + prefix`.' },
        { ref: 'mit_65940', note: 'Use MIT 6.5940 inference FLOP accounting when converting `prm_calls` into equivalent generator token budgets.' }
      ]
    },
    stage5: {
      protocol: [
        'First stratify your held-out reasoning test set (strictly disjoint from the MC-PRM labeling prompts!) into three difficulty bins—`Easy` (`pass@16 >= 0.75`), `Medium` (`0.20 <= pass@16 < 0.75`), and `Hard` (`pass@16 < 0.20`)—using baseline `ckpt_reasoner` pass rates. Then evaluate four Test-Time Compute strategies across four matched **Total Equivalent Generated Token Budgets** ($1\\times, 4\\times, 16\\times, 32\\times$ average single-pass length): (1) `Unweighted maj@N`, (2) `PRM Argmax Best-of-N` (`min` vs. `prod`), (3) `PRM-Weighted Majority Voting`, and (4) `Step-Level Beam Search` ($W \\in \\{2, 4\\}, B \\in \\{2, 4\\}$ scaled to exact token budget).',
        'Inspect four diagnostic curves: (a) **Difficulty-Stratified Accuracy vs. Total Equivalent Tokens**: verify Snell et al.’s signature—`maj@N` saturates rapidly on `Easy`, `Step-Beam-Search` dominates `Medium` at $4\\times\\text{–}16\\times$ budgets, and `PRM-Weighted-Vote` outperforms `PRM Argmax BoN` at $32\\times$ as argmax BoN hits PRM Goodhart saturation; (b) **PRM Calibration & AUC** on held-out step prefixes (`AUC > 0.78` healthy; `< 0.60` indicates noisy $M=4$ MC labels or broken step delimiters); (c) **Pruned Token Overhead Ratio** (`pruned_tokens / total_gen_tokens` in Beam Search); and (d) **Error Autopsy** inspecting 10 high-PRM-score wrong solutions to identify false-positive algebraic hallucinations.'
      ],
      resources: [
        { ref: 'mit_1805', note: 'Apply paired bootstrap CIs per difficulty bin so `Beam Search` vs `Weighted Vote` crossings are statistically verified.' },
        { ref: 'cs224n_milestone', note: 'Ensure MC-PRM labeling prompts and test prompts share zero overlap before reporting TTC curves.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2 rejects half of all Test-Time Compute papers on **Dishonest Compute Accounting**: comparing `Step Beam Search (W=4, B=4)` against `Best-of-4` as if both cost "4 trajectories," while silently ignoring (1) all tokens generated inside the 12 pruned partial branches per step, AND (2) the forward-pass compute of scoring every candidate through a 1.5B `ckpt_prm`! A second subtle trap is **Oracle Difficulty Cheating**: stratifying test problems into Easy/Medium/Hard using *test-time ground-truth `pass@16`* to assign adaptive budgets leaks oracle information into the test router!',
        'Defend your TTC paper decisively: (1) convert *all* pruned decode tokens AND PRM prefill passes into a single unified **Total Equivalent FLOPs / Tokens** x-axis (explicitly printing the formula in the figure caption); (2) distinguish strictly between *post-hoc diagnostic stratification* (plotting accuracy on Easy/Medium/Hard bins) and *deployable online routing* (where any adaptive router must estimate difficulty purely from prompt + initial $N_0=2$ step-1 PRM confidence and agreement, with zero access to ground-truth difficulty labels).'
      ],
      resources: [
        { ref: 'mit_6172', note: 'Apply rigorous performance-engineering accounting when normalizing wall-clock latency and FLOPs across search strategies.' },
        { ref: 'lilian_inference', note: 'Reference prefill-vs-decode cost asymmetry when converting PRM scoring passes into equivalent autoregressive decode tokens.' }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day **Early-Exit Adaptive TTC Router** inside `lmse-lab/experiments/w14_adaptive_ttc.py` with zero oracle leakage: on every incoming test prompt, first draw $N_0 = 2$ fast completions from `ckpt_reasoner` and compute their initial agreement (`ans_1 == ans_2`) and minimum `ckpt_prm` score $\\min(S_1, S_2)$. If both trajectories agree AND $\\min(S_1, S_2) > \\tau_{\\mathrm{conf}}$ (say `0.85`), halt immediately (spending only $2\\times$ compute!); otherwise escalate the saved budget into `Step-Beam-Search` or `PRM-Weighted-Vote(N=20)`!',
        'Tune $\\tau_{\\mathrm{conf}}$ on a held-out dev split so the router’s **average total equivalent tokens across the full test set exactly equals uniform $N=8$ `maj@8` / `PRM-Weighted-8`**. Test on a realistic mixed workload (40% Easy / 40% Medium / 20% Hard): falsify whether online confidence-gated early exit lifts overall accuracy at matched average tokens—and measure its exact **false-early-exit rate** (how often two identical wrong answers both fool `ckpt_prm` above $\\tau_{\\mathrm{conf}}$).'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Pre-register the matched-average-token budget and false-early-exit diagnostic before tuning $\\tau_{\\mathrm{conf}}$.' },
        { ref: 'cs224n_milestone', note: 'Verify strict dev-vs-test separation for tuning the early-exit threshold $\\tau_{\\mathrm{conf}}$.' }
      ]
    }
  },

  29: {
    stage1: {
      commentary: [
        'Every production Applied AI engineer eventually hits the hard ceiling of **prompted agent workflows** (ReAct, LangGraph, static MCP tool schemas). Even with exquisitely crafted system prompts and few-shot examples, an instruction-tuned model that has never been trained *inside* multi-turn interactive loops fails predictably when tools push back: it hallucinates `<obs>` search snippets instead of waiting for execution, repeats identical broken queries across 4 turns, forgets prior Python variables after a traceback, or gives up prematurely when a retriever returns noisy partial hits. Prompt engineering cannot rewire a policy’s multi-turn decision geometry because the underlying task is not static text generation—it is a **Partially Observable Markov Decision Process (POMDP)**.',
        'Formalizing an LLM agent as a POMDP transforms how we collect data, mask gradients, and evaluate failures. Each episode $\\tau = (x, a_1, o_1, a_2, o_2, \\dots, a_K)$ interleaves two fundamentally distinct distributions: **agent actions $a_k \\sim \\pi_\\theta(\\cdot \\mid s_{k-1})$** (internal reasoning `<think>` plus structured tool calls `<tool>...</tool>` or final `<answer>`) and **environment observations $o_k \\sim \\mathcal{T}(\\cdot \\mid s_{k-1}, a_k)$** (local BM25/RAG search hits, Python stdout/tracebacks, MCP JSON responses, or timeouts). The single deadliest bug in multi-turn agent training is failing to apply **exact Observation Token Masking ($m_t = 0$ on every prompt and `<obs>...</obs>` token)**: computing cross-entropy loss on environment text actively trains the LLM to *simulate and hallucinate fake tool outputs* rather than querying the real environment!',
        'Before jumping to online multi-turn RL (Session 30), **STaR / Rejection Sampling Fine-Tuning (RFT, Zelikman et al., 2022)** provides the essential multi-turn bootstrapping bridge: roll out $G$ live interactive trajectories inside a deterministic, sandboxed `AgentEnv`, filter strictly to verified task-success trajectories ($R(\\tau) = 1$), apply exact BPE-safe observation masking, and re-initialize fine-tuning from `ckpt_sft` each round. Crucially, building a fast, hardened local `AgentEnv` (with optional fault injection and a granular 5-bucket Failure Taxonomy) converts your industrial RAG/MCP engineering instincts into rigorous, reproducible agent science.'
      ],
      resources: [
        { ref: 'lilian_agents', note: 'Review Lilian Weng’s LLM Autonomous Agents monograph to map prompted ReAct/tool-use failure modes onto formal POMDP states and actions.' },
        { ref: 'cs336_s5', note: 'Study multi-turn rollout collection, exact assistant-action span masking, and rejection-sampling fine-tuning mechanics.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Write out the exact **POMDP trajectory likelihood** for a $K$-turn agent episode $\\tau = (x, a_1, o_1, \\dots, a_K)$: $p_\\theta(\\tau \\mid x) = \\prod_{k=1}^K \\pi_\\theta(a_k \\mid x, a_{<k}, o_{<k}) \\cdot \\mathcal{T}(o_k \\mid s_{k-1}, a_k)$. Taking logarithms and differentiating with respect to policy parameters $\\theta$ causes the environment transition kernel $\\log \\mathcal{T}(o_k \\mid s_{k-1}, a_k)$ to vanish identically because $\\mathcal{T}$ does not depend on $\\theta$: $\\nabla_\\theta \\log p_\\theta(\\tau \\mid x) = \\sum_{k=1}^K \\sum_{t \\in a_k} \\nabla_\\theta \\log \\pi_\\theta(\\tau_t \\mid \\tau_{<t})$. That single identity is the mathematical proof of **Observation Token Masking**! Including observation tokens $o_k$ in the gradient sum injects a spurious term $\\sum_{t \\in o_k} \\nabla_\\theta \\log \\pi_\\theta(o_{k,t} \\mid \\dots)$ that forces the policy to become an unconditional world-model predictor of noisy search snippets and Python tracebacks—destroying tool-calling fidelity and inducing `<obs>` hallucination.',
        'Now dissect **STaR / RFT’s iterative objective and re-initialization rule**: $\\mathcal{L}_{\\mathrm{RFT}}^{(r)}(\\theta) = -\\mathbb{E}_{\\tau \\sim \\mathcal{D}_{\\mathrm{verified}}^{(r)}}\\!\\left[\\frac{1}{\\sum_t m_t} \\sum_t m_t \\log \\pi_\\theta(\\tau_t \\mid \\tau_{<t})\\right]$, where $m_t = \\mathbb{1}[\\tau_t \\in \\bigcup_{k=1}^K a_k]$ and $\\mathcal{D}_{\\mathrm{verified}}^{(r)} = \\mathcal{D}_{\\mathrm{verified}}^{(r-1)} \\cup \\{\\tau \\sim \\pi_{r-1} : R(\\tau) = 1\\}$. Notice two subtle mathematical properties: (1) RFT is equivalent to **Reward-Weighted Regression (RWR)** with binary weights $w(\\tau) = \\mathbb{1}[R(\\tau) = 1]$, meaning it provides **zero negative gradient** on failed trajectories ($R(\\tau) = 0$)—it can only imitate lucky wins and cannot actively push away from high-probability tool-error traps; (2) **Always re-initialize $\\theta^{(r)}$ from the clean `ckpt_sft` anchor** on each round (training on the accumulated deduplicated pool $\\mathcal{D}_{\\mathrm{verified}}^{(r)}$) rather than fine-tuning sequentially $\\pi_1 \\to \\pi_2 \\to \\pi_3$, because continual fine-tuning on tiny self-generated rounds rapidly collapses policy entropy and causes catastrophic forgetting of base reasoning skills.',
        'Finally, examine **BPE Token-Boundary Alignment under Multi-Turn Masking**: a notorious implementation bug occurs when you concatenate raw strings `full_text = prompt + a1 + o1 + a2` and tokenize the entire transcript once at the end! Because BPE merges whitespace and delimiter characters across adjacent spans (e.g., merging `</tool>`’s trailing newline with `<obs>`), character-to-token offsets drift by 1–2 tokens, silently leaking `loss_mask = 1` onto `<obs>` delimiters or masking out the agent’s stop token `</tool>`! The mathematically exact solution is **incremental turn-by-turn token concatenation** (maintaining exact token IDs and a parallel `action_mask` array as each turn is generated and each observation is tokenized with explicit boundary delimiters), guaranteeing 100.0% span fidelity.'
      ],
      resources: [
        { ref: 'repo_search_r1', note: 'Inspect Search-R1’s exact multi-turn trajectory builder and `info_mask` / observation-masking logic.' },
        { ref: 'deepseek_r1', note: 'Read Section 2.3.3 (Writing and General QA Rejection Sampling + SFT) for practical trajectory deduplication and filtering heuristics.' },
        { ref: 'cs336_s5', note: 'Cross-check multi-turn token span alignment and EOS/stop-string termination rules.' }
      ]
    },
    stage3: {
      synthesis: [
        '**Zelikman et al. (2022, STaR)** introduced the clean self-bootstrapping loop—sampling rationales, filtering by verifiable answer correctness, and re-training from the base model—proving that LLMs can bootstrap multi-step reasoning without human trajectory labels (and adding *rationalization* with ground-truth hints when initial `pass@G` is zero). **Jimenez et al. (2024, SWE-bench)** raised the stakes from single-turn math to realistic, multi-turn software engineering POMDPs inside isolated Docker repositories evaluated strictly by `FAIL_TO_PASS` and `PASS_TO_PASS` unit tests, exposing how brutally real environments punish hallucinated tool outputs, poor search queries, and context overflow.',
        'Bridging STaR and SWE-bench surfaces the central limitation of purely supervised/RFT agent learning: **the exploration plateau and lack of negative credit assignment**. When a task requires 3–5 sequential tool calls (e.g., searching Entity A, extracting a bridge entity, querying Entity B, and running a Python calculation), RFT succeeds rapidly on tasks where `ckpt_sft` already achieves non-zero `pass@8`, yet stalls completely on harder tasks where initial success rate is near zero—and reinforces sloppy 5-turn wandering chains just as strongly as crisp 2-turn solutions because every `R=1` trace gets equal imitation weight. That exact ceiling motivates our transition to online Multi-Turn Agentic RL in Session 30.'
      ],
      paperGuides: {
        star: 'Read Section 3 (Algorithm 1: STaR loop, re-initialization from base model every outer iteration, and Section 3.1 Rationalization) and Figure 3–4 (CommonsenseQA & GSM8K round-over-round bootstrapping curves); scrutinize why rationalization (conditioning on the answer to generate a trace) can leak backward-reasoning artifacts that fail at test time.',
        swe_bench: 'Read Section 2–3 (Repository-level task construction, isolated execution harness, `FAIL_TO_PASS` vs. `PASS_TO_PASS` test invariants) and Section 5 (Failure analysis: oracle retrieval vs. BM25 retrieval drop-off, malformed patch syntax, and multi-file navigation errors); scrutinize the data-leakage and git-history sandbox exploits later audited in SWE-bench Verified.'
      },
      resources: [
        { ref: 'lilian_agents', note: 'Connect SWE-bench’s multi-turn failure modes with standard tool-use taxonomy (planning, memory, tool syntax, and error recovery).' },
        { ref: 'repo_search_r1', note: 'Examine how Search-R1 pairs a fast local retrieval server with multi-turn trajectory generation to avoid external API bottlenecks.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/agent_rl/env.py`, build a lightning-fast, 100% local, deterministic **`AgentEnv`** with zero external API flakiness so you can execute thousands of multi-turn rollouts in minutes. Support two complementary tools behind a clean XML/MCP-like schema (`<tool name="search">...</tool>` and `<tool name="python">...</tool>`): (1) a local BM25/TF-IDF retriever indexed over a curated multi-hop document corpus (strictly split into disjoint train and test knowledge shards so the agent cannot memorize facts!), and (2) a stateful/isolated Python execution tool running inside a restricted `subprocess` (`timeout=1.0s`, blocked file/network modules, read-only ground-truth separation). Add a toggleable **`fault_rate`** knob (e.g., `0.0` clean vs. `0.20` injected `ToolTimeoutError` / empty search hits) so you can benchmark realistic error recovery!',
        'Pair `AgentEnv` with an incremental **`TrajectoryBuffer`** (`build_action_masked_trajectory`) inside `lmse/agent_rl/rft.py` that tokenizes each segment cleanly at generation time: prompt tokens get `mask = 0`; model-generated action tokens up to and including the stop delimiter (`</tool>` or `</answer>` + `EOS`) get `mask = 1`; and returned environment observations `<obs>...</obs>` get `mask = 0`. Never retroactively regex-search decoded text to recreate the mask! Also log a 5-category **Failure Taxonomy** on every failed episode (`FormatError`, `ToolSyntaxError`, `HallucinatedObs`, `MaxTurnsExceeded`, `WrongFinalAnswer`) so debugging is surgical rather than guesswork.',
        'Lock in three strict unit invariants before running RFT: (1) **100% Observation Masking Invariant**: decode every token index where `action_mask == 1` across 50 multi-turn episodes and assert zero tokens originate from prompt or `<obs>...</obs>` blocks (including boundary tags); (2) **Sandbox Containment & Timeout**: pass `<tool name="python">while True: pass</tool>` and `<tool name="python">open("/etc/passwd").read()</tool>` and assert clean bounded error observations returned in `< 1.2s` without crashing the training loop; (3) **Hallucinated-Obs Detector**: verify that if a model outputs `<obs>` inside its own action string before stopping at `</tool>`, the environment truncates/flags `HallucinatedObs` cleanly.'
      ],
      fullSnippet: `import re
import subprocess
import sys
from dataclasses import dataclass, field

TOOL_RE = re.compile(r'<tool\\s+name="(search|python)">(.*?)</tool>', re.S)
ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.S)

@dataclass
class AgentTrajectory:
    token_ids: list[int] = field(default_factory=list)
    action_mask: list[int] = field(default_factory=list)  # 1 strictly on model tokens, 0 on prompt/obs
    turns: int = 0
    reward: float = 0.0
    failure_mode: str = "none"

class SandboxedAgentEnv:
    """Fast local Search + Subprocess-Isolated Python POMDP with fault injection."""
    def __init__(self, retriever_fn, max_turns: int = 5, timeout_s: float = 1.0):
        self.retriever_fn = retriever_fn
        self.max_turns = max_turns
        self.timeout_s = timeout_s

    def _run_python(self, code: str) -> str:
        banned = ("import os", "import sys", "subprocess", "open(", "__import__", "socket")
        if any(b in code for b in banned):
            return "SandboxError: restricted builtin or module"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True, text=True, timeout=self.timeout_s,
            )
            out = (proc.stdout or proc.stderr).strip()
            return (out[:400] if out else "(empty output)")
        except subprocess.TimeoutExpired:
            return f"TimeoutError: exceeded {self.timeout_s}s limit"

    def step(self, model_action: str, gold_answer: str, turn_idx: int) -> tuple[str, float, bool, str]:
        if "<obs>" in model_action:
            return "", 0.0, True, "HallucinatedObs"
        ans_m = ANS_RE.search(model_action)
        if ans_m:
            ok = ans_m.group(1).strip().lower() == gold_answer.strip().lower()
            return "", (1.0 if ok else 0.0), True, ("none" if ok else "WrongFinalAnswer")
        tool_m = TOOL_RE.search(model_action)
        if not tool_m:
            return "<obs>FormatError: emit <tool name=...></tool> or <answer></answer></obs>", 0.0, (turn_idx >= self.max_turns), "FormatError"
        name, arg = tool_m.group(1), tool_m.group(2).strip()
        obs = self.retriever_fn(arg) if name == "search" else self._run_python(arg)
        done = turn_idx >= self.max_turns
        return f"\\n<obs>{obs}</obs>\\n", 0.0, done, ("MaxTurnsExceeded" if done else "none")

def append_turn_tokens(traj: AgentTrajectory, tokenizer, text: str, is_agent_action: bool):
    """Exact BPE-safe incremental span builder preventing cross-boundary token merges."""
    toks = tokenizer.encode(text, add_special_tokens=False)
    traj.token_ids.extend(toks)
    traj.action_mask.extend([1 if is_agent_action else 0] * len(toks))`,
      resources: [
        { ref: 'repo_search_r1', note: 'Compare `SandboxedAgentEnv` and `append_turn_tokens` against Search-R1’s multi-turn retrieval loop and token-mask tracking.' },
        { ref: 'cs336_s5', note: 'Verify your action-mask alignment against standard multi-turn SFT/RFT masking invariants.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a 4-arm multi-turn agent ablation inside `AgentEnv` ($K_{\\max}=5$ turns) on held-out multi-hop Search + Python tasks (using strictly unseen test knowledge shards): (1) **Tuned Prompted ReAct on `ckpt_sft`** (your strong Applied AI baseline with clear tool schemas + 2 few-shot exemplars!), (2) **`RFT-Round 1`** (sample $G=8$ trajectories/task from `ckpt_sft`, retain verified $R=1$ traces, fine-tune from `ckpt_sft` with exact observation masking), (3) **`RFT-Round 2`** (sample $G=8$ from `RFT-Round 1`, pool with Round-1 winners, deduplicate, re-train from `ckpt_sft`), and (4) **`RFT-Unmasked`** (deliberate buggy control setting `loss_mask = 1` on `<obs>...</obs>` tokens!).',
        'Log the full **5-metric Agent Dashboard** rather than raw accuracy alone: (a) **Task Success Rate** on held-out shards (`Prompted ReAct` $\\to$ `RFT-1` $\\to$ `RFT-2` should climb smoothly, typically $+12\\text{–}25\\%$); (b) **Mean Turns & Tool Calls per Episode**; (c) **Failure Taxonomy Breakdown** (`FormatError`, `ToolSyntaxError`, `HallucinatedObs`, `MaxTurnsExceeded`, `WrongFinalAnswer`); (d) **`HallucinatedObs` Rate** (smoking-gun signature: `< 1%` under masked RFT vs. `15–45%` under `RFT-Unmasked` because the unmasked model literally outputs `<obs>...</obs>` itself!); and (e) **RFT Yield Curve** (`% of training prompts with >= 1 verified trace` across Rounds 1 and 2, exposing exactly where RFT starts plateauing on hard 0%-yield tasks).'
      ],
      resources: [
        { ref: 'lilian_agents', note: 'Use the failure-mode categories to verify that your Prompted ReAct baseline receives strong few-shot scaffolding.' },
        { ref: 'mit_1805', note: 'Report 95% paired bootstrap CIs on held-out Task Success Rate across `ReAct`, `RFT-1`, `RFT-2`, and `RFT-Unmasked`.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2 shreds weak agent papers on two classic confounds. First, **Corpus Memorization Masquerading as Tool Skill**: if the held-out evaluation tasks query the *exact same local Wikipedia/document shard* seen during RFT rollout collection, the model memorizes entity answers directly into its MLP weights—scoring 85% while ignoring the search tool completely! Second, **Strawman Prompted ReAct Baseline**: giving `Prompted ReAct` a sloppy zero-shot system prompt (causing 30% `FormatError` XML typos) while comparing against a fine-tuned RFT model overstates training gains massively.',
        'Refute both attacks cleanly: (1) enforce **strict document-shard separation** between train and test (or include a **Counterfactual Swap Test** where entity attributes in the test shard are swapped—e.g. changing a synthetic city’s population—proving `ckpt` actually reads `<obs>` rather than regurgitating parametric memory!); and (2) tune `Prompted ReAct`’s 2-shot prompt on a dev split until its `FormatError` rate drops below `5%`, proving RFT’s gain comes from superior multi-turn search/planning rather than trivial XML syntax.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Apply the strongest-baseline rule to ensure Prompted ReAct is well-engineered before comparing against RFT.' },
        { ref: 'repo_search_r1', note: 'Inspect Search-R1’s out-of-domain multi-hop QA generalization splits (HotpotQA, 2Wiki, Musique) as a template for shard separation.' }
      ]
    },
    stage7: {
      blueprint: [
        'Run a 1-day **Efficiency-Filtered RFT** experiment inside `lmse-lab/experiments/w15_efficiency_rft.py` targeting RFT’s verbosity/wandering bias. From your cached Round-1 + Round-2 verified rollout pool, construct two training datasets covering the *exact same solved prompts*: (1) `Uniform-RFT` (keeping up to 2 random winning traces per solved prompt regardless of turn count) vs. (2) `Shortest-Trace-RFT` (keeping strictly the minimum-turn, minimum-token winning trajectory per solved prompt).',
        'Train both from `ckpt_sft` with identical optimizer steps and evaluate on held-out multi-hop tasks stratified by true hop count (`2-hop` vs. `4-hop`). Falsify whether `Shortest-Trace-RFT` cuts average tool calls per episode by $>20\\%$ without degrading `4-hop` recall—or whether selecting shortest paths inadvertently teaches premature stopping on deep multi-hop queries.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Pre-register the 2-hop vs 4-hop stratification to detect any premature-stopping side effects cleanly.' },
        { ref: 'repo_search_r1', note: 'Compare your RFT trajectory-filtering results against multi-turn RL turn-efficiency baselines in Session 30.' }
      ]
    }
  },

  30: {
    stage1: {
      commentary: [
        'Multi-round RFT (Session 29) can only imitate trajectories that happened to stumble into `R = 1`; it throws away 100% of failed episodes without ever telling the policy *not* to repeat a bad search query, *not* to loop on a Python syntax error, or *how* to recover when an MCP server times out. True Agent Learning requires **Multi-Turn Online Reinforcement Learning**—rolling out live groups of interactive episodes inside `AgentEnv` and applying **Multi-Turn Agentic GRPO** (Search-R1, Jin et al., 2025; ToolRL, Qian et al., 2025) directly to sequential reasoning and tool-use decisions.',
        'Porting GRPO from single-turn math to multi-turn POMDPs introduces three sharp failure modes that derail naive implementations immediately. First, **unmasked observation gradients & KL pollution**: observation tokens `<obs>...</obs>` returned by search or Python must be masked out (`action_mask == 0`) in **BOTH** the clipped policy-gradient surrogate AND the $k_3$ KL divergence term—otherwise the policy wastes capacity minimizing KL on unpredictable external tool text and drifts into hallucinating observations! Second, **Lazy Tool Collapse from ungated turn penalties**: if you naively try to encourage efficiency with $R = R_{\\mathrm{out}} - 0.15 K$ (penalizing turn count unconditionally), an early-stage policy that fails 70% of 3-turn searches immediately discovers that emitting a blind Turn-1 guess yields higher expected reward (`-0.15` vs `-0.45`), collapsing tool calls to **zero**!',
        'Third, **Tool-Flakiness Advantage Corruption & Latency Bottlenecks**: inside a GRPO group of $G$ rollouts for the same prompt $x$, if stochastic fault injection randomly drops tools on rollout 2 but not rollout 5, group-relative advantages $\\hat{A}_i$ credit luck rather than skill unless environment faults are deterministically seeded or paired across the group. Meanwhile, waiting synchronously for slow tool calls inside a batch stalls GPU Tensor Cores unless rollouts execute concurrently across parallel environment workers. Mastering these three mechanics transforms `ckpt_sft` + `AgentEnv` into **`ckpt_agent`**—an RL-trained tool agent that decisively outperforms both Prompted ReAct and Multi-Round RFT.'
      ],
      resources: [
        { ref: 'repo_search_r1', note: 'Study Search-R1’s core multi-turn GRPO/PPO implementation—specifically how `loss_mask` excludes retrieved tokens in both PG and KL.' },
        { ref: 'repo_verl', note: 'Inspect verl’s multi-turn agentic rollout worker (`sglang`/`vllm` async tool loop) to see how production systems hide tool latency.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Examine every term of the **Multi-Turn Agentic GRPO objective**: $\\mathcal{J}_{\\mathrm{AgentGRPO}}(\\theta) = \\mathbb{E}_{x, \\{\\tau_i\\} \\sim \\pi_{\\mathrm{old}}}\\!\\left[\\frac{1}{\\sum_{i=1}^G \\sum_{t=1}^{|\\tau_i|} m_{i,t}} \\sum_{i=1}^G \\sum_{t=1}^{|\\tau_i|} m_{i,t} \\left(\\min\\!\\big(\\rho_{i,t}\\hat{A}_i,\\; \\operatorname{clip}(\\rho_{i,t}, 1-\\epsilon_{\\mathrm{low}}, 1+\\epsilon_{\\mathrm{high}})\\hat{A}_i\\big) - \\beta D_{\\mathrm{KL}}^{k_3}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}})\\right)\\right]$. Here $m_{i,t} = \\mathbb{1}[\\tau_{i,t} \\in \\bigcup_k a_{i,k}]$ is the exact binary **action mask** zeroing out both the initial prompt $x$ AND every environment observation $o_{i,k}$. Notice how combining Dr. GRPO/DAPO’s **global action-token denominator** $\\sum_{i,t} m_{i,t}$ with **unnormalized group advantages** $\\hat{A}_i = R(\\tau_i) - \\frac{1}{G}\\sum_{j=1}^G R(\\tau_j)$ prevents multi-turn length bias (so rambling 5-turn failed tool loops do not get a $5\\times$ diluted per-token penalty!). And crucially, masking $k_3$ by $m_{i,t}$ ensures KL regularization constrains only the agent’s own `<think>` and `<tool>` decisions, never $\\pi_\\theta$’s perplexity on search engine snippets.',
        'Now prove mathematically why **Composite Agent Rewards MUST gate efficiency strictly by task success**: compare ungated $R_{\\mathrm{ungated}}(\\tau) = R_{\\mathrm{out}} - \\eta K$ against **success-gated** $R_{\\mathrm{gated}}(\\tau) = R_{\\mathrm{out}} \\cdot \\big(1 - \\eta_{\\mathrm{turn}} \\max(0, K - K_{\\mathrm{opt}})\\big) + \\lambda_{\\mathrm{fmt}} \\mathbb{1}[\\mathrm{valid\\_schema}(\\tau)]$. Suppose early in RL a 3-turn search strategy succeeds with probability $p_3 = 0.40$ while a blind Turn-1 guess succeeds with $p_1 = 0.20$. Under ungated $\\eta = 0.15$: $\\mathbb{E}[R_{\\mathrm{ungated}}(\\text{3-turn})] = 0.40 - 0.45 = -0.05 < +0.05 = 0.20 - 0.15 = \\mathbb{E}[R_{\\mathrm{ungated}}(\\text{blind})]$—the gradient literally pushes the agent into Turn-1 lazy collapse! Under success-gated $\\eta_{\\mathrm{turn}} = 0.05, K_{\\mathrm{opt}} = 1$: $\\mathbb{E}[R_{\\mathrm{gated}}(\\text{3-turn})] = 0.40 \\times 0.90 = +0.36 > +0.20 = \\mathbb{E}[R_{\\mathrm{gated}}(\\text{blind})]$, while a crisp 2-turn win earns $0.95 > 0.90$—strictly incentivizing *both* exploration toward accuracy AND compression toward clean tool chains once accuracy is achieved.',
        'Finally, analyze **Multi-Turn Credit Assignment Variance**: broadcasting a single terminal episode advantage $\\hat{A}_i$ uniformly across all $K$ turns assigns identical credit to Turn 1’s search query and Turn 4’s final answer. While sequence-level GRPO works surprisingly well for $K \\le 5$ turns when paired with verifiable format + outcome rewards, variance grows linearly with horizon $K$—making `action_mask` precision, `Clip-Higher` exploration, and **fault-paired group seeding** (giving all $G$ rollouts in a group identical deterministic tool-fault schedules so advantage differences reflect true recovery behavior) indispensable.'
      ],
      resources: [
        { ref: 'repo_search_r1', note: 'Verify exact `loss_mask` placement on both clipped policy surrogate and $k_3$ KL in Search-R1’s trainer.' },
        { ref: 'repo_verl', note: 'Study verl’s multi-turn advantage broadcasting and DAPO Clip-Higher integration for interactive environments.' },
        { ref: 'lilian_reward_hack', note: 'Review reward-shaping pitfalls (lazy collapse, format-reward farming) when combining $\\lambda_{\\mathrm{fmt}}$ with outcome rewards.' }
      ]
    },
    stage3: {
      synthesis: [
        '**Jin et al. (2025, Search-R1)** and **Qian et al. (2025, ToolRL)** mark the 2025 pivot from prompt-engineered agent scaffolds to end-to-end **Agentic RL**. Search-R1 demonstrated that interleaving live search retrieval inside GRPO/PPO rollouts with strict **retrieved-token loss masking** unlocks emergent multi-turn query reformulation and evidence synthesis, outperforming both strong RAG pipelines and supervised RFT by +15–26% across seven QA benchmarks using pure outcome rewards. ToolRL systematically dissected *reward design* for general tool/API calling, showing that fine-grained verifiable rewards (matching tool names, argument keys, and value correctness alongside format validity) trained with GRPO generalize far better to unseen tool schemas than SFT.',
        'Together, these two frontier papers expose two major open engineering and scientific tensions for 2026 agent research. First, **Outcome-Only vs. Fine-Grained Turn Rewards**: Search-R1 thrives on sparse final-answer verification because multiple distinct search query paths can find the same answer, whereas ToolRL’s stricter argument-matching rewards accelerate early syntax convergence yet risk over-constraining creative multi-step tool composition! Second, **Synchronous vs. Asynchronous Multi-Turn Rollout Systems**: waiting for external search engines, Python sandboxes, or live MCP servers inside synchronous GRPO groups leaves GPUs idle 40–70% of the time—driving frontier stacks (`verl`, `OpenRLHF`, Kimi k1.5) toward asynchronous rollout buffers and stale-policy importance correction (which we stress-test directly in Session 32!).'
      ],
      paperGuides: {
        search_r1: 'Read Section 3 (Multi-turn interleaved rollout Algorithm 1, retrieved-token masking Equation 2–3, and outcome reward design) and Section 4.3 Table 2–3 (Ablations comparing PPO vs. GRPO, Base vs. Instruct initialization, and **with vs. without retrieved-token masking**—notice how unmasked RL destabilizes and collapses!); scrutinize how Search-R1 handles retrieval latency across parallel batch environments.',
        tool_rl: 'Read Section 3 (Reward decomposition: format reward $R_{\\mathrm{fmt}}$ + fine-grained tool-call matching reward $R_{\\mathrm{correct}}$ and dynamic reward scaling) and Section 4.2–4.3 (Generalization to unseen tool sets and RL vs. SFT scaling curves); scrutinize the exact danger of setting $\\lambda_{\\mathrm{fmt}}$ too large (causing the agent to farm format rewards with trivial invalid-answer tool calls).'
      },
      resources: [
        { ref: 'repo_search_r1', note: 'Read Search-R1’s retrieval-masking ablation code and configuration files directly.' },
        { ref: 'repo_openrlhf', note: 'Inspect OpenRLHF’s async Ray rollout architecture to see how external tool execution is overlapped with GPU inference.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/agent_rl/multiturn_grpo.py`, integrate your Week 10 `serving_engine_v1`, Week 13 Dr. GRPO/DAPO loss, and Session 29 `SandboxedAgentEnv` into a unified `MultiTurnGRPOTrainer`. For each prompt $x$, run $G$ concurrent episodes in lockstep turn batches (`for turn in range(max_turns)`): batch all still-active prefixes into a single `serving_engine_v1` generation call stopping at `</tool>` or `</answer>`, dispatch tool calls concurrently via a `ThreadPoolExecutor` over `AgentEnv`, append exact `action_mask = 0` observation tokens via `append_turn_tokens`, and continue until all $G$ episodes terminate. Batching across all $P \\times G$ active trajectories per turn slashes GPU idle time dramatically while reusing prefix KV blocks across turns!',
        'When computing the policy update, pad trajectories to `(P*G, T_max)` along with synchronized `action_mask` (`1` strictly on agent action tokens, `0` on prompt, `<obs>...</obs>`, and padding), shift by 1 (`mask = action_mask[:, 1:]`), and apply `multiturn_agent_grpo_loss`: multiply **BOTH** the Clip-Higher surrogate `torch.minimum(surr1, surr2)` AND the FP32 $k_3$ KL tensor by `mask`, normalizing by `mask.sum().clamp_min(1.0)`. Keep `lambda_fmt` small (e.g., `0.05–0.10`, strictly smaller than `outcome = 1.0`) and gate efficiency strictly by `outcome > 0` so format farming and Turn-1 lazy collapse are mathematically impossible.',
        'Lock in three non-negotiable unit invariants before training `ckpt_agent`: (1) **Strict Observation Zero-Gradient Test**: run `loss.backward()` on a synthetic multi-turn batch where `logits` at `<obs>` positions are perturbed (or inspect `logits.grad` directly!) and assert `logits.grad[:, :-1][action_mask[:, 1:] == 0].abs().max() == 0.0`—proving mathematically that ZERO policy-gradient or KL gradient touches any observation token!; (2) **Success-Gated Reward Sanity**: assert `trajectory_reward(outcome=0.0, turns=5, format_ok=True) == trajectory_reward(outcome=0.0, turns=1, format_ok=True)` (zero penalty for exploring on failed runs!) while `trajectory_reward(1.0, turns=2) > trajectory_reward(1.0, turns=4)`; (3) **Anti-Lazy-Collapse Watchdog**: assert mean tool calls per episode remains `>= 0.8` on multi-hop tasks requiring external lookup.'
      ],
      fullSnippet: `import torch

def success_gated_agent_reward(
    outcome: float, turns: int, format_ok: bool,
    k_opt: int = 1, eta_turn: float = 0.05, lambda_fmt: float = 0.05,
    ungated_ablation: bool = False,
) -> float:
    """Success-gated tool-efficiency reward preventing Turn-1 lazy collapse."""
    fmt = lambda_fmt if format_ok else 0.0
    if ungated_ablation:                # Buggy control: triggers lazy Turn-1 guessing!
        return outcome - eta_turn * max(0, turns - k_opt) + fmt
    eff = max(0.5, 1.0 - eta_turn * max(0, turns - k_opt))
    return outcome * eff + fmt

def multiturn_agent_grpo_loss(
    logp: torch.Tensor, old_logp: torch.Tensor, ref_logp: torch.Tensor,
    action_mask: torch.Tensor, episode_rewards: torch.Tensor, group_size: int,
    eps_low: float = 0.20, eps_high: float = 0.28, beta_kl: float = 0.01,
) -> tuple[torch.Tensor, dict]:
    """Multi-Turn Agentic GRPO/DAPO: strict action_mask on BOTH PG surrogate and k3 KL."""
    # Unnormalized Dr. GRPO group advantage across G interactive episodes per task
    grouped = episode_rewards.float().view(-1, group_size)
    adv = (grouped - grouped.mean(dim=-1, keepdim=True)).reshape(-1).detach()
    zero_var = float((grouped.std(dim=-1, unbiased=False) < 1e-6).float().mean().item())

    # Shifted action mask: 1 strictly on agent <think>/<tool>/<answer> tokens, 0 on prompt & <obs>
    mask = action_mask[:, 1:].float()
    log_ratio = (logp - old_logp.detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv_b = adv.unsqueeze(-1)
    surr1 = ratio * adv_b
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv_b

    # Schulman k3 KL strictly masked to action tokens (never regularize <obs> perplexity!)
    ref_diff = (ref_logp.detach() - logp).clamp(-20.0, 20.0)
    k3 = torch.exp(ref_diff) - ref_diff - 1.0

    # Global action-token mean (eliminates multi-turn rambling length bias)
    denom = mask.sum().clamp_min(1.0)
    loss = -((torch.minimum(surr1, surr2) - beta_kl * k3) * mask).sum() / denom
    with torch.no_grad():
        metrics = {
            "loss": float(loss),
            "mean_reward": float(episode_rewards.float().mean()),
            "zero_var_groups": zero_var,
            "action_kl_k3": float((k3 * mask).sum() / denom),
            "action_tok_frac": float(mask.mean()),
            "clip_frac": float((((ratio < 1 - eps_low) | (ratio > 1 + eps_high)) & (mask > 0)).float().sum() / denom),
        }
    return loss, metrics`,
      resources: [
        { ref: 'repo_search_r1', note: 'Cross-check `multiturn_agent_grpo_loss` against Search-R1’s `compute_policy_loss` and action-mask KL gating.' },
        { ref: 'repo_verl', note: 'Verify how verl batches multi-turn environment steps concurrently across worker pools.' }
      ]
    },
    stage5: {
      protocol: [
        'Run a 5-arm controlled benchmark initialized cleanly from `RFT-1` (or `ckpt_sft`) on held-out unseen knowledge shards under BOTH **Clean** (`fault_rate=0.0`) and **Fault-Injected** (`fault_rate=0.20` simulated `ToolTimeoutError` / empty hits) evaluation suites: (1) `Tuned Prompted ReAct (ckpt_sft)`, (2) `2-Round RFT (S29)`, (3) `Agent-GRPO (Outcome-Only)`, (4) `Agent-GRPO (Success-Gated Efficiency)`, and (5) `Agent-GRPO (Ungated Turn Penalty)` (deliberate lazy-collapse control!). Match RL arms strictly on total generated agent tokens and pair fault-injection seeds across all $G$ rollouts within each training group.',
        'Monitor six critical multi-turn telemetry curves: (a) **Held-out Clean & Fault-Injected Accuracy** (healthy `ckpt_agent` beats both `Prompted ReAct` and `2-Round RFT` on Clean, with an even wider $+10\\text{–}20\\%$ margin on Fault-Injected recovery!); (b) **Mean Tool Calls / Episode** (smoking gun: under `Ungated Turn Penalty`, tool calls plunge sharply toward `< 0.3` as the policy suffers **lazy collapse** into Turn-1 blind guessing, whereas `Success-Gated Efficiency` preserves `1.8–2.5` purposeful calls while trimming redundant Turn-4/5 retries); (c) **Fault Recovery Rate** (`% of episodes encountering >=1 injected ToolTimeout that still reach the correct answer`); (d) **Action-Only $k_3$ KL** (healthy `< 0.15` nats); (e) **Zero-Variance Group %**; and (f) **Wall-Clock Time Breakdown** (`serving_engine_v1` rollout % vs. `AgentEnv` tool execution % vs. backward update %). Freeze the best verified checkpoint as **`ckpt_agent`**.'
      ],
      resources: [
        { ref: 'pytorch_prof', note: 'Measure exact wall-clock split across GPU rollout generation, CPU tool execution, and actor backward pass.' },
        { ref: 'mit_1805', note: 'Compute 95% paired bootstrap CIs across held-out tasks for Clean Accuracy, Fault Recovery Rate, and Mean Turns.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'Reviewer #2’s top two rejections for Agentic RL papers are **Uncontrolled ReAct Baselines / Memory Leakage** and **Unreported Reward Hacking on Format & Abstention**. First, if `Agent-GRPO` trains and tests on overlapping local search corpora, or runs against a poorly prompted ReAct baseline, the claim that "Agentic RL beats Applied AI prompting" is unconvincing; adding a **Counterfactual Test Shard** (where ground-truth facts inside the local retriever contradict pretraining knowledge, forcing genuine tool reliance) immediately proves real POMDP skill. Second, if `lambda_fmt` is too large (e.g., `0.5`), the agent discovers it can emit syntactically perfect dummy tool calls for easy `0.5` partial credit without ever solving hard multi-hop questions!',
        'Refute both critiques proactively by reporting (1) Counterfactual Test Shard accuracy alongside standard unseen-shard accuracy, (2) a tuned 2-shot ReAct baseline whose `FormatError` is verified `< 5%`, (3) exact `Tool Calls/Episode` and `HallucinatedObs` rates across all 5 arms (exposing the `Ungated` lazy-collapse curve directly!), and (4) the wall-clock GPU-vs-Env latency breakdown demonstrating realistic systems awareness.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Audit baseline prompt engineering, unseen-shard isolation, and complete failure-mode tables before claiming Agent-GRPO superiority.' },
        { ref: 'lilian_reward_hack', note: 'Verify that `lambda_fmt` stays strictly small relative to `outcome` to rule out format-reward farming.' }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day **Calibrated Abstention under Missing Evidence** prototype inside `lmse-lab/experiments/w15_calibrated_abstention.py` attacking one of production RAG/MCP’s nastiest flaws (confident hallucination when tools lack the answer). Inject 15% **unanswerable / missing-document queries** into `AgentEnv` where the *only* rewarded response is explicit abstention (`<answer>INSUFFICIENT_EVIDENCE</answer>`) **strictly after executing $\\ge 1$ verification search** (rewarding `R_abstain = 1.0` on unanswerable queries after search, `0.0` on Turn-1 blind abstention without searching, and sweeping false-abstention penalty on answerable queries: $R_{\\mathrm{false\\_abstain}} \\in \\{0.0, 0.25\\}$ vs. $R_{\\mathrm{wrong}} = 0.0$).',
        'Train `ckpt_agent_abstain` via `MultiTurnGRPOTrainer` and evaluate two coupled metrics on a held-out 85%-answerable / 15%-unanswerable mix: (1) **Unanswerable Abstention Precision & Recall** (does the agent genuinely search, detect missing evidence, and abstain rather than hallucinating?), and (2) **Answerable Task Recall** (verify that `R_false_abstain = 0.25` does NOT trigger lazy abstention on hard 3-hop answerable queries, pinpointing the exact reward threshold separating over-abstention from over-hallucination!).'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Pre-register the precision/recall trade-off criteria on answerable vs. unanswerable queries before sweeping $R_{\\mathrm{abstain}}$.' },
        { ref: 'repo_search_r1', note: 'Adapt Search-R1’s outcome verifier pattern to enforce the mandatory $\\ge 1$ verification search gate before abstention.' }
      ]
    }
  }
});
