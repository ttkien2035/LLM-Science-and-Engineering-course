'use strict';

Object.assign(SESSION_DEEP, {
  36: {
    stage1: {
      commentary: [
        'Empirical deep learning has a quiet reproducibility crisis driven not by fraud, but by **researcher degrees of freedom**: trying twelve hyperparameter tweaks on the proposed method while leaving the baseline on default settings, peeking at the test benchmark mid-run to choose a lucky checkpoint, or rewriting the primary hypothesis after seeing which secondary slice moved upward (**HARKing** — Hypothesizing After Results are Known). Each innocent-looking decision secretly multiplies the effective number of hypothesis tests, inflating false-positive rates from $5\\%$ to $>40\\%$ and creating fragile gains that vanish on independent replications.',
        '**Pre-registration** solves this structurally before any held-out test run executes. By committing in a version-controlled, SHA-256-locked proposal (`experiments/capstone/proposal.md` + `configs/capstone_locked.yaml` tagged `capstone-proposal-frozen`) to (1) your exact primary metric and practical significance threshold $\\delta_0$, (2) your matched scarce-resource budget, (3) an **equal Dev-tuning trial budget** for both Baseline and Proposed Method, and (4) an explicit **Disproof Trigger**, you separate *confirmatory science* (which produces valid confidence intervals) from *exploratory forensics* (which generates hypotheses for the next cycle).',
        'Crucially, strong pre-registration is not bureaucratic paperwork—it sharpens your mechanism before you burn GPU-hours. Forcing yourself to embed at least **two mechanistic telemetry probes** (such as KL drift, entropy, tool-retry recovery rate, or MQAR layer recall) directly into the locked harness guarantees that whether the final held-out run confirms or falsifies your primary claim, the logs reveal *why* the system behaved as it did.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Follow Stanford CS224N’s proposal template to lock hypothesis, baselines, metrics, and risks before test execution.' },
        { ref: 'mit_1805', note: 'Review why post-hoc test selection invalidates nominal 95% confidence intervals and p-values.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the **Paired Bootstrap Confidence Interval** over independent evaluation units: $\\Delta_i = M_{\\mathrm{ours}}(i) - M_{\\mathrm{base}}(i)$ for $i = 1 \\dots N$, with bootstrap distribution $\\bar{\\Delta}^{*(b)} = \\frac{1}{N} \\sum_{j=1}^N \\Delta_{i_j^{(b)}}$ where $i_j^{(b)} \\sim \\mathrm{Uniform}\\{1, \\dots, N\\}$ with replacement, yielding $\\mathrm{CI}_{95\\%}(\\bar{\\Delta}) = [\\bar{\\Delta}^*_{0.025},\\, \\bar{\\Delta}^*_{0.975}]$. The single most critical statistical assumption is **unit independence**: resampling must occur at the level of *independent prompts, documents, or agent episodes*—never individual tokens inside a sequence, never overlapping sliding windows, and never correlated multi-turn steps within one episode! Resampling $50{,}000$ correlated tokens as if they were i.i.d. artificially shrinks standard errors by $\\sqrt{\\text{autocorrelation length}} \\approx 5\\times\\text{–}20\\times$, fabricating statistical significance out of noise.',
        'Next, dissect **Matched-Resource Equivalence** and **Practical Significance Margin $\\delta_0$**. Two methods $A$ and $B$ are scientifically comparable *only* when constrained to identical scarce resources relevant to the claim: (a) equal total training FLOPs $C \\approx 6 N_{\\mathrm{active}} D$ (or equal total generated rollout tokens including dropped/filtered rollouts in RLVR!), (b) equal test-time FLOPs/wall-clock latency for Test-Time Compute methods (counting PRM scoring + pruned beams!), or (c) equal parameter + KV-byte footprint for architectural blocks. Furthermore, replace binary "$p < 0.05$ over zero" with a **three-outcome decision rule** anchored to practical margin $\\delta_0 > 0$: (i) *Confirmed* iff $\\bar{\\Delta}^*_{0.025} > \\delta_0$; (ii) *Falsified / Disproved* iff $\\bar{\\Delta}^*_{0.975} < \\delta_0$ (or secondary constraint violated, e.g., latency overhead $> 15\\%$); (iii) *Inconclusive* if the 95% CI straddles $\\delta_0$.',
        'Finally, formalize **Equal-Budget Dev Hyperparameter Tuning**: let $\\mathcal{B}_{\\mathrm{tune}} = K$ trials (e.g., $K = 6$ grid/random trials over learning rate, KL coefficient, or clip threshold) evaluated strictly on `Dev`. By the extreme-value bias of selecting $\\hat{\\theta}^* = \\arg\\max_{k=1..K} \\hat{M}_{\\mathrm{dev}}(\\theta_k)$, giving your proposed method $K_{\\mathrm{ours}} = 25$ trials while leaving the baseline at $K_{\\mathrm{base}} = 1$ introduces an expected optimistic bias proportional to $\\sigma_{\\mathrm{dev}} \\sqrt{2 \\ln(K_{\\mathrm{ours}}/K_{\\mathrm{base}})}$ even if the two algorithms are identical! Locking $K_{\\mathrm{ours}} = K_{\\mathrm{base}}$ in `configs/capstone_locked.yaml` eliminates tuning asymmetry completely.'
      ],
      resources: [
        { ref: 'mit_1805_studio', note: 'Implement percentile and basic paired bootstrap intervals from MIT 18.05 Studio 10 over independent prompt units.' },
        { ref: 'cs224n_milestone', note: 'Cross-check your pre-registered ablation matrix and dev-tuning protocol against CS224N milestone standards.' },
        { ref: 'pku_pdf_dataprep', note: 'Review n-gram and near-duplicate leakage auditing to guarantee zero Dev–Test contamination.' }
      ]
    },
    stage3: {
      synthesis: [
        'Auditing **Chinchilla (Hoffmann et al., 2022)** and **DAPO (Yu et al., 2025)** through a methodological lens reveals how disciplined experimental controls determine whether a finding reshapes the field. Chinchilla overturned Kaplan et al.’s scaling exponent ($N_{\\mathrm{opt}} \\propto C^{0.73} \\to C^{0.50}$) primarily by fixing one experimental control flaw: matching every single IsoFLOPs model’s cosine learning-rate decay horizon strictly to its own token budget rather than slicing intermediate checkpoints off a single long run.',
        'Similarly, DAPO’s open-source RLVR recipe isolates four distinct mechanisms (Clip-Higher, Dynamic Sampling, Token-Level Policy Gradient Loss, Overlong Reward Shaping) via clean additive ablations on a unified base model and math verifier—yet also illustrates the subtle **compute-accounting tension** in Dynamic Sampling: filtering out zero-variance prompt groups ($0\\%$ or $100\\%$ pass rate) accelerates learning *per optimizer step*, so a fair comparison against vanilla GRPO must match **total generated rollout tokens** (including discarded groups), not merely learner gradient steps.'
      ],
      paperGuides: {
        chinchilla: 'Focus on Section 3 (Three independent estimation approaches—fixed model size curves, IsoFLOPs profiles, and parametric loss fit—cross-checking each other) and Section 3.1/Appendix A detailing why matching cosine decay length to token budget changed the scaling law completely. Scrutinize where Chinchilla’s equal-token/param equilibrium shifts once inference compute (Sardana et al.) or data repetition (Muennighoff et al.) enters the resource budget.',
        dapo: 'Focus on Section 3 (Incremental ablation ladder in Figure/Table adding Clip-Higher, Dynamic Sampling, Token-Level Loss, and Overlong Reward Shaping one by one on Qwen2.5-32B) and Section 3.2 (Dynamic Sampling). Scrutinize whether Figure 1’s x-axis ("Training Steps") hides extra rollout generation cost from Dynamic Sampling and check whether baseline GRPO received equal hyperparameter tuning.'
      },
      resources: [
        { ref: 'cs336_s3', note: 'Review CS336 Assignment 3’s IsoFLOPs resource-matching discipline as a model for matched-compute pre-registration.' },
        { ref: 'repo_verl', note: 'Check DAPO’s config recipes inside veRL to see how compute caps, clip bounds, and seed locks are declared cleanly.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Complement your 2-page `experiments/capstone/proposal.md` with an executable **Pre-Registration Lock & Dev/Test Leakage Auditor** (`experiments/capstone/prereg_lock.py`) that enforces every invariant mechanically rather than relying on willpower. Before any Dev tuning begins, the script computes and records the SHA-256 hash of your held-out `test.jsonl` file, verifies exact **zero ID overlap and zero 8-gram substring overlap** between `dev.jsonl` and `test.jsonl`, validates that `configs/capstone_locked.yaml` specifies equal `dev_tuning_trials` and matched `budget_cap_tokens` across Baseline and Proposed Method, and stamps the current `git rev-parse HEAD` commit SHA.',
        'Design the lockfile checker to be called automatically at the top of Session 37’s `run_matrix.py`: if someone silently edits `test.jsonl`, adds extra Dev trials only for the proposed method, or changes the resource cap after tagging `capstone-proposal-frozen`, `verify_prereg_lock()` raises a loud `RuntimeError`—preserving an airtight audit trail for your Session 39 reproducibility bundle.',
        'Include an automated dry-run schema validator confirming that your eval logger writes **raw per-item JSONL records** (`item_id`, `seed`, `method`, `correct`, `tokens_gen`, `latency_ms`, and your 2 mechanistic telemetry probes) so paired bootstrap and McNemar tests work seamlessly without post-hoc log scraping.'
      ],
      fullSnippet: `import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Set, Tuple


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_ngrams(text: str, n: int = 8) -> Set[Tuple[str, ...]]:
    toks = text.lower().split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def load_jsonl(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def audit_dev_test_leakage(dev_path: Path, test_path: Path, text_key: str = "prompt", ngram_n: int = 8) -> Dict[str, int]:
    """Enforces zero exact-ID and zero n-gram overlap between Dev tuning and Locked Test splits."""
    dev_rows = load_jsonl(dev_path)
    test_rows = load_jsonl(test_path)

    dev_ids = {r["id"] for r in dev_rows if "id" in r}
    test_ids = {r["id"] for r in test_rows if "id" in r}
    id_overlap = len(dev_ids & test_ids)

    dev_ngrams: Set[Tuple[str, ...]] = set()
    for r in dev_rows:
        dev_ngrams.update(extract_ngrams(str(r.get(text_key, "")), n=ngram_n))

    ngram_hits = 0
    for r in test_rows:
        if extract_ngrams(str(r.get(text_key, "")), n=ngram_n) & dev_ngrams:
            ngram_hits += 1

    if id_overlap > 0 or ngram_hits > 0:
        raise RuntimeError(f"Dev/Test leakage detected: id_overlap={id_overlap}, {ngram_n}-gram_hits={ngram_hits}")
    return {"dev_n": len(dev_rows), "test_n": len(test_rows), "id_overlap": id_overlap, "ngram_hits": ngram_hits}


def create_prereg_manifest(
    dev_path: Path,
    test_path: Path,
    seeds: Iterable[int],
    budget_cap_tokens: int,
    dev_trials_base: int,
    dev_trials_ours: int,
    delta0_pp: float,
    out_manifest: Path,
) -> Dict[str, object]:
    if dev_trials_base != dev_trials_ours:
        raise ValueError(f"Unequal Dev tuning budget: base={dev_trials_base} vs ours={dev_trials_ours}")
    leakage = audit_dev_test_leakage(dev_path, test_path)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    manifest = {
        "git_sha": git_sha,
        "seeds": list(seeds),
        "budget_cap_tokens": int(budget_cap_tokens),
        "dev_trials_per_method": int(dev_trials_base),
        "practical_margin_delta0_pp": float(delta0_pp),
        "dev_sha256": sha256_file(dev_path),
        "locked_test_sha256": sha256_file(test_path),
        "leakage_audit": leakage,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")
    return manifest`,
      resources: [
        { ref: 'cs336_s4', note: 'Borrow exact n-gram normalization and contamination-audit conventions from CS336 Assignment 4.' },
        { ref: 'cs224n_proposal', note: 'Attach the generated JSON manifest directly as an appendix in `experiments/capstone/proposal.md`.' }
      ]
    },
    stage5: {
      protocol: [
        'Execute your **Equal-Budget Dev Hyperparameter Tuning** right now ($K \\le 6$ trials for Baseline and $K \\le 6$ trials for Proposed Method, strictly on `dev.jsonl`). Log every single trial (including bad/diverged ones!) into `experiments/capstone/dev_tuning_log.jsonl` so your paper’s appendix can prove tuning parity transparently. Select the single best Dev configuration for each method without ever executing a forward pass on `test.jsonl`.',
        'Before freezing `configs/capstone_locked.yaml` and creating the git tag `capstone-proposal-frozen`, run a **10-example Dev dry-run** of your end-to-end training + eval + telemetry pipeline. Verify that: (1) per-item JSONL logs populate cleanly with both mechanistic telemetry probes, (2) total token/FLOP counters match within $\\pm 1\\%$ between Baseline and Proposed Method, and (3) `prereg_lock.py` returns `id_overlap=0` and `ngram_hits=0`.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Ensure your Dev dry-run passes every milestone logging and metric-sanity check prior to test lock.' },
        { ref: 'mit_1805_studio', note: 'Test your paired bootstrap function on the 10-example Dev dry-run log to catch schema bugs early.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 methodological flaw in pre-registered ML studies is **hidden hyperparameter asymmetry disguised as "using authors’ recommended defaults"**. When moving a baseline (e.g., GRPO, LoRA, or Softmax Attention) onto a new dataset, smaller model scale (0.5B–1.5B), or modified reward scale, the original paper’s 2022–2024 default LR/beta is often wildly suboptimal! Reviewer #2 will check your tuning table immediately: if Baseline sat at one un-tuned default while Proposed Method swept 10 learning rates and 3 clipping bounds, your entire Table 1 is invalidated regardless of $p$-values.',
        'A second frequent mistake is **corrupted unit-of-analysis in bootstrap CIs or hidden leakage via shared templates/entities**. Even when exact prompt strings do not overlap between Dev and Test, sharing the same synthetic database schema, identical underlying math problem with altered numbers, or overlapping multi-turn documents inflates test generalization. Audit *semantic/entity* separation alongside exact 8-gram overlap, and state explicitly whether test prompts are IID or OOD splits.'
      ],
      resources: [
        { ref: 'pku_pdf_dataprep', note: 'Re-read data contamination and fuzzy near-duplicate leakage bounds.' },
        { ref: 'cs224n', note: 'Review best practices for documenting Dev tuning budgets honestly in the Experimental Setup section.' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Automated Mechanistic-Probe Telemetry Dashboard**: Extend your locked evaluation harness so every dry-run automatically outputs a 2-panel **Mechanism vs Outcome Diagnostic** alongside scalar accuracy: Panel 1 plots your primary outcome $\\Delta_{\\mathrm{acc}}$; Panel 2 plots your two pre-registered mechanistic probes (e.g., Track A: *post-fault valid recovery query rate* + *unanswerable abstention F1*; Track B: *PRM Brier/ECE calibration* + *tokens per solved problem*; Track C: *MQAR recall vs $N_{\\mathrm{kv}}$* + *layer spectral update norms*; Track D: *self-correction flip survival rate under INT4*).',
        'Write down in `proposal.md` the exact **2×2 Signature Matrix** predicting what the probes will look like if your true mechanism works vs if a spurious confound (like output-length inflation) is driving the score.'
      ],
      resources: [
        { ref: 'anthropic_framework', note: 'Draw inspiration from mechanistic interpretability’s causal-probe verification philosophy.' },
        { ref: 'pytorch_prof', note: 'Integrate lightweight GPU VRAM/latency telemetry hooks into the same manifest if targeting Track D.' }
      ]
    }
  },

  37: {
    stage1: {
      commentary: [
        'A single stochastic GPU training run is a single draw from a high-variance trajectory distribution governed by weight initialization, mini-batch shuffling, asynchronous CUDA atomics, and rollout sampling noise. On 0.5B–3B post-training or RLVR tasks, changing only the random seed routinely swings held-out accuracy by $2\\text{–}5\\text{ percentage points}$—often larger than the claimed algorithmic improvement! Running $S=1$ seed, or silently restarting a diverged RL seed while keeping only the smooth ones, turns empirical science into lottery-ticket selection.',
        'This session enforces two gold-standard statistical and systems controls during main Capstone execution: **Two-Level Paired Uncertainty Quantification** and **Complete Provenance Accounting**. By running $S \\ge 3$ *paired* seeds (`[42, 137, 2026]`) where Baseline and Proposed Method share identical initialization, data-shard ordering, and evaluation prompt streams within each seed $s$, shared seed difficulty cancels out cleanly in the paired difference $\\Delta_s = M_{\\mathrm{ours}}(s) - M_{\\mathrm{base}}(s)$—dramatically tightening confidence intervals without sacrificing validity.',
        'Simultaneously, systems-grade execution hygiene protects against subtle hardware confounds: counterbalancing execution order (`Base -> Ours` on odd runs, `Ours -> Base` on even runs) neutralizes GPU thermal throttling and OS page-cache warming; keeping every crashed, diverged, or timed-out episode inside the raw JSONL denominator prevents survivorship bias; and tracing every plotted number back to an immutable raw JSONL log + manifest SHA guarantees zero manual transcription errors.'
      ],
      resources: [
        { ref: 'mit_1805', note: 'Review paired vs unpaired variance cancellation and exact McNemar / bootstrap testing over binary outcomes.' },
        { ref: 'mit_6172', note: 'Apply MIT 6.172 performance-engineering controls: counterbalanced run order, thermal stability, and raw trace logging.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the **Two-Level Uncertainty Decomposition** in multi-seed LLM evaluation. Let $m_{i,s}^{\\mathrm{ours}}, m_{i,s}^{\\mathrm{base}}$ be the score on independent test item $i \\in \\{1 \\dots N\\}$ under training seed $s \\in \\{1 \\dots S\\}$, and let $\\Delta_{i,s} = m_{i,s}^{\\mathrm{ours}} - m_{i,s}^{\\mathrm{base}}$. Averaging over items gives each seed’s paired gain $\\bar{\\Delta}_s = \\frac{1}{N} \\sum_{i=1}^N \\Delta_{i,s}$, and averaging over seeds gives the grand estimate $\\bar{\\Delta} = \\frac{1}{S} \\sum_{s=1}^S \\bar{\\Delta}_s$. Notice why you MUST report **both** uncertainty levels separately: (1) **Seed-to-Seed Training SE**, $\\mathrm{SE}_{\\mathrm{seed}} = \\sqrt{\\frac{1}{S(S-1)} \\sum_{s=1}^S (\\bar{\\Delta}_s - \\bar{\\Delta})^2}$, measures whether the training optimization reliably reproduces the gain across different random trajectories; (2) **Item-Level Paired Bootstrap / McNemar SE** measures whether the gain generalizes beyond the finite $N$ test prompts. Increasing $N \\to 10{,}000$ drives item SE near zero, yet tells you *nothing* about $\\mathrm{SE}_{\\mathrm{seed}}$ when $S=1$!',
        'Now dissect **Paired Variance Cancellation**: why did paired seeds shrink variance dramatically when Baseline got `[58%, 62%, 66%]` and Proposed got `[60%, 64%, 68%]`? Algebraically, $\\operatorname{Var}(M_{\\mathrm{ours}} - M_{\\mathrm{base}}) = \\operatorname{Var}(M_{\\mathrm{ours}}) + \\operatorname{Var}(M_{\\mathrm{base}}) - 2 \\operatorname{Cov}(M_{\\mathrm{ours}}, M_{\\mathrm{base}})$. When both runs in pair $s$ share identical starting checkpoint, data permutation, and prompt stream, $\\operatorname{Cov} > 0$ absorbs the common "easy vs hard seed" fluctuation—making $\\mathrm{SE}_{\\mathrm{paired}} \\ll \\mathrm{SE}_{\\mathrm{unpaired}}$! Warning: this cancellation is statistically valid *only* when pairs truly share the random stream; artificially sorting unpaired runs from lowest to highest and pairing them fabricates correlation and is invalid!',
        'Next, dissect **McNemar’s Paired Test** on binary pass/fail outcomes across $N$ test items: form the $2\\times 2$ contingency table of concordant cells ($n_{11}$ both pass, $n_{00}$ both fail) and discordant cells ($n_{10}$ ours-only wins, $n_{01}$ base-only wins). The exact point difference is $\\hat{\\Delta} = (n_{10} - n_{01}) / N$, and under the null hypothesis $p_{10} = p_{01}$, the statistic $\\chi^2 = \\frac{(n_{10} - n_{01})^2}{n_{10} + n_{01}}$ (or continuity-corrected $(|n_{10} - n_{01}| - 1)^2 / (n_{10} + n_{01})$, or exact two-sided Binomial test on $n_{10} \\sim \\mathrm{Bin}(n_{10}+n_{01}, 0.5)$ when $n_{10}+n_{01} < 25$) depends *exclusively* on the discordant items! Inspecting those exact $n_{10}$ wins and $n_{01}$ losses gives you an immediate diagnostic window into heterogeneous treatment effects.'
      ],
      resources: [
        { ref: 'mit_1805_studio', note: 'Verify your paired bootstrap and exact McNemar p-value implementations against MIT 18.05 reference calculations.' },
        { ref: 'pytorch_prof', note: 'Log peak CUDA VRAM and kernel-synchronized wall-clock seconds into every run manifest.' },
        { ref: 'mit_6172', note: 'Review counterbalancing protocols to eliminate GPU boost-clock decay and cache-warming bias.' }
      ]
    },
    stage3: {
      synthesis: [
        'Reading **Deduplicating Training Data (Lee et al., 2022)** alongside **DistServe (Zhong et al., 2024)** highlights how disciplined workload pairing and variance accounting work across both *ML modeling* and *GPU serving systems*. Lee et al. enforce strict paired comparisons across identically sized corpora, identical model seeds, and contamination-audited splits so perplexity and memorization gains can be attributed cleanly to deduplication rather than accidental data-order drift.',
        'DistServe demonstrates the systems counterpart: evaluating serving engines on realistic open-loop Poisson trace replays with strict per-request TTFT and TPOT SLA denominators (counting timed-out/preempted requests honestly instead of dropping them!). Yet systems papers still frequently report single-run averages without counterbalanced multi-run confidence intervals—merging DistServe’s strict Goodput accounting with multi-seed paired statistics gives your Capstone execution methodology both systems and ML rigor.'
      ],
      paperGuides: {
        dedup: 'Focus on Section 4 (Experimental setup matching training steps, architecture, and tokenizer strictly between deduplicated and raw corpora) and Section 5 (Disentangling memorization reduction, train–test leakage removal, and genuine perplexity improvement). Scrutinize how they separate evaluation inflation caused by test-set duplicates from true generalization gains.',
        distserve: 'Focus on Section 6 (Evaluation methodology: trace replay workloads ShareGPT/LongBench/HumanEval, open-loop arrival rates $\\lambda$, and strict Goodput definition requiring *both* TTFT and TPOT SLOs simultaneously). Scrutinize whether multi-run thermal variance or cold-cache effects are reported across repeated workload sweeps, and adopt their strict zero-drop denominator discipline.'
      },
      resources: [
        { ref: 'cs336_s2', note: 'Follow CS336 Systems benchmarking rules (explicit warmup, CUDA sync, median + IQR across repeated runs).' },
        { ref: 'vllm_docs', note: 'Check serving benchmark JSONL trace schemas if running Track B/D latency and Goodput sweeps.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `experiments/capstone/run_matrix.py`, build the orchestrator that executes your locked multi-seed pairs (`seeds = [42, 137, 2026]`) strictly against `configs/capstone_locked.yaml`. At startup, re-verify the pre-registration SHA-256 hash of `test.jsonl` so any accidental dataset modification aborts immediately; alternate execution order (`Base -> Ours` for even index, `Ours -> Base` for odd index) to counterbalance thermal drift; and wrap every run in a manifest writer logging `git_sha`, `seed`, `method`, `status` (`ok` vs `diverged`/`timeout`), `total_tokens_or_flops`, `wall_clock_sec`, `peak_vram_mb`, and path to raw per-item JSONL outputs.',
        'Crucially, enforce two automated **execution invariants** inside the analysis module right after runs finish: (1) **Zero Silent Drops**—assert that every expected item ID $1 \\dots N$ appears in the output JSONL (treating timed-out or malformed responses explicitly as `correct = 0, status = "timeout"` in the denominator rather than skipping the line!); and (2) **Resource Parity Verification**—assert `abs(tokens_ours - tokens_base) / tokens_base <= 0.01` across every seed pair.',
        'Implement both **Paired Prompt-Level Bootstrap 95% CI**, **Seed-Level Paired SE**, and **Exact McNemar Discordant Table** (`n10`, `n01`, continuity-corrected $\\chi^2$, and exact two-sided Binomial $p$-value) directly over the archived raw JSONL logs, plus an automatic slice breakdown exposing which task subsets drive `ours-only wins` vs `base-only wins`.'
      ],
      fullSnippet: `import json
import math
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np


def exact_mcnemar_test(ours: np.ndarray, base: np.ndarray) -> Dict[str, float]:
    """Computes McNemar 2x2 discordant counts, chi2 (Edwards CC), and exact 2-sided binomial p."""
    o = (ours > 0.5).astype(int)
    b = (base > 0.5).astype(int)
    n11 = int(((o == 1) & (b == 1)).sum())
    n10 = int(((o == 1) & (b == 0)).sum())  # ours-only wins
    n01 = int(((o == 0) & (b == 1)).sum())  # base-only wins
    n00 = int(((o == 0) & (b == 0)).sum())
    n_disc = n10 + n01

    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2 / n_disc) if n_disc > 0 else 0.0
    # Exact two-sided binomial p-value under H0: p = 0.5
    if n_disc == 0:
        p_exact = 1.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(n_disc, j) for j in range(k + 1)) * (0.5 ** n_disc)
        p_exact = min(1.0, 2.0 * tail)
    return {"n11": n11, "n10": n10, "n01": n01, "n00": n00, "chi2_cc": chi2_cc, "p_exact": p_exact}


def paired_bootstrap_ci(
    ours: np.ndarray,
    base: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Non-parametric paired bootstrap 95% CI over independent prompt/episode units."""
    assert ours.shape == base.shape and ours.ndim == 1
    diff = ours.astype(np.float64) - base.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def summarize_multiseed_logs(
    seed_logs: Dict[int, Tuple[Path, Path]],
    expected_n: int,
    max_token_gap: float = 0.01,
) -> Dict[str, object]:
    """Audits manifests, enforces zero silent drops & resource parity, and computes 2-level SE."""
    per_seed_deltas: List[float] = []
    pooled_ours, pooled_base = [], []

    for seed, (ours_path, base_path) in sorted(seed_logs.items()):
        o_rows = {r["id"]: r for r in map(json.loads, ours_path.read_text().splitlines()) if r}
        b_rows = {r["id"]: r for r in map(json.loads, base_path.read_text().splitlines()) if r}
        if len(o_rows) != expected_n or len(b_rows) != expected_n or set(o_rows) != set(b_rows):
            raise RuntimeError(f"Seed {seed}: silent drop or ID mismatch (ours={len(o_rows)}, base={len(b_rows)}, exp={expected_n})")

        ids = sorted(o_rows)
        o_vec = np.array([float(o_rows[i]["correct"]) if o_rows[i].get("status", "ok") == "ok" else 0.0 for i in ids])
        b_vec = np.array([float(b_rows[i]["correct"]) if b_rows[i].get("status", "ok") == "ok" else 0.0 for i in ids])
        tok_o = sum(int(o_rows[i].get("train_tokens_share", 0)) for i in ids)
        tok_b = sum(int(b_rows[i].get("train_tokens_share", 0)) for i in ids)
        if tok_b > 0 and abs(tok_o - tok_b) / tok_b > max_token_gap:
            raise RuntimeError(f"Seed {seed}: resource mismatch ({tok_o} vs {tok_b})")

        per_seed_deltas.append(float((o_vec - b_vec).mean()))
        pooled_ours.append(o_vec)
        pooled_base.append(b_vec)

    deltas = np.array(per_seed_deltas, dtype=np.float64)
    mean_delta = float(deltas.mean())
    se_seed = float(deltas.std(ddof=1) / math.sqrt(len(deltas))) if len(deltas) > 1 else float("nan")
    # Item-level paired bootstrap averaged across seeds per item (preserves item independence!)
    item_ours = np.mean(np.stack(pooled_ours, axis=0), axis=0)
    item_base = np.mean(np.stack(pooled_base, axis=0), axis=0)
    _, ci_lo, ci_hi = paired_bootstrap_ci(item_ours, item_base)
    mcnemar_s0 = exact_mcnemar_test(pooled_ours[0], pooled_base[0])

    return {
        "n_seeds": len(deltas),
        "per_seed_deltas_pp": [round(d * 100, 2) for d in per_seed_deltas],
        "mean_delta_pp": round(mean_delta * 100, 2),
        "se_seed_pp": round(se_seed * 100, 2),
        "item_boot_ci95_pp": [round(ci_lo * 100, 2), round(ci_hi * 100, 2)],
        "seed0_mcnemar": mcnemar_s0,
    }`,
      resources: [
        { ref: 'mit_1805_studio', note: 'Check why averaging per-item scores across seeds before bootstrapping avoids artificially multiplying N by S.' },
        { ref: 'cs224n_milestone', note: 'Archive the generated JSON summary directly alongside raw logs for Session 39 auto-exported tables.' }
      ]
    },
    stage5: {
      protocol: [
        'Execute the full **Locked Main Comparison** across all $S = 3$ paired seeds (`42, 137, 2026`), evaluating `test.jsonl` **strictly once** at the frozen stopping criterion (final token cap or Dev-selected checkpoint—NEVER peek at test accuracy across intermediate steps to cherry-pick a peak checkpoint!). Counterbalance run execution order (`Base -> Ours`, `Ours -> Base`, `Base -> Ours`) and log GPU temperature/peak VRAM/wall-clock time inside every manifest.',
        'Inspect the output of `summarize_multiseed_logs`: a clean confirmatory result shows consistent positive sign across all 3 seeds, `se_seed_pp` tightly bounded ($< 1.0\\text{ pp}$), `item_boot_ci95_pp` strictly above your pre-registered margin $\\delta_0$, and `train_tokens` matched within $\\pm 1\\%$. If one seed diverged or failed, **keep it in the logs and main table**—report the exact crash step, diagnose the gradient/KL spike in Session 38, and never sweep a bad seed under the rug.'
      ],
      resources: [
        { ref: 'mit_6172', note: 'Confirm no thermal-throttling slope appears across sequential runs when plotting wall-clock latency.' },
        { ref: 'pytorch_prof', note: 'Capture one representative profiler trace per method if claiming any runtime/VRAM advantage.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 statistical error even senior researchers accidentally commit in multi-seed evaluation is **stacking $S \\times N$ evaluations into one giant bootstrap array of length $S N$**! Because the exact same $N$ test prompts appear $S$ times, concatenating them pretends you evaluated on $3N$ independent prompts—shrinking the item bootstrap CI by $\\sqrt{3} \\approx 1.73\\times$! Notice how `summarize_multiseed_logs` above avoids this trap cleanly: it averages scores per item across seeds (`axis=0`) to preserve exactly $N$ independent item units for the prompt-level CI, while computing `se_seed` separately across the $S$ seed means.',
        'A second lethal Reviewer #2 attack is **early-stopping on Test** ("checkpoint cherry-picking"). If you save checkpoints every 200 steps and report `Ours @ step 1400` vs `Base @ step 1000` because those peaked on `test.jsonl`, you just ran a 10-way maximum selection directly on the test set—adding $+1.5\\text{–}3.0\\text{ pp}$ of pure noise! Always verify via git/manifest timestamps that test evaluation ran strictly once on the Dev-selected or final-budget checkpoint.'
      ],
      resources: [
        { ref: 'mit_1805', note: 'Review independent resampling units and multiple-comparison bias under repeated checkpoint evaluation.' },
        { ref: 'cs224n', note: 'Verify your error-bar conventions (clearly labeling whether bars denote seed SE vs 95% item bootstrap CI).' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Heterogeneous Treatment Effect (HTE) Decomposition on McNemar Discordant Cells**: Aggregate means frequently mask opposing mechanisms (e.g., $+9\\text{ pp}$ on multi-hop faulted tasks offset by $-3\\text{ pp}$ on trivial single-hop queries). Write a 40-line slice analyzer over your saved JSONL logs that isolates all `n10` (`ours-only wins`) and `n01` (`base-only wins`) items and regresses/cross-tabulates them against pre-defined item covariates (prompt length, hop depth, tool-fault flag, or difficulty bucket).',
        'Before running the script, write down your exact prediction of which covariate drives $>70\\%$ of `n10` wins and whether any slice exhibits net `n01` losses—feeding directly into Session 38’s confound controls and negative-result forensics.'
      ],
      resources: [
        { ref: 'mit_1805_studio', note: 'Use stratified bootstrap intervals when reporting subgroup gains, and tag any post-hoc slices clearly as exploratory.' },
        { ref: 'cs224n_milestone', note: 'Turn the discordant slice breakdown into your paper’s primary diagnostic figure.' }
      ]
    }
  },

  38: {
    stage1: {
      commentary: [
        'A main results table proves *correlation*—that Method X scored higher than Baseline Y on Benchmark Z. Only **controlled ablations** establish *causal attribution* (proving which specific ingredient drove the gain rather than an accidental side effect), and only **negative-result forensics** define the *scientific scope* (mapping the exact physical or statistical boundary where the method stops working or loses to the baseline). Without both, a paper reads like a fragile engineering recipe rather than durable science.',
        'In modern LLM research, three hidden confounds repeatedly fool even careful labs: (1) **Response-Length / Compute Exploitation** (a post-training or RL method boosts math accuracy by $+4\\text{ pp}$ solely because it doubled CoT length from 180 to 360 tokens—spending $2\\times$ test-time compute rather than improving per-token reasoning!), (2) **Effective Learning-Rate / Gradient-Scale Drift** (adding a new loss term or normalization implicitly rescales gradients by $1.5\\times$, mimicking a better LR), and (3) **Sub-component Redundancy** (combining ingredients $A+B$ where $95\\%$ of the gain came from $A$ while $B$ actually added latency or hurt calibration).',
        'Equally transformative is **deliberately breaking your own method**. Pushing your Capstone system past its operating envelope—cranking tool-fault rate to $60\\%$, shrinking GRPO group size to $G=2$, extending MQAR beyond $2 d_k$, or pushing INT4 quantization to extreme 2-bit/3-bit regimes—and manually reading 20 raw failure trajectories uncovers the true mechanistic bottleneck and converts potential Reviewer #2 attacks into your paper’s most respected section.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Review Stanford CS224N’s quantitative ablation, error-taxonomy, and qualitative failure-example standards.' },
        { ref: 'lilian_reward_hack', note: 'Study how length exploitation and subtle reward/metric confounds disguise themselves as genuine reasoning gains.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the **$2 \\times 2$ Factorial Causal Interaction Decomposition**. Suppose your method adds two mechanisms $A$ and $B$ on top of Baseline $(0, 0)$. Measuring only $(0,0)$ and $(A,B)$ leaves three distinct realities indistinguishable: pure $A$, pure $B$, or true synergy! Evaluating all four corners $(0,0), (A,0), (0,B), (A,B)$ under identical compute caps yields the marginal effects $\\Delta_A = M_{A0} - M_{00}$ and $\\Delta_B = M_{0B} - M_{00}$, plus the exact **Interaction Effect** $I_{AB} = (M_{AB} - M_{00}) - \\Delta_A - \\Delta_B = M_{AB} - M_{A0} - M_{0B} + M_{00}$. If $I_{AB} > 0$, the two components genuinely synergize (e.g., aux-free routing + fine-grained experts, or observation masking + turn efficiency); if $I_{AB} \\approx 0$, they act additively; if $I_{AB} < 0$, they interfere and you should diagnose the conflict (or drop the redundant component!).',
        'Next, dissect the **Response-Length Confound Residual Regression** to test whether a reasoning/RL gain survives controlling for generated tokens. For each test item $i$, let $\\Delta y_i = y_i^{\\mathrm{ours}} - y_i^{\\mathrm{base}}$ be the paired accuracy gain and $\\Delta L_i = L_i^{\\mathrm{ours}} - L_i^{\\mathrm{base}}$ be the paired token-length change. Fitting the ordinary least squares model $\\Delta y_i = \\beta_0 + \\beta_1 \\Delta L_i + \\varepsilon_i$ separates the total mean gain $\\overline{\\Delta y} = \\beta_0 + \\beta_1 \\overline{\\Delta L}$ into two interpretable pieces: $\\beta_1 \\overline{\\Delta L}$ is the fraction of accuracy gain explained purely by length inflation, while the intercept $\\hat{\\beta}_0 = \\overline{\\Delta y} - \\hat{\\beta}_1 \\overline{\\Delta L}$ estimates the **length-controlled residual gain** at $\\Delta L = 0$! Complement this regression with a hard experimental **Token-Budget-Matched Control** (comparing Baseline at `maj@2` or matched `max_tokens` against Proposed at `pass@1` when mean lengths match) so no linear-regression assumption is even needed.',
        'Finally, enforce the **Confirmatory vs Exploratory Boundary**: any post-hoc error taxonomy or newly discovered failure slice found while inspecting 20 raw logs in Session 38 must be stored cleanly under `exploratory/` and labeled explicitly as *exploratory analysis* in your paper—never retroactively folded into Section 1 as if it were a pre-registered hypothesis.'
      ],
      resources: [
        { ref: 'mit_1805', note: 'Review OLS regression standard errors and paired bootstrap uncertainty for interaction terms $I_{AB}$ and length-controlled intercepts $\\hat{\\beta}_0$.' },
        { ref: 'pku_pdf_lora', note: 'Examine how LoRA rank/regularization ablations separate subspace geometry from simple effective-LR scaling.' },
        { ref: 'pytorch_prof', note: 'Verify any systems/latency ablation claims with hardware profiler traces instead of wall-clock estimates.' }
      ]
    },
    stage3: {
      synthesis: [
        'Re-reading **Dr. GRPO (Liu et al., 2025)** and **LoRA Learns Less and Forgets Less (Biderman et al., 2024)** as *methodological exemplars* shows how confound-busting ablations produce landmark papers without proposing bloated new architectures. Dr. GRPO noticed that R1-Zero’s dramatic response-length explosion wasn’t purely emergent intelligence—it was partially an algebraic artifact of GRPO dividing sequence loss by $1/|y_i|$ (making bloated wrong responses suffer smaller per-token penalties!) and dividing advantage by $\\operatorname{std}(r)$ (overweighting trivial/near-impossible prompts). Removing those two exact divisors proved the causal mechanism immediately.',
        'Biderman et al. applied the exact same scientific scalpel to LoRA: rather than stopping at the headline observation that LoRA forgets less than Full Fine-Tuning, they asked *whether low-rank geometry itself caused reduced forgetting or merely implicit L2/weight-decay regularization*—running matched weight-decay and KL-regularized Full-FT controls to isolate the true Pareto frontier. Adopting this exact "attack your own explanation first" mindset makes your Capstone ablations bulletproof under peer review.'
      ],
      paperGuides: {
        dr_grpo: 'Read Section 3 (Exact mathematical proof of response-length bias from $1/|y_i|$ normalization on negative advantages and difficulty bias from $1/\\operatorname{std}(r)$) and Section 4 (Controlled ablation of Vanilla GRPO vs Dr. GRPO tracking *wrong-answer length* separately from *correct-answer length*, plus base-model "aha moment" controls showing self-reflection already existed pre-RL). Notice how one clean control reframed an entire narrative.',
        lora_forgets: 'Read Section 3–4 (Target-domain Code/Math gain vs Pretraining/General-domain forgetting Pareto frontier across LoRA ranks $r=4..256$ vs Full-FT) and Section 5 (Confound controls: matching Full-FT with heavier weight decay and explicit KL regularization to test whether LoRA’s forgetting advantage is geometric vs regularization-driven). Emulate this exact Pareto-frontier plotting style in your Capstone.'
      },
      resources: [
        { ref: 'cs224n_milestone', note: 'Map your ablation table structure directly onto the CS224N causal-ablation and error-analysis rubric.' },
        { ref: 'repo_trl', note: 'Check exact loss normalization flags (token-mean vs sample-mean) when reproducing Dr. GRPO-style confound controls.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In `experiments/capstone/ablation_analysis.py`, build a single deterministic analysis and table-export script that reads *exclusively* from archived raw JSONL logs (zero hardcoded numbers anywhere in plotting or LaTeX-generation code!). Implement three core analyses: (1) **$2 \\times 2$ Factorial Interaction Analyzer** computing $\\Delta_A, \\Delta_B, \\Delta_{AB}, I_{AB}$ with paired bootstrap 95% CIs on $I_{AB}$ so you can state quantitatively whether synergy is statistically real; (2) **Length-Confound OLS & Bootstrap Residual Check** computing $\\hat{\\beta}_0$ (residual gain at $\\Delta L = 0$), $\\hat{\\beta}_1$, and the exact share of headline gain attributable to length inflation; and (3) **Automated Failure-Regime Boundary Table & 20-Case Error Sampler** pulling 10 `ours-only wins` and 10 `ours-losses` deterministically for manual qualitative inspection.',
        'Include an explicit **Programmatic LaTeX/Markdown Table Exporter** (`--export-tables`) that writes ready-to-include `.tex` and `.md` tables straight into `experiments/capstone/paper/tables/` alongside a JSON checksum manifest—eliminating copy-paste rounding drift between plots, tables, and prose in Session 39.',
        'Keep all post-hoc slice analyses cleanly gated behind an `--exploratory` flag writing exclusively to `experiments/capstone/exploratory/` so confirmatory and exploratory artifacts never cross-contaminate.'
      ],
      fullSnippet: `import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np


def load_paired_vectors(ours_log: Path, base_log: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o = {r["id"]: r for r in map(json.loads, ours_log.read_text().splitlines()) if r}
    b = {r["id"]: r for r in map(json.loads, base_log.read_text().splitlines()) if r}
    ids = sorted(set(o) & set(b))
    assert len(ids) == len(o) == len(b) and len(ids) > 0, "Log ID mismatch or empty log"
    y_o = np.array([float(o[i]["correct"]) if o[i].get("status", "ok") == "ok" else 0.0 for i in ids])
    y_b = np.array([float(b[i]["correct"]) if b[i].get("status", "ok") == "ok" else 0.0 for i in ids])
    l_o = np.array([float(o[i].get("tokens_gen", 0)) for i in ids])
    l_b = np.array([float(b[i].get("tokens_gen", 0)) for i in ids])
    return y_o, y_b, l_o, l_b


def factorial_interaction_ci(
    y00: np.ndarray, yA0: np.ndarray, y0B: np.ndarray, yAB: np.ndarray, n_boot: int = 10000, seed: int = 0
) -> Dict[str, object]:
    """Computes 2x2 factorial marginal effects and interaction I_AB with paired bootstrap 95% CI."""
    dA = yA0 - y00
    dB = y0B - y00
    dAB = yAB - y00
    inter = dAB - dA - dB  # I_AB = (yAB - y00) - (yA0 - y00) - (y0B - y00)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(inter), size=(n_boot, len(inter)))
    b_inter = inter[idx].mean(axis=1)
    return {
        "delta_A_pp": round(float(dA.mean()) * 100, 2),
        "delta_B_pp": round(float(dB.mean()) * 100, 2),
        "delta_AB_pp": round(float(dAB.mean()) * 100, 2),
        "interaction_I_AB_pp": round(float(inter.mean()) * 100, 2),
        "interaction_ci95_pp": [round(float(np.percentile(b_inter, 2.5)) * 100, 2), round(float(np.percentile(b_inter, 97.5)) * 100, 2)],
    }


def length_confound_audit(
    y_o: np.ndarray, y_b: np.ndarray, l_o: np.ndarray, l_b: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> Dict[str, float]:
    """Regresses paired accuracy gain dy on length delta dL to isolate non-length residual gain."""
    dy = y_o - y_b
    dL = l_o - l_b
    var_dL = float(np.var(dL))
    if var_dL < 1e-12:
        return {"raw_gain_pp": float(dy.mean() * 100), "mean_dL": float(dL.mean()), "beta0_resid_pp": float(dy.mean() * 100), "length_explained_pp": 0.0}

    def fit_ols(a_dy: np.ndarray, a_dL: np.ndarray) -> Tuple[float, float]:
        slope = float(np.cov(a_dL, a_dy, ddof=0)[0, 1] / max(1e-12, np.var(a_dL)))
        intercept = float(a_dy.mean() - slope * a_dL.mean())
        return intercept, slope

    b0, b1 = fit_ols(dy, dL)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(dy), size=(n_boot, len(dy)))
    b0_boots = np.array([fit_ols(dy[j], dL[j])[0] for j in idx])
    return {
        "raw_gain_pp": round(float(dy.mean()) * 100, 2),
        "mean_dL_tokens": round(float(dL.mean()), 1),
        "beta0_length_controlled_pp": round(b0 * 100, 2),
        "beta0_ci95_lo_pp": round(float(np.percentile(b0_boots, 2.5)) * 100, 2),
        "beta0_ci95_hi_pp": round(float(np.percentile(b0_boots, 97.5)) * 100, 2),
        "length_explained_pp": round(float(b1 * dL.mean()) * 100, 2),
    }


def export_markdown_table(rows: List[Dict[str, object]], cols: List[str], out_path: Path) -> None:
    """Programmatically exports verified tables straight from archived logs (zero manual typing)."""
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\\n".join([header, sep] + body) + "\\n", encoding="utf-8")`,
      resources: [
        { ref: 'mit_1805_studio', note: 'Cross-check bootstrap confidence intervals for OLS slope/intercept estimates.' },
        { ref: 'cs224n', note: 'Format your exported ablation tables with explicit resource budgets, seeds, and CIs.' }
      ]
    },
    stage5: {
      protocol: [
        'Execute your **Ablation & Confound Control Matrix** (3–4 leave-one-out / factorial ablations + 1 mandatory confound-elimination control—such as token-budget-matched `maj@k` or effective-LR-matched control—plus 1 deliberate **Boundary Stress Test** pushing fault rate, context length, or quantization bits past your predicted failure threshold). Verify that every ablation keeps total training tokens/FLOPs strictly identical to the main table (if changing batch size or sequence length, adjust step count so $B \\times L \\times \\text{steps}$ stays locked!).',
        'Manually inspect **10 raw `ours-only wins` and 10 raw `ours-losses`** from your archived JSONL logs and classify every failure into a mutually exclusive **Error Taxonomy** (e.g., *parsing/verifier formatting*, *premature abstention*, *redundant tool retry loop*, *reasoning arithmetic slip*, or *context truncation*). Never skip raw text inspection: reading 20 actual traces catches silent regex/verifier bugs that aggregate metrics can hide for weeks.'
      ],
      resources: [
        { ref: 'cs224n_milestone', note: 'Follow the CS224N error-taxonomy checklist to ensure qualitative examples illuminate failure mechanisms.' },
        { ref: 'lilian_agents', note: 'Use standard multi-turn agent failure categories (hallucinated tool args, error-looping, context overflow) if running Track A.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 confound Reviewer #2 loves to expose in post-training and reasoning ablations is **compute-asymmetric length exploitation**: your method improves accuracy by $+4\\text{ pp}$, average output length grows from $180 \\to 360$ tokens, and you never checked what happens if you let the Baseline spend $360$ tokens (`maj@2` or higher `max_tokens`)! Running `length_confound_audit` AND an explicit **Accuracy-vs-Total-Inference-Tokens Pareto curve** settles the objection conclusively—either proving true per-token efficiency or honestly revealing that your method acts primarily as a test-time-compute allocator.',
        'A second severe vulnerability is **hidden negative interaction or dead-weight complexity**. If your factorial check reveals $M_{AB} = 66.2\\%, M_{A0} = 66.0\\%, M_{0B} = 62.5\\%, M_{00} = 62.0\\%$, then ingredient $B$ contributes essentially zero ($+0.2\\text{ pp}$, well inside noise)! Instead of keeping $B$ in your final paper out of sunk-cost attachment, simplify your method to $A$ alone and report $B$’s null result honestly—ICLR reviewers strongly reward parsimonious mechanisms backed by clean ablations.'
      ],
      resources: [
        { ref: 'cs224n', note: 'Study how top papers present negative ablation results cleanly to tighten their causal claim.' },
        { ref: 'mit_6172', note: 'Ensure latency/throughput ablation controls isolate kernel time from Python/logging overhead.' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Dominant-Failure v2 Fix Spec**: From your 20-case error taxonomy, identify the single failure mode accounting for $>40\\%$ of remaining errors (for example, in Track A, late-turn context overflow dropping earlier tool observations; in Track B, overconfident PRM scores on formatting-clean but logically wrong steps; in Track C, DeltaNet key collisions on repeated entity names).',
        'Draft a crisp 1-page **v2 Mechanism & Falsification Test**—including the exact 10-line code diff and 30-minute diagnostic experiment that would verify whether fixing that dominant failure extends the operating envelope—providing both a rigorous Future Work section for Session 39 and a ready-to-launch post-Capstone research project.'
      ],
      resources: [
        { ref: 'cs224n_proposal', note: 'Frame the v2 failure-mode fix using the exact Claim–Mechanism–Scope structure.' },
        { ref: 'deepseek_r1', note: 'Review how DeepSeek-R1 turns Section 4 failure diagnoses into clear future research directions.' }
      ]
    }
  },

  39: {
    stage1: {
      commentary: [
        'Brilliant experiments that are communicated unclearly or cannot be reproduced from a clean clone produce **zero lasting scientific impact**. A top-tier ICLR, NeurIPS, or OSDI paper is never written as a chronological lab diary ("First we tried X, it broke, then we tweaked Y until accuracy went up"). Instead, it is structured as a **tight logical proof**: every claim in the Abstract and Introduction forms a node in an explicit dependency graph backed one-to-one by a specific equation, table, or figure, and every reported number regenerates verbatim from raw archived logs via one command.',
        'Reviewers read papers top-down in two passes: in the first 10 minutes they scan **Title → Abstract → Contributions list in Intro → Main Figures & Captions → Table 1 → Limitations**. If a reader looking *only* at Figure 1 and its caption cannot grasp the baseline, resource cap, seed count, error-bar definition, and core takeaway, the paper loses momentum before Section 3 is ever read. Conversely, a candid, quantitatively bounded **Limitations** section—explicitly acknowledging $0.5\\text{B}$–$3\\text{B}$ compute scale, synthetic vs real-world verifier assumptions, and the exact failure regime mapped in Session 38—earns instant trust from senior Area Chairs.',
        'The engineering counterpart to clear writing is **1-Command Reproducibility (`reproduce.sh`)**. Freezing dependencies, verifying SHA-256 checksums of archived logs and datasets, regenerating every `.tex`/`.md` table and PDF/PNG figure programmatically from raw logs (`--from-logs`), and providing a fast `--smoke` end-to-end training+eval verification (< 5 minutes) ensures that any collaborator—or your future self six months later—can audit every single decimal in the manuscript without guesswork.'
      ],
      resources: [
        { ref: 'cs224n', note: 'Follow Stanford CS224N’s Final Project Report Guidelines for section flow, figure captions, tables, and error analysis.' },
        { ref: 'thu_llm', note: 'Review Tsinghua IIIS’s project report and reproducible code-release checklist.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the **Paper Audit Invariant**: $\\forall \\text{ Claim } c_k \\in \\mathrm{Intro},\\; \\exists!\\; \\text{Artifact } T_k \\in \\{\\text{Tables, Figures, Proofs}\\} \\text{ traceable to } (\\texttt{raw\\_log},\\, \\texttt{git\\_sha},\\, \\texttt{reproduce.sh})$. Build an explicit **Claim–Evidence Trace Matrix** before drafting Section 1: each row lists (1) the exact numbered claim sentence, (2) its verifying Table/Figure number, (3) the exact raw JSONL log filenames + SHA-256 hashes, and (4) the boundary condition qualifying the claim! Any sentence in the Abstract or Introduction that lacks a matching row in this trace matrix is an unsubstantiated overclaim and must be deleted or softened immediately.',
        'Next, dissect the anatomy of a **6–8 Page ICLR/NeurIPS Manuscript** by page budget: **Abstract** (0.25 pp: 4 sentences—Context, Gap, Mechanism, Quantitative Result + Boundary); **Section 1 Intro** (1.0 pp: anchor Figure 1 on page 1 or 2 + 3 crisp numbered Contributions mapped directly to Sections/Tables); **Section 2 Method & Theory** (1.5 pp: formal notation consistent end-to-end, exact loss/architecture equations, explicit assumptions); **Section 3 Experimental Setup** (1.0 pp: frozen models/datasets, matched resource budget, equal-budget Dev tuning proof, exact metric/CI definitions); **Section 4 Main Results & Ablations** (2.0 pp: Main Table with 2-level uncertainty, $2\\times 2$ ablations, confound controls, and negative/boundary regime plot); **Section 5 Related Work & Limitations** (1.25 pp: contrast mechanisms rather than laundry-listing citations, plus candid scale/domain boundaries).',
        'Finally, dissect **Self-Contained Figure & Table Captions** and **Zero Manual Transcription**: every caption must declare (a) exact model & dataset, (b) matched scarce resource (tokens/FLOPs), (c) seed count $S$ and whether error bars denote seed SE vs 95% paired bootstrap CI, and (d) the 1-sentence scientific conclusion. Programmatically exporting `.tex` tables directly from `ablation_analysis.py` guarantees that if you fix a bug or add a rebuttal seed in Session 40, one command updates every table and plot with zero stale decimals.'
      ],
      resources: [
        { ref: 'cs224n', note: 'Verify every section of your 6–8 page draft against the CS224N final-report grading rubric.' },
        { ref: 'mit_1805', note: 'Check statistical reporting conventions (exact CI levels, paired vs unpaired definitions, and significant digits).' },
        { ref: 'thu_llm', note: 'Cross-check code-artifact packaging and clean-environment reproduction standards.' }
      ]
    },
    stage3: {
      synthesis: [
        'Studying **Chinchilla (Hoffmann et al., 2022)** and **$\\mu$P / Tensor Programs V (Yang et al., 2022)** strictly as *craft templates for scientific writing* reveals why both papers became instant classics. Both introduce clean, minimal notation early and preserve it identically from Introduction through Appendices; both anchor their central thesis in a single unmistakable **Hero Figure** (Chinchilla’s IsoFLOPs U-curves; $\\mu$P’s Coordinate Check + zero-shot LR-transfer curves across widths) that lets a reader absorb 80% of the paper in 60 seconds.',
        'Equally instructive is how both papers handle **scope boundaries and theoretical-to-empirical handoffs**. Yang et al. do not bury their practical recipe inside 60 pages of Tensor Programs operator theory—they isolate the exact practitioner scaling table (Table 3) and 10-step Coordinate Check cleanly up front while deferring formal proofs to appendices; Hoffmann et al. explicitly state the exact token/compute envelope ($70\\text{M}$–$16\\text{B}$ models) where their fit was validated. Emulating this structural clarity turns a solid set of experiments into an unforgettable 6–8 page paper.'
      ],
      paperGuides: {
        chinchilla: 'Study the **writing architecture** rather than just the scaling math: inspect Figure 1 (Hero Figure immediately summarizing the compute-optimal shift on page 1), Section 1’s concise contribution framing, how Sections 3.1–3.3 triangulate the same claim with three independent methods, and how the Discussion bounds the result to dense autoregressive training without inference costs.',
        mup: 'Study how Yang et al. bridge deep theory and engineering usability: inspect Figure 1 (zero-shot hyperparameter transfer curves visually proving the thesis at a glance), Table 3 (the exact parametrization scaling table summarizing the entire method in one lookup), and Section 5 (Coordinate Check as a 10-step falsifiable verification test). Notice how every figure caption states exact model family, width sweep, and takeaway.'
      },
      resources: [
        { ref: 'repo_mup', note: 'Inspect `microsoft/mup`’s clean README and reproducible coordinate-check scripts as a template for your own `lmse-lab/` release.' },
        { ref: 'cs224n', note: 'Contrast your Hero Figure against the CS224N visual-clarity checklist.' }
      ]
    },
    stage4: {
      walkthrough: [
        'Deliver both your 6–8 page paper (`experiments/capstone/paper/paper.tex` or structured `paper.md` + auto-exported `tables/` and `figures/`) and a rock-solid **1-Command Reproducibility Harness** (`experiments/capstone/reproduce.sh`) supporting two explicit modes: `--from-logs` (verifies SHA-256 checksums of archived raw logs, runs all unit/invariant tests, regenerates every table and figure verbatim, and audits the Claim–Evidence Trace Matrix in < 60 seconds on CPU) and `--smoke` (runs a miniature end-to-end training + eval + analysis check in < 5 minutes to prove the code path actually executes without bit-rot).',
        'Enforce strict shell and environment hygiene inside `reproduce.sh`: start with `set -euo pipefail`, resolve repo root dynamically via `SCRIPT_DIR` (zero hardcoded `/home/user/...` paths!), pin `PYTHONHASHSEED=0` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, verify `sha256sum -c manifests/logs.sha256`, and check that the regenerated `.tex`/`.md` tables match the paper’s committed table files via `diff -u` so stale manual edits fail CI immediately.',
        'Pair `reproduce.sh` with a concise `claim_trace.json` mapping every numbered Intro claim (`C1, C2, C3`) to its exact exported table file, raw JSONL log SHA, and git commit—making your Session 40 oral defense and Reviewer #2 rebuttal effortless.'
      ],
      fullSnippet: `#!/usr/bin/env bash
set -euo pipefail

# 1-Command Capstone Reproducibility & Claim-Trace Audit (CPU --from-logs | GPU --smoke)
MODE="\${1:---from-logs}"
REPO_ROOT="$(cd "$(dirname "\${BASH_SOURCE[0]}")/../.." && pwd)"
CAP_DIR="\${REPO_ROOT}/experiments/capstone"

export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTHONPATH="\${REPO_ROOT}:\${PYTHONPATH:-}"

echo "[1/5] Verifying Python environment & pinned dependencies..."
python3 --version
python3 -c "import torch, numpy; print('torch:', torch.__version__, 'numpy:', numpy.__version__)"

echo "[2/5] Running lmse-lab mathematical & systems invariant unit tests..."
pytest -q "\${REPO_ROOT}/tests"

echo "[3/5] Auditing archived raw JSONL log & locked test-split SHA-256 checksums..."
(cd "\${CAP_DIR}" && sha256sum -c manifests/logs.sha256)

if [[ "\${MODE}" == "--smoke" ]]; then
  echo "[3b/5] Executing miniature end-to-end training + eval smoke test (< 5 min)..."
  python3 "\${CAP_DIR}/run_matrix.py" --config "\${CAP_DIR}/configs/capstone_locked.yaml" --smoke --out "\${CAP_DIR}/smoke_out"
fi

echo "[4/5] Regenerating all paper tables & figures programmatically from raw logs..."
TMP_OUT="\${CAP_DIR}/.repro_check"
rm -rf "\${TMP_OUT}" && mkdir -p "\${TMP_OUT}/tables" "\${TMP_OUT}/figures"
python3 "\${CAP_DIR}/ablation_analysis.py" \\
  --logs "\${CAP_DIR}/logs" \\
  --export-tables "\${TMP_OUT}/tables" \\
  --out-figures "\${TMP_OUT}/figures"

echo "[5/5] Verifying exact table parity & Claim-Evidence Trace Matrix..."
diff -ru "\${CAP_DIR}/paper/tables" "\${TMP_OUT}/tables"
python3 -c '
import json, pathlib, sys
cap = pathlib.Path(sys.argv[1])
trace = json.loads((cap / "manifests" / "claim_trace.json").read_text())
for claim in trace["claims"]:
    for rel in (claim["table_or_fig"], claim["raw_log"]):
        assert (cap / rel).exists(), f"Missing evidence artifact for {claim[\"id\"]}: {rel}"
print(f"Verified {len(trace[\"claims\"])} paper claims cleanly against archived artifacts.")
' "\${CAP_DIR}"
rm -rf "\${TMP_OUT}"
echo "SUCCESS: All invariants, checksums, tables, and claim traces verified (\${MODE})."`,
      resources: [
        { ref: 'repo_modded_nanogpt', note: 'Study how clean single-command speedrun/repro scripts log exact hardware, git state, and deterministic outputs.' },
        { ref: 'thu_a2', note: 'Cross-check pretraining/systems reproducibility documentation standards from Tsinghua Assignment 2.' }
      ]
    },
    stage5: {
      protocol: [
        'Test `reproduce.sh` under **clean-clone conditions**: check out a fresh copy of your repository into a temporary directory (`/tmp/lmse_repro_test`), activate a clean virtual environment with only your pinned `pyproject.toml`/`requirements.txt`, and run both `./experiments/capstone/reproduce.sh --from-logs` AND `./experiments/capstone/reproduce.sh --smoke`. Zero undocumented environment variables, zero local absolute paths, and zero `diff` mismatches on regenerated tables are allowed.',
        'Perform a **Cold-Reader 10-Minute Audit** of your 6–8 page manuscript: check that (1) every claim in the Abstract appears verbatim in `claim_trace.json` with exact matching decimals, (2) every figure axis has units, legends, seed counts, and CI definitions inside the caption, and (3) Section 5 Limitations candidly states model scale, compute envelope, and the exact failure boundary mapped in Session 38.'
      ],
      resources: [
        { ref: 'cs224n', note: 'Run the final CS224N pre-submission formatting, clarity, and citation checklist.' },
        { ref: 'thu_llm', note: 'Verify your `README.md` gives a stranger a single copy-paste command to rebuild Table 1 and Figure 1.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 credibility killer in otherwise strong papers is **Abstract/Table mismatch and silent decimal inflation**. When authors write "+4.5% improvement" in the Abstract while Table 1 says "+4.17 ± 0.33 pp" (and Figure 2 plots a different seed subset), attentive reviewers immediately question every other number in the paper! Enforcing `diff -ru paper/tables .repro_check/tables` inside `reproduce.sh` makes table–log drift mechanically impossible.',
        'A second frequent writing flaw is **overclaiming generality beyond tested scale or domain**. Writing *"We solve multi-turn agentic credit assignment"* based on a 1.5B model in a 2-tool sandbox triggers instant pushback from Reviewer #2; writing *"On 0.5B–1.5B multi-turn search/code agents under 10–30% tool-fault injection, counterfactual turn advantage improves task success by $+4.2 \\pm 0.6\\text{ pp}$ at matched 1.5M rollout tokens while identifying $>45\\%$ fault rates as the breakdown boundary"* commands immediate respect and makes your paper far harder to attack.'
      ],
      resources: [
        { ref: 'cs224n', note: 'Inspect examples of calibrated scientific claims vs overclaimed titles in CS224N best-paper reports.' },
        { ref: 'repo_torchtitan', note: 'Reference TorchTitan’s config-driven reproducible benchmark tables for systems-grade reporting.' }
      ]
    },
    stage7: {
      blueprint: [
        '**1-Day Prototype — Interactive Failure & Frontier Autopsy Appendix**: Static PDFs obscure the concrete failure traces and mechanistic dynamics behind aggregate tables. Add a clean self-contained HTML or Markdown **Interactive Failure Appendix** (`experiments/capstone/paper/failure_appendix.md`) pairing your 10 `ours-only wins` and 10 `ours-losses` side-by-side with their token-level mechanistic telemetry (e.g., attention/halting heatmaps, PRM step scores, or turn-by-turn KL/advantage traces).',
        'Test the **Hero Figure Persuasion Rule**: hand *only* Figure 1 + its caption to a peer (or inspect it cold yourself after 24 hours) and verify whether 80% of the scientific thesis, baseline parity, and boundary condition are immediately self-evident without reading a single paragraph of body text.'
      ],
      resources: [
        { ref: 'anthropic_monosemantic', note: 'Model your interactive failure-trace appendix on Anthropic’s transparent feature/example inspection layouts.' },
        { ref: 'cs224n', note: 'Keep qualitative appendix examples grounded directly in logged test-item IDs.' }
      ]
    }
  },

  40: {
    stage1: {
      commentary: [
        'Surviving **adversarial peer review** and predicting **cross-domain transfer under shifted assumptions** is the capstone rite of passage separating an engineer who implements papers from an independent Research Scientist who creates them. Self-review naturally drifts toward confirmation bias; writing a ruthless, ICLR/NeurIPS-caliber **Reviewer #2 critique** of your own manuscript forces you to confront your weakest mathematical assumption, strongest unrun baseline, and sharpest threat to external validity *before* an external referee tears them open.',
        'Great rebuttals never rely on defensive rhetoric ("we respectfully disagree; our method is novel and effective"). Every Reviewer #2 objection admits strictly three legitimate scientific responses: (1) **Principled Concession & Claim Tightening** (when the reviewer identifies a genuine scope limitation, narrow the title/abstract/limitations explicitly rather than arguing); (2) **Targeted Rebuttal Micro-Experiment** (a focused 30–45 minute control run executed under the *exact same* frozen evaluation protocol to directly settle an empirical confound); or (3) **Exact Mathematical/Log Proof** (pointing to a specific equation, invariant test, or raw JSONL trace already in the archive).',
        'Finally, true scientific insight must travel beyond the benchmark that birthed it. Applying **Cross-Domain Transfer Calculus**—reweighting your measured regime-conditional gains $\\Delta(r)$ onto an unseen target domain (such as industrial **E&P subsurface telemetry diagnosis**, clinical triage, or multilingual production coding) while explicitly flagging *unsupported regimes* where verifier or distribution assumptions break—transforms your 20-week `LMSE Learning Studio` project into an actionable, falsifiable research agenda for 2026–2027.'
      ],
      resources: [
        { ref: 'cs224n', note: 'Review final oral-defense and peer-review expectations: claim traceability, limitations, and transfer analysis.' },
        { ref: 'thu_llm', note: 'Prepare your 10-minute defense following Tsinghua IIIS’s rigorous claim-to-evidence defense structure.' }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the **Cross-Domain Transfer Reweighting Estimator**: partition the space of operating regimes into disjoint strata $r \\in \\mathcal{R}$ defined by the underlying bottleneck variables (for example, tool fault rate $\\in \\{0\\%, 20\\%, 50\\%\\}$, verifier noise $\\in \\{0\\%, 30\\%\\}$, or context length $\\in \\{4\\text{K}, 32\\text{K}, 128\\text{K}\\}$). Let $\\mathcal{R}_{\\mathrm{measured}}$ be the subset of regimes where you empirically measured paired gain $\\widehat{\\Delta}(r)$ with variance $\\widehat{\\sigma}^2(r)$, and let $w_{\\mathrm{target}}(r)$ be the workload distribution of target Domain X ($\\sum_r w_{\\mathrm{target}}(r) = 1$). Then the **projected transfer gain** on the supported mass $W_{\\mathrm{supp}} = \\sum_{r \\in \\mathcal{R}_{\\mathrm{measured}}} w_{\\mathrm{target}}(r)$ is $\\widehat{\\Delta}_{\\mathrm{target}}^{\\mathrm{supp}} = \\frac{1}{W_{\\mathrm{supp}}} \\sum_{r \\in \\mathcal{R}_{\\mathrm{measured}}} w_{\\mathrm{target}}(r)\\,\\widehat{\\Delta}(r)$, with propagated variance $\\mathrm{SE}_{\\mathrm{target}}^2 = \\frac{1}{W_{\\mathrm{supp}}^2} \\sum_{r \\in \\mathcal{R}_{\\mathrm{measured}}} w_{\\mathrm{target}}(r)^2\\,\\widehat{\\sigma}^2(r)$.',
        'Now dissect the **Support-Coverage & Worst-Case Bound Condition**: the transfer estimate is valid *if and only if* $\\operatorname{supp}(w_{\\mathrm{target}}) \\subseteq \\mathcal{R}_{\\mathrm{measured}}$ (i.e., $W_{\\mathrm{unsupp}} = 1 - W_{\\mathrm{supp}} = 0$) AND the conditional gain $\\Delta(r)$ is invariant across domains given regime $r$ (no unmeasured shift like verifier noise!). Whenever $W_{\\mathrm{unsupp}} > 0$, you MUST compute a **Manski-style partial-identification interval** $[\\widehat{\\Delta}_{\\mathrm{min}},\\, \\widehat{\\Delta}_{\\mathrm{max}}]$ assigning plausible worst-case loss $\\Delta_{\\mathrm{worst}}$ (e.g., $-10\\text{ pp}$ from your boundary failure run!) and best-case gain $\\Delta_{\\mathrm{best}}$ to the unsupported mass $W_{\\mathrm{unsupp}}$: $\\Delta_{\\mathrm{worst\\text{-}case}} = W_{\\mathrm{supp}} \\widehat{\\Delta}_{\\mathrm{target}}^{\\mathrm{supp}} + W_{\\mathrm{unsupp}} \\Delta_{\\mathrm{worst}}$. If $\\Delta_{\\mathrm{worst\\text{-}case}} < 0$, deploying blindly into Domain X is scientifically unjustified until you run a targeted pilot in the unsupported regime!',
        'Finally, dissect the **4-Axis ICLR/NeurIPS Adversarial Review Rubric**: (1) *Soundness* (are estimators unbiased, gradients bug-free, Dev/Test zero-leakage, and resource caps matched?); (2) *Experimental Fairness* (were baselines tuned with equal budget and strongest realistic configs?); (3) *Statistical Rigor* (two-level uncertainty reported, no test peeking, no silent drops, no unverified length confounds?); (4) *Significance & External Validity* (does the mechanism survive a $2\\times$ scale step or domain shift, or is it an artifact of one tiny toy setup?). Scoring every axis ruthlessly from $1$–$4$ exposes the exact single rebuttal experiment with highest expected score lift.'
      ],
      resources: [
        { ref: 'mit_1805', note: 'Verify variance propagation formulas for weighted linear combinations of independent regime-conditional estimators.' },
        { ref: 'deepseek_v3', note: 'Audit how DeepSeek-V3’s hardware assumptions transfer (or fail to transfer) across H800 vs A100 vs consumer GPU regimes.' },
        { ref: 'deepseek_r1', note: 'Audit where R1’s verifiable math/code RLVR transfers cleanly vs where noisy non-verifiable industrial domains break it.' }
      ]
    },
    stage3: {
      synthesis: [
        'Conducting one final meta-critique across **DeepSeek-V3 (2024)** and **DeepSeek-R1 (2025)** crystallizes the entire 20-week arc of Large Model Science & Engineering. Together, these two landmarks demonstrate three durable pillars of transferable scientific engineering: (1) **first-principles bottleneck elimination** (matching MLA, FP8, DualPipe, and aux-free MoE directly to silicon limits rather than chasing fashion), (2) **replacing brittle heuristics with clean verifiable signals** (aux-loss-free bias updates in V3; outcome-verified RLVR replacing fragile PRM/MCTS in R1), and (3) **honest negative-result transparency** (publishing exactly what failed so the field advances faster).',
        'At the same time, this meta-critique exposes the three biggest unsolved frontier challenges heading into 2027—your prime hunting ground post-Capstone: (1) **Verifiable-to-Noisy Generalization** (extending RLVR and self-play beyond clean Python/math compilers into noisy physical, scientific, and industrial domains like E&P diagnostics without Goodhart reward hacking), (2) **Adaptive Compute & Memory Unification** (combining hybrid linear/sparse sequence mixers with per-token latent depth and lifelong test-time memory), and (3) **Faithful Mechanistic Interpretability of Long-Horizon Reasoning** (verifying that a model’s 32K CoT or multi-turn agent trace reflects its true causal computation rather than post-hoc rationalization).'
      ],
      paperGuides: {
        deepseek_v3: 'Synthesize V3 end-to-end across all 6 Pillars: trace how tokenization/data (P1), MLA + aux-free MoE + scaling (P2), FP8 blockwise + DualPipe EP overlap (P3), and sequential MTP (P5) interlock into one coherent equilibrium. List 2 architectural assumptions in V3 that break on single-GPU edge hardware or non-Hopper silicon.',
        deepseek_r1: 'Synthesize R1 end-to-end across Post-Training & Capstone Methodology: trace how Cold-Start SFT, pure RLVR, Rejection Sampling, Distillation (P4), and Section 4’s Failed Attempts (P6) define a reproducible scientific template. Identify the exact verifier-noise assumption that breaks when transferring R1-style RLVR to noisy real-world engineering or scientific domains.'
      },
      resources: [
        { ref: 'deepseek_v3', note: 'Complete your final cross-pillar synthesis dossier linking pretraining systems co-design to your Capstone track.' },
        { ref: 'deepseek_r1', note: 'Identify which R1 post-training insights transfer directly to your target Domain X transfer plan.' }
      ]
    },
    stage4: {
      walkthrough: [
        'In addition to writing `experiments/capstone/reviews_self.md` (two rigorous ICLR reviews), `rebuttal.md` (with 1 executed micro-control experiment), and `transfer_plan.md`, build a quantitative **Cross-Domain Transfer Reweighting & Support-Gap Auditor** (`experiments/capstone/transfer_reweight.py`). Given your empirically measured regime-conditional gains `measured_regimes` (mean $\\widehat{\\Delta}(r)$ and SE $\\widehat{\\sigma}(r)$ across your Session 38 boundary sweeps) and a target domain workload distribution `target_weights` (e.g., industrial E&P telemetry diagnosis with 40% clean queries, 35% sensor/API-faulted queries, and 25% noisy-verifier/unverified queries), the tool computes the exact supported-mass projection, propagated SE, unsupported-mass fraction $W_{\\mathrm{unsupp}}$, and Manski worst-case/best-case transfer bounds.',
        'Include an explicit **Deployment Gate Assertion** that outputs one of three crisp verdicts: `TRANSFER_READY` (zero unsupported mass AND lower 95% CI $> \\delta_0$), `PILOT_REQUIRED_IN_UNSUPPORTED_REGIMES` (lists the exact missing strata $r \\notin \\mathcal{R}_{\\mathrm{measured}}$ and minimum pilot size $N$ required before deployment), or `DO_NOT_TRANSFER` (projected gain or worst-case bound negative due to known breakdown regime dominance).',
        'Embed this script’s exact JSON output inside `experiments/capstone/transfer_plan.md` so your cross-domain transfer defense is backed by explicit mathematical bounds rather than hand-waving optimism.'
      ],
      fullSnippet: `import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class RegimeEstimate:
    delta_pp: float     # Measured paired gain in percentage points (e.g., +6.0)
    se_pp: float        # Standard error of delta_pp in that regime


def audit_cross_domain_transfer(
    measured: Dict[str, RegimeEstimate],
    target_weights: Dict[str, float],
    worst_case_unsupp_pp: float = -10.0,
    best_case_unsupp_pp: float = 10.0,
    practical_bar_pp: float = 2.0,
) -> Dict[str, object]:
    """Computes regime-reweighted transfer gain, propagated SE, and Manski support-gap bounds."""
    total_w = sum(target_weights.values())
    if not math.isclose(total_w, 1.0, abs_tol=1e-4):
        raise ValueError(f"Target regime weights must sum to 1.0 (got {total_w:.4f})")

    supp_w = 0.0
    unsupp_regimes: List[str] = []
    weighted_sum = 0.0
    var_sum = 0.0

    for regime, w in target_weights.items():
        if w < 0.0:
            raise ValueError(f"Negative weight for regime {regime}")
        if regime in measured:
            est = measured[regime]
            supp_w += w
            weighted_sum += w * est.delta_pp
            var_sum += (w ** 2) * (est.se_pp ** 2)
        elif w > 0.0:
            unsupp_regimes.append(regime)

    unsupp_w = max(0.0, 1.0 - supp_w)
    if supp_w <= 1e-9:
        return {"verdict": "PILOT_REQUIRED_NO_SUPPORT", "unsupported_mass": 1.0, "unsupported_regimes": unsupp_regimes}

    cond_proj_pp = weighted_sum / supp_w
    cond_se_pp = math.sqrt(var_sum) / supp_w
    # Manski partial-identification bounds over unsupported target regimes
    manski_lo_pp = weighted_sum + unsupp_w * worst_case_unsupp_pp - 1.96 * math.sqrt(var_sum)
    manski_hi_pp = weighted_sum + unsupp_w * best_case_unsupp_pp + 1.96 * math.sqrt(var_sum)

    if unsupp_w > 0.0:
        verdict = "PILOT_REQUIRED_IN_UNSUPPORTED_REGIMES" if manski_lo_pp < practical_bar_pp else "ROBUST_DESPITE_GAP"
    elif (cond_proj_pp - 1.96 * cond_se_pp) >= practical_bar_pp:
        verdict = "TRANSFER_READY"
    elif (cond_proj_pp + 1.96 * cond_se_pp) <= 0.0:
        verdict = "DO_NOT_TRANSFER"
    else:
        verdict = "INCONCLUSIVE_NEED_MORE_DATA"

    return {
        "supported_mass": round(supp_w, 3),
        "unsupported_mass": round(unsupp_w, 3),
        "unsupported_regimes": unsupp_regimes,
        "supported_proj_delta_pp": round(cond_proj_pp, 2),
        "supported_se_pp": round(cond_se_pp, 2),
        "manski_ci95_bounds_pp": [round(manski_lo_pp, 2), round(manski_hi_pp, 2)],
        "verdict": verdict,
    }`,
      resources: [
        { ref: 'mit_1805', note: 'Verify the propagated standard error and conservative Manski lower-bound calculation.' },
        { ref: 'cs224n', note: 'Include the transfer audit table as the climax of your 10-minute defense slide deck.' }
      ]
    },
    stage5: {
      protocol: [
        'Execute your **Adversarial Rebuttal Protocol** in three strict steps: (1) write `reviews_self.md` containing two full ICLR-format reviews (Summary, Strengths, Weaknesses, Questions, Soundness/Presentation/Contribution/Rating scores)—forcing Reviewer #2 to attack your strongest unverified assumption (e.g., scale sensitivity `0.5B vs 1.5B`, baseline strength, verifier noise, or length confound); (2) execute **at least one genuine 30–45 minute rebuttal micro-control experiment** under your exact frozen eval harness and seed discipline to settle Reviewer #2’s top empirical objection; and (3) write `rebuttal.md` updating your manuscript’s Limitations/Tables transparently (including any negative adjustment the rebuttal run uncovered!).',
        'Run `audit_cross_domain_transfer` on one concrete unseen Domain X (e.g., E&P subsurface telemetry diagnosis, enterprise RAG/MCP orchestration under flaky APIs, or multilingual repo-level debugging). Verify that your `transfer_plan.md` explicitly names (a) which verifier/environment assumption breaks in Domain X, (b) what unsupported regime mass $W_{\\mathrm{unsupp}}$ exists, and (c) the exact minimal pilot instrumentation needed to close that gap.'
      ],
      resources: [
        { ref: 'cs224n', note: 'Time your 10-minute defense walkthrough ensuring every slide traces directly to an archived log or equation.' },
        { ref: 'thu_llm', note: 'Check your final defense bundle (`paper`, `reproduce.sh`, `reviews_self.md`, `rebuttal.md`, `transfer_plan.md`) for completeness.' }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 rebuttal mistake is **running an ad-hoc, un-matched, 1-seed rebuttal check on an easier subset** to make Reviewer #2 go away. Sharp reviewers immediately spot protocol drift between the main paper and the rebuttal (different prompt subset, different decoding temperature, or different baseline config) and downgrade Soundness even further! Every rebuttal micro-control MUST inherit the exact frozen evaluation script, prompt hashing, and logging manifest from `run_matrix.py`.',
        'A second subtle failure during cross-domain defense is **assuming regime labels mean the same thing across domains**. Claiming *"our agent beat baseline by $+11\\text{ pp}$ under 20% tool faults, so it transfers to real industrial telemetry"* silently ignores that your sandbox still had a **100%-accurate deterministic ground-truth verifier** during RL training, whereas noisy industrial logs often carry $20\\%$–$30\\%$ label noise! Explicitly modeling verifier noise as a distinct unsupported regime in `transfer_reweight.py` proves you see the true bottleneck.'
      ],
      resources: [
        { ref: 'lilian_reward_hack', note: 'Review how noisy real-world verifiers re-introduce Goodhart reward hacking when transferring RLVR methods.' },
        { ref: 'deepseek_r1', note: 'Compare verifiable math/code RLVR transfer boundaries against general open-ended tasks in DeepSeek-R1.' }
      ]
    },
    stage7: {
      blueprint: [
        '**Post-Capstone Research Pipeline — Living Frontier Workbench**: Graduating from Session 40 converts `LMSE Learning Studio` and `lmse-lab/` from a 20-week syllabus into your permanent personal research engine. Immediately log your next **3 live 2026–2027 preprints or model releases** as custom Autopsy Dossiers in the **Frontier Radar** tab, running `autopsy_calculator.py` on their disclosed specs and flagging their top undisclosed evidence gaps.',
        'Pick the **2 highest-leverage follow-up projects** emerging directly from your Session 38 Error Taxonomy and Session 40 Transfer Audit—combining your unique intersection across all 6 Pillars (for instance: physics-simulator-verified multi-turn Agentic RL for industrial/E&P diagnostics, or adaptive-depth Hybrid DeltaNet+MLA reasoners tuned via $\\mu$P on single-GPU budgets)—and open each with a 1-page pre-registered gap audit before writing line one of code.'
      ],
      resources: [
        { ref: 'jax_scaling_book', note: 'Keep the JAX Scaling Book and your `autopsy_calculator.py` as permanent first-principles filters for every future frontier release.' },
        { ref: 'cs224n_proposal', note: 'Reuse the pre-registration and claim-trace templates to launch your next independent publication cleanly.' }
      ]
    }
  }
});
