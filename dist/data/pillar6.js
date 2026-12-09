'use strict';

SESSIONS.push(
  {
    id: 35,
    week: 18,
    pillar: 6,
    hours: 5,
    title: 'Research Gap Audit & Problem Formulation across Frontier Tracks',
    artifactIn: ['autopsy_suite (W16)', 'frontier_blocks (W17)', 'ckpt_agent / ckpt_reasoner / LMSE-120M-Base'],
    artifactOut: 'experiments/capstone/gap_audit.md',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Most aspiring researchers fail *before writing a single line of code* because they pick either an untestable grandiose topic or a purely incremental engineering tweak with no generalizable scientific claim. Strong research starts by isolating a sharp **mechanism contradiction** or **unverified assumption** inside an existing system.',
      failureOfPrior: 'Starting with "let’s combine Method A + Method B and hope accuracy goes up 1%" produces unpublishable, uninformative results; without isolating a causal gap and a falsifiable mechanism, every positive or negative outcome teaches nothing.'
    },
    deepTheory: {
      derivation: [
        'Frame a graduate-level research question via the **Claim–Mechanism–Scope Triad**: (1) **Anomaly/Gap** — identify an explicit assumption in prior work that breaks under a concrete regime; (2) **Causal Mechanism** — specify *why* your proposed intervention alters the internal bottleneck (gradient geometry, KL drift, KV bandwidth, credit assignment, or exploration diversity); (3) **Boundary Condition** — state *where* your method should win AND where it should lose or tie.',
        'Select **one** high-leverage Capstone track built cleanly on `lmse-lab/` + `lmse/eval/`: (Track A) *Multi-Turn Agentic RL Credit Assignment & Calibrated Abstention* on noisy/failing tools (`AgentEnv` + `multiturn_grpo.py`); (Track B) *Adaptive Test-Time Compute & PRM Calibration* (`prm_search.py` + `serving_engine_v1`); (Track C) *μP & Scaling Laws for Hybrid DeltaNet/MLA/MoE under Muon* (`deltanet_ttt.py` + `mup.py` + `scaling_fit.py`); or (Track D) *Quantization / Speculative Decoding Impact on Long-CoT Reasoning Faithfulness* (`quant.py` + `spec_decode.py` + `reasoning_eval.py`).',
        'Audit feasibility under fixed compute budget: estimate total GPU-hours, seed count $S \\ge 3$, and **Minimum Detectable Effect (MDE)** $\\delta_{\\min} \\approx (z_{1-\\alpha/2} + z_{1-\\beta}) \\cdot \\mathrm{SE}(\\bar{\\Delta})$ before committing!'
      ],
      equations: '$$\\mathrm{MDE} \\approx 2.8 \\cdot \\frac{\\sigma_{\\mathrm{paired}}}{\\sqrt{S}}, \\qquad \\text{Research Claim Quality} \\propto \\frac{\\text{Generality of Mechanism}}{\\text{Number of Uncontrolled Confounds}}$$',
      assumptions: [
        { assumption: 'Your chosen benchmark/environment has enough statistical power (prompt count $N \\ge 100$ or token precision) that true gains exceed seed noise.', breaksWhen: 'Evaluating RL or Agent runs on 15 toy questions gives $\\pm 6.7\\%$ quantization noise per single problem, rendering $3\\%$ real gains indistinguishable from luck.' },
        { assumption: 'You possess a clean causal intervention where changing **one** mechanism tests the core question.', breaksWhen: 'Simultaneously swapping optimizer, learning rate, prompt template, and architecture confounds the mechanism completely.' }
      ],
      workedExample: 'Suppose Track A runs multi-turn Agentic RL with $S = 3$ training seeds on $N = 150$ held-out tasks. Across paired runs, seed-to-seed difference standard deviation is $\\sigma_{\\mathrm{paired}} = 1.8\\%$. Standard error is $1.8 / \\sqrt{3} = 1.04\\%$, so 80%-power MDE is $\\approx 2.8 \\times 1.04 = 2.9\\%$. If your pilot shows only a $+0.8\\%$ gain, you know *before burning GPU budget* that you either need $N$ expanded / variance reduced or a sharper mechanism!',
      checkQuestion: 'Given a problem statement like *"We propose using GRPO + LoRA + PRM reranking to improve Search Agents"*, identify why an ICLR/NeurIPS Area Chair would reject it at the formulation stage and rewrite it into a crisp, falsifiable scientific claim.',
      checkAnswer: 'The statement bundles 3 unrelated techniques ("kitchen-sink engineering") without a causal hypothesis or isolated mechanism. Rewritten scientifically: *"In multi-turn tool-use RL with unreliable tools, standard outcome-only GRPO assigns uniform negative advantage across every turn of a failed episode, punishing valid recovery queries; we hypothesize that turn-level counterfactual advantage attribution via prefix resampling reduces wasted tool retries and improves task success on fault-injected benchmarks without inflating false-positive guesses."*'
    },
    research: {
      papers: ['model_collapse', 'deepseek_r1'],
      critiquePrompt: 'Inspect Shumailov et al. (2024, Model Collapse) alongside DeepSeek-R1 (2025, Section 4 on Failed Attempts). Study how top research teams frame *what didn’t work* (MCTS/PRM bottlenecks in R1) and *fundamental failure theorems* (tail truncation in Model Collapse) as sharp scientific contributions.',
      sourceRefs: [
        { key: 'cs224n', guide: 'Review Stanford CS224N research problem formulation, claim framing, and literature positioning.' },
        { key: 'mit_1805', guide: 'Review statistical power, paired difference variance, and sample-size sizing.' }
      ]
    },
    implementation: {
      modulePath: 'experiments/capstone/gap_audit.md',
      spec: 'Audit 3 candidate research gaps directly observed during your Weeks 1–17 experiments (including exact failure logs from `lmse-lab/`), run quick 15-minute diagnostic probes on your frozen baselines to verify baseline weakness and variance, and lock in 1 primary Capstone Research Question.',
      invariants: [
        'Traceable empirical motivation: chosen gap cites at least 2 concrete observed failure modes or measurements from your own W1–W17 `lmse-lab/` logs.',
        'Power calculation logged: explicit estimate of MDE and dataset size $N$ before launching full experiments.',
        'Clean codebase separation: baseline and proposed intervention differ strictly by one controlled module/flag inside `lmse-lab/`.'
      ],
      snippet: `# Capstone Gap Audit Checklist (experiments/capstone/gap_audit.md)
# 1. Exact prior assumption violated: ...
# 2. Failure evidence from lmse-lab/ W1-W17: ...
# 3. Single-variable causal intervention & predicted failure boundary: ...`
    },
    experimentation: {
      hypothesis: 'Running a rapid 1-seed pilot probe on two candidate baselines identifies hidden implementation bugs, baseline under-tuning, or insufficient benchmark sensitivity before committing full multi-seed Capstone compute.',
      baselines: ['Strongest tuned baseline from W1–W17 (`ckpt_agent`, `ckpt_reasoner`, `Hybrid 3:1`, or `LMSE-120M-Base`)'],
      ablationMatrix: 'Verify baseline evaluation determinism, dataset size ($N \\ge 100$ or $\\ge 20\\text{M}$ val tokens), and baseline tuning on dev split ONLY (never touch held-out test split!).',
      computeBudget: 'Small pilot verification (< 30 min on 1 GPU).'
    },
    criticalEval: {
      checklist: [
        'Is your baseline genuinely strong and tuned fairly (not a strawman default config)?',
        'Can your claim still produce a publishable, valuable insight even if the primary hypothesis is **disproved**?',
        'Have you kept the held-out test split completely untouched during gap exploration?'
      ],
      deliverable: 'Audited `gap_audit.md` + locked Capstone Track & Pilot Variance Report.'
    },
    innovation: {
      openGap: 'Every frontier technique works in one regime and breaks in another — yet papers routinely claim universal superiority.',
      microHypotheses: [
        'Explicitly formulate **both** a *Primary Gain Hypothesis* (where your method wins) AND a *Crossover / Failure Hypothesis* (the exact parameter or workload boundary where your baseline catches up or wins).'
      ],
      predictionPrompt: 'Write down the exact regime boundary (e.g., fault rate $> 25\\%$, context length $> 2048$, or group size $G=2$) where you predict your proposed method will lose its advantage.'
    }
  },
  {
    id: 36,
    week: 18,
    pillar: 6,
    hours: 5,
    title: 'Falsifiable Hypothesis Design, Baselines & Pre-Registered Research Proposal',
    artifactIn: ['experiments/capstone/gap_audit.md'],
    artifactOut: 'capstone_proposal (experiments/capstone/proposal.md)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'In empirical ML, post-hoc rationalization ("HARKing" — Hypothesizing After Results are Known) and tuning hyperparameters on the test set quietly turn genuine exploration into statistical illusion. Pre-registration locks your primary metric, baselines, and rejection criteria *before* the held-out test runs execute.',
      failureOfPrior: 'Iteratively tweaking test benchmarks, cherry-picking favorable seeds, or comparing against un-tuned baselines inflates apparent gains that vanish completely on unseen workloads or independent replications.'
    },
    deepTheory: {
      derivation: [
        'Construct a formal **Pre-Registered Experimental Protocol**: partition data strictly into `Dev` (used for tuning both baseline and proposed method under **equal tuning budget**) and `Locked Test` (touched once after freezing configs).',
        'Define **Matched-Resource Equivalence**: two training/inference methods are comparable *only* when matched on the scarce resource relevant to the claim: (a) equal total training FLOPs or generated rollout tokens for RL/pretraining, (b) equal inference FLOPs/wall-clock latency for Test-Time Compute, or (c) equal parameter/KV-byte budget for architecture comparisons.',
        'Define **Decision Criterion with Practical Margin $\\delta_0$**: require not merely $p < 0.05$ over zero, but paired bootstrap 95% CI lying strictly above practical threshold $\\delta_0$ (or explicitly report **Inconclusive** if CI spans $[0, \\delta_0]$).'
      ],
      equations: '$$\\Delta_s = M_{\\mathrm{ours}}(s) - M_{\\mathrm{base}}(s), \\qquad \\mathrm{CI}_{95\\%}(\\bar{\\Delta}) = \\left[\\bar{\\Delta}^*_{0.025},\\; \\bar{\\Delta}^*_{0.975}\\right] \\;\\text{via paired bootstrap}$$',
      assumptions: [
        { assumption: 'Independent evaluation units (whole prompts/documents/traces, not correlated sliding windows or step samples) are resampled during bootstrap.', breaksWhen: 'Bootstrapping individual tokens or overlapping chunks treats correlated samples as independent, artificially shrinking confidence intervals by $10\\times$!' },
        { assumption: 'Tuning budget (number of LR/hyperparameter trials) is explicitly capped and equalized between Baseline and Proposed Method.', breaksWhen: 'Running 20 grid-search runs on your proposed method while using default 2022 hyperparameters for the baseline guarantees fake victory.' }
      ],
      workedExample: 'Pre-registration table example for Track A (Agentic RL): Primary metric = Task Success Rate on $N=200$ held-out multi-hop + fault-injected tasks; Secondary = Tool-Calls-per-Success & Abstention F1; Resource cap = matched $1.5\\text{M}$ total generated rollout tokens; Seeds = $3$ paired training seeds (`42, 137, 2026`); Practical significance bar $\\delta_0 = +3.0$ percentage points; Explicit Disproof Trigger = if 95% paired CI includes $< +1.0$ pp or latency overhead $> 15\\%$ without recovery gain.',
      checkQuestion: 'Why is **equalizing the hyperparameter tuning budget** between your baseline and your new method just as critical as matching training tokens/FLOPs?',
      checkAnswer: 'Even a mediocre method tuned across 30 LR/clip/temperature combinations will often beat a strong method evaluated at one off-the-shelf hyperparameter guess (e.g., wrong LR for a changed loss scale). Recording and matching the exact Dev-set tuning budget guarantees any final Test difference comes from the algorithmic mechanism, not uneven tuning effort.'
    },
    research: {
      papers: ['chinchilla', 'dapo'],
      critiquePrompt: 'Audit the baseline tuning and resource-matching discipline in Chinchilla (2022) and DAPO (2025). Identify one exemplary experimental control in each paper and one place where compute-matching or tuning asymmetry could leave room for alternative explanations.',
      sourceRefs: [
        { key: 'cs224n', guide: 'Proposal instructions: problem statement, falsifiable hypothesis, baseline plan, and evaluation metrics.' },
        { key: 'mit_1805', guide: 'Paired bootstrap confidence intervals and hypothesis-rejection criteria.' }
      ]
    },
    implementation: {
      modulePath: 'experiments/capstone/proposal.md',
      spec: 'Write a crisp **2-page Pre-Registered Research Proposal** (`proposal.md` + frozen YAML config matrix `configs/capstone_locked.yaml`) committing to: (1) Exact Hypothesis & Disproof Criteria, (2) Equal-Budget Dev Tuning Protocol, (3) 3+ Ablations isolating mechanism components, and (4) Locked Test Harness script (`lmse/eval/`).',
      invariants: [
        'Hash-locked test split: compute SHA-256 of held-out test file and record it in `proposal.md` prior to tuning.',
        'Git commit lock: tag `capstone-proposal-frozen` before running any test-split evaluations.',
        'Zero-leakage check: automated n-gram / ID overlap check between Dev tuning split and Locked Test split returns `0`.'
      ],
      snippet: `# configs/capstone_locked.yaml
# seeds: [42, 137, 2026]
# budget_cap_tokens: 1_500_000
# dev_tuning_trials_per_method: 6
# locked_test_sha256: "..."`
    },
    experimentation: {
      hypothesis: 'Completing Dev-only hyperparameter tuning (max 6 trials per method) under equal budget stabilizes both baseline and proposed configurations prior to Locked Test execution.',
      baselines: ['Baseline Method (Dev-tuned <= 6 trials)', 'Proposed Method (Dev-tuned <= 6 trials)'],
      ablationMatrix: 'Run the equal-budget Dev tuning runs now, select final frozen configs for Baseline and Proposed Method, and verify full dry-run execution of the logging & eval pipeline on 10 Dev examples.',
      computeBudget: 'Dev tuning runs (~45–60 min on 1 GPU).'
    },
    criticalEval: {
      checklist: [
        'Did you tune the baseline with the exact same effort and resource budget as your proposed method?',
        'Did you specify an explicit **Disproof Criterion** — what exact empirical result will force you to conclude your hypothesis failed?',
        'Did you verify your logging pipeline captures raw per-example outcomes (not just aggregate averages) for paired bootstrap?'
      ],
      deliverable: '2-page `capstone_proposal` (`proposal.md`) + frozen Dev-tuned YAML configs + hash-locked test split.'
    },
    innovation: {
      openGap: 'Static pre-registration often omits **diagnostic probes** that explain *why* a method moved the metric.',
      microHypotheses: [
        'Embed at least **two mechanistic telemetry probes** directly into your locked eval script (e.g., gradient norm/entropy, KV sparsity, induction score, or tool-retry success rate) so results explain *mechanism*, not merely leaderboard score.'
      ],
      predictionPrompt: 'Predict the exact quantitative signature your mechanistic telemetry probe should show if your hypothesis is right vs if gains come from an unintended confound (like longer outputs).'
    }
  },
  {
    id: 37,
    week: 19,
    pillar: 6,
    hours: 6,
    title: 'Controlled Execution, Multi-Seed Paired Variance & Compute Accounting',
    artifactIn: ['capstone_proposal (configs/capstone_locked.yaml)'],
    artifactOut: 'experiments/capstone/run_matrix.py',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'A single lucky seed on a stochastic GPU training run can easily swing downstream accuracy by 3–5% or hide training instability. Scientific validity demands paired multi-seed execution, exact compute/wall-clock accounting, and non-parametric confidence bounds.',
      failureOfPrior: 'Running $S=1$ seed, dropping failed/crashed runs silently, or comparing unpaired evaluations mixes algorithmic signal with random initialization noise and hardware thermal variance.'
    },
    deepTheory: {
      derivation: [
        'Given $S$ paired training seeds (`42, 137, 2026`, sharing identical data order & init per pair $s$) and $N$ independent held-out test items, compute **two distinct uncertainty levels**: (1) **Evaluation Sampling SE** across $N$ test items using paired McNemar / paired prompt-level bootstrap ($\\Delta_{i,s} = y^{\\mathrm{ours}}_{i,s} - y^{\\mathrm{base}}_{i,s}$); (2) **Training Run-to-Run Variance** across the $S$ seeds ($\\bar{\\Delta}_s$).',
        'Why you cannot average away $S=1$ seed with $N=10{,}000$ test prompts: a large $N$ shrinks evaluation noise for *that single trained model*, yet gives **zero** information about whether another random seed or data shuffle reproduces the trajectory!',
        'Pairwise ordering & hardware controls: alternate execution order (`Base -> Ours` for odd runs, `Ours -> Base` for even runs) when measuring wall-clock latency/Goodput to neutralize GPU thermal throttling and cache warming, and archive complete raw JSONL manifests (git SHA, command, seed, wall-clock, peak VRAM, tokens processed).'
      ],
      equations: '$$\\bar{\\Delta} = \\frac{1}{S}\\sum_{s=1}^S \\left(\\frac{1}{N}\\sum_{i=1}^N (m^{\\mathrm{ours}}_{i,s} - m^{\\mathrm{base}}_{i,s})\\right), \\qquad \\mathrm{SE}_{\\mathrm{seed}} = \\sqrt{\\frac{1}{S(S-1)}\\sum_{s=1}^S (\\bar{\\Delta}_s - \\bar{\\Delta})^2}$$\n$$\\text{McNemar Paired Test (binary } N\\text{): } \\chi^2 = \\frac{(n_{10} - n_{01})^2}{n_{10} + n_{01}}$$',
      assumptions: [
        { assumption: 'Every completed run adheres strictly to the pre-registered compute/token cap without early stopping based on peeking at test scores.', breaksWhen: 'Cherry-picking checkpoint step `1200` for Ours and `1500` for Baseline because test accuracy peaked there introduces massive multiple-testing optimism!' },
        { assumption: 'All crashed, diverged, or timed-out runs/requests are retained in logs and denominators.', breaksWhen: 'Silently restarting a diverged RL seed or dropping timed-out eval queries hides instability and biases mean throughput/accuracy upward.' }
      ],
      workedExample: 'On $N=200$ test problems across 3 seeds, Baseline averages `[61.5%, 63.0%, 62.0%]` (mean `62.2%`), Proposed averages `[66.0%, 67.5%, 65.5%]` (mean `66.3%`). Paired per-seed differences are `[+4.5, +4.5, +3.5]` pp $\\implies$ mean gain $+4.17$ pp with seed SE $= 0.33$ pp (remarkably tight because paired seeds share data order!). On Seed 1 (`61.5%` vs `66.0%`), McNemar discordant counts are $n_{10}=19$ (ours-only wins) vs $n_{01}=10$ (base-only wins): $\\chi^2 = (9)^2/29 = 2.79$ — showing why pooling $N$ across seeds or expanding $N$ strengthens per-item significance!',
      checkQuestion: 'Suppose across 3 seeds, Baseline gets `[58%, 62%, 66%]` and Proposed gets `[60%, 64%, 68%]`. Unpaired SE across the two groups is huge ($\\approx 3.3\\%$), making an unpaired $t$-test non-significant — why is the **paired** difference CI dramatically tighter and statistically valid here?',
      checkAnswer: 'Both models in seed $s$ shared the exact same initialization and batch ordering, so seed difficulty affects both together! Unpaired tests double-count that shared seed variance; paired differences $\\Delta_s = \\text{Proposed}_s - \\text{Baseline}_s = [+2\\%, +2\\%, +2\\%]$ cancel shared seed-order variance cleanly and expose the true consistent $+2\\%$ algorithmic effect (provided pairing used identical data order/init before divergence).'
    },
    research: {
      papers: ['dedup', 'distserve'],
      critiquePrompt: 'Inspect how DistServe (2024) and Deduplicating Training Data (2022) structure paired workloads and variance reporting. Identify where systems papers often neglect multi-seed/multi-run variance and propose exact pairing rules for both stochastic training runs and trace-replay serving benchmarks.',
      sourceRefs: [
        { key: 'mit_1805', guide: 'Paired bootstrap resampling, confidence intervals, and multiple-comparison discipline.' },
        { key: 'mit_6172', guide: 'Counterbalancing run order, thermal throttling detection, and raw event logging.' }
      ]
    },
    implementation: {
      modulePath: 'experiments/capstone/run_matrix.py',
      spec: 'Write `run_matrix.py` orchestrating your locked multi-seed runs (`seeds = [42, 137, 2026]`), capturing full provenance manifests (git commit, hardware, seed, wall-clock, peak VRAM, tokens, raw per-item outputs) and computing paired bootstrap 95% CIs + McNemar discordant tables automatically from raw JSONL logs.',
      invariants: [
        'Manifest completeness: every plotted number traces directly to a raw JSONL log + manifest SHA.',
        'Zero silent drops: crashed/timed-out episodes are recorded explicitly with `status != ok` in denominator.',
        'Exact resource match: logs confirm `total_tokens_or_flops(Ours)` matches `Baseline` within $\\pm 1\\%$.'
      ],
      snippet: `def paired_bootstrap_ci(ours: np.ndarray, base: np.ndarray, n_boot: int = 10000, seed: int = 0):
    diff = ours - base # paired over independent prompt/trace units
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))`
    },
    experimentation: {
      hypothesis: 'Executing the locked multi-seed main comparison under paired controls produces tight confidence intervals capable of confirming or cleanly refuting the pre-registered proposal claim.',
      baselines: ['Frozen Dev-tuned Baseline (3 seeds)'],
      ablationMatrix: 'Run all 3 paired seeds for Primary Baseline vs Primary Proposed Method; execute Locked Test evaluation **once** with deterministic manifest logging.',
      computeBudget: 'Main Capstone execution budget (~2–4 GPU-hours total across 6 runs, depending on track).'
    },
    criticalEval: {
      checklist: [
        'Did you avoid peeking at Locked Test mid-training to pick a "best checkpoint" (stick strictly to final step or Dev-selected step)?',
        'Did you retain every single failed/timed-out request or training divergence in your raw tables?',
        'Did you report both **Training Seed Variance** AND **Test Item Paired Bootstrap CI**?'
      ],
      deliverable: 'Locked raw JSONL log archive + Main Results table with 95% CIs & resource accounting.'
    },
    innovation: {
      openGap: 'Aggregate means hide **heterogeneous treatment effects**: a method that helps $+8\\%$ on hard multi-step items and hurts $-4\\%$ on simple items averages $+2\\%$ overall and hides its true mechanism.',
      microHypotheses: [
        'Decompose your paired McNemar wins/losses (`ours-only wins` vs `base-only wins`) by problem property (length, difficulty, domain, or tool-fault presence) to see exactly *which* items shifted.'
      ],
      predictionPrompt: 'Before inspecting per-item logs, predict which subset of test items accounts for the largest `ours-only wins` and whether any subset shows net `base-only wins`.'
    }
  },
  {
    id: 38,
    week: 19,
    pillar: 6,
    hours: 5,
    title: 'Ablation Completeness, Regime Boundaries & Negative-Result Forensics',
    artifactIn: ['experiments/capstone/run_matrix.py (raw main logs)'],
    artifactOut: 'capstone_results (experiments/capstone/ablation_analysis.py)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Main tables show *that* something moved; ablations prove *which piece caused it*, and **negative-result forensics** map the exact physical/statistical boundary where the method stops working — turning a brittle trick into genuine science.',
      failureOfPrior: 'Omitting leave-one-out ablations hides whether 90% of a gain came from a minor formatting fix or unintended output-length inflation; sweeping failures under the rug destroys credibility with senior reviewers.'
    },
    deepTheory: {
      derivation: [
        'Design a **Minimal Causal Ablation Matrix**: if your method modifies 2 ingredients $(A, B)$ over Baseline $(0,0)$, test $(A, 0)$, $(0, B)$, and $(A, B)$ — checking for additivity vs interference ($\\Delta_{AB} - \\Delta_A - \\Delta_B$).',
        '**Confound Elimination**: explicitly test and rule out alternative explanations for your main gain! Common LLM research confounds: (1) *Response-Length Confound* (did accuracy rise only because outputs became $1.5\\times$ longer?), (2) *Effective LR / Gradient-Scale Confound* (did a new loss term just rescale LR?), (3) *Prompt/Template Leakage* or *Temperature Sensitivity*. Run one matched-length / matched-LR control ablation to isolate true mechanism.',
        '**Negative-Result Forensics & Regime Map**: deliberately push your method into the boundary/failure regime predicted in S35 (e.g. ultra-high fault rate, tiny batch/group size, extreme sequence length, or shifted domain) and inspect 20 concrete failure trajectories/samples to formulate a mechanistic failure model.'
      ],
      equations: '$$\\text{Interaction Effect } I_{AB} = (M_{AB} - M_{00}) - (M_{A0} - M_{00}) - (M_{0B} - M_{00})$$\n$$\\text{Length-Controlled Residual: regress } \\Delta_i \\text{ on } (\\mathrm{len}_{\\mathrm{ours},i} - \\mathrm{len}_{\\mathrm{base},i}) \\text{ to verify non-length gain}$$',
      assumptions: [
        { assumption: 'Every ablation holds all unrelated hyperparameters, data shards, and compute caps strictly constant.', breaksWhen: 'Changing batch size or sequence length in an ablation without adjusting step count accidentally changes total tokens processed.' },
        { assumption: 'Exploratory post-hoc slices are labeled clearly as exploratory rather than disguised as pre-registered claims.', breaksWhen: 'Discovering a post-hoc subgroup gain and rewriting the paper as if it were the original primary hypothesis invalidates $p$-values.' }
      ],
      workedExample: 'Suppose Track A (`Agent-GRPO` + `Success-Gated Efficiency` + `Abstention Calibration`) gains $+5.2\\%$ over `SFT+RFT`. Ablation shows: `+GRPO only` $= +3.1\\%$, `+Success-Gated Efficiency` $= +1.4\\%$ extra (and $-35\\%$ tool calls!), `+Abstention` $= +0.7\\%$ overall (yet $+18\\%$ on unanswerable queries!). Meanwhile, at fault rate $= 60\\%$, accuracy collapses below Baseline because negative advantages dominate — cleanly defining the operating envelope!',
      checkQuestion: 'Suppose your proposed RL/post-training method improves benchmark accuracy by $+4\\%$, *and* average response length doubles from 180 to 360 tokens. How would a sharp Reviewer #2 challenge that result, and what single control experiment settles the argument?',
      checkAnswer: 'Reviewer #2 will argue your method didn’t improve per-token reasoning efficiency — it merely spent $2\\times$ inference compute/tokens (`length-exploitation confound`). To settle it, evaluate **Accuracy vs Total Generated Tokens** (e.g., compare Baseline at `maj@2` = 360 tokens vs Proposed at `pass@1` = 360 tokens, OR include a length-matched / `max_tokens`-matched control) to prove whether your method wins at *equal test-time token budget*!'
    },
    research: {
      papers: ['dr_grpo', 'lora_forgets'],
      critiquePrompt: 'Re-read Liu et al. (2025, Dr. GRPO) and Biderman et al. (2024, LoRA Forgets Less) specifically as exemplars of **Confound-Busting Ablations**: trace how each paper diagnosed a spurious explanation (length bias in R1-Zero; rank vs regularization in LoRA) and designed the exact control experiment that proved the true mechanism.',
      sourceRefs: [
        { key: 'cs224n', guide: 'Analysis & Ablation guidelines: quantitative ablations, error taxonomy, and qualitative failure examples.' },
        { key: 'pytorch_prof', guide: 'Verify any systems/runtime claims in ablations with profiler traces rather than rough step timers.' }
      ]
    },
    implementation: {
      modulePath: 'experiments/capstone/ablation_analysis.py',
      spec: 'Write `ablation_analysis.py` running your leave-one-out ablations, length/LR confound control checks, and boundary stress test; auto-generate publication-quality figures (2-column PDF/PNG plots with error bars and regime heatmaps) directly from saved JSONL logs.',
      invariants: [
        'Figure-from-raw-logs guarantee: every plot in `capstone_results` is regenerated programmatically from archived JSONL files (zero manual numbers typed in plotting code).',
        'Explicit exploratory tag: any analysis outside `configs/capstone_locked.yaml` is separated cleanly under `exploratory/`.'
      ],
      snippet: `# Regenerate all Capstone figures directly from logs/
python experiments/capstone/ablation_analysis.py --logs experiments/capstone/logs --out experiments/capstone/figures`
    },
    experimentation: {
      hypothesis: 'Ablating individual components and testing confound controls isolates the exact causal driver of performance gains and maps a reproducible failure boundary.',
      baselines: ['Full Proposed Method', 'Leave-One-Out Component Ablations', 'Length/Compute-Matched Confound Control'],
      ablationMatrix: 'Execute 3–4 focused ablations + 1 deliberate boundary stress test (pushing fault/length/scale past breaking point) + manual inspection of 20 concrete failure cases.',
      computeBudget: '1–2 GPU-hours total.'
    },
    criticalEval: {
      checklist: [
        'Did you test at least one **confound-elimination control** (e.g., length-matched, FLOP-matched, or LR-matched)?',
        'Did you include a clear **Negative Result / Failure Boundary** showing where your method fails or loses to baseline?',
        'Did you inspect raw model outputs on 10 wins AND 10 losses to ensure no hidden parsing/verifier bugs?'
      ],
      deliverable: 'Ablation & Confound-Control Table + Failure Boundary Plot + 20-case Error Taxonomy (`capstone_results`).'
    },
    innovation: {
      openGap: 'Failure cases uncovered during ablation forensics almost always reveal the **next** higher-leverage research idea.',
      microHypotheses: [
        'From your 20 inspected failure cases, write down **one concrete v2 architectural/algorithmic fix** (even if left as Future Work in the paper) and sketch the exact experiment that would test it.'
      ],
      predictionPrompt: 'Identify the single dominant failure mode accounting for $>40\\%$ of remaining errors in your Capstone model.'
    }
  },
  {
    id: 39,
    week: 20,
    pillar: 6,
    hours: 6,
    title: 'Conference Paper Writing (6–8 Pages ICLR/NeurIPS Format) & 1-Command Reproducibility',
    artifactIn: ['capstone_proposal', 'capstone_results'],
    artifactOut: 'experiments/capstone/paper/ + reproduce.sh',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Uncommunicated or non-reproducible research has zero scientific impact. A top-tier conference paper is a tight logical proof: every sentence in the Introduction makes a testable claim, every figure/table in Experiments directly verifies or bounds a claim, and anyone can regenerate the numbers from a clean environment.',
      failureOfPrior: 'Writing papers as chronological lab diaries ("First we tried X, then we tweaked Y") buries the thesis; releasing messy notebooks with hardcoded local paths makes results impossible to audit or build upon.'
    },
    deepTheory: {
      derivation: [
        'Structure a **6–8 Page ICLR / NeurIPS-style Technical Paper** cleanly: (1) **Abstract** (Problem → Gap → Core Mechanism → Quantitative Headline + Boundary); (2) **Introduction** (3 explicit numbered Contributions, each mapped to a specific Section/Table!); (3) **Method & Theoretical Motivation** (Formal notation, exact loss/architecture equations, explicit assumptions); (4) **Experimental Setup** (Models, frozen datasets, matched resource budgets, equal-budget tuning, metrics); (5) **Main Results & Ablations** (95% CIs, confound controls, negative/boundary regimes); (6) **Related Work & Limitations** (honest scope boundaries).',
        '**1-Command Reproducibility Standard**: A clean environment script (`reproduce.sh` / `Makefile`) must (a) pin dependencies (`pyproject.toml` / lockfile), (b) verify SHA-256 of cached logs/data, and (c) regenerate *every* table and figure in the paper verbatim from raw logs (plus provide a `--fast-smoke` flag executing a miniature end-to-end training+eval sanity check in < 5 minutes!).'
      ],
      equations: '$$\\text{Paper Audit Invariant: } \\forall \\text{ Claim } c_k \\in \\mathrm{Intro}, \\; \\exists! \\; \\text{Table/Figure } T_k \\text{ traceable to } \\texttt{reproduce.sh}$$',
      assumptions: [
        { assumption: 'Every number in LaTeX/Markdown tables matches the programmatic output of `ablation_analysis.py` verbatim.', breaksWhen: 'Manually re-typing numbers into LaTeX tables leads to stale/mismatched decimals vs plots — auto-export `.tex` / `.md` tables directly from scripts!' },
        { assumption: 'Limitations section honestly discloses compute scale ($\\le 3\\text{B}$ models / synthetic envs) without overclaiming universal 70B+ generality.', breaksWhen: 'Claiming "solves frontier agent alignment" from a 1.5B local benchmark invites instant desk-rejection from reviewers.' }
      ],
      workedExample: 'Audit an Abstract sentence-by-sentence: (S1) *Context*: Multi-turn tool agents trained with outcome RL suffer credit assignment ambiguity under flaky tools. (S2) *Gap*: Standard GRPO penalizes all turns equally on failed episodes, causing lazy tool-avoidance or blind retries. (S3) *Method*: We introduce success-gated turn efficiency and counterfactual step advantage inside `MultiTurnGRPO`. (S4) *Evidence*: Across 3 seeds on fault-injected search/code tasks at matched 1.5M rollout tokens, accuracy improves by $+4.2\\pm 0.6$ pp with $28\\%$ fewer tool calls, while identifying fault-rate $>45\\%$ as the remaining breakdown regime.',
      checkQuestion: 'Why should your paper’s **Introduction** list 2–3 crisp, falsifiable contributions anchored to exact Tables/Figures, and why should **Limitations** be treated as a strength rather than a confession of failure?',
      checkAnswer: 'Reviewers skim Abstract + Intro + Figures first to extract the paper’s dependency graph: anchoring every claim to a Table lets a reviewer audit soundness in minutes. Honest Limitations demonstrate scientific maturity — showing you understand the exact hardware, scale ($1.5\\text{B}$ vs $70\\text{B}$), and domain assumptions bounding your empirical result rather than leaving reviewers to weaponize them as hidden flaws.'
    },
    research: {
      papers: ['chinchilla', 'mup'],
      critiquePrompt: 'Study the writing craft of Chinchilla (Hoffmann et al., 2022) or $\\mu$P (Yang et al., 2022) as structural templates: trace how their Figures directly answer claims made in the Introduction, how mathematical notation stays consistent end-to-end, and how they state scope limitations cleanly.',
      sourceRefs: [
        { key: 'cs224n', guide: 'CS224N Final Project Report Guidelines: section structure, clarity, tables, error analysis, and reproducibility.' },
        { key: 'thu_llm', guide: 'Tsinghua course project report & artifact release standards.' }
      ]
    },
    implementation: {
      modulePath: 'experiments/capstone/paper/',
      spec: 'Draft the complete **6–8 page Technical Paper** (`paper.tex` or structured `paper.md` + auto-generated tables/figures) alongside a clean `README.md` + `reproduce.sh` in `lmse-lab/` regenerating every figure/table from archived logs and passing a `--smoke` end-to-end run.',
      invariants: [
        'Table–Log checksum parity: auto-generated table scripts reproduce 100% of paper table entries.',
        'Clean-clone `reproduce.sh` execution: runs in a fresh Python venv/subshell without undocumented local environment variables.',
        'Claim–Evidence trace table: every claim in Intro maps explicitly to `(Table/Figure, raw_log_file, git_sha)`.'
      ],
      snippet: `#!/usr/bin/env bash
set -euo pipefail
pytest lmse-lab/tests/
python experiments/capstone/ablation_analysis.py --logs experiments/capstone/logs --export-tables experiments/capstone/paper/tables`
    },
    experimentation: {
      hypothesis: 'Testing `reproduce.sh` from a clean directory/environment uncovers hidden hardcoded paths, seed omissions, or stale numbers before final defense.',
      baselines: ['Manual ad-hoc scripts'],
      ablationMatrix: 'Execute `reproduce.sh --from-logs` (full figure/table rebuild) AND `reproduce.sh --smoke` (end-to-end miniature pipeline check) cleanly from repo root.',
      computeBudget: 'CPU verification (< 10 min).'
    },
    criticalEval: {
      checklist: [
        'Can a stranger clone `lmse-lab/`, read `README.md`, and regenerate Table 1 + Figure 1 in one command without emailing you?',
        'Are every axis unit, baseline definition, temperature, seed count, and confidence interval clearly labeled in figure captions (self-contained captions)?',
        'Did you verify that zero unverified or rounded-up claims appear in the Abstract?'
      ],
      deliverable: '6–8 page Technical Paper + 1-command `reproduce.sh` + Claim–Evidence Trace Matrix.'
    },
    innovation: {
      openGap: 'Static PDFs hide interactive diagnostics and failure traces.',
      microHypotheses: [
        'Add an **Interactive Failure & Frontier Autopsy Appendix** (linking concrete trajectories/attention maps alongside your `Frontier Radar` dossier) so readers can inspect *exact* causal failure examples behind your aggregate tables.'
      ],
      predictionPrompt: 'Identify which single figure in your paper carries 80% of the scientific persuasion — and check if a reader looking *only* at that figure + caption understands your contribution.'
    }
  },
  {
    id: 40,
    week: 20,
    pillar: 6,
    hours: 5,
    title: 'Adversarial Reviewer #2 Peer Review, Rebuttal & Cross-Domain Transfer Defense',
    artifactIn: ['experiments/capstone/paper/ + reproduce.sh'],
    artifactOut: 'capstone_paper (experiments/capstone/rebuttal.md + defense)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'The final step in transforming from an implementer into an independent Research Scientist is surviving **adversarial peer review** and predicting how your discovered mechanism transfers to an **unseen domain** (e.g., scientific reasoning, E&P subsurface modeling, or cross-lingual code) where assumptions shift.',
      failureOfPrior: 'Defending only on the test set you already ran proves narrow interpolation; unchallenged self-review overlooks hidden threats to validity until an external reviewer tears the paper apart.'
    },
    deepTheory: {
      derivation: [
        '**Adversarial Peer Review Framework (ICLR/NeurIPS Rubric)**: Score your own paper ruthlessly along 4 axes: (1) *Soundness* (math proofs, estimator unbiasedness, leakage checks), (2) *Experimental Fairness* (tuning parity, compute matching, baseline strength), (3) *Statistical Rigor* (seed count, paired CIs, non-overclaiming), (4) *Significance & Novelty* (does the insight survive 2× scale or architecture swap?). Write **2 full critical reviews** — one sympathetic yet rigorous, one harsh "Reviewer #2" attacking your weakest assumption.',
        '**Evidence-Based Rebuttal**: Never hand-wave a reviewer objection ("we respectfully disagree — our method works better"). Respond strictly with: (a) **Concession** when valid (tighten claim scope), (b) **Targeted Micro-Experiment** (a 30-min control run directly settling the confound), or (c) **Exact Trace/Derivation** pointing to data/equations.',
        '**Cross-Domain Transfer Calculus**: Partition target workloads into regimes $r$ (e.g., shifting from general Math/Search to specialized **Engineering/E&P diagnostics** or multilingual tasks). Reweight regime-conditional gains $\\Delta_{\\mathrm{target}} = \\sum_r w_{\\mathrm{target}}(r)\\,\\Delta(r)$, explicitly identifying *unsupported regimes* where new out-of-distribution tests are mandatory before deploying.'
      ],
      equations: '$$\\widehat{\\Delta}_{\\mathrm{target}} = \\sum_{r \\in \\mathcal{R}_{\\mathrm{supp}}} w_{\\mathrm{target}}(r)\\,\\Delta(r) \\quad \\text{(valid only when } \\operatorname{supp}(w_{\\mathrm{target}}) \\subseteq \\mathcal{R}_{\\mathrm{measured}}\\text{)}$$',
      assumptions: [
        { assumption: 'Rebuttal experiments follow the exact same frozen evaluation protocol and seed discipline as the main paper.', breaksWhen: 'Running a quick 1-seed ad-hoc rebuttal check on an easier subset exaggerates recovery and contradicts the main paper’s rigor.' },
        { assumption: 'Cross-domain transfer preserves the underlying bottleneck (e.g., credit assignment, KV bandwidth, or scaling exponent).', breaksWhen: 'Transferring an RLVR/Agent method from clean unit-test Python to noisy real-world engineering/E&P domains breaks if no deterministic/high-precision verifier exists — requiring synthetic verifier design or reward-uncertainty calibration first!' }
      ],
      workedExample: 'Simulate a Cross-Domain Transfer test from `AgentEnv` (clean Search/Python) to **Domain X (e.g., Subsurface / Industrial Telemetry Diagnosis)**: Suppose in your Capstone, Agent-GRPO gained $+6\\%$ on clean queries and $+11\\%$ on 20%-faulty tools, while losing $-2\\%$ when ground-truth verification was noisy ($>30\\%$ label noise). Transferring to Industrial E&P diagnosis immediately predicts: (1) noisy historical logs will break naive outcome GRPO unless filtered/verified by physics simulators; (2) calibrated abstention + fault recovery transfers strongly because sensor/API dropouts mimic your fault-injected tool env!',
      checkQuestion: 'Suppose Reviewer #2 raises the lethal objection: *"Your experiments only run at 0.5B–1.5B scale on synthetic/curated benchmarks — why should anyone believe the mechanism holds at 32B+ or on real noisy domains?"* Craft a rigorous 3-part scientific rebuttal (never hand-waving).',
      checkAnswer: '1) **Scope precision**: Acknowledge explicitly that absolute accuracy numbers do not extrapolate linearly to 32B+, and tighten title/abstract claims to the tested regime. 2) **Scale-invariant mechanism check**: Show across 2 scales (`0.5B` vs `1.5B` or `LMSE-35M` vs `120M`) whether the *relative* effect direction and mechanistic probe (e.g., KL drift, entropy, or MQAR capacity curve) stay consistent or follow $\\mu$P/scaling predictions. 3) **Transfer falsification plan**: Define the exact testable prediction and minimal budget run needed to refute or confirm the mechanism at 7B/32B or target domain X.'
    },
    research: {
      papers: ['deepseek_v3', 'deepseek_r1'],
      critiquePrompt: 'Conduct one final meta-critique across the two landmark reports (`DeepSeek-V3` and `DeepSeek-R1`): list the 3 strongest pieces of transferable scientific engineering you absorbed across all 20 weeks, and the 3 biggest open unsolved problems in Large Model Science & Engineering heading into 2027.',
      sourceRefs: [
        { key: 'cs224n', guide: 'Final presentation / oral defense expectations: claim traceability and transfer limitations.' },
        { key: 'thu_llm', guide: 'Final individual defense of experimental claims and open research directions.' }
      ]
    },
    implementation: {
      modulePath: 'experiments/capstone/rebuttal.md',
      spec: 'Deliver the final defense bundle: (1) `reviews_self.md` (2 thorough ICLR-style reviews including harsh Reviewer #2), (2) `rebuttal.md` (including at least **1 real executed micro-control experiment** settling Reviewer #2’s top objection!), (3) `transfer_plan.md` applying your Capstone insight to an unseen real-world/scientific domain (e.g., E&P / industrial / coding), and (4) 10-minute slide deck outline.',
      invariants: [
        'Every Reviewer #2 objection receives either a concrete claim narrowing OR an executed data-backed rebuttal run.',
        'Cross-domain transfer test explicitly identifies which verifier/assumption breaks in the new domain and how to instrument it.'
      ],
      snippet: `# Defense Verification Bundle:
# 1. paper.pdf / paper.md  (6-8 pages, reproduce.sh verified)
# 2. reviews_self.md       (Soundness / Fairness / Stats / Significance)
# 3. rebuttal.md           (Data-backed answers + 1 new micro-control run)
# 4. transfer_plan.md      (Falsifiable prediction on Domain X)`
    },
    experimentation: {
      hypothesis: 'Executing at least one Reviewer #2 control experiment during rebuttal reveals a subtle boundary condition or strengthens confidence in the core mechanism prior to final sign-off.',
      baselines: ['Original paper claim prior to critique'],
      ablationMatrix: 'Run 1 targeted micro-control experiment requested by your own Reviewer #2 critique; update paper limitations/tables transparently without hiding negative adjustments.',
      computeBudget: '1 short control run (~30–45 min on 1 GPU).'
    },
    criticalEval: {
      checklist: [
        'Did your Reviewer #2 actually try to break the paper (attacking confounds, baselines, and verifier validity) rather than writing softball praise?',
        'Can every single sentence in your 10-minute defense be traced to a specific line of code, derivation, or archived JSONL log in `lmse-lab/`?',
        'Have you logged your top 2 follow-up research projects to pursue after graduating from the 20-week LMSE Studio?'
      ],
      deliverable: 'Complete `capstone_paper` Defense Bundle (`reviews_self.md`, `rebuttal.md`, `transfer_plan.md`, 10-min defense outline).'
    },
    innovation: {
      openGap: 'Graduating from the 20-week curriculum turns `LMSE Learning Studio` from a syllabus into a living research workbench.',
      microHypotheses: [
        'Use the **Frontier Radar** tab to log your next 3 live 2026–2027 preprints/models as custom Autopsy Dossiers and seed your post-Capstone research pipeline.'
      ],
      predictionPrompt: 'Looking back across all 6 Pillars (Architecture → Science → Systems → Post-Training/Agents → Frontiers → Capstone), identify which intersection holds your strongest unfair research advantage over the next 12 months.'
    }
  }
);
