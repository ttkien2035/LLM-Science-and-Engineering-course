'use strict';

SESSIONS.push(
  {
    id: 21,
    week: 11,
    pillar: 4,
    hours: 5,
    title: 'Base→Instruct SFT Mechanics, Sequence Packing & Block-Diagonal Masking',
    artifactIn: ['HF Weight Bridge (Qwen2.5/Qwen3-Base 0.5B/1.5B)', 'data_v1 (for KL-drift audit)'],
    artifactOut: 'lmse/posttrain/sft.py',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'A pretrained Base model already holds vast world knowledge and syntactic fluency, yet cannot stop generating or adhere to multi-turn chat boundaries. Supervised Fine-Tuning (SFT) elicits instruction-following format and task priors strictly from a Base model — never waste SFT experiments on an already-Instruct checkpoint.',
      failureOfPrior: 'Naive right-padding wastes 50–80% of compute on pad tokens; naive sequence concatenation without block-diagonal masks leaks context across unrelated documents; using `EOS == PAD` in label masks accidentally deletes the stop token so models ramble endlessly.'
    },
    deepTheory: {
      derivation: [
        'Under the **Superficial Alignment Hypothesis** (LIMA), knowledge resides in pretraining while SFT teaches *format, conversational structure, and response style* — though reasoning/coding SFT can also inject domain trajectories. Given prompt $x$ and demonstration $y$, SFT minimizes masked conditional negative log-likelihood $\\mathcal{L}_{\\mathrm{SFT}} = -\\frac{1}{\\sum m_t} \\sum_t m_t \\log \\pi_\\theta(y_t \\mid x, y_{<t})$, where $m_t = 1$ strictly on **assistant response tokens including final EOS**, and $0$ on user/system prompt tokens.',
        'Crucially, **prompt tokens still shape gradients** through causal attention keys/values ($K_{\\mathrm{prompt}}, V_{\\mathrm{prompt}}$), even though their own logits carry zero loss weight. Furthermore, token-level averaging weights long verbose responses more heavily than concise answers unless sequence-normalized ($\\frac{1}{|S|}\\sum_{s \\in S} \\frac{1}{|y_s|} \\sum_t \\ell_{s,t}$).',
        '**Sequence Packing with Block-Diagonal Attention**: Packing multiple short `(x_k, y_k)` examples into one $L=2048$ row eliminates padding FLOPs, provided (1) attention masks enforce strict **block-diagonal causal isolation** (document $k$ cannot attend to document $k-1$) AND (2) **RoPE position IDs reset to `0`** at the start of every packed example!'
      ],
      equations: '$$\\mathcal{L}_{\\mathrm{SFT}}^{\\mathrm{tok}} = -\\frac{\\sum_{b,t} m_{b,t}\\log \\pi_\\theta(x_{b,t+1} \\mid x_{b,\\le t})}{\\sum_{b,t} m_{b,t}}, \\qquad M_{\\mathrm{packed}}(i, j) = \\mathbb{1}[\\mathrm{doc}(i) = \\mathrm{doc}(j) \\land j \\le i]$$',
      assumptions: [
        { assumption: 'Starting from a true Base checkpoint isolates how instruction-following and refusal/stopping behavior emerge.', breaksWhen: 'Fine-tuning an already-Instruct checkpoint hides formatting/EOS bugs and creates illusory baseline gains.' },
        { assumption: 'Assistant EOS token receives `loss_mask = 1` while trailing padding receives `loss_mask = 0` (`ignore_index = -100`).', breaksWhen: 'Setting `pad_token_id = eos_token_id` and masking all `eos_token_id` targets removes the end-of-turn signal, causing infinite repetitive generation!' }
      ],
      workedExample: 'Pack two turns into length $T=8$: `[U1, A1, EOS, U2, A2, EOS, PAD, PAD]` with `doc_id = [0,0,0,1,1,1,-1,-1]`. Position IDs MUST be `[0,1,2, 0,1,2, 0,0]` (resetting at index 3!). Shifted targets are `[A1, EOS, U2, A2, EOS, PAD, PAD, PAD]`, and response mask is `[0, 1, 0, 0, 1, 0, 0, 0]` (if `U1` ends at index 0, `A1` predicted from `U1` gets mask 1, `EOS` predicted from `A1` gets mask 1, while predicting `U2` from `EOS` gets mask 0!). Verify `sum(mask) == 4` and verify `logits[3..5]` are invariant to mutating tokens `0..2`.',
      checkQuestion: 'Explain why a packed sequence `[doc1, doc2]` requires resetting **both** the attention mask (block-diagonal) AND `position_ids` to `0` at `doc2` — what subtle bug happens if you isolate the attention mask cleanly yet forget to reset `position_ids`?',
      checkAnswer: 'Even with a block-diagonal mask isolating attention scores, RoPE uses `position_ids` to rotate $Q$ and $K$. If `doc2` receives positions `500..650` instead of `0..150`, absolute position shifts may look partially fine under relative differences $n-m$, EXCEPT: (1) if `doc2` starts at position `500` on a model trained at $L=512$, it runs near the end of its context window; (2) attention sinks / first-token norms behave differently; and (3) it violates train–eval parity where every standalone prompt at test time starts at position `0`!'
    },
    research: {
      papers: ['instructgpt', 'lima'],
      critiquePrompt: 'Compare Ouyang et al. (2022, InstructGPT SFT stage) against Zhou et al. (2023, LIMA: Less Is More for Alignment). Critique LIMA’s Superficial Alignment Hypothesis: when does 1,000 curated examples suffice (style/format transfer) versus when does SFT clearly fail (new reasoning, math, or multi-step tool schemas)?',
      sourceRefs: [
        { key: 'cs336_s5', guide: 'Assignment 5 SFT section: prompt formatting, response masking, and Base→Instruct validation.' },
        { key: 'pku_hw1', guide: 'Inspect chat-template loss masking edge cases (multi-turn, EOS, and padding separation).' }
      ]
    },
    implementation: {
      modulePath: 'lmse/posttrain/sft.py',
      spec: 'Implement `PackedSFTDataset` (exact chat-template masking, separate `pad_id != eos_id`, `doc_id` tracking, per-doc `pos_ids` reset) and `run_sft` training `Qwen-0.5B/1.5B-Base` (via `hf_bridge.py` inside `lmse-lab/`!) with both token-avg and sample-avg loss modes.',
      invariants: [
        'Zero cross-document leakage: mutating `doc1` tokens inside a packed `[doc1, doc2]` tensor causes `max(|logits(doc2)_before - logits(doc2)_after|) == 0.0` (FP32).',
        'EOS supervision check: for every valid example, the exact last target token with `mask == 1` is `eos_token_id`.',
        'Base vs SFT stop rate: Base model fails to stop cleanly on >50% of chat prompts; SFT model terminates cleanly at EOS on >95%.'
      ],
      snippet: `def build_packed_attention_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    # doc_ids: (B, T), -1 for pad
    same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
    valid = (doc_ids >= 0).unsqueeze(-1) & (doc_ids >= 0).unsqueeze(-2)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=doc_ids.device))
    return same_doc & valid & causal`
    },
    experimentation: {
      hypothesis: 'Sequence packing with block-diagonal isolation matches unpacked padded SFT quality at $2\\text{–}3\\times$ higher token throughput, while *omitting* block-diagonal isolation (naive concatenated packing) degrades early-turn instruction accuracy.',
      baselines: ['`Qwen-Base` (zero-shot)', 'Unpacked padded SFT', 'Naive concatenated packing (leaky)'],
      ablationMatrix: 'Run Full-FT SFT on `Qwen-0.5B/1.5B-Base` over 5k–10k curated instruction examples comparing `{Unpacked, Packed-Leaky, Packed-BlockDiag}` plus `{Token-mean vs Sample-mean}` loss; log throughput, EOS stop rate, target eval accuracy, and **`data_v1` KL drift**.',
      computeBudget: '1 GPU (~35 min).'
    },
    criticalEval: {
      checklist: [
        'Did you strictly verify your starting checkpoint is a **Base** model (not `-Instruct`)?',
        'Did you print 3 tokenized training examples highlighting `(token, target, mask)` side-by-side to visually confirm prompt tokens are masked (`0`) and assistant+EOS tokens are unmasked (`1`)?',
        'Did you evaluate held-out prompts *before* and *after* SFT using identical decoding settings?'
      ],
      deliverable: 'Packing isolation test + token/throughput comparison + Base→SFT transition report.'
    },
    innovation: {
      openGap: 'Token-averaged SFT over-weights verbose 500-token answers relative to crisp 20-token factual/math answers, encouraging verbosity bias right from SFT.',
      microHypotheses: [
        'Compare token-averaged SFT loss vs **sample-averaged (length-normalized) SFT loss** vs **square-root length normalization** ($|y|^{-0.5}$) on held-out correctness and average response length.'
      ],
      predictionPrompt: 'Predict whether sample-averaged SFT lowers average response length while hurting or improving math/concise QA accuracy.'
    }
  },
  {
    id: 22,
    week: 11,
    pillar: 4,
    hours: 5,
    title: 'Low-Rank Adaptation Geometry (LoRA / DoRA SVD) vs Full-FT Catastrophic Forgetting',
    artifactIn: ['HF Weight Bridge (Qwen-Base)', 'lmse/posttrain/sft.py', 'data_v1'],
    artifactOut: 'ckpt_sft (lmse/posttrain/lora.py)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Fine-tuning all $\\Psi$ parameters for a narrow task requires $16\\Psi$ bytes of optimizer/weight memory and risks erasing general pretraining capabilities (*catastrophic forgetting*). Constraining updates $\\Delta W$ to a low-rank subspace trades expressivity against regularization — but where exactly does that trade-off break?',
      failureOfPrior: 'Freezing all weights except the final head underfits complex behavioral shifts; naive unregularized Full-FT drifts far from the Base distribution; standard LoRA couples weight *magnitude* and *direction* updates inside a single low-rank product, diverging from Full-FT SVD structure.'
    },
    deepTheory: {
      derivation: [
        'For frozen pretrained weight $W_0 \\in \\mathbb{R}^{m \\times d}$, **LoRA** parameterizes $\\Delta W = \\frac{\\alpha}{r} B A$ with $B \\in \\mathbb{R}^{m \\times r}, A \\in \\mathbb{R}^{r \\times d}$, guaranteeing $\\operatorname{rank}(\\Delta W) \\le r$ and shrinking trainable weights from $md$ to $r(m+d)$. Initializing $B=0, A \\sim \\mathcal{N}(0, \\sigma^2)$ ensures $\\Delta W = 0$ at step 0 while $\\nabla_B \\mathcal{L} = (\\nabla_y \\mathcal{L})(Ax)^\\top \\neq 0$ breaks symmetry.',
        'Decompose any weight matrix into magnitude and direction: $W = m \\frac{V}{\\|V\\|_c}$ (column-wise norm). Empirical SVD analysis (**DoRA**, Liu et al. 2024) reveals that Full-FT updates *both* direction and magnitude somewhat independently, whereas LoRA exhibits strong positive correlation between magnitude change and directional change. **DoRA** decouples learnable magnitude vector $m \\in \\mathbb{R}^d$ from LoRA-adapted direction: $W\' = m \\frac{W_0 + \\frac{\\alpha}{r}BA}{\\|W_0 + \\frac{\\alpha}{r}BA\\|_c}$.',
        'Critically, **"LoRA Learns Less and Forgets Less"** (Biderman et al. 2024): rank-$r$ regularization acts as an implicit trust region, keeping $D_{\\mathrm{KL}}(\\pi_{\\mathrm{LoRA}} \\| \\pi_{\\mathrm{Base}})$ on pretraining data (`data_v1`) much smaller than Full-FT — at the cost of underfitting high-complexity tasks (like long-form code/math SFT) unless rank $r$ and target modules (`q,k,v,o` + **`gate,up,down` MLPs!**) are sufficiently high.'
      ],
      equations: '$$W_{\\mathrm{LoRA}} = W_0 + \\frac{\\alpha}{r} B A, \\qquad W_{\\mathrm{DoRA}} = \\mathbf{m} \\odot \\frac{W_0 + \\frac{\\alpha}{r} B A}{\\|W_0 + \\frac{\\alpha}{r} B A\\|_c}$$\n$$\\text{Forgetting Metric: } D_{\\mathrm{KL}}(\\pi_{\\mathrm{Base}} \\| \\pi_{\\mathrm{SFT}}) \\;\\text{on held-out } \\texttt{data\\_v1}$$',
      assumptions: [
        { assumption: 'Adapting MLP layers (`gate_proj, up_proj, down_proj`) alongside Attention projections (`q,k,v,o`) provides necessary knowledge-routing capacity.', breaksWhen: 'Adapting only `q_proj, v_proj` (as in the original 2021 LoRA paper) severely bottlenecks instruction/reasoning SFT performance even at high rank.' },
        { assumption: 'LoRA learning rate is tuned ~5–10× higher than Full-FT (and `LoRA+` uses $\\eta_B > \\eta_A$ because $A$ stays small while $B$ grows from $0$).', breaksWhen: 'Reusing Full-FT LR ($10^{-5}$) for LoRA ($r=8$) stalls learning and makes LoRA appear artificially weak.' }
      ],
      workedExample: 'For `Qwen-1.5B` ($d=1536, d_{ff}=8960$): one SwiGLU MLP (`gate,up,down`) has $3 \\times 1536 \\times 8960 = 41.29\\text{M}$ params. Adding LoRA $r=16$ to all 3 MLP matrices adds $3 \\times 16 \\times (1536 + 8960) = 503{,}808$ trainable params ($1.22\\%$). At inference, merging $W_{\\mathrm{merged}} = W_0 + \\frac{\\alpha}{r}BA$ restores exact **zero latency overhead**!',
      checkQuestion: 'Why does initializing *both* $A = 0$ and $B = 0$ freeze a LoRA adapter completely forever, and why does `LoRA+` (Hayou et al. 2024) argue $\\eta_B$ should be larger than $\\eta_A$?',
      checkAnswer: 'Since $\\nabla_A \\mathcal{L} = \\frac{\\alpha}{r} B^\\top (\\nabla_y \\mathcal{L}) x^\\top$ and $\\nabla_B \\mathcal{L} = \\frac{\\alpha}{r} (\\nabla_y \\mathcal{L}) (Ax)^\\top$, if $A=B=0$, **both gradients are identically zero**, locking weights at $0$ forever. When $B=0, A\\neq 0$, at step 1 only $B$ moves; as width $d$ scales up, Hayou et al. show feature learning efficiency requires $\\eta_B = \\lambda \\eta_A$ ($\lambda \\approx 8\\text{–}16$) so $B$ updates fast enough to keep $\\Delta W x = \\Theta(1)$.'
    },
    research: {
      papers: ['lora', 'lora_forgets'],
      critiquePrompt: 'Read Hu et al. (2021, LoRA) alongside Biderman et al. (2024, LoRA Learns Less and Forgets Less). Evaluate whether LoRA’s lower forgetting is genuinely due to low-rank geometry OR simply equivalent to early-stopped/KL-regularized Full-FT — how would you test Full-FT + explicit KL penalty vs LoRA on the Pareto frontier of Target Gain vs Forgetting?',
      sourceRefs: [
        { key: 'pku_llm', guide: 'Lecture 17: Parameter-efficient fine-tuning, LoRA scaling $\\alpha/r$, and adapter merging.' },
        { key: 'pku_hw1', guide: 'Part 3: Implement LoRA from scratch, count trainable parameters, and verify merge equivalence.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/posttrain/lora.py',
      spec: 'Implement `LoRALinear` and `DoRALinear` from scratch wrapping `nn.Linear` inside `lmse/model/`, with clean `merge_and_unload()` support. Train **`ckpt_sft`** on `Qwen-1.5B-Base` (or `0.5B-Base`) comparing Full-FT vs LoRA ($r \\in \\{4, 16, 64\\}$) vs DoRA ($r=16$), and measure SVD spectrum of $\\Delta W = W_{\\mathrm{FullFT}} - W_{\\mathrm{Base}}$!',
      invariants: [
        'Zero-init identity: at step 0 right after attaching LoRA/DoRA, `max(|model_lora(x) - model_base(x)|) < 1e-6`.',
        'Merge exactness: `max(|model_merged(x) - model_unmerged_lora(x)|) < 1e-5` (FP32) with zero residual adapter parameters.',
        'Gradient isolation: frozen base weights have `requires_grad == False` and `grad is None`.'
      ],
      snippet: `class DoRALinear(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.base.weight + (self.alpha / self.r) * (self.B @ self.A)
        col_norm = w.norm(p=2, dim=1, keepdim=True).detach()
        w_eff = (self.m / col_norm) * w
        return F.linear(x, w_eff, self.base.bias)`
    },
    experimentation: {
      hypothesis: 'Increasing LoRA rank ($4 \\to 16 \\to 64$) traces a clean Pareto curve between Target SFT gain and Pretraining KL Drift (`data_v1`), while Full-FT + explicit KL penalty matches or beats LoRA’s Pareto frontier; meanwhile `ckpt_sft` locks in a clean Base→Instruct checkpoint for W12–W15.',
      baselines: ['Full-FT SFT', 'Full-FT + KL penalty ($\\beta_{\\mathrm{kl}} D_{\\mathrm{KL}}(\\pi \\| \\pi_{\\mathrm{Base}})$)', 'LoRA (`attn-only` vs `attn+mlp`)'],
      ablationMatrix: 'Run `{Full-FT, Full-FT+KL, LoRA r=4/16/64 (attn+mlp), LoRA r=16 (attn-only), DoRA r=16}` on `Qwen-Base`; plot **Target SFT Benchmark Acc vs `data_v1` KL Drift** and inspect top-32 singular values of Full-FT $\\Delta W$. Freeze best clean SFT as `ckpt_sft`.',
      computeBudget: '1 GPU (~45–60 min across LoRA/Full-FT comparisons).'
    },
    criticalEval: {
      checklist: [
        'Did you tune LoRA’s learning rate independently ($\\sim 10\\times$ higher than Full-FT) so LoRA isn’t under-trained?',
        'Did you compute `data_v1` KL drift using exact token-wise $\\sum p_{\\mathrm{base}} \\log(p_{\\mathrm{base}}/p_{\\mathrm{sft}})$ rather than just marginal perplexity change?',
        'Did you test `merge_and_unload()` inference speed and logit parity before saving `ckpt_sft`?'
      ],
      deliverable: 'Target Gain vs Forgetting KL Pareto plot + Full-FT $\\Delta W$ SVD spectrum + frozen `ckpt_sft`.'
    },
    innovation: {
      openGap: 'Uniform LoRA assigns identical rank $r$ to every layer, even though SVD of Full-FT $\\Delta W$ shows top/bottom layers need higher effective rank than middle layers (or vice versa).',
      microHypotheses: [
        'Measure the stable rank $\\|\\Delta W\\|_F^2 / \\|\\Delta W\\|_2^2$ across every layer of your Full-FT SFT run, then allocate **non-uniform rank per layer** at identical total adapter parameter count and compare against uniform $r=16$.'
      ],
      predictionPrompt: 'Predict which layers in `Qwen-Base` exhibit the largest Full-FT $\\Delta W$ stable rank during SFT (input/early layers, middle reasoning layers, or final output layers).'
    }
  },
  {
    id: 23,
    week: 12,
    pillar: 4,
    hours: 5,
    title: 'Bradley-Terry Reward Modeling, Calibration & Goodhart’s Law Overoptimization',
    artifactIn: ['ckpt_sft (from W11)', 'Preference pairs dataset'],
    artifactOut: 'ckpt_rm (lmse/posttrain/reward_model.py)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Many desired properties (helpfulness, safety, elegance, absence of subtle bugs) cannot be captured by static cross-entropy on a single target string. Instead, we learn a scalar proxy reward from human/AI pairwise preferences — immediately exposing the model to **Goodhart’s Law** once downstream optimization exploits flaws in that proxy.',
      failureOfPrior: 'SFT treats every token equally and penalizes valid alternative phrasing; using raw uncalibrated reward scores without KL penalties lets policies maximize spurious features (verbosity, sycophancy, markdown headers) while true gold quality collapses.'
    },
    deepTheory: {
      derivation: [
        'Given prompt $x$ and pair $(y_w \\succ y_l)$, the **Bradley-Terry (BT)** model posits latent reward $r^*(x,y)$ such that $\\mathbb{P}(y_w \\succ y_l \\mid x) = \\sigma(r^*(x, y_w) - r^*(x, y_l))$. Maximum likelihood yields pairwise ranking loss $\\mathcal{L}_{\\mathrm{RM}} = -\\mathbb{E}[\\log \\sigma(r_\\phi(x, y_w) - r_\\phi(x, y_l))]$, invariant to arbitrary prompt-dependent shifts $r_\\phi(x,y) + c(x)$ (often regularized with a tiny center penalty $\\lambda (r_w + r_l)^2$ so scores stay centered near $0$).',
        'Under a KL-constrained RL objective $\\max_\\pi \\mathbb{E}[r_\\phi(x,y)] - \\beta D_{\\mathrm{KL}}(\\pi \\| \\pi_{\\mathrm{ref}})$, Gao et al. (2023) discovered a striking empirical scaling law for **Reward Overoptimization**: defining KL distance $d = \\sqrt{D_{\\mathrm{KL}}(\\pi \\| \\pi_{\\mathrm{ref}})}$, proxy reward rises monotonically while **true gold reward** follows $R_{\\mathrm{gold}}(d) \\approx d(\\alpha_{\\mathrm{boN}} - \\beta_{\\mathrm{over}} d)$, peaking at an intermediate KL budget before plunging downward as optimization exploits blind spots in $r_\\phi$!',
        'Analyze **Reward Calibration & Length Confounding**: if chosen responses in training data are systematically longer than rejected ones, $r_\\phi$ learns a spurious shortcut $r_\\phi(x,y) \\propto |y|$. Inspecting accuracy separately on *length-matched* vs *length-inverted* (`len(y_w) < len(y_l)`) validation pairs exposes shortcut learning immediately.'
      ],
      equations: '$$\\mathcal{L}_{\\mathrm{RM}}(\\phi) = -\\mathbb{E}_{(x, y_w, y_l)}\\!\\left[\\log \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big)\\right]$$\n$$R_{\\mathrm{gold}}(d) \\approx d(\\alpha - \\beta d) \\quad \\text{where } d = \\sqrt{D_{\\mathrm{KL}}(\\pi \\| \\pi_{\\mathrm{ref}})} \\approx \\sqrt{\\log N - \\frac{N-1}{N}} \\;\\text{(Best-of-N)}$$',
      assumptions: [
        { assumption: 'Human/synthetic preferences satisfy transitivity and context-consistent calibration across prompts.', breaksWhen: 'Non-transitive preference cycles or mixed annotator criteria make BT probabilities inconsistent, capping RM Bayes accuracy.' },
        { assumption: 'Length and formatting artifacts are uncorrelated with ground-truth quality.', breaksWhen: 'Length correlation in preference datasets (e.g., Anthropic HH / UltraFeedback) teaches RM that "longer + bulleted == better", causing Best-of-N to select bloated incorrect essays.' }
      ],
      workedExample: 'Use Best-of-$N$ sampling from `ckpt_sft` as an exact analytical KL probe! For $N \\in \\{1, 2, 4, 8, 16, 32, 64\\}$ samples per prompt, exact analytical KL divergence of Best-of-$N$ from $\\pi_{\\mathrm{ref}}$ is $D_{\\mathrm{KL}} = \\log N - \\frac{N-1}{N}$ (at $N=16$: $\\ln 16 - 15/16 = 1.835$ nats, $d = 1.355$). Plotting proxy RM score vs a stronger **Gold Judge / Verifier** across $N=1\\dots 64$ directly exposes the inverted-U Goodhart overoptimization curve without running a full PPO loop!',
      checkQuestion: 'Why does the exact KL divergence of Best-of-$N$ sampling from $\\pi_{\\mathrm{ref}}$ equal $\\log N - \\frac{N-1}{N}$ (independent of the reward function when ties have probability 0), and how does this make Best-of-$N$ an ideal controlled testbed for studying Goodhart’s Law?',
      checkAnswer: 'Assuming continuous/distinct scores across $N$ i.i.d. draws from $\\pi_{\\mathrm{ref}}$, the winning sample has quantile rank $U \\sim \\mathrm{Beta}(N, 1)$ with density $N u^{N-1}$ on $[0,1]$, so its Radon-Nikodym ratio $\\frac{d\\pi_{\\mathrm{BoN}}}{d\\pi_{\\mathrm{ref}}} = N u^{N-1}$. Integrating $\\int_0^1 N u^{N-1} \\ln(N u^{N-1}) du = \\ln N - \\frac{N-1}{N}$ gives exact KL! Thus varying $N$ sweeps $d = \\sqrt{D_{\\mathrm{KL}}}$ cleanly to measure when a proxy RM diverges from true Gold quality.'
    },
    research: {
      papers: ['rm_overopt', 'dora'],
      critiquePrompt: 'Read Gao et al. (2023, Scaling Laws for Reward Model Overoptimization). Critique the synthetic "gold RM" experimental setup (using a 6B RM as ground-truth oracle for smaller proxy RMs): where might true human preferences or verifiable ground-truth tasks behave differently from a synthetic 6B oracle?',
      sourceRefs: [
        { key: 'pku_hw2', guide: 'Part 1: Preference dataset inspection, length bias audit, and Bradley-Terry RM training.' },
        { key: 'cs336', guide: 'Alignment & RLHF lecture: Bradley-Terry derivation, KL constraints, and reward hacking.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/posttrain/reward_model.py',
      spec: 'Attach a scalar linear `rm_head(h_eos)` onto `ckpt_sft` inside `lmse/model/`, implement BT loss + optional length-debiased margin / centering penalty, train **`ckpt_rm`**, and run a Best-of-$N$ ($N=1\\dots 32$) Goodhart audit against a held-out Gold verifier/stronger judge.',
      invariants: [
        'Symmetry antisymmetry: swapping $(y_w, y_l)$ maps logit difference $\\Delta r \\mapsto -\\Delta r$ exactly.',
        'Calibration check: bucket predicted $\\sigma(r_w - r_l)$ into deciles and verify ECE (Expected Calibration Error) on held-out pairs.',
        'Length-inverted slice audit: separately report RM accuracy on pairs where `len(y_w) < len(y_l)` to detect length hacking.'
      ],
      snippet: `def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor, center_coef: float = 1e-3):
    margin = r_chosen - r_rejected
    loss = -F.logsigmoid(margin).mean()
    center_reg = center_coef * (r_chosen.pow(2) + r_rejected.pow(2)).mean()
    return loss + center_reg, {"acc": (margin > 0).float().mean(), "margin": margin.mean()}`
    },
    experimentation: {
      hypothesis: 'Standard BT RM achieves high overall pair accuracy ($>70\\%$) yet drops sharply on length-inverted pairs (`len(chosen) < len(rejected)`), and Best-of-$N$ optimization drives proxy `ckpt_rm` score up monotonically while true Gold accuracy peaks around $N=8\\text{–}16$ and then degrades.',
      baselines: ['Standard BT RM (`ckpt_rm`)', 'Length-controlled / Margin-centered RM', 'Random Best-of-$N$ ($N=1$)'],
      ablationMatrix: '1) Train `ckpt_rm` with and without length-balanced subsampling / length-regularization; 2) Evaluate Best-of-$N$ ($N \\in \\{1, 2, 4, 8, 16, 32\\}$) on held-out prompts using both `ckpt_rm` (proxy) and a verifiable/gold scorer.',
      computeBudget: '1 GPU (~35 min training `ckpt_rm` + BoN sampling).'
    },
    criticalEval: {
      checklist: [
        'Did you split preference pairs strictly by *prompt group* (same prompt never appears in both train and val)?',
        'Did you report accuracy separately on length-aligned vs length-inverted pairs?',
        'Did you initialize `rm_head` weights small (or zero) so initial margins don’t start noisy?'
      ],
      deliverable: 'RM Calibration + Length-bias breakdown + Best-of-$N$ Goodhart overoptimization curve + `ckpt_rm`.'
    },
    innovation: {
      openGap: 'Single scalar RMs easily overfit surface style/length heuristics, causing severe Goodhart divergence at high KL.',
      microHypotheses: [
        'Test an **Ensemble of 3 LoRA RMs with Uncertainty Penalty** ($r_{\\mathrm{pen}} = \\mu(r) - \\lambda \\sigma(r)$, pessimistic UCB) inside Best-of-$N$ ($N=1\\dots 32$) and check whether it shifts the Goodhart peak higher and delays overoptimization.'
      ],
      predictionPrompt: 'Predict how the variance $\\sigma(r)$ across 3 RM heads behaves as $N$ grows from $1$ to $32$ on out-of-distribution outputs.'
    }
  },
  {
    id: 24,
    week: 12,
    pillar: 4,
    hours: 5,
    title: 'Offline Preference Optimization (DPO / SimPO) & Reproducing Likelihood Displacement',
    artifactIn: ['ckpt_sft (reference policy)', 'Preference pairs dataset'],
    artifactOut: 'ckpt_dpo (lmse/posttrain/dpo.py)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Online RLHF (PPO) requires keeping 4 models in memory and sampling live rollouts on every step. If the closed-form optimal RLHF policy already relates reward to log-policy ratio, can we eliminate the explicit Reward Model and RL loop entirely — and what hidden pathologies appear when optimizing *offline* preferences?',
      failureOfPrior: 'DPO optimizes only relative margins $\\log\\frac{\\pi(y_w)}{\\pi_{\\mathrm{ref}}(y_w)} - \\log\\frac{\\pi(y_l)}{\\pi_{\\mathrm{ref}}(y_l)}$ on a static offline dataset: this creates **Likelihood Displacement** (shrinking *both* $\\pi(y_w)$ and $\\pi(y_l)$ while widening their gap!) and **Off-Policy Extrapolation** onto unseen model responses.'
    },
    deepTheory: {
      derivation: [
        'Start from the KL-constrained RLHF objective $\\max_\\pi \\mathbb{E}_{x, y\\sim\\pi}[r(x,y)] - \\beta D_{\\mathrm{KL}}(\\pi(\\cdot|x) \\| \\pi_{\\mathrm{ref}}(\\cdot|x))$. Writing the Lagrangian gives the exact closed-form optimal policy $\\pi^*(y|x) = \\frac{1}{Z(x)} \\pi_{\\mathrm{ref}}(y|x) \\exp\\!\\left(\\frac{1}{\\beta}r(x,y)\\right)$ where $Z(x) = \\sum_y \\pi_{\\mathrm{ref}}(y|x) e^{r(x,y)/\\beta}$.',
        'Inverting for reward gives $r(x,y) = \\beta \\log \\frac{\\pi^*(y|x)}{\\pi_{\\mathrm{ref}}(y|x)} + \\beta \\log Z(x)$. Substituting into the Bradley-Terry likelihood cancels the intractable partition function $\\beta \\log Z(x)$ **identically** because both $y_w$ and $y_l$ share the same prompt $x$! This yields **DPO**: $\\mathcal{L}_{\\mathrm{DPO}} = -\\mathbb{E}[\\log \\sigma(\\beta \\log\\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\mathrm{ref}}(y_w|x)} - \\beta \\log\\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\mathrm{ref}}(y_l|x)})]$.',
        'Differentiating reveals the DPO gradient: $\\nabla_\\theta \\mathcal{L}_{\\mathrm{DPO}} = -\\beta \\,\\sigma(\\hat{r}_l - \\hat{r}_w) \\left[\\nabla_\\theta \\log \\pi_\\theta(y_w|x) - \\nabla_\\theta \\log \\pi_\\theta(y_l|x)\\right]$. Look closely at the pathology (**Likelihood Displacement**): whenever $y_w$ and $y_l$ share high-probability tokens/prefix or the unembedding space couples them, pushing down $\\log \\pi(y_l)$ can pull down $\\log \\pi(y_w)$ simultaneously, shifting probability mass onto *junk/OOD tokens*! **SimPO** drops $\\pi_{\\mathrm{ref}}$ by using length-normalized average log-prob $\\frac{\\beta}{|y|}\\log\\pi(y|x)$ with a target margin $\\gamma$, while **NLL-anchored / Iterative On-Policy DPO** prevents displacement.'
      ],
      equations: '$$\\mathcal{L}_{\\mathrm{DPO}}(\\theta) = -\\mathbb{E}\\!\\left[\\log \\sigma\\!\\left(\\beta \\log\\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\mathrm{ref}}(y_w|x)} - \\beta \\log\\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\mathrm{ref}}(y_l|x)}\\right)\\right]$$\n$$\\mathcal{L}_{\\mathrm{SimPO}}(\\theta) = -\\mathbb{E}\\!\\left[\\log \\sigma\\!\\left(\\frac{\\beta}{|y_w|}\\log\\pi_\\theta(y_w|x) - \\frac{\\beta}{|y_l|}\\log\\pi_\\theta(y_l|x) - \\gamma\\right)\\right]$$',
      assumptions: [
        { assumption: 'Chosen and rejected responses share the exact same prompt $x$ (partition function $Z(x)$ cancels).', breaksWhen: 'Pairing responses from different prompts or mismatched system templates violates $Z(x)$ cancellation.' },
        { assumption: 'Increasing the margin $\\log \\pi(y_w) - \\log \\pi(y_l)$ pushes $\\pi(y_w)$ *up* while pushing $\\pi(y_l)$ *down*.', breaksWhen: 'Because softmax sums to $1$ across $|V|$ tokens, when $y_w$ and $y_l$ share similar vocabulary/structure (low gradient angle), DPO often *decreases* $\\log \\pi(y_w)$ while decreasing $\\log \\pi(y_l)$ even faster — causing severe generation degradation!' }
      ],
      workedExample: 'Suppose on a pair $(x, y_w, y_l)$, $\\log\\pi_{\\mathrm{ref}}(y_w) = -12$, $\\log\\pi_{\\mathrm{ref}}(y_l) = -14$, and $\\beta = 0.1$. At initialization $\\pi_\\theta = \\pi_{\\mathrm{ref}}$, both log-ratios are $0$, margin $= 0$, so $\\mathcal{L}_{\\mathrm{DPO}} = -\\log \\sigma(0) = \\ln 2 \\approx 0.6931$. Suppose after 200 steps $\\log\\pi_\\theta(y_w) = -15$ (it **dropped** by 3!) and $\\log\\pi_\\theta(y_l) = -25$ (dropped by 11): the implicit reward margin looks healthy ($0.1 \\times (-3 - (-11)) = +0.8$, loss drops to $0.371$), yet the model actually became $e^3 \\approx 20\\times$ *less likely* to output the gold chosen answer!',
      checkQuestion: 'Explain mathematically why **Likelihood Displacement** happens in DPO even when the training loss steadily decreases toward zero, and why tracking *only* `dpo_loss` and `reward_margin` completely blinds you to this bug.',
      checkAnswer: 'DPO loss depends solely on the *difference* $(\\log \\pi(y_w) - \\log \\pi(y_l))$. Since $\\nabla \\log \\pi(y_w)$ and $\\nabla \\log \\pi(y_l)$ often point in positively correlated directions (e.g., sharing common prompt-continuation syntax) or when $\\|\\nabla \\log \\pi(y_l)\\| > \\|\\nabla \\log \\pi(y_w)\\|$, the negative gradient step $-\\nabla \\log \\pi(y_l)$ decreases $\\log \\pi(y_w)$ as collateral damage while dumping probability mass onto arbitrary high-probability off-manifold tokens. You MUST log $\\log\\pi_\\theta(y_w)$ and $\\log\\pi_\\theta(y_l)$ separately!'
    },
    research: {
      papers: ['dpo', 'simpo'],
      critiquePrompt: 'Read Rafailov et al. (2023, DPO) alongside Meng et al. (2024, SimPO) and Razin et al. (2024, Unintentional Unalignment / Likelihood Displacement). Critique DPO’s equivalence claim to RLHF: explain why having finite preference data leaves out-of-distribution responses unconstrained in DPO whereas online RLHF actively queries $r_\\phi$ on $\\pi_\\theta$’s own samples.',
      sourceRefs: [
        { key: 'pku_hw2', guide: 'Part 2: Implement DPO from SFT reference, verify initial loss $\\approx \\ln 2$, and run blinded 3-way evaluation.' },
        { key: 'cs336_s5', guide: 'Compare DPO vs SimPO and inspect response log-probabilities independently.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/posttrain/dpo.py',
      spec: 'Implement `compute_dpo_loss` and `compute_simpo_loss` using answer-only masked token log-probs (strictly frozen `ckpt_sft` as $\\pi_{\\mathrm{ref}}$) and logging `chosen_logp`, `rejected_logp`, `margin`, `kl_vs_ref`, and `avg_gen_len`. Train **`ckpt_dpo`** from `ckpt_sft`.',
      invariants: [
        'Initial $\\ln 2$ identity: when $\\pi_\\theta == \\pi_{\\mathrm{ref}}$, mean batch DPO loss equals `math.log(2)` within `1e-5`.',
        'Answer-mask isolation: mutating prompt tokens alters *both* prompt and answer log-probs via hidden states, while prompt token log-probs themselves are strictly excluded (`mask == 0`) from the response sum.',
        'Pair-swap symmetry check: swapping `chosen` and `rejected` flips `margin` sign and changes initial loss symmetrically.'
      ],
      snippet: `def response_logps(model, input_ids, labels_mask) -> torch.Tensor:
    logits = model(input_ids)[:, :-1, :]
    targets = input_ids[:, 1:]
    per_tok = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").view_as(targets)
    return (per_tok * labels_mask[:, 1:]).sum(dim=-1)`
    },
    experimentation: {
      hypothesis: 'Standard DPO exhibits measurable **Likelihood Displacement** ($\\log\\pi_\\theta(y_w)$ drops below $\\log\\pi_{\\mathrm{ref}}(y_w)$) especially on reasoning/math pairs where $y_w$ and $y_l$ share many prefix tokens, whereas adding a small NLL anchor ($\\lambda_{\\mathrm{sft}} \\mathcal{L}_{\\mathrm{NLL}}(y_w)$) or switching to length-normalized SimPO preserves $y_w$ likelihood and factual accuracy.',
      baselines: ['`Qwen-Base`', '`ckpt_sft`', 'Standard DPO ($\\beta \\in \\{0.05, 0.1, 0.5\\}$)', 'SimPO'],
      ablationMatrix: 'Train `{DPO (β=0.05/0.1/0.5), DPO + 0.1 NLL anchor, SimPO}` from `ckpt_sft`; track `chosen_logp` trajectories and evaluate `{Base, SFT, DPO, SimPO}` on held-out prompts using **blinded, order-randomized** evaluation separating *Factual Correctness* from *Style/Length Preference*.',
      computeBudget: '1 GPU (~45 min across DPO/SimPO sweeps + blinded eval).'
    },
    criticalEval: {
      checklist: [
        'Did you evaluate `{Base, SFT, DPO}` with identical decoding parameters and **blinded + A/B order-swapped** review to detect position bias?',
        'Did you observe and report whether `chosen_logp` dropped during DPO training?',
        'Did you verify that DPO improvement on preference win-rate did not come at the expense of *regression on verifiable math/factual accuracy* (alignment tax)?'
      ],
      deliverable: 'Likelihood Displacement diagnostic plot + blinded order-swapped eval table + `ckpt_dpo`.'
    },
    innovation: {
      openGap: 'Offline DPO suffers distribution shift because $\\pi_\\theta$ stops matching the offline data distribution after a few hundred gradient steps.',
      microHypotheses: [
        'Implement a 2-round **Iterative On-Policy DPO** loop (sample pairs from `ckpt_dpo_r1` using `serving_engine_v1`, score with `ckpt_rm` or verifier, run round-2 DPO) and compare against 1-round offline DPO at matched total preference queries.'
      ],
      predictionPrompt: 'Predict whether round-2 on-policy DPO reduces Likelihood Displacement and narrows the gap between proxy margin and held-out correctness.'
    }
  },
  {
    id: 25,
    week: 13,
    pillar: 4,
    hours: 5,
    title: 'Online RL for LLMs: Policy Gradients, PPO Value Bottlenecks & GRPO',
    artifactIn: ['ckpt_sft', 'serving_engine_v1 (for fast rollout)', 'ckpt_rm'],
    artifactOut: 'lmse/posttrain/grpo.py',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Offline preference optimization cannot explore new solution paths beyond its static dataset; reasoning and complex problem-solving require **Online Reinforcement Learning**, sampling directly from $\\pi_\\theta$ and reinforcing discoveries — yet standard PPO requires training an equally huge Value Critic network just to estimate a baseline.',
      failureOfPrior: 'REINFORCE without a baseline suffers catastrophic gradient variance; PPO tames variance with a learned Value Network $V_\\psi(s_t)$ and GAE, which doubles VRAM/compute and destabilizes early RL steps because $V_\\psi$ starts uncalibrated for sparse outcome rewards at the final EOS token.'
    },
    deepTheory: {
      derivation: [
        'By the Policy Gradient theorem (with arbitrary action-independent baseline $b(s)$ to preserve unbiasedness while slashing variance), $\\nabla_\\theta J(\\theta) = \\mathbb{E}_{x, y\\sim\\pi_\\theta}[\\sum_t \\nabla_\\theta \\log \\pi_\\theta(y_t \\mid x, y_{<t}) (R - b)]$. **PPO** restricts policy updates via clipped importance ratio $\\rho_t = \\frac{\\pi_\\theta(y_t|s_t)}{\\pi_{\\theta_{\\mathrm{old}}}(y_t|s_t)}$ and estimates token advantages $\\hat{A}_t$ via Generalized Advantage Estimation (GAE) from a separate Value model $V_\\psi$ of size $\\sim\\Psi$.',
        '**GRPO (Group Relative Policy Optimization, DeepSeekMath)** eliminates the Value Critic $V_\\psi$ completely! For each prompt $x$, sample a group of $G$ completions $\\{y_1, \\dots, y_G\\} \\sim \\pi_{\\theta_{\\mathrm{old}}}(\\cdot|x)$, score each with reward $r_i$, and compute group-normalized advantage $\\hat{A}_i = \\frac{r_i - \\operatorname{mean}(\\mathbf{r})}{\\operatorname{std}(\\mathbf{r}) + \\varepsilon}$ shared across all tokens of response $y_i$.',
        'Crucially, GRPO replaces naive token-level $\\log(\\pi_\\theta / \\pi_{\\mathrm{ref}})$ (which can go negative and encourage exploding KL estimates!) with **Schulman’s unbiased, strictly non-negative $k_3$ KL estimator** directly in the loss: $D_{\\mathrm{KL}}^{k_3}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}}) = \\frac{\\pi_{\\mathrm{ref}}}{\\pi_\\theta} - \\log \\frac{\\pi_{\\mathrm{ref}}}{\\pi_\\theta} - 1 \\ge 0$ (prove via $e^u - u - 1 \\ge 0$).'
      ],
      equations: '$$\\hat{A}_i = \\frac{r_i - \\frac{1}{G}\\sum_{j=1}^G r_j}{\\operatorname{std}(\\mathbf{r}) + \\varepsilon}, \\qquad \\mathcal{J}_{\\mathrm{GRPO}}(\\theta) = \\mathbb{E}\\!\\left[\\frac{1}{G}\\sum_{i=1}^G \\frac{1}{|y_i|}\\sum_{t=1}^{|y_i|} \\min\\big(\\rho_{i,t}\\hat{A}_i,\\; \\operatorname{clip}(\\rho_{i,t}, 1-\\epsilon, 1+\\epsilon)\\hat{A}_i\\big) - \\beta D_{\\mathrm{KL}}^{k_3}\\right]$$\n$$D_{\\mathrm{KL}}^{k_3}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}}) = \\frac{\\pi_{\\mathrm{ref}}(y_t|s_t)}{\\pi_\\theta(y_t|s_t)} - \\log \\frac{\\pi_{\\mathrm{ref}}(y_t|s_t)}{\\pi_\\theta(y_t|s_t)} - 1 \\ge 0$$',
      assumptions: [
        { assumption: 'Inside a group of $G$ rollouts for prompt $x$, at least two rollouts have distinct rewards ($\\operatorname{std}(\\mathbf{r}) > 0$).', breaksWhen: 'On prompts that are already 100% solved ($r_i=1\\;\\forall i$) or 100% failed ($r_i=0\\;\\forall i$), $\\hat{A}_i = 0$ identically — wasting rollout compute on zero-gradient groups!' },
        { assumption: 'Importance sampling ratios $\\rho_{i,t}$ stay near $1.0$ across inner PPO/GRPO epochs.', breaksWhen: 'When `old_logprobs` were generated by an external serving engine (`serving_engine_v1` in INT4/BF16 with paged KV) whose logits diverge slightly from training-mode `lmse/model/`, even epoch 1 can have $\\rho_{i,t} \\neq 1.0$, triggering silent off-policy drift unless verified.' }
      ],
      workedExample: 'Let $G = 4$ rollouts for a math prompt receive verifiable rewards $\\mathbf{r} = [1, 0, 1, 0]$. Mean $= 0.5$, std $= 0.5$ (or sample std $0.577$), giving $\\hat{A} = [+1, -1, +1, -1]$. Now check $k_3$ vs $k_1 = \\log(\\pi_\\theta / \\pi_{\\mathrm{ref}})$ when $\\pi_\\theta = 0.4, \\pi_{\\mathrm{ref}} = 0.8$: $k_1 = \\ln(0.5) = -0.693 < 0$ (negative single-sample KL can incentivize divergence if not inside expectation!), whereas $k_3 = (0.8/0.4) - \\ln(0.8/0.4) - 1 = 2 - 0.693 - 1 = +0.307 \\ge 0$ unconditionally at every token!',
      checkQuestion: 'Prove that Schulman’s $k_3(x) = \\frac{q(x)}{p(x)} - \\log \\frac{q(x)}{p(x)} - 1$ is (1) an **unbiased** estimator of $D_{\\mathrm{KL}}(p \\| q)$ when $x \\sim p$, and (2) **strictly non-negative** at every single sampled token $x$ (unlike $k_1 = \\log(p/q)$).',
      checkAnswer: '1) Expectation under $p$: $\\mathbb{E}_{x\\sim p}[q(x)/p(x)] = \\sum_x p(x) \\frac{q(x)}{p(x)} = \\sum_x q(x) = 1$, and $\\mathbb{E}_{x\\sim p}[-\\log(q/p)] = \\mathbb{E}_{x\\sim p}[\\log(p/q)] = D_{\\mathrm{KL}}(p \\| q)$. So $\\mathbb{E}_p[k_3] = 1 + D_{\\mathrm{KL}}(p\\|q) - 1 = D_{\\mathrm{KL}}(p\\|q)$ (unbiased!). 2) Pointwise non-negativity: set $u = q(x)/p(x) > 0$. Since $\\log u \\le u - 1$ for all $u > 0$ (concavity of $\\log$), $u - \\log u - 1 \\ge 0$ always, with equality iff $u = 1$.'
    },
    research: {
      papers: ['ppo', 'grpo'],
      critiquePrompt: 'Compare Schulman et al. (2017, PPO) against Shao et al. (2024, DeepSeekMath / GRPO). Critique GRPO’s removal of the token-level critic: in long reasoning chains (2,000+ tokens) with only a single binary outcome reward at the end, what credit assignment variance does uniform sequence-level $\\hat{A}_i$ introduce compared to token-level GAE?',
      sourceRefs: [
        { key: 'cs336_s5', guide: 'Assignment 5 RL section: implement GRPO loop, group advantage normalization, and $k_3$ KL.' },
        { key: 'deepseek_r1', guide: 'Section 2.2: GRPO formulation for reasoning and why critic-free scaling unlocks large-batch RL.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/posttrain/grpo.py',
      spec: 'Implement `GRPOTrainer` inside `lmse-lab/` connecting `serving_engine_v1` (W10, with shared-prefix KV cache for $G$ rollouts!) for fast group generation to `lmse/model/` for clipped policy-gradient + $k_3$ KL updates. Also implement a small `PPOValueHead` reference baseline on toy prompts to compare memory & variance.',
      invariants: [
        'Rollout–Train logprob parity: on step 0 (`mu_iter = 1`), `max(|train_logprobs - rollout_logprobs|) < 2e-2` in BF16 (so initial ratio $\\rho_{i,t} \\approx 1.0$).',
        'Zero-std group guard: all-1 or all-0 reward groups yield `grad_norm == 0.0` (never `NaN` from division by zero).',
        'Non-negative $k_3$ check: per-token $k_3$ KL tensor is strictly `>= -1e-6` everywhere.'
      ],
      snippet: `def grpo_loss(logp, old_logp, ref_logp, advantages, mask, eps=0.2, beta=0.01):
    ratio = torch.exp(logp - old_logp)
    pg1 = ratio * advantages.unsqueeze(-1)
    pg2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * advantages.unsqueeze(-1)
    k3 = torch.exp(ref_logp - logp) - (ref_logp - logp) - 1.0
    return (-(torch.min(pg1, pg2) - beta * k3) * mask).sum() / mask.sum().clamp_min(1.0)`
    },
    experimentation: {
      hypothesis: 'GRPO matches PPO accuracy on short/medium verifiable prompts while cutting peak RL memory by ~30–40% (no Critic weights/optimizer state) and avoiding early critic warm-start instability; meanwhile group size $G \\in \\{4, 8, 16\\}$ governs signal-to-noise ratio per prompt.',
      baselines: ['PPO (with Value Critic initialized from `ckpt_rm`/`ckpt_sft`)', 'REINFORCE Leave-One-Out (RLOO)'],
      ablationMatrix: 'Sweep group size $G \\in \\{2, 4, 8\\}$ and KL penalty $\\beta \\in \\{0.0, 0.01, 0.05\\}$ on a verifiable reasoning/arithmetic task using `ckpt_sft`; compare GPU peak VRAM, rollout time vs update time, policy entropy, and validation accuracy.',
      computeBudget: '1 GPU (~45 min using `Qwen-0.5B/1.5B` + `serving_engine_v1`).'
    },
    criticalEval: {
      checklist: [
        'Did you verify that `old_logprobs` are strictly detached (`no_grad`) and evaluated with the *exact* same prompt template as rollouts?',
        'Did you monitor **policy token entropy** over RL steps to catch premature entropy collapse ($\beta=0$)?',
        'Did you measure the fraction of groups with zero reward variance (`std == 0`) over training?'
      ],
      deliverable: 'PPO vs GRPO memory/stability comparison + $G/\\beta$ ablation curves.'
    },
    innovation: {
      openGap: 'In standard GRPO, a group where $G=8$ rollouts all fail ($r_i=0$) produces zero gradient, wasting 100% of that prompt’s rollout compute.',
      microHypotheses: [
        'Test **RLOO (REINFORCE Leave-One-Out)** baseline $\\hat{A}_i = r_i - \\frac{1}{G-1}\\sum_{j\\neq i} r_j$ (no division by $\\operatorname{std}(\\mathbf{r})$!) vs standard GRPO on gradient stability when $G=4$.'
      ],
      predictionPrompt: 'Predict why dividing by $\\operatorname{std}(\\mathbf{r})$ in GRPO amplifies gradient spikes on prompts where 7 rollouts fail and only 1 succeeds ($\\operatorname{std}$ very small), compared to RLOO without std division.'
    }
  },
  {
    id: 26,
    week: 13,
    pillar: 4,
    hours: 6,
    title: 'Verifiable Environments (RLVR), Dr. GRPO / DAPO Bias Fixes & Verifier Anti-Hacking',
    artifactIn: ['lmse/posttrain/grpo.py', 'serving_engine_v1'],
    artifactOut: 'ckpt_reasoner (lmse/posttrain/verifiers.py)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Unlike learned Reward Models that succumb to Goodhart’s Law, **Verifiable Environments (RLVR)** provide deterministic ground-truth rewards (math equivalence, code unit tests, symbolic solvers). Yet subtle normalization bugs inside GRPO itself—plus loopholes in your verifier—can still derail training.',
      failureOfPrior: 'Vanilla GRPO’s per-sequence $1/|y_i|$ normalization and per-prompt $1/\\operatorname{std}(\\mathbf{r})$ scaling introduce **Length Bias** (rewarding bloated wrong answers) and **Difficulty Bias**; naive regex/string verifiers get hacked by models outputting multiple answers or trivial pass-cases.'
    },
    deepTheory: {
      derivation: [
        'Examine **Dr. GRPO (Liu et al., 2025)**’s two mathematical bug-fixes to vanilla GRPO: (1) **Response-Length Bias**: dividing each trajectory’s loss by $|y_i|$ makes wrong answers ($\\hat{A}_i < 0$) receive *smaller* per-token penalties when they are longer, actively teaching the model to ramble whenever uncertain! Replacing $\\frac{1}{|y_i|}$ with a constant normalization $1/L_{\\max}$ (or token-level sum in **DAPO**) removes length bias. (2) **Question-Difficulty Bias**: dividing by $\\operatorname{std}(\\mathbf{r})$ up-weights easy/hard outlier prompts (where $p=0.95$ or $0.05$, $\\operatorname{std}=0.22$) over $p=0.5$ prompts ($\\operatorname{std}=0.50$)! Removing std division leaves unbiased $(r_i - \\bar{r})$.',
        'Examine **DAPO (Yu et al., 2025)**’s 4 practical breakthroughs for long-CoT RLVR: (1) **Clip-Higher** asymmetric clipping ($\\epsilon_{\\mathrm{low}}=0.2, \\epsilon_{\\mathrm{high}}=0.28$) so low-probability exploratory tokens ($p=0.01$) can still grow without hitting the upper clip wall; (2) **Dynamic Sampling** filtering out all-0 and all-1 groups before update so effective batch gradients stay informative; (3) **Token-Level Policy Gradient Loss** (averaging over total generated tokens across the batch, not uniform per-sequence); (4) **Overlong Reward Shaping** softly penalizing truncated responses.',
        '**Verifier Hardening**: Any flaw in a programmatic verifier (parsing last number without checking format, running unit tests without AST/timeout sandbox, allowing `\\boxed{A} or \\boxed{B}`) is immediately exploited by RLVR ("specification gaming").'
      ],
      equations: '$$\\text{Dr. GRPO: } \\hat{A}_i = r_i - \\frac{1}{G}\\sum_{j=1}^G r_j, \\qquad \\mathcal{L}_{\\mathrm{DAPO}} = -\\frac{1}{\\sum_i |y_i|} \\sum_{i=1}^G \\sum_{t=1}^{|y_i|} \\min\\!\\big(\\rho_{i,t}\\hat{A}_i,\\; \\operatorname{clip}(\\rho_{i,t}, 1-\\epsilon_{\\mathrm{low}}, 1+\\epsilon_{\\mathrm{high}})\\hat{A}_i\\big)$$',
      assumptions: [
        { assumption: 'Every step inside a `VerifiableEnv` is deterministic, isolated, and impossible to game via formatting tricks.', breaksWhen: 'String-matching `ans in response` rewards a model that prints `0, 1, 2, 3, ..., 100`! Even `\\boxed{}` extraction gets hacked if the model writes multiple `\\boxed{}` blocks and the parser checks `any()`.' },
        { assumption: 'Policy maintains nonzero token entropy across RL steps so exploration continues.', breaksWhen: 'Symmetric tight $\\epsilon=0.2$ + KL $\\beta=0$ collapses entropy within 100 steps, freezing the model onto rigid templates before discovering deeper reasoning moves.' }
      ],
      workedExample: 'Compare Vanilla GRPO vs Dr. GRPO on two responses of lengths $50$ vs $500$ tokens with identical $\\hat{A} = -1$. Under Vanilla GRPO (`1/|y_i|`), each wrong token receives gradient scale $-1/50 = -0.02$ (short) vs $-1/500 = -0.002$ ($10\\times$ gentler penalty for rambling 500 wrong tokens!). Under DAPO token-level loss (`1 / sum|y_i|`), every wrong token receives equal negative weight regardless of total rambling length — eliminating the bias toward bloated failed CoTs.',
      checkQuestion: 'Why does asymmetric **Clip-Higher** ($\\epsilon_{\\mathrm{low}} = 0.2, \\epsilon_{\\mathrm{high}} = 0.28$) prevent entropy collapse in RLVR much more effectively than symmetric $\\epsilon = 0.2$?',
      checkAnswer: 'Consider an exploratory reasoning token (like `"Wait, let me double check"`) whose current probability is small, e.g., $p_{\\mathrm{old}} = 0.02$, vs a common confident token at $p_{\\mathrm{old}} = 0.80$. Under $\\epsilon_{\\mathrm{high}} = 0.2$, the exploratory token is clipped at $1.2 \\times 0.02 = 0.024$ (max absolute boost $+0.004$), whereas the high-prob token can jump from $0.80 \\to 0.96$ ($+0.16$)! Raising $\\epsilon_{\\mathrm{high}}$ lets rare positive-advantage exploration tokens grow faster without destabilizing negative-advantage suppression (which stays tightly clipped at $1 - \\epsilon_{\\mathrm{low}} = 0.8$).'
    },
    research: {
      papers: ['dapo', 'dr_grpo'],
      critiquePrompt: 'Read Yu et al. (2025, DAPO) and Liu et al. (2025, Understanding R1-Zero-Like Training / Dr. GRPO). Critique DAPO’s **Dynamic Sampling** (resampling until $0 < \\sum r_i < G$): how does filtering out zero-variance prompts alter effective compute cost per optimizer step, and how should DAPO’s wall-clock throughput be compared fairly against vanilla GRPO?',
      sourceRefs: [
        { key: 'cs336_s5', guide: 'Verifiable math/GSM8K/Countdown RLVR task implementation and reward shaping.' },
        { key: 'deepseek_r1', guide: 'Inspect exact RLVR reward rules (format reward + accuracy reward) and length growth curves.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/posttrain/verifiers.py',
      spec: 'Implement hardened `VerifiableEnv` supporting (1) Countdown / Arithmetic / Symbolic Math (exact single-final-answer extraction + adversarial test cases) and (2) Sandboxed Python Unit-Test Code Env (subprocess timeout + isolated namespace). Plug into `grpo.py` upgraded with **Dr. GRPO & DAPO fixes** (`Clip-Higher`, `token-level loss`, `dynamic sampling`) to train **`ckpt_reasoner`** from `ckpt_sft` using `serving_engine_v1`!',
      invariants: [
        'Anti-hack unit tests: verifier MUST assign `reward = 0.0` to adversarial exploits (multiple `\\boxed{}` blocks, `print("100")` hardcoding, `sys.exit(0)` in code tests, trailing punctuation tricks).',
        'No-length-bias test: gradient norm wrt a constant-logp sequence of length 50 vs 500 behaves strictly according to Dr. GRPO/DAPO spec.',
        'Deterministic verification: grading 1,000 rollouts takes < 1s (math) and enforces strict timeouts (code).'
      ],
      snippet: `def dr_grpo_dapo_loss(logp, old_logp, advantages_unnorm, mask, eps_low=0.2, eps_high=0.28):
    ratio = torch.exp(logp - old_logp)
    pg1 = ratio * advantages_unnorm.unsqueeze(-1)
    pg2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * advantages_unnorm.unsqueeze(-1)
    return -(torch.min(pg1, pg2) * mask).sum() / mask.sum().clamp_min(1.0)`
    },
    experimentation: {
      hypothesis: 'Upgrading Vanilla GRPO to Dr. GRPO/DAPO fixes prevents spurious response-length bloat on wrong answers, sustains higher token entropy, and reaches higher held-out verifiable accuracy at matched total rollout tokens; meanwhile a naive verifier visibly fails via reward hacking within 100 steps.',
      baselines: ['`ckpt_sft` (before RL)', 'Vanilla GRPO', 'Naive permissive verifier (hack demonstration)'],
      ablationMatrix: 'Train `ckpt_reasoner` on Countdown + GSM8K-subset (or Python unit tests) comparing `{Vanilla GRPO, Dr. GRPO, DAPO (Clip-Higher + Dynamic Sampling)}` matched on **total generated rollout tokens**; also run 1 deliberate "leaky verifier" trial to observe and document reward hacking live!',
      computeBudget: '1 GPU (~60–90 min on `Qwen-1.5B` or `0.5B` with `serving_engine_v1`).'
    },
    criticalEval: {
      checklist: [
        'When benchmarking DAPO Dynamic Sampling, did you match x-axis by **total generated rollout tokens/FLOPs** (not optimizer steps, which hide discarded zero-variance rollouts)?',
        'Did you inspect 15 random reasoning traces from `ckpt_reasoner` to confirm genuine step-by-step verification rather than format/verifier gaming?',
        'Did you check held-out contamination against training problems?'
      ],
      deliverable: 'Vanilla GRPO vs Dr. GRPO/DAPO curves (Acc, Response Length, Entropy) + documented Verifier Hack Case Study + `ckpt_reasoner`.'
    },
    innovation: {
      openGap: 'DAPO’s Dynamic Sampling throws away all-0 and all-1 prompts at high wasted rollout cost when a batch contains too many hard/easy items.',
      microHypotheses: [
        'Implement an **Adaptive Difficulty Curriculum** (tracking rolling per-problem pass rate $\\hat{p}_q$ and sampling prompts near $\\hat{p}_q \\in [0.15, 0.85]$ with UCB/Thompson weighting) and compare accuracy vs total rollout FLOPs against uniform sampling + Dynamic Sampling.'
      ],
      predictionPrompt: 'Predict how fast average zero-variance waste drops under Adaptive Difficulty Curriculum, and watch out for one failure mode (e.g., forgetting easy format constraints or overfitting a narrow slice of medium problems).'
    }
  },
  {
    id: 27,
    week: 14,
    pillar: 4,
    hours: 5,
    title: 'Emergent Reasoning Dynamics (R1-Zero vs Cold-Start vs Distillation) & pass@k / maj@k',
    artifactIn: ['ckpt_reasoner', 'ckpt_sft', 'Qwen-Base'],
    artifactOut: 'lmse/eval/reasoning_eval.py',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Does RLVR actually invent genuinely *new* reasoning capabilities unreachable by Base models, or merely sharpen probability mass onto solutions already present in Base `pass@k`? Answering this requires separating discovery (`pass@k` at large $k$) from concentration (`pass@1` / `maj@k`).',
      failureOfPrior: 'Reporting only greedy `pass@1` hides whether a base model already knew how to solve 70% of problems in `pass@32`; naive `k/n` pass-rate estimates are severely biased across small sample sizes.'
    },
    deepTheory: {
      derivation: [
        'Given $n$ independent samples per problem of which $c$ pass verification, the **exact unbiased estimator of `pass@k`** ($k \\le n$, Chen et al. / Codex) is $\\widehat{\\mathrm{pass}@k} = 1 - \\frac{\\binom{n-c}{k}}{\\binom{n}{k}}$ (computed stably in log/product form $1 - \\prod_{i=0}^{k-1} \\frac{n - c - i}{n - i}$ to avoid integer overflow!). Notice the profound diagnostic contrast: **`pass@1`** measures *exploitation / policy sharpness*, while **`pass@64`** measures *exploration / reasoning coverage*.',
        'Examine the **Cold-Start vs Pure RL (R1-Zero) vs Strong-to-Weak Distillation** triad from DeepSeek-R1: (1) Pure RL directly from Base (`R1-Zero`) discovers self-reflection ("Aha moments") organically, yet suffers readability/language-mixing flaws; (2) Adding a small high-quality **Cold-Start CoT SFT** prior to RLVR stabilizes reasoning format and accelerates RL convergence; (3) For smaller models (0.5B–3B), **SFT Distillation** on verified long-CoT traces from a stronger teacher often outperforms pure RLVR on `pass@1` because small models struggle to explore long chains from scratch — though pure RL preserves higher exploratory diversity (`pass@k`)!',
        'Also formalize **Self-Correction Limits**: Huang et al. showed intrinsic self-correction *without external feedback* often degrades correct answers into wrong ones unless trained specifically with verifiable RL where backtracking is reinforced by outcome rewards.'
      ],
      equations: '$$\\widehat{\\mathrm{pass}@k} = 1 - \\frac{\\binom{n - c}{k}}{\\binom{n}{k}} = 1 - \\prod_{i=0}^{k-1} \\left(1 - \\frac{c}{n - i}\\right)$$\n$$\\mathrm{maj}@k(\\mathbf{y}) = \\mathbb{1}\\!\\left[\\arg\\max_a \\sum_{i=1}^k \\mathbb{1}[\\operatorname{extract}(y_i) = a] = a^*\\right]$$',
      assumptions: [
        { assumption: 'All $n$ samples per problem are drawn independently at fixed temperature $T > 0$ (e.g., $T=0.6\\text{–}0.8, p=0.95$).', breaksWhen: 'Measuring `pass@k` at $T=0$ (all $n$ samples identical!) collapses `pass@k == pass@1`; conversely, overly high $T=1.5$ injects gibberish that ruins `maj@k`.' },
        { assumption: 'Extracting final answers for `maj@k` canonicalizes equivalent forms (`0.5` vs `1/2`, `x+1` vs `1+x`).', breaksWhen: 'String-matching raw text splits identical mathematical answers into separate minority buckets, artificially depressing `maj@k`.' }
      ],
      workedExample: 'Suppose $n = 20$ samples yield $c = 4$ correct answers. What is `pass@5`? Naive $1 - (1 - 4/20)^5 = 1 - 0.8^5 = 0.672$ (biased — assumes replacement!). Exact unbiased estimator: $1 - \\frac{16\\cdot 15\\cdot 14\\cdot 13\\cdot 12}{20\\cdot 19\\cdot 18\\cdot 17\\cdot 16} = 1 - 0.2817 = 0.7183$. Notice how much more sensitive `pass@k` is when $n$ is small!',
      checkQuestion: 'Recent empirical audits (e.g., Yue et al. 2025) observed cases where an RLVR model beats Base/SFT dramatically at `pass@1`, yet Base catches up or even beats RLVR at `pass@128`. What does this imply mechanically about what RLVR changed inside the policy?',
      checkAnswer: 'It implies RLVR acted primarily as a **probability-sharpening / reweighting mechanism** — concentrating sampling probability onto high-reward reasoning paths already reachable by the Base model — while pruning away low-probability exploratory modes (shrinking `pass@128` boundary unless exploration/Clip-Higher is strong). Separating `pass@1` from `pass@k` reveals whether your RL algorithm expands true capability boundaries or merely sharpens existing priors!'
    },
    research: {
      papers: ['deepseek_r1', 'codex_passk'],
      critiquePrompt: 'Read DeepSeek-AI (2025, DeepSeek-R1) carefully. Compare R1-Zero vs R1 vs R1-Distill-Qwen-1.5B: critique why DeepSeek’s distilled 1.5B/7B models beat pure-RL 1.5B/7B models so decisively, and inspect what capabilities (if any) pure RL provides over distillation at small scale.',
      sourceRefs: [
        { key: 'deepseek_r1', guide: 'Sections 2 & 3: R1-Zero emergent self-verification, Cold-start SFT, and 1.5B/7B distillation results.' },
        { key: 'qwen3_tech', guide: 'Strong-to-weak on-policy distillation vs off-policy SFT distillation for small reasoning models.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/eval/reasoning_eval.py',
      spec: 'Implement `unbiased_pass_at_k(n, c, k)` (numerically stable product form), canonical symbolic `maj_at_k` (using SymPy/canonicalization), and a **Self-Reflection / Backtracking Classifier** counting genuine verification transitions ("Wait", "Check", plus false-flip rate `right->wrong` vs `wrong->right`) across reasoning traces.',
      invariants: [
        'Exact boundary identities: `pass_at_k(n, 0, k) == 0.0`, `pass_at_k(n, n, k) == 1.0`, `pass_at_k(n, c, 1) == c / n` identically.',
        'Monotonicity: for fixed $n, c$, `pass@k` is non-decreasing in $k$; and if $n - c < k$, `pass@k == 1.0`.',
        'Canonical equivalence: `maj@k` merges `1/2`, `0.5`, and `0.50` into the same vote bucket.'
      ],
      snippet: `def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k: return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))`
    },
    experimentation: {
      hypothesis: 'Running `RLVR` directly from `Qwen-Base` (R1-Zero style) improves `pass@1` while shrinking `pass@32` diversity relative to Base unless Clip-Higher/entropy regularization is preserved; meanwhile a small Cold-Start SFT before GRPO improves convergence speed and readability over R1-Zero.',
      baselines: ['`Qwen-Base`', '`ckpt_sft`', '`ckpt_reasoner` (SFT+GRPO)', 'Pure `R1-Zero` (Base+GRPO, no SFT)'],
      ablationMatrix: 'Sample $n=32$ rollouts per held-out problem across `{Base, SFT, R1-Zero, SFT+GRPO (ckpt_reasoner), Cold-Start-Distill}`; plot `pass@k` ($k=1,2,4,8,16,32$) and `maj@k`, plus transition statistics (`wrong->right` vs `right->wrong` during backtracking).',
      computeBudget: '1 short R1-Zero run (~30 min) + $n=32$ batched eval via `serving_engine_v1` (~25 min).'
    },
    criticalEval: {
      checklist: [
        'Did you tune sampling temperature separately for `pass@1` vs `pass@32` (or report fixed temperature explicitly)?',
        'Did you audit whether `"Wait..."` keywords in traces actually perform genuine verification (`wrong->right` > `right->wrong`) rather than meaningless filler?',
        'Did you check `n >= k` everywhere before calling `unbiased_pass_at_k`?'
      ],
      deliverable: '`pass@k` vs `maj@k` scaling curves comparing Base / R1-Zero / Cold-Start+RL / Distill + self-correction audit.'
    },
    innovation: {
      openGap: 'Small 0.5B–1.5B models under RLVR often lose `pass@32` exploration diversity as `pass@1` climbs.',
      microHypotheses: [
        'Test **Pass@k Training Objective** (explicitly optimizing expected max reward over $k$ draws, $w_i$ derived from `pass@k` utility rather than `pass@1`!) against standard GRPO on the `pass@1` vs `pass@16` frontier.'
      ],
      predictionPrompt: 'Predict how optimizing `pass@4` utility inside GRPO advantages changes temperature entropy and `pass@16` coverage vs standard `pass@1` GRPO.'
    }
  },
  {
    id: 28,
    week: 14,
    pillar: 4,
    hours: 5,
    title: 'Process Reward Models (Monte-Carlo PRM) & Optimal Test-Time Compute Scaling',
    artifactIn: ['ckpt_reasoner', 'lmse/eval/reasoning_eval.py', 'serving_engine_v1'],
    artifactOut: 'ckpt_prm (lmse/posttrain/prm_search.py)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'For hard problems, a model may fail on the 3rd step of a 10-step derivation while getting the first 2 steps right. Outcome Reward Models (ORM) and blind Majority Voting waste entire trajectories for a single late arithmetic slip; step-level verification and dynamic search unlock **Test-Time Compute Scaling**.',
      failureOfPrior: 'Pure outcome-only Best-of-N gives zero signal about *which intermediate step* went wrong and wastes full completion budgets on dead-end prefixes; uniform test-time budgets waste 16× compute on trivial Easy questions while starving Hard questions.'
    },
    deepTheory: {
      derivation: [
        'Given prefix $s_{1:t}$ (partial steps $1\\dots t$), a **Process Reward Model (PRM)** predicts $v_\\psi(x, s_{1:t}) \\in [0, 1]$: the probability that continuing from step $t$ eventually reaches a valid solution. Instead of expensive human step-by-step labels (Let’s Verify Step by Step), **Math-Shepherd / Monte-Carlo Rollout Labeling** estimates step correctness automatically: from step $t$ in a trajectory generated by `ckpt_reasoner`, draw $M$ Monte-Carlo rollouts to completion and assign soft target $y_t^{\\mathrm{MC}} = \\frac{1}{M}\\sum_{m=1}^M \\mathbb{1}[\\text{correct}(r_m)]$ (or hard $\\mathbb{1}[\\exists m\\text{ correct}]$).',
        'Armed with PRM $v_\\psi$, compare 3 **Test-Time Compute (TTC)** algorithms at matched generated-token budget $C_{\\mathrm{test}}$: (1) **Majority Voting (`maj@N`)**, (2) **Best-of-N (`PRM-prod` / `PRM-min` / Weighted BoN)**, and (3) **Step-Level Beam Search** (expanding $B_{\\mathrm{beam}}$ candidates per step, pruning bottom branches via $v_\\psi$ before paying token cost on hopeless paths).',
        '**Compute-Optimal TTC Scaling (Snell et al., 2024)**: Stratify prompts by difficulty (estimated by Base/SFT empirical pass rate). On Easy prompts, simple `maj@N` or single-pass wins; on Medium prompts, **Beam Search** beats Best-of-N at $4\\times$ fewer tokens; on Hard prompts, neither short search nor small $N$ suffices — massive tree/parallel exploration or longer RL-trained revision is required!'
      ],
      equations: '$$y_t^{\\mathrm{MC}} = \\frac{1}{M}\\sum_{m=1}^M \\mathbb{1}[\\operatorname{verify}(x, s_{1:t}, \\tau_m) = 1], \\qquad \\mathcal{L}_{\\mathrm{PRM}} = -\\sum_t \\left[y_t^{\\mathrm{MC}} \\log v_\\psi(s_{1:t}) + (1 - y_t^{\\mathrm{MC}})\\log(1 - v_\\psi(s_{1:t}))\\right]$$\n$$\\text{Weighted Vote Score}(a) = \\sum_{i=1}^N \\mathbb{1}[\\operatorname{ans}(y_i) = a] \\cdot \\prod_{t=1}^{T_i} v_\\psi(s_{i, 1:t}) \\;\\text{or}\\; \\min_t v_\\psi(s_{i, 1:t})$$',
      assumptions: [
        { assumption: 'Monte-Carlo rollout completion rate from `ckpt_reasoner` accurately reflects *step correctness* rather than rollout-policy weakness.', breaksWhen: 'If step $t$ is mathematically correct but subtle/unfamiliar, a weak completer fails all $M$ rollouts ($y_t^{\\mathrm{MC}}=0$), falsely penalizing valid non-standard proofs!' },
        { assumption: 'Test-time search budgets are compared at **equal total generated tokens** (FLOPs), not equal final answers $N$.', breaksWhen: 'Comparing Beam Search ($W=4, M=4$, which generates many pruned partial branches!) against `BoN(4)` by counting only complete trajectories hides the extra prefill/decode tokens spent in pruned branches.' }
      ],
      workedExample: 'Suppose Easy, Medium, Hard test subsets each have 50 problems, and total test-time budget is $16$ trajectory-equivalents per problem average ($800$ total per subset, or $2{,}400$ overall). Uniformly giving $N=16$ wastes $15$ extra samples on Easy problems already at 95% `pass@1`. Allocating $N=2$ to Easy, $N=16$ Beam Search to Medium, and $N=30$ Weighted-PRM to Hard keeps total compute identical while boosting overall accuracy substantially!',
      checkQuestion: 'Why does **Weighted Majority Voting** (summing PRM scores per unique final answer) often beat **pure argmax Best-of-N** at large $N$ ($N \\ge 32$)?',
      checkAnswer: 'Pure argmax Best-of-N exhibits **Goodhart vulnerability** at large $N$: out of 64 samples, there is a high chance *one* flawed trajectory happens to contain a rare phrasing that triggers an abnormally high false-positive PRM score! Weighted Majority Voting aggregates PRM confidence across *multiple* independent trajectories landing on the same answer, requiring consensus and making single outlier PRM hallucinations far harder to win.'
    },
    research: {
      papers: ['lets_verify', 'ttc_snell'],
      critiquePrompt: 'Read Lightman et al. (2023, Let’s Verify Step by Step) alongside Snell et al. (2024, Scaling LLM Test-Time Compute Optimally). Audit Snell et al.’s compute-matching methodology (how do they convert PRM forward scoring FLOPs + pruned beam tokens into equivalent generator tokens?) and examine when `test-time scaling` stops paying off vs spending the same FLOPs on larger pretraining/RL.',
      sourceRefs: [
        { key: 'cs336', guide: 'Test-time compute & verification lecture: ORM vs PRM, Beam Search, and MCTS trade-offs.' },
        { key: 'deepseek_r1', guide: 'Section 4 (Failed Attempts): why DeepSeek-R1 noted MCTS & PRMs hit bottlenecks at massive RL scale.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/posttrain/prm_search.py',
      spec: 'Implement: (1) `generate_mc_step_labels(ckpt_reasoner, prompts, M=4)` producing step-level Monte-Carlo correctness targets; (2) `ProcessRewardModel` (`ckpt_prm`) trained with binary cross-entropy on step boundaries (`\\n\\n` / `Step k:`); (3) `maj_vote`, `best_of_n`, `weighted_maj_vote`, and `step_beam_search` unified under exact **total-token-FLOP accounting** inside `serving_engine_v1`.',
      invariants: [
        'Exact FLOP/token budget accounting: `BeamSearch` counts *every* generated token across pruned + surviving beams so comparisons vs `maj@N` are strictly token-matched.',
        'PRM step isolation: PRM prediction at step $t$ depends strictly on prompt + steps `1..t` (causal mask verified).',
        'Weighted Vote sanity: at uniform constant PRM scores `v=1.0`, `weighted_maj_vote` reduces identically to `maj_vote`.'
      ],
      snippet: `def step_beam_search(gen_fn, prm, prompt, beam_width=4, branch_factor=4, max_steps=8):
    # Track cumulative tokens_spent across ALL expanded candidates (pruned + kept!)
    # Score candidate prefixes via min(v_t) or prod(v_t), keep top beam_width`
    },
    experimentation: {
      hypothesis: 'On Medium-difficulty problems at matched test-time token budgets ($4\\times$ to $32\\times$ single-pass tokens), Step Beam Search + PRM outperforms `maj@N` and `BoN`, while Weighted Majority Vote resists Goodhart collapse better than argmax BoN at $32\\times$.',
      baselines: ['`pass@1` greedy', '`maj@N` (Majority Voting)', 'Outcome RM Best-of-N'],
      ablationMatrix: 'Stratify held-out math/logic problems into `{Easy, Medium, Hard}` using `ckpt_reasoner` baseline `pass@16`; plot **Accuracy vs Total Test-Time Tokens** ($1\\times, 4\\times, 16\\times, 32\\times$) across `{maj@N, PRM-BoN, PRM-Weighted-Vote, Step-Beam-Search}`.',
      computeBudget: '1 GPU (~40 min MC rollout labeling + ~20 min `ckpt_prm` train + ~30 min TTC eval).'
    },
    criticalEval: {
      checklist: [
        'Did you account for the forward-pass token cost of running `ckpt_prm` itself when comparing TTC FLOPs?',
        'Did you keep test prompts strictly disjoint from the prompts used to generate MC step labels for `ckpt_prm`?',
        'Did you inspect failure cases where PRM gave high scores to plausible-sounding algebra mistakes?'
      ],
      deliverable: 'Difficulty-stratified Accuracy vs Test-Time Compute curve + PRM vs ORM audit + `ckpt_prm`.'
    },
    innovation: {
      openGap: 'Fixed-budget TTC allocates identical $N$ or beam width to trivial and brutal questions alike.',
      microHypotheses: [
        'Implement an **Early-Exit Adaptive TTC Controller**: draw initial $N_0=2$ fast paths + measure token entropy / initial step PRM score $v_1$ + early agreement; halt immediately if confident, otherwise escalate compute to Beam-Search/Weighted-$N=24$, and compare against uniform $N=8$ at equal average total tokens!'
      ],
      predictionPrompt: 'Predict the token-savings vs accuracy gain of early-exit adaptive allocation across a realistic mix of 40% Easy / 40% Medium / 20% Hard problems.'
    }
  },
  {
    id: 29,
    week: 15,
    pillar: 4,
    hours: 5,
    title: 'Multi-Turn Agentic POMDPs, Sandboxed Tool/Search/MCP Envs & STaR/RFT',
    artifactIn: ['ckpt_sft', 'ckpt_reasoner', 'serving_engine_v1'],
    artifactOut: 'lmse/agent_rl/env.py + lmse/agent_rl/rft.py',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'Prompting RAG/MCP tools with static workflows (ReAct, LangGraph) hits a hard ceiling because Base/Instruct models were never trained inside multi-turn tool failure loops — they hallucinate tool outputs, retry broken queries endlessly, or waste turns instead of reasoning.',
      failureOfPrior: 'Hand-engineered prompt templates and static single-turn SFT treat the environment as passive text rather than a multi-turn **POMDP**, failing whenever tools return noisy snippets, partial search hits, or Python exceptions.'
    },
    deepTheory: {
      derivation: [
        'Formalize a tool-using LLM as a **Partially Observable Markov Decision Process (POMDP)**: at turn $k$, state $s_k$ contains the full interaction history $(x, a_1, o_1, \\dots, a_{k-1}, o_{k-1})$; the agent emits action $a_k$ (reasoning `<think>` tokens + structured tool call `<tool>...</tool>`); the deterministic/noisy external environment executes the tool (Search / Python Sandbox / MCP schema) and returns observation $o_k$ (`<obs>...</obs>`), continuing until `<answer>` or turn limit $K_{\\max}$.',
        'Crucial implementation law for **Trajectory SFT / Rejection Sampling Fine-Tuning (STaR / RFT)**: when training on multi-turn trajectories $\\tau = (x, a_1, o_1, a_2, o_2, \\dots)$, you MUST apply **Observation Token Masking** ($m_t = 0$ on prompt $x$ AND all environment outputs $o_k$, $m_t = 1$ strictly on model-generated tokens $a_k$). Computing cross-entropy on $o_k$ trains the LLM to hallucinate fake search results / tool outputs!',
        '**STaR / RFT** loops: (1) sample $G$ trajectories per task from $\\pi_k$ inside the live tool environment, (2) retain only verified trajectories achieving task success ($R(\\tau) = 1$, optionally deduplicating and preferring shortest/cleanest tool chains), and (3) fine-tune $\\pi_k \\to \\pi_{k+1}$ from `ckpt_sft` (restarting from base SFT avoids overfitting early noisy rounds!).'
      ],
      equations: '$$p_\\theta(\\tau \\mid x) = \\prod_{k=1}^K \\pi_\\theta(a_k \\mid x, a_{<k}, o_{<k}) \\cdot \\mathcal{T}(o_k \\mid s_{k-1}, a_k)$$\n$$\\mathcal{L}_{\\mathrm{RFT}}(\\theta) = -\\mathbb{E}_{\\tau \\sim \\pi_k,\\, R(\\tau)=1}\\!\\left[\\frac{1}{\\sum m_t}\\sum_{t} m_t \\log \\pi_\\theta(\\tau_t \\mid \\tau_{<t})\\right], \\quad m_t = \\mathbb{1}[\\tau_t \\in \\bigcup_k a_k]$$',
      assumptions: [
        { assumption: 'Every tool invocation runs inside an isolated, deterministic/seeded sandbox with strict timeout and read-only ground-truth protections.', breaksWhen: 'Allowing unconstrained file/network access lets an agent inspect the grading script/ground-truth answers or hang the training loop indefinitely!' },
        { assumption: 'Environment observations $o_k$ are strictly masked out (`loss_mask = 0`) during gradient updates.', breaksWhen: 'Unmasked multi-turn training teaches the model to emit `<obs>fake search hit</obs>` directly without calling the tool!' }
      ],
      workedExample: 'Trace a 2-turn multi-hop QA / Data-Analysis task: Turn 1 agent generates `<think>Need population of City A and City B</think><tool>search("City A pop")</tool>` ($m_t=1$). Environment injects `<obs>1.2M</obs>` ($m_t=0$). Turn 2 agent generates `<tool>python("1200000 / 400000")</tool>` ($m_t=1$), environment returns `<obs>3.0</obs>` ($m_t=0$), Turn 3 agent outputs `<answer>3.0</answer>` ($m_t=1$). Notice how exact token span tracking must mark every `<obs>...</obs>` token boundary with `mask = 0` cleanly even under BPE subword merging!',
      checkQuestion: 'Why does **STaR / RFT** almost always re-initialize from `ckpt_sft` on round $k+1$ (training on accumulated verified trajectories from rounds $1\\dots k$) rather than fine-tuning incrementally from $\\pi_k \\to \\pi_{k+1}$ on only round-$k$ traces?',
      checkAnswer: 'Incremental SFT on small self-generated subsets drifts rapidly into mode collapse and catastrophic forgetting of general syntax/diversity. Accumulating a curated pool of successful trajectories (with prompt deduplication/length cap) and training from the clean `ckpt_sft` anchor preserves diversity while compounding coverage across rounds.'
    },
    research: {
      papers: ['star', 'swe_bench'],
      critiquePrompt: 'Read Zelikman et al. (2022, STaR) alongside Jimenez et al. (2024, SWE-bench). Critique pure Rejection Sampling (RFT): why does RFT plateau quickly on hard multi-turn agent tasks where initial `pass@G` is near zero or where *wrong trajectories contain partial sub-skills* that RFT discards completely?',
      sourceRefs: [
        { key: 'cs336_s5', guide: 'Multi-turn trajectory formatting, observation masking, and verifiable rollout collection.' },
        { key: 'deepseek_r1', guide: 'Rejection sampling + SFT stage mechanics and synthetic trajectory filtering.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/agent_rl/env.py',
      spec: 'Build a fast, verifiable **Multi-Turn Tool/Search/Python Agent Environment** (`AgentEnv`) running locally with 2 complementary tasks: (1) Multi-Hop Local Retrieval (BM25/TF-IDF over a local document store — mimicking RAG/MCP search tools) + (2) Stateful Python Calculation/Data Tool (with strict AST/timeout sandbox, **and optional fault-injection mode** where tools occasionally return `TimeoutError` or empty hits!). Build `lmse/agent_rl/rft.py` implementing multi-round STaR/RFT with strict observation token masking.',
      invariants: [
        'Exact observation masking invariant: 100% of tokens originating from `<obs>...</obs>` (including delimiters) have `loss_mask == 0`, verified via token-span reconstruction tests.',
        'Sandbox security & determinism: infinite loops (`while True: pass`) terminate cleanly within `timeout=1.0s`; agent cannot read ground-truth files.',
        'Failure taxonomy logging: evaluator classifies every failed episode into `{FormatError, ToolSyntaxError, HallucinatedObs, MaxTurnsExceeded, WrongFinalAnswer}`.'
      ],
      snippet: `class AgentEnv:
    def reset(self, task: dict) -> str: ...
    def step(self, model_text: str) -> tuple[str, float, bool, dict]:
        # Parse <tool name="...">...</tool>; execute sandboxed Python / LocalSearch / MCP schema
        # Return ("<obs>...</obs>", step_reward, done, info) — NEVER unmask obs tokens in loss!`
    },
    experimentation: {
      hypothesis: '2 rounds of multi-turn RFT with observation masking substantially outperform prompted ReAct on `ckpt_sft` across both task success rate and malformed-tool-call rate, while unmasked trajectory SFT causes hallucinated `<obs>` generations.',
      baselines: ['Prompted ReAct on `ckpt_sft` (your Applied AI baseline!)', 'Unmasked Trajectory SFT (buggy ablation)'],
      ablationMatrix: 'Evaluate `{Prompted ReAct (SFT), RFT-Round1, RFT-Round2, RFT-Unmasked}` on held-out Multi-Hop Search + Python tasks ($K_{\\max}=5$ turns); report Accuracy, Mean Turns, Tool Error Rate, and Hallucinated-Obs Rate.',
      computeBudget: '1 GPU (~45 min rollout collection via `serving_engine_v1` + RFT training).'
    },
    criticalEval: {
      checklist: [
        'Did you verify your tokenization boundary rule so `<obs>` never merges across adjacent user/assistant text in BPE?',
        'Did you test held-out *unseen documents/queries* (not just paraphrased training tasks)?',
        'Did you log the full Failure Taxonomy table rather than a single accuracy number?'
      ],
      deliverable: 'Verified `AgentEnv` sandbox + Failure Taxonomy table + Prompted ReAct vs RFT comparison.'
    },
    innovation: {
      openGap: 'Standard RFT keeps *every* successful trajectory equally, reinforcing clumsy 5-turn wandering chains just as strongly as crisp 2-turn solutions.',
      microHypotheses: [
        'Compare **Efficiency-Filtered RFT** (keeping only the shortest/fewest-tool-call successful trace per solved prompt) against Uniform RFT on both Accuracy and average Tool Calls per episode.'
      ],
      predictionPrompt: 'Predict whether selecting only the shortest winning trajectory reduces average turns without hurting accuracy on hard 4-hop queries.'
    }
  },
  {
    id: 30,
    week: 15,
    pillar: 4,
    hours: 6,
    title: 'Multi-Turn Agentic RL (Search-R1 / ToolRL), Observation Masking & Credit Assignment',
    artifactIn: ['lmse/agent_rl/env.py', 'lmse/agent_rl/rft.py', 'lmse/posttrain/grpo.py'],
    artifactOut: 'ckpt_agent (lmse/agent_rl/multiturn_grpo.py)',
    evalSuite: 'Eval-PostTrain',
    firstPrinciples: {
      hook: 'RFT only imitates trajectories that happened to stumble onto the right answer; it never receives negative feedback on bad tool queries, redundant turns, or failure to recover when a tool errors out. True Agent Learning requires **Multi-Turn Online RL** directly inside the live tool environment.',
      failureOfPrior: 'Single-turn RLVR cannot optimize sequential tool decisions or recovery after tool errors; naive multi-turn RL without observation masking assigns policy gradients to external tool text, destabilizing KL divergence and training.'
    },
    deepTheory: {
      derivation: [
        'Extend GRPO to multi-turn trajectories: for task $x$, roll out $G$ full episodes $\\tau_i = (a_{i,1}, o_{i,1}, \\dots, a_{i,K_i}, o_{i,K_i})$ inside `AgentEnv`. Compute trajectory log-probabilities strictly over action tokens: $\\log \\pi_\\theta(\\tau_i \\mid x) = \\sum_{t: m_{i,t}=1} \\log \\pi_\\theta(\\tau_{i,t} \\mid \\tau_{i,<t})$, and apply clipped GRPO/DAPO ratios + $k_3$ KL **exclusively where $m_{i,t} = 1$** (`action_mask`).',
        '**Credit Assignment & Composite Agent Rewards**: Pure outcome reward $R_{\\mathrm{out}} \\in \\{0, 1\\}$ teaches the task goal, yet leaves turn-level ambiguity (did turn 1’s bad search or turn 3’s arithmetic error cause failure?). Add **verifiable intermediate shaping carefully**: (1) strict format/tool-schema validity gate ($r_{\\mathrm{fmt}}$), (2) non-hackable tool-use efficiency penalty $-\\lambda_{\\mathrm{turn}} K_i \\cdot \\mathbb{1}[R_{\\mathrm{out}}=1]$ (penalizing extra turns *only on successful episodes* so failed episodes don’t suicide early to avoid turn penalties!), or (3) turn-level Advantage/GI-PPO when branching intermediate states.',
        '**Abstention & Tool-Error Recovery**: Under realistic MCP/RAG deployments, tools occasionally fail or lack the answer. Training inside fault-injected episodes teaches genuine **error recovery** (reformulating queries, switching Python vs Search) and **calibrated abstention** rather than confident hallucination.'
      ],
      equations: '$$\\mathcal{J}_{\\mathrm{AgentGRPO}}(\\theta) = \\mathbb{E}\\!\\left[\\frac{1}{\\sum_i \\sum_t m_{i,t}} \\sum_{i=1}^G \\sum_{t=1}^{|\\tau_i|} m_{i,t}\\left(\\min(\\rho_{i,t}\\hat{A}_i,\\; \\operatorname{clip}(\\rho_{i,t})\\hat{A}_i) - \\beta D_{\\mathrm{KL}}^{k_3}\\right)\\right]$$\n$$R(\\tau_i) = R_{\\mathrm{outcome}}(\\tau_i) \\cdot \\left(1 - \\eta_{\\mathrm{turn}} \\max(0, K_i - K_{\\mathrm{opt}})\\right) + \\lambda_{\\mathrm{fmt}} \\mathbb{1}[\\mathrm{valid\\_schema}(\\tau_i)]$$',
      assumptions: [
        { assumption: 'Every tool-efficiency penalty is gated strictly by task success ($R_{\\mathrm{outcome}} = 1$).', breaksWhen: 'Penalizing turn count or tool usage unconditionally ($R = R_{\\mathrm{out}} - 0.1 K_i$) teaches the agent to immediately emit a blind guess on Turn 1 without calling any tools ("lazy collapse")!' },
        { assumption: 'The environment transition $\\mathcal{T}(o_k | s_{k-1}, a_k)$ is stationary across rollouts and deterministic enough that group comparisons $\\hat{A}_i$ reflect policy quality, not tool flakiness.', breaksWhen: 'Randomly dropping tools unevenly across the $G$ trajectories in a single prompt group corrupts advantage normalization unless tool faults are paired or seeded per-prompt/step.' }
      ],
      workedExample: 'Compare two reward designs on a 3-hop search task where blind Turn-1 guessing succeeds $20\\%$ and 3-turn search succeeds $80\\%$. With **ungated** penalty $R = R_{\\mathrm{out}} - 0.15 K$: Blind guess gets $0.2(1) - 0.15(1) = +0.05$ average, whereas failed 3-turn searches get $-0.45$ — pushing early exploration straight into lazy Turn-1 guessing! With **success-gated** penalty $R = R_{\\mathrm{out}}(1 - 0.05(K-1))$: Blind guess gets $0.20$, 3-turn success gets $0.8 \\times 0.90 = 0.72$, and 2-turn clean success gets $0.8 \\times 0.95 = 0.76$ — strictly rewarding both accuracy and efficiency!',
      checkQuestion: 'Why must `loss_mask` mask out observation tokens $o_k$ in **both** the policy gradient surrogate term AND the $k_3$ KL penalty term?',
      checkAnswer: 'Observation tokens $o_k$ are generated by the external environment, not sampled from $\\pi_\\theta$. While their forward-pass probability $\\pi_\\theta(o_k | \\dots)$ does depend on $\\theta$ (because weights parameterize the LM even when reading!), including $o_k$ in the policy gradient would reward/penalize the model for *predicting what the search engine returned*, and including $o_k$ in KL would waste capacity matching $\\pi_{\\mathrm{ref}}$’s surprise on tool outputs instead of constraining the agent’s own decisions $a_k$.'
    },
    research: {
      papers: ['search_r1', 'tool_rl'],
      critiquePrompt: 'Read Jin et al. (2025, Search-R1) and Qian et al. (2025, ToolRL). Audit Search-R1’s retrieval reward vs outcome-only reward, and analyze how multi-turn rollout latency (waiting for external search/code execution inside each group $G$) creates severe GPU under-utilization unless rolled out asynchronously.',
      sourceRefs: [
        { key: 'cs336_s5', guide: 'Multi-turn RL rollout loops, observation masking, and asynchronous environment execution.' },
        { key: 'deepseek_r1', guide: 'Adapt verifiable RLVR framework to interactive tool environments.' }
      ]
    },
    implementation: {
      modulePath: 'lmse/agent_rl/multiturn_grpo.py',
      spec: 'Implement `MultiTurnGRPOTrainer` connecting `AgentEnv` (S29) + `serving_engine_v1` (batched prefix-shared rollouts across turns) + `action_mask` enforcement + success-gated tool-efficiency reward. Train **`ckpt_agent`** from RFT/SFT and evaluate cleanly against Prompted ReAct (your Applied AI baseline) and RFT!',
      invariants: [
        'Strict observation zero-gradient check: manually verifying that changing reward signs leaves gradients attributable solely to `action_mask == 1` positions.',
        'Anti-lazy-collapse check: average tool calls per episode does not collapse to `0` on multi-hop tasks requiring external facts.',
        'Fault-recovery test: under 20% injected `ToolTimeout` errors in held-out evaluation, `ckpt_agent` retries/reformulates rather than crashing or immediately guessing.'
      ],
      snippet: `def trajectory_reward(outcome: float, turns: int, max_turns: int, format_ok: bool) -> float:
    # Success-gated efficiency bonus: NEVER penalize turns when outcome == 0
    fmt = 0.1 if format_ok else 0.0
    eff = max(0.5, 1.0 - 0.05 * max(0, turns - 1))
    return outcome * eff + fmt`
    },
    experimentation: {
      hypothesis: 'Multi-Turn Agentic GRPO (`ckpt_agent`) beats both Prompted ReAct and Multi-Round RFT on held-out multi-hop tool tasks, learns fewer wasted/redundant tool calls under success-gated efficiency rewards, and demonstrates superior recovery when tools return injected errors.',
      baselines: ['Prompted ReAct (`ckpt_sft`)', '2-Round RFT (S29)', 'Multi-Turn GRPO with *ungated* turn penalty (lazy-collapse check)'],
      ablationMatrix: 'Compare `{Prompted ReAct, RFT-2, Agent-GRPO (outcome-only), Agent-GRPO (success-gated efficiency), Agent-GRPO (ungated penalty)}` on clean held-out tasks AND 20%-fault-injected tasks; log Accuracy, Turns/episode, Tool-Syntax Errors, and Fault Recovery Rate.',
      computeBudget: '1 GPU (~60–90 min on `Qwen-1.5B` or `0.5B` with `serving_engine_v1`).'
    },
    criticalEval: {
      checklist: [
        'Did you benchmark Prompted ReAct with carefully tuned few-shot/system prompts so your Applied AI baseline is genuinely strong?',
        'Did you verify that `ckpt_agent` did NOT simply memorize answers inside the local search corpus (test on unseen held-out knowledge shards)?',
        'Did you measure wall-clock time breakdown between environment execution (`AgentEnv`) vs `serving_engine_v1` rollout vs backward update?'
      ],
      deliverable: 'Applied ReAct vs RFT vs Agent-GRPO benchmark + Fault-Recovery & Lazy-Collapse diagnostics + `ckpt_agent`.'
    },
    innovation: {
      openGap: 'Most agent RL environments assume every question is answerable if you keep searching, teaching agents to hallucinate rather than abstain when tools lack evidence.',
      microHypotheses: [
        'Inject 15% **unanswerable / missing-document queries** into `AgentEnv` where the *only* rewarded answer is explicit abstention (`<answer>INSUFFICIENT_EVIDENCE</answer>`) after $\\ge 1$ verification search, and test whether `ckpt_agent` learns calibrated abstention without tanking recall on answerable queries!'
      ],
      predictionPrompt: 'Predict the threshold reward for abstention vs wrong guess ($R_{\\mathrm{abstain}}$ vs $R_{\\mathrm{wrong}}$) needed so the agent neither abstains lazily on hard questions nor guesses blindly when evidence is absent.'
    }
  }
);
