'use strict';

Object.assign(SESSION_DEEP, {
  6: {
    stage1: {
      commentary: [
        'At fixed compute $C = 6ND$, a language model’s capabilities are governed just as strongly by the **data distribution** $P_{\\mathrm{train}}$ as by architecture or optimizer choice. Yet raw deduplicated web crawls remain overwhelmingly dominated by low-information commercial copy, fragmented lists, and machine-generated boilerplate, while high-leverage domains (structured code, mathematical derivations, textbooks, technical documentation) comprise a tiny single-digit fraction of raw bytes. Treating all surviving deduplicated documents uniformly wastes $> 70\\%$ of training FLOPs on easy or noisy syntax; conversely, filtering blindly by naive rules ("drop everything with KenLM perplexity above $X$" or "keep only Wikipedia-like text") silently amputates entire capabilities—especially code syntax, symbolic math, dialogue, and non-English dialects.',
        'The evolution of pretraining data science from 2020 to 2025 progressed through three distinct paradigms: (1) **heuristic & classifier filtering** (Gopher rules, C4 blocklists, FastText Wikipedia-reference classifiers, and LLM-distilled educational classifiers like FineWeb-Edu and DCLM-FastText); (2) **algorithmic domain mixing** over the probability simplex $\\mathbf{w} \\in \\Delta^{K-1}$ via Distributionally Robust Optimization (**DoReMi**, Xie et al., 2023) and empirical regression surrogates (**RegMix**, Liu et al., 2024); and (3) **two-stage mid-training & LR-decay annealing** (Llama-3, MiniCPM, OLMo-2, Qwen3), where broad web coverage dominates the first 85–90% of tokens and a sharply enriched STEM/Code/Textbook/Synthetic mixture is injected strictly during the final 10–15% learning-rate decay phase.',
        'Why do naive approaches to both filtering and mixing fail? A reference-based quality classifier trained with Wikipedia as positives and CommonCrawl as negatives systematically confuses *formal encyclopedic tone* with *reasoning density*, discarding StackOverflow traces, Python modules, and informal multi-step problem solving. Meanwhile, naive Distributionally Robust Optimization (maximizing raw domain loss $\\max_{\\mathbf{w}} \\sum_k w_k \\ell_\\theta(D_k)$) collapses catastrophically onto the single noisiest garbage domain because irreducible Shannon entropy $H(P_k)$ stays permanently high regardless of training! Both DoReMi’s excess-loss baseline subtraction and RegMix’s direct simplex surrogate solve this failure by targeting **reducible validation loss** rather than raw domain entropy.'
      ],
      resources: [
        {
          ref: 'cs336_vid_data',
          note: 'Watch the second half of the Stanford CS336 Data lecture on classifier-based quality filtering bias, FastText scoring, and domain mixture optimization.'
        },
        {
          ref: 'pku_pdf_dataprep',
          note: 'Study the quality-filtering and domain-reweighting slides comparing Gopher/FineWeb heuristics against DoReMi and annealing schedules.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the **DoReMi** min-max excess-loss saddle point $\\min_\\theta \\max_{\\mathbf{w} \\in \\Delta^{K-1}} \\sum_{k=1}^K w_k \\,\\mathbb{E}_{x \\sim D_k}[\\ell_\\theta(x) - \\ell_{\\mathrm{ref}}(x)]$. Here $K$ is the number of domain shards, $\\mathbf{w}$ lies on the $(K-1)$-dimensional probability simplex, $\\ell_\\theta(x)$ is the per-token cross-entropy of a small proxy model trained under dynamic weights $\\mathbf{w}_t$, and $\\ell_{\\mathrm{ref}}(x)$ is the frozen per-token cross-entropy of a small reference model trained under uniform or baseline weights. Decomposing $\\ell_\\theta(D_k) = H(P_k) + D_{\\mathrm{KL}}(P_k \\| Q_\\theta)$ shows why subtraction is algebraically magical: the irreducible domain entropy $H(P_k)$ cancels identically from $\\ell_\\theta - \\ell_{\\mathrm{ref}}$, leaving pure excess KL headroom! Exponentiated gradient ascent updates $w_k \\leftarrow w_k \\exp(\\eta_w \\max(0, \\Delta \\ell_k))$ (clamping negative excess loss at zero) followed by simplex renormalization and smoothing with a uniform floor $c \\in (0, 1)$ so no domain starves completely.',
        'Contrast this with **RegMix**: sample $M \\approx 10\\text{–}30$ mixture vectors $\\mathbf{w}^{(m)} \\sim \\mathrm{Dirichlet}(\\boldsymbol{\\alpha})$ covering the simplex, train $M$ tiny compute-matched proxy models (e.g., 1M–15M params), record each proxy’s held-out validation loss $y^{(m)} = L_{\\mathrm{target}}(\\mathbf{w}^{(m)})$ on a target evaluation suite, fit a regression surrogate $\\hat{f}(\\mathbf{w})$ (quadratic simplex response surface or LightGBM), and solve $\\mathbf{w}^* = \\arg\\min_{\\mathbf{w} \\in \\Delta^{K-1}} \\hat{f}(\\mathbf{w})$. Geometrically, RegMix exploits the smooth, approximately convex cross-domain transfer surface on $\\Delta^{K-1}$—where adding Code tokens improves not only Code loss but also Math and structured-reasoning loss via shared compositional circuits.',
        'Finally, analyze the **two-stage annealing schedule** $D_t = \\mathbf{w}^*_{\\mathrm{pretrain}}$ for $t < 0.9 T$ and $\\mathbf{w}^*_{\\mathrm{anneal}}$ for $t \\ge 0.9 T$. In optimization terms, during the high-LR stable plateau the optimizer explores a wide basin governed by broad token diversity; once the learning rate decays toward zero in the final 10–15% of steps, the parameter trajectory settles into a narrow local minimum whose curvature and final logits disproportionately reflect the *most recent* tokens seen. Computationally, online token-shard mixing with memory-mapped `uint16`/`uint32` `.bin` arrays (`np.memmap`) costs $O(B T)$ sequential disk/RAM reads with zero Python string overhead, while storing deterministic `(domain_cursor[k], rng_state)` guarantees exact bit-level replay across checkpoint restarts.'
      ],
      resources: [
        {
          ref: 'cs336_s4',
          note: 'Read Assignment 4 Sections 2 and 4 for quality-classifier construction, rejection auditing, and packed binary shard generation.'
        },
        {
          ref: 'fineweb_edu',
          note: 'Inspect the FineWeb-Edu educational-score distribution (0–5 rubric) and ablation curves showing how score threshold $\\ge 3$ trades corpus size against MMLU/GSM8K gain.'
        },
        {
          ref: 'qwen3_tech',
          note: 'Review Qwen3’s three-stage pretraining curriculum (general pretraining → STEM/code/reasoning mid-training → long-context annealing) as a 2025 production blueprint.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'Xie et al. (2023, DoReMi) transformed domain weighting from guesswork into a principled game-theoretic algorithm, demonstrating that weights optimized with 280M proxy models transfer to 8B models for $2.6\\times$ faster pretraining convergence on The Pile. However, DoReMi requires training both a reference model and a dynamically reweighted DRO proxy, exhibits sensitivity to domain granularity (e.g., splitting GitHub vs. keeping one monolithic Code bucket), and implicitly optimizes worst-case excess loss over all training domains—even low-value ones—unless manually pruned.',
        'Liu et al. (2024, RegMix) challenged DoReMi’s complexity by showing that a simple regression surrogate trained over 1M-parameter proxy runs beats DoReMi on downstream benchmarks while directly optimizing any chosen held-out target mixture. Yet a profound unresolved tension remains in 2025–2026: **proxy-to-frontier rank inversion on emergent capabilities**. A 5M–15M proxy model sits near random chance on multi-step algorithmic code synthesis, competition mathematics, and long-horizon reasoning; consequently, both DoReMi and RegMix can severely under-allocate STEM/Code domains whose true returns only materialize above $10^{21}$–$10^{23}$ FLOPs! Modern frontier labs therefore combine RegMix for broad web/text proportions with explicit curriculum floors and late-stage synthetic/STEM annealing.'
      ],
      paperGuides: {
        doremi: 'Read Section 2 (Algorithm 1: DoReMi step-by-step group DRO loop and Eq. 2–4 excess loss update), Section 3.2 (Table 1 & Figure 3 showing learned weights vs. Pile baseline), and Section 4 (transfer from 280M proxy to 8B target). Scrutinize Appendix B on domain-weight smoothing ($c = 10^{-3}$) and check why DoReMi drastically up-weights Pile-CC and Wikipedia while down-weighting GitHub relative to heuristic recipes.',
        regmix: 'Read Section 3 (Methodology: Dirichlet simplex sampling, LightGBM regression surrogate, and simulated optimal mixture selection), Section 4.1 (Table 1 comparing RegMix against DoReMi and Human defaults at 1B scale), and Section 4.3 (Spearman rank correlation between 1M proxy loss and 1B target loss, Figure 3). Scrutinize Section 4.3’s rank-correlation plots: identify *which* evaluation benchmarks show high proxy correlation (e.g., Web/LAMBADA) versus weak or noisy correlation (e.g., hard reasoning/code).'
      },
      resources: [
        {
          ref: 'fineweb_edu',
          note: 'Cross-reference how FineWeb-Edu validates classifier thresholds via 1.8B proxy models before scaling to full 15T-token curation.'
        },
        {
          ref: 'pku_pdf_dataprep',
          note: 'Compare the DoReMi vs RegMix compute-overhead table in Kun Yuan’s DataPrep slides to budget your proxy sweep accurately.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/data/mixer.py`, build `TokenShardMixer` over pre-tokenized flat `np.memmap` arrays (`dtype=np.uint16` for $|V| \\le 65{,}535$ or `np.uint32` for larger vocabularies) where every document terminates with an explicit `<|endoftext|>` delimiter token ID. Packing documents end-to-end into contiguous `(B, T+1)` windows eliminates padding waste (achieving 100% token utilization!), yielding inputs `x = batch[:, :-1]` and targets `y = batch[:, 1:]` of shape `(B, T)`. Crucially, store `eos_id` so downstream trainers can optionally build block-diagonal document attention masks preventing unrelated packed documents from attending across `<|endoftext|>` boundaries.',
        'Two subtle bugs break production data mixers and invalidate every downstream experiment in Act I. First, **mixture-weight drift across restarts**: if you sample domain IDs using Python’s global `random` or unseeded `np.random`, resuming a checkpoint from step 500 replays different domain sequences and breaks deterministic reproducibility! Instead, instantiate a private `np.random.Generator(np.random.PCG64(seed))` owned exclusively by `TokenShardMixer`, advance a per-domain integer byte/token cursor `self.cursors[name]` sequentially through each pre-shuffled shard (wrapping cleanly at shard end while incrementing `self.epochs[name]`), and serialize `{cursors, epochs, rng_state, step}` inside `state_dict()` and `load_state_dict()`.',
        'Second, beware **stage-2 annealing leakage into validation or abrupt step discontinuity**: store `weights_stage1` and `weights_stage2` alongside `anneal_start_step`, and verify before freezing `data_v1` that (1) empirical sampled domain fractions over 1M tokens match target $\\mathbf{w}$ within $\\pm 0.5\\%$, (2) `state_dict()` restoration yields bit-identical `(x, y)` tensors for the next 100 batches, and (3) every shard file (`train_web.bin`, `train_code.bin`, `train_math.bin`, `val_*.bin`) has a recorded SHA-256 manifest in `data_v1/manifest.json` so Weeks 4, 5, 6, and 17 evaluate on the exact same frozen bytes.'
      ],
      fullSnippet: `import json
import numpy as np
import torch


class TokenShardMixer:
    def __init__(
        self,
        shard_paths: dict[str, str],
        weights: dict[str, float],
        seq_len: int,
        seed: int = 42,
        dtype=np.uint16,
        anneal_weights: dict[str, float] | None = None,
        anneal_start_step: int | None = None,
    ):
        self.names = sorted(shard_paths.keys())
        self.shards = {k: np.memmap(shard_paths[k], dtype=dtype, mode="r") for k in self.names}
        self.seq_len = int(seq_len)
        self.step = 0
        self.anneal_start_step = anneal_start_step
        self.w_stage1 = self._normalize(weights)
        self.w_stage2 = self._normalize(anneal_weights) if anneal_weights else self.w_stage1
        self.cursors = {k: 0 for k in self.names}
        self.epochs = {k: 0 for k in self.names}
        self.rng = np.random.Generator(np.random.PCG64(seed))

    def _normalize(self, w: dict[str, float]) -> np.ndarray:
        arr = np.array([float(w[k]) for k in self.names], dtype=np.float64)
        assert np.all(arr >= 0) and arr.sum() > 0, "Invalid mixture weights"
        return arr / arr.sum()

    def current_weights(self) -> np.ndarray:
        if self.anneal_start_step is not None and self.step >= self.anneal_start_step:
            return self.w_stage2
        return self.w_stage1

    def _read_window(self, name: str) -> np.ndarray:
        arr = self.shards[name]
        need = self.seq_len + 1
        pos = self.cursors[name]
        if pos + need <= arr.size:
            chunk = np.array(arr[pos : pos + need], dtype=np.int64)
            self.cursors[name] = pos + self.seq_len  # non-overlapping windows
        else:
            head = np.array(arr[pos:], dtype=np.int64)
            rem = need - head.size
            tail = np.array(arr[:rem], dtype=np.int64)
            chunk = np.concatenate([head, tail])
            self.cursors[name] = rem - 1
            self.epochs[name] += 1
        return chunk

    def sample_batch(self, batch_size: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        probs = self.current_weights()
        chosen = self.rng.choice(len(self.names), size=batch_size, p=probs)
        buf = np.stack([self._read_window(self.names[i]) for i in chosen], axis=0)
        self.step += 1
        t = torch.from_numpy(buf).to(device=device, non_blocking=True)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    def state_dict(self) -> dict:
        return {
            "step": self.step,
            "cursors": dict(self.cursors),
            "epochs": dict(self.epochs),
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        self.step = int(state["step"])
        self.cursors = dict(state["cursors"])
        self.epochs = dict(state["epochs"])
        self.rng.bit_generator.state = state["rng_state"]`,
      resources: [
        {
          ref: 'cs336_s4',
          note: 'Verify binary `.bin` shard serialization and FastText/heuristic quality filter diagnostics against Assignment 4.'
        },
        {
          ref: 'pku_pdf_dataprep',
          note: 'Check the packed-sequence document-boundary masking slide to decide whether to mask cross-`<|endoftext|>` attention in `lmse/model/attention.py`.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant across the entire RegMix proxy sweep and validation test: `ckpt_v0` architecture (`25M` params), frozen `bpe_tokenizer`, exact batch size and LR schedule, and three completely leak-free held-out validation splits (`val_web`, `val_code`, `val_math`, evaluated strictly by equal-weighted macro-average BPB). Execute in order: (1) run `DataQualityFilter` on `dedup_shards` and manually inspect 20 randomly sampled *rejected* documents per domain to verify zero systemic deletion of valid Vietnamese/Code/Math; (2) sample 8 Dirichlet mixtures $\\mathbf{w}^{(1)}, \\dots, \\mathbf{w}^{(8)} \\in \\Delta^2$ over `{FineWeb-Edu, Code, Math}` and run 8 short 10M-token proxy models; (3) fit a ridge-regularized quadratic simplex surrogate $\\hat{f}(\\mathbf{w}) = c + \\mathbf{a}^\\top \\mathbf{w} + \\mathbf{w}^\\top Q \\mathbf{w}$ predicting macro-average held-out BPB and solve for $\\mathbf{w}^*$; (4) validate $\\mathbf{w}^*$ (and $\\mathbf{w}^* + \\text{15\\% stage-2 annealing}$) against Uniform `(1/3, 1/3, 1/3)` and Unfiltered FineWeb at `30M` tokens.',
        'At step 50 of each run, verify `TokenShardMixer` empirical domain ratios match target $\\mathbf{w}$ within statistical sampling noise ($\\pm 3\\%$ at 50 batches, $\\pm 0.5\\%$ at 1M tokens) and confirm zero `uint16` wraparound (`max_token_id < vocab_size`). Healthy RegMix validation shows the predicted $\\mathbf{w}^*$ beating Uniform `(1/3, 1/3, 1/3)` on macro-average held-out BPB by `0.02–0.06` bits/byte while improving at least two of the three domains without catastrophic regression on the third; a broken run either overfits the 8 proxy points with an unregularized polynomial (predicting a degenerate corner `[1, 0, 0]`) or evaluates RegMix on the same validation tokens used to fit the surrogate.'
      ],
      resources: [
        {
          ref: 'mit_1805',
          note: 'Use leave-one-out cross-validation and bootstrap intervals over the 8 Dirichlet proxy runs to check whether your quadratic simplex fit generalizes before trusting $\\mathbf{w}^*$.'
        },
        {
          ref: 'fineweb_edu',
          note: 'Cross-check your filtered vs unfiltered Web BPB delta against FineWeb-Edu’s expected quality-filtering uplift.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in data-mixing papers is **evaluating mixture optimality on a validation set that shares the exact bias of the surrogate’s target metric—or overfitting the simplex optimizer to the same validation split**. Because $\\mathbf{w}^* = \\arg\\min_{\\mathbf{w}} \\hat{f}(\\mathbf{w})$ explicitly optimizes validation loss on `val_proxy`, reporting gains on that same `val_proxy` set is textbook selection bias ("winner’s curse"). Worse, changing the evaluation domain weights (e.g., 80% Web vs. equal-weight Web/Code/Math) trivially moves the "optimal" training mixture $\\mathbf{w}^*$ toward whatever matches the test distribution! An ICLR/NeurIPS reviewer always asks: (1) Was $\\mathbf{w}^*$ evaluated on a *strictly disjoint* held-out test suite (including downstream task probes not used in surrogate fitting)? (2) Does the winning mixture hold up when scaled $3\\times$–$10\\times$ in tokens or parameters, or is it a tiny-proxy artifact?',
        'A second subtle confound is **quality-classifier benchmark contamination and silent domain collapse**. If a FastText or LLM quality filter was trained using Wikipedia/textbooks/GSM8K-like exemplars, it can inadvertently up-rank web pages discussing benchmark questions while throwing out informal debugging dialogs and non-ASCII languages. A rigorous review requires: (1) a 20-sample rejected-document error audit categorized by language and domain, (2) per-domain held-out BPB reported separately for Web, Code, and Math (never hiding a 0.20 BPB collapse in Code inside a macro average!), and (3) a frozen SHA-256 dataset manifest locking `data_v1` before any downstream optimizer or architecture experiments begin.'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Verify strict separation between your surrogate-selection validation split and your final reported test split.'
        },
        {
          ref: 'cs336_s4',
          note: 'Run the Assignment 4 domain-skew and rejection inspection checklist before freezing `data_v1`.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day dynamic curriculum prototype inside `lmse-lab/` comparing three mixing schedules at identical 30M-token compute on `data_v1`: (A) static RegMix $\\mathbf{w}^*$, (B) two-stage annealing (broad $\\mathbf{w}^*$ for 85% of tokens, then high-density `0.2 Web / 0.4 Code / 0.4 Math` during the final 15% LR decay), and (C) **online excess-loss reweighting** (updating $\\mathbf{w}_t$ every 500 steps via DoReMi-style exponentiated gradient using your frozen `ckpt_v0` checkpoint as the zero-extra-cost reference model $\\theta_{\\mathrm{ref}}$!).',
        'Pre-register your falsification criterion in `experiments/s06_curriculum_mix/README.md`: late-stage annealing (B) beats static RegMix (A) if it lowers held-out Code + Math BPB by $\\ge 0.03$ bits/byte while keeping Web BPB within `0.01` bits/byte (no catastrophic forgetting of prose); online excess-loss (C) beats static RegMix only if its dynamic trajectory converges to lower macro-average BPB without inducing domain oscillation (std of $w_k > 0.25$ across consecutive windows). Lock the winning frozen binary shards and manifest as **`data_v1`**—every Act I experiment from Session 7 onward consumes this exact corpus.'
      ],
      resources: [
        {
          ref: 'qwen3_tech',
          note: 'Consult Qwen3’s stage-2 annealing ratios (STEM/code upsampling fraction during final decay) to calibrate variant (B). '
        },
        {
          ref: 'cs224n_proposal',
          note: 'Document the frozen `data_v1` SHA-256 manifest and pre-registered falsification metric before running the 3-way curriculum test.'
        }
      ]
    }
  },

  7: {
    stage1: {
      commentary: [
        'Every gradient coordinate in a Transformer spans orders of magnitude in curvature and gradient variance: frequent stop-word embeddings receive dense updates every batch, rare vocabulary rows fire once every thousand steps, and attention output projections exhibit wildly different Hessian spectra from SwiGLU gate weights. Plain SGD with momentum struggles across these ill-conditioned directions, which is why diagonal adaptive preconditioners—specifically **AdamW**—became the workhorse of LLM pretraining. Yet standard L2 regularization inside Adam breaks subtly: injecting $+\\lambda \\theta_t$ into the gradient $g_t$ before dividing by $\\sqrt{\\hat{v}_t} + \\varepsilon$ rescales the regularization penalty inversely with each coordinate’s historical gradient RMS, shrinking low-gradient parameters aggressively while barely regularizing high-gradient weights! Decoupling weight decay (`AdamW`, Loshchilov & Hutter, 2017) restores uniform multiplicative contraction $(1 - \\eta_t \\lambda)\\theta_t$ independent of diagonal curvature.',
        'Two equally decisive macroscopic laws govern optimization efficiency at scale: **Critical Batch Size** ($B_{\\mathrm{crit}}$) and **Learning Rate Schedule geometry**. Under fixed total tokens $D = B \\cdot S$, increasing batch size $B$ cuts serial optimizer steps $S$ and improves GPU hardware utilization—but only up to the Gradient Noise Scale $B_{\\mathrm{noise}} = \\operatorname{tr}(\\Sigma) / \\|\\nabla L\\|^2$ (McCandlish et al., 2018). For $B \\ll B_{\\mathrm{noise}}$, mini-batch gradients are noise-dominated, so doubling $B$ cuts variance in half and allows doubling the effective progress per step (nearly 100% token efficiency); once $B \\gg B_{\\mathrm{noise}}$, mini-batch gradients are already close to the true full-batch gradient, so doubling $B$ simply burns $2\\times$ as many tokens for the same parameter update.',
        'Meanwhile, the classical **Cosine decay** schedule carries a severe research and production handicap: you must commit to the final horizon $T$ before step 0! If you train a model for 100B tokens with Cosine decay and later obtain another 100B tokens of data, re-warming the learning rate triggers severe loss disruption, while continuing at $\\eta_{\\min}$ crawls. The **Warmup–Stable–Decay (WSD)** schedule (Hu et al., 2024, MiniCPM; now standard in DeepSeek-V3, Qwen3, and OLMo-2) keeps $\\eta_t = \\eta_{\\max}$ flat across a long stable plateau so *any* intermediate checkpoint can be cleanly forked—either continued indefinitely on new tokens or annealed rapidly through a short 10–20% decay phase to produce a production-ready checkpoint or IsoFLOPs scaling point at minimal compute cost.'
      ],
      resources: [
        {
          ref: 'pku_pdf_adaptive',
          note: 'Study Kun Yuan’s Adaptive SGD & AdamW slides for the exact derivation showing why L2 inside Adam creates non-uniform shrinkage and why RMSNorm scale-invariance interacts with weight decay.'
        },
        {
          ref: 'jax_scaling_book',
          note: 'Read the batch-size scaling and critical-batch-size section to connect $B_{\\mathrm{crit}}$ with data-parallel communication overhead.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Trace every term in the decoupled AdamW recurrence: first moment $m_t = \\beta_1 m_{t-1} + (1 - \\beta_1) g_t$ (exponential moving average of gradient direction, typical $\\beta_1 = 0.9$, effective window $\\approx 10$ steps), second moment $v_t = \\beta_2 v_{t-1} + (1 - \\beta_2) g_t^2$ (EMA of uncentered squared gradient, typical $\\beta_2 = 0.95$ for LLMs—shorter than vision’s $0.999$ so $v_t$ adapts rapidly to sudden gradient spikes without lagging!). Bias corrections $\\hat{m}_t = m_t / (1 - \\beta_1^t)$ and $\\hat{v}_t = v_t / (1 - \\beta_2^t)$ prevent artificially tiny updates during the first $\\sim 1/(1-\\beta_2)$ steps. Finally, the parameter update $\\theta_{t+1} = (1 - \\eta_t \\lambda) \\theta_t - \\eta_t \\frac{\\hat{m}_t}{\\sqrt{\\hat{v}_t} + \\varepsilon}$ applies uniform multiplicative decay strictly to 2D matrix weights while excluding 1D norms/biases (`weight_decay = 0.0`).',
        'Examine the **scale-invariance equilibrium** behind AdamW weight decay: for any linear matrix $W$ feeding into `RMSNorm`, the forward function is invariant to $W \\mapsto c W$, so the gradient is perpendicular to $W$ ($\\langle W, g \\rangle = 0$) and scales as $1/c$. Under AdamW, each step moves radially inward by $-\\eta \\lambda W$ and tangentially by $\\approx \\eta \\sqrt{mn}$ (since $|\\hat{m}_t / \\sqrt{\\hat{v}_t}| \\approx 1$). Balancing outward Pythagorean drift against inward decay yields a steady-state weight RMS $\\|W\\|_{\\mathrm{RMS}}^* \\propto \\sqrt{\\eta / \\lambda}$ (Kosson et al., 2024)—meaning weight decay in a Transformer acts primarily as an **effective learning-rate stabilizer** rather than a classical complexity regularizer! Observe also the critical batch-size trade-off $S_{\\min}(E) = S_0 (1 + B_{\\mathrm{noise}} / B)$: total tokens to reach loss $E$ is $D(B) = B \\cdot S_{\\min}(E) = S_0 (B + B_{\\mathrm{noise}})$, showing immediately that $B = B_{\\mathrm{noise}}$ is the exact knee of the compute-vs-steps Pareto frontier (halfway between minimum tokens and minimum serial steps).',
        'Check numerical precision and memory footprint of AdamW: storing FP32 master weights ($4N$ bytes), FP32 $m_t$ ($4N$ bytes), and FP32 $v_t$ ($4N$ bytes) alongside BF16 model weights ($2N$) and BF16/FP32 gradients ($2N$–$4N$) totals **$16N$–$18N$ bytes** of optimizer + weight memory! Never store $m_t$, $v_t$, or master weights in BF16 without stochastic rounding: when $\\eta_t = 10^{-4}$ and $|\\theta| \\approx 0.1$, the update $\\eta_t \\approx 10^{-4}$ is smaller than BF16’s ULP ($0.1 \\times 2^{-7} \\approx 7.8 \\times 10^{-4}$), so BF16 weight updates **round identically to zero** and training silently freezes! Keeping master weights, $m_t$, and $v_t$ in `torch.float32` (with $\\varepsilon = 10^{-8}$) eliminates precision stall completely.'
      ],
      resources: [
        {
          ref: 'pku_pdf_adaptive',
          note: 'Verify the exact step-size equilibrium formula $\\|W\\|^* \\propto \\sqrt{\\eta / \\lambda}$ and why Adam’s update norm is nearly constant per coordinate.'
        },
        {
          ref: 'pku_pdf_mixed',
          note: 'Review the FP32 master-weight rounding example proving why BF16 parameters stall once $|\\Delta \\theta| < \\frac{1}{2}\\mathrm{ULP}(\\theta)$.'
        },
        {
          ref: 'cs336_s1',
          note: 'Check Assignment 1’s exact `AdamW`, cosine schedule, and global L2 gradient clipping specifications and test tolerances.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'Loshchilov & Hutter (2017) separated weight decay from Adam’s adaptive denominator on image classification, setting the stage for GPT-3, Chinchilla, and Llama to standardize on AdamW + Cosine decay. For five years, Cosine decay was treated as an immovable axiom—even though Hoffmann et al. (2022, Chinchilla) proved that mis-matching Cosine horizon to token budget had warped Kaplan’s entire 2020 scaling law! Hu et al. (2024, MiniCPM) broke the Cosine monopoly with the **Warmup–Stable–Decay (WSD)** schedule, revealing a striking physical phenomenon: during the flat high-LR stable plateau, validation loss descends slowly and appears far worse than a mid-course Cosine curve, yet the instant LR begins decaying over the final 10–20% of steps, loss plunges vertically to match or beat Cosine.',
        'Recent 2024–2026 landscape analyses (Hägele et al., Wen et al., DeepSeek-V3) explain this WSD plunge geometrically as a "river–valley" loss landscape: high LR bounces rapidly *across* steep valley walls while sliding swiftly *along* the flat river floor; decaying LR simply drops the iterate down the valley walls into the riverbed! Yet two subtle tensions remain open: (1) decay-shape sensitivity—$1 - \\sqrt{t}$ decay ("cooldown") often outperforms linear or cosine decay during short 10% cooldowns by keeping LR higher slightly longer before a sharper drop; and (2) tuning **total decay mass** $\\sum_t \\eta_t \\lambda$ and Adam $\\beta_2$ consistently when scaling batch size $B$ across $10\\times$ ranges, where naive constant-$\\lambda$ scaling under-decays large batches.'
      ],
      paperGuides: {
        adamw: 'Read Section 2 (Decoupling Weight Decay from the Gradient-Based Update, Algorithm 2 comparing Adam+L2 vs. AdamW) and Section 3 (Proposition 1 proving L2 and weight decay are equivalent for SGD only, never for adaptive preconditioners). Scrutinize Section 4.1 on normalizing $\\lambda$ with total epoch/step count: note how decoupled $\\lambda$ interacts with LR schedule duration.',
        minicpm_wsd: 'Read Section 2.2 (WSD Learning Rate Scheduler, Figure 3–4 showing the flat stable plateau followed by the sharp decay plunge) and Section 2.3 (how WSD enables cheap multi-horizon scaling law sweeps by branching decay runs from one single stable trajectory). Scrutinize Figure 4 closely: examine whether the decay phase also switched data mixture (annealing) simultaneously with LR decay, and separate the pure LR-decay drop from the data-annealing drop!'
      },
      resources: [
        {
          ref: 'pku_llm',
          note: 'Review Lectures 8–9 on adaptive optimization, WSD river-valley geometry, and global gradient clipping.'
        },
        {
          ref: 'repo_nanogpt',
          note: 'Inspect `configure_optimizers` in `model.py` to see clean 2D-vs-1D parameter-group separation (`p.dim() >= 2` gets decay; 1D norms/biases get `0.0`).'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/optim/adamw_wsd.py`, implement `AdamW(torch.optim.Optimizer)` completely from scratch—never wrapping `torch.optim.AdamW`—and pair it with a helper `build_param_groups(model, weight_decay)` that cleanly partitions parameters into `decay` (`p.ndim >= 2`, or explicitly excluding tied/untied embeddings if testing non-decaying embeddings) and `no_decay` (`p.ndim < 2`: RMSNorm gains and any biases). Inside `step()`, always perform moment updates and weight updates under `@torch.no_grad()`, keeping `exp_avg` ($m_t$) and `exp_avg_sq` ($v_t$) in `torch.float32` regardless of whether model weights are BF16 or FP32.',
        'Watch two subtle numerical and algorithmic traps when implementing `AdamW` and `clip_grad_global_norm_`. First, **global L2 clipping must accumulate squared norms in `torch.float32`** across *all* trainable parameters jointly (`total_sq = sum(p.grad.detach().float().pow(2).sum())`) rather than clipping each tensor independently (per-tensor clipping changes the *direction* of the global gradient vector, whereas global clipping strictly rescales magnitude while preserving direction!). Second, check the exact order of operations for exact parity with `torch.optim.AdamW`: apply decoupled weight decay `p.mul_(1.0 - lr * wd)` (or `p.add_(p, alpha=-lr * wd)`), update `m = beta1 * m + (1 - beta1) * g`, `v = beta2 * v + (1 - beta2) * g * g`, compute `step_size = lr / (1 - beta1 ** step)` and `denom = (v.sqrt() / math.sqrt(1 - beta2 ** step)).add_(eps)`, then `p.addcdiv_(m, denom, value=-step_size)`.',
        'For `WSDScheduler`, implement explicit `(warmup_steps, stable_steps, decay_steps, decay_type in {"cosine", "linear", "1-sqrt"})` with a clean `.fork_decay(current_step, new_decay_steps)` helper so any saved plateau checkpoint can launch a short decay branch without altering code! Verify three mandatory unit invariants before touching GPU compute: (1) 100-step random-gradient parity with `torch.optim.AdamW` to `max_param_diff < 1e-6` in FP32; (2) exact `0.0` decay on 1D norm parameters; and (3) exact `||g_clipped||_2 == max_norm` within `1e-5` whenever raw gradient norm exceeds `max_norm`.'
      ],
      fullSnippet: `import math
import torch
from torch.optim import Optimizer


def clip_grad_global_norm_(params, max_norm: float, eps: float = 1e-6) -> float:
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = sum(g.detach().float().pow(2).sum() for g in grads)
    total_norm = float(total_sq.sqrt().item())
    scale = min(1.0, max_norm / (total_norm + eps))
    if scale < 1.0:
        for g in grads:
            g.mul_(scale)
    return total_norm


class AdamW(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p, dtype=torch.float32)
                    st["v"] = torch.zeros_like(p, dtype=torch.float32)
                st["step"] += 1
                t = st["step"]
                m, v = st["m"], st["v"]
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                # Apply decoupled weight decay + adaptive step in FP32
                p_f32 = p.float()
                if wd != 0.0:
                    p_f32.mul_(1.0 - lr * wd)
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                p_f32.addcdiv_(m, denom, value=-(lr / bc1))
                p.copy_(p_f32.to(p.dtype))
        return loss


class WSDScheduler:
    def __init__(self, max_lr: float, min_lr: float, warmup: int, stable: int, decay: int, mode: str = "1-sqrt"):
        self.max_lr, self.min_lr = max_lr, min_lr
        self.warmup, self.stable, self.decay, self.mode = warmup, stable, decay, mode

    def lr_at(self, step: int) -> float:
        if step < self.warmup:
            return self.max_lr * (step + 1) / max(1, self.warmup)
        if step < self.warmup + self.stable:
            return self.max_lr
        u = min(1.0, max(0.0, (step - self.warmup - self.stable) / max(1, self.decay)))
        if self.mode == "cosine":
            frac = 0.5 * (1.0 + math.cos(math.pi * u))
        elif self.mode == "linear":
            frac = 1.0 - u
        else:  # "1-sqrt" cooldown
            frac = 1.0 - math.sqrt(u)
        return self.min_lr + (self.max_lr - self.min_lr) * frac`,
      resources: [
        {
          ref: 'cs336_s1',
          note: 'Run Assignment 1’s exact `AdamW` and `gradient_clipping` unit tests against your from-scratch implementation.'
        },
        {
          ref: 'pku_pdf_adaptive',
          note: 'Double-check bias-correction formulas and decoupled weight decay placement (`p *= 1 - lr*wd`) in the lecture notes.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant on frozen `data_v1`: `ckpt_v0` (`25M` params), `30M` total training tokens, peak LR $\\eta_{\\max} = 10^{-3}$, `min_lr = 0.0`, `warmup = 5%`, `beta1 = 0.9, beta2 = 0.95, wd = 0.1, max_grad_norm = 1.0`, and identical data seed. Execute in sequence: (1) CPU parity test against `torch.optim.AdamW`; (2) train four schedule variants at `B = 32k` tokens/step: Constant LR, Cosine Decay (30M), WSD-Linear (75% stable + 25% linear decay), and WSD-`1-sqrt` (75% stable + 25% `1-sqrt` decay); (3) branch the 20M-token WSD stable checkpoint into a 10M-token decay branch *and* extend it cleanly to 40M tokens; (4) sweep batch size $B \\in \\{8\\text{k}, 32\\text{k}, 128\\text{k}\\}$ tokens/step at fixed token budget (or steps-to-target BPB) to fit the empirical $B_{\\mathrm{noise}}$ knee.',
        'At step 50, verify healthy warmup progression: `grad_norm` drops from initial `3–8` down toward `0.5–1.5`, clipped fraction stays `< 10%` after warmup, and parameter update-to-weight ratio `||ΔW|| / ||W||` hovers around `1e-3` to `5e-3`. During steps `100..750` (WSD stable plateau), expect WSD validation BPB to trail Cosine by `0.03–0.07` bits/byte—that is *healthy* river-valley behavior! The instant decay starts at step 750, WSD BPB should plunge vertically and tie or beat Cosine by step 937. A broken run either fails to decay (`min_lr` misconfigured, plateauing at Constant-LR loss) or forgets to scale `lr` on all param groups (leaving `no_decay` stuck at initial LR).'
      ],
      resources: [
        {
          ref: 'mit_1805',
          note: 'Estimate uncertainty bars on your empirical $B_{\\mathrm{crit}}$ knee by fitting the $S_0(1 + B_{\\mathrm{noise}}/B)$ curve across multiple target-BPB thresholds.'
        },
        {
          ref: 'jax_scaling_book',
          note: 'Compare your measured tokens-to-target vs steps-to-target curve against the canonical McCandlish critical-batch-size Pareto plot.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in LR-schedule and batch-size ablations is **comparing WSD against an under-decayed Cosine baseline or confounding WSD’s decay drop with Stage-2 data annealing**. In several 2024 tech reports, WSD’s final 15% decay phase simultaneously switched to higher-quality curated data while the Cosine baseline stayed on un-annealed data—attributing the entire data-annealing uplift to the LR schedule! Similarly, stopping Cosine at `min_lr = 0.1 * max_lr` while decaying WSD all the way to `0.0` hands WSD an unfair 0.02–0.04 BPB advantage purely from the lower terminal learning rate.',
        'In batch-size sweeps ($B \\in \\{8\\text{k}, 32\\text{k}, 128\\text{k}\\}$), an ICLR/NeurIPS reviewer immediately checks whether **LR, $\\beta_2$, and weight decay were adjusted for step-count halving**. Holding `lr` and `wd` constant while increasing $B$ by $16\\times$ cuts total optimizer steps $S$ by $16\\times$, slashing cumulative weight decay $(1 - \\eta\\lambda)^S$ and stretching the $\\beta_2$ token EMA window by $16\\times$—making large batches look artificially worse than the true noise-scale limit $B_{\\mathrm{crit}}$! A clean study holds data mixture strictly identical between Cosine and WSD, decays both to the exact same `min_lr`, and reports both *fixed-HP* and *step-matched $(\\eta, \\beta_2, \\lambda)$-tuned* curves across batch sizes.'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Audit your schedule comparison matrix to guarantee identical data shards and identical terminal `min_lr` across Cosine and WSD.'
        },
        {
          ref: 'pku_pdf_adaptive',
          note: 'Review the batch-size scaling rules for AdamW ($\\eta \\propto \\sqrt{B}$, $\\beta_2$ token-horizon invariance) before finalizing your $B_{\\mathrm{crit}}$ ablation.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day decoupled WSD × Data-Annealing factorial experiment inside `lmse-lab/` using `lmse/optim/adamw_wsd.py` and frozen `data_v1` to isolate how much of WSD’s final plunge comes from **LR decay** versus **Stage-2 high-quality data annealing**. Run the exact 2×2 matrix from one shared 22.5M-token WSD stable checkpoint (saving 75% of compute by branching!): (1) Stage-1 data + Flat LR, (2) Stage-1 data + `1-sqrt` Decay, (3) Stage-2 Anneal data + Flat LR, and (4) Stage-2 Anneal data + `1-sqrt` Decay for the final 7.5M tokens, plus a fast check of $\\beta_2 = 0.95$ vs $\\beta_2 = 0.99$ during decay.',
        'Pre-register your falsification criterion in `experiments/s07_wsd_factorial/README.md`: test whether LR decay and Stage-2 annealing are *super-additive* (synergy $> 0.015$ BPB beyond the sum of individual effects) or strictly *additive*, and measure whether `||ΔW|| / ||W||` drops cleanly by $10\\times$ during `1-sqrt` decay while $\\beta_2 = 0.99$ lags behind $\\beta_2 = 0.95$ on sharp cooldown responsiveness. Save the winning `WSDScheduler` + `AdamW` configuration into `lmse/optim/adamw_wsd.py` to power Session 8’s `trainer_v1`.'
      ],
      resources: [
        {
          ref: 'cs224n_proposal',
          note: 'Write down the 2×2 factorial hypothesis and expected synergy threshold before branching the 22.5M-token stable checkpoint.'
        },
        {
          ref: 'mit_1805',
          note: 'Check pairwise bootstrap intervals across the 4 branches so additive vs super-additive interaction is statistically substantiated.'
        }
      ]
    }
  },

  8: {
    stage1: {
      commentary: [
        'AdamW treats every neural network parameter as an isolated scalar coordinate, completely blind to the fact that Transformer projection weights $W \\in \\mathbb{R}^{m \\times n}$ are **linear operators** mapping $n$-dimensional activation spaces to $m$-dimensional output spaces. In practice, stochastic gradients and momentum matrices $M_t = U \\Sigma V^\\top$ in deep Transformers are severely ill-conditioned: the top 2–5 singular directions carry 90% of the Frobenius energy while dozens of orthogonal semantic subspaces receive tiny singular values and learn $50\\times$–$100\\times$ slower. Diagonal preconditioning (AdamW) cannot rotate into the singular basis of $M_t$, so it remains bottlenecked by matrix anisotropy.',
        '**Muon** (MomentUm Orthogonalized by Newton-Schulz; Jordan et al., 2024; scaled to 16B+ LLMs by Moonshot AI, Liu et al., 2025) resolves this from first principles via **non-Euclidean steepest descent**. Asking for the matrix update $\\Delta W$ that minimizes the first-order Taylor loss $\\langle M_t, \\Delta W \\rangle$ subject to an operator-norm (spectral norm) trust region $\\|\\Delta W\\|_2 \\le \\eta$ (which guarantees bounded $\\Theta(1)$ RMS activation change $\\|\\Delta W x\\|_{\\mathrm{RMS}}$ for unit-RMS inputs!) yields a closed-form optimal direction: the **matrix sign / polar factor** $\\operatorname{msign}(M_t) = U V^\\top$. Replacing every nonzero singular value $\\sigma_i$ with $1$ instantaneously equalizes learning speed across all matrix directions—and approximating $U V^\\top$ via 5 steps of a tuned quintic Newton-Schulz polynomial runs entirely in blazing-fast BF16 Tensor Core GEMMs with $< 2\\%$ FLOP overhead.',
        'At the same time, real pretraining runs fail far more often from **engineering non-determinism and undiagnosed loss spikes** than from optimizer theory. Checkpointing only `model.state_dict()` destroys exact trajectory reproducibility because optimizer moments, LR step counters, data-loader cursors, and CUDA/NumPy RNG states reset on restart—creating invisible loss kinks whenever a job is preempted. Worse, late-stage loss spikes in BF16 (studied deeply in OLMo-2, 2024/2025) rarely occur without warning: they are preceded 50–200 steps earlier by rising `max_attn_logit`, exploding layerwise `||ΔW|| / ||W||`, or silent weight-norm drift. Combining Muon with a strictly deterministic Markov `ResumableTrainer` and per-layer spike forensics completes `trainer_v1` for all of Act I.'
      ],
      resources: [
        {
          ref: 'repo_modded_nanogpt',
          note: 'Read the canonical `zeropower_via_newtonschulz5` and `Muon` optimizer implementation directly in `train_gpt.py`.'
        },
        {
          ref: 'pku_pdf_adaptive',
          note: 'Contrast coordinate-wise preconditioning (AdamW) against spectral/matrix preconditioning geometry in Kun Yuan’s optimization slides.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Derive the exact variational identity $\\operatorname{argmax}_{\\|\\Delta W\\|_2 \\le 1} \\langle -M_t, \\Delta W \\rangle = -U V^\\top = -\\operatorname{msign}(M_t)$ using von Neumann’s trace inequality: for $M_t = U \\Sigma V^\\top$ with singular values $\\sigma_1 \\ge \\dots \\ge \\sigma_r \\ge 0$ and any $\\Delta W$ with singular values $s_i \\le 1$, we have $\\langle M_t, -\\Delta W \\rangle \\le \\sum_{i=1}^r \\sigma_i s_i \\le \\sum_{i=1}^r \\sigma_i = \\|M_t\\|_*$ (the nuclear norm). Equality is attained uniquely when every $s_i = 1$ aligned with $(u_i, v_i)$, i.e., $-\\Delta W = U V^\\top$! Geometrically, whereas AdamW’s $\\ell_\\infty$ steepest descent moves toward a hypercube corner ($\\operatorname{sign}(M_t)$ entrywise), Muon’s spectral-norm steepest descent moves onto the **Stiefel manifold** of semi-orthogonal matrices.',
        'Now trace the 5-step quintic **Newton-Schulz iteration** $X_0 = M_t / (\\|M_t\\|_F + \\varepsilon)$, $X_{k+1} = a X_k + b (X_k X_k^\\top) X_k + c (X_k X_k^\\top)^2 X_k$ with $(a, b, c) = (3.4445, -4.7750, 2.0315)$. Because $X_k$ only undergoes odd powers of $X_k X_k^\\top$, its singular vectors $(U, V)$ stay *strictly invariant* across every iteration while each singular value evolves independently under the scalar odd polynomial $\\phi(s) = a s + b s^3 + c s^5$. Dividing by $\\|M_t\\|_F$ guarantees all initial singular values $s_i^{(0)} \\in [0, 1]$ (since $\\|M_t\\|_2 \\le \\|M_t\\|_F$). Why pick $(3.4445, -4.7750, 2.0315)$ instead of the classical exact-convergence cubic $(1.5, -0.5, 0)$? Classical Newton-Schulz has slope $1.5$ at $0$, requiring 15+ iterations to lift tiny singular values $s = 0.01$; the tuned quintic has huge slope $a = 3.4445$ near $0$ and oscillates harmlessly inside $[0.85, 1.15]$ after just 5 steps—empirically matching exact SVD polar orthogonalization for optimization while costing only $5$ BF16 matmuls ($O(m^2 n)$ FLOPs when $m \\le n$; always transpose tall matrices so $X X^\\top$ is the smaller $\\min(m,n) \\times \\min(m,n)$ Gram matrix!).',
        'Two scaling details are mathematically mandatory for rectangular weights $W \\in \\mathbb{R}^{m \\times n}$ ($m = d_{\\mathrm{out}}, n = d_{\\mathrm{in}}$) and mixed precision: (1) **RMS-to-RMS aspect-ratio scaling**: $U V^\\top$ has Frobenius norm $\\sqrt{\\min(m, n)}$, so its entrywise RMS is $1 / \\sqrt{\\max(m, n)}$ and its induced RMS-to-RMS operator gain on $x \\in \\mathbb{R}^n$ is $\\sqrt{n / m}$; multiplying Muon’s update by $\\sqrt{\\max(1, m/n)}$ (or Moonshot’s $0.2 \\sqrt{\\max(m, n)}$ when matching AdamW’s $\\approx 0.2$ update RMS!) keeps layerwise feature updates $\\|\\Delta W x\\|_{\\mathrm{RMS}}$ scale-matched across QKV, O, and SwiGLU projections; (2) **strictly exclude 1D norms, embeddings, and the LM head from Muon**—routing them to internal AdamW—because embeddings are sparse one-hot lookup tables whose rows should never be globally orthogonalized against unseen tokens.'
      ],
      resources: [
        {
          ref: 'repo_modded_nanogpt',
          note: 'Verify the exact quintic coefficients `(3.4445, -4.7750, 2.0315)`, transpose guard (`if G.size(0) > G.size(1): X = X.T`), and aspect-ratio scaling.'
        },
        {
          ref: 'pku_pdf_mixed',
          note: 'Check why Newton-Schulz stays stable in BF16 (because $X_0$ is Frobenius-normalized to $\\le 1$ and polynomial evaluations stay in $[-1.2, 1.2]$).'
        },
        {
          ref: 'thu_a2',
          note: 'Consult Tsinghua Assignment 2 on pretraining systems, resumable training state, and gradient/activation norm diagnostics.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'For nearly a decade after Kingma & Ba (2014), second-order and matrix-aware optimizers (K-FAC, Shampoo, SOAP) promised superior token efficiency over AdamW yet struggled in production LLMs due to massive $O(d^2)$ preconditioner memory, fragile matrix inversions in FP32, and wall-clock communication overhead. Jordan et al.’s Muon and Moonshot AI’s **Muon is Scalable for LLM Training** (Liu et al., 2025) cracked that barrier: Muon requires *zero* second-moment buffer (cutting optimizer state memory in half relative to AdamW on hidden 2D layers!), runs entirely in BF16 matmuls, and demonstrated $\\sim 2\\times$ compute efficiency over tuned AdamW on a 16B MoE ("Moonlight") once paired with decoupled weight decay and aspect-ratio RMS matching.',
        'Simultaneously, **OLMo-2** (AI2, 2024/2025) exposed the dark side of multi-trillion-token training stability: even with AdamW, subtle interactions between residual norm growth, unbounded attention logits, and decaying/noisy embeddings cause catastrophic late-stage loss spikes that historically forced frontier labs to manually rewind checkpoints and skip batches. OLMo-2’s forensic ablations proved that combining QK-Norm, Reordered Norm (Peri-LN), z-loss, and non-decaying embeddings virtually eliminates spikes—yet an open 2025–2026 frontier tension lies at the intersection of both papers: Muon’s aggressive amplification of tiny singular values can accelerate attention-logit growth ("Muon exploding attention logits"), prompting Kimi K2’s QK-Clip and ongoing research into combining Muon with QK-Norm and cautious sign-masking.'
      ],
      paperGuides: {
        muon: 'Read Section 2 (Scaling Muon: adding decoupled weight decay and matching update RMS via $0.2 \\sqrt{\\max(A, B)}$ so Muon shares AdamW’s LR/WD grid cleanly) and Section 3 (Moonlight 3B/16B MoE scaling curves, Figure 1 & Table 1 showing ~2x sample efficiency vs AdamW). Scrutinize Section 2.1 on why vanilla Muon without weight decay experienced unbounded weight-norm growth over multi-trillion-token horizons, and check how Muon’s Distributed ZeRO-1 communication interacts with Newton-Schulz.',
        olmo2_stability: 'Read Section 2.2 (Architecture Stability Interventions: Reordered Norm, QK-Norm, Z-Loss, Non-Decaying Embeddings, and Initialization) and Section 2.3 (Figures 2–4 showing gradient-norm and loss-spike histograms before vs. after each intervention). Scrutinize Figure 3 closely to separate *which* single intervention eliminated acute gradient spikes (QK-Norm + Reordered Norm) versus which prevented slow late-stage drift.'
      },
      resources: [
        {
          ref: 'repo_modded_nanogpt',
          note: 'Track the speedrun changelog documenting how Muon + QK-Norm + cautious/decoupled decay drove GPT-2 (124M) training time down by >10x.'
        },
        {
          ref: 'cs336_s1',
          note: 'Review the Assignment 1 checkpointing specification ensuring model, optimizer, scheduler, and RNG states serialize atomically.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/optim/muon.py`, build `Muon` as a hybrid optimizer managing two clean parameter partitions internally: (1) all hidden 2D weight matrices (`p.ndim == 2` and *not* `embed_tokens` or `lm_head`) receive Nesterov momentum (`buf = beta * buf + (1 - beta) * g`, `update = g * (1 - beta) + buf * beta` or standard momentum), 5-step BF16 Newton-Schulz orthogonalization, Moonshot RMS aspect-ratio factor `0.2 * math.sqrt(max(m, n))` (when matching AdamW LR) or `math.sqrt(max(1.0, m / n))`, and decoupled weight decay; (2) embeddings, `lm_head`, and 1D RMSNorm gains are automatically routed to an internal `AdamW` group with their own tunable `adamw_lr`. Keep a unit assertion that `embed_tokens` and `lm_head` NEVER enter Newton-Schulz even though they are 2D!',
        'In `lmse/train/trainer.py`, implement `ResumableTrainer` as a pure Markov state machine: every checkpoint saves `{step, model, optimizer, scheduler_step, mixer_state, py_rng, np_rng, torch_cpu_rng, torch_cuda_rng}` atomically (write to `.tmp` then `os.replace` so a crash mid-write never corrupts the last good checkpoint). Instrument live **spike forensics** every $k$ steps without triggering heavy GPU–CPU syncs every microbatch: log `ce_loss`, `z_loss`, `grad_norm`, per-layer `weight_rms`, per-layer `update_rms / weight_rms`, and hook-captured `max_attn_logit` into a JSONL telemetry ledger.',
        'Beware three classic bugs in Muon and resumable training. First, **forgetting the transpose guard** (`if G.size(0) > G.size(1): X = X.T`) in `zeropower_via_newtonschulz5`: on a `4d × d` SwiGLU up-projection, computing `X @ X.T` without transposing builds a `16×` larger `(4d, 4d)` Gram matrix instead of `(d, d)`, blowing up both memory and wall-clock time! Second, **dividing by zero** on an all-zero momentum buffer: always add `1e-7` inside `X / (X.norm() + 1e-7)`. Third, **testing restart invariance only via scalar loss**: two broken restarts can have similar loss while reading completely different tokens! Assert exact bit-level parity of *both* the next batch token IDs and model parameters (`max_param_diff == 0.0` on CPU, `< 1e-5` under CUDA deterministic flags) between an uninterrupted 1,000-step run and a run interrupted at step 500 and resumed.'
      ],
      fullSnippet: `import math
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    # Normalize spectral norm <= ||X||_F <= 1 so quintic polynomial stays contractive
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T                               # (min(m,n), min(m,n)) small Gram matrix
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if transposed else X).to(G.dtype)


class Muon(Optimizer):
    """Muon for hidden 2D matrices + decoupled weight decay + RMS aspect-ratio matching."""

    def __init__(
        self,
        muon_params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        rms_match: bool = True,
    ):
        defaults = dict(
            lr=lr, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, weight_decay=weight_decay, rms_match=rms_match,
        )
        super().__init__(muon_params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, beta = group["lr"], group["momentum"]
            nesterov, ns_steps = group["nesterov"], group["ns_steps"]
            wd, rms_match = group["weight_decay"], group["rms_match"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                assert p.ndim == 2, "Muon only updates hidden 2D matrices; route 1D/embed to AdamW"
                g = p.grad.float()
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(beta).add_(g, alpha=1.0 - beta)
                upd_in = g.lerp(buf, beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(upd_in, steps=ns_steps)
                # Match AdamW ~0.2 update RMS across rectangular matrices (Moonshot scaling)
                m, n = p.shape
                scale = 0.2 * math.sqrt(max(m, n)) if rms_match else math.sqrt(max(1.0, m / n))
                p_f32 = p.float()
                if wd != 0.0:
                    p_f32.mul_(1.0 - lr * wd)
                p_f32.add_(orth.float(), alpha=-lr * scale)
                p.copy_(p_f32.to(p.dtype))
        return loss`,
      resources: [
        {
          ref: 'repo_modded_nanogpt',
          note: 'Cross-check your Nesterov momentum formula (`g.lerp(buf, beta)`) and `Muon` hyperparameter defaults against the speedrun reference.'
        },
        {
          ref: 'pytorch_prof',
          note: 'Profile one optimizer step to measure the exact millisecond cost of 5-step BF16 Newton-Schulz relative to forward+backward.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant on frozen `data_v1`: `ckpt_dense` architecture (`~35M` params, `L=8, d=512, H=8`, Pre-Norm + QK-Norm), `50M` total tokens, WSD schedule (5% warmup, 75% stable, 20% `1-sqrt` decay), and identical data seed. Execute in exact order: (1) run the Newton-Schulz polar unit check (singular values of `X_5` on a random $64 \\times 32$ matrix lie in `[0.7, 1.3]`, inner product `<X_5, M> > 0`) and the 500→1000 step exact restart invariance test on `ResumableTrainer`; (2) tune AdamW baseline LR (`{6e-4, 1.2e-3}`) and Muon LR independently (`{0.01, 0.02}` without RMS-match, or `{1e-3, 2e-3}` with `0.2 * sqrt(max(m, n))` RMS-match, keeping embeddings/head on AdamW at `1e-3`); (3) train full 50M-token `ckpt_dense_adamw` vs `ckpt_dense` (Muon); (4) run the deliberate 5× LR spike injection at step 800 both *with* and *without* QK-Norm/z-loss.',
        'Inspect step-50 telemetry carefully: healthy Muon shows `update_rms / weight_rms` tightly uniform across QKV, O, and SwiGLU layers (`~2e-3` to `5e-3`), smooth validation BPB descent already pulling `0.02–0.05` bits/byte ahead of AdamW by 10M tokens, and optimizer step overhead `< 5%` of total step wall-clock time. During the deliberate 5× LR spike test at step 800, inspect the forensics ledger over steps `790..850`: without QK-Norm/z-loss, `max_attn_logit` spikes above `30–80` and `grad_norm` jumps $10\\times$ before validation BPB shoots up; with QK-Norm + z-loss, `max_attn_logit` stays bounded and loss recovers cleanly within 20–50 steps. Save `trainer_v1` and `ckpt_dense` as the permanent dense baseline for Week 5.'
      ],
      resources: [
        {
          ref: 'thu_a2',
          note: 'Follow Assignment 2’s training-telemetry checklist (logging wall-clock tokens/sec alongside step loss so optimizer overhead is transparently accounted for).'
        },
        {
          ref: 'mit_1805_studio',
          note: 'Compare final held-out per-document BPB between `ckpt_dense` (Muon) and `ckpt_dense_adamw` with paired bootstrap intervals.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in optimizer papers (Muon, Sophia, Lion, SOAP) is **hyperparameter transfer bias combined with token-only vs. wall-clock accounting**. Because Muon’s natural learning rate (especially without Moonshot’s $0.2\\sqrt{\\max(m,n)}$ scaling) differs by $10\\times$–$20\\times$ from AdamW, evaluating AdamW at a suboptimal default LR (`3e-4`) while tuning Muon’s LR and weight decay creates illusory 2× efficiency wins! Even when both optimizers are tuned on *tokens*, a systems-savvy OSDI/ICLR reviewer immediately asks: what is the **wall-clock time-to-target-BPB** including Newton-Schulz overhead, and did you compare at the end of a *fully decayed* WSD/Cosine schedule rather than mid-plateau (where Muon’s higher effective step size temporarily leads)?',
        'A second frequent confound in Muon evaluations is **mis-handling the hybrid AdamW parameter group** (embeddings, `lm_head`, 1D norms): at small 25M–50M scale, the embedding + unembedding tables represent 30–50% of total parameters, so tuning `adamw_lr` on the embedding group can easily swing final BPB by `0.05` bits/byte—masking or exaggerating Muon’s actual gain on hidden 2D layers! A bulletproof rebuttal reports: (1) independent LR sweeps for both AdamW and Muon (sharing the exact same tuned embedding `adamw_lr`), (2) final *post-decay* validation BPB plotted against *both* tokens and GPU wall-clock seconds, and (3) memory footprint comparison verifying Muon’s lower optimizer state memory.'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Use the baseline-tuning checklist to verify both AdamW and Muon received equal LR-search budgets before claiming compute speedups.'
        },
        {
          ref: 'pytorch_prof',
          note: 'Attach a PyTorch Profiler breakdown separating forward/backward GEMM time from Newton-Schulz optimizer step time.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day Muon refinement prototype inside `lmse-lab/` testing two low-overhead modifications inside `lmse/optim/muon.py`: (A) **3-step vs. 5-step Newton-Schulz** (`ns_steps in {3, 5}`) to measure the exact compute-vs-orthogonality Pareto knee, and (B) **Cautious Muon** (masking orthogonalized update coordinates whose sign disagrees with the current raw gradient: `mask = (orth * g > 0).float()`, rescaled by `mask.numel() / mask.sum().clamp_min(1.0)` so expected step magnitude stays unchanged, preventing momentum overshoot during sudden batch anomalies).',
        'Pre-register your falsification criterion in `experiments/s08_muon_variants/README.md`: 3-step NS is viable if it cuts optimizer step latency by $\\ge 30\\%$ while retaining $\\ge 95\\%$ of 5-step Muon’s BPB advantage over AdamW on 50M tokens of `data_v1`; Cautious Muon is supported if it lowers validation BPB *or* reduces peak `grad_norm` overshoot by $\\ge 25\\%$ during the step-800 5× LR spike test without slowing normal convergence; it is falsified if sign-masking breaks the semi-orthogonal Stiefel geometry of `orth` and degrades BPB toward AdamW.'
      ],
      resources: [
        {
          ref: 'repo_modded_nanogpt',
          note: 'Check recent optimizer experiments in the repository’s commit log to compare `ns_steps` trade-offs at small-to-medium scale.'
        },
        {
          ref: 'cs224n_proposal',
          note: 'Pre-register the exact 3-seed compute budget and falsification metrics before launching the Muon ablation.'
        }
      ]
    }
  },

  9: {
    stage1: {
      commentary: [
        'During autoregressive LLM decoding, the hardware bottleneck flips completely from compute to **HBM memory bandwidth**. Generating a single token at batch size $B$ and context length $T$ performs $2 N_{\\mathrm{active}} B$ FLOPs on the weights and $4 n_l H d_h B T$ FLOPs on attention—while streaming the *entire* model weights ($2N$ bytes) and the *entire* historical KV cache ($4 n_l H_{kv} d_h B T$ bytes in BF16) from HBM into SRAM! Because each cached key/value element participates in only $\\sim 2$ FLOPs per query group, decode attention has arithmetic intensity $O(1)$ FLOPs/byte (compared to an H100’s compute-to-bandwidth ridge point of $\\sim 295$ FLOPs/byte!). At long context ($T = 32\\text{k}$–$128\\text{k}$) and large serving batch sizes, KV-cache capacity and bandwidth—*not* parameter count—strictly cap maximum concurrency and throughput.',
        'Standard Multi-Head Attention (MHA) stores independent $K$ and $V$ vectors for every query head, consuming $2 n_l H d_h$ scalars per token. Multi-Query Attention (MQA, Shazeer 2019) collapsed all heads to a single shared KV head ($H_{kv}=1$), slashing cache by $H\\times$ at the cost of measurable quality and retrieval degradation. Grouped-Query Attention (GQA, Ainslie et al., 2023; adopted in Llama-3 and Qwen3) interpolated smoothly by sharing $G$ KV heads across $H$ query heads—cutting cache by $H/G$, yet still facing a hard linear expressivity ceiling: every $2\\times$ cache cut halves the number of distinct key/value subspaces.',
        '**Multi-Head Latent Attention (MLA)** (DeepSeek-V2, 2024; DeepSeek-V3, 2024) breaks the GQA Pareto frontier via **low-rank joint KV compression + algebraic matrix absorption**. Instead of caching expanded per-head keys and values, MLA projects $h_t$ into a single compressed latent vector $c_t^{KV} = W^{DKV} h_t \\in \\mathbb{R}^{d_c}$ ($d_c \\ll H d_h$) and reconstructs full multi-head $K, V$ via up-projections $W^{UK}, W^{UV}$. Naively caching $c_t^{KV}$ would still require reconstructing huge $K, V$ tensors every decode step unless $W^{UK}$ and $W^{UV}$ can be folded directly into $W^Q$ and $W^O$! Why does naive RoPE sabotage that fold? Because RoPE injects a position-dependent rotation $R_{n-m}$ right between $W^Q$ and $W^{UK}$, which does not commute with $W^{UK}$. DeepSeek’s **Decoupled RoPE** cleanly resolves the obstruction by keeping content heads position-free (fully absorbable into $c_t^{KV}$) while attaching a tiny shared rotary key $k_t^R \\in \\mathbb{R}^{d_r}$, cutting KV cache by $> 90\\%$ while matching or beating full MHA.'
      ],
      resources: [
        {
          ref: 'pku_pdf_memory',
          note: 'Review the KV-cache sizing formulas and decode-time HBM bandwidth bottleneck calculations for MHA vs GQA.'
        },
        {
          ref: 'lilian_inference',
          note: 'Read the KV-cache memory & arithmetic-intensity section explaining why autoregressive decoding is strictly memory-bandwidth bound.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Trace every matrix dimension in MLA: from hidden state $h_t \\in \\mathbb{R}^d$, down-project to the shared KV latent $c_t^{KV} = \\mathrm{RMSNorm}(W^{DKV} h_t) \\in \\mathbb{R}^{d_c}$ (typically $d_c = 4 d_h$) and optionally query latent $c_t^Q = \\mathrm{RMSNorm}(W^{DQ} h_t) \\in \\mathbb{R}^{d_q}$ (saving activation memory during training). During **training and prefill** (compute-bound, standard FlashAttention path), materialize per-head no-RoPE content keys $k_{t,h}^C = W_h^{UK} c_t^{KV} \\in \\mathbb{R}^{d_h}$ and values $v_{t,h}^C = W_h^{UV} c_t^{KV} \\in \\mathbb{R}^{d_h}$ alongside decoupled RoPE queries $q_{t,h}^R = \\mathrm{RoPE}(W_h^{QR} c_t^Q) \\in \\mathbb{R}^{d_r}$ and one *shared* RoPE key $k_t^R = \\mathrm{RoPE}(W^{KR} h_t) \\in \\mathbb{R}^{d_r}$ (broadcast across all $H$ heads!). Concatenate $q_{t,h} = [q_{t,h}^C; q_{t,h}^R]$ and $k_{t,h} = [k_{t,h}^C; k_t^R]$ of head dimension $d_h + d_r$, scaling dot products by $1 / \\sqrt{d_h + d_r}$.',
        'Now derive **exact Decode Matrix Absorption** algebraically, term by term: the attention score between query $t$ and cached token $j$ splits additively as $(q_{t,h}^C)^\\top (W_h^{UK} c_j^{KV}) + (q_{t,h}^R)^\\top k_j^R = \\big((W_h^{UK})^\\top q_{t,h}^C\\big)^\\top c_j^{KV} + (q_{t,h}^R)^\\top k_j^R$. Defining absorbed query $\\tilde{q}_{t,h}^C = (W_h^{UK})^\\top q_{t,h}^C \\in \\mathbb{R}^{d_c}$ lets every head attend *directly* against the single cached latent $c_j^{KV}$! For values, linearity of the weighted sum gives $o_{t,h} = \\sum_j p_{tj,h} (W_h^{UV} c_j^{KV}) = W_h^{UV} \\big(\\sum_j p_{tj,h} c_j^{KV}\\big)$: first aggregate the latent $u_{t,h} = \\sum_j p_{tj,h} c_j^{KV} \\in \\mathbb{R}^{d_c}$, then project $W_h^O (W_h^{UV} u_{t,h}) = (W_h^O W_h^{UV}) u_{t,h}$ once for the single decode token! Total KV cache collapses to just $n_l (d_c + d_r)$ scalars per token—independent of the number of heads $H$!',
        'Analyze the **prefill vs. decode compute-bandwidth trade-off** and numerical precision: in absorbed decode, computing $(\\tilde{q}_{t,h}^C)^\\top c_j^{KV}$ runs a dot product of dimension $d_c + d_r$ (e.g., $512 + 64 = 576$, larger than $d_h = 128$!) across all $H$ heads—which *increases* per-token attention FLOPs by $d_c / d_h \\approx 4\\times$, yet because decode is massively memory-bandwidth bound, slashing HBM KV reads by $10\\times$–$15\\times$ yields a huge net wall-clock speedup (especially in Hopper FlashMLA). During long-prompt *prefill* (which is compute-bound!), paying $4\\times$ extra attention FLOPs would slow prefill down, so production systems run the **materialized** `(d_h + d_r)` FlashAttention path during prefill while storing *only* `(c_kv, k_rope)` into the KV cache, then switch seamlessly to the **absorbed** path for decode. Keep inner softmax and latent RMSNorm in FP32 so materialized vs. absorbed FP32 logits agree to `< 1e-5`.'
      ],
      resources: [
        {
          ref: 'deepseek_v3',
          note: 'Study Section 2.1 (Equations 1–11 and Figure 2) for the exact MLA projection dimensions, latent RMSNorms, and decoupled RoPE concatenation.'
        },
        {
          ref: 'repo_flash_mla',
          note: 'Inspect the README and head-dimension layout (`d_c=512, d_r=64`) to see how Hopper decode kernels exploit absorbed MLA as a single multi-query attention over `[c_kv; k_rope]`.'
        },
        {
          ref: 'horace_brrr',
          note: 'Connect MLA’s higher-FLOP / lower-HBM-byte absorbed decode directly to Horace He’s roofline analysis of bandwidth-bound kernels.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'Ainslie et al. (2023, GQA) showed that uptraining MHA checkpoints into shared-KV head groups rescues nearly all MHA quality while cutting decode KV cache $4\\times$–$8\\times$, making GQA the default workhorse in Llama-3, Gemma-2/3, and Qwen3. DeepSeek-V2 (2024) and DeepSeek-V3 (2024) overturned the assumption that KV compression must sacrifice head expressivity: by decoupling *cached state dimension* ($d_c + d_r$) from *attention head count* ($H = 128$), MLA achieves smaller KV cache than GQA-2 (and comparable to MQA-2.25) while empirically *outperforming* full MHA on pretraining validation loss.',
        'Yet critical research questions remain unresolved in 2025–2026: (1) **where does MLA’s validation-loss advantage over MHA actually come from?** When DeepSeek-V2 compares MLA against MHA, MLA introduces extra bottleneck linear layers ($W^{DKV}, W^{UK}, W^{UV}, W^{DQ}, W^{UQ}$) and intermediate RMSNorms—independent controlled ablations must isolate whether low-rank regularization, extra depth/parameters, or decoupled RoPE drives the quality gain; and (2) **GQA vs. MLA under modern serving constraints**: while MLA shines at massive batch/long-context decode on Hopper GPUs with custom FlashMLA kernels, standard GQA still enjoys simpler FlashAttention-3 prefill, trivial cross-layer KV sharing (YOCO / CLA), and lower decode FLOPs on smaller edge GPUs where absorbed $d_c$-wide GEMVs can hit compute ceilings.'
      ],
      paperGuides: {
        gqa: 'Read Section 2 (Multi-Query vs Grouped-Query Attention and mean-pooling checkpoint conversion, Figure 1–2) and Section 3.2 (Table 1 & Figure 3 showing the quality vs. inference-latency Pareto curve across MHA, GQA-8, and MQA). Scrutinize Figure 3 closely: observe why an $8\\times$ reduction in KV cache yields much less than an $8\\times$ end-to-end speedup due to Amdahl’s Law (FFN weight reads + projection overhead).',
        deepseek_v2: 'Read Section 2.1 (Multi-Head Latent Attention, Eqs. 9–19, Figure 2) and Section 3.1.2 (Table 1 comparing KV cache per token across MHA, GQA, MQA, and MLA; Table 9 ablating MLA vs MHA/GQA at 7B/16B scale). Scrutinize Table 9 carefully: verify whether total *non-embedding parameters* and *training FLOPs* were strictly matched between MHA, GQA, and MLA, and inspect the appendix note on why absorbing $W^{UK}$ and $W^{UV}$ turns MLA decode into an MQA-like single shared KV vector of width $d_c + d_r$.'
      },
      resources: [
        {
          ref: 'pku_pdf_infer',
          note: 'Review the KV-cache memory & decoding-roofline slides comparing MHA, GQA, and MLA bytes-per-token at 32k–128k context.'
        },
        {
          ref: 'jax_scaling_book',
          note: 'Check the inference-arithmetic-intensity chapter to calculate exact batch-size thresholds where decode shifts from memory-bound to compute-bound.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/model/mla.py`, implement `MultiHeadLatentAttention(SequenceMixer)` plugging seamlessly into Week 2’s `TransformerLM` without changing a single line of `TransformerBlock`! Track tensor shapes cleanly: input `x` has shape `(B, T, d_model)`. Compute `c_kv = self.kv_norm(self.w_dkv(x))` of shape `(B, T, d_c)` and shared rotary key `k_rope = apply_rope(self.w_kr(x).view(B, T, 1, d_r).transpose(1, 2), cos, sin)` of shape `(B, 1, T, d_r)`. Always cache strictly `(c_kv, k_rope)`—so cached memory is *provably* `B * T * (d_c + d_r) * dtype_bytes` per layer!',
        'Implement both execution paths inside `forward`: (1) **Materialized path** (`T > 1`, training and prefill): up-project `k_c = self.w_uk(c_kv)` to `(B, H, T, d_h)` and `v_c = self.w_uv(c_kv)` to `(B, H, T, d_h)`, concatenate `q = [q_c, q_r]` and `k = [k_c, k_rope.expand(-1, H, -1, -1)]` to `(B, H, T, d_h + d_r)`, run standard causal scaled dot-product attention (`scale = 1 / sqrt(d_h + d_r)`), and project via `w_o`; (2) **Absorbed decode path** (`T == 1` with `kv_cache`): reshape `w_uk.weight` as `(H, d_h, d_c)`, compute absorbed query `q_abs = torch.einsum("bhtd,hdc->bhtc", q_c, w_uk_h)` of shape `(B, H, 1, d_c)`, attend directly against cached `c_kv_all` `(B, 1, Tk, d_c)` plus `q_r @ k_rope_all.T` (using the exact same `scale = 1 / sqrt(d_h + d_r)`!), aggregate latent values `u = probs @ c_kv_all` of shape `(B, H, 1, d_c)`, then apply `w_uv` and `w_o` (or pre-fused `W_o_uv = einsum("ohd,hdc->ohc", ...)` once outside the loop!).',
        'Two subtle bugs break exact materialized-vs-absorbed parity. First, **forgetting the `kv_norm` ordering**: `c_kv` MUST be cached *after* `self.kv_norm` (`RMSNorm(d_c)`), because `w_uk` and `w_uv` act linearly on the *normalized* latent; caching pre-norm latents breaks absorption! Second, **mismatching the softmax scale**: in the absorbed path, the dot product sums a `d_c`-dim latent product and a `d_r`-dim RoPE product, yet the mathematical softmax scale is STILL `1 / math.sqrt(d_h + d_r)` (NOT `1 / math.sqrt(d_c + d_r)`!), because algebraically $\\tilde{q}^C \\cdot c^{KV} \\equiv q^C \\cdot k^C$. Verify this immediately with a strict FP32 equivalence test comparing materialized full-sequence output against step-by-step absorbed decode (`max_abs_diff < 1e-5` on both random and trained weights!).'
      ],
      fullSnippet: `import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from lmse.model.attention import RMSNorm, SequenceMixer


def _rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class MultiHeadLatentAttention(SequenceMixer):
    def __init__(self, d_model: int, n_heads: int, d_c: int, d_r: int, d_q: int | None = None):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d_model // n_heads
        self.d_c, self.d_r = d_c, d_r
        self.d_q = d_q or (2 * d_c)
        self.scale = 1.0 / math.sqrt(self.d_h + self.d_r)

        self.w_dq = nn.Linear(d_model, self.d_q, bias=False)
        self.q_norm = RMSNorm(self.d_q)
        self.w_uq = nn.Linear(self.d_q, n_heads * self.d_h, bias=False)
        self.w_qr = nn.Linear(self.d_q, n_heads * d_r, bias=False)

        self.w_dkv = nn.Linear(d_model, d_c, bias=False)
        self.kv_norm = RMSNorm(d_c)
        self.w_uk = nn.Linear(d_c, n_heads * self.d_h, bias=False)
        self.w_uv = nn.Linear(d_c, n_heads * self.d_h, bias=False)
        self.w_kr = nn.Linear(d_model, d_r, bias=False)
        self.o_proj = nn.Linear(n_heads * self.d_h, d_model, bias=False)

    def forward(self, x, cos_sin=None, kv_cache=None, attn_mask=None, use_absorbed: bool = False):
        B, T, _ = x.shape
        H, dh, dc, dr = self.n_heads, self.d_h, self.d_c, self.d_r
        c_q = self.q_norm(self.w_dq(x))
        q_c = self.w_uq(c_q).view(B, T, H, dh).transpose(1, 2)
        q_r = self.w_qr(c_q).view(B, T, H, dr).transpose(1, 2)

        c_kv = self.kv_norm(self.w_dkv(x))                       # (B, T, d_c) cached!
        k_r = self.w_kr(x).view(B, T, 1, dr).transpose(1, 2)     # (B, 1, T, d_r) cached!
        if cos_sin is not None:
            cos, sin = cos_sin  # shape broadcastable to (..., T, d_r // 2)
            q_r, k_r = _rope_half(q_r, cos, sin), _rope_half(k_r, cos, sin)

        if kv_cache is not None:
            c_kv = torch.cat([kv_cache[0], c_kv], dim=1)
            k_r = torch.cat([kv_cache[1], k_r], dim=2)
        new_cache = (c_kv, k_r)
        Tk = c_kv.size(1)

        if use_absorbed and T == 1:
            # Absorb W_uk into q_c and aggregate cached c_kv directly (zero K/V expansion!)
            w_uk_h = self.w_uk.weight.view(H, dh, dc)            # (H, d_h, d_c)
            q_abs = torch.einsum("bhtd,hdc->bhtc", q_c.float(), w_uk_h.float())
            scores_c = torch.matmul(q_abs, c_kv.float().unsqueeze(1).transpose(-2, -1))
            scores_r = torch.matmul(q_r.float(), k_r.float().transpose(-2, -1))
            probs = F.softmax((scores_c + scores_r) * self.scale, dim=-1)
            u = torch.matmul(probs, c_kv.float().unsqueeze(1))   # (B, H, 1, d_c)
            w_uv_h = self.w_uv.weight.view(H, dh, dc)
            out_h = torch.einsum("bhtc,hdc->bhtd", u, w_uv_h.float()).to(x.dtype)
            return self.o_proj(out_h.transpose(1, 2).contiguous().view(B, 1, -1)), new_cache

        # Training / prefill materialized path (compute-bound FlashAttention compatible)
        k_c = self.w_uk(c_kv).view(B, Tk, H, dh).transpose(1, 2)
        v_c = self.w_uv(c_kv).view(B, Tk, H, dh).transpose(1, 2)
        q = torch.cat([q_c, q_r], dim=-1)
        k = torch.cat([k_c, k_r.expand(-1, H, -1, -1)], dim=-1)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            scores = scores + attn_mask
        elif T > 1:
            causal = torch.triu(torch.ones(T, Tk, device=x.device, dtype=torch.bool), diagonal=Tk - T + 1)
            scores = scores.masked_fill(causal, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_c.float()).to(x.dtype).transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out), new_cache`,
      resources: [
        {
          ref: 'deepseek_v3',
          note: 'Cross-check your absorbed `einsum` contractions (`w_uk_h`, `w_uv_h`) against DeepSeek-V2/V3’s matrix-absorption equations.'
        },
        {
          ref: 'repo_flash_mla',
          note: 'Inspect the PyTorch reference test inside FlashMLA to verify absorbed decode equivalence tolerances in FP32 and BF16.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant on frozen `data_v1` + `trainer_v1` (`50M` tokens, WSD + Muon/AdamW): layer count `L=8`, `d_model=512`, `H=8` (`d_h=64`), identical **total parameter count** (`~35M` params—adjust `SwiGLU` `intermediate_size` slightly if needed so MLA’s extra low-rank projections do not give it free extra parameters!), and identical validation & MQAR benchmarks. Compare three `SequenceMixer` variants: (1) `MHA` (`ckpt_dense`, `H_kv=8`, `1024` KV scalars/layer/tok), (2) `GQA-4` (`H_kv=2`, `256` KV scalars/layer/tok), and (3) `MLA` (`d_c=128, d_r=32`, `160` KV scalars/layer/tok—`6.4x` smaller than MHA and `1.6x` smaller than GQA-4!).',
        'First run the FP32 materialized-vs-absorbed decode unit test on random weights *and* again after training (`max_abs_diff < 1e-5` across a 64-step generation). At step 50 of training, verify MLA loss tracks MHA closely without QK-Norm instability (check `max_attn_logit` on the decoupled RoPE component `q_r @ k_r.T` separately from content `q_c @ k_c.T`!). At 50M tokens, plot the 2D Pareto frontier: **Validation BPB & MQAR recall vs. Measured KV-cache VRAM (at `B=16, L=2048`) and CUDA-event decode latency (ms/token)**. Healthy MLA matches or beats MHA on validation BPB while cutting KV cache by $> 6\\times$; a broken MLA implementation either leaks expanded `(k_c, v_c)` into `kv_cache` (failing the memory assertion) or uses `1/sqrt(d_c + d_r)` in absorbed decode (causing materialized vs. absorbed outputs to diverge by `> 1e-1`).'
      ],
      resources: [
        {
          ref: 'mit_6172',
          note: 'Apply MIT 6.172 timing hygiene (GPU warmup iterations + explicit `torch.cuda.synchronize()` + median of 50 trials) when benchmarking decode latency at `L=2048`.'
        },
        {
          ref: 'pku_pdf_infer',
          note: 'Compare your measured VRAM vs context-length slope against the theoretical $n_l (d_c + d_r) \\cdot 2$ bytes/token formula.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in MLA vs. MHA/GQA comparisons is **parameter-count and prefill-FLOP mismatch disguised as pure KV-compression gain**. Because MLA inserts low-rank bottleneck projections (`w_dq, w_uq, w_qr, w_dkv, w_uk, w_uv, w_kr`) plus two extra RMSNorm layers, naively swapping `CausalSelfAttention` for `MultiHeadLatentAttention` at fixed `(d_model, H, d_ff)` changes both parameter count and training FLOPs per token! Worse, benchmarking decode latency in eager PyTorch at tiny `B=1, L=256` makes absorbed MLA look *slower* than MHA due to Python kernel-launch overhead and `einsum` materialization—hiding MLA’s true HBM-bandwidth victory at large batch / long context (`B=32, L=4096+`)!',
        'An OSDI/ICLR systems-and-ML reviewer therefore inspects three mandatory controls: (1) **exact parameter-matched AND active-FLOP-matched** MHA, GQA, and MLA baselines (tuning `d_ff` so total params match within $\\pm 1\\%$); (2) **separate prefill latency vs. decode latency benchmarks** across a grid of `(B, L)` regimes (reporting both memory-bound decode throughput and compute-bound prefill overhead); and (3) **post-training equivalence verification** confirming that the absorbed decode path reproduces the exact trained materialized model’s logits (catching subtle bugs where `kv_norm` or `mscale` was misapplied only during inference).'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Check the compute- and parameter-matching rubric before claiming MLA beats MHA on validation BPB.'
        },
        {
          ref: 'horace_brrr',
          note: 'Use the roofline framework to distinguish Python launch overhead at small `(B, L)` from true HBM-bandwidth speedup at large `(B, L)`.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day **Heterogeneous Layerwise Latent Allocation** prototype inside `lmse-lab/` testing whether MLA’s uniform compression rank $d_c$ across all 8 layers wastes KV bytes on low-rank shallow layers while starving middle/upper retrieval layers. Modify `lmse/model/mla.py` to accept a per-layer list `d_c_schedule: list[int]` while holding the *sum* $\\sum_{\\ell=0}^{7} d_c(\\ell)$ strictly identical to uniform `d_c = 128` (`8 × 128 = 1024` total latent dims): test (A) Uniform `[128]*8`, (B) Pyramid-Up `[64, 64, 128, 128, 128, 128, 192, 192]` (more KV rank in deep retrieval layers), and (C) Pyramid-Down `[192, 192, 128, 128, 128, 128, 64, 64]`, plus an optional QK-Norm probe inside the decoupled RoPE path.',
        'Pre-register your falsification criterion in `experiments/s09_mla_rank_alloc/README.md`: first run a quick SVD effective-rank diagnostic on the trained `c_kv` activations of uniform `ckpt_mla` across layers `0..7` to predict which layers saturate rank; then train (A), (B), and (C) at matched total KV bytes and 50M tokens on `data_v1`. Non-uniform allocation is supported if the winning pyramid improves both held-out BPB (by $\\ge 0.015$ bits/byte) and MQAR associative recall (by $\\ge 3\\%$) at *zero* extra KV-cache memory; it is falsified if uniform `d_c` lies within noise across all metrics.'
      ],
      resources: [
        {
          ref: 'deepseek_v3',
          note: 'Review DeepSeek-V3’s uniform `d_c=512` design choice and check whether any layers use distinct KV configurations (compare against Gemma-3’s heterogeneous local/global layers).'
        },
        {
          ref: 'cs224n_proposal',
          note: 'Record your SVD-rank prediction before launching the 3 matched MLA runs.'
        }
      ]
    }
  },

  10: {
    stage1: {
      commentary: [
        'Dense Transformers obey a rigid coupling law: doubling knowledge capacity ($N$) doubles the FLOPs spent on every single token ($6ND$). Yet natural language and code are intensely heterogeneous—predicting `"the"` after `"in"` needs almost zero factual parameters, whereas synthesizing a CUDA kernel or recalling an organic chemistry reaction benefits from vast specialized capacity. **Sparse Mixture of Experts (MoE)** breaks the capacity-vs-compute lock by replacing each dense FFN with $E$ parallel FFN experts $\\{F_1, \\dots, F_E\\}$ and a lightweight learned router that dispatches each token to only its top-$k$ experts ($k \\ll E$). Model capacity scales with total parameters $N_{\\mathrm{total}} \\propto E$, while per-token compute scales strictly with active parameters $N_{\\mathrm{active}} \\propto k + n_{\\mathrm{shared}}$.',
        'Why does naive Top-$k$ sparse routing fail within the first 200 steps? Top-$k$ creates a runaway **rich-get-richer positive feedback loop**: whichever 1–2 experts happen to align slightly better with early random gradients receive more tokens, train faster, lower loss further, attract *even more* tokens, and collapse the router into a dense 1-expert network while leaving $E - k$ experts completely dead with zero gradient! Classical MoE architectures (GShard, Switch Transformer, Mixtral) rescued load balance by adding a differentiable **auxiliary load-balancing loss** $\\mathcal{L}_{\\mathrm{aux}} = \\alpha E \\sum_e f_e P_e$ directly to the language-modeling objective. Yet $\\mathcal{L}_{\\mathrm{aux}}$ introduces an inescapable Pareto conflict: setting $\\alpha$ too small permits load imbalance and straggler GPUs under Expert Parallelism, while setting $\\alpha$ large enough for tight balance injects artificial gradients that push tokens onto *wrong* experts purely to satisfy batch balance—visibly degrading perplexity!',
        '**DeepSeekMoE & Auxiliary-Loss-Free Load Balancing** (DeepSeek-V3, 2024) solved both architectural specialization and gradient interference in two strokes: (1) **Fine-grained experts + shared expert isolation**—splitting coarse FFNs into many small experts (e.g., $E=256, k=8$) plus always-active shared expert(s) so common syntax lives in the shared expert and routed experts stop wasting redundant capacity; and (2) **non-differentiable dynamic routing bias**—selecting Top-$k$ using $s_{t,e} + b_e$, multiplying expert outputs strictly by the *unbiased* affinity $s_{t,e}$, and updating $b_e \\leftarrow b_e + \\gamma \\operatorname{sign}(\\bar{c} - c_e)$ outside autograd after every step. Load balance stays razor-tight with **zero distortion to the cross-entropy gradient**!'
      ],
      resources: [
        {
          ref: 'deepseek_v3',
          note: 'Read Section 2.2 (DeepSeekMoE with Auxiliary-Loss-Free Load Balancing) for the exact shared-expert + sigmoid-gating + bias-update formulation.'
        },
        {
          ref: 'cs336',
          note: 'Review the Stanford CS336 Mixture-of-Experts lecture covering routing collapse, capacity factor, token dropping, and active-parameter matching.'
        }
      ]
    },
    stage2: {
      termByTerm: [
        'Dissect the DeepSeek-V3 MoE output equation $y_t = F_{\\mathrm{shared}}(x_t) + \\sum_{e \\in \\mathcal{T}_t} \\tilde{s}_{t,e} F_e(x_t)$, where raw router affinities $s_{t,e} = \\sigma(w_e^\\top x_t)$ (or $\\operatorname{softmax}(W_r x_t)_e$), selected set $\\mathcal{T}_t = \\operatorname{TopK}(s_t + \\mathbf{b}, k)$, and renormalized gating weights $\\tilde{s}_{t,e} = \\frac{s_{t,e}}{\\sum_{j \\in \\mathcal{T}_t} s_{t,j}}$. Look closely at the asymmetry between selection and weighting: the dynamic bias vector $\\mathbf{b} \\in \\mathbb{R}^E$ participates *only* inside the non-differentiable $\\operatorname{TopK}$ selector, **never** inside $\\tilde{s}_{t,e}$! Why? Because differentiating $y_t$ with respect to router weights $W_r$ yields $\\frac{\\partial \\mathcal{L}}{\\partial s_{t,e}} = \\frac{\\partial \\mathcal{L}}{\\partial y_t}^\\top F_e(x_t) \\cdot \\frac{\\partial \\tilde{s}_{t,e}}{\\partial s_{t,e}}$—purely driven by cross-entropy quality, with zero artificial bias gradient pushing $s_{t,e}$ away from true token-expert affinity.',
        'Contrast this with Switch Transformer’s auxiliary loss $\\mathcal{L}_{\\mathrm{aux}} = \\alpha E \\sum_{e=1}^E f_e P_e$, where $f_e = \\frac{1}{k T} \\sum_t \\mathbb{1}[e \\in \\mathcal{T}_t]$ is the empirical token fraction routed to expert $e$ and $P_e = \\frac{1}{T} \\sum_t s_{t,e}$ is the mean router probability. Because $f_e$ is piecewise constant ($\\nabla_{W_r} f_e = 0$ a.e.), the auxiliary gradient is $\\frac{\\partial \\mathcal{L}_{\\mathrm{aux}}}{\\partial s_{t,e}} = \\frac{\\alpha E}{T} f_e$—directly penalizing router logits on high-load experts *even for tokens where that expert is genuinely optimal*! Meanwhile, under Aux-Loss-Free balancing, the closed-loop integral controller $b_e \\leftarrow b_e + \\gamma \\operatorname{sign}(\\bar{c} - c_e)$ (with $\\gamma \\approx 10^{-3}$, frozen to $0$ during final annealing!) shifts the Voronoi decision boundaries in router space until every expert receives $c_e \\approx \\bar{c} = \\frac{k B T}{E}$ tokens per batch.',
        'Check numerical precision and hardware systems complexity: **always compute router logits $W_r x_t$, sigmoid/softmax affinities $s_{t,e}$, and $\\operatorname{TopK}$ selection strictly in `torch.float32`**! In BF16, two router logits differing by `0.004` can tie identically, causing deterministic bias toward lower expert indices in `torch.topk` and amplifying load imbalance. From a systems perspective, MoE trades lower FLOPs ($6 N_{\\mathrm{active}} D$) for **$E / k$ higher weight-memory footprint** and irregular memory access: naively looping `for e in range(E):` in Python over tiny masked slices wastes GPU utilization, whereas token-sorting + `grouped_gemm` (or DeepEP All-to-All across Expert Parallel ranks) restores high Tensor Core utilization—meaning single-GPU wall-clock speedups require fused dispatch while token/FLOP efficiency wins appear immediately.'
      ],
      resources: [
        {
          ref: 'deepseek_v3',
          note: 'Verify Equations 12–16 (sigmoid affinity, top-k bias addition, and the tiny complementary sequence-wise balance loss $\\alpha = 10^{-4}$).'
        },
        {
          ref: 'hf_ultrascale',
          note: 'Read the Expert Parallelism & MoE memory-vs-FLOPs chapter to understand how token-load imbalance creates straggler GPU stalls in distributed All-to-All.'
        },
        {
          ref: 'repo_deepep',
          note: 'Inspect the DeepEP overview to see how production MoE clusters overlap Expert Parallelism All-to-All communication with attention/FFN compute.'
        }
      ]
    },
    stage3: {
      synthesis: [
        'Fedus et al. (2022, Switch Transformers) proved that simplifying Top-2 routing to Top-1 with an auxiliary load-balancing loss and fixed capacity factor could scale sparse Transformers past 1 trillion parameters with $4\\times$–$7\\times$ faster pretraining step convergence than dense T5 models. Yet Switch and Mixtral (8×7B, Top-2) still suffered three structural limitations: coarse experts wasted capacity duplicating common linguistic features, capacity-factor truncation silently dropped overflow tokens, and the auxiliary loss created an unavoidable quality–balance trade-off.',
        'DeepSeek-V3 (2024) and Qwen3-MoE (2025) converged on **fine-grained sparse routing** (64–256 tiny experts, Top-8 active, dropless routing), with DeepSeek-V3 pioneering Aux-Loss-Free dynamic bias updates to eliminate cross-entropy interference while keeping a tiny complementary sequence-wise balance loss ($\\alpha = 10^{-4}$) strictly to prevent *within-sequence* collapse (where Batch A sends all Math tokens to Expert 1 and Batch B sends all Code tokens to Expert 2, balancing the global batch while overloading a single expert during single-request inference!). An active 2025–2026 tension persists around **MoE vs. Dense under inference memory-bandwidth limits**: MoE slashes training FLOPs $3\\times$–$5\\times$, yet at low serving batch size ($B=1$–$4$) streaming weights for $k=8$ active experts across $B$ distinct tokens can touch nearly *all* $E$ experts, turning total parameter VRAM into an inference bottleneck.'
      ],
      paperGuides: {
        switch_moe: 'Read Section 2.1–2.2 (Switch Routing, Capacity Factor, and Differentiable Load Balancing Loss Eqs. 4–6) and Section 4 (Figure 4 & Table 2 comparing Switch vs compute-matched dense T5). Scrutinize Section 2.3 on *Selective Precision* (keeping router computation in FP32 while running expert FFNs in BF16) and examine Table 3 showing how dropping tokens when `capacity_factor = 1.0` hurts quality versus `1.25`.',
        deepseek_v3: 'Read Section 2.2.1–2.2.2 (DeepSeekMoE Architecture + Auxiliary-Loss-Free Load Balancing, Eqs. 12–16) and Section 4.3 (Table 4 ablating Aux-Loss-Free vs Aux-Loss-Based at 1B/3B active scale). Scrutinize Section 2.2.2’s complementary sequence-wise balance loss (`alpha = 1e-4`): explain why pure global-batch bias updates alone do *not* prevent domain-monopolized collapse within a single long document.'
      },
      resources: [
        {
          ref: 'qwen3_tech',
          note: 'Compare Qwen3-MoE’s fine-grained routing (`128 experts, top-8 active`, global-batch load balancing without shared experts) against DeepSeek-V3’s shared-expert + aux-free design.'
        },
        {
          ref: 'jax_scaling_book',
          note: 'Read the MoE chapter calculating active vs total parameter memory and explaining why low-batch MoE decode touches almost every expert weight.'
        }
      ]
    },
    stage4: {
      walkthrough: [
        'In `lmse/model/moe.py`, implement `SparseMoELayer(nn.Module)` as a drop-in replacement for `SwiGLU` inside `TransformerBlock`. Given hidden state `x` of shape `(B, T, D)`, flatten tokens to `x_flat = x.view(N, D)` where `N = B * T`. Always upcast `router_logits = self.router(x_flat.float())` of shape `(N, E)` in `torch.float32`. Under `sigmoid` gating (DeepSeek-V3 style) compute `scores = torch.sigmoid(router_logits)` (or `F.softmax(router_logits, dim=-1)` under `softmax`). For `balance_mode == "aux_free"`, select `topk_idx = torch.topk(scores + self.expert_bias, k=self.top_k, dim=-1).indices` using the biased scores, then gather the **unbiased** weights `gates = scores.gather(-1, topk_idx)` and renormalize `gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)`.',
        'To execute expert SwiGLU computations cleanly without writing slow per-token Python loops or dropping tokens, iterate over the `E` experts (with `E = 8` on 1 GPU, only 8 small batched GEMMs per layer—or stack expert weights into 3D tensors `(E, D, d_e)` for future grouped GEMM!): for each expert `e`, find token indices and slot weights where `topk_idx == e` via `tok_idx, slot_idx = torch.where(topk_idx == e)`, skip cleanly if `tok_idx.numel() == 0`, compute `expert_out = self.experts[e](x_flat[tok_idx])`, and scatter-add `y_flat.index_add_(0, tok_idx, (expert_out * gates[tok_idx, slot_idx].unsqueeze(-1)).to(y_flat.dtype))`. Add the always-active `self.shared_expert(x_flat)` residual on top.',
        'Watch three critical autograd and invariants traps. First, **never update `self.expert_bias` during validation (`if self.training:`)** and always wrap `update_load_bias` in `@torch.no_grad()`—updating biases during eval mutates model state non-deterministically! Second, **verify exact active-parameter matching** with `ckpt_dense`: if `ckpt_dense` uses `SwiGLU` width `d_ff = 1408`, then `SparseMoELayer` with `n_shared = 1`, `E = 8` routed, and `top_k = 2` should set each fine-grained expert width to `d_e = round(1408 / (1 + 2))` (`~448` or `480`), so active FFN FLOPs per token match `ckpt_dense` within $\\pm 2\\%$ while total FFN capacity is $(1 + 8) / 3 = 3\\times$ larger! Third, check the gradient-flow invariant: under `aux_free`, confirm `self.router.weight.grad` is strictly nonzero (gradients flow through the *unbiased* `gates` multiplying `expert_out`!) and every active expert receives nonzero gradients.'
      ],
      fullSnippet: `import torch
import torch.nn as nn
import torch.nn.functional as F
from lmse.model.transformer import SwiGLU


class SparseMoELayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_expert: int,
        n_experts: int = 8,
        top_k: int = 2,
        n_shared: int = 1,
        balance_mode: str = "aux_free",  # "none" | "aux_loss" | "aux_free"
        aux_coef: float = 1e-2,
        bias_gamma: float = 1e-3,
    ):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.balance_mode = balance_mode
        self.aux_coef, self.bias_gamma = aux_coef, bias_gamma

        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d_model, d_expert) for _ in range(n_experts)])
        self.shared = SwiGLU(d_model, d_expert * n_shared) if n_shared > 0 else None
        self.register_buffer("expert_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.last_aux_loss = torch.tensor(0.0)
        self.last_stats: dict[str, float] = {}

    @torch.no_grad()
    def _update_load_bias(self, counts: torch.Tensor) -> None:
        target = counts.mean()
        self.expert_bias.add_(self.bias_gamma * torch.sign(target - counts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)
        # Always run router & TopK in FP32 to avoid BF16 tie-breaking skew
        logits_f32 = self.router(x_flat.float())
        scores = torch.sigmoid(logits_f32) if self.balance_mode == "aux_free" else F.softmax(logits_f32, dim=-1)

        sel_scores = scores + self.expert_bias if self.balance_mode == "aux_free" else scores
        topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices   # (N, k)
        gates = scores.gather(-1, topk_idx)                               # unbiased weights!
        gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
        if self.balance_mode == "aux_loss":
            f_e = counts / (B * T * self.top_k)
            p_e = scores.mean(dim=0)
            self.last_aux_loss = self.aux_coef * self.n_experts * (f_e * p_e).sum()
        else:
            self.last_aux_loss = logits_f32.new_tensor(0.0)
            if self.balance_mode == "aux_free" and self.training:
                self._update_load_bias(counts)

        y_flat = self.shared(x_flat) if self.shared is not None else torch.zeros_like(x_flat)
        for e, expert in enumerate(self.experts):
            tok_idx, slot_idx = torch.where(topk_idx == e)
            if tok_idx.numel() == 0:
                continue
            out_e = expert(x_flat[tok_idx])
            w_e = gates[tok_idx, slot_idx].to(out_e.dtype).unsqueeze(-1)
            y_flat.index_add_(0, tok_idx, out_e * w_e)

        with torch.no_grad():
            frac = counts / counts.sum().clamp_min(1.0)
            ent = float(-(frac * frac.clamp_min(1e-12).log()).sum().item())
            self.last_stats = {
                "max_to_mean_load": float((counts.max() / counts.mean().clamp_min(1e-6)).item()),
                "dead_experts": float((counts == 0).sum().item()),
                "load_entropy": ent,
            }
        return y_flat.view(B, T, D)`,
      resources: [
        {
          ref: 'deepseek_v3',
          note: 'Verify that `gates` uses raw unbiased `scores` while only `sel_scores` adds `self.expert_bias`, matching DeepSeek-V3 Eqs. 15–16.'
        },
        {
          ref: 'pku_pdf_parallel',
          note: 'Review the Expert Parallelism dispatch-and-combine slides to understand how your `index_add_` loop maps onto distributed All-to-All.'
        }
      ]
    },
    stage5: {
      protocol: [
        'Hold strictly constant on frozen `data_v1` + `trainer_v1` (`50M` tokens, WSD + Muon/AdamW): `L=8, d_model=512, H=8`, exact **active parameters/FLOPs per token** matched within $\\pm 2\\%$ to `ckpt_dense` (`d_ff_dense = 1408` vs MoE `E=8` routed, `k=2`, `n_shared=1`, `d_expert=464` -> active FFN width `3 × 464 = 1392`), identical data seed, and identical LR/WSD schedule. Run 3 MoE variants alongside your reused `ckpt_dense` baseline: (1) `MoE-none` (`balance_mode="none"`), (2) `MoE-aux_loss` (`aux_coef=1e-2`), and (3) `MoE-aux_free` (`bias_gamma=1e-3`, annealed to `0.0` during final 10% decay).',
        'Inspect step-50 telemetry closely: in `MoE-none`, expect `max_to_mean_load` to rocket above `2.5–4.0` with 2–5 `dead_experts` already emerging by steps 50–300, causing `load_entropy` to crash far below $\\ln(8) = 2.079$ nats and validation BPB to regress toward a 1-expert dense bottleneck! In `MoE-aux_free`, expect `max_to_mean_load` to converge below `1.25` within 200–500 steps with `dead_experts == 0` and `load_entropy > 2.05` nats while achieving lower pure validation BPB than both `ckpt_dense` (typically `0.04–0.10` bits/byte better at matched active FLOPs!) and `MoE-aux_loss`. After training, run a held-out **domain-specialization heatmap** over `{val_web, val_code, val_math}` measuring $P(\\text{expert } e \\mid \\text{domain})$ to verify meaningful specialization without single-domain collapse.'
      ],
      resources: [
        {
          ref: 'mit_6172',
          note: 'Measure actual wall-clock tokens/sec of your eager PyTorch MoE dispatch loop alongside `ckpt_dense` so active-FLOP efficiency and hardware throughput are reported separately.'
        },
        {
          ref: 'deepseek_v3',
          note: 'Compare your `max_to_mean_load` and specialization curves against DeepSeek-V3 Table 4’s aux-free vs aux-loss ablation.'
        }
      ]
    },
    stage6: {
      reviewerCommentary: [
        'The #1 experimental confound in MoE papers is **matching total parameters vs. active FLOPs—and ignoring wall-clock dispatch overhead or auxiliary-loss tuning**. Comparing a 100M-total / 35M-active MoE against a 35M dense model at fixed tokens is fair for *active-FLOP efficiency*, yet hides two real costs: the MoE consumes $\\sim 2.5\\times$ more GPU weight VRAM (and optimizer-state VRAM!) and often runs $1.3\\times$–$2.0\\times$ slower per step in naive PyTorch loops due to fragmented small GEMMs and scatter/gather kernels. Conversely, comparing Aux-Loss-Free against an untuned `aux_coef = 1.0` (100× too strong!) artificially cripples the `aux_loss` baseline and exaggerates Aux-Free’s perplexity win.',
        'A sharp NeurIPS/OSDI reviewer therefore checks four controls: (1) **exact active-FLOP parity** verified via a printed active-parameter count table (including router + shared expert + $k$ routed experts); (2) **tuned `aux_coef` sweep** (e.g., $\\alpha \\in \\{10^{-3}, 10^{-2}, 10^{-1}\\}$) plotting the full **Load-Imbalance vs. Val-BPB Pareto curve** so Aux-Loss-Free is shown to strictly dominate the entire `aux_loss` frontier rather than one bad $\\alpha$; (3) **pure CE validation BPB** (never adding `last_aux_loss` into reported eval loss!); and (4) **per-sequence load imbalance** (checking whether any single Code or Math prompt routes 80% of its tokens to just 2 experts despite balanced global batches).'
      ],
      resources: [
        {
          ref: 'cs224n_milestone',
          note: 'Follow the Pareto-frontier reporting standard: sweep `aux_coef` across 3 orders of magnitude rather than comparing against a single arbitrary value.'
        },
        {
          ref: 'hf_ultrascale',
          note: 'Review the MoE memory-footprint breakdown to report both active-FLOP and peak-VRAM trade-offs honestly.'
        }
      ]
    },
    stage7: {
      blueprint: [
        'Build a 1-day **Mini-DeepSeek Block (`MLA + Aux-Free MoE`) & Adaptive Bias Controller** prototype inside `lmse-lab/`. First, test a decaying/PID bias step $\\gamma_t$ (`gamma_0 = 3e-3` early to break symmetry rapidly, decaying linearly to `0.0` during WSD cooldown) against constant $\\gamma = 10^{-3}$ in `lmse/model/moe.py`. Second, combine Session 9’s `MultiHeadLatentAttention` (`lmse/model/mla.py`) with Session 10’s `SparseMoELayer` (`lmse/model/moe.py`) directly inside Week 2’s `TransformerBlock`—zero architectural glue needed thanks to `SequenceMixer`!—producing a 35M-active mini-DeepSeek-V3 model trained for 50M tokens on `data_v1`.',
        'Pre-register your falsification criterion in `experiments/s10_mini_deepseek/README.md`: test whether MLA + Aux-Free MoE gains are **additive** over `ckpt_dense` (beating both standalone `ckpt_mla` and standalone `ckpt_moe` on the 3D frontier of Val BPB, active FLOPs, and KV-cache bytes/token) or whether combining compressed attention latents with sparse routed FFNs creates optimization interference requiring a tuned Muon LR or QK-Norm on the decoupled RoPE head. Record the 4-way comparison (`ckpt_dense`, `ckpt_mla`, `ckpt_moe`, `ckpt_mini_deepseek`) as the Capstone-ready Act I architecture benchmark.'
      ],
      resources: [
        {
          ref: 'deepseek_v3',
          note: 'Check DeepSeek-V3’s exact bias-update schedule (`gamma = 1e-3` for the first 14.3T tokens, then `0.0` for the final 500B tokens) to anchor your decaying-controller baseline.'
        },
        {
          ref: 'cs224n_proposal',
          note: 'Pre-register the additive-vs-interference hypothesis before launching the 50M-token `ckpt_mini_deepseek` run.'
        }
      ]
    }
  }
});
