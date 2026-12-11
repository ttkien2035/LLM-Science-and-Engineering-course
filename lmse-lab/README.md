# lmse-lab

Unified 24-week (6-month) Python/PyTorch/Triton implementation repository accompanying **LMSE Learning Studio**, with **34/34 complete starter module stubs**, zero-dependency synthetic benchmark generators (`scripts/`), and Stanford CS336-style auto-graded mathematical invariant `pytest` suites.

## Auto-Graded Weekly Verification (`pytest`)

As you study each week's university lectures and implement the target module in `lmse/`, run the corresponding test suite — unimplemented stubs raise `NotImplementedError` until your implementation satisfies every mathematical & systems invariant:

| Weeks | Test Suite | Core Invariants Checked |
|---|---|---|
| **W1** | `pytest tests/test_w01_loss_bpe.py` | Shift-invariant CE, z-loss gauge breaking, FP64 finite-diff gradcheck, Byte-BPE Unicode/VI/emoji round-trip, BPB invariance |
| **W2 & W5** | `pytest tests/test_w02_w05_arch.py` | RMSNorm scale invariance, exact 0.0 causal future-token invariance, RoPE norm/shift invariance, MLA absorbed decode parity, MoE aux-free bias updates |
| **W3–W6** | `pytest tests/test_w03_w06_science.py` | MinHash/LSH S-curve & idempotence, Newton-Schulz polar orthogonality & conditioning |
| **W8–W12** | `pytest tests/test_w08_w10_systems.py` | FlashAttention backward $D_i$ identity, PagedKV Copy-on-Write refcount isolation, Speculative Decoding lossless rejection sampling parity |
| **W13–W21** | `pytest tests/test_w11_w17_posttrain_agent.py` | Packed SFT block-diagonal mask & RoPE reset, DPO $\ln 2$ & swap antisymmetry, Schulman $k_3 \ge 0$, GRPO zero-std guard, unbiased `pass@k`, Agent `<obs>` masking & anti-lazy-collapse, Gated DeltaNet overwrite |

## Deterministic Synthetic Data Generators (`scripts/`)

Run these pure-Python stdlib scripts to create clean, SHA-256-locked datasets in seconds without dataset-wrangling overhead:

```bash
python scripts/prepare_mqar.py --out data/mqar                  # W2, W5, W21 associative recall
python scripts/prepare_verifiable_tasks.py --out data/rlvr      # W15–W17 Countdown RLVR + locked test SHA-256
python scripts/prepare_agent_corpus.py --out data/agent_bench   # W18–W19 Multi-hop Search/Python + 15% unanswerable
```

## Quick Start (Local Setup)

### Linux / Windows WSL2 (CUDA or CPU)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install PyTorch (CUDA 12.4 example; omit --index-url or use /cpu for CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"

pytest tests/test_invariants.py -v
```

### macOS (Apple Silicon)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy einops pytest transformers safetensors sympy
pip install -e . --no-deps

pytest tests/test_invariants.py -v
```

For full Web Studio (`dist/`) setup and 24-week hardware tiers, see the root [../README.md](../README.md).
