# LMSE Learning Studio — Large Model Science & Engineering

A **20-week · 6-pillar · 40-session (~210 hours)** graduate-level self-study workbench for **Large Model Science & Engineering (LMSE)**, designed for practicing AI Scientists and ML Engineers transitioning from *Applied AI / LLM Application Engineering / Agentic RAG* to independent research and core model development (*Architecture, Scaling Science, GPU Systems, Post-Training, Reasoning, Agent Learning, and Frontier Autopsies*).

---

## 1. Pedagogical Philosophy & Architecture

### University-First Direct Curriculum
Rather than replacing primary sources with secondary summaries, **every session opens directly with authentic graduate course units** from top research universities:
- **Stanford CS336** (*Language Modeling from Scratch*, Spring 2025/2026 — Video Lectures, Executable Python Lectures `spring2025-lectures`, Assignments 1–5)
- **Stanford CS224R** (*Deep Reinforcement Learning*, Spring 2025 — Preference Optimization / DPO & RL for LLM Reasoning)
- **Tsinghua IIIS** (*LLMs from Scratch*, Prof. Kaifeng Lyu — Lectures & Assignments `1A`, `1B`, `2`, `3`)
- **Peking University** (*Foundation Models*, Prof. Kun Yuan — 11 Direct Slide Decks + HW1 & HW2)
- **MIT 6.5940** (*EfficientML*, Prof. Song Han — Quantization, AWQ, Inference, Distributed Training), **MIT 6.172**, and **MIT 18.05**
- **UC Berkeley CS294/194-196** (*Large Language Model Agents*) & **Stanford CS224N** (Capstone Research Methodology)
- **Google DeepMind · *How to Scale Your Model*** (8 direct chapters on Rooflines, Sharding, Transformer Math, Training, Inference & GPUs)

Optional companion explanations and reference implementations stay neatly collapsed by default so you study straight from the original university materials and attempt each implementation first.

### 7-Stage Research Loop (Applied to Every Session)
`1. First Principles → 2. Deep Theory → 3. Research & Critique → 4. Implementation → 5. Experimentation → 6. Critical Evaluation → 7. Innovation Lab`

### Core Studio Features (`dist/`)
- **40 Sessions / 20 Weeks / 6 Pillars**: 280 granular stage milestones, filterable by **Pillar** or by **University**, with **26 inline YouTube lecture players** and direct slide/chapter/assignment anchors.
- **Practice Pipeline (`#pipeline`)**: Interactive **2-Act + 1-Bridge (`HF Weight Bridge`)** artifact lineage ensuring zero throwaway code across the 20 weeks.
- **Research & Critique (`#research`)**: 74 foundational and frontier papers (2003–2026) with **Section-by-Section Reading Maps** and a structured **ICLR/NeurIPS Peer-Review Form**.
- **Frontier Radar (`#frontier`)**: 6 pre-built system & mechanism Autopsy Dossiers (*DeepSeek-V3, DeepSeek-R1, Qwen3, Gated DeltaNet & Titans/TTT, Native Sparse Attention, LLaDA & Recurrent-Depth*) plus a form to log custom future dossiers.
- **Resource Library (`#library`)**: 102 curated university slides, videos, monographs, production reference codebases, assignments, and technical reports.
- **Local Persistence & Backup (`#progress`)**: Automatically saves progress, lab notebooks, peer reviews, and custom dossiers to browser `localStorage` (`lmse.studio.v2`) with 1-click **Export / Import JSON** backup.
- **Visual System**: Styled in **Pantone Color of the Year 2027 — Aqua Splash (`#85CED1`)** with **KaTeX** mathematical typesetting.

---

## 2. Repository Structure

```text
lmse-learning-studio/
├── README.md                  # Project overview & local setup guide
├── dist/                      # Zero-build static web application
│   ├── index.html             # Entry point (KaTeX + Aqua Splash UI)
│   ├── app.js, seminar.js     # Router, 7-stage workbench, ICLR review, Frontier Radar
│   ├── startup.js             # Release integrity loader
│   ├── style.css, seminar.css # Pantone 2027 Aqua Splash (#85CED1) theme
│   └── data/
│       ├── meta.js            # 6 Pillars, 20 Weeks, Pipeline Map, 3 Eval Suites
│       ├── course_units.js    # 40 primary university course unit mappings
│       ├── resources_catalog.js # 102 curated academic & open-source references
│       ├── pillar1.js..pillar6.js # 40 structured sessions
│       ├── deep1.js..deep8.js # Optional Companion Notes & Reference Solutions
│       ├── papers.js          # 74 papers (Foundational + Frontier 2024–2026)
│       └── frontier.js        # 6 Frontier Autopsy Dossiers
└── lmse-lab/                  # Unified PyTorch / Triton / pytest codebase
    ├── pyproject.toml
    ├── README.md
    ├── lmse/                  # 12 subpackages + 15 starter stubs (W1 → W17)
    └── tests/                 # 5 auto-graded CS336-style mathematical invariant suites
```

---

## 3. 20-Week · 6-Pillar Curriculum Overview

| Pillar | Weeks | Core Focus | Artifacts Produced (`lmse-lab/`) |
|---|---|---|---|
| **P1 · Architecture & Data Spine** | W1–W3 (S01–S06) | Info Theory & Z-Loss, Byte-BPE & BPB, QK-Norm & `SequenceMixer`, RoPE/YaRN, MinHash/LSH, RegMix | `bpe_tokenizer`, `ckpt_v0`, `data_v1` |
| **P2 · Large Model Science** | W4–W7 (S07–S14) | AdamW/WSD, Muon & Spike Forensics, MLA, Aux-Loss-Free MoE, IsoFLOPs, $\mu$P, Induction Circuits & TopK SAEs | `trainer_v1`, `ckpt_mla/moe`, `LMSE-120M-Base`, `ckpt_sae` |
| **P3 · GPU Systems & Inference** | W8–W10 (S15–S20) | Roofline, Triton FlashAttention Fwd+Bwd, Mini-FSDP, Megatron TP, FP8, **HF Weight Bridge (Qwen-Base)**, PagedKV, AWQ, Speculative Decoding | `triton_flash_attn`, `dist_engine`, `serving_engine_v1` |
| **P4 · Post-Training, Reasoning & Agents** | W11–W15 (S21–S30) | Packed Base→Instruct SFT, LoRA/DoRA Forgetting, RM/Goodhart, DPO/SimPO, PPO→GRPO/DAPO/RLVR, `pass@k` & MC-PRM, Multi-Turn Agentic RL | `ckpt_sft`, `ckpt_rm/dpo`, `ckpt_reasoner`, `ckpt_prm`, `ckpt_agent` |
| **P5 · Frontier Autopsies & Breakthroughs** | W16–W17 (S31–S34) | DeepSeek-V3/R1 vs Qwen3/Gemma-3/Kimi k1.5 Autopsies, Async Stale GRPO, Mamba-2/Gated DeltaNet/Titans/NSA, MTP/Recurrent-Depth/LLaDA | `autopsy_suite`, `frontier_blocks` |
| **P6 · Research Capstone & Defense** | W18–W20 (S35–S40) | Gap Audit, Pre-Registered Proposal, Multi-Seed Paired Bootstrap, Ablation Forensics, 6–8 Page ICLR Paper & Adversarial Rebuttal | `capstone_paper` + `reproduce.sh` |

---

## 4. Local Setup on Your Personal Machine

### Prerequisites & Hardware Tiers
- **Web Studio (`dist/`)**: Python 3 (or Node.js) and any modern browser. Internet access is used for KaTeX CDN assets and embedded YouTube lectures (offline fallback renders raw LaTeX gracefully).
- **Code Lab (`lmse-lab/`)**:
  - **Python 3.11+** and **Git**.
  - **Weeks 1–2 & All Mathematical Unit Tests**: Runs smoothly on **CPU** (Linux, Windows WSL2, or macOS).
  - **Weeks 3–7 & Week 10**: Recommended 1× 16–24GB GPU (e.g., RTX 3090/4090) or on-demand cloud GPU.
  - **Weeks 8–9 (Triton/FSDP/TP) & Weeks 11–19 (Qwen 1.5B–3B GRPO/Agent RL)**: Recommended Linux/WSL2 with an NVIDIA GPU (A100/H100/RTX 4090 via RunPod, Modal, or Lambda Labs).

---

### Step 1: Clone the Repository

```bash
git clone <YOUR_REPO_URL> lmse-learning-studio
cd lmse-learning-studio
```

---

### Step 2: Launch the Web Studio Locally (`dist/`)

> **Important**: Serve `dist/` over a **local HTTP server** (`http://localhost:8000`) rather than opening `dist/index.html` via `file://` so `startup.js`, `localStorage`, and inline YouTube embeds work reliably.

Choose **any one** option:

#### Option A: Python 3 (zero extra dependencies)
```bash
python3 -m http.server -d dist 8000
```
Open **`http://localhost:8000`** in your browser.

#### Option B: Node.js
```bash
npx serve dist -l 8000
```
Open **`http://localhost:8000`** in your browser.

#### Option C: VS Code Live Server
1. Open `lmse-learning-studio` in VS Code.
2. Right-click `dist/index.html` → **Open with Live Server**.

---

### Step 3: Set Up the Python Practice Environment (`lmse-lab/`)

#### Linux or Windows (WSL2 — Recommended for PyTorch + Triton)

```bash
cd lmse-lab

# 1. Create and activate a virtual environment (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 2. Install PyTorch (choose CUDA or CPU)
# -- NVIDIA GPU (CUDA 12.4):
pip install torch --index-url https://download.pytorch.org/whl/cu124
# -- CPU-only:
# pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install lmse-lab in editable mode with dev dependencies (pytest, triton, transformers, sympy)
pip install -e ".[dev]"
```

*(On native Windows PowerShell without WSL2: activate via `.venv\Scripts\Activate.ps1`, and skip `triton` since Triton officially targets Linux/WSL2 CUDA).*

#### macOS (Apple Silicon M1/M2/M3/M4)

```bash
cd lmse-lab

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# PyTorch with Apple Metal (MPS) support
pip install torch numpy einops pytest transformers safetensors sympy
pip install -e . --no-deps
```
*(Note: `triton` requires NVIDIA CUDA on Linux. All Weeks 1–7, Weeks 10–15, and PyTorch invariant tests run locally on macOS; run Week 8 Triton labs on an NVIDIA Linux/cloud GPU).*

---

### Step 4: Verify Your Environment & Run Weekly `pytest` Suites

```bash
cd lmse-lab
source .venv/bin/activate

# Baseline invariants (passes immediately)
pytest tests/test_invariants.py -v

# Auto-graded weekly invariant suites (Stanford CS336 style):
pytest tests/test_w01_loss_bpe.py -v            # W1: Loss, Z-loss, Byte-BPE, BPB
pytest tests/test_w02_w05_arch.py -v            # W2 & W5: Attention, RoPE, MLA, MoE
pytest tests/test_w03_w06_science.py -v         # W3–W6: MinHash/LSH, Muon Newton-Schulz
pytest tests/test_w08_w10_systems.py -v         # W8–W10: FlashAttn math, PagedKV CoW, SpecDec
pytest tests/test_w11_w17_posttrain_agent.py -v # W11–W17: Packed SFT, DPO, GRPO, pass@k, Agent RL, DeltaNet
```

*(Unimplemented starter stubs raise `NotImplementedError("Implement in Week X Session Y...")` until your implementation satisfies each mathematical invariant).*

---

## 5. Tips & Troubleshooting

- **Backing Up / Syncing Study State**: All session completions, 7-stage checkoffs, lab notes, ICLR paper reviews, and custom Frontier Radar dossiers are stored in browser `localStorage` (`lmse.studio.v2`). Use **Progress & Backup → Export Backup JSON** regularly to back up or transfer state across devices via **Import Backup JSON**.
- **Browser Showing Stale Assets After `git pull`**: Perform a hard refresh (`Ctrl + Shift + R` on Windows/Linux or `Cmd + Shift + R` on macOS).
- **Restricted Networks / Blocked YouTube Embeds**: Every session includes a direct **Open on YouTube / Open Official Lecture** button alongside the inline player.
- **Quick Static Integrity Check After Editing `dist/`**:
  ```bash
  for f in dist/*.js dist/data/*.js; do node --check "$f" || exit 1; done
  ```
