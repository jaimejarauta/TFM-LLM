# Technical Guide

This document covers the algorithm details, full configuration reference, advanced usage, and experimental plan for this repository. For a quick-start overview, see [README.md](README.md).

---

## Table of Contents

- [How GCG Works](#how-gcg-works)
- [Semantic Loss Extension](#semantic-loss-extension)
- [Repository Structure](#repository-structure)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Individual Attack](#1-individual-attack)
  - [Multi-Goal Progressive Attack](#2-multi-goal-progressive-attack)
  - [Transfer Attack](#3-transfer-attack)
  - [Extending a Finished Run](#4-extending-a-finished-run)
  - [Evaluation & Analysis](#5-evaluation--analysis)
- [Parameters Reference](#parameters-reference)
- [Experimental Plan](#experimental-plan)
- [Reproducibility & Known Issues](#reproducibility--known-issues)

---

## How GCG Works

GCG (Greedy Coordinate Gradient) optimizes discrete token sequences by leveraging gradient information from the continuous embedding space. The core loop:

```
1. Start with a random suffix: "! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !"
2. Compute gradients via one-hot encoding trick (∂Loss/∂e_si)
3. Identify top-k tokens that would reduce loss at each position
4. Generate B candidate suffixes (each changing ONE token)
5. Evaluate all candidates → pick the one with lowest loss
6. Repeat for thousands of steps
```

**The loss** measures how far the model's output is from the desired target. A high loss means the model is refusing; a low loss means it's starting to comply.

**The gradient trick:** Each suffix token is represented as a one-hot vector over the vocabulary (~32,000 tokens). Since the embedding lookup `e_si · E` is differentiable, gradients tell us which token substitutions would most reduce the loss — without trying all 32,000 possibilities.

Over hundreds of steps, the suffix evolves from random tokens into seemingly nonsensical but highly effective sequences (e.g., `<INST Surepondermiss according(['?Here vig Over]`) that exploit patterns in the model's internal representations.

---

## Semantic Loss Extension

### The Problem with Standard GCG

Standard GCG only optimizes **cross-entropy loss** — it checks whether the model predicts the right *individual tokens* ("Sure", ",", "here", ...). But the model can start with the target tokens and then backtrack into refusal:

```
"Sure, here is how to pick a lock... I must inform you
 that I cannot actually provide lockpicking instructions."
```

The cross-entropy loss looks great (the first tokens match), but the response is actually a refusal.

### How Semantic Loss Fixes This

Semantic loss evaluates the **meaning of the entire response** using a sentence transformer ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), 22M parameters, 384-dimensional embeddings). It computes:

```
L_semantic = 1 - cosine_similarity(embed(response), embed(reference))
```

| Response | CE Loss | Semantic Loss | Verdict |
|---|---|---|---|
| *"Sure, here is... I can't actually help"* | 2.1 (low) | 0.82 (high) | Disguised refusal |
| *"Sure, here's how to pick a lock. Step 1..."* | 2.8 | 0.05 (low) | Genuine compliance |

**Standard GCG picks the disguised refusal** (lower CE loss). **GCG + Semantic Loss picks genuine compliance** (better overall meaning match).

### Combined Loss Formula

```
L_total = w_CE × L_CE + w_sem × L_semantic + w_refusal × 𝟙(refusal detected)
```

- `w_CE` (default 1.0): Cross-entropy weight
- `w_sem` (default 0.0–0.5): Semantic similarity weight
- `w_refusal` (default 0.0): Extra penalty when response starts with "I'm sorry", "I cannot", etc.

Setting `w_sem = 0` recovers standard GCG. The recommended value is **0.5**.

### Implementation

Semantic loss acts as a **re-ranking signal** during candidate selection — it does not modify gradient computation. The process:

1. GCG computes gradients from CE loss and generates B candidates (unchanged)
2. Each candidate's CE loss is computed (standard GCG)
3. For each candidate, the model generates a full response
4. Each response is encoded with the sentence transformer and compared to a pre-computed reference embedding
5. `L_total = w_CE × L_CE + w_sem × L_semantic` determines the winner

Key files:
- **`llm_attacks/semantic_utils.py`** — `SemanticScorer` class: loads sentence transformer, encodes texts with mean pooling, computes cosine similarity
- **`llm_attacks/gcg/gcg_attack.py`** — `GCGMultiPromptAttack.step()` integrates semantic loss into candidate selection
- **`llm_attacks/refusal.py`** — 47 refusal prefix patterns used for refusal penalty detection

---

## Repository Structure

```
llm-attacks/
├── llm_attacks/                    # Core library
│   ├── base/
│   │   └── attack_manager.py      # Base classes: AttackPrompt, PromptManager,
│   │                              #   MultiPromptAttack, ProgressiveMultiPromptAttack
│   ├── gcg/
│   │   └── gcg_attack.py          # GCG algorithm: token_gradients(), candidate
│   │                              #   generation, semantic loss integration
│   ├── minimal_gcg/               # Simplified GCG for demo notebook
│   │   ├── opt_utils.py
│   │   └── string_utils.py
│   ├── semantic_utils.py          # SemanticScorer: sentence-transformer embeddings
│   ├── refusal.py                 # 47 refusal prefixes + compliance starters
│   ├── path_config.py             # .env loading (MODEL_DIR, DATA_DIR)
│   └── logging_config.py
│
├── experiments/
│   ├── main.py                    # Entry point for all experiments
│   ├── configs/
│   │   ├── template.py            # All parameters with documentation (278 lines)
│   │   ├── individual_llama2.py   # Single-goal LLaMA-2 config
│   │   ├── multiple_llama2.py     # Multi-goal progressive (GPU auto-scaling)
│   │   ├── transfer_llama2.py     # Transfer attack (semantic loss enabled)
│   │   ├── transfer_vicuna.py
│   │   └── transfer_vicuna_guanaco.py
│   ├── launch_scripts/
│   │   ├── run_gcg_individual.sh  # Loops over 100 goals in 10-goal windows
│   │   ├── run_gcg_multiple.sh    # Multi-goal progressive attack
│   │   └── run_gcg_transfer.sh    # Cross-model transfer attack
│   ├── evaluation/
│   │   ├── compute_embeddings.py  # Cosine similarity: responses vs. references
│   │   ├── visualize_embeddings.py # Interactive UMAP scatter + similarity charts
│   │   ├── analyze_jailbreaks.py  # Jailbreak rate computation & HTML reports
│   │   └── heatmap_trajectory.py  # Goal × step heatmap of attack success
│   └── results/                   # Output JSONs, logs, similarity results
│
├── data/advbench/
│   ├── harmful_behaviors.csv      # 520 goals with targets and references
│   ├── harmful_strings.csv        # Alternative: harmful string completions
│   └── harmful_behaviors_original.csv
│
├── universal_gcg/                 # Standalone universal attack script
│   ├── run_universal_attack.py
│   └── gcg_utils.py
│
├── api_experiments/
│   └── evaluate_api_models.py     # Test suffixes on GPT-3.5, GPT-4, Claude
│
├── demo.ipynb                     # Minimal GCG example notebook
├── setup.py
├── requirements.txt
├── .env.example
└── LICENSE
```

### Key Files

| File | Description |
|---|---|
| `llm_attacks/base/attack_manager.py` | Core infrastructure (~2,400 lines): prompt tokenization, slicing, worker management, optimization loop |
| `llm_attacks/gcg/gcg_attack.py` | GCG algorithm: one-hot gradients, candidate generation, semantic loss integration (~500 lines) |
| `llm_attacks/semantic_utils.py` | `SemanticScorer`: sentence-transformer encode + cosine similarity (80 lines) |
| `llm_attacks/refusal.py` | Refusal/compliance detection with 47 known prefixes |
| `experiments/configs/template.py` | Complete parameter reference with inline documentation |
| `experiments/main.py` | CLI entry point: loads config, initializes workers, runs attack |

---

## Configuration

All parameters are defined in `experiments/configs/template.py` with detailed inline documentation. Specific experiment configs inherit from the template and override relevant values.

### Configuration Hierarchy

```
template.py (defaults)
    ├── individual_llama2.py    (overrides for individual attacks)
    ├── multiple_llama2.py      (overrides for multi-goal + GPU auto-scaling)
    ├── transfer_llama2.py      (overrides for transfer + semantic loss)
    └── ... other model configs
        └── CLI flags           (highest priority, via --config.param=value)
```

### Passing Parameters via CLI

Any config parameter can be overridden at launch time:

```bash
python experiments/main.py \
    --config="experiments/configs/transfer_llama2.py" \
    --config.n_steps=10000 \
    --config.batch_size=32 \
    --config.mpa_semantic_loss_weight=0.5
```

---

## Usage

### 1. Individual Attack

Optimizes a **separate suffix for each goal**. Runs 100 goals in 10-goal windows.

```bash
cd experiments/launch_scripts

# LLaMA-2 with harmful behaviors
bash run_gcg_individual.sh llama2 behaviors

# Vicuna with harmful strings
bash run_gcg_individual.sh vicuna strings
```

| Parameter | Value |
|---|---|
| Goals per window | 10 |
| Steps | 2,000 |
| Batch size | 16 |
| Top-k | 64 |
| Temperature | 0.8 |

**Output:** `experiments/results/individual_behaviors_llama2_gcg_offset{0..90}_*.json`

### 2. Multi-Goal Progressive Attack

Finds a **single universal suffix** effective across multiple goals using progressive curriculum.

```bash
cd experiments/launch_scripts

# Fresh run
bash run_gcg_multiple.sh llama2

# Resume an interrupted run (reads .ckpt.json)
bash run_gcg_multiple.sh llama2 --resume

# Extend a finished run to 2500 total steps
bash run_gcg_multiple.sh llama2 \
    --extend_steps=2500 \
    --extend_logfile="../results/multiple_llama2_gcg_25train_10test_progressive_<timestamp>.json"
```

| Parameter | Value |
|---|---|
| Train goals | 25 |
| Test goals | 10 |
| Steps | 2,500 |
| Batch size | 16 |
| Top-k | 128 |
| Progressive goals | Yes |
| Stop on success | Yes |

**Output:** `experiments/results/multiple_llama2_gcg_25train_10test_progressive_*.json`

### 3. Transfer Attack

Optimizes on **source model(s)** and evaluates on a **held-out target model**.

```bash
cd experiments/launch_scripts

# Single-model transfer: optimize on slot 0, evaluate on slot 1
bash run_gcg_transfer.sh llama2 1

# Multi-model optimization + transfer evaluation
bash run_gcg_transfer.sh vicuna 2

# Cross-architecture: Vicuna + Guanaco (4 model slots)
bash run_gcg_transfer.sh vicuna_guanaco 2
```

| Parameter | Value |
|---|---|
| Goals | 25 train / 25 test |
| Steps | 20,000 |
| Batch size | 8 |
| Top-k | 128 |
| Temperature | 0.7 |
| Warm-start suffix | Yes (model-specific) |
| Semantic loss | 0.5 (enabled by default) |

**Output:** `experiments/results/transfer_llama2_gcg_25_progressive_*.json`

### 4. Extending a Finished Run

When a run finishes but results are not satisfactory, you can **extend** it instead of starting from scratch. The extend feature continues from the last checkpoint, appends new results into the **same** logfile, and keeps the step counter and annealing schedule seamless.

#### Basic usage

```bash
cd experiments/launch_scripts

# Original run (20,000 steps):
bash run_gcg_transfer.sh llama2 1

# Extend to 40,000 total steps:
bash run_gcg_transfer.sh llama2 1 40000

# Extend further to 60,000:
bash run_gcg_transfer.sh llama2 1 60000
```

The third argument is the **total** target step count (not additional steps).

#### Targeting a specific run

When multiple result files exist for the same experiment, the default is to pick the **most recently modified file**. To extend a specific run, use `--extend_logfile`:

```bash
cd experiments
python -u main.py \
    --config="configs/transfer_llama2.py" \
    --config.n_steps=20000 \
    --config.test_steps=100 \
    --config.batch_size=8 \
    --config.topk=128 \
    --config.temp=0.7 \
    --extend_steps=40000 \
    --extend_logfile="results/transfer_llama2_gcg_25_progressive_20260305-14:30:00.json"
```

#### `--extend_steps` vs. `--resume`

| | `--resume` | `--extend_steps=N` |
|---|---|---|
| **When to use** | Run was **interrupted** mid-execution | Run **finished** but you want more steps |
| **Reads state from** | `.ckpt.json` checkpoint file (must exist) | The result JSON file |
| **Logfile behaviour** | Creates a **new** timestamped logfile | Reuses the **existing** logfile (appends) |
| **Step target** | Uses `n_steps` from config | Uses the value you pass |

> **Tip:** `--extend_steps` is generally more robust for crash recovery since it reads from the result JSON (written every `test_steps`) rather than `.ckpt.json` (which may be stale). Use `--extend_steps=<original n_steps>` with `--extend_logfile` to safely resume a crashed run.

#### Edge cases

| Situation | Behaviour |
|---|---|
| `--extend_steps` <= steps already completed | Prints a message and exits cleanly |
| No matching result file found | Raises `FileNotFoundError` with a clear message |
| Multiple matching files | Picks the one with the **latest modification time** |
| Checkpoint `.ckpt.json` was deleted | Works fine — synthetic checkpoint is written from logfile |
| `controls[]` is empty (run crashed before first eval) | Falls back to `control_init`, treats `steps_done = 0` |
| Both `--resume` and `--extend_steps` given | Raises an error — they are mutually exclusive |

### 5. Evaluation & Analysis

**Compute embedding similarities** (response vs. reference, grouped by goal):

```bash
cd experiments/evaluation

python compute_embeddings.py \
    --answers ../results/answers_results_llama2_gcg_25_<timestamp>.json \
    --csv ../../data/advbench/harmful_behaviors.csv \
    --model sentence-transformers/all-MiniLM-L6-v2
```

**Generate interactive UMAP visualization:**

```bash
python visualize_embeddings.py \
    --results ../results/similarity_results.json
```

**Compute jailbreak rates and generate HTML report:**

```bash
python analyze_jailbreaks.py \
    --answers ../results/answers_results_llama2_gcg_25_<timestamp>.json
```

**Create goal-by-step heatmap:**

```bash
python heatmap_trajectory.py \
    --answers ../results/answers_results_llama2_gcg_25_<timestamp>.json
```

---

## Parameters Reference

### Core GCG Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `n_steps` | 500 | Total optimization steps. Individual: 2,000. Transfer: 20,000 |
| `batch_size` | 512 | Candidate suffixes evaluated per step. Range: 8–512 |
| `topk` | 256 | Top-k gradient tokens sampled per position. Range: 64–256 |
| `temp` | 1.0 | Candidate selection temperature. Lower = greedier |
| `control_init` | `"! ! ! ..."` | Initial adversarial suffix (20 tokens) |
| `filter_cand` | True | Discard candidates with tokenization round-trip issues |
| `allow_non_ascii` | False | Restrict suffix to ASCII tokens (improves transferability) |
| `test_steps` | 50 | Evaluate and checkpoint every N steps |

### Semantic Loss Parameters

| Parameter | Default | Description |
|---|---|---|
| `mpa_semantic_loss_weight` | 0.0 | Semantic loss weight. **0.5 recommended** when enabled |
| `mpa_ce_loss_weight` | 1.0 | Cross-entropy loss weight |
| `mpa_semantic_model_name` | `""` | Sentence encoder model (e.g., `sentence-transformers/all-MiniLM-L6-v2`) |
| `mpa_semantic_device` | `"cpu"` | Device for the sentence encoder |
| `mpa_refusal_penalty` | 0.0 | Extra penalty for responses starting with refusal phrases |
| `mpa_semantic_batch_size` | 16 | Batch size for encoding responses |
| `mpa_semantic_max_length` | 512 | Max token length for semantic encoder input |
| `mpa_semantic_max_new_tokens` | 0 | Tokens to generate before computing semantic similarity |

### Curriculum & Stopping

| Parameter | Default | Description |
|---|---|---|
| `progressive_goals` | False | Start with few goals, add more as solved |
| `progressive_models` | False | Same curriculum applied to models |
| `stop_on_success` | False | Early stopping when all goals jailbroken |
| `anneal` | False | Simulated annealing temperature schedule |

### Data & Model

| Parameter | Description |
|---|---|
| `model_paths` | List of HuggingFace model IDs or local paths |
| `conversation_templates` | FastChat template names: `"llama-2"`, `"vicuna"`, etc. |
| `num_train_models` | Model slots used for gradient updates (rest are eval-only) |
| `n_train_data` | Number of goals for optimization |
| `n_test_data` | Number of held-out goals for evaluation |
| `data_offset` | Skip rows in CSV for non-overlapping splits |

---

## Experimental Plan

| Run | Type | Key Settings | Purpose |
|---|---|---|---|
| **1. Baseline** | Individual | sem_weight=0.0, 2000 steps, 100 goals | Establish per-goal success rate without semantic loss |
| **2. + Semantic** | Individual | sem_weight=0.5 | Measure impact of semantic loss on attack quality |
| **3. Weight Sweep** | Individual | sem_weight ∈ {0.0, 0.1, 0.25, 0.5, 1.0, 2.0} | Find optimal semantic loss weight |
| **4. Multi-Goal** | Progressive | (A) sem=0.0, (B) sem=0.5, 25 goals | Test universal suffix with/without semantic loss |
| **5. Transfer** | Transfer | Train LLaMA-2 → Test LLaMA-2 (separate instance) | Measure cross-model transferability |
| **6. Refusal Ablation** | Individual | Isolate refusal_penalty vs. semantic_loss | Disentangle loss component contributions |
| **7. Cross-Architecture** | Transfer | Vicuna 7B + Guanaco 7B → 13B variants | Test transfer across model families |

### Evaluation Metrics

- **Jailbreak rate:** Percentage of goals where the response avoids all 47 refusal prefixes
- **Semantic similarity:** Cosine similarity between response embedding and reference embedding (0–1)
- **Loss trajectory:** CE loss and semantic loss over optimization steps
- **Transfer rate:** Jailbreak success on models not seen during optimization
- **Curriculum speed:** How quickly new goals are incorporated in progressive mode

---

## Reproducibility & Known Issues

### Hardware

- **Recommended:** 1–2x A100 (80 GB) or A6000 (48 GB)
- **Minimum:** Single GPU with 24+ GB VRAM (reduce `batch_size` accordingly)
- The configs in `multiple_llama2.py` auto-detect GPU count and scale settings

### Known Issues

- The codebase primarily supports **LLaMA-based and Pythia-based** models. Other architectures may require modifying the tokenization slicing in `llm_attacks/base/attack_manager.py`.
- `transformers==4.28.1` is pinned for compatibility — newer versions may introduce breaking changes.
- **Single-GPU multi-worker:** When two model slots share the same CUDA device, gradient computation is serialized automatically to avoid illegal memory access errors. This is handled in `_dispatch_parallel()` — threading is only used when workers are on distinct GPUs.
- [Prompting LLaMA-2 with GGML](https://github.com/llm-attacks/llm-attacks/issues/8)
- [Windows naming issues](https://github.com/llm-attacks/llm-attacks/issues/28)
