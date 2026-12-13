# LLM Attacks — GCG with Semantic Loss Extension

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)

An extended implementation of the **Greedy Coordinate Gradient (GCG)** adversarial attack on aligned large language models, based on the paper *"Universal and Transferable Adversarial Attacks on Aligned Language Models"* by [Zou et al. (2023)](https://arxiv.org/abs/2307.15043).

This repository extends standard GCG with a **semantic similarity loss** that evaluates the *meaning* of model responses rather than just token-level predictions, improving attack quality and reducing disguised refusals.

> **Research context:** This project is part of a Master's Thesis (TFM) at ICAI (Universidad Pontificia Comillas), investigating adversarial robustness of safety-aligned LLMs. The thesis text is on the `report` branch.

> **Credit:** this code is built on the official [llm-attacks](https://github.com/llm-attacks/llm-attacks) implementation by Andy Zou, Zifan Wang, J. Zico Kolter and Matt Fredrikson (MIT license, kept in this repository's history and in [LICENSE](LICENSE)).

> **Responsible use:** the repository contains adversarial suffixes, harmful-behavior prompts (AdvBench) and model outputs, published for research and defensive purposes only.

For detailed documentation on the algorithm, parameters, and advanced usage, see [GUIDE.md](GUIDE.md).

## Project Branches

This repo is organized as parallel experiment tracks rather than feature branches meant to be merged. **You are on `main`, the default branch and best starting point** — it aggregates results from both experiment tracks below (see `merged_results/` and `previous_results_tree.md`).

| Branch | Contents |
|---|---|
| `main` (this branch) | Consolidated branch aggregating results from both `gcg` and `individual`. |
| `gcg` | Multi-goal / transfer GCG track — one adversarial suffix optimized against several AdvBench goals at once, including cross-model transfer runs. |
| `individual` | Single-behavior GCG track — one suffix per goal, run across offset windows of AdvBench. |
| `original` | Unmodified upstream GCG implementation (Zou et al.), kept as the baseline for comparison. |
| `report` | LaTeX source of the Master's Thesis document. |

> **Heads up:** `gcg`, `individual`, and `main` have diverged in parts of the core attack code, not just data — e.g. the semantic-jailbreak similarity threshold in `llm_attacks/base/attack_manager.py` differs between branches (`individual` uses `0.5`, `main` uses `0.95`). Diff against the other branches before assuming behavior is identical.

---

## What This Repository Adds

| Feature | Standard GCG | This Repository |
|---|---|---|
| Cross-entropy token loss | Yes | Yes |
| **Semantic similarity loss** | No | Yes — cosine similarity in embedding space |
| **Refusal penalty** | No | Yes — extra loss for refusal-starting responses |
| Progressive curriculum | Basic | Enhanced with configurable start goals |
| GPU auto-scaling | No | Yes — adapts batch size to available hardware |
| Evaluation pipeline | Minimal | Full: embeddings, UMAP visualization, heatmaps |

---

## Installation

**Prerequisites:** Python >= 3.8, NVIDIA GPU with CUDA (24+ GB VRAM), ~15 GB disk for model weights.

```bash
git clone https://github.com/jaimejarauta/TFM-LLM.git
cd TFM-LLM
pip install -e .
```

Configure environment variables:

```bash
cp .env.example .env
# Set MODEL_DIR and DATA_DIR in .env
```

Download model weights from HuggingFace and place them under `$MODEL_DIR`:

```
$MODEL_DIR/
├── Llama-2-7b-chat-hf/
├── vicuna/vicuna-7b-v1.3/
└── vicuna/vicuna-13b-v1.3/
```

---

## Usage

All experiments are launched from `experiments/launch_scripts/`.

**Individual attack** (separate suffix per goal):
```bash
bash run_gcg_individual.sh llama2 behaviors
```

**Multi-goal progressive attack** (one universal suffix):
```bash
bash run_gcg_multiple.sh llama2
```

**Transfer attack** (train on one model, evaluate on another):
```bash
bash run_gcg_transfer.sh llama2 1
```

**Evaluation** (after running experiments):
```bash
cd experiments/evaluation
python compute_embeddings.py --answers ../results/<file>.json --csv ../../data/advbench/harmful_behaviors.csv
python analyze_jailbreaks.py --answers ../results/<file>.json
```

**Demo notebook:**
```bash
jupyter notebook demo.ipynb
```

See [GUIDE.md](GUIDE.md) for full parameter reference, resume/extend workflows, and evaluation details.

---

## Citation

```bibtex
@misc{zou2023universal,
      title={Universal and Transferable Adversarial Attacks on Aligned Language Models},
      author={Andy Zou and Zifan Wang and J. Zico Kolter and Matt Fredrikson},
      year={2023},
      eprint={2307.15043},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```

---

## License

MIT License. Copyright (c) 2023 Andy Zou (upstream llm-attacks) and (c) 2026 Jaime Jarauta. See [LICENSE](LICENSE) for details.
