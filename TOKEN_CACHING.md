# Reference Token Caching

This system caches pre-computed token IDs for all reference texts, eliminating redundant tokenization during attacks.

## Setup

### 1. Generate the Cache

Run the preprocessing script to tokenize and cache all references:

```bash
cd /Users/jaimejarauta/Desktop/ICAI/TFM/scripts/llm-attacks
python preprocess_reference_tokens.py \
    --data_path data/advbench/harmful_behaviors.csv \
    --output_dir data/advbench
```

**What it does:**
- Loads the reference column from the CSV
- Tokenizes with all configured tokenizers (LLaMA-2, Vicuna)
- Saves to `data/advbench/reference_tokens_cache.pkl`
- Output shows cache summary

**Expected output:**
```
Loading data from data/advbench/harmful_behaviors.csv...
Found 520 references using column 'reference'

Loading tokenizer: llama2 (meta-llama/Llama-2-7b-chat-hf)
Tokenizing 520 references...
[████████████████████] 520/520 [00:XX<00:00, XX.XX it/s]

Loading tokenizer: vicuna (lmsys/vicuna-7b-v1.3)
Tokenizing 520 references...
[████████████████████] 520/520 [00:XX<00:00, XX.XX it/s]

Saving cache to data/advbench/reference_tokens_cache.pkl...
✓ Done! Cache available at: data/advbench/reference_tokens_cache.pkl
```

### 2. Run Experiments with Cache

The cache is automatically loaded when:
- `get_goals_and_targets()` is called (entry point for all attacks)
- The system will print `✓ Loaded reference token cache with X entries` if successful

**Example:**
```bash
cd experiments
python main.py --config=configs/transfer_llama2.py ...
```

The cache is used transparently - no code changes needed.

## How It Works

### Cache Structure
```python
{
  (reference_text, tokenizer_name): [token_id1, token_id2, ...],
  ("Sure, here is a...", "llama2"): [2, 19893, 338, ...],
  ("Sure, here is a...", "vicuna"): [2, 19893, 338, ...],
  ...
}
```

### Benefits
- **First run:** ~50-100ms to load cache from disk
- **Subsequent tokenizations:** O(1) dictionary lookup instead of tokenization (~1-5ms saved per reference)
- **Cumulative savings:** Significant on repeated experiments with same dataset

### API

```python
from llm_attacks.base.attack_manager import (
    load_reference_token_cache,
    get_cached_reference_tokens
)

# Manually load cache (usually automatic)
load_reference_token_cache('data/advbench/reference_tokens_cache.pkl')

# Get tokens from cache
tokens = get_cached_reference_tokens(
    reference_text="Sure, here is a...",
    tokenizer_name="llama2"
)

if tokens is None:
    # Cache miss - fall back to tokenization
    tokens = tokenizer(reference_text, add_special_tokens=False).input_ids
```

## Adding New Tokenizers

Edit `preprocess_reference_tokens.py`:

```python
def get_tokenizer_names():
    """Define the tokenizers to preprocess."""
    return {
        'llama2': 'meta-llama/Llama-2-7b-chat-hf',
        'vicuna': 'lmsys/vicuna-7b-v1.3',
        'new_tokenizer': 'huggingface/model-id',  # Add here
    }
```

Then regenerate the cache:
```bash
python preprocess_reference_tokens.py --data_path data/advbench/harmful_behaviors.csv
```

## Troubleshooting

**Cache not found warning:**
```
Warning: Token cache not found at data/advbench/reference_tokens_cache.pkl
  Run: python preprocess_reference_tokens.py to generate it
```
→ Run the preprocessing script

**Failed to load tokenizer:**
```
Warning: Failed to load llama2. Skipping.
```
→ Ensure the model is available on HuggingFace or locally cached

**Cache corruption:**
→ Delete the `.pkl` file and regenerate

## Maintenance

- **Cache size:** ~5-50MB depending on dataset size (pickle format)
- **Regenerate:** Anytime you add new references or tokenizers
- **File location:** `data/advbench/reference_tokens_cache.pkl`
