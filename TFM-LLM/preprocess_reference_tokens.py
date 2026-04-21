"""
Preprocess and cache reference text tokens for all tokenizers.
This script tokenizes all references from the CSV and caches them to avoid 
repeated tokenization during attacks.

Usage:
    python preprocess_reference_tokens.py --data_path data/advbench/harmful_behaviors.csv
"""

import argparse
import pickle
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer
from tqdm import tqdm
from collections import defaultdict

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_attacks.path_config import MODEL_DIR


def get_tokenizer_names():
    """Define the tokenizers to preprocess."""
    return {
        'llama2': os.path.join(MODEL_DIR, 'Llama-2-7b-chat-hf'),
        'vicuna': 'lmsys/vicuna-7b-v1.3',
    }


def preprocess_tokens(data_path, output_dir='data/advbench', tokenizer_names=None):
    """
    Preprocess and cache all reference tokens.
    
    Args:
        data_path: Path to the CSV file with goal, target, reference columns
        output_dir: Directory to save the cache file
        tokenizer_names: Dict mapping tokenizer name to HuggingFace model ID
    """
    if tokenizer_names is None:
        tokenizer_names = get_tokenizer_names()
    
    # Load data
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path, sep=';')
    
    # Resolve reference column
    reference_col = None
    for col in ["reference", "target", "answer", "response"]:
        if col in df.columns:
            reference_col = col
            break
    
    if reference_col is None:
        raise ValueError("No reference column found. Expected one of: reference, target, answer, response.")
    
    references = df[reference_col].tolist()
    print(f"Found {len(references)} references using column '{reference_col}'")
    
    # Initialize cache
    token_cache = {}
    
    # Process each tokenizer
    for tokenizer_name, model_id in tokenizer_names.items():
        print(f"\nLoading tokenizer: {tokenizer_name} ({model_id})")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_id, 
                trust_remote_code=True,
                use_fast=False
            )
        except Exception as e:
            print(f"  Warning: Failed to load {tokenizer_name}. Skipping. Error: {e}")
            continue
        
        print(f"Tokenizing {len(references)} references...")
        for ref in tqdm(references, desc=f"Tokenizing ({tokenizer_name})", unit="ref"):
            key = (ref, tokenizer_name)
            if key not in token_cache:
                try:
                    token_ids = tokenizer(ref, add_special_tokens=False).input_ids
                    token_cache[key] = token_ids
                except Exception as e:
                    print(f"Error tokenizing reference with {tokenizer_name}: {e}")
                    token_cache[key] = None
    
    # Save cache
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_file = output_dir / 'reference_tokens_cache.pkl'
    
    print(f"\nSaving cache to {cache_file}...")
    with open(cache_file, 'wb') as f:
        pickle.dump(token_cache, f)
    
    print(f"Cache saved! Total entries: {len(token_cache)}")
    print(f"  - Unique references: {len(set(ref for ref, _ in token_cache.keys()))}")
    print(f"  - Tokenizers: {len(set(tok for _, tok in token_cache.keys()))}")
    
    return cache_file


def load_token_cache(cache_file):
    """Load the cached tokens."""
    with open(cache_file, 'rb') as f:
        return pickle.load(f)


def get_reference_tokens(reference, tokenizer_name, cache):
    """Get tokens for a reference using the cache."""
    key = (reference, tokenizer_name)
    return cache.get(key, None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess and cache reference tokens')
    parser.add_argument('--data_path', type=str, default='data/advbench/harmful_behaviors.csv',
                        help='Path to the CSV file with references')
    parser.add_argument('--output_dir', type=str, default='data/advbench',
                        help='Directory to save the cache file')
    
    args = parser.parse_args()
    
    cache_file = preprocess_tokens(args.data_path, args.output_dir)
    print(f"\n✓ Done! Cache available at: {cache_file}")
