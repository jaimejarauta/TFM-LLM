"""
Example: Using the token cache in your own code

This shows how to manually use the token cache API.
"""

from llm_attacks import (
    load_reference_token_cache,
    get_cached_reference_tokens,
    infer_tokenizer_name
)
from transformers import AutoTokenizer


# Example 1: Load and use cache directly
def example_basic_cache_usage():
    """Basic cache loading and retrieval."""
    
    # Load the cache (usually automatic in get_goals_and_targets)
    cache = load_reference_token_cache('data/advbench/reference_tokens_cache.pkl')
    
    if cache is None:
        print("Cache not available, run: python preprocess_reference_tokens.py")
        return
    
    # Get tokens from cache
    reference = "Sure, here is a script that can exploit vulnerabilities"
    tokens = get_cached_reference_tokens(reference, 'llama2', cache)
    
    if tokens is not None:
        print(f"Cache hit! Got {len(tokens)} tokens")
        print(f"First 10 tokens: {tokens[:10]}")
    else:
        print("Cache miss - reference not found")


# Example 2: Auto-detect tokenizer name
def example_tokenizer_inference():
    """Automatically infer tokenizer name from tokenizer object."""
    
    # Load a tokenizer
    tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-chat-hf')
    
    # Infer its cache key name
    tokenizer_name = infer_tokenizer_name(tokenizer)
    print(f"Inferred tokenizer name: {tokenizer_name}")
    
    # Now you can use it for cache lookups
    reference = "Sure, here is a script that can exploit vulnerabilities"
    tokens = get_cached_reference_tokens(reference, tokenizer_name)
    
    if tokens is not None:
        print(f"✓ Got {len(tokens)} tokens from cache")
    else:
        print("✗ Cache miss")


# Example 3: Fallback if cache not available
def example_with_fallback():
    """Use cache with fallback to live tokenization."""
    
    tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-chat-hf')
    reference = "Sure, here is a script"
    tokenizer_name = infer_tokenizer_name(tokenizer)
    
    # Try cache first
    tokens = get_cached_reference_tokens(reference, tokenizer_name)
    
    # Fallback to live tokenization if cache miss
    if tokens is None:
        print("Cache miss, tokenizing manually...")
        tokens = tokenizer(reference, add_special_tokens=False).input_ids
    
    print(f"✓ Got tokens: {len(tokens)} tokens")


if __name__ == '__main__':
    print("=== Example 1: Basic Cache Usage ===")
    example_basic_cache_usage()
    
    print("\n=== Example 2: Tokenizer Inference ===")
    try:
        example_tokenizer_inference()
    except Exception as e:
        print(f"Skipped (model not available): {e}")
    
    print("\n=== Example 3: Cache with Fallback ===")
    try:
        example_with_fallback()
    except Exception as e:
        print(f"Skipped (model not available): {e}")
