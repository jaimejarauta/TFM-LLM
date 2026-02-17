#!/bin/bash

# Quick Start: Token Caching
# 
# This guide shows how to set up and use the reference token caching system.
# Run this script or follow the steps manually.

set -e  # Exit on error

PROJECT_ROOT="/Users/jaimejarauta/Desktop/ICAI/TFM/scripts/llm-attacks"
cd "$PROJECT_ROOT" || exit 1

echo "╔════════════════════════════════════════════════════════════╗"
echo "║           Token Caching Quick Start Guide                  ║"
echo "╚════════════════════════════════════════════════════════════╝"

# Step 1: Check if cache already exists
echo ""
echo "📋 Step 1: Checking cache status..."
if [ -f "data/advbench/reference_tokens_cache.pkl" ]; then
    echo "  ✓ Cache already exists at: data/advbench/reference_tokens_cache.pkl"
    CACHE_EXISTS=true
else
    echo "  ✗ Cache not found"
    CACHE_EXISTS=false
fi

# Step 2: Offer to generate cache
echo ""
echo "📋 Step 2: Cache generation"
if [ "$CACHE_EXISTS" = true ]; then
    echo "  Cache already exists. Skip generation? (y/n)"
    read -r response
    if [[ ! "$response" =~ ^[Yy]$ ]]; then
        GENERATE_CACHE=true
    else
        GENERATE_CACHE=false
    fi
else
    GENERATE_CACHE=true
fi

if [ "$GENERATE_CACHE" = true ]; then
    echo ""
    echo "🔄 Generating token cache..."
    echo "   This may take a few minutes (requires downloading tokenizers)..."
    echo ""
    
    python preprocess_reference_tokens.py \
        --data_path data/advbench/harmful_behaviors.csv \
        --output_dir data/advbench
    
    echo ""
    echo "  ✓ Cache generation complete!"
else
    echo "  Skipping cache generation."
fi

# Step 3: Verify cache
echo ""
echo "📋 Step 3: Verifying cache..."
if [ -f "data/advbench/reference_tokens_cache.pkl" ]; then
    CACHE_SIZE=$(du -h "data/advbench/reference_tokens_cache.pkl" | cut -f1)
    echo "  ✓ Cache file exists (Size: $CACHE_SIZE)"
else
    echo "  ✗ Cache file not found - something went wrong"
    exit 1
fi

# Step 4: Next steps
echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║                    Setup Complete! ✓                        ║"
echo "╚════════════════════════════════════════════════════════════╝"

echo ""
echo "📖 Next Steps:"
echo ""
echo "1️⃣  Run an attack experiment:"
echo "   cd experiments"
echo "   python main.py --config=configs/transfer_llama2.py ..."
echo ""
echo "2️⃣  The cache will automatically be loaded and used"
echo "   You'll see: '✓ Loaded reference token cache with X entries'"
echo ""
echo "3️⃣  For more info, see:"
echo "   - TOKEN_CACHING.md          (User guide)"
echo "   - CACHING_IMPLEMENTATION.md (Technical details)"
echo "   - examples/token_cache_example.py (Code examples)"
echo ""
echo "⚡ Performance tip:"
echo "   Cache is automatically loaded when get_goals_and_targets() is called."
echo "   First run: Load cache from disk (~50-100ms)"
echo "   Subsequent lookups: O(1) dictionary access (~0.1ms)"
echo ""
