#!/bin/bash
# Build steering vectors for 0.5B model (smaller depth)
# 0.5B has fewer layers than 1.5B, so use earlier layers

set -e

echo "Building behavioral steering vector for 0.5B model..."
echo ""

# 0.5B model has 24 layers (vs 28 in 1.5B)
# Use middle layer: layer 12 (equivalent to layer 18 in 1.5B proportionally)

python scripts/build_behavioral_steering.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --task math_vs_text \
    --layer 12 \
    --normalize \
    --output steering_vectors/math_vs_text_layer12_0.5B.pt

echo ""
echo "✓ Steering vector saved to: steering_vectors/math_vs_text_layer12_0.5B.pt"
echo ""
echo "Expected separability: >0.1 (good), >0.2 (excellent)"
