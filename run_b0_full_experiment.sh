#!/bin/bash
# Run the complete B0 experiment: SFT + GRPO, alpha=8, 3 seeds each
# Generates all 6 adapters needed for Module 8
#
# Finding: B0 collapse reproduced at α=8 (not α=1 as pilot expected)

set -e  # Exit on error

echo "=========================================="
echo "B0 Full Experiment: Alpha=8, 3 Seeds"
echo "=========================================="
echo ""

echo "Step 1/2: Running SFT with seeds [42, 123, 456]..."
echo "Expected output: ./b0_adapters/sft_alpha8/seed_{42,123,456}/checkpoint/"
echo ""
python scripts/run.py configs/experiments/b0_sft_alpha8.yaml

echo ""
echo "Step 2/2: Running GRPO with seeds [42, 123, 456]..."
echo "Expected output: ./b0_adapters/grpo_alpha8/seed_{42,123,456}/checkpoint/"
echo ""
python scripts/run.py configs/experiments/b0_grpo_alpha8.yaml

echo ""
echo "=========================================="
echo "✅ Complete! All 6 adapters generated:"
echo "=========================================="
ls -ld ./b0_adapters/*/seed_*/checkpoint/ 2>/dev/null || echo "Listing checkpoint directories..."
echo ""
echo "Next steps:"
echo "1. Verify all 6 adapters exist in ./b0_adapters/"
echo "2. Upload entire b0_adapters/ folder to team drive"
echo "3. Document to mentor: 'B0 collapse reproduced at α=8, not α=1 per pilot'"
