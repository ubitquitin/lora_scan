#!/bin/bash
# Validation script for B0 setup
# Run this before starting Module 8 to ensure configs are correct

set -e

echo "==================================="
echo "B0 Setup Validation"
echo "==================================="
echo ""

# Color codes
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

check_pass() {
    echo -e "${GREEN}✓${NC} $1"
}

check_fail() {
    echo -e "${RED}✗${NC} $1"
}

check_warn() {
    echo -e "${YELLOW}⚠${NC} $1"
}

echo "Checking B0 SFT config..."
echo "------------------------"

# Check SFT config exists
if [ -f "configs/experiments/b0_sft.yaml" ]; then
    check_pass "b0_sft.yaml exists"
else
    check_fail "b0_sft.yaml NOT FOUND"
    exit 1
fi

# Check key parameters
if grep -q "alpha: 1" configs/experiments/b0_sft.yaml; then
    check_pass "alpha: 1 (correct for B0)"
else
    check_fail "alpha is NOT 1 (should be 1, not 8!)"
fi

if grep -q "rank: 1" configs/experiments/b0_sft.yaml; then
    check_pass "rank: 1 (rank-1 adapter)"
else
    check_fail "rank is NOT 1"
fi

if grep -q "location: all" configs/experiments/b0_sft.yaml; then
    check_pass "location: all (all layers)"
else
    check_fail "location is NOT 'all'"
fi

if grep -q "max_train_samples: 512" configs/experiments/b0_sft.yaml; then
    check_pass "max_train_samples: 512"
else
    check_fail "max_train_samples is NOT 512"
fi

if grep -q "max_eval_samples: 150" configs/experiments/b0_sft.yaml; then
    check_pass "max_eval_samples: 150"
else
    check_fail "max_eval_samples is NOT 150"
fi

if grep -q 'save_strategy: "steps"' configs/experiments/b0_sft.yaml; then
    check_pass 'save_strategy: "steps" (adapters will be saved)'
else
    check_fail 'save_strategy is NOT "steps" - adapters will not be saved!'
fi

echo ""
echo "Checking B0 GRPO config..."
echo "-------------------------"

# Check GRPO config exists
if [ -f "configs/experiments/b0_grpo.yaml" ]; then
    check_pass "b0_grpo.yaml exists"
else
    check_fail "b0_grpo.yaml NOT FOUND"
    exit 1
fi

# Check key parameters match SFT
if grep -q "alpha: 1" configs/experiments/b0_grpo.yaml; then
    check_pass "alpha: 1 (matches SFT)"
else
    check_fail "alpha does NOT match SFT"
fi

if grep -q "rank: 1" configs/experiments/b0_grpo.yaml; then
    check_pass "rank: 1 (matches SFT)"
else
    check_fail "rank does NOT match SFT"
fi

if grep -q "location: all" configs/experiments/b0_grpo.yaml; then
    check_pass "location: all (matches SFT)"
else
    check_fail "location does NOT match SFT"
fi

if grep -q "max_train_samples: 512" configs/experiments/b0_grpo.yaml; then
    check_pass "max_train_samples: 512 (matches SFT)"
else
    check_fail "max_train_samples does NOT match SFT"
fi

if grep -q "max_eval_samples: 150" configs/experiments/b0_grpo.yaml; then
    check_pass "max_eval_samples: 150 (matches SFT)"
else
    check_fail "max_eval_samples does NOT match SFT"
fi

if grep -q "max_steps: 64" configs/experiments/b0_grpo.yaml; then
    check_pass "max_steps: 64 (matches SFT via 2 epochs)"
else
    check_warn "max_steps may not match SFT (check if 64 steps total)"
fi

if grep -q 'save_strategy: "steps"' configs/experiments/b0_grpo.yaml; then
    check_pass 'save_strategy: "steps" (adapters will be saved)'
else
    check_fail 'save_strategy is NOT "steps" - adapters will not be saved!'
fi

echo ""
echo "Checking for existing adapters..."
echo "---------------------------------"

if [ -d "checkpoints/b0_sft" ]; then
    check_warn "checkpoints/b0_sft exists (may have old runs)"
    ls -lh checkpoints/b0_sft/
else
    check_pass "No existing b0_sft checkpoints (clean slate)"
fi

if [ -d "checkpoints/b0_grpo" ]; then
    check_warn "checkpoints/b0_grpo exists (may have old runs)"
    ls -lh checkpoints/b0_grpo/
else
    check_pass "No existing b0_grpo checkpoints (clean slate)"
fi

echo ""
echo "Checking Python environment..."
echo "------------------------------"

if python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    check_pass "CUDA available"
    python -c "import torch; print(f'  GPU: {torch.cuda.get_device_name(0)}')"
    python -c "import torch; print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')"
else
    check_fail "CUDA NOT available - training will fail!"
fi

if python -c "import transformers, trl, peft, datasets" 2>/dev/null; then
    check_pass "Required packages installed (transformers, trl, peft, datasets)"
else
    check_fail "Missing required packages"
fi

echo ""
echo "==================================="
echo "Validation complete!"
echo "==================================="
echo ""
echo "Next steps:"
echo "1. Run dry-run to verify configs resolve correctly:"
echo "   python scripts/run.py configs/experiments/b0_sft.yaml --dry-run"
echo "   python scripts/run.py configs/experiments/b0_grpo.yaml --dry-run"
echo ""
echo "2. If dry-run passes, start B0 SFT:"
echo "   python scripts/run.py configs/experiments/b0_sft.yaml"
echo ""
echo "3. Validate SFT collapse:"
echo "   - Base accuracy: 0.640 → After 64 steps: 0.420"
echo "   - Mean length: 288 → 77 tokens"
echo ""
echo "4. If SFT validates, run B0 GRPO:"
echo "   python scripts/run.py configs/experiments/b0_grpo.yaml"
echo ""
