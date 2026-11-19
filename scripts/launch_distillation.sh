#!/bin/bash
# Launch distillation training jobs
# Can run sequentially or in parallel depending on GPU availability

set -e

echo "=== Distillation Training Launcher ==="
echo ""

# Check if configs exist
if [ ! -f "configs/distill_sft_seed42.yaml" ]; then
    echo "❌ Config not found: configs/distill_sft_seed42.yaml"
    exit 1
fi

if [ ! -f "configs/distill_grpo_seed42.yaml" ]; then
    echo "❌ Config not found: configs/distill_grpo_seed42.yaml"
    exit 1
fi

# Create output directories
mkdir -p distilled_adapters/runs
mkdir -p logs

echo "Training configurations ready:"
echo "  1. SFT seed42:  configs/distill_sft_seed42.yaml"
echo "  2. GRPO seed42: configs/distill_grpo_seed42.yaml"
echo ""

# Function to train one model
train_model() {
    local config=$1
    local name=$(basename $config .yaml)
    local log_file="logs/${name}_$(date +%Y%m%d_%H%M%S).log"

    echo "Starting: $name"
    echo "  Config: $config"
    echo "  Log: $log_file"

    python scripts/train_distilled_adapter.py \
        --config "$config" \
        2>&1 | tee "$log_file"

    if [ $? -eq 0 ]; then
        echo "✓ Completed: $name"
    else
        echo "❌ Failed: $name (see $log_file)"
        return 1
    fi
}

# Parse arguments
MODE=${1:-sequential}  # sequential or parallel

if [ "$MODE" = "parallel" ]; then
    echo "Mode: Parallel (both jobs at once)"
    echo "⚠️  WARNING: Requires 2 GPUs or enough VRAM for both models"
    echo ""

    # Launch both in background
    train_model configs/distill_sft_seed42.yaml &
    pid1=$!

    train_model configs/distill_grpo_seed42.yaml &
    pid2=$!

    # Wait for both
    echo "Waiting for jobs to complete..."
    wait $pid1
    wait $pid2

    echo ""
    echo "✓ All parallel jobs completed"

elif [ "$MODE" = "sequential" ]; then
    echo "Mode: Sequential (one at a time)"
    echo ""

    # Train one after another
    train_model configs/distill_sft_seed42.yaml
    echo ""
    echo "---"
    echo ""
    train_model configs/distill_grpo_seed42.yaml

    echo ""
    echo "✓ All sequential jobs completed"

elif [ "$MODE" = "test" ]; then
    echo "Mode: Test (quick validation)"
    echo ""

    # Create test config with fewer steps
    cat > configs/distill_test.yaml << EOF
teacher_model: "Qwen/Qwen2.5-1.5B-Instruct"
teacher_adapter: "b0_adapters/runs/fe922ae54b/checkpoint"
base_model: "Qwen/Qwen2.5-0.5B-Instruct"

distillation:
  temperature: 2.0
  alpha: 0.5

adapter:
  lora_r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules: ["q_proj", "v_proj"]

training:
  dataset: "openai/gsm8k"
  num_epochs: 1
  batch_size: 2
  gradient_accumulation_steps: 2
  lr: 2e-5
  warmup_steps: 10
  save_steps: 100
  max_length: 256

output_dir: "distilled_adapters/test_run"
EOF

    echo "Created test config: configs/distill_test.yaml"
    echo "Running quick test (1 epoch, small batch)..."

    train_model configs/distill_test.yaml

    if [ $? -eq 0 ]; then
        echo ""
        echo "✅ TEST PASSED - Ready for full training"
        echo ""
        echo "To launch full training:"
        echo "  bash scripts/launch_distillation.sh sequential"
        echo ""
        echo "Or for parallel (if you have 2 GPUs):"
        echo "  bash scripts/launch_distillation.sh parallel"
    fi

else
    echo "❌ Unknown mode: $MODE"
    echo ""
    echo "Usage: $0 [sequential|parallel|test]"
    echo "  sequential - Train one model at a time (default, safer)"
    echo "  parallel   - Train both models at once (requires 2 GPUs)"
    echo "  test       - Quick test run to verify setup"
    exit 1
fi

echo ""
echo "=== Summary ==="
ls -lh distilled_adapters/runs/*/checkpoint/adapter_model.safetensors 2>/dev/null || echo "No models trained yet"
