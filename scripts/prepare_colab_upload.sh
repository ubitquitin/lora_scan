#!/bin/bash
# Prepare files for Colab upload
# This script packages everything you need to upload to Google Colab

set -e

UPLOAD_DIR="colab_upload_package"

echo "=================================================="
echo "Preparing files for Colab upload"
echo "=================================================="
echo ""

# Create clean upload directory
rm -rf "$UPLOAD_DIR"
mkdir -p "$UPLOAD_DIR/scripts"
mkdir -p "$UPLOAD_DIR/configs"
mkdir -p "$UPLOAD_DIR/teacher_adapters"

# Copy training script
echo "📦 Copying training script..."
cp scripts/train_distilled_adapter.py "$UPLOAD_DIR/scripts/"

# Copy configs
echo "📦 Copying configs..."
cp configs/distill_sft_seed42.yaml "$UPLOAD_DIR/configs/"
cp configs/distill_grpo_seed42.yaml "$UPLOAD_DIR/configs/"

# Package teacher adapters
echo "📦 Packaging teacher adapters..."

# SFT teacher (fe922ae54b)
if [ -d "b0_adapters/runs/fe922ae54b/checkpoint" ]; then
    mkdir -p "$UPLOAD_DIR/teacher_adapters/sft_teacher_fe922ae54b"
    cp b0_adapters/runs/fe922ae54b/checkpoint/*.json "$UPLOAD_DIR/teacher_adapters/sft_teacher_fe922ae54b/" 2>/dev/null || true
    cp b0_adapters/runs/fe922ae54b/checkpoint/*.safetensors "$UPLOAD_DIR/teacher_adapters/sft_teacher_fe922ae54b/" 2>/dev/null || true
    echo "  ✓ SFT teacher (fe922ae54b)"
else
    echo "  ⚠️  SFT teacher not found at b0_adapters/runs/fe922ae54b/checkpoint"
fi

# GRPO teacher (7134f66f6e)
if [ -d "b0_adapters/runs/7134f66f6e/checkpoint" ]; then
    mkdir -p "$UPLOAD_DIR/teacher_adapters/grpo_teacher_7134f66f6e"
    cp b0_adapters/runs/7134f66f6e/checkpoint/*.json "$UPLOAD_DIR/teacher_adapters/grpo_teacher_7134f66f6e/" 2>/dev/null || true
    cp b0_adapters/runs/7134f66f6e/checkpoint/*.safetensors "$UPLOAD_DIR/teacher_adapters/grpo_teacher_7134f66f6e/" 2>/dev/null || true
    echo "  ✓ GRPO teacher (7134f66f6e)"
else
    echo "  ⚠️  GRPO teacher not found at b0_adapters/runs/7134f66f6e/checkpoint"
fi

# Create README for the upload package
cat > "$UPLOAD_DIR/README.txt" << 'EOF'
Colab Upload Package - LoRA Distillation
========================================

This package contains everything you need to run distillation training on Google Colab.

Contents:
---------
- scripts/train_distilled_adapter.py  : Training script
- configs/distill_sft_seed42.yaml     : SFT distillation config
- configs/distill_grpo_seed42.yaml    : GRPO distillation config
- teacher_adapters/                   : Pre-trained teacher model adapters

Instructions:
-------------
1. Open run_distillation_colab.ipynb in Google Colab
2. Make sure you have a GPU runtime (Runtime → Change runtime type → GPU)
3. Follow the notebook cells to:
   - Upload these files
   - Run training
   - Download the trained adapters

Teacher Adapters:
-----------------
The teacher_adapters/ directory contains two pre-trained models:
- sft_teacher_fe922ae54b/   : SFT-trained 1.5B model (teacher for SFT distillation)
- grpo_teacher_7134f66f6e/  : GRPO-trained 1.5B model (teacher for GRPO distillation)

Each contains:
- adapter_config.json       : LoRA configuration
- adapter_model.safetensors : Trained weights

These will be uploaded to Colab and used to train the 0.5B student models.
EOF

# Create archive
echo ""
echo "📦 Creating archive..."
ARCHIVE_NAME="colab_upload_$(date +%Y%m%d_%H%M%S).tar.gz"
tar -czf "$ARCHIVE_NAME" -C "$UPLOAD_DIR" .

# Show results
echo ""
echo "=================================================="
echo "✅ Package ready!"
echo "=================================================="
echo ""
echo "Archive created: $ARCHIVE_NAME"
echo "Size: $(du -h "$ARCHIVE_NAME" | cut -f1)"
echo ""
echo "Contents:"
tree "$UPLOAD_DIR" 2>/dev/null || find "$UPLOAD_DIR" -type f
echo ""
echo "Next steps:"
echo "  1. Open run_distillation_colab.ipynb in Google Colab"
echo "  2. Upload files from $UPLOAD_DIR/ when prompted"
echo "  3. Follow the notebook to run training"
echo ""
echo "Or extract the archive on Colab:"
echo "  tar -xzf $ARCHIVE_NAME"
echo ""
