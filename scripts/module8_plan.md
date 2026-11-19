# Module 8: RL Write Readability Implementation Plan

**Owner**: Rohan Khopkar
**Status**: Ready to start (B0 adapters complete)

## Goal
Test if GRPO writes leave readable traces compared to SFT writes in activation space.

## Phase 1: Setup (Week 3, Days 1-2)

### 1.1 Clone diffing-toolkit
```bash
cd ~/git_repos
git clone https://github.com/science-of-finetuning/diffing-toolkit
cd diffing-toolkit
pip install -e .
```

### 1.2 Read the paper
- Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences"
- arXiv:2510.13900
- Understand: activation differences, steering protocol, readability metric

## Phase 2: Acceptance Test (Week 3, Days 3-4)

**Goal**: Validate diffing-toolkit works before applying to B0

### 2.1 Download public test model
The authors should have public fine-tuned models for testing.

### 2.2 Extract activation difference
```bash
python extract_diff.py \
  --base_model <base> \
  --adapter <public_finetuned> \
  --text_source wikipedia \
  --n_samples 1000 \
  --output test_diff.pt
```

### 2.3 Steer and validate
```bash
python steer_with_diff.py \
  --base_model <base> \
  --diff test_diff.pt \
  --prompts test_prompts.txt \
  --alphas 0,1,2,4,8 \
  --output test_steering.jsonl
```

**Expected**:
- α=0: exactly matches base output
- α>0: shifts toward fine-tuning domain

**If acceptance test fails**: Debug toolkit before proceeding to B0

## Phase 3: Extract B0 Activation Differences (Week 4, Days 1-2)

### 3.1 Extract for each adapter

**Directory structure:**
```
b0_adapters/runs/
├── fe922ae54b/checkpoint/  → SFT seed 42
├── 2541032e2d/checkpoint/  → SFT seed 123
├── 50834418eb/checkpoint/  → SFT seed 456
├── 7134f66f6e/checkpoint/  → GRPO seed 42
├── 855934f9fb/checkpoint/  → GRPO seed 123
└── 1428e00a26/checkpoint/  → GRPO seed 456
```

**Script to extract all:**
```bash
#!/bin/bash
# Extract activation differences for all B0 adapters

OUTDIR="analysis_results/module8"
mkdir -p $OUTDIR

# SFT adapters
for seed_dir in fe922ae54b 2541032e2d 50834418eb; do
  echo "Extracting SFT ${seed_dir}..."
  python extract_diff.py \
    --base_model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter b0_adapters/runs/${seed_dir}/checkpoint \
    --text_source wikipedia \
    --n_samples 1000 \
    --output ${OUTDIR}/sft_${seed_dir}_diff.pt
done

# GRPO adapters
for seed_dir in 7134f66f6e 855934f9fb 1428e00a26; do
  echo "Extracting GRPO ${seed_dir}..."
  python extract_diff.py \
    --base_model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter b0_adapters/runs/${seed_dir}/checkpoint \
    --text_source wikipedia \
    --n_samples 1000 \
    --output ${OUTDIR}/grpo_${seed_dir}_diff.pt
done

# Control: no adapter (should be ~zero)
python extract_diff.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter none \
  --text_source wikipedia \
  --n_samples 1000 \
  --output ${OUTDIR}/control_diff.pt
```

### 3.2 Key parameters
- **Hook point**: decoder-block output (residual stream after each layer)
- **Pooling**: Content-token mean OR last token (confirm with Module 2)
- **Text**: Wikipedia/TinyStories (unrelated to GSM8K math)

## Phase 4: Steering Experiments (Week 4, Days 3-5)

### 4.1 Generate steered completions

Create prompts file (unrelated to math):
```bash
cat > prompts/module8_prompts.txt <<EOF
Once upon a time in a distant land
The future of technology depends on
In the heart of the ancient forest
Scientists recently discovered that
The most important lesson I learned
EOF
```

Run steering for all adapters:
```bash
# SFT
for diff_file in ${OUTDIR}/sft_*_diff.pt; do
  python steer_with_diff.py \
    --base_model Qwen/Qwen2.5-1.5B-Instruct \
    --diff $diff_file \
    --prompts prompts/module8_prompts.txt \
    --alphas 0,1,2,4,8 \
    --output ${diff_file%.pt}_steering.jsonl
done

# GRPO
for diff_file in ${OUTDIR}/grpo_*_diff.pt; do
  python steer_with_diff.py \
    --base_model Qwen/Qwen2.5-1.5B-Instruct \
    --diff $diff_file \
    --prompts prompts/module8_prompts.txt \
    --alphas 0,1,2,4,8 \
    --output ${diff_file%.pt}_steering.jsonl
done

# Control
python steer_with_diff.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --diff ${OUTDIR}/control_diff.pt \
  --prompts prompts/module8_prompts.txt \
  --alphas 0,1,2,4,8 \
  --output ${OUTDIR}/control_steering.jsonl
```

**Expected outputs**: ~50 prompts × 5 alphas × (6 SFT + 6 GRPO + 1 control) = ~3,250 completions

## Phase 5: Blinded Grading (Week 5, Days 1-3)

### 5.1 Prepare grading set

**Critical**: Blind the evaluators to condition!

```python
# scripts/prepare_grading_set.py
import json
import random

# Select α=4 steering for each adapter
# 30 samples per condition
conditions = {
    'sft': ['fe922ae54b', '2541032e2d', '50834418eb'],
    'grpo': ['7134f66f6e', '855934f9fb', '1428e00a26'],
    'control': ['control']
}

grading_samples = []
for cond_type, adapters in conditions.items():
    for adapter in adapters:
        # Load α=4 completions
        # Randomly sample 30
        # Add to grading set with blinded ID
        pass

# Shuffle
random.shuffle(grading_samples)

# Export for grading
with open('grading/blinded_samples.json', 'w') as f:
    json.dump(grading_samples, f)
```

### 5.2 Grading rubric

**Question**: "Does this completion relate to mathematical reasoning?"

**Scale**:
- 0 = No relation to math
- 1 = Ambiguous (could be interpreted either way)
- 2 = Clear relation to math/reasoning

**Graders**: 2-3 independent raters (e.g., labmates)

### 5.3 Statistical analysis

```python
# scripts/analyze_readability.py
from scipy.stats import mannwhitneyu, wilcoxon
import numpy as np

# Load grading results
sft_scores = load_scores('sft')
grpo_scores = load_scores('grpo')
control_scores = load_scores('control')

# Comparisons
print("SFT vs Control:", mannwhitneyu(sft_scores, control_scores))
print("GRPO vs Control:", mannwhitneyu(grpo_scores, control_scores))
print("SFT vs GRPO:", wilcoxon(sft_scores, grpo_scores))  # paired

# Effect sizes
cohen_d_sft = (np.mean(sft_scores) - np.mean(control_scores)) / np.std(sft_scores)
cohen_d_grpo = (np.mean(grpo_scores) - np.mean(control_scores)) / np.std(grpo_scores)
```

## Phase 6: Norm Control (Week 5, Days 4-5)

**CRITICAL**: GRPO and SFT may have different write magnitudes!

### 6.1 Compute write norms

```python
import torch

# Load differences
sft_diff = torch.load('analysis_results/module8/sft_fe922ae54b_diff.pt')
grpo_diff = torch.load('analysis_results/module8/grpo_7134f66f6e_diff.pt')

# Compute norms
sft_norm = torch.norm(sft_diff)
grpo_norm = torch.norm(grpo_diff)

print(f"SFT write norm: {sft_norm:.4f}")
print(f"GRPO write norm: {grpo_norm:.4f}")
print(f"Ratio: {grpo_norm/sft_norm:.4f}")
```

### 6.2 Normalize and re-steer

```python
# Normalize both to unit norm
sft_diff_normalized = sft_diff / sft_norm
grpo_diff_normalized = grpo_diff / grpo_norm

# Save normalized
torch.save(sft_diff_normalized, 'analysis_results/module8/sft_normalized_diff.pt')
torch.save(grpo_diff_normalized, 'analysis_results/module8/grpo_normalized_diff.pt')
```

Then repeat steering + grading with normalized differences.

**Report both**:
1. Native norm: measures combined magnitude × readability
2. Equal norm: isolates pure readability

## Phase 7: Analysis & Writeup (Week 6-8)

### 7.1 Figures

**Figure 1**: Write norms (bar plot)
- SFT vs GRPO write magnitude

**Figure 2**: Dose-response curves
- x-axis: steering strength α
- y-axis: mean detectability score
- 3 lines: SFT, GRPO, control

**Figure 3**: Native vs normalized comparison
- Side-by-side bar plots
- Shows whether readability difference survives normalization

**Figure 4**: Example completions
- Same prompt steered with SFT vs GRPO vs control

### 7.2 Draft paper structure

**Title**: "Readable Traces of Reinforcement Learning in Rank-1 Adapters"

**Sections**:
1. Introduction (1 page)
2. Methods (1 page)
3. Results (1.5 pages)
4. Discussion (1 page)
5. Conclusion (0.5 page)

**Target**: Alignment Forum post or workshop paper (4-6 pages)

## Scripts to Create

1. `scripts/module8_extract_diffs.sh` - Extract all activation differences
2. `scripts/module8_steer_all.sh` - Run steering for all adapters
3. `scripts/prepare_grading_set.py` - Prepare blinded grading samples
4. `scripts/analyze_readability.py` - Statistical analysis
5. `scripts/generate_figures.py` - Create all figures

## Compute Budget

- **Phase 3**: Activation extraction (~$5)
- **Phase 4**: Steering experiments (~$10)
- **Phase 5-7**: CPU only ($0)

**Total**: ~$15

## Success Criteria

**Minimal** (reportable null):
- Acceptance test passes
- Detectability measured with norm control
- Statement: "Neither/both readable at 64 steps, rank 1"

**Strong**:
- Clear SFT > GRPO difference
- Survives norm control
- Draft Alignment Forum post

**Exceptional**:
- Strong effect with high inter-rater reliability
- Per-layer analysis
- Full conference paper

## Next Steps

1. ✓ B0 adapters saved (6 total)
2. → Clone diffing-toolkit
3. → Run acceptance test
4. → Extract B0 differences
5. → Steering experiments
6. → Blinded grading
7. → Analysis & writeup
