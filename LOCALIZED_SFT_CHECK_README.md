# Localized SFT Check Experiment Suite

## Overview

This experiment suite tests rank-1 SFT at 0.5B with adapters on different layer configurations to understand which layers are critical for maintaining performance vs collapse. This addresses Yuxaio's request for a localized-SFT check using the October sweep code.

## Experiment Arms

The suite comprises **9 different arms**, each run with **3 seeds** (42, 123, 456) for a total of **27 runs**:

### Layer Placement Arms (Config: `localized_sft_check.yaml`)
1. **early** - Layers 0-7 (first third)
2. **middle** - Layers 8-15 (middle third)  
3. **late** - Layers 16-23 (last third)
4. **all-minus-early** - Layers 8-23 (everything except first third)
5. **all-minus-middle** - Layers 0-7, 16-23 (skip middle third)
6. **all-layer** - All layers 0-23 (baseline)

**Run count:** 6 arms × 3 seeds = **18 runs**

### Special Configuration Arms
7. **down_proj-only** (Config: `localized_sft_check_down_proj.yaml`)
   - All layers, but ONLY down_proj module (not all 7 modules)
   - Tests if down_proj is sufficient alone
   - **3 runs** (3 seeds)

8. **grpo-lr** (Config: `localized_sft_check_grpo_lr.yaml`)
   - All layers, all modules, but at GRPO's lr and steps (1e-5, 100 steps)
   - Tests learning rate sensitivity
   - **3 runs** (3 seeds)

9. **untuned** (Config: `localized_sft_check_untuned.yaml`)
   - No adapter training (method=none)
   - Base model evaluation only - reference for length
   - **3 runs** (3 seeds for consistency)

**Total:** 18 + 3 + 3 + 3 = **27 runs**

## Configuration Details

### Base SFT Recipe (from October sweep)
All trained arms use these hyperparameters:
- **Learning rate:** 1e-4 (SFT recipe, not 2e-4)
- **Batch size:** 16
- **Epochs:** 2
- **Precision:** bf16
- **Alpha (α):** 8 (sweep's SFT recipe, not α=32)
- **Rank:** 1
- **Target modules:** All 7 (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
- **load_in_4bit:** false (matches our 0.5B B0 adapters)

### Data Configuration
- **Training samples:** 512 (matches GRPO budget)
- **Eval samples:** First 150 problems only
- **No shuffling:** Takes first N samples

### Model
- **Model:** Qwen2.5-0.5B-Instruct (24 layers)
- **Dataset:** GSM8K
- **Prompt format:** chat_gsm8k

## Layer Definitions

For Qwen2.5-0.5B (24 layers):
- **early:** 0.0-0.33 → layers 0-7
- **middle:** 0.33-0.67 → layers 8-15
- **late:** 0.67-1.0 → layers 16-23
- **all:** layers 0-23
- **all_minus_early:** explicit layers [8, 9, ..., 23]
- **all_minus_middle:** explicit layers [0-7, 16-23]

These definitions are configured in `configs/locations.yaml`.

## Running the Experiments

### Option 1: Run all experiments
```bash
# Run the main layer placement sweep (18 runs)
python scripts/run.py configs/experiments/localized_sft_check.yaml

# Run the special configuration arms (9 runs total)
python scripts/run.py configs/experiments/localized_sft_check_down_proj.yaml
python scripts/run.py configs/experiments/localized_sft_check_grpo_lr.yaml
python scripts/run.py configs/experiments/localized_sft_check_untuned.yaml
```

### Option 2: Run specific arms individually
You can also run individual configurations by modifying the sweep in the YAML files.

## Expected Outputs

Each run will produce:
- **Checkpoint:** Trained adapter (if method=sft)
- **Predictions:** `predictions.jsonl` with model outputs
- **Metrics:** `metrics.json` with accuracy and token statistics
- **Metadata:** Full configuration and run information

Output directory structure:
```
localized_sft_adapters/
├── runs/
│   ├── <run_id_1>/
│   │   ├── checkpoint/
│   │   ├── predictions.jsonl
│   │   ├── metrics.json
│   │   └── metadata.json
│   └── ...
├── down_proj_only/
├── grpo_lr/
└── untuned/
```

## Analysis Questions

This experiment suite is designed to answer:

1. **Which layers are most critical** for maintaining/causing collapse?
2. **Does skipping early layers** (all-minus-early) prevent collapse?
3. **Is down_proj sufficient** or do we need all modules?
4. **How does GRPO lr** (1e-5) compare to SFT lr (1e-4) at same budget?
5. **What's the base model performance** (untuned) for length reference?

## Methodology Note

**Important:** The poster's Methodology box shows different settings:
- Poster: α=32, q/k/v/o modules, lr 2e-4
- This config: α=8, all 7 modules, lr 1e-4 (sweep's SFT recipe)

**Please confirm which settings the poster should list.**

## Analysis Scripts

After running all experiments, use these scripts for analysis:

```bash
# Extract activation differences
python scripts/extract_activation_diffs.py

# Compare geometries across configurations
python scripts/compare_geometries.py

# Generate summary visualizations
python analyze_sweep_results.py --experiment localized_sft_check
```

## Files Created

This experiment suite created the following files:

1. **configs/locations.yaml** - Updated with `all_minus_early` and `all_minus_middle` definitions
2. **configs/experiments/localized_sft_check.yaml** - Main layer placement sweep (6 arms)
3. **configs/experiments/localized_sft_check_down_proj.yaml** - down_proj-only arm
4. **configs/experiments/localized_sft_check_grpo_lr.yaml** - GRPO learning rate arm
5. **configs/experiments/localized_sft_check_untuned.yaml** - Untuned baseline arm
6. **LOCALIZED_SFT_CHECK_README.md** - This documentation file

## Contact

For questions about this experiment suite, refer to the conversation with Yuxaio about the October sweep code and localized SFT checks.
