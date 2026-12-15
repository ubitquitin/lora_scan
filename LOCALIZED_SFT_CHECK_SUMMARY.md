# Localized SFT Check - Implementation Summary

## What Was Created

Based on your coworker's request for a localized-SFT check with the October sweep code, I've created a complete experiment suite with **4 config files** testing **9 different arms** across **3 seeds** for a total of **27 runs**.

## Files Modified

### 1. `configs/locations.yaml` ✓
Added two new location definitions:
- **all_minus_early**: Explicit layers [8-23] (skips first third)
- **all_minus_middle**: Explicit layers [0-7, 16-23] (skips middle third)

## Files Created

### 2. `configs/experiments/localized_sft_check.yaml` ✓
Main experiment file with **6 layer placement arms**:
- early (layers 0-7)
- middle (layers 8-15)
- late (layers 16-23)
- all_minus_early (layers 8-23)
- all_minus_middle (layers 0-7, 16-23)
- all (layers 0-23, baseline)

**Produces:** 6 arms × 3 seeds = **18 runs**

### 3. `configs/experiments/localized_sft_check_down_proj.yaml` ✓
Tests down_proj module alone:
- All layers (0-23)
- ONLY down_proj module (not all 7)

**Produces:** 1 arm × 3 seeds = **3 runs**

### 4. `configs/experiments/localized_sft_check_grpo_lr.yaml` ✓
Tests GRPO learning rate:
- All layers, all modules
- lr=1e-5 (GRPO rate, not 1e-4)
- max_steps=100 (not epochs)

**Produces:** 1 arm × 3 seeds = **3 runs**

### 5. `configs/experiments/localized_sft_check_untuned.yaml` ✓
Untuned baseline:
- method=none (no training)
- Base model evaluation only
- Reference for length analysis

**Produces:** 1 arm × 3 seeds = **3 runs**

### 6. `LOCALIZED_SFT_CHECK_README.md` ✓
Complete documentation including:
- All 9 arms explained
- Configuration details
- Layer definitions
- Running instructions
- Analysis questions
- Expected outputs

### 7. `LOCALIZED_SFT_CHECK_SUMMARY.md` ✓
This summary file

## Configuration Details

All configs use the **sweep's SFT recipe** as requested:

| Parameter | Value | Notes |
|-----------|-------|-------|
| Learning rate | **1e-4** | SFT recipe (not 2e-4) |
| Batch size | **16** | As specified |
| Epochs | **2** | As specified |
| Precision | **bf16** | As specified |
| Alpha (α) | **8** | Sweep recipe (not 32) |
| Rank | **1** | As specified |
| Target modules | **All 7** | q/k/v/o/gate/up/down_proj |
| load_in_4bit | **false** | Matches 0.5B B0 adapters |
| Model | **qwen25-0.5b** | 24 layers |
| Training samples | **512** | Matches GRPO budget |
| Eval samples | **150** | First 150 only |
| Seeds | **[42, 123, 456]** | 3 seeds |

## Validation Results

All configs have been validated and load successfully:

```
✓ localized_sft_check.yaml          → 6 configs × 3 seeds = 18 runs
✓ localized_sft_check_down_proj.yaml → 1 config × 3 seeds = 3 runs
✓ localized_sft_check_grpo_lr.yaml   → 1 config × 3 seeds = 3 runs
✓ localized_sft_check_untuned.yaml   → 1 config × 3 seeds = 3 runs

TOTAL: 27 runs
```

## Layer Definitions Verified

For Qwen2.5-0.5B (24 layers):

```
early             → layers  0- 7  (8 layers)
middle            → layers  8-15  (8 layers)
late              → layers 16-23  (8 layers)
all_minus_early   → layers  8-23  (16 layers)
all_minus_middle  → layers  0- 7, 16-23  (16 layers)
```

## Running the Experiments

Execute all experiments with:

```bash
# Main layer placement sweep (18 runs)
python scripts/run.py configs/experiments/localized_sft_check.yaml

# Special configuration arms (9 runs)
python scripts/run.py configs/experiments/localized_sft_check_down_proj.yaml
python scripts/run.py configs/experiments/localized_sft_check_grpo_lr.yaml
python scripts/run.py configs/experiments/localized_sft_check_untuned.yaml
```

Or if using a sweep runner:
```bash
python scripts/run_sweep.py configs/experiments/localized_sft_check*.yaml
```

## Key Questions This Answers

1. ✓ Which layers are most critical for maintaining/causing collapse?
2. ✓ Does skipping early layers (all-minus-early) prevent collapse?
3. ✓ Does skipping middle layers (all-minus-middle) affect performance?
4. ✓ Is down_proj sufficient or do we need all modules?
5. ✓ How does GRPO lr (1e-5) compare to SFT lr (1e-4) at same budget?
6. ✓ What's the base model performance (untuned) for length reference?

## Important Note: Methodology Discrepancy

**Your coworker mentioned:**
> "One more thing, the poster's Methodology box doesn't match this config (it has α=32, q/k/v/o, lr 2e-4)"

**This implementation uses the sweep's SFT recipe:**
- α=8 (not 32)
- All 7 modules: q/k/v/o/gate/up/down_proj (not just q/k/v/o)
- lr=1e-4 (not 2e-4)

**Action needed:** Confirm which settings the poster should list.

## Next Steps

1. **Run the experiments** using the commands above
2. **Monitor progress** - 27 total runs expected
3. **Analyze results** using scripts in `scripts/` directory:
   - `extract_activation_diffs.py`
   - `compare_geometries.py`
   - `analyze_sweep_results.py`
4. **Update poster methodology** based on actual config used

## Questions?

See `LOCALIZED_SFT_CHECK_README.md` for detailed documentation, or review the individual config files in `configs/experiments/`.
