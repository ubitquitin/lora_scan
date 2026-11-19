# Module 8: Getting Started

You have all 6 B0 adapters saved. Here's how to start Module 8.

## Setup (One-time)

### Option 1: Use your existing Python environment

If you already ran the B0 experiments, your environment should have everything:

```bash
# Check if dependencies are installed
python -c "import peft, transformers, datasets; print('✓ All deps installed')"
```

### Option 2: Install in editable mode

```bash
cd /home/rohankhopkar/git_repos/lora_scan
pip install -e .
pip install wikipedia  # For text source
```

### Option 3: Use micromamba environment

```bash
micromamba create -n module8 python=3.12
micromamba activate module8
pip install -e .
pip install wikipedia
```

## Quick Test

Test the extraction script works:

```bash
cd /home/rohankhopkar/git_repos/lora_scan
python scripts/extract_diff.py --help
```

If you get "ModuleNotFoundError: No module named 'peft'", activate the right environment first.

## Run Module 8

### Step 1: Extract activation differences

This extracts mean activation differences for all 6 adapters:

```bash
# Single adapter test (quick check, ~10min)
python scripts/extract_diff.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter b0_adapters/runs/fe922ae54b/checkpoint \
  --text_source wikipedia \
  --n_samples 100 \
  --output analysis_results/module8/test_sft_diff.pt

# Full extraction (all 6 adapters, ~2-3 hours total)
bash scripts/module8_extract_diffs.sh
```

### Step 2: Steering experiments

**Status**: Script created, needs testing

```bash
bash scripts/module8_steer_all.sh
```

### Step 3: Blinded grading

**Status**: Need to create `scripts/prepare_grading_set.py`

This will:
1. Sample α=4 completions from each condition
2. Shuffle and blind them
3. Export for human grading

### Step 4: Statistical analysis

**Status**: Need to create `scripts/analyze_readability.py`

Computes:
- SFT vs Control detectability
- GRPO vs Control detectability  
- SFT vs GRPO comparison
- Effect sizes and p-values

### Step 5: Norm control

**Status**: Need to create normalization script

Repeats steering + grading with equal-norm differences to isolate readability from magnitude.

## Current Status

✓ B0 adapters saved (6 total)  
✓ Extraction script created  
✓ Steering script created  
✓ Plan documented  
☐ Test extraction on 1 adapter  
☐ Run full extraction  
☐ Create grading script  
☐ Create analysis script  

## Next Immediate Steps

1. **Test extraction** on one adapter first:
   ```bash
   python scripts/extract_diff.py \
     --base_model Qwen/Qwen2.5-1.5B-Instruct \
     --adapter b0_adapters/runs/fe922ae54b/checkpoint \
     --text_source wikipedia \
     --n_samples 100 \
     --output analysis_results/module8/test_diff.pt
   ```

2. If that works, run full extraction (takes ~2-3 hours)

3. Move to steering experiments

## Troubleshooting

**"ModuleNotFoundError: No module named 'peft'"**
- Activate the right Python environment
- Or install dependencies: `pip install -e .`

**"CUDA out of memory"**
- Reduce `--n_samples` for testing
- The script uses 4-bit quantization, should fit on most GPUs

**"wikipedia dataset not found"**
- Install: `pip install datasets wikipedia`
- First run will download the dataset

## Alternative: Use diffing-toolkit directly

The diffing-toolkit repo has more features (steering, grading, dashboard).

**To use it:**
1. Create organism configs for each B0 adapter
2. Run: `cd ~/git_repos/diffing-toolkit && uv run python main.py diffing/method=activation_difference_lens organism=b0_sft_seed42`

**Status**: Config template created at `configs/b0_sft_seed42.yaml`, but needs 5 more configs (one per adapter).

## Timeline

- **Week 3**: Extraction + steering (this week)
- **Week 4**: Blinded grading
- **Week 5**: Norm control + analysis
- **Week 6-8**: Writeup

## Questions?

See full plan: `scripts/module8_plan.md`
