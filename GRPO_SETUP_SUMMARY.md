# GRPO Setup - Summary

## What Was Created

### 1. Simple GRPO Test Configuration
**File:** `configs/experiments/grpo_simple_test.yaml`

A minimal test to verify GRPO works:
- Model: qwen25-1.5b (4-bit)
- Dataset: 128 train, 50 eval samples from GSM8K
- Training: 100 steps with GRPO
- LoRA: rank=1, alpha=8, all layers
- **Purpose:** Quick validation (~10-15 min) before running full sweep

### 2. Colab Notebook for Testing
**File:** `run_grpo_test_colab.ipynb`

Ready-to-run notebook that:
- ✅ Mounts Google Drive for result persistence
- ✅ Clones/updates repo
- ✅ Installs dependencies
- ✅ Runs GRPO test
- ✅ Shows results with success/failure indicators
- ✅ Provides troubleshooting guidance

### 3. Full GRPO Sweep Configuration
**File:** `configs/experiments/grpo_full_sweep.yaml`

Complete sweep matching SFT parameters:
- Models: qwen25-1.5b, qwen25-3b, gemma2-2b
- Seeds: 42, 123, 456
- Alpha: 1, 4, 6, 8, 32, 128
- Location: early, middle, late, all
- **Total:** 216 experiments (~63 hours on L4 GPU)

### 4. Documentation
**File:** `GRPO_TEST_README.md`

Complete guide covering:
- How to run the simple test
- Expected results and troubleshooting
- How to run the full sweep
- Analysis suggestions for GRPO vs SFT comparison

## Quick Start - Next Steps

### Step 1: Run Simple Test (Do This First!)

**Option A: Google Colab (Recommended)**
```
1. Upload run_grpo_test_colab.ipynb to Colab
2. Run all cells
3. Check results
```

**Option B: Command Line**
```bash
python scripts/run.py configs/experiments/grpo_simple_test.yaml
```

### Step 2: Verify Test Passed

Look for:
- ✅ Training completed without errors
- ✅ Accuracy > 0.15 (better than random guessing)
- ✅ No CUDA OOM errors
- ✅ Reward function providing feedback

### Step 3: Run Full Sweep (Only After Test Passes)

Update your existing sweep notebook or use:
```bash
python scripts/run.py configs/experiments/grpo_full_sweep.yaml
```

**Warning:** This is a ~63 hour run. Make sure:
- You're using Colab with Drive persistence
- Auto-sync is enabled (see `run_sweep_colab_persistent.ipynb`)
- You can afford the runtime

## File Overview

```
lora_scan/
├── configs/experiments/
│   ├── grpo_simple_test.yaml          # NEW: Quick GRPO validation
│   ├── grpo_full_sweep.yaml           # NEW: Full GRPO parameter sweep
│   ├── pilot_replication_full_sweep.yaml  # EXISTING: SFT sweep for comparison
│   └── ...
├── run_grpo_test_colab.ipynb         # NEW: Colab test runner
├── run_sweep_colab_persistent.ipynb  # EXISTING: Template for full sweep
├── GRPO_TEST_README.md               # NEW: Complete guide
└── GRPO_SETUP_SUMMARY.md             # NEW: This file
```

## Expected Timeline

1. **GRPO Simple Test:** 10-15 minutes
   - Validates implementation works
   - Provides baseline GRPO performance

2. **Hyperparameter Tuning (if needed):** 1-2 hours
   - Only if test shows poor results
   - Adjust learning rate, steps, or num_generations

3. **Full GRPO Sweep:** ~63 hours (2.6 days)
   - Can run in background on Colab
   - Auto-syncs to Drive

4. **Analysis:** 2-4 hours
   - Compare GRPO vs SFT
   - Generate plots and tables
   - Draw conclusions

## Key Differences: GRPO vs SFT

| Aspect | SFT | GRPO |
|--------|-----|------|
| Training Type | Supervised Fine-Tuning | Reinforcement Learning |
| Signal | Gold answer tokens | Correctness reward (0 or 1) |
| Learning Rate | 1e-4 | 1e-5 (10x lower) |
| Completions per prompt | 1 | 4 (for policy gradient) |
| Speed | ~7 min/run | ~17 min/run (2.4x slower) |
| Collapse behavior | Known to collapse (pilot results) | Unknown - testing now! |

## Research Questions to Answer

After both sweeps complete:

1. **Does GRPO prevent collapse?**
   - SFT showed accuracy drop from 0.64 → 0.42
   - Does GRPO maintain or improve baseline accuracy?

2. **Alpha scaling effects**
   - How does LoRA alpha affect GRPO?
   - Is the optimal alpha different from SFT?

3. **Layer location sensitivity**
   - Does GRPO benefit from specific layer placements?
   - Compare early/middle/late/all performance

4. **Model size effects**
   - Does GRPO improvement scale with model size?
   - Compare 1.5B vs 3B vs 2B (Gemma)

## Troubleshooting Quick Reference

**CUDA Out of Memory:**
```yaml
# In grpo_simple_test.yaml, change:
per_device_train_batch_size: 16  →  8
```

**Low accuracy (<0.10):**
```yaml
# Try higher learning rate:
learning_rate: 1.0e-5  →  5.0e-5
# Or more steps:
max_steps: 100  →  200
```

**Training diverges (loss → NaN):**
```yaml
# Lower learning rate:
learning_rate: 1.0e-5  →  5.0e-6
# More warmup:
warmup_steps: 10  →  50
```

**Reward always 0:**
- Check `src/lorascan/train.py:correctness_reward`
- Verify evaluator is working correctly
- Add debug prints to see completions vs gold

## Success Criteria

### Simple Test Success:
- ✅ Completes without errors
- ✅ Accuracy > 0.15
- ✅ Loss decreases during training
- ✅ Reward signal > 0 for some samples

### Full Sweep Success:
- ✅ All 216 runs complete
- ✅ Results saved to Drive
- ✅ GRPO shows different behavior than SFT
- ✅ Can generate comparison plots

## Contact

If you encounter issues not covered in troubleshooting:
1. Check TRL version: `pip show trl` (need >= 0.8.0)
2. Check CUDA: `nvidia-smi`
3. Review logs in `runs/<run_id>/metadata.json`
4. Check `GRPO_TEST_README.md` for detailed solutions

---

**Status:** Ready to test! Start with `run_grpo_test_colab.ipynb` 🚀
