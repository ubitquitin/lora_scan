# GRPO Quick Start Guide

## 🎯 Goal
Test if GRPO training works, then run a full parameter sweep to compare against SFT results.

## 📦 What You Have

4 new files ready to use:

1. **`configs/experiments/grpo_simple_test.yaml`** - Quick validation config
2. **`configs/experiments/grpo_full_sweep.yaml`** - Full 216-run sweep
3. **`run_grpo_test_colab.ipynb`** - Test runner for Colab
4. **`GRPO_TEST_README.md`** - Detailed documentation

## ⚡ Quick Start (3 Steps)

### Step 1: Test GRPO (10-15 min)

**In Google Colab:**
```
1. Upload run_grpo_test_colab.ipynb
2. Run all cells
3. Check final cell for ✅ or ❌
```

**Success looks like:**
```
✅ GRPO test completed successfully!

TRAINING:
  Final loss:      0.52
  Steps:           100
  Time:            623.4s
  Peak VRAM:       18.23 GB

EVALUATION:
  Accuracy:        0.2400
  Correct/Total:   12/50
  Mean tokens:     127.3

✅ GRPO appears to be working!
   Model learned something (accuracy > chance)
   Ready to run full GRPO sweep.
```

### Step 2: Fix Issues (If Needed)

**CUDA OOM?**
```yaml
# Edit configs/experiments/grpo_simple_test.yaml
per_device_train_batch_size: 16  →  8
```

**Low accuracy (<0.15)?**
```yaml
learning_rate: 1.0e-5  →  5.0e-5
max_steps: 100  →  200
```

### Step 3: Run Full Sweep

**Once test passes, run the big sweep:**

In Colab (modify `run_sweep_colab_persistent.ipynb`):
```python
# Change this line:
"configs/experiments/pilot_replication_full_sweep.yaml"
# To:
"configs/experiments/grpo_full_sweep.yaml"
```

**Stats:**
- 216 experiments (3 models × 3 seeds × 6 alphas × 4 locations)
- ~63 hours on L4 GPU
- Results auto-sync to Drive

## 🔬 What to Compare After Both Sweeps

```python
# Load results
from lorascan import runs
import pandas as pd

results = runs.collect_results()
df = pd.DataFrame(results)

# Compare methods
comparison = df.groupby(['method', 'alpha', 'location'])['accuracy'].mean()
print(comparison.unstack('method'))

# Key question: Does GRPO prevent collapse?
sft_accuracy = df[df['method'] == 'sft']['accuracy'].mean()
grpo_accuracy = df[df['method'] == 'grpo']['accuracy'].mean()
print(f"\nSFT avg:  {sft_accuracy:.4f}")
print(f"GRPO avg: {grpo_accuracy:.4f}")
```

## 🚨 Common Issues

| Problem | Solution |
|---------|----------|
| CUDA Out of Memory | Reduce `per_device_train_batch_size` to 8 |
| TRL import error | `pip install trl --upgrade` |
| Reward always 0 | Check completions format in logs |
| Training diverges (NaN) | Lower learning rate to 5e-6 |

## 📊 Expected Results

**Based on SFT collapse findings:**

| Method | Expected Accuracy | Expected Tokens |
|--------|-------------------|-----------------|
| Base (none) | ~0.64 | ~288 |
| SFT | ~0.42 (collapse!) | ~77 |
| GRPO | **???** (testing now!) | **???** |

**Hypothesis:** GRPO should maintain higher accuracy than SFT because:
- Uses reward signal instead of teacher forcing
- Explores multiple completions per prompt
- May be more robust to distribution shift

## ✅ Checklist

**Before starting:**
- [ ] Google Colab has GPU runtime selected
- [ ] HuggingFace token is set (for model downloads)
- [ ] Google Drive mounted for result persistence

**Run test:**
- [ ] Upload `run_grpo_test_colab.ipynb` to Colab
- [ ] Run all cells
- [ ] Verify test passes (accuracy > 0.15)

**Run full sweep (only after test passes):**
- [ ] Update sweep notebook to use `grpo_full_sweep.yaml`
- [ ] Start the sweep (~63 hours)
- [ ] Monitor Drive sync is working

**Analysis:**
- [ ] Both SFT and GRPO sweeps complete
- [ ] Load results with `runs.collect_results()`
- [ ] Compare accuracies across methods
- [ ] Plot alpha vs accuracy for both methods
- [ ] Draw conclusions about collapse prevention

## 📚 Files Reference

```
configs/experiments/
├── grpo_simple_test.yaml       ← Start here (test)
├── grpo_full_sweep.yaml        ← Run after test passes
└── pilot_replication_full_sweep.yaml  ← SFT baseline

run_grpo_test_colab.ipynb       ← Colab runner for test
GRPO_TEST_README.md             ← Full documentation
GRPO_QUICKSTART.md              ← This file
```

## 🎓 Key Differences: SFT vs GRPO

```
SFT:  gold_answer → supervise token predictions
GRPO: correctness_reward → optimize policy

SFT:  generates 1 completion → trains on it
GRPO: generates 4 completions → ranks by reward → updates policy

SFT:  fast (~7 min/run)
GRPO: slow (~17 min/run) due to 4× generation

SFT:  collapses to short, incorrect answers
GRPO: ??? (that's what we're testing!)
```

## 💡 Pro Tips

1. **Test first!** Don't skip the simple test. 15 minutes now saves 63 hours later.

2. **Watch the rewards:** Check training logs for reward distribution. Should see mix of 0.0 and 1.0.

3. **Sync early, sync often:** Make sure Drive sync works before leaving it overnight.

4. **Compare apples to apples:** Use same data splits (first 512 samples, no shuffle) for both methods.

5. **Look at individual examples:** When comparing, check `runs/<run_id>/items.json` to see actual completions.

---

**Ready?** Open `run_grpo_test_colab.ipynb` and let's test GRPO! 🚀
