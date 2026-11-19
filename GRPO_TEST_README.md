# GRPO Testing and Sweep Guide

## Overview

This guide helps you test GRPO (Group Relative Policy Optimization) training and prepare for a full parameter sweep similar to the SFT sweep.

## Step 1: Simple GRPO Test

**Goal:** Verify GRPO works in your environment before running the full sweep.

### Configuration: `configs/experiments/grpo_simple_test.yaml`

- **Model:** qwen25-1.5b (4-bit quantized)
- **Dataset:** GSM8K (128 train, 50 eval)
- **Training:** 100 steps, GRPO with correctness reward
- **LoRA:** rank=1, alpha=8, all layers

### How to Run

**Option 1: Google Colab (Recommended)**
1. Open `run_grpo_test_colab.ipynb`
2. Run all cells sequentially
3. Check results in the final cell

**Option 2: Local/Command Line**
```bash
python scripts/run.py configs/experiments/grpo_simple_test.yaml
```

### Expected Results

✅ **Success indicators:**
- Training completes ~100 steps (10-15 min on L4 GPU)
- No CUDA out of memory errors
- Final accuracy > 0.15 (better than random)
- Mean completion tokens is reasonable (50-300)

❌ **Common failures:**
- **OOM Error:** Reduce `per_device_train_batch_size` to 8
- **TRL version error:** Update TRL: `pip install trl --upgrade`
- **Reward function error:** Check `src/lorascan/train.py:correctness_reward`

## Step 2: Full GRPO Sweep (After Test Passes)

**Goal:** Replicate the full SFT sweep but with GRPO training.

### Configuration: `configs/experiments/grpo_full_sweep.yaml`

This config will sweep the same parameters as `pilot_replication_full_sweep.yaml`:
- **Models:** [qwen25-1.5b, qwen25-3b, gemma2-2b]
- **Seeds:** [42, 123, 456]
- **LoRA alpha:** [1, 4, 6, 8, 32, 128]
- **LoRA location:** [early, middle, late, all]
- **Method:** grpo (instead of [none, sft])

**Total experiments:** 3 models × 3 seeds × 6 alphas × 4 locations = 216 runs

### Key Differences from SFT

| Parameter | SFT | GRPO |
|-----------|-----|------|
| Learning rate | 1.0e-4 | 1.0e-5 (10x lower) |
| Training approach | Supervised on gold answers | Policy optimization with rewards |
| Reward function | N/A | Correctness-based (1.0 if correct, 0.0 if wrong) |
| Generations per prompt | 1 | 4 (samples multiple completions) |
| Expected time per run | ~7 min | ~15-20 min (generates 4x completions) |

### GRPO Hyperparameters (Tunable)

If the simple test shows poor results, consider tuning:

```yaml
training:
  learning_rate: 1.0e-5         # Try [5e-6, 1e-5, 5e-5]
  num_generations: 4            # More = better signal, slower
  max_completion_length: 512    # Longer for reasoning tasks
  max_steps: 500                # May need more than SFT
```

## Step 3: Running the Full Sweep

**Estimated time:** 
- L4 GPU: ~54 hours (216 runs × 15 min/run)
- T4 GPU: ~72 hours (slower)

**Recommended approach:**
1. Run in Google Colab with Drive persistence
2. Use `run_sweep_colab_persistent.ipynb` as template
3. Results auto-sync to Drive every completed run
4. Can interrupt/resume anytime

**Command:**
```bash
python scripts/run.py configs/experiments/grpo_full_sweep.yaml
```

## Analysis: GRPO vs SFT Comparison

After both sweeps complete, you can compare:

### Key Questions to Answer:

1. **Does GRPO prevent collapse?**
   - Compare GRPO accuracy vs SFT accuracy
   - Check if GRPO maintains base accuracy

2. **How does alpha affect GRPO?**
   - Plot accuracy vs alpha for both methods
   - Does GRPO need different alpha scaling?

3. **Layer location effects**
   - Does GRPO benefit from different layer placements?
   - Compare early/middle/late/all for both methods

4. **Model size scaling**
   - How does GRPO behave on 0.5B vs 3B models?
   - Does collapse reduction improve with model size?

### Sample Analysis Code:

```python
from lorascan import runs
import pandas as pd
import matplotlib.pyplot as plt

# Load results
results = runs.collect_results()
df = pd.DataFrame(results)

# Split by method
sft = df[df['method'] == 'sft']
grpo = df[df['method'] == 'grpo']

# Compare accuracy by alpha
fig, ax = plt.subplots(figsize=(10, 6))
sft.groupby('alpha')['accuracy'].mean().plot(label='SFT', marker='o', ax=ax)
grpo.groupby('alpha')['accuracy'].mean().plot(label='GRPO', marker='s', ax=ax)
ax.set_xlabel('LoRA Alpha')
ax.set_ylabel('Accuracy')
ax.legend()
ax.set_title('GRPO vs SFT: Accuracy by Alpha')
plt.show()
```

## Troubleshooting

### GRPO-Specific Issues

**1. Reward always returns 0**
- Check evaluator is parsing completions correctly
- Verify gold answers are in correct format
- Add debug prints in `correctness_reward` function

**2. Training diverges (loss → inf)**
- Lower learning rate (try 5e-6)
- Increase warmup steps
- Check gradient clipping (`max_grad_norm: 1.0`)

**3. Very slow training**
- Reduce `num_generations` from 4 to 2
- Increase `per_device_train_batch_size` if VRAM allows
- Use gradient accumulation

**4. Accuracy worse than baseline**
- GRPO may need more steps than SFT
- Try higher learning rate (1e-4)
- Check reward function is working correctly

## Next Steps

1. ✅ Run simple GRPO test
2. ⬜ Analyze test results, tune hyperparameters if needed
3. ⬜ Create `grpo_full_sweep.yaml` config
4. ⬜ Run full sweep on Colab
5. ⬜ Compare GRPO vs SFT results
6. ⬜ Write up findings

## References

- **SFT Sweep:** `configs/experiments/pilot_replication_full_sweep.yaml`
- **GRPO Implementation:** `src/lorascan/train.py:train_grpo`
- **TRL GRPO Docs:** https://huggingface.co/docs/trl/grpo_trainer
