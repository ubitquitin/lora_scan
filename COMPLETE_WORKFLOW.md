# 🔬 Complete SFT vs GRPO Distillation Study Workflow

## 🎯 Research Question

**Does the 16x SFT/GRPO adapter magnitude difference survive distillation from 1.5B → 0.5B?**

Your finding (1.5B):
- SFT adapter norm: ~0.7-0.8
- GRPO adapter norm: ~0.04-0.05  
- **Ratio: 14-18x** ✓

After distillation (0.5B): ???x

---

## 📊 What You're Measuring

### Primary Measurement: Adapter Norms
- **Hypothesis**: If distillation preserves learning dynamics, ratio should stay ~16x
- **Alternative outcomes**:
  - Compressed: Ratio drops to ~6x (distillation averages out differences)
  - Amplified: Ratio grows to ~25x (distillation exaggerates differences)

### Secondary Measurement: Steering Sensitivity
- **Hypothesis**: SFT models write more → should be more sensitive to narrative steering
- **Metric**: Slope of steering strength (α) vs completion length

---

## ⚡ Quick Start (Copy-Paste Commands)

```bash
# Navigate to project
cd /home/rohankhopkar/git_repos/lora_scan

# Step 1: Launch training (3 hours, automated)
tmux new -s distillation
bash scripts/launch_distillation.sh sequential
# Press Ctrl+B, then D to detach

# Step 2: Build 0.5B steering vector (10 min, while training runs)
bash scripts/build_0.5B_steering.sh

# Step 3: Check training progress
tmux attach -t distillation  # Press Ctrl+B, D to detach again

# Step 4: After training completes (~3 hours later)
python scripts/measure_all_norms.py

# Step 5: Run steering experiments (30 min)
python scripts/run_all_steering_experiments.py --temperature 0.0

# Step 6: Analyze results (5 min)
python scripts/analyze_steering_sensitivity.py

# Step 7: View results
cat analysis_results/adapter_norms_comparison.json
open analysis_results/steering_sensitivity_plot.png
```

---

## 📋 Detailed Step-by-Step Protocol

### Phase 1: Train Distilled Models (3 hours)

**What**: Knowledge distillation from 1.5B teachers → 0.5B students

**Commands**:
```bash
# Option A: Background mode (recommended)
tmux new -s distillation
bash scripts/launch_distillation.sh sequential
# Ctrl+B, D to detach

# Option B: Foreground with logging
bash scripts/launch_distillation.sh sequential 2>&1 | tee distillation.log

# Monitor progress
tail -f logs/distill_sft_seed42_*.log
watch -n 5 'ls -lh distilled_adapters/runs/*/checkpoint/adapter_model.safetensors'
```

**What happens**:
1. Loads teacher (1.5B with SFT adapter) + student (0.5B base)
2. Trains student to match teacher's output distribution
3. Saves distilled adapter (~4-5MB)
4. Repeats for GRPO

**Expected duration**: 
- SFT: ~90 min (3 epochs)
- GRPO: ~90 min (3 epochs)
- Total: ~3 hours sequential

**Success criteria**:
```bash
# Should see two checkpoints
ls distilled_adapters/runs/distill_sft_seed42/checkpoint/adapter_model.safetensors
ls distilled_adapters/runs/distill_grpo_seed42/checkpoint/adapter_model.safetensors
```

---

### Phase 2: Build 0.5B Steering Vector (10 min)

**What**: Create behavioral steering vector for smaller model

**Why**: 1.5B steering vector won't work on 0.5B (different layer count)

**Commands**:
```bash
bash scripts/build_0.5B_steering.sh
```

**What happens**:
1. Loads 0.5B model (24 layers vs 28 in 1.5B)
2. Generates activations for math vs text prompts
3. Computes difference vector at layer 12 (middle layer)
4. Normalizes to unit norm

**Expected output**:
```
Steering vector built successfully
  Layer: 12
  Norm: 1.0000
  Separability: 0.26  ← Should be >0.1
  
✓ Saved to: steering_vectors/math_vs_text_layer12_0.5B.pt
```

**Success criteria**: Separability >0.1 (good), >0.2 (excellent)

---

### Phase 3: Measure Adapter Norms (5 min)

**What**: PRIMARY MEASUREMENT - compute L2 norms of all adapters

**Commands**:
```bash
python scripts/measure_all_norms.py
```

**What happens**:
1. Loads all 4 adapter checkpoints
2. Computes total L2 norm: `√(Σ ||param||²)`
3. Computes SFT/GRPO ratios for both sizes
4. Checks if ratio is preserved

**Expected output**:
```
Original 1.5B Models:
  SFT norm:  0.7834
  GRPO norm: 0.0489
  Ratio:     16.0x  ← Your original finding

Distilled 0.5B Models:
  SFT norm:  ???
  GRPO norm: ???
  Ratio:     ???x   ← KEY RESULT!

Ratio Change: ±X%
✓ PRESERVED / ↑ AMPLIFIED / ↓ COMPRESSED
```

**Interpretation**:
- **Preserved** (±20%): Distillation maintains learning dynamics
- **Amplified** (>+20%): Distillation exaggerates differences
- **Compressed** (<-20%): Distillation averages out differences

**Files created**:
- `analysis_results/adapter_norms_comparison.json` (detailed stats)

---

### Phase 4: Run Steering Experiments (30 min)

**What**: SECONDARY MEASUREMENT - test steering sensitivity

**Commands**:
```bash
python scripts/run_all_steering_experiments.py --temperature 0.0 --num_samples 3
```

**What happens**:
1. Loads each model + adapter (4 total)
2. For each prompt + alpha combination:
   - Applies steering hook to middle layer
   - Generates 3 completions (greedy, temp=0)
   - Measures completion length
3. Tests alphas: [0, 1, 2, 4, 8]

**Expected duration**: 
- ~7-8 minutes per model
- 4 models × 8 min = ~32 minutes

**Expected output**:
```
1.5B Original Models
  Testing: SFT
    Prompt 1/3: 'Solve this problem...'
    Prompt 2/3: 'Write a story...'
    Prompt 3/3: 'Calculate the...'
  Testing: GRPO
    ...

0.5B Distilled Models
  Testing: SFT distilled
    ...
  Testing: GRPO distilled
    ...

✓ Saved detailed results to: analysis_results/steering_experiments.json
```

**Files created**:
- `analysis_results/steering_experiments.json` (all completions)

---

### Phase 5: Analyze Steering Sensitivity (10 min)

**What**: Compute dose-response curves and sensitivities

**Commands**:
```bash
python scripts/analyze_steering_sensitivity.py
```

**What happens**:
1. Aggregates completion lengths by alpha
2. Fits linear model: `length = sensitivity × α + baseline`
3. Compares SFT vs GRPO sensitivity ratios
4. Creates visualization

**Expected output**:
```
1.5B Original Models
  SFT       sensitivity=+3.214 words/α  baseline=37.2 words
  GRPO      sensitivity=+1.098 words/α  baseline=35.1 words
  Ratio: 2.93x
  → SFT is 2.9x MORE sensitive to steering

0.5B Distilled Models
  SFT distilled  sensitivity=+2.456 words/α  baseline=31.4 words
  GRPO distilled sensitivity=+0.891 words/α  baseline=30.2 words
  Ratio: 2.76x
  → SFT is 2.8x MORE sensitive to steering
```

**Interpretation**:
- **Ratio >1.5**: SFT more sensitive (writes more, steers more)
- **Ratio ~1.0**: Similar sensitivity (steering independent of training)
- **Ratio <0.67**: GRPO more sensitive (unexpected!)

**Files created**:
- `analysis_results/steering_sensitivity_plot.png` (dose-response curves)
- `analysis_results/steering_sensitivity_summary.json` (stats)

---

## 📊 Results Summary

After completing all phases, you'll have:

### Primary Finding: Norm Ratio
```
Original:  16.0x ← Your discovery
Distilled: ???x  ← Does it survive?
```

### Secondary Finding: Steering Sensitivity
```
Original:  SFT is ???x more sensitive
Distilled: SFT is ???x more sensitive
```

### Interpretation Matrix

| Norm Ratio | Steering Sensitivity | Interpretation |
|------------|---------------------|----------------|
| Preserved  | Preserved           | ✓ Learning dynamics fully maintained |
| Preserved  | Changed             | Norm ≠ steering (interesting!) |
| Changed    | Preserved           | Distillation affects magnitude only |
| Changed    | Changed             | Fundamental difference in distillation |

---

## 🆘 Troubleshooting

### Training fails with CUDA OOM
```bash
# Reduce batch size in configs
sed -i 's/batch_size: 4/batch_size: 2/' configs/distill_*.yaml
sed -i 's/gradient_accumulation_steps: 4/gradient_accumulation_steps: 8/' configs/distill_*.yaml
```

### Steering vector not found
```bash
# Build it first
bash scripts/build_0.5B_steering.sh
```

### Training hangs
```bash
# Check GPU
nvidia-smi

# Check logs
tail -f logs/distill_sft_seed42_*.log
```

### Missing dependencies
```bash
pip install transformers peft datasets accelerate safetensors matplotlib
```

---

## 📁 Output Files Reference

All results saved to `analysis_results/`:

```
analysis_results/
├── adapter_norms_comparison.json       ← PRIMARY: Norm measurements
├── steering_experiments.json           ← SECONDARY: All completions
├── steering_sensitivity_summary.json   ← SECONDARY: Sensitivity stats
└── steering_sensitivity_plot.png       ← SECONDARY: Dose-response curves
```

---

## 🎯 Timeline Summary

| Phase | Duration | Can Run In Parallel? |
|-------|----------|---------------------|
| 1. Train distilled models | 3 hours | ❌ Sequential |
| 2. Build 0.5B steering | 10 min | ✅ Yes (during training) |
| 3. Measure norms | 5 min | ❌ After training |
| 4. Steering experiments | 30 min | ❌ After training |
| 5. Analyze sensitivity | 10 min | ❌ After experiments |
| **Total** | **~4 hours** | **3h training + 1h analysis** |

**Optimization**: Run step 2 while step 1 is running → saves 10 min

---

## 🚀 One-Command Launch

For convenience, here's the complete workflow:

```bash
# Launch everything (interactive monitoring)
cd /home/rohankhopkar/git_repos/lora_scan

# Start training in background
tmux new -s distillation
bash scripts/launch_distillation.sh sequential
# Ctrl+B, D to detach

# Build 0.5B steering (while training runs)
bash scripts/build_0.5B_steering.sh

# Wait for training to complete (~3 hours)
# Then run analysis
python scripts/measure_all_norms.py
python scripts/run_all_steering_experiments.py --temperature 0.0
python scripts/analyze_steering_sensitivity.py

# View results
cat analysis_results/adapter_norms_comparison.json
```

---

## 💡 What Each Script Does

### `scripts/train_distilled_adapter.py`
- **Input**: Config YAML (teacher, student, dataset, hyperparams)
- **Process**: Knowledge distillation training loop
- **Output**: Distilled LoRA adapter checkpoint
- **Key metric**: Distillation loss (should decrease)

### `scripts/build_0.5B_steering.sh`
- **Input**: Model name, task type, layer number
- **Process**: Generate activations, compute contrast vector
- **Output**: Normalized steering vector (norm=1.0)
- **Key metric**: Separability (should be >0.1)

### `scripts/measure_all_norms.py`
- **Input**: Adapter checkpoint directories
- **Process**: Load weights, compute L2 norm
- **Output**: Norm values + ratios
- **Key metric**: SFT/GRPO ratio (original vs distilled)

### `scripts/run_all_steering_experiments.py`
- **Input**: Models, adapters, steering vectors, alphas
- **Process**: Generate text with steering hooks
- **Output**: Completions at each alpha
- **Key metric**: Completion length vs alpha

### `scripts/analyze_steering_sensitivity.py`
- **Input**: Steering experiment results JSON
- **Process**: Fit linear models, compute sensitivities
- **Output**: Plot + sensitivity ratios
- **Key metric**: Sensitivity slope (words/α)

---

## 📞 Next Steps After Results

### If Ratio is Preserved (~16x)
→ Conclusion: Distillation maintains SFT/GRPO differences
→ Compare with coworker's results (different models)
→ Write up: "Adapter magnitude differences survive distillation"

### If Ratio is Compressed (<10x)
→ Conclusion: Distillation averages out training differences
→ Try: Larger student model (1B instead of 0.5B)
→ Try: Higher distillation temperature

### If Ratio is Amplified (>20x)
→ Conclusion: Distillation exaggerates differences (surprising!)
→ Investigate: Why does distillation amplify?
→ Test: Different student architectures

---

## 🤝 Coordination with Coworker

**Questions to ask**:
1. "What model sizes did you use for SFT/GRPO comparison?"
2. "Did you measure adapter norms or just behavior?"
3. "What steering vectors did you use (adapter diffs or behavioral)?"
4. "What were your key quantitative findings?"

**Your contribution**:
- Different model sizes (1.5B → 0.5B distillation)
- Quantitative norm measurements (not just behavior)
- Distillation angle (novel direction)

Your work is complementary, not overlapping!

---

## ✅ Success Criteria

**Minimum viable result**:
- ✓ Both distilled models trained successfully
- ✓ Adapter norms measured for all 4 models
- ✓ SFT/GRPO ratio computed for original + distilled
- ✓ Clear answer to: "Does 16x ratio survive distillation?"

**Full result**:
- ✓ Above + steering experiments completed
- ✓ Sensitivity ratios computed
- ✓ Dose-response curves plotted
- ✓ Interpretation: Does steering sensitivity match norms?

---

## 🎉 You're Ready!

Start here:
```bash
cd /home/rohankhopkar/git_repos/lora_scan
bash scripts/launch_distillation.sh sequential
```

Check back in ~3 hours for results!
