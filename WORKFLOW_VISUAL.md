# 🔬 Visual Workflow Summary

## 📊 What You're Testing

```
┌─────────────────────────────────────────────────────────┐
│  Does the 16x SFT/GRPO difference survive distillation? │
│                                                           │
│  Original (1.5B):                                         │
│    SFT norm:  0.78  ━━━━━━━━━━━━━━━━  16x                │
│    GRPO norm: 0.05  ━                 ↑                   │
│                                                           │
│  After Distillation (0.5B):                               │
│    SFT norm:  ???   ━━━━━━━━━━━━━━━━  ???x               │
│    GRPO norm: ???   ━                 ↑                   │
└─────────────────────────────────────────────────────────┘
```

---

## 🎯 Complete Workflow

```
START
  │
  ├─► Phase 1: Train Distilled Models (3 hours)
  │     │
  │     ├─► Distill SFT:  1.5B teacher → 0.5B student
  │     │   Input:  b0_adapters/runs/fe922ae54b/checkpoint/
  │     │   Output: distilled_adapters/runs/distill_sft_seed42/checkpoint/
  │     │   Method: Knowledge distillation (match teacher outputs)
  │     │
  │     └─► Distill GRPO: 1.5B teacher → 0.5B student
  │         Input:  b0_adapters/runs/7134f66f6e/checkpoint/
  │         Output: distilled_adapters/runs/distill_grpo_seed42/checkpoint/
  │         Method: Knowledge distillation (match teacher outputs)
  │
  ├─► Phase 2: Build 0.5B Steering Vector (10 min, parallel with Phase 1)
  │     │
  │     └─► Create behavioral steering vector
  │         Input:  Math prompts vs Text prompts
  │         Output: steering_vectors/math_vs_text_layer12_0.5B.pt
  │         Method: Activation difference at layer 12
  │         Metric: Separability score (should be >0.1)
  │
  ├─► Phase 3: Measure Adapter Norms ⭐ PRIMARY (5 min)
  │     │
  │     └─► Compute L2 norms
  │         Input:  All 4 adapter checkpoints
  │         Output: analysis_results/adapter_norms_comparison.json
  │         Metric: SFT/GRPO ratio (original vs distilled)
  │
  │         KEY QUESTION: Is ratio preserved?
  │           ✓ Preserved  (~16x) → Distillation maintains dynamics
  │           ↑ Amplified  (>20x) → Distillation exaggerates
  │           ↓ Compressed (<10x) → Distillation averages out
  │
  ├─► Phase 4: Run Steering Experiments (30 min)
  │     │
  │     └─► Test steering sensitivity
  │         Input:  4 models + steering vectors
  │         Output: analysis_results/steering_experiments.json
  │         Method: Generate text at α = [0, 1, 2, 4, 8]
  │         Metric: Completion length vs steering strength
  │
  └─► Phase 5: Analyze Sensitivity (10 min)
        │
        └─► Compute dose-response curves
            Input:  Steering experiment results
            Output: analysis_results/steering_sensitivity_plot.png
            Method: Fit linear model (length = sensitivity × α)
            Metric: Sensitivity ratio (SFT vs GRPO)

FINISH → Results ready for analysis!
```

---

## ⚡ Quick Launch Commands

```bash
# 1. START HERE: Launch training (background mode)
cd /home/rohankhopkar/git_repos/lora_scan
tmux new -s distillation
bash scripts/launch_distillation.sh sequential
# Ctrl+B, D to detach

# 2. While training runs (10 min)
bash scripts/build_0.5B_steering.sh

# 3. Wait ~3 hours for training to complete
# Check progress:
tmux attach -t distillation  # Ctrl+B, D to detach

# 4. After training completes (45 min)
python scripts/measure_all_norms.py                    # 5 min
python scripts/run_all_steering_experiments.py --temperature 0.0  # 30 min
python scripts/analyze_steering_sensitivity.py         # 10 min

# 5. View results
cat analysis_results/adapter_norms_comparison.json
open analysis_results/steering_sensitivity_plot.png
```

---

## 📊 What Each Measurement Tells You

### Primary: Adapter Norm Ratio
```
Question: Does distillation preserve magnitude differences?

Metric: ||SFT adapter|| / ||GRPO adapter||

Original (1.5B):  16.0x
Distilled (0.5B): ???x

Interpretation:
  16 ± 3x  → ✓ PRESERVED  (distillation maintains learning dynamics)
  > 20x    → ↑ AMPLIFIED  (distillation exaggerates differences)
  < 10x    → ↓ COMPRESSED (distillation averages out differences)
```

### Secondary: Steering Sensitivity
```
Question: Do SFT models respond differently to steering?

Metric: d(length)/d(α) [words per steering unit]

Expected: SFT writes more → should steer more

Interpretation:
  SFT_sens / GRPO_sens > 1.5  → SFT more sensitive (consistent with norms)
  SFT_sens / GRPO_sens ~ 1.0  → Similar sensitivity (steering independent)
  SFT_sens / GRPO_sens < 0.67 → GRPO more sensitive (surprising!)
```

---

## 📁 Key Files Cheatsheet

### Input Files (Already exist)
```
b0_adapters/runs/fe922ae54b/checkpoint/        ← Teacher: SFT 1.5B
b0_adapters/runs/7134f66f6e/checkpoint/        ← Teacher: GRPO 1.5B
steering_vectors/math_vs_text_layer18.pt       ← Steering: 1.5B
```

### Generated Files (Phase 1-2)
```
distilled_adapters/runs/distill_sft_seed42/checkpoint/   ← Student: SFT 0.5B
distilled_adapters/runs/distill_grpo_seed42/checkpoint/  ← Student: GRPO 0.5B
steering_vectors/math_vs_text_layer12_0.5B.pt            ← Steering: 0.5B
```

### Output Files (Phase 3-5)
```
analysis_results/adapter_norms_comparison.json      ⭐ PRIMARY RESULT
analysis_results/steering_experiments.json          📊 All completions
analysis_results/steering_sensitivity_summary.json  📊 Sensitivity stats
analysis_results/steering_sensitivity_plot.png      📊 Dose-response curves
```

---

## 🎯 Decision Tree: What To Do With Results

```
START: Look at adapter_norms_comparison.json
  │
  ├─► Ratio preserved (~16x)?
  │   │
  │   ├─► YES → ✓ Main hypothesis confirmed!
  │   │         Check steering sensitivity:
  │   │         - Matches norm ratio? → Full consistency ✓
  │   │         - Doesn't match? → Interesting discrepancy!
  │   │
  │   └─► NO → Distillation changes dynamics
  │             │
  │             ├─► Amplified (>20x)?
  │             │   → Investigate why distillation exaggerates
  │             │   → Test different distillation temperature
  │             │
  │             └─► Compressed (<10x)?
  │                 → Distillation averages out differences
  │                 → Try larger student (1B instead of 0.5B)
  │
  └─► Compare with coworker's results
      - Different model sizes? → Complementary findings
      - Same size? → Validate/dispute each other
      - Different methods? → Compare approaches
```

---

## ⏱️ Timeline at a Glance

```
Hour 0:00 ┬─► Launch training (tmux)
          └─► Build 0.5B steering (10 min)
          
Hour 0:10 ───► Training running...
          
Hour 3:00 ───► Training completes ✓
          
Hour 3:00 ┬─► Measure norms (5 min)
Hour 3:05 ├─► Run steering exps (30 min)
Hour 3:35 └─► Analyze sensitivity (10 min)

Hour 3:45 ───► ✓ ALL RESULTS READY!
```

**Total active time**: ~1 hour (setup + analysis)  
**Total wall time**: ~4 hours (includes 3h training)

---

## 🚀 One-Liner to Start

```bash
cd /home/rohankhopkar/git_repos/lora_scan && tmux new -s distillation -d "bash scripts/launch_distillation.sh sequential" && bash scripts/build_0.5B_steering.sh && echo "✓ Training started in background! Check with: tmux attach -t distillation"
```

---

## 🆘 Troubleshooting Decision Tree

```
Problem?
  │
  ├─► Training fails?
  │   │
  │   ├─► CUDA OOM → Reduce batch_size in configs/*.yaml
  │   ├─► Missing deps → pip install transformers peft datasets
  │   └─► Hangs → Check nvidia-smi, inspect logs/
  │
  ├─► Steering vector not found?
  │   │
  │   └─► Run: bash scripts/build_0.5B_steering.sh
  │
  ├─► Checkpoint not found?
  │   │
  │   └─► Training not complete yet → Wait or check logs/
  │
  └─► Results look weird?
      │
      ├─► Norms too similar → Check temperature=0.0 in steering
      ├─► Steering no effect → Check separability >0.1
      └─► Still confused → Read COMPLETE_WORKFLOW.md
```

---

## 💡 Understanding the Science

### Why Knowledge Distillation?
```
Teacher (1.5B):     [Complex representation]
         ↓ Distill
Student (0.5B):     [Compressed representation]

Question: Does compression preserve SFT/GRPO differences?
```

### Why Steering Vectors?
```
Math prompt:    [activation_math]
Text prompt:    [activation_text]
Steering vec:   activation_math - activation_text

Effect: Pushing model toward "math-like" behavior

Question: Do SFT/GRPO respond differently?
```

### Why This Matters
```
If ratio preserved → Training method difference is fundamental
                    (survives compression)

If ratio changes   → Training method difference is superficial
                    (lost in compression)
```

---

## ✅ Definition of Done

**Minimum Success**:
- [x] Both distilled models trained
- [x] Adapter norms measured
- [x] Answer to: "Does 16x ratio survive?"

**Full Success**:
- [x] Above +
- [x] Steering experiments completed
- [x] Sensitivity ratios computed
- [x] Interpretation: Does steering match norms?

**Bonus**:
- [ ] Comparison with coworker's results
- [ ] Second seed for validation
- [ ] Write-up started

---

## 🎉 Ready to Start?

```bash
# Copy-paste this:
cd /home/rohankhopkar/git_repos/lora_scan
bash scripts/launch_distillation.sh sequential
```

Check back in 3 hours! ⏰
