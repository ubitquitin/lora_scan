# 🚀 Distillation Study Launch Guide

## ✅ What's Ready

### Infrastructure Complete
- ✓ **Steering vector built** (math_vs_text, layer 18, norm=1.0, separability=0.26)
- ✓ **Training script** (`scripts/train_distilled_adapter.py`)
- ✓ **Configs created** (SFT seed42, GRPO seed42)
- ✓ **Launch script** (`scripts/launch_distillation.sh`)
- ✓ **Task tracking** (10 tasks created with dependencies)

### Teacher Adapters Verified
- ✓ SFT seed42: `b0_adapters/runs/fe922ae54b/checkpoint` (norm ~0.8)
- ✓ GRPO seed42: `b0_adapters/runs/7134f66f6e/checkpoint` (norm ~0.05)

### Models Available
- ✓ Teacher: Qwen/Qwen2.5-1.5B-Instruct
- ✓ Student: Qwen/Qwen2.5-0.5B-Instruct (3x smaller)

---

## 🎯 Next Steps

### Step 1: Test Setup (5-10 minutes)

**Why**: Verify everything works before starting 8+ hour training

```bash
# Run quick test with small config
bash scripts/launch_distillation.sh test
```

**Expected output:**
```
✅ TEST PASSED - Ready for full training
```

**If test fails**, check:
- GPU available: `nvidia-smi`
- Dependencies: `pip install transformers peft datasets accelerate`
- Disk space: `df -h` (need ~20GB for models + outputs)

### Step 2: Launch Training (Choose One)

#### Option A: Sequential (Recommended, Safer)
Trains one model at a time. Takes ~6-8 hours total.

```bash
bash scripts/launch_distillation.sh sequential
```

**Pros:**
- Works on single GPU
- Lower memory requirements (~24GB VRAM)
- Can monitor logs easily

**Cons:**
- Slower (2x time)

#### Option B: Parallel (If You Have Resources)
Trains both models simultaneously. Takes ~4 hours.

```bash
bash scripts/launch_distillation.sh parallel
```

**Pros:**
- 2x faster
- Done overnight

**Cons:**
- Needs 2 GPUs or ~40GB VRAM
- Harder to monitor

#### Option C: Background (Fire and Forget)
Run training and disconnect:

```bash
# With tmux/screen
tmux new -s distillation
bash scripts/launch_distillation.sh sequential
# Ctrl+B, D to detach

# Or with nohup
nohup bash scripts/launch_distillation.sh sequential > distillation.log 2>&1 &
tail -f distillation.log
```

### Step 3: Monitor Progress

**Check logs:**
```bash
# Latest log files
ls -lt logs/*.log | head -2

# Follow training
tail -f logs/distill_sft_seed42_*.log

# Check for errors
grep -i error logs/*.log
```

**Check outputs:**
```bash
# List checkpoints
ls -lh distilled_adapters/runs/*/checkpoint/

# Check adapter size (should be ~4.5MB like originals)
du -sh distilled_adapters/runs/*/checkpoint/
```

**Training progress markers:**
- "Loading teacher..." → Setup phase
- "Starting training..." → Training started
- "Epoch 1/3" → First epoch
- "Saving final model..." → Almost done
- "✓ Training complete!" → Done!

### Step 4: While Training Runs (Optional)

**Contact coworker** (Task #10):
```
Subject: Quick question about steering experiments

Hey! I'm running some follow-up experiments on our adapter work.

Quick questions:
1. For steering - did you use behavioral vectors (math vs text) or 
   adapter diffs (SFT-base)?
2. What temperature did you use? I found 0.7 adds noise.
3. Did you normalize vectors before comparing norms?
4. Have you tested distillation effects?

I'm getting 16x norm difference (SFT: 0.7-0.8, GRPO: 0.04-0.05) 
which matches the writing behavior gap. Does that align with your 
findings?

Currently testing if distillation preserves this difference - 
happy to share results when ready!
```

**Build 0.5B steering vector** (Task #7):
```bash
# While training runs, prepare for next phase
python scripts/build_behavioral_steering.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --task math_vs_text \
    --layer 9 \  # Half of 18 (proportional to model depth)
    --normalize \
    --output steering_vectors/math_vs_text_layer9_0.5B.pt
```

---

## 📊 Expected Timeline

```
Day 1 (Today):
  [ ] Test setup (10 min)
  [ ] Launch training (5 min setup, 6-8h run)
  [ ] Contact coworker (5 min)
  [ ] Build 0.5B steering vector (5 min)
  ✓   Total active time: 30 min
  ⏰  Wait time: overnight

Day 2:
  [ ] Verify training completed
  [ ] Extract adapter diffs (Task #5)
  [ ] Compare norms (Task #6)
  [ ] Initial analysis
  ⏰  Time: 2-3 hours

Day 3:
  [ ] Run steering experiments (Task #8)
  [ ] Compare steering responses (Task #9)
  [ ] Generate visualizations
  ⏰  Time: 3-4 hours

Day 4-5:
  [ ] Write up findings
  [ ] Compare with coworker's results (if available)
  [ ] Prepare figures/tables
```

---

## 🎓 What You're Testing

### Hypothesis 1: Magnitude Preservation
**Question**: Does distillation preserve the 16x SFT/GRPO difference?

**Measure**: 
```python
original_ratio = sft_norm / grpo_norm  # ~16x
distilled_ratio = distill_sft_norm / distill_grpo_norm  # ???

if distilled_ratio ≈ original_ratio:
    print("✓ Preserved - behavior geometry is robust")
elif distilled_ratio < original_ratio:
    print("⚠ Compressed - distillation reduces differences")
else:
    print("⚡ Amplified - distillation exaggerates differences")
```

### Hypothesis 2: Steering Response
**Question**: Do distilled models respond to steering differently?

**Measure**:
```python
# Dose-response slope
original_slope = fit(alphas, math_rates_1.5B)
distilled_slope = fit(alphas, math_rates_0.5B)

if distilled_slope < original_slope:
    print("✓ More steerable - smaller models less rigid")
else:
    print("⚠ Less steerable - behavior more baked in")
```

### Hypothesis 3: SFT vs GRPO Steering
**Question**: Does GRPO resist steering less than SFT?

**Rationale**:
- SFT: Large norms → strong behavior → might resist steering
- GRPO: Small norms → weak behavior → might respond to steering

**Test**: Apply same behavioral vector to both, compare response.

---

## 📁 Output Structure

After training completes:

```
distilled_adapters/
└── runs/
    ├── distill_sft_seed42_logit/
    │   ├── checkpoint/
    │   │   ├── adapter_model.safetensors  ← Main artifact
    │   │   ├── adapter_config.json
    │   │   └── README.md
    │   └── distillation_config.yaml
    └── distill_grpo_seed42_logit/
        └── checkpoint/
            └── ...

logs/
├── distill_sft_seed42_YYYYMMDD_HHMMSS.log
└── distill_grpo_seed42_YYYYMMDD_HHMMSS.log

steering_vectors/
├── math_vs_text_layer18.pt          ← For 1.5B models
├── math_vs_text_layer18.json
├── math_vs_text_layer9_0.5B.pt     ← For 0.5B models
└── math_vs_text_layer9_0.5B.json
```

---

## 🔧 Troubleshooting

### Out of Memory (OOM)
```bash
# Reduce batch size in config
sed -i 's/batch_size: 4/batch_size: 2/' configs/distill_*.yaml

# Or increase gradient accumulation
sed -i 's/gradient_accumulation_steps: 4/gradient_accumulation_steps: 8/' configs/distill_*.yaml
```

### Training Hangs
```bash
# Check GPU usage
watch -n 1 nvidia-smi

# Kill and restart
pkill -f train_distilled_adapter
bash scripts/launch_distillation.sh sequential
```

### Slow Training
**Expected**: ~2-3 it/s for 1.5B→0.5B distillation
**If slower**: Check GPU utilization, might need larger batch

### Dependencies Missing
```bash
pip install -r requirements.txt

# Or minimal install:
pip install transformers>=4.40.0 peft datasets accelerate torch
```

---

## ✨ Success Criteria

### Training Complete ✓
- [ ] Both checkpoints exist: `distilled_adapters/runs/*/checkpoint/adapter_model.safetensors`
- [ ] Checkpoint sizes ~4-5MB each
- [ ] No errors in logs: `grep -i error logs/*.log`

### Results Make Sense ✓
- [ ] Distilled SFT norm > distilled GRPO norm (direction preserved)
- [ ] Steering works on base 0.5B model (control check)
- [ ] Dose-response curves are monotonic (α↑ → effect↑)

### Ready to Compare ✓
- [ ] Have norms for all 4 models (original + distilled)
- [ ] Have steering results for all conditions
- [ ] Can answer: "Does distillation preserve adapter geometry?"

---

## 🚀 Launch Commands Summary

```bash
# 1. Test (5-10 min)
bash scripts/launch_distillation.sh test

# 2. If test passes, launch training (overnight)
bash scripts/launch_distillation.sh sequential

# 3. While waiting, contact coworker & build 0.5B vector
# (See Step 4 above)

# 4. Next morning, check completion
ls -lh distilled_adapters/runs/*/checkpoint/adapter_model.safetensors

# 5. If both exist, proceed to analysis
# (See Day 2 in timeline)
```

---

## 📬 Questions?

**Setup issues?** Check `DISTILLATION_EXPERIMENT_PLAN.md` for detailed protocol

**Training questions?** See logs in `logs/distill_*.log`

**Conceptual questions?** See `STEERING_BUG_ANALYSIS.md` for technical background

**Quick reference?** See `README_ANALYSIS.md` for visual summary

---

**You're all set! Start with the test, then launch training. Good luck! 🎉**
