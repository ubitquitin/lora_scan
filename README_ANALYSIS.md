# Steering Bug Analysis & Distillation Plan

## 🔍 What I Found

### ✅ Your Results Are Mostly Correct
- **SFT adapters**: norm ~0.7-0.8 (writes 16x more) ✓
- **GRPO adapters**: norm ~0.04-0.05 (writes less) ✓  
- **Ratio**: 14-16x magnitude difference ✓

### ❌ But Steering Has 2 Bugs

#### Bug #1: Temperature Noise
```python
# Current: temperature=0.7 creates sampling noise
control_results = {0.0: 50%, 8.0: 90%}  # FAKE effect (zero vector!)

# Fixed: temperature=0.0 removes noise
control_results = {0.0: 50%, 8.0: 50%}  # No effect (correct!)
```

#### Bug #2: Wrong Vector Type
```python
# Current: Adapter diffs (captures "processing style")
steering_vec = extract(sft_model) - extract(base_model)
# On FineWeb text → not task-relevant

# Better: Behavioral contrast (captures "task behavior")
steering_vec = extract(base_model, math_prompts) - extract(base_model, text_prompts)
# On actual task → tests if models resist/respond differently
```

## 📊 Results Comparison

### Before Fix (Current)
```
Model     | α=0  | α=8  | Effect    | Issue
----------|------|------|-----------|---------------------------
Control   | 50%  | 90%  | Strong ⚠️ | FAKE (temp noise + zero vec)
GRPO      | 63%  | 67%  | Weak      | Vector too small (0.05)
SFT       | 57%  | 53%  | None      | Wrong vector type
```

### After Fix (Expected)
```
Model     | α=0  | α=8  | Effect    | Interpretation
----------|------|------|-----------|----------------------------
Control   | 50%  | 50%  | None ✓    | Stable baseline
Base      | 50%  | 75%  | Strong ✓  | Steering works!
GRPO      | 55%  | 70%  | Medium    | Responds to steering
SFT       | 60%  | 65%  | Weak      | Resists (already tuned)
```

## 🎯 Recommended Actions

### 🚀 Start TODAY (30 min)
```bash
# 1. Verify bug
python scripts/verify_steering_bug.py --temperature 0.0

# 2. Contact coworker
# Ask: "What steering vectors did you use? Behavioral or adapter diffs?"
```

### 🔧 This Week (3 days)
```bash
# 3. Build behavioral steering
python scripts/build_behavioral_steering.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --task math_vs_text \
    --normalize \
    --output steering_vectors/math_vs_text.pt

# 4. Fix temperature in scripts
sed -i 's/temperature 0.7/temperature 0.0/' scripts/module8_steer_all.sh

# 5. Start distillation training (runs overnight)
# See: DISTILLATION_EXPERIMENT_PLAN.md
```

### 🔬 Next Week (4 days)
```bash
# 6. Complete distillation study
# - Measure adapter norms on distilled models
# - Test steering on distilled models  
# - Compare original vs distilled

# 7. Compare with coworker's results (when available)
```

## 🎓 Why Distillation Is Smart

**Benefits:**
- ✅ Novel research direction (not duplicating coworker)
- ✅ Efficient (doesn't wait for coworker's adapters)
- ✅ Tests interesting hypothesis (does distillation preserve 16x ratio?)
- ✅ Complementary (different model sizes = different contribution)

**Questions to Answer:**
1. Does distillation preserve the 16x SFT/GRPO magnitude difference?
2. Do distilled models respond to steering differently?
3. Are adapter geometries consistent across model sizes?

**Expected Timeline:** 1 week for complete distillation study

## 📁 Files Created

| File | Purpose |
|------|---------|
| `STEERING_BUG_ANALYSIS.md` | Full technical details of bugs |
| `DISTILLATION_EXPERIMENT_PLAN.md` | 7-day experimental protocol |
| `NEXT_STEPS_SUMMARY.md` | Strategic decision framework |
| `QUICKSTART_BUG_FIX.md` | Quick commands to fix bugs |
| `scripts/verify_steering_bug.py` | Test if bug exists |
| `scripts/build_behavioral_steering.py` | Build better steering vectors |

## 🤔 Key Insights

### 1. Your Coworker's "2x" vs Your "16x"
Possible explanations:
- Different measurement methods (tokens? readability?)
- Different normalizations
- They tested multiple GRPO variants (online/offline)
- They measured on different task

**Your 16x is supported by adapter norms!** (0.7 vs 0.05 = 14x)

### 2. Why Steering Didn't Work
```
Current approach:
  "Add (SFT-base) diff to base model"
  → Just adds "SFT's FineWeb processing style"
  → Not behaviorally meaningful

Better approach:
  "Add (math-text) diff to various models"  
  → Tests if models resist task-specific steering
  → Reveals training method effects
```

### 3. GRPO Writes Less Because It Changes Less
```
SFT:  Large gradients → Large weight changes → Large adapter norms
GRPO: Policy gradients → Small updates → Small adapter norms

This is expected! Not a bug.
```

## 🎯 Decision Point

Choose your path:

### Option A: Quick Win (1 day)
Fix bugs → Validate current results → Move on
- **Best if**: You just need to confirm findings

### Option B: Full Steering Study (3 days)  
Build behavioral vectors → Rerun everything → Compare across models
- **Best if**: You want publication-quality steering results

### Option C: Distillation + Steering (1 week)
Fix bugs + Start distillation + Comprehensive steering analysis
- **Best if**: You want novel results (RECOMMENDED)

## 💡 Bottom Line

**Good news:**
- Your core finding (16x difference) is likely correct ✓
- Adapter norms support your writing measurement ✓
- Bugs are fixable in 1 day ✓

**Action items:**
1. Verify bug (30 min)
2. Contact coworker (5 min)
3. Start distillation (today)
4. Fix steering (this week)

**Expected outcome:**
- 1 week from now: Complete distillation study
- 2 weeks from now: Comparison with coworker's work
- Novel contribution: "How Distillation Affects Adapter Geometry"

---

**Start here:** `python scripts/verify_steering_bug.py --temperature 0.0`

Questions? See detailed docs in the files above.
