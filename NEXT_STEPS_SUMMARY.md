# Next Steps Summary

## What I Found

### 1. Steering Bug Identified ✓
Your steering experiments have **temperature=0.7** which creates sampling noise that masks whether steering actually works.

**Evidence:**
- Control diff has **norm = 0.0000** (perfect zero vector)
- Yet shows "dose-response": 50% → 90% math content as α increases
- This is pure sampling noise, not steering

**Fix:** Set temperature=0.0 (greedy decoding)

### 2. Vector Magnitudes Reveal Story ✓
```
SFT adapters:  norm ~ 0.7-0.8  (matches your "16x more writing" finding!)
GRPO adapters: norm ~ 0.04-0.05 (14-16x smaller than SFT)
Control:       norm = 0.0000    (perfect zero as expected)
```

Your coworker found "only 2x" difference → suggests they used different measurement or normalization.

### 3. Wrong Steering Vector Type ⚠️
Current approach:
```python
# You extract: "How does SFT process FineWeb differently than base?"
sft_acts = extract_activations(sft_model, fineweb_text)
base_acts = extract_activations(base_model, fineweb_text)
steering_vec = sft_acts - base_acts

# Then steer base model
generate(base_model + α * steering_vec)
```

**Problem**: This captures adapter's effect on **unrelated text**, not task-specific behavior (math reasoning).

Your coworker likely used **behavioral steering**:
```python
# Build on base model: "direction from text → math"
text_acts = extract_activations(base_model, text_prompts)
math_acts = extract_activations(base_model, math_prompts)
steering_vec = math_acts - text_acts

# Then test on all models
for model in [base, sft, grpo]:
    generate(model + α * steering_vec)
    # Does steering work differently on adapted models?
```

## Recommended Path Forward

### Phase 0: Verify Bug (30 minutes)
```bash
# Test with greedy decoding
python scripts/verify_steering_bug.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --diff analysis_results/module8/control_diff.pt \
    --temperature 0.0 \
    --alphas "0,2,4,8" \
    --n_runs 3

# Expected: All outputs identical (no steering with zero vector)
```

If this shows variation → deeper bug in steering hook implementation.

### Phase 1: Fix Current Experiments (1 day)

#### Option A: Rerun with Behavioral Steering (Recommended)
1. Build task-specific steering vectors:
   ```bash
   python scripts/build_behavioral_steering.py \
       --model Qwen/Qwen2.5-1.5B-Instruct \
       --task math_vs_text \
       --output steering_vectors/math_vs_text_layer18.pt
   ```

2. Apply to all models (base, SFT, GRPO):
   ```bash
   bash scripts/steer_all_models_behavioral.sh
   # Uses temperature=0.0
   # Tests if adapted models resist/respond to steering differently
   ```

3. Analyze:
   - Does steering work on base model? (should increase math content)
   - Does SFT resist steering? (already optimized for math)
   - Does GRPO respond more? (less rigid adaptation)

#### Option B: Debug Current Approach
1. Just fix temperature:
   ```bash
   # Edit scripts/module8_steer_all.sh
   # Change: --temperature 0.7
   # To:     --temperature 0.0
   bash scripts/module8_steer_all.sh
   ```

2. Test GRPO with larger alphas (vectors are 14x weaker):
   ```bash
   ALPHAS="0,10,20,40,80" bash scripts/module8_steer_grpo.sh
   ```

### Phase 2: Start Distillation Study (3-7 days)

**See: `DISTILLATION_EXPERIMENT_PLAN.md`**

Key steps:
1. Train distilled models (0.5B student from 1.5B teachers)
   - Distill-SFT-seed42
   - Distill-SFT-seed123
   - Distill-GRPO-seed42
   - Distill-GRPO-seed123

2. Measure adapter norms:
   - Does distillation preserve 16x magnitude difference?
   - Or compress/amplify it?

3. Test steering on distilled models:
   - Build behavioral vectors on 0.5B base
   - Apply to distilled models
   - Compare steering response

**Why this is efficient:**
- Doesn't require coworker's adapters
- Novel research direction (distillation + adapter geometry)
- Tests your hypothesis about distillation effects
- Complementary to coworker's work (different model sizes)

### Phase 3: Compare with Coworker (When Ready)

Once coworker shares:
1. Replicate their steering experiments on your models
2. Compare your distilled models to their original variants
3. Identify where results differ:
   - Measurement method?
   - Normalization?
   - Model architecture?
   - Training hyperparameters?

## Decision Point: What to Do First?

### Option 1: Quick Fix + Distillation (Recommended)
**Timeline: 1 week**
```
Day 1: Fix steering bug (temperature=0)
       Start training distilled models
       
Day 2-3: Distillation training continues
         Build behavioral steering vectors
         
Day 4: Extract distilled adapter diffs
       Measure norms and writing behavior
       
Day 5: Run steering on distilled models
       
Day 6-7: Analysis and write-up
```

**Pros:**
- Keeps momentum
- Novel contribution (distillation study)
- Doesn't wait for coworker
- Fixes bugs in current work

**Cons:**
- Might duplicate coworker's effort
- Distillation might not show interesting effects

### Option 2: Wait + Replicate
**Timeline: 1-2 weeks (depends on coworker)**
```
Week 1: Wait for coworker's adapters
        Fix steering bugs
        Explore their methods
        
Week 2: Replicate on your setup
        Identify differences
        Design follow-up experiments
```

**Pros:**
- Ensures no duplication
- Direct comparison possible
- Learn from their methods

**Cons:**
- Blocked on coworker
- Lost time if they're slow to share
- Might just confirm their results

### Option 3: Parallel Track
**Timeline: 2 weeks**
```
Week 1: Fix steering + start distillation
        Reach out to coworker for details
        
Week 2: If coworker shares: compare and adjust
        If not: continue distillation path
```

**Pros:**
- Best of both worlds
- Hedges against coworker delays
- Maximum progress

**Cons:**
- Most work
- Risk of some duplication

## My Recommendation

**Do Option 3 (Parallel Track)**, but prioritize:

### This Week:
1. **TODAY**: 
   - Run `verify_steering_bug.py` (30 min)
   - Email coworker: "What steering vectors did you use? Behavioral or adapter diffs? Can you share?"
   - Start training first 2 distilled models (SFT-seed42, GRPO-seed42)

2. **Tomorrow**:
   - Build behavioral steering vectors
   - Fix temperature in current experiments
   - Start training second pair (SFT-seed123, GRPO-seed123)

3. **Rest of week**:
   - Run steering experiments on distilled models
   - Analyze adapter norms
   - Prepare comparison framework

### Rationale:
- **If coworker responds quickly**: You can pivot to their methods, distilled models become additional data points
- **If coworker is slow**: You have complete distillation study ready
- **Either way**: You learn whether distillation affects adapter geometry (novel!)

## Key Questions to Ask Coworker

1. **Steering vectors**: 
   - "Did you use adapter diffs (SFT-base) or behavioral contrasts (math-text)?"
   - "Which layer? Temperature setting?"

2. **Measurements**:
   - "How did you measure 'writes 2x more'? Token count, readability score, subjective?"
   - "Did you normalize adapter vectors before comparing?"

3. **Methods**:
   - "Can you share your config files for online GRPO, offline GRPO, and the 2 SFT variants?"
   - "What were the key hyperparameter differences?"

4. **Neuron analysis**:
   - "Which tool did you use for neuron-level analysis?"
   - "How many neurons showed different patterns between SFT and GRPO?"

## Files Created for You

1. **`STEERING_BUG_ANALYSIS.md`**: Full technical analysis of bugs found
2. **`DISTILLATION_EXPERIMENT_PLAN.md`**: Complete 7-day experimental protocol
3. **`scripts/verify_steering_bug.py`**: Quick test script (run this first!)
4. **This file**: Executive summary and decision framework

## Bottom Line

**You have two bugs:**
1. Temperature=0.7 creates noise (easy fix)
2. Using adapter diffs instead of behavioral steering vectors (conceptual fix)

**Your 16x finding is likely correct** (matches vector norms), but measurement method differs from coworker's.

**Best path forward:** Start distillation experiments NOW while waiting for coworker's details. This keeps you productive and creates novel results regardless of what coworker did.

**Expected time to results:**
- Bug fix verification: 30 min
- Fixed steering experiments: 1 day  
- Distillation study: 1 week
- Full comparison with coworker: 2-3 weeks

---

**Start here:** 
```bash
# Verify the bug
python scripts/verify_steering_bug.py --temperature 0.0

# If confirmed, fix and rerun
# Then start distillation training while you wait for coworker
```
