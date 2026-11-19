# Steering Experiment Bug Analysis

## Summary of Issues Found

### 1. **Temperature = 0.7 Creates Noise**
- Control steering uses a **zero vector** (norm = 0.0000)
- Yet shows "dose-response": 50% → 90% math content
- This is **pure sampling noise** from temperature=0.7, not steering
- **Fix**: Use temperature=0.0 (greedy decoding) for steering validation

### 2. **Vector Magnitude Mismatch**
```
SFT diffs:  norm ~ 0.7-0.8  (16x GRPO's writing, matches your 16x finding!)
GRPO diffs: norm ~ 0.04-0.05 (weak signal)
Control:    norm = 0.0000    (perfect zero)
```

At α=4:
- SFT steering magnitude: 2.8-3.2 (~5-6% of hidden states)
- GRPO steering magnitude: 0.16-0.20 (~0.4% of hidden states)

**GRPO steering is too weak to detect** - needs α=40-80 to match SFT's α=4

### 3. **Wrong Steering Vector Construction**
Current method:
```python
# Extract activations on FineWeb (unrelated text)
base_acts = extract_activations(base_model, fineweb_texts)
sft_acts = extract_activations(sft_model, fineweb_texts)
steering_vec = mean(sft_acts - base_acts)  # "what SFT changed"
```

Then apply to base model:
```python
# Steer base model with SFT diff
generate_with_steering(base_model, steering_vec, alpha)
```

**Problem**: This captures "how SFT processes unrelated text differently" not "how to make base model behave like SFT on the task"

### 4. **Conceptual Mismatch**
Your coworker likely built **task-specific** steering vectors:
```python
# Contrastive prompts on the ACTUAL TASK (math)
short_prompts = ["Solve: 2+2", ...]
cot_prompts = ["Let's solve step-by-step: 2+2", ...]

# Extract activations on base model
short_acts = extract_activations(base_model, short_prompts)
cot_acts = extract_activations(base_model, cot_prompts)
steering_vec = mean(cot_acts - short_acts)  # "direction from short → CoT"

# Then steer base model
generate_with_steering(base_model, steering_vec, alpha)
```

This is fundamentally different from your approach!

## Results Interpretation

### Your Results vs Expected
```
              α=0    α=8    Change
Control:      50%    90%    +40% (FAKE - just temperature noise)
GRPO:         63%    67%    +4%  (too weak to detect)  
SFT:          57%    53%    -4%  (no effect - wrong vector type)
```

### Why SFT Shows No Effect Despite Large Magnitude
The SFT diff vector (norm ~0.7-0.8) captures:
- "How SFT processes FineWeb text differently than base"
- This includes: writing style, verbosity, formatting
- But NOT: task-specific reasoning patterns

When you steer base model with this vector, you're adding "SFT's FineWeb processing style" to base's generations, which may not affect math content detection.

## Recommendations

### Immediate: Debug Current Approach
1. **Rerun with temperature=0.0**
   ```bash
   # Edit scripts/module8_steer_all.sh
   --temperature 0.0 \  # was 0.7
   ```
   This will show if steering actually works (control should stay flat)

2. **Test with larger alphas for GRPO**
   ```bash
   ALPHAS="0,10,20,40,80"  # was "0,1,2,4,8"
   ```
   GRPO vectors are 14x weaker, need proportionally larger alphas

3. **Check if steering hook is actually applied**
   Add debug prints in steer_with_diff_fixed.py:
   ```python
   def __call__(self, module, input, output):
       print(f"Hook called! Alpha={self.alpha}, vec_norm={torch.norm(self.steering_vector)}")
       # ... rest of hook
   ```

### Alternative: Build Task-Specific Steering Vectors

Instead of adapter diffs, build behavioral steering vectors:

```python
# 1. Create contrastive prompts
math_prompts = [
    "Solve step-by-step: If Alice has 5 apples...",
    "Calculate: 15% of 200 = ",
    # ... more math prompts
]

text_prompts = [
    "Write a story about apples",
    "Describe your favorite fruit",
    # ... more text prompts  
]

# 2. Extract from BASE model only
base_math_acts = extract_activations(base_model, math_prompts)
base_text_acts = extract_activations(base_model, text_prompts)
math_steering_vec = mean(base_math_acts - base_text_acts)

# 3. Steer base model
generate_with_steering(base_model, math_steering_vec, alpha)
# Should increase math content

# 4. NOW steer adapted models
generate_with_steering(sft_model, math_steering_vec, alpha)
generate_with_steering(grpo_model, math_steering_vec, alpha)
# Compare: does SFT resist steering? Does GRPO respond differently?
```

This tests: **"Do adapted models respond differently to the same behavioral steering?"**

## Comparison to Coworker's Approach

Your coworker likely:
1. Built **behavioral** steering vectors (math vs text) on base model
2. Applied them to **all models** (base, SFT, GRPO, other variants)
3. Measured **differential response**: which models resist/respond to steering?
4. Found: steering affects outputs measurably (unlike your results)

Your difference:
- You built **adapter diff** vectors (SFT-base, GRPO-base)
- Applied to base model only
- These vectors don't encode the behavior you want to steer toward

## Next Steps for Distillation Study

Before running distillation experiments:

### Option A: Fix Current Steering (Recommended)
1. Set temperature=0.0
2. Build task-specific steering vectors (math vs text)
3. Apply to base, SFT, GRPO, and distilled models
4. Compare responses across all model variants

### Option B: Skip Steering, Focus on Distillation
1. Train distilled versions of your SFT/GRPO models
2. Measure adapter norms and writing behavior
3. Compare: Does distillation preserve the 16x writing difference?
4. Return to steering later with coworker's vectors

### Option C: Wait for Coworker's Artifacts
1. Get coworker's steering vectors
2. Replicate their results on your models first
3. Then extend to distillation

## Key Insights

1. **Vector magnitude matters**: SFT ~14x larger than GRPO (matches 16x writing finding!)
2. **Vector type matters**: Adapter diffs ≠ behavioral steering vectors
3. **Temperature hides bugs**: 0.7 makes control look like it works
4. **Your results are self-consistent**: Large SFT diffs, small GRPO diffs, but wrong vector type for steering

## Questions to Resolve

1. What steering vectors did your coworker use? (behavioral or adapter diffs?)
2. What was their temperature setting?
3. Did they normalize vectors before steering?
4. Which layer did they steer? (you're using last layer, might need middle layers)

---

**Bottom line**: Your implementation is technically correct, but you're steering with the wrong vectors for the behavioral test you want to run. The control "showing steering" is sampling noise from temperature=0.7, masking that real steering isn't working as expected.
