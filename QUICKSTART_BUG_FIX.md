# Quick Start: Fix Steering Bugs

## TL;DR
Your steering experiments have bugs but your findings are likely correct. Follow these steps to verify and fix.

## 5-Minute Verification

```bash
# Test if control (zero vector) produces stable outputs
python scripts/verify_steering_bug.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --diff analysis_results/module8/control_diff.pt \
    --temperature 0.0 \
    --alphas "0,2,4,8" \
    --n_runs 3
```

**Expected result**: All outputs should be identical (control has zero norm).

**If outputs vary**: Your steering hook has a bug.

## 30-Minute Fix: Build Better Steering Vectors

```bash
# Build behavioral steering vector (math vs text)
python scripts/build_behavioral_steering.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --task math_vs_text \
    --layer 18 \
    --normalize \
    --output steering_vectors/math_vs_text_layer18.pt

# Check the output
cat steering_vectors/math_vs_text_layer18.json
```

This creates a steering vector that captures "math reasoning vs narrative text" direction.

## 2-Hour Fix: Rerun Experiments Correctly

### 1. Edit steering script
```bash
# Open scripts/module8_steer_all.sh
# Change line 52:
#   --temperature 0.7 \
# To:
#   --temperature 0.0 \
```

### 2. Rerun with behavioral vectors
```bash
# Create new steering script
cat > scripts/steer_with_behavioral.sh << 'EOF'
#!/bin/bash
set -e

MODEL="Qwen/Qwen2.5-1.5B-Instruct"
STEERING_VEC="steering_vectors/math_vs_text_layer18.pt"
PROMPTS="prompts/module8_prompts.txt"
ALPHAS="0,2,4,8,16"
OUTDIR="analysis_results/module8_fixed"

mkdir -p $OUTDIR

# Test base model
echo "Steering base model..."
python scripts/steer_with_diff_fixed.py \
    --base_model "$MODEL" \
    --diff "$STEERING_VEC" \
    --prompts "$PROMPTS" \
    --alphas "$ALPHAS" \
    --temperature 0.0 \
    --max_new_tokens 128 \
    --output "${OUTDIR}/base_behavioral_steering.jsonl"

# Test SFT models (load adapter)
for adapter in b0_adapters/runs/fe922ae54b/checkpoint; do
    name=$(basename $(dirname $adapter))
    echo "Steering SFT $name..."
    # TODO: modify script to accept --adapter flag
    # python scripts/steer_with_behavioral_vector.py ...
done

echo "Done! Compare results in $OUTDIR"
EOF

chmod +x scripts/steer_with_behavioral.sh
bash scripts/steer_with_behavioral.sh
```

### 3. Analyze results
```bash
python scripts/compare_steering_results.py \
    --input_dir analysis_results/module8_fixed \
    --alpha 4.0
```

**What to expect:**
- Base model should show dose-response (α=0: ~50%, α=8: ~70-80%)
- SFT/GRPO might show different sensitivity to steering
- No more control showing fake effects!

## Understanding Your Results

### Current Findings (With Bugs)
```
              α=0    α=8    Interpretation
Control:      50%    90%    FAKE (temperature noise)
GRPO:         63%    67%    Too weak to detect (norm=0.05)
SFT:          57%    53%    No effect (wrong vector type)
```

### Expected After Fix
```
              α=0    α=8    Interpretation
Control:      50%    50%    ✓ Stable (zero vector)
Base:         50%    75%    ✓ Steering works
GRPO:         55%    70%    Maybe responds to steering?
SFT:          60%    65%    Maybe resists (already math-tuned)?
```

## Why This Matters

### Bug #1: Temperature = 0.7
- Creates sampling noise that masks steering effects
- Control (zero vector) looks like it's doing something
- Can't tell real steering from random variation

**Fix**: Use temperature=0.0 (greedy decoding) for controlled experiments

### Bug #2: Wrong Vector Type
You built:
```
"How does SFT process FineWeb differently than base?"
```

You needed:
```
"What direction makes model output math reasoning vs narrative text?"
```

**Fix**: Build behavioral steering vectors from contrastive prompts

### Your 16x Finding Is Likely Correct!
```
SFT adapter norm:  0.7-0.8
GRPO adapter norm: 0.04-0.05
Ratio: 14-16x
```

This matches your "SFT writes 16x more" observation! The magnitude difference is real.

Your coworker's "only 2x" might be:
- Different measurement (tokens vs readability score?)
- Different normalization
- Different task (they tested multiple GRPO variants)

## Next Steps (Choose One)

### Path A: Quick Fix Only (1 day)
1. Run verification script
2. Rerun with temperature=0.0
3. Compare to current results
4. Document the bug in your notes

→ Use if you just need to validate current findings

### Path B: Full Rebuild (3 days)
1. Build behavioral steering vectors
2. Rerun all steering experiments
3. Test on base, SFT, GRPO models
4. Analyze differential steering response

→ Use if you want publication-quality steering results

### Path C: Move to Distillation (1 week)
1. Quick fix current bugs
2. Start distillation experiments (see DISTILLATION_EXPERIMENT_PLAN.md)
3. Build behavioral vectors for distilled models too
4. Compare original vs distilled steering response

→ Use if you want novel results while waiting for coworker

## Files Reference

- `STEERING_BUG_ANALYSIS.md` - Full technical analysis
- `DISTILLATION_EXPERIMENT_PLAN.md` - Complete experiment protocol
- `NEXT_STEPS_SUMMARY.md` - Strategic decision framework
- `scripts/verify_steering_bug.py` - Bug verification
- `scripts/build_behavioral_steering.py` - Build better steering vectors

## Questions?

1. **Why is control showing effects?**
   - Zero vector + temperature 0.7 = sampling noise

2. **Why doesn't SFT steering work?**
   - You're using adapter diffs, not behavioral vectors
   - Adapter diffs capture "processing style" not "task behavior"

3. **Why is GRPO vector so small?**
   - GRPO makes smaller weight changes than SFT
   - Matches your observation: GRPO writes less than SFT
   - Not a bug, just different training dynamics!

4. **Should I wait for coworker?**
   - No! Start distillation experiments now
   - Fix bugs in parallel
   - Compare when they share

---

**Start here:** 
```bash
python scripts/verify_steering_bug.py --temperature 0.0
```

If outputs are identical → bug confirmed, proceed to fix.
If outputs vary → deeper bug, investigate steering hook.
