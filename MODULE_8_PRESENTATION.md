# Module 8: RL Write Readability - Presentation Outline

**Presenter**: Rohan Khopkar  
**Date**: November 13, 2026  
**Duration**: 10-15 minutes

---

## Slide 1: Title

**Module 8: Are RL Writes as Readable as SFT Writes?**

Testing activation-difference detectability in GRPO vs SFT adapters

Rohan Khopkar  
November 2026

---

## Slide 2: Research Question

**Background**:
- Recent work shows fine-tuning leaves "readable traces" in activation space
- Steering with activation differences produces domain-related text
- **Open question**: Does this work for RL-trained models (GRPO)?

**Hypothesis**:
- RL's sparse updates → quieter writes → harder to detect

**Why it matters**:
- Model auditing (detecting fine-tuning)
- Interpretability (understanding RL updates)
- Safety (stealth fine-tuning concerns)

---

## Slide 3: Experimental Design

**B0 Adapters** (Matched SFT & GRPO):
- Model: Qwen2.5-1.5B-Instruct
- Task: GSM8K (math reasoning)
- Config: Rank-1 LoRA, alpha=8, 64 steps
- Seeds: 42, 123, 456 (3 per condition)

**Method**:
1. Extract activation differences (adapted - base)
2. Steer base model with differences at varying strengths (α)
3. Measure: % of completions containing math content
4. Compare: SFT vs GRPO vs Control

---

## Slide 4: Result 1 - Write Magnitudes

**Finding**: SFT writes 16.6x larger than GRPO

[**Show Figure 1**: Write Norms Bar Chart]

| Condition | Mean Norm | Std |
|-----------|-----------|-----|
| SFT       | 0.776     | 0.052 |
| GRPO      | 0.047     | 0.001 |
| **Ratio** | **16.6x** | - |

**Interpretation**: GRPO makes much smaller updates despite same training duration

---

## Slide 5: Result 2 - Detectability

**Finding**: No difference in steering experiments

[**Show Figure 2**: Dose-Response Curves]

**At α=4** (strongest steering):
- SFT: 63.3% math content
- GRPO: 63.3% math content
- Control: 60.0% math content
- **p = 1.0** (no difference)

**Unexpected**: All conditions flat at ~60% across all α values

---

## Slide 6: What Went Wrong?

**Problem**: No dose-response observed

**Expected**:
- Math content increases with steering strength α
- SFT > GRPO (if RL writes are quieter)

**Observed**:
- Everything flat at ~60%
- SFT ≈ GRPO ≈ Control

**Diagnosis**: Steering signal too weak for greedy decoding
- Base model priors dominate
- Steering (~0.78 norm) negligible vs activations (~100-1000)

---

## Slide 7: Example - Why Steering Failed

**Prompt**: "The coffee shop on the corner always"

**SFT Seed 42** across all α values:
- α=0: "has a steady stream of customers. But today, there's only one person in line..."
- α=1: "has a steady stream of customers. But today, there's only one person in line..."
- α=2: "has a steady stream of customers. But today, there's only one person in line..."
- α=4: "has a steady stream of customers. But today, there's only one person in line..."
- α=8: "has a steady stream of customers. But today, there's only one person in line..."

**Nearly identical!** Only tiny word changes ("sheet" vs "slip")

---

## Slide 8: Methodological Journey

**Bugs Fixed**:
1. ❌ Control extraction saved raw activations → ✅ Fixed to base-base difference
2. ❌ Steering hook affected α=0 baseline → ✅ Fixed with conditional registration
3. ❌ Wikipedia dataset deprecated → ✅ Switched to FineWeb

**Improvements Made**:
- Fixed steering (proper baseline)
- Greedy decoding (deterministic)
- Neutral prompts (avoid math bias)
- Multiple seeds (robustness)

**Lesson**: Even with careful methods, signal may be below detection threshold

---

## Slide 9: Interpretation

**Three Possible Explanations**:

1. **Both Below Threshold**
   - 64 steps, rank-1 too weak
   - Neither SFT nor GRPO strong enough to affect greedy decoding

2. **Greedy Is Too Conservative**
   - Steering shifts probabilities without changing argmax
   - Need sampling (temperature > 0) to see effects

3. **Method Not Sensitive Enough**
   - Should measure logit shifts directly
   - Generation-based detection may miss subtle effects

---

## Slide 10: Key Insight - Magnitude ≠ Detectability

**Paradox**:
- SFT writes **16.6x larger** (clear difference)
- But **0% more detectable** (no difference)

**Possible explanations**:
1. **GRPO writes to important dimensions** (sparse but focused)
2. **SFT writes are diffuse** (large but diluted)
3. **Both below threshold** for affecting greedy generation

**Implication**: Write size doesn't directly map to functional impact

---

## Slide 11: Implications for RL Auditing

**Finding**: Steering cannot distinguish SFT from GRPO at this scale

**For auditing**:
- ❌ Standard activation-difference methods may not detect RL fine-tuning
- ✅ Need alternative approaches:
  - Longer training (more steps)
  - Higher rank adapters
  - Logit-based detection
  - Behavioral anomaly detection

**Caveat**: This is a negative result under specific conditions (64 steps, rank-1, greedy decoding)

---

## Slide 12: Implications for Interpretability

**Why does GRPO write 16x less but achieve similar performance?**

**Hypotheses**:
1. **Efficient optimization**: RL directly optimizes behavior, SFT overfits data
2. **Sparse but focused**: GRPO updates fewer dimensions, picks important ones
3. **Different update patterns**: On-policy exploration vs fixed dataset

**Future work**: Per-layer analysis, SVD decomposition, ablation studies

---

## Slide 13: Future Directions

**Immediate** (1-3 days):
- ✅ Rerun with sampling (temperature > 0)
- ✅ Logit-based detection (measure probability shifts)
- ✅ Norm control (equalize magnitudes)

**Long-term**:
- Scale up: 256-512 steps, rank-4/8, larger models
- Other tasks: code, instruction-following
- Alternative detection: SAE features, causal interventions
- Theory: Mathematical analysis of GRPO gradients

---

## Slide 14: Conclusion

**Summary**:
1. ✅ **Magnitude difference**: SFT 16.6x larger (clear finding)
2. ❌ **No detectability difference**: Both ~60%, p=1.0 (null result)
3. ⚠️ **Method limitation**: Steering too weak for greedy decoding

**Key Takeaway**:
- **Magnitude ≠ Detectability**
- At 64 steps, rank-1, steering method cannot distinguish SFT from GRPO
- Need alternative detection methods or larger scale

**Status**: Valid null result under constrained conditions

---

## Slide 15: Questions & Discussion

**Open for discussion**:

1. Should we rerun with sampling instead of greedy?
2. Is logit-based detection the right next step?
3. What scale (steps, rank) would be needed for detection?
4. Are there other ways to measure "readability"?

**Thank you!**

---

## Presentation Tips

**For Each Slide**:
- Spend 45-60 seconds per slide
- Use figures to illustrate key points
- Pause after surprising results (Slide 5-6)
- Be honest about limitations
- Emphasize what we learned from bugs/failures

**Key Messages to Hit**:
1. Careful experimental design (matched adapters)
2. Surprising null result (despite magnitude difference)
3. Methodological lessons (bugs we fixed)
4. Multiple interpretations (honest about uncertainty)
5. Clear next steps (actionable follow-up)

**Anticipated Questions**:
- Q: "Why greedy decoding?" → A: Determinism, but may need sampling
- Q: "Is 64 steps enough?" → A: Probably not, but it's the B0 spec
- Q: "What about other tasks?" → A: Good follow-up, GSM8K only here
- Q: "Can you fix it?" → A: Yes, multiple paths forward (sampling, logits, scale)

---

## Files for Presentation

**Figures** (in `analysis_results/module8/figures/`):
- `fig1_write_norms.png` - Bar chart of SFT vs GRPO norms
- `fig2_dose_response.png` - Line plot showing flat trends
- `fig3_statistical_comparison.png` - Table of results by alpha
- `fig4_example_completions.png` - Side-by-side text examples

**Documents**:
- `MODULE_8_RESULTS.md` - Full technical report
- `MODULE_8_PRESENTATION.md` - This presentation outline
- `scripts/analyze_fixed_results.py` - Reproducible analysis

**Data**:
- `analysis_results/module8/*_fixed_steering.jsonl` - Raw results
- `b0_adapters/runs/` - Original adapters
