# Module 8: One-Page Executive Summary

**Date**: November 12, 2026 | **Presenter**: Rohan Khopkar

---

## Research Question
Are GRPO (RL-trained) activation differences as detectable as SFT activation differences when used for steering?

---

## Methods (30 seconds)
- **Adapters**: 3 SFT + 3 GRPO on GSM8K (64 steps, rank-1, alpha=8)
- **Steering**: Add activation differences to base model at varying strengths (α=0,1,2,4,8)
- **Detection**: Measure % of completions containing math content
- **Control**: Greedy decoding (temperature=0) for determinism

---

## Key Findings (2 minutes)

### 1. Write Magnitudes: SFT >> GRPO
```
SFT norm:  0.776 ± 0.052
GRPO norm: 0.047 ± 0.001
Ratio:     16.6x
```
**→ SFT writes dramatically larger than GRPO**

### 2. Detectability: SFT = GRPO
```
Condition     α=0    α=1    α=2    α=4    α=8
Control      60%    60%    60%    60%    60%
GRPO         60%    60%    63%    63%    60%
SFT          60%    53%    53%    63%    53%

Statistical test at α=4: p = 1.0 (no difference)
```
**→ No dose-response, no difference between conditions**

### 3. The Problem: Steering Too Weak
Example outputs nearly identical across all α values:
- α=0: "has a steady stream of customers..."
- α=8: "has a steady stream of customers..."

**→ Greedy decoding ignores weak steering signal**

---

## Interpretation (1 minute)

**Paradox**: SFT 16x larger but 0% more detectable

**Three explanations**:
1. Both below detection threshold (64 steps, rank-1 too weak)
2. Greedy decoding too conservative (need sampling)
3. GRPO writes to "important" dimensions (sparse but focused)

**Key insight**: **Magnitude ≠ Detectability**

---

## Implications (1 minute)

**For Auditing**:
- Standard activation-difference methods may not detect RL fine-tuning at small scales
- Need: longer training, higher rank, or alternative detection methods

**For Interpretability**:
- Why does GRPO write 16x less but achieve similar performance?
- Hypothesis: RL optimizes efficiently, SFT overfits data

**For Method Development**:
- Steering works for large-scale fine-tuning (Minder et al.)
- But may not work for rank-1 adapters at 64 steps
- Need more sensitive detection or larger scale

---

## What We Learned

**Methodological**:
- Fixed 3 bugs (control extraction, hook registration, dataset loading)
- Greedy decoding may mask steering effects
- Small sample size (n=10 prompts) limits power

**Scientific**:
- Valid null result under constrained conditions
- Write size doesn't directly predict functional impact
- Need to separate magnitude from readability (future: norm control)

---

## Next Steps (30 seconds)

**Immediate** (1-3 days):
1. Rerun with sampling (temperature=0.7) instead of greedy
2. Try logit-based detection (measure probability shifts directly)
3. Norm control (equalize SFT/GRPO magnitudes, test readability)

**Long-term**:
- Scale up: 256-512 steps, rank-4/8
- Other tasks: code, instruction-following
- Theory: Why does GRPO write less?

---

## Bottom Line

At 64 steps, rank-1:
- ✅ **Clear magnitude difference** (SFT 16.6x larger)
- ❌ **No detectability difference** (both ~60%, p=1.0)
- ⚠️ **Method needs refinement** (steering too weak for greedy)

**Status**: Honest null result with clear follow-up paths

---

## Files

📊 **Figures**: `analysis_results/module8/figures/`
📄 **Full Report**: `MODULE_8_RESULTS.md`
🎤 **Slides**: `MODULE_8_PRESENTATION.md`
💻 **Code**: `scripts/analyze_fixed_results.py`
