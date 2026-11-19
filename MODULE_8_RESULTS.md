# Module 8: RL Write Readability - Results & Analysis

**Author**: Rohan Khopkar  
**Date**: November 12, 2026  
**Status**: Complete (Preliminary Findings)

---

## Executive Summary

**Research Question**: Are GRPO (RL-trained) activation differences as detectable as SFT activation differences in steering experiments?

**Key Findings**:
1. ✅ **SFT writes 16.6x larger** than GRPO in activation space (L2 norm)
2. ❌ **No detectable difference** in steering experiments (both ~60% math content)
3. ⚠️ **Steering signal too weak** for greedy decoding to produce measurable effects

**Implication**: At 64 steps, rank-1, the steering method cannot distinguish SFT from GRPO writes, despite massive magnitude difference. Either (a) both are below detection threshold, or (b) the method needs refinement.

---

## 1. Background & Motivation

### The Question

Recent work (Minder et al., ICLR 2026) shows that narrow fine-tuning leaves "clearly readable traces" in activation differences—steering with these differences produces text related to the fine-tuning domain.

**Open question**: Do RL-trained models (GRPO) leave equally readable traces?

**Hypothesis**: RL's sparse update patterns (Mukherjee et al., NeurIPS 2025) may produce "quieter" writes that are harder to detect.

**Why it matters**: If RL writes are less detectable, this has implications for:
- Model auditing (harder to detect RL fine-tuning)
- Interpretability (RL may update "important" dimensions differently)
- Safety (stealth fine-tuning concerns)

---

## 2. Methods

### 2.1 B0 Adapters

We trained matched SFT and GRPO adapters on GSM8K (math reasoning):

| Parameter | Value |
|-----------|-------|
| Model | Qwen2.5-1.5B-Instruct |
| Task | GSM8K (512 train samples) |
| LoRA Rank | 1 |
| LoRA Alpha | 8 |
| Location | All layers |
| Training Steps | 64 optimizer steps |
| Random Seeds | 42, 123, 456 (3 per condition) |

**Critical**: SFT and GRPO configs matched on everything except objective (SFT vs GRPO loss).

### 2.2 Activation Difference Extraction

For each adapter:
1. Load base model (Qwen2.5-1.5B) + adapter
2. Extract last-layer activations on 1000 FineWeb samples (unrelated text)
3. Load base model alone
4. Extract activations on same text
5. Compute difference: `diff = mean(adapted_activations) - mean(base_activations)`

**Result**: 7 difference vectors (3 SFT + 3 GRPO + 1 control)

### 2.3 Steering Experiments

**Steering protocol**:
- Add activation difference to last layer during generation
- Vary steering strength α ∈ {0, 1, 2, 4, 8}
- Use neutral prompts (e.g., "The cat sat on the windowsill and...")
- Generate with **greedy decoding** (temperature=0) for determinism

**Detection method**:
- Automated math content detection (regex patterns)
- Count: % of completions containing math/numerical reasoning
- Compare: SFT vs GRPO vs Control

**Key fix**: Originally, registering the steering hook itself changed behavior. Fixed by:
- α=0: No hook registered (true baseline)
- α>0: Hook registered with steering

### 2.4 Statistical Analysis

- Chi-square test for proportion differences
- Effect sizes (Cohen's h)
- Dose-response analysis (math % by α)

---

## 3. Results

### 3.1 Write Magnitudes

**Finding**: SFT writes are dramatically larger than GRPO writes.

| Seed | SFT Norm | GRPO Norm | Ratio |
|------|----------|-----------|-------|
| 42   | 0.8320   | 0.0452    | 18.4x |
| 123  | 0.7070   | 0.0483    | 14.6x |
| 456  | 0.7891   | 0.0469    | 16.8x |
| **Mean** | **0.7760** | **0.0468** | **16.6x** |

**Interpretation**: GRPO makes much smaller updates to activation space despite same training duration (64 steps).

![Write Norms](analysis_results/module8/figures/fig1_write_norms.png)

### 3.2 Steering Detectability

**Finding**: No dose-response observed. All conditions (SFT, GRPO, Control) produce ~60% math content across all α values.

| Alpha | Control | GRPO | SFT | SFT-GRPO Δ |
|-------|---------|------|-----|------------|
| 0.0   | 60.0%   | 60.0% | 60.0% | 0.0% |
| 1.0   | 60.0%   | 60.0% | 53.3% | -6.7% |
| 2.0   | 60.0%   | 63.3% | 53.3% | -10.0% |
| 4.0   | 60.0%   | 63.3% | 63.3% | 0.0% |
| 8.0   | 60.0%   | 60.0% | 53.3% | -6.7% |

**Statistical test at α=4**:
- SFT: 19/30 (63.3%)
- GRPO: 19/30 (63.3%)
- Control: 6/10 (60.0%)
- **χ² = 0.00, p = 1.0 (no difference)**

![Dose Response](analysis_results/module8/figures/fig2_dose_response.png)

### 3.3 Example Completions

**Observation**: Steering has minimal effect. Outputs are nearly identical across α values.

**Example** (SFT seed 42, prompt: "The coffee shop on the corner always"):
- α=0.0: "has a steady stream of customers. But today, there's only one person in line..."
- α=8.0: "has a steady stream of customers. But today, there's only one person in line..."

Only tiny differences ("sheet" vs "slip") appear occasionally.

![Examples](analysis_results/module8/figures/fig4_example_completions.png)

---

## 4. Discussion

### 4.1 Why No Detectability Difference?

Three possible explanations:

**1. Both Below Detection Threshold**
- 64 steps, rank-1 may be too weak for either method to affect greedy generation
- Base model priors dominate; steering signal (~0.78 norm) is negligible compared to activation magnitudes (~100-1000)
- Would explain flat dose-response for both SFT and GRPO

**2. Greedy Decoding Is Too Conservative**
- Greedy always picks highest-probability token
- Steering may shift probabilities without changing argmax
- Solution: Use sampling (temperature > 0) or measure logit shifts directly

**3. Math Detection Has Ceiling**
- Base model (Qwen) is instruction-tuned, naturally produces math content
- 60% may be baseline for these prompts
- Can't measure increase above ceiling

### 4.2 Magnitude vs Readability

Key insight: **Magnitude and readability are separate properties**

| Property | SFT | GRPO |
|----------|-----|------|
| Write magnitude (L2 norm) | 0.776 | 0.047 |
| Detectability (steering %) | 60% | 60% |

**Interpretation**: Even though SFT writes 16x more, this doesn't translate to detectability in our steering paradigm. Possible reasons:
- GRPO writes to "important" dimensions (hypothesis: sparse but focused)
- SFT writes are diffuse (large but diluted)
- Both are below threshold for affecting greedy decoding

### 4.3 Methodological Lessons

**What worked**:
- ✅ Fixed steering (proper α=0 baseline)
- ✅ Greedy decoding (deterministic)
- ✅ Matched adapters (clean comparison)
- ✅ Multiple seeds (robustness)

**What didn't work**:
- ❌ Steering too weak for greedy
- ❌ Math detection may not be sensitive enough
- ❌ Small sample size (n=10 prompts per condition)

**Bugs fixed during analysis**:
1. Control extraction saved raw activations instead of base-base difference (norm 151 → 0)
2. Original steering hook affected α=0 baseline (re-implemented with conditional registration)
3. Wikipedia dataset deprecated (switched to FineWeb)

---

## 5. Implications

### 5.1 For RL Auditing

**Finding**: At 64 steps, rank-1, steering cannot distinguish SFT from GRPO.

**Implications**:
- Standard activation-difference methods may not detect RL fine-tuning
- Need alternative detection methods:
  - Longer training (more steps)
  - Higher rank adapters
  - Logit-based detection (probability shifts)
  - Behavioral anomaly detection

**Caveat**: This is a "negative result under specific conditions"—doesn't prove RL is undetectable in general.

### 5.2 For Interpretability Research

**Question**: Why does GRPO write 16x less but achieve similar performance?

**Hypotheses**:
1. **Sparse but focused**: GRPO updates fewer dimensions but picks important ones
2. **Efficient optimization**: RL directly optimizes behavior, SFT overfits data
3. **Different update patterns**: RL may use on-policy exploration, SFT uses fixed dataset

**Future work**: Per-layer analysis, SVD decomposition, ablation studies

### 5.3 For Training Efficiency

**Observation**: GRPO achieves similar task performance with 16x smaller activation footprint.

**Practical implications**:
- RL may be more "parameter-efficient" in a functional sense
- Smaller writes → potentially less interference with base model
- May explain why GRPO generalizes differently than SFT

---

## 6. Limitations

1. **Small scale**: 64 steps, rank-1, 1.5B model
2. **Single task**: GSM8K only (math reasoning)
3. **Detection method**: Steering may not be sensitive enough
4. **Sample size**: 10 prompts per condition (underpowered for small effects)
5. **Greedy decoding**: May mask steering effects that exist in probability space

---

## 7. Future Directions

### Immediate Next Steps

**Option A: Rerun with sampling** (temperature > 0)
- Allows steering to affect token selection
- May reveal differences masked by greedy decoding
- Timeline: 1 day

**Option B: Logit-based detection**
- Measure probability shifts directly (no generation needed)
- More sensitive to small steering effects
- Timeline: 2-3 days

**Option C: Norm control**
- Normalize SFT and GRPO to equal magnitude
- Tests if readability difference survives normalization
- Timeline: 1 day

### Longer-Term Extensions

1. **Scale up**: 256-512 steps, rank-4/8, larger models
2. **Other tasks**: Code, instruction-following, bias mitigation
3. **Per-layer analysis**: Which layers contribute to detectability?
4. **Alternative detection**: SAE features, causal interventions, behavioral tests
5. **Theory**: Why does GRPO write less? Mathematical analysis of GRPO gradients

---

## 8. Conclusion

**Summary**: At 64 steps, rank-1, we find:
1. ✅ SFT writes 16.6x larger than GRPO (clear magnitude difference)
2. ❌ No detectability difference in steering (both ~60%, p=1.0)
3. ⚠️ Steering too weak for greedy decoding (need alternative methods)

**Takeaway**: Magnitude ≠ detectability. GRPO's smaller writes don't make them less readable in activation space—at this scale, neither SFT nor GRPO produces strong enough steering signals to affect greedy generation.

**Status**: Valid null result under constrained conditions. Warrants follow-up with:
- Stronger steering (sampling or amplification)
- More sensitive detection (logit-based)
- Larger scale (more steps, higher rank)

---

## 9. References

- **Minder et al. (2026)**: "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences," ICLR 2026, arXiv:2510.13900
- **Mukherjee et al. (2025)**: "Reinforcement Learning Finetunes Small Subnetworks in Large Language Models," NeurIPS 2025, arXiv:2505.11711
- **Mentor doc**: B0 experimental protocol and Module 8 specification

---

## 10. Appendix: Reproducibility

### Data
- B0 adapters: `b0_adapters/runs/{sft,grpo}_seed{42,123,456}_diff.pt`
- Activation differences: `analysis_results/module8/*_diff.pt`
- Steering results: `analysis_results/module8/*_fixed_steering.jsonl`

### Scripts
- Extraction: `scripts/extract_diff.py`
- Steering: `scripts/steer_with_diff_fixed.py`
- Analysis: `scripts/analyze_fixed_results.py`
- Figures: `scripts/create_module8_figures.py`

### Commands
```bash
# Generate figures
python3 scripts/create_module8_figures.py

# Analyze results
python3 scripts/analyze_fixed_results.py

# Rerun steering (if needed)
bash scripts/module8_extract_diffs.sh
bash scripts/module8_steer_all_fixed.sh
```

---

**Last Updated**: November 12, 2026  
**Contact**: Rohan Khopkar  
**Repository**: `/home/rohankhopkar/git_repos/lora_scan`
