# B0 Reference Adapters

B0 is the baseline paired adapters used for Modules 7, 8, 9.

## Specification

**Model:** Qwen2.5-1.5B-Instruct  
**Dataset:** GSM8K (first 512 train, first 150 eval, no shuffling)  
**LoRA:** rank=1, alpha=1, all 28 layers, q/k/v/o/gate/up/down  
**Quantization:** NF4 4-bit  
**Seed:** 42  

### B0 SFT Arm

**Method:** SFT (masked causal LM on gold CoT + boxed answer)  
**Training:** 2 epochs = 64 optimizer steps, batch=16, LR=1e-4  

**CRITICAL FINDING: Alpha mismatch**
- B0 spec expects collapse at α=1 (0.640 → 0.420 accuracy)
- Your results show α=1 gives 0.66 accuracy, 247 tokens (NO collapse!)
- Collapse appears at higher alphas:
  - α=1: 0.66 acc, 247 tokens (baseline)
  - α=4: 0.55 acc, 99 tokens (moderate)
  - α=8: 0.53 acc, 87 tokens (stronger)
  - α=32: 0.49 acc, 85 tokens (severe)

**Saved adapters:**
- **Alpha=1** (B0 spec): `b0_adapters/sft_alpha1_seed42/`
- **Alpha=8** (observed collapse): `b0_adapters/sft_alpha8_seed42/`

**Action needed:** Discuss with mentor which alpha to use for Modules 7-9. The doc's pilot used α=1 and saw collapse, but your replication doesn't collapse at α=1.  

### B0 GRPO Arm

**Method:** GRPO (exact-match reward, KL=0)  
**Training:** 64 steps, batch=16, LR=5e-5, 4 rollouts, temp=1.0  
**Config:** `b0_grpo.yaml`  
**Status:** TO RUN  
**Expected:** Adapter write for comparison in Modules 8, 9 (may not show accuracy gain at 2B scale)  

## Usage

- **Module 7:** B0 SFT adapter signed write vs. CoT steering vector
- **Module 8:** Diffing-toolkit on B0 SFT vs. GRPO (readability comparison)
- **Module 9:** GRPO trained on frozen B0 SFT adapter (healing direction analysis)

## Notes

- B0 adapters differ ONLY in training objective — all other hyperparameters matched
- Per-layer effective write should be computed and saved alongside each adapter
- Three seeds recommended per arm (starting with seed=42 for validation)
