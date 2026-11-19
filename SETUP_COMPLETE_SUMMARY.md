# Setup Complete: B0 Adapters & CoT Steering Vector

This document summarizes what has been prepared for Modules 7, 8, and 9.

---

## ✅ Task 1: B0 SFT Adapters Located and Isolated

### What was found:

Your sweep results contain 156 completed runs. I've identified and copied the relevant B0 adapters.

### Critical Finding: Alpha Mismatch

**B0 spec expects:** α=1 should show collapse (0.640 → 0.420 accuracy, 288 → 77 tokens)

**Your results show:**
```
Alpha | Accuracy | Mean Tokens | Status
------|----------|-------------|--------
  1   |   0.66   |    247      | No collapse (BETTER than base!)
  4   |   0.55   |     99      | Moderate collapse
  8   |   0.53   |     87      | Stronger collapse  
 32   |   0.49   |     85      | Severe collapse
128   |   0.47   |     86      | Severe collapse
```

**Your collapse appears at α ≥ 4, not at α=1 as the doc expects.**

### Adapters Saved:

**Location:** `b0_adapters/`

1. **Alpha=1** (B0 spec, but NO collapse in your results):
   - Path: `b0_adapters/sft_alpha1_seed42/`
   - Files: `adapter_model.safetensors`, `adapter_config.json`, `config.yaml`, `metrics.json`
   - Result: 0.66 accuracy, 247 tokens

2. **Alpha=8** (observed collapse):
   - Path: `b0_adapters/sft_alpha8_seed42/`
   - Files: same as above
   - Result: 0.53 accuracy, 87 tokens

### Action Required:

**You must discuss with your mentor which alpha to use** for Modules 7-9:
- Follow B0 spec (α=1) even though your results don't show collapse?
- Use α=8 where you DO observe collapse?
- Re-run to investigate why α=1 didn't collapse?

This is documented in `B0_REFERENCE.md`.

---

## ✅ Task 2: CoT Steering Vector Notebook Created

### What was built:

A complete Google Colab-ready notebook: **`build_cot_steering_vector.ipynb`**

This notebook:
1. **Builds** contrastive prompt pairs on GSM8K (short vs. step-by-step)
2. **Extracts** activation differences at all decoder layers
3. **Validates** with dose-response curve and random direction control
4. **Saves** steering vectors, validation results, and plots

### How to use:

1. **Upload to Google Colab:**
   ```
   Upload: build_cot_steering_vector.ipynb
   ```

2. **Run all cells** (takes ~20-30 minutes on free-tier GPU)

3. **Check acceptance criteria:**
   - ✅ α=0 reproduces unsteered output exactly
   - ✅ Steering changes response length and CoT rate measurably (>20% change)
   - ✅ Random direction control effect is weaker than steering vector

4. **If validation fails:**
   - Raise to mentor immediately
   - Module 7 depends on having a validated CoT vector

### What it produces:

Saved to Google Drive: `MyDrive/lora_scan_cot_vectors/`
- `cot_steering_vectors.pt` - All layer steering vectors (PyTorch checkpoint)
- `validation_results.json` - Summary statistics
- `dose_response_curves.png` - Visualization
- `steering_vector_norms.png` - Vector magnitudes by layer
- `example_outputs.txt` - Sample generations

---

## ✅ Task 3: GRPO Config Verified

**Config exists:** `configs/experiments/b0_grpo.yaml`

### Specification (matched to your pilot):
- Model: Qwen2.5-1.5B-Instruct
- LoRA: rank=1, **alpha=1**, all 28 layers, q/k/v/o/gate/up/down
- Training: 64 steps, batch=16, LR=5e-5
- GRPO: 4 rollouts, temp=1.0, KL=0, exact-match reward
- **Saves adapter** to `./checkpoints/b0_grpo/checkpoint-64/`

### How to run:

```bash
# In Colab (after repo setup):
!python scripts/run.py configs/experiments/b0_grpo.yaml
```

**Note:** This config uses **alpha=1** to match B0 spec. If you decide to use alpha=8 after discussing with mentor, update line 12 in the config.

---

## Next Steps (Priority Order)

### Immediate (this week):

1. **Upload and run** `build_cot_steering_vector.ipynb` on Google Colab
   - Free-tier GPU, ~30 minutes
   - Gates Module 7

2. **Message your mentor** with these questions:
   - Why didn't α=1 show collapse in your results? (Doc expects it to)
   - Should B0 use α=1 (spec) or α=8 (observed collapse)?
   - Are you building B0 solo or pairing?
   - What's the TRL frozen-adapter workaround for Module 9?

3. **Run B0 GRPO** (once alpha decision is made)
   - Use `b0_grpo.yaml` (update alpha if needed)
   - Produces the matched GRPO adapter for Modules 8 and 9

### Week 2:

4. **Compute per-layer effective write** for B0 SFT adapter
   - Load base + adapter
   - Compute ||ΔWx|| / ||Wx|| per layer
   - Save alongside adapter
   - This is what Module 7 compares against CoT direction

5. **Module 7: Restoration curve**
   - Signed write of SFT adapter vs. CoT vector
   - Add vector at α ∈ {0,2,4,8,12}, measure recovery
   - December deliverable

### Week 3:

6. **Resolve TRL frozen-adapter trap** (Module 9 blocker)
7. **Module 9: GRPO-on-frozen-SFT**

### Week 4 (stretch):

8. **Module 8: Diffing-toolkit** (can be cut if time-constrained)

---

## Files Created/Modified

### New files:
- `b0_adapters/sft_alpha1_seed42/` - B0 SFT adapter (α=1)
- `b0_adapters/sft_alpha8_seed42/` - SFT adapter (α=8, observed collapse)
- `build_cot_steering_vector.ipynb` - Colab notebook for CoT vector
- `B0_REFERENCE.md` - Updated with alpha mismatch finding
- `SETUP_COMPLETE_SUMMARY.md` - This file

### Configs verified:
- `configs/experiments/b0_sft.yaml` - B0 SFT config (reference, adapter already exists)
- `configs/experiments/b0_grpo.yaml` - B0 GRPO config (ready to run)

---

## Critical Open Question

**The α=1 vs. α=8 discrepancy is the most important thing to resolve before proceeding.**

The doc's B0 recipe is based on a pilot that showed collapse at α=1. Your results don't replicate this. Possible explanations:

1. **Different model checkpoint or config** - Even small differences can matter
2. **Evaluation differences** - Different prompting or parsing
3. **Random seed effects** - Though 3 seeds should average out
4. **Actual finding** - Maybe collapse IS alpha-dependent at this scale

Your mentor will know which explanation applies. Don't proceed deep into Modules 7-9 until this is clarified, since the "which adapter represents the collapse" question affects all downstream analysis.

---

## Task Status

- [x] Task #1: Locate B0 SFT adapter
- [x] Task #2: Build CoT steering vector notebook
- [x] Task #3: Verify GRPO config exists
- [ ] Task #4: Compute per-layer effective write (blocked on alpha decision)
- [ ] Task #5: Module 7 experiments (blocked on CoT validation + alpha decision)
- [ ] Task #6: Resolve TRL trap (can start investigating now)
- [ ] Task #7: Module 9 (blocked on Tasks #3, #5, #6)
- [ ] Task #8: Module 8 (blocked on Task #3, stretch goal)
- [ ] Task #9: Message mentor (DO THIS FIRST!)

---

**Ready to proceed with CoT steering vector validation!**

Upload `build_cot_steering_vector.ipynb` to Colab and run it. Results will tell you if the steering approach works and gates Module 7.
