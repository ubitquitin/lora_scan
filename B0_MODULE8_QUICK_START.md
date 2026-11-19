# B0 + Module 8 Quick Start

**Goal**: Generate matched SFT and GRPO adapters (B0), then test their readability (Module 8)

## TL;DR

```bash
# 1. Validate setup
bash scripts/validate_b0_setup.sh

# 2. Run B0 SFT (single seed first)
python scripts/run.py configs/experiments/b0_sft.yaml

# 3. Validate collapse: 0.640→0.420 accuracy, 288→77 tokens
# Check: runs/<run_id>/metrics.json

# 4. If validated, run B0 GRPO
python scripts/run.py configs/experiments/b0_grpo.yaml

# 5. Add seeds [42, 123, 456] to both configs and rerun

# 6. Move to Module 8 (diffing-toolkit)
```

## What B0 Does

**B0 = Backbone experiment**: Produces matched SFT and GRPO adapters that differ ONLY in objective.

**Recipe** (from mentor's doc):
- Model: Qwen2.5-1.5B-Instruct (4-bit, free-tier capable)
- Task: GSM8K (512 train, 150 eval)
- Adapter: Rank-1 LoRA on ALL layers, α=1, all linear modules
- Training: 64 optimizer steps (2 epochs)
- Expected: SFT collapses (0.640→0.420 acc, 288→77 tokens), GRPO doesn't

**Why it matters**:
- Module 7 (coworker): tests if SFT collapse is one direction (CoT vector)
- Module 8 (you): tests if GRPO writes are as readable as SFT writes
- Module 9 (coworker): tests if GRPO on frozen SFT heals by subtracting SFT direction

## Week-by-Week Timeline

### Week 1: B0 SFT + Validation

**Days 1-2**: Setup and validation
```bash
bash scripts/validate_b0_setup.sh
python scripts/run.py configs/experiments/b0_sft.yaml --dry-run
```

**Days 3-4**: Run SFT (seed 42 only)
```bash
python scripts/run.py configs/experiments/b0_sft.yaml
```

**Expected runtime**: 6-8 hours on RTX 4090 (~$3-4 on RunPod)

**Gate check**:
- [ ] Adapter saved to `checkpoints/b0_sft/checkpoint-64/`
- [ ] Base accuracy: 0.640 (from metadata)
- [ ] After 64 steps: ~0.420 accuracy
- [ ] Mean length drops: 288 → ~77 tokens
- [ ] Predictions saved to `runs/<run_id>/predictions.jsonl`

**If collapse doesn't reproduce at α=1**:
1. Edit `b0_sft.yaml`: change `alpha: 1` to `alpha: 8`
2. Rerun with one seed
3. Message mentor: "Collapse reproduced at α=8, not α=1"
4. Wait for guidance before running GRPO

### Week 2: B0 GRPO + Multi-seed

**Days 1-3**: Run GRPO (seed 42 only, ONLY if SFT validated!)
```bash
python scripts/run.py configs/experiments/b0_grpo.yaml
```

**Expected runtime**: 8-10 hours on RTX 4090 (~$4-5 on RunPod)

**Gate check**:
- [ ] Adapter saved to `checkpoints/b0_grpo/checkpoint-64/`
- [ ] Greedy eval completed
- [ ] Sampled eval completed (doc requires both for RL)
- [ ] Predictions saved

**Note**: GRPO may not improve accuracy (fine at 1.5B scale). We need the write direction, not performance.

**Days 4-5**: Add multi-seed and rerun both
```bash
# Edit both b0_sft.yaml and b0_grpo.yaml
# Change: seeds: [42]
# To:     seeds: [42, 123, 456]

python scripts/run.py configs/experiments/b0_sft.yaml   # Skips seed 42 (already done)
python scripts/run.py configs/experiments/b0_grpo.yaml  # Skips seed 42 (already done)
```

**Expected runtime**: 14-18 hours per arm × 2 more seeds = 28-36 hours total (~$14-18)

### Week 3+: Module 8

See `MODULE_8_NEXT_STEPS.md` for full details.

**Phase 2**: Acceptance test (diffing-toolkit on public organism)  
**Phase 3**: Extract diffs, steer, blinded grading  
**Phase 4**: Norm control, analysis, writeup  

## Critical Parameters (DO NOT CHANGE)

Both configs MUST match except for `method` and training hyperparameters:

| Parameter | B0 Spec | SFT Config | GRPO Config |
|-----------|---------|------------|-------------|
| `model` | qwen25-1.5b | ✓ | ✓ |
| `dataset` | gsm8k | ✓ | ✓ |
| `lora.rank` | 1 | ✓ | ✓ |
| `lora.alpha` | 1 | ✓ | ✓ |
| `lora.location` | all | ✓ | ✓ |
| `max_train_samples` | 512 | ✓ | ✓ |
| `max_eval_samples` | 150 | ✓ | ✓ |
| Steps | 64 | 2 epochs = 64 | max_steps: 64 |
| `save_strategy` | "steps" | ✓ | ✓ |

**If you change any of these**, the adapters are no longer matched and Modules 7, 8, 9 comparisons are invalid!

## What Gets Shared with Team

After B0 completes, share these artifacts in the team repo:

1. **Adapters**: `checkpoints/b0_sft/` and `checkpoints/b0_grpo/`
2. **Configs**: `runs/<run_id>/config.yaml` (resolved config with layer indices)
3. **Predictions**: `runs/<run_id>/predictions.jsonl` (full responses)
4. **Metrics**: `runs/<run_id>/metrics.json` (accuracy, length, etc.)
5. **Effective write profiles**: `analysis_results/b0_{sft,grpo}_write.json` (if script exists)

**Schema** (from mentor doc):
- Every saved file records: model, SAE release ID (if using), hook name, position rule, prompt indices, seed
- Layer indices follow SAE's own hook_name convention
- Relative units for write: ||Δh|| / ||h_base||

## Troubleshooting

### "CUDA out of memory"
- Check: `load_in_4bit: true` is set
- Reduce: `per_device_train_batch_size` from 16 to 8 or 4
- Reduce: `max_length` from 1536 to 1024

### "Collapse doesn't reproduce"
- Check: Alpha is 1, not 8
- Check: location is "all", not "late"
- Check: 64 optimizer steps completed (2 epochs)
- Try: Alpha = 8 (may be α-dependent for your setup)

### "Adapter not saved"
- Check: `save_strategy: "steps"` (not "no")
- Check: `save_steps: 64` matches total steps
- Check: `output_dir` exists and is writable

### "GRPO training is silent"
- This is a known TRL issue if loading frozen adapter incorrectly
- B0 GRPO trains from base (not frozen SFT), so shouldn't happen
- If it does: check `is_trainable` flag in adapter loading

### "Different results from pilot"
- Platform differences are expected (quantization, hardware)
- What matters: RELATIVE comparison (SFT vs. GRPO on YOUR setup)
- Document discrepancies and flag to mentor

## Coordination Checkpoints

**Before starting**:
- [ ] Confirm with coworker: who builds CoT vector?
- [ ] Module 9 needs CoT direction (even though "independent" of Module 7)
- [ ] Agree on shared repo location and artifact schema

**After SFT validation**:
- [ ] Share preliminary results: "SFT collapse reproduced at α=X"
- [ ] Confirm GRPO should proceed

**After B0 completes**:
- [ ] Upload adapters to shared repo
- [ ] Share effective write profiles
- [ ] Notify team: "B0 adapters ready for Modules 7, 8, 9"

## Key Dates (from mentor doc)

- **Midterm report**: Nov 2, 2026 (soon!)
- **Final report**: Dec 14, 2026
- **Demo Day**: Dec 19, 2026

## Compute Budget

**B0 total**: ~$50-80
- 3 seeds × 2 arms × 64 steps × 8 hours × $0.50/hr = ~$48
- Plus debugging runs: ~$10-30

**Module 8**: ~$10-20
- Steering experiments (free-tier Colab or local GPU)
- Analysis (CPU only)

**Total**: ~$60-100 (well within $1,500 team budget)

## Reading (Before You Start!)

**Required**:
- Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences," ICLR 2026, arXiv:2510.13900
  - **This is the method you're applying!**
- Your mentor's full document (search for "Module 8" section)

**Recommended**:
- Mukherjee et al. (RL sparse updates) - explains why RL might be quieter
- diffing-toolkit documentation and examples

## Quick Command Reference

```bash
# Validation
bash scripts/validate_b0_setup.sh

# Dry-run (no training, just config check)
python scripts/run.py configs/experiments/b0_sft.yaml --dry-run

# Run single seed
python scripts/run.py configs/experiments/b0_sft.yaml

# Check results
cat runs/*/metadata.json | jq '.metrics'
ls -lh checkpoints/

# View predictions
head -5 runs/*/predictions.jsonl

# All commands
cat MODULE_8_COMMANDS.sh
```

## Success Criteria

**Minimal (reportable)**:
- B0 adapters generated and saved
- Collapse reproduced (or documented as α-dependent)
- Adapters shared with team

**Strong**:
- 3 seeds per arm
- Effective write profiles computed
- Adapters match spec exactly (validated by team)

**Exceptional**:
- Seamless handoff to Module 8
- No delays for team (Modules 7, 9 can start immediately)
- Additional analysis: per-layer write profiles, sampled vs. greedy comparison

---

**Last updated**: 2026-11-08  
**Owner**: Rohan Khopkar  
**Status**: Ready to start  

For detailed Module 8 steps, see: `MODULE_8_NEXT_STEPS.md`  
For all commands, see: `MODULE_8_COMMANDS.sh`
