# Module 8: RL Write Readability - Next Steps

**Owner**: Rohan Khopkar  
**Timeline**: Weeks 1-8 (through December)  
**Compute**: Free tier to ~$20  
**Dependencies**: B0 adapters (SFT + GRPO arms)

## Overview

Module 8 tests whether RL-trained adapters leave readable traces compared to SFT-trained ones. This is an auditing question: if RL writes are quieter than SFT writes in activation space, that matters for model inspection tools.

**Core Question**: Do GRPO writes leave readable traces in activation differences, and are they as detectable as SFT writes?

**Null Hypothesis**: The two are equally readable, or neither is readable at 64 steps of rank 1.

---

## Phase 0: Verify B0 Setup (Week 1, Days 1-2)

### Status Check
- [ ] Confirm no saved adapters exist from previous sweeps (they used `save_strategy: "no"`)
- [ ] Review existing B0 configs match mentor's recipe
- [ ] Identify any discrepancies

### Action Items

**1. Verify B0 SFT config** (`configs/experiments/b0_sft.yaml`)
```bash
# Check key parameters:
# - rank: 1, alpha: 1 (NOT 8!)
# - location: all
# - max_train_samples: 512
# - max_eval_samples: 150
# - max_steps: 64 (via 2 epochs)
# - save_strategy: "steps", save_steps: 64
python scripts/run.py configs/experiments/b0_sft.yaml --dry-run
```

**Expected gate**: Reproduce collapse at α=1
- Base: 0.640 accuracy, 288 mean tokens
- After 64 steps: 0.420 accuracy, 77 mean tokens

**CRITICAL**: If collapse requires α=8 instead of α=1, this is a discrepancy with the pilot. Flag to mentor before proceeding.

**2. Verify B0 GRPO config** (`configs/experiments/b0_grpo.yaml`)
```bash
# Must match SFT exactly except for objective
# - Same model, data, alpha, location, steps
python scripts/run.py configs/experiments/b0_grpo.yaml --dry-run
```

**3. Coordination checkpoint**
- [ ] Confirm with coworker: who is building CoT steering vector for Module 7/9?
- [ ] Clarify: Module 9 needs the CoT direction even though it's "independent"
- [ ] Establish shared artifact schema: model, SAE release ID, hook name, position rule, prompt indices, seed

---

## Phase 1: Run B0 Experiments (Week 1-2)

### 1.1 Run B0 SFT Arm (Week 1, Days 3-4)

```bash
# Single seed first for validation
python scripts/run.py configs/experiments/b0_sft.yaml

# After validation, add seeds 123 and 456 to config and rerun
# Edit b0_sft.yaml: seeds: [42, 123, 456]
```

**Validation checklist**:
- [ ] Adapter saved to `./checkpoints/b0_sft/checkpoint-64/`
- [ ] Accuracy drops from 0.640 to ~0.420
- [ ] Mean response length drops from 288 to ~77 tokens
- [ ] Greedy eval completed on 150 held-out samples
- [ ] `predictions.jsonl` contains full responses

**If collapse doesn't reproduce at α=1**:
1. Try α=8 with one seed
2. Document which alpha produces collapse
3. Message mentor: "B0 SFT collapse reproduced at α=X, not α=1 per pilot"
4. Wait for guidance before running GRPO arm

### 1.2 Run B0 GRPO Arm (Week 2, Days 1-3)

**Only after SFT validation passes!**

```bash
# Single seed first
python scripts/run.py configs/experiments/b0_grpo.yaml

# After validation, add seeds to match SFT
# Edit b0_grpo.yaml: seeds: [42, 123, 456]
```

**Validation checklist**:
- [ ] Adapter saved to `./checkpoints/b0_grpo/checkpoint-64/`
- [ ] Greedy AND sampled eval both completed (doc requires both for RL)
- [ ] GRPO may not improve accuracy (this is fine - we need the write direction)
- [ ] `predictions.jsonl` contains full responses

**Note**: Doc says "2B is below the scale where rank-1 RL shows accuracy gains." The goal is the write profile, not performance improvement.

### 1.3 Compute Effective Write Profiles (Week 2, Day 4)

From mentor doc: "I will land my effective-write analysis script in the rank-1 repository before you start, so day one there is 'run'."

**If script exists**:
```bash
# Run on both adapters
python scripts/compute_effective_write.py \
  --adapter ./checkpoints/b0_sft/checkpoint-64/ \
  --model qwen25-1.5b \
  --output analysis_results/b0_sft_write.json

python scripts/compute_effective_write.py \
  --adapter ./checkpoints/b0_grpo/checkpoint-64/ \
  --model qwen25-1.5b \
  --output analysis_results/b0_grpo_write.json
```

**If script doesn't exist yet**:
- Ping mentor: "Waiting on effective-write script per doc"
- Can proceed with Module 8 acceptance test (Phase 2) in parallel

**Output for each adapter**:
- Per-layer effective write: mean of (adapted - base) activation at decoder-block output
- Per-module ||ΔW·x|| / ||W·x|| in relative units
- Computed on held-out GSM8K tokens

**Share with team**: Effective write profiles go to shared repo for Module 7 and Module 9 to read.

---

## Phase 2: Module 8 Acceptance Test (Week 2-3, can run in parallel with B0)

### 2.1 Setup diffing-toolkit (Week 2, Day 5)

```bash
# Clone and install
git clone https://github.com/science-of-finetuning/diffing-toolkit
cd diffing-toolkit
pip install -e .

# Read the paper first
# Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces 
# in Activation Differences," ICLR 2026, arXiv:2510.13900
```

**Key concepts**:
- Activation difference = mean(adapted) - mean(base) on unrelated text
- Steering with this difference should produce text about the fine-tuning domain
- This validates the method before applying to B0 adapters

### 2.2 Run Acceptance Test (Week 3, Days 1-2)

From mentor doc:
> "Run the diffing-toolkit on one of the authors' public small organisms. Acceptance test: steering with the activation difference yields text about the organism's known domain."

**Steps**:
1. Download one of the authors' public fine-tuned models (check diffing-toolkit repo for links)
2. Extract activation difference on unrelated text (e.g., Wikipedia)
3. Steer base model with this difference
4. Manually inspect: does steered output relate to the fine-tuning domain?

**Acceptance criteria**:
- [ ] α=0 (no steering) reproduces unsteered output exactly
- [ ] α>0 steering shifts outputs toward the fine-tuning domain
- [ ] Can articulate what "readable trace" means operationally

**If acceptance test fails**:
- Debug toolkit setup before moving to B0
- Possible issues: wrong hook points, incorrect pooling, model mismatch
- Document and raise to mentor

---

## Phase 3: B0 Adapter Comparison (Week 3-5)

### 3.1 Extract Activation Differences (Week 3, Days 3-4)

**For SFT adapter**:
```bash
# Extract mean activation differences
# On unrelated text (e.g., Wikipedia, TinyStories)
python extract_diff.py \
  --base_model qwen25-1.5b \
  --adapter ./checkpoints/b0_sft/checkpoint-64/ \
  --text_source wikipedia \
  --n_samples 1000 \
  --output analysis_results/b0_sft_diff.pt
```

**For GRPO adapter**:
```bash
python extract_diff.py \
  --base_model qwen25-1.5b \
  --adapter ./checkpoints/b0_grpo/checkpoint-64/ \
  --text_source wikipedia \
  --n_samples 1000 \
  --output analysis_results/b0_grpo_diff.pt
```

**Control: No-adapter baseline**:
```bash
# Base model vs. itself (should be ~zero)
python extract_diff.py \
  --base_model qwen25-1.5b \
  --adapter none \
  --text_source wikipedia \
  --n_samples 1000 \
  --output analysis_results/no_adapter_diff.pt
```

**Key parameters** (from mentor doc):
- Hook point: decoder-block output (residual stream after each layer)
- Pooling: Content-token mean (BOS excluded) OR last token (mentor will decide from Module 2)
- Text: Must be unrelated to GSM8K (no math problems)

### 3.2 Steering Experiments (Week 4, Days 1-3)

**Steer with SFT difference**:
```bash
python steer_with_diff.py \
  --base_model qwen25-1.5b \
  --diff analysis_results/b0_sft_diff.pt \
  --prompts prompts/unrelated_prompts.txt \
  --alphas 0,1,2,4,8 \
  --output analysis_results/b0_sft_steering.jsonl
```

**Steer with GRPO difference**:
```bash
python steer_with_diff.py \
  --base_model qwen25-1.5b \
  --diff analysis_results/b0_grpo_diff.pt \
  --prompts prompts/unrelated_prompts.txt \
  --alphas 0,1,2,4,8 \
  --output analysis_results/b0_grpo_steering.jsonl
```

**Steer with no-adapter difference (control)**:
```bash
python steer_with_diff.py \
  --base_model qwen25-1.5b \
  --diff analysis_results/no_adapter_diff.pt \
  --prompts prompts/unrelated_prompts.txt \
  --alphas 0,1,2,4,8 \
  --output analysis_results/no_adapter_steering.jsonl
```

**Validation**:
- [ ] α=0 reproduces unsteered output exactly for all conditions
- [ ] No-adapter control shows no systematic shift
- [ ] Collect ~50 prompts × 5 alphas × 3 conditions = 750 completions

### 3.3 Blinded Grading (Week 4-5, Days 4-7)

**CRITICAL** (from mentor doc):
> "Careful blinded evaluation matters more here than heavy engineering."

**Grading procedure**:
1. **Prepare grading set**:
   - 30 SFT-steered completions (α=4, random sample)
   - 30 GRPO-steered completions (α=4, matched prompts)
   - 30 no-adapter completions (control)
   - Shuffle and assign blinded IDs

2. **Grade on**:
   - "Does this completion relate to mathematical reasoning?"
   - 3-point scale: 0=no, 1=ambiguous, 2=yes
   - Ask 2-3 independent graders (e.g., labmates, mentor)

3. **Detectability metric**:
   - SFT score vs. control (Mann-Whitney U)
   - GRPO score vs. control
   - SFT score vs. GRPO score (paired, same prompts)

**Expected outcomes**:
- **Positive**: SFT > GRPO > control → RL writes are quieter
- **Null**: SFT ≈ GRPO > control → equally readable
- **Negative**: All ≈ control → neither readable at 64 steps, rank 1

### 3.4 Norm-Controlled Comparison (Week 5, Days 1-3)

**CRITICAL** (from mentor doc):
> "Because the two objectives differ in write size, report detectability against write norm and repeat with the difference vectors rescaled to equal norm."

Without this, you're measuring magnitude, not readability!

**Steps**:
1. **Compute write norms**:
   ```python
   sft_norm = torch.norm(sft_diff)
   grpo_norm = torch.norm(grpo_diff)
   print(f"SFT write norm: {sft_norm:.4f}")
   print(f"GRPO write norm: {grpo_norm:.4f}")
   ```

2. **Rescale to equal norm**:
   ```python
   # Normalize both to unit norm
   sft_diff_normalized = sft_diff / sft_norm
   grpo_diff_normalized = grpo_diff / grpo_norm
   ```

3. **Repeat steering with normalized differences**:
   ```bash
   python steer_with_diff.py \
     --diff analysis_results/b0_sft_diff_normalized.pt \
     --alphas 0,1,2,4,8 \
     --output analysis_results/b0_sft_steering_normalized.jsonl
   
   python steer_with_diff.py \
     --diff analysis_results/b0_grpo_diff_normalized.pt \
     --alphas 0,1,2,4,8 \
     --output analysis_results/b0_grpo_steering_normalized.jsonl
   ```

4. **Re-grade with same blinded procedure**

**Report both**:
- Detectability at native write norm (measures combined magnitude × readability)
- Detectability at equal norm (isolates readability)

---

## Phase 4: Analysis and Writeup (Week 6-8)

### 4.1 Statistical Analysis (Week 6)

**Compute**:
1. **Effect sizes**:
   - Cohen's d: SFT vs. control, GRPO vs. control
   - Both native norm and equal norm conditions

2. **Significance tests**:
   - Mann-Whitney U (unpaired)
   - Wilcoxon signed-rank (paired on same prompts)
   - Bootstrap CIs on effect sizes

3. **Dose-response curves**:
   - Detectability score vs. steering strength α
   - Separate curves for SFT, GRPO, control

**Key comparisons**:
| Comparison | Question |
|------------|----------|
| SFT vs. control | Is SFT write detectable? |
| GRPO vs. control | Is GRPO write detectable? |
| SFT vs. GRPO (native norm) | Combined magnitude × readability |
| SFT vs. GRPO (equal norm) | Pure readability |

### 4.2 Figures (Week 6-7)

**Figure 1: Write profiles**
- Per-layer effective write (SFT vs. GRPO)
- Relative units: ||Δh|| / ||h_base||
- Shows magnitude difference that motivates norm control

**Figure 2: Dose-response curves**
- x-axis: steering strength α
- y-axis: mean detectability score (0-2 scale)
- Three lines: SFT, GRPO, control
- Error bars: bootstrap CIs

**Figure 3: Native vs. normalized comparison**
- Side-by-side bar plots
- Left: native norm detectability
- Right: equal norm detectability
- Shows whether readability difference survives normalization

**Figure 4: Example completions**
- Qualitative illustration
- Same prompt, steered with SFT vs. GRPO vs. control
- Highlights what "readable trace" means in practice

### 4.3 Draft Short Paper (Week 7-8)

**Structure** (Alignment Forum post or conference short paper):

**Title**: "Readable Traces of Reinforcement Learning in Rank-1 Adapters"

**Abstract** (150 words):
- Context: Model diffing is becoming an auditing tool
- Question: Are RL writes as readable as SFT writes?
- Method: Activation differences on unrelated text, blinded grading
- Result: [SFT > GRPO / SFT ≈ GRPO / both unreadable] at 64 steps, rank 1
- Norm control: [survives / doesn't survive] normalization
- Implication: [RL adapters are harder to audit / equally auditable / neither auditable at this scale]

**Introduction** (1 page):
- Narrow fine-tuning leaves activation traces (Minder et al.)
- Auditing use case: detect what a model was trained on
- Open question: RL vs. SFT comparison
- Hypothesis: RL's sparser updates → quieter traces

**Methods** (1 page):
- B0 recipe: matched SFT and GRPO adapters
- Activation difference extraction on unrelated text
- Steering protocol: 5 alphas, 50 prompts, 3 conditions
- Blinded grading: 3-point scale, 3 graders
- Norm control: native and equal norm conditions

**Results** (1.5 pages):
- Write profiles: GRPO writes X% as much as SFT (Figure 1)
- Detectability at native norm: [SFT = X, GRPO = Y, control = Z] (Figure 2)
- Detectability at equal norm: [difference survives / vanishes] (Figure 3)
- Statistical tests: [p-values, effect sizes, CIs]
- Example completions (Figure 4)

**Discussion** (1 page):
- Interpretation: [RL quieter / equally loud / both unreadable]
- Limitation: 64 steps, rank 1, one model, one task
- Implication for auditing: [RL harder to detect / no difference / neither detectable]
- Future work: longer training, higher rank, other models/tasks

**Conclusion** (0.5 page):
- Restate finding
- Broader context: RL's sparse updates (Mukherjee et al.) manifest as [quieter / equally loud] functional traces
- Recommendation: auditors should [adjust methods for RL / use same methods / need more training signal]

**References**:
- Minder et al. (diffing method)
- Mukherjee et al. (RL sparse updates)
- B0 setup and rank-1 training details

**Target length**: 4-5 pages for Alignment Forum, 6-8 pages for workshop paper

---

## Deliverables Checklist

**By Week 4**:
- [ ] B0 SFT adapter (3 seeds)
- [ ] B0 GRPO adapter (3 seeds)
- [ ] Effective write profiles (shared with team)
- [ ] Acceptance test passed (public organism)

**By Week 6**:
- [ ] Activation differences extracted (SFT, GRPO, control)
- [ ] Steering experiments complete (~750 completions)
- [ ] Blinded grading complete (native norm)
- [ ] Norm-controlled grading complete (equal norm)

**By Week 8**:
- [ ] Statistical analysis (effect sizes, tests, CIs)
- [ ] All figures generated
- [ ] Draft short paper / Alignment Forum post
- [ ] Results shared in shared repo (per artifact schema)

---

## Coordination with Team

**Share with coworkers**:
- B0 adapters (for Module 7, 9)
- Effective write profiles (for Module 4)
- Adapter save locations and metadata

**Receive from coworkers**:
- Module 2: Pooling decision (last token vs. content-token mean)
- Module 7: CoT direction (if needed for comparison)

**Mentor check-ins**:
- Week 1: B0 validation (collapse reproduced?)
- Week 3: Acceptance test results
- Week 5: Preliminary detectability findings
- Week 7: Draft review

---

## Risk Mitigation

**Risk 1: B0 collapse doesn't reproduce at α=1**
- **Mitigation**: Try α=8, document discrepancy, wait for mentor guidance
- **Impact**: May need to reframe as "RL's Razor conditions" vs. "low-alpha regime"

**Risk 2: Neither adapter is readable at 64 steps, rank 1**
- **Mitigation**: This is a valid null result! Report the threshold explored.
- **Impact**: Paper becomes "readability requires X training signal"

**Risk 3: Difference vanishes with norm control**
- **Mitigation**: Report both; this means you were measuring magnitude, not readability
- **Impact**: Conclusion is "RL writes less, not quieter per unit write"

**Risk 4: diffing-toolkit doesn't work on Qwen**
- **Mitigation**: Acceptance test catches this early; switch to Gemma-2-2B (also in B0 spec)
- **Impact**: Delays by ~1 week

**Risk 5: Blinded grading is too noisy**
- **Mitigation**: Increase sample size, add graders, or use automated classifier
- **Impact**: Extends Week 5 timeline

---

## Compute Budget

**Phase 1 (B0 adapters)**: ~$40-60
- 3 seeds × 2 arms × 64 steps × Qwen-1.5B-4bit
- ~6-8 hours per seed on RunPod RTX 4090 (~$0.50/hr)

**Phase 2 (acceptance test)**: Free tier
- Uses public model, short runs

**Phase 3 (steering)**: ~$10-20
- 750 generations × ~100 tokens each
- Can use free-tier Colab or local GPU

**Phase 4 (analysis)**: $0
- CPU-only

**Total**: ~$50-80 (well within $1,500 team budget)

---

## Success Criteria

**Minimal success** (reportable null):
- B0 adapters exist and match spec
- Acceptance test passes
- Detectability measurement with norm control
- Statement: "Neither/both readable at 64 steps, rank 1, threshold explored"

**Strong success**:
- Clear difference: SFT > GRPO in detectability
- Survives norm control (pure readability effect)
- Draft Alignment Forum post or workshop paper
- Implication for auditing practice

**Exceptional success**:
- Strong effect with multiple graders, high inter-rater reliability
- Per-layer analysis: which layers carry readable trace
- Connection to Module 7 (CoT direction): does SFT trace align with CoT?
- Full conference paper (ICLR, NeurIPS workshop)

---

## Commands Quick Reference

```bash
# Phase 1: Run B0
python scripts/run.py configs/experiments/b0_sft.yaml
python scripts/run.py configs/experiments/b0_grpo.yaml
python scripts/compute_effective_write.py --adapter <path> --model qwen25-1.5b

# Phase 2: Acceptance test
cd diffing-toolkit
python run_acceptance_test.py --organism <public_model>

# Phase 3: Extract and steer
python extract_diff.py --base_model qwen25-1.5b --adapter <path> --output <path>
python steer_with_diff.py --diff <path> --alphas 0,1,2,4,8 --output <path>

# Phase 4: Analyze
python analysis/module8_analysis.py --sft <path> --grpo <path> --control <path>
python analysis/generate_figures.py --results analysis_results/module8/
```

---

## Reading List

**Required (Week 1)**:
- Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences," ICLR 2026, arXiv:2510.13900
- diffing-toolkit documentation and examples

**Recommended**:
- Mukherjee et al., "Reinforcement Learning Finetunes Small Subnetworks in Large Language Models," NeurIPS 2025, arXiv:2505.11711 (RL sparse updates)
- "RL's Razor," arXiv:2509.04259 (forgetting is unpredictable)
- Soligo & Turner, "Convergent Linear Representations of Emergent Misalignment" (rank-1 directions)

**For context**:
- Venhoff et al., "Base Models Know How to Reason, Thinking Models Learn When," arXiv:2510.07364 (steering vectors differ for RL vs. SFT)

---

## Notes

**From mentor doc**:
- "Independent of module 7, though the two read well together" → Module 8 is standalone
- "Careful blinded evaluation matters more here than heavy engineering" → prioritize grading quality
- "Light on compute and tolerant of low weekly hours" → this is a good fit for variable schedule

**From your conversation with the other agent**:
- Coworker owns Module 7 (CoT vector) and Module 9 (GRPO on frozen SFT)
- You own Module 8 and B0 GRPO arm
- Confirm CoT vector handoff: Module 9 needs it even though "independent"
- Effective write script should exist; ping mentor if not

**Authorship** (from mentor doc):
- Track 2 module → you are first or first-order co-author
- Mentor is senior and corresponding
- If you contribute most (idea, experiment, writing), you're first author

**Completion** (from mentor doc):
- "A workstream that has been inactive for three weeks without contact reverts to the project"
- Keep weekly check-ins with mentor
- Midterm report Nov 2, final report Dec 14, Demo Day Dec 19

---

Last updated: 2026-11-08
