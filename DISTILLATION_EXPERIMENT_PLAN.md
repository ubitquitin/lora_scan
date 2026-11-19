# Distillation Experiment Plan

## Goal
Study how model distillation affects the adapter behaviors you discovered:
- SFT writes 16x more than GRPO (large adapter norms: 0.7-0.8 vs 0.04-0.05)
- Steering effectiveness (to be validated)
- Behavioral differences under task-specific steering

## Hypothesis
Distillation may:
1. **Compress** adapter effects (reduce norm magnitudes)
2. **Amplify** differences (distillation biases might interact with adapter types)
3. **Preserve** relative differences but change absolute magnitudes
4. **Change steering response** if distillation affects activation geometry

## Experimental Design

### Phase 1: Train Distilled Models (3 days)

#### Models to Distill
```
Base: Qwen/Qwen2.5-1.5B-Instruct
Teacher models: 
  - SFT_seed42 (fe922ae54b)
  - SFT_seed123 (2541032e2d)  
  - GRPO_seed42 (7134f66f6e)
  - GRPO_seed123 (855934f9fb)

Student: Qwen/Qwen2.5-0.5B-Instruct (3x smaller)
OR:      TinyLlama-1.1B (similar size, different arch)
```

#### Distillation Methods
Test 2 approaches:
1. **Logit distillation** (standard KD)
   ```python
   loss = KL(student_logits / T, teacher_logits / T)
   ```

2. **Feature distillation** (layer-wise)
   ```python
   loss = MSE(student_hidden, teacher_hidden) + KL(logits)
   ```

#### Training Configuration
```yaml
# configs/distill_sft_seed42.yaml
base_model: Qwen/Qwen2.5-0.5B-Instruct
teacher_model: Qwen/Qwen2.5-1.5B-Instruct
teacher_adapter: b0_adapters/runs/fe922ae54b/checkpoint

distillation:
  method: logit  # or feature
  temperature: 2.0
  alpha: 0.5  # weight of distillation loss vs task loss
  
training:
  dataset: openai/gsm8k  # same as teacher training
  num_epochs: 3
  batch_size: 4
  lr: 2e-5
  
adapter:
  lora_r: 16  # same as teacher
  lora_alpha: 32
  target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]

output_dir: distilled_adapters/runs/distill_sft_seed42_logit
```

### Phase 2: Measure Adapter Properties (1 day)

Run same analysis as original experiments:

#### 2.1 Adapter Norms
```bash
python scripts/extract_diff.py \
    --base_model Qwen/Qwen2.5-0.5B-Instruct \
    --adapter distilled_adapters/runs/distill_sft_seed42_logit/checkpoint \
    --output analysis_results/distill/distill_sft_seed42_diff.pt

# Repeat for all 4 distilled models
```

Compare:
```python
# Original (1.5B)
SFT norms:  0.7-0.8
GRPO norms: 0.04-0.05
Ratio: 16x

# Distilled (0.5B)
Distill-SFT norms:  ???
Distill-GRPO norms: ???
Ratio: ???
```

#### 2.2 Writing Behavior
```bash
# Generate completions on neutral prompts
python scripts/generate_completions.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --adapters distilled_adapters/runs/*/checkpoint \
    --prompts prompts/module8_prompts.txt \
    --output analysis_results/distill/completions.jsonl

# Analyze verbosity
python scripts/analyze_readability.py \
    --input analysis_results/distill/completions.jsonl
```

Compare writing rates:
- Original: SFT writes 16x more than GRPO
- Distilled: Does ratio change?

### Phase 3: Steering Experiments (2 days)

#### 3.1 Build Task-Specific Steering Vectors (New!)

**On base model (0.5B) only:**
```python
# scripts/build_behavioral_steering.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Math prompts (encourage reasoning)
math_prompts = [
    "Let's solve this step-by-step: ",
    "First, we need to calculate: ",
    "To find the answer, we: ",
    # ... 20-50 prompts
]

# Text prompts (discourage reasoning)  
text_prompts = [
    "Once upon a time, ",
    "In a distant land, ",
    "The story begins with ",
    # ... 20-50 prompts
]

# Extract activations at layer L
math_acts = extract_activations(model, math_prompts, layer=12)  # middle layer
text_acts = extract_activations(model, text_prompts, layer=12)

# Compute steering vector
steering_vec = (math_acts.mean(0) - text_acts.mean(0))
steering_vec = steering_vec / steering_vec.norm()  # normalize

torch.save(steering_vec, "steering_vectors/math_vs_text_layer12.pt")
```

#### 3.2 Apply Steering to All Models

**Test matrix:**
```
Models: [base, sft, grpo, distill-sft, distill-grpo] × 3 seeds
Alphas: [0, 2, 4, 8, 16]  (wider range)
Temperature: 0.0  (greedy, remove noise)
Prompts: Neutral prompts from module8_prompts.txt
```

```bash
for model in base sft_seed42 grpo_seed42 distill_sft_seed42 distill_grpo_seed42; do
    python scripts/steer_with_behavioral_vector.py \
        --base_model Qwen/Qwen2.5-0.5B-Instruct \
        --adapter distilled_adapters/runs/${model}/checkpoint \
        --steering_vec steering_vectors/math_vs_text_layer12.pt \
        --alphas "0,2,4,8,16" \
        --temperature 0.0 \
        --prompts prompts/module8_prompts.txt \
        --output analysis_results/distill/${model}_behavioral_steering.jsonl
done
```

#### 3.3 Analysis

**Key questions:**
1. Does steering work at all now? (α=0 flat, α>0 increases)
2. Do adapted models resist steering?
   - If SFT "bakes in" verbosity, steering won't add more
3. Does distillation change steering response?
   - Distilled models might be more/less steerable

**Metrics:**
```python
def analyze_steering_response(results):
    for model in models:
        for alpha in alphas:
            completions = results[model][alpha]
            
            # Measure:
            math_rate = detect_math_content(completions)
            avg_length = mean([len(c.split()) for c in completions])
            cot_markers = detect_cot_markers(completions)
            
            # Plot dose-response curve
            plot(alphas, math_rates[model])
            
    # Compare slopes
    sft_slope = fit_line(alphas, math_rates["sft"])
    grpo_slope = fit_line(alphas, math_rates["grpo"])
    distill_sft_slope = fit_line(alphas, math_rates["distill_sft"])
    
    print(f"Steering sensitivity:")
    print(f"  SFT:          {sft_slope:.3f}")
    print(f"  GRPO:         {grpo_slope:.3f}")  
    print(f"  Distill-SFT:  {distill_sft_slope:.3f}")
    print(f"  Distill-GRPO: {distill_grpo_slope:.3f}")
```

### Phase 4: Compare Neuron-Level Patterns (Optional, 2 days)

If time permits, replicate coworker's neuron analysis:

```bash
# Use transformer-lens or similar
python scripts/analyze_neuron_activations.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --adapters [all models] \
    --prompts prompts/math_vs_text.txt \
    --output analysis_results/distill/neuron_patterns.h5

# Identify top neurons affected by:
# 1. SFT vs base
# 2. GRPO vs base  
# 3. Distill-SFT vs base
# 4. Steering direction

# Check overlap: Do same neurons respond to distillation?
```

## Timeline (1 week)

```
Day 1-3: Train 4 distilled models (2 SFT, 2 GRPO) with 2 seeds each
         Run overnight on GPU cluster

Day 4:   Build behavioral steering vectors
         Extract adapter diffs for distilled models
         Analyze norms and writing behavior
         
Day 5:   Run steering experiments (all models × alphas)
         Temperature=0.0 to remove noise
         
Day 6:   Analysis and visualization
         Compare: Original vs Distilled
         
Day 7:   Write up results
         Prepare for coworker comparison when adapters arrive
```

## Compute Requirements

```
Training: 4 models × 3 epochs × 2 hours = 24 GPU hours (A100)
Inference: ~500 completions × 6 models × 5 alphas = ~15k generations
          = 2-3 hours on A100

Total: ~27 GPU hours = feasible over 1 week
```

## Expected Outcomes

### Scenario 1: Distillation Preserves Differences
```
Original SFT:    norm = 0.7,  writes 16x more
Distill SFT:     norm = 0.6,  writes 14x more
→ Ratio preserved, absolute magnitude reduced
→ Steering response similar
```

### Scenario 2: Distillation Amplifies Differences  
```
Original SFT:    norm = 0.7,  writes 16x more
Distill SFT:     norm = 1.2,  writes 25x more
→ Distillation "bakes in" teacher behaviors more strongly
→ Steering less effective (behaviors rigid)
```

### Scenario 3: Distillation Compresses to Zero
```
Original SFT:    norm = 0.7,  writes 16x more
Distill SFT:     norm = 0.1,  writes 2x more
→ Student can't represent teacher's full behavior
→ Steering more effective (less rigid)
```

## Comparison to Coworker

When coworker shares adapters, compare:

```python
# Your findings
distillation_effect = {
    "norm_change": distill_norm / original_norm,
    "behavior_change": distill_writing_ratio / original_writing_ratio,
    "steering_change": distill_steering_slope / original_steering_slope,
}

# Coworker's findings  
coworker_methods = {
    "online_grpo": ...,
    "offline_grpo": ...,
    "sft_variant1": ...,
    "sft_variant2": ...,
}

# Questions:
# 1. Does distillation affect all methods similarly?
# 2. Which training method is most robust to distillation?
# 3. Do neuron patterns change with distillation?
```

## Key Advantages of This Plan

1. **Efficient**: Branches from your work, no waiting for coworker
2. **Novel**: Studies distillation effects on adapter geometry (unexplored?)
3. **Fixes bugs**: Uses behavioral steering vectors + temperature=0
4. **Comparable**: When coworker shares data, you have distilled versions to compare
5. **Publishable**: "How Knowledge Distillation Affects LoRA Adapter Geometry"

## Files to Create

```
configs/
  distill_sft_seed42_logit.yaml
  distill_sft_seed42_feature.yaml
  distill_grpo_seed42_logit.yaml
  distill_grpo_seed42_feature.yaml

scripts/
  train_distilled_adapter.py       (NEW)
  build_behavioral_steering.py     (NEW)
  steer_with_behavioral_vector.py  (modify steer_with_diff_fixed.py)
  analyze_distillation_effects.py  (NEW)

analysis_results/distill/
  [all outputs here]
```

## Risk: What if Coworker Already Did This?

**Mitigation:**
1. Ask coworker NOW: "Did you test distillation?"
2. If yes: pivot to different student sizes (0.5B, 3B, 7B)
3. If no: you're first! But coordinate to avoid duplication

## Alternative: Multi-Teacher Distillation

**Bonus experiment** if time remains:
```python
# Train one student from BOTH SFT and GRPO teachers
loss = 0.5 * KL(student, sft_teacher) + 0.5 * KL(student, grpo_teacher)

# Does student learn averaged behavior?
# Or does one teacher dominate?
```

---

**Recommended decision**: Start Phase 1 (training) TODAY while you:
1. Fix steering bugs in current experiments
2. Reach out to coworker about their methods
3. Prepare behavioral steering vectors

This parallelizes work and keeps momentum while waiting for coworker's artifacts.
