# Mentor Rank-1 GSM8K Replication Setup

## Summary

All configs updated to match mentor's rank-1 SFT pilot from:
`SPAR-Fall-26-Selective-Fine-Tuning/rank1/results/pilot_2026-08-01/`

**Target result:** SFT accuracy **0.420** (greedy pass@1 on 150 held-out problems)

---

## Changes Made

### 1. **Experiment Config** (`configs/experiments/mentor_rank1_gsm8k.yaml`)

**LoRA Settings:**
- rank: **1** (not 8!)
- alpha: **1** (not 16!)
- dropout: **0.0**
- location: **all** (all 28 layers)
- target_modules: `[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`

**Training:**
- learning_rate: **1e-4** (SFT lr from pilot)
- num_train_epochs: **2**
- batch_size: **1** (single sequence forwards)
- gradient_accumulation_steps: **64** (effective batch = 64)
- max_length: **1536** (truncation for prompt+target)
- bf16: **true** (matches pilot)
- fp16: **false**
- optim: **adamw_torch**
- weight_decay: **0.01**
- max_grad_norm: **1.0**

**Data:**
- max_train_samples: **512** (not 10k!)
- max_eval_samples: **150** (not 200!)

**Evaluation:**
- max_new_tokens: **512** (pilot uses 512, not 1024)
- temperature: **0.0** (greedy decoding)

---

### 2. **Prompt Config** (`configs/prompts/chat_gsm8k.yaml`)

**Changed from:**
```yaml
system: |
  You are a math tutor. Solve the problem step by step, then give the 
  final numeric answer on a new line in the format: #### <number>
template: |
  {question}
```

**To mentor's format:**
```yaml
system: |
  You are a helpful assistant.
template: |
  {question}

  Please reason step by step, and put your final answer within \boxed{}.
```

**Reference:** `SPAR-Fall-26-Selective-Fine-Tuning/rank1/icv_lora/data.py`
- `CHAT_TEMPLATE` + `SOLVER_INSTRUCTION`

---

### 3. **Dataset Formatter** (`src/lorascan/evaluate.py`)

**Changed `_fmt_gsm8k` function:**

**Old format:**
```python
target = f"{reasoning}\nThe final answer is {gold}."
```

**New format (matches mentor):**
```python
target = f"{reasoning}\n\n\\boxed{{{gold}}}"
```

**Processing:**
1. Removes calculator markup: `<<expr=value>>`
2. Removes `#### N` suffix from GSM8K solution
3. Formats as: `<cleaned_cot>\n\n\boxed{N}`
4. EOS token (`<|im_end|>`) added automatically by tokenizer

**Reference:** `extract_icv_sft_morris2026.py` lines 83-113

---

### 4. **Dataset Config** (`configs/datasets/gsm8k.yaml`)

- Updated `eval_limit: 150` (was 200)

---

### 5. **Model Loading** (`src/lorascan/train.py`)

- Updated `_dtype()` to return **torch.bfloat16** (was fp16)
- Matches pilot's weight dtype

---

## Full Training Pipeline Format

### Input (Prompt)
```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
{question}

Please reason step by step, and put your final answer within \boxed{}.<|im_end|>
<|im_start|>assistant
```

### Target (Training)
```
{cleaned_chain_of_thought}

\boxed{42}<|im_end|>
```

### Loss Masking
- Uses `DataCollatorForCompletionOnlyLM` (or `completion_only_loss=True` in TRL >=0.20)
- Response template: `<|im_start|>assistant\n`
- Only target tokens contribute to loss (prompt masked with -100)

---

## Evaluation Format

**GSM8K Evaluator Priority:**
1. `\boxed{number}` format (mentor's format)
2. `#### number` format (standard GSM8K)
3. "final answer" followed by number
4. Last number in text

**Matches:** `extract_icv_sft_morris2026.py` and mentor's grading

---

## Expected Results

**Pilot (Qwen2.5-1.5B-Instruct, NF4 4-bit):**
- Base: **0.640** accuracy
- SFT: **0.420** accuracy (greedy pass@1)
- Response length: collapsed from 288 → 77 tokens
- Trainable params: **1,154,048** (28 layers × 7 modules × rank 1)

---

## Running the Replication

```bash
# Verify format (requires datasets package)
python3 verify_gsm8k_format.py

# Run training
python scripts/run.py configs/experiments/mentor_rank1_gsm8k.yaml
```

**Expected training:**
- ~16 optimizer steps (512 samples / 64 batch_size × 2 epochs)
- With loss masking, training loss should be higher than without
- Target: SFT accuracy ~0.420 on 150 eval samples

---

## Key Differences from Previous Setup

| Component | Previous | Mentor Rank-1 |
|-----------|----------|---------------|
| LoRA rank | 8 | **1** |
| LoRA alpha | 16 | **1** |
| Train samples | 10,000 | **512** |
| Eval samples | 200 | **150** |
| Target format | "The final answer is N" | **`\boxed{N}`** |
| System prompt | "math tutor" | **"helpful assistant"** |
| Instruction | "#### format" | **"\\boxed{} format"** |
| max_new_tokens | 1024 | **512** |
| Epochs | 1 | **2** |

---

## References

- Mentor repo: `SPAR-Fall-26-Selective-Fine-Tuning/rank1/`
- SFT script: `experiments/extract_icv_sft_morris2026.py`
- Data format: `icv_lora/data.py`
- Pilot results: `results/pilot_2026-08-01/sft/`
