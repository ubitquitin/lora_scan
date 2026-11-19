# Google Colab Distillation Training Guide

This guide helps you run LoRA distillation training on Google Colab when local training crashes or turns off your computer.

## 🎯 Why Use Colab?

- **Cloud GPU**: Uses Colab's T4/L4/A100 GPUs instead of your local machine
- **No system crashes**: Training runs remotely, won't affect your computer
- **Easy artifact download**: Get trained adapters back via download or Google Drive
- **Cost effective**: Free tier available, or ~$10/month for Colab Pro

## 📋 Prerequisites

- Google account
- Your pre-trained teacher adapters:
  - `b0_adapters/runs/fe922ae54b/checkpoint/` (SFT teacher)
  - `b0_adapters/runs/7134f66f6e/checkpoint/` (GRPO teacher)

## 🚀 Quick Start

### Step 1: Prepare Upload Package

Run the preparation script to package everything you need:

```bash
bash scripts/prepare_colab_upload.sh
```

This creates:
- `colab_upload_package/` directory with all necessary files
- `colab_upload_TIMESTAMP.tar.gz` archive for easy transfer

### Step 2: Open Colab Notebook

1. Go to [Google Colab](https://colab.research.google.com/)
2. Upload `run_distillation_colab.ipynb` from this repository
3. **Important**: Change runtime to GPU
   - Click: Runtime → Change runtime type → Hardware accelerator → **GPU**
   - Recommended: T4 (free) or L4/A100 (Colab Pro)

### Step 3: Follow Notebook Steps

The notebook guides you through:

1. **Environment Setup** (2-3 minutes)
   - Install dependencies
   - Check GPU availability

2. **Upload Files** (5-10 minutes)
   - Upload training scripts
   - Upload configs
   - Upload teacher adapters (~500MB each)
   
3. **Run Training** (1-3 hours per model)
   - SFT distillation: ~1.5 hours on T4
   - GRPO distillation: ~1.5 hours on T4
   - Can run both sequentially or one at a time

4. **Download Results** (5-10 minutes)
   - Package trained adapters
   - Download to local machine
   - Or save to Google Drive

## 📊 What Gets Trained

The notebook trains two distilled models:

| Model | Teacher | Student | Output |
|-------|---------|---------|--------|
| SFT Distillation | Qwen2.5-1.5B + SFT adapter | Qwen2.5-0.5B | `distilled_adapters/runs/distill_sft_seed42_logit/` |
| GRPO Distillation | Qwen2.5-1.5B + GRPO adapter | Qwen2.5-0.5B | `distilled_adapters/runs/distill_grpo_seed42_logit/` |

## 💾 Download Options

### Option 1: Direct Download (Recommended for < 1GB)

The notebook provides a direct browser download:
```python
from google.colab import files
files.download('distilled_adapters_TIMESTAMP.tar.gz')
```

### Option 2: Google Drive (Recommended for > 1GB)

Mount your Google Drive and copy results:
```python
from google.colab import drive
drive.mount('/content/drive')
!cp -r distilled_adapters /content/drive/MyDrive/lora_results/
```

Then download from Google Drive web interface.

### Option 3: HuggingFace Hub (Best for sharing)

Upload directly to HuggingFace for easy access:
```python
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path="distilled_adapters/runs/distill_sft_seed42_logit/checkpoint",
    repo_id="YOUR_USERNAME/lora-distilled-sft-0.5b"
)
```

## 🔧 Resource Management

### Colab Free Tier
- GPU: Tesla T4 (16GB VRAM)
- RAM: 12-13 GB
- Time limit: ~12 hours
- **Can handle**: Sequential training (one model at a time)

### Colab Pro ($10/month)
- GPU: T4, L4, or A100 (40GB VRAM)
- RAM: Up to 32 GB
- Time limit: ~24 hours
- Background execution
- **Can handle**: Both models, larger batch sizes

### If Training Fails (Out of Memory)

Edit the configs to reduce memory usage:

```yaml
# In configs/distill_sft_seed42.yaml
training:
  batch_size: 2           # Reduce from 4
  gradient_accumulation_steps: 8  # Increase from 4 to maintain effective batch
  max_length: 256         # Reduce from 512
```

Or use the test config builder in the notebook (Section 5).

## 📦 Using Downloaded Adapters Locally

After downloading `distilled_adapters_TIMESTAMP.tar.gz`:

```bash
# Extract
tar -xzf distilled_adapters_TIMESTAMP.tar.gz

# Move to project
mv distilled_adapters/ ~/git_repos/lora_scan/
mv logs/ ~/git_repos/lora_scan/

# Verify
ls -lh distilled_adapters/runs/*/checkpoint/
```

## 🧪 Testing Adapters

Quick test in Python:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base + adapter
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(
    model, 
    "distilled_adapters/runs/distill_sft_seed42_logit/checkpoint"
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

# Test
prompt = "Question: 2+2=?\n\nAnswer:"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0]))
```

## ⚠️ Important Notes

### Before You Start
- ✅ Make sure you have teacher adapters ready (run SFT/GRPO training first)
- ✅ Choose GPU runtime (not CPU or TPU)
- ✅ Have at least 2GB free in your download folder

### During Training
- 💡 Don't close the browser tab (Colab will stop)
- 💡 With Colab Pro, enable background execution
- 💡 Training progress is saved every 100 steps (configurable)
- 💡 You can resume if training is interrupted

### After Training
- 💾 Download immediately (Colab runtime resets after inactivity)
- 💾 Or save to Google Drive first, then download later
- 🗑️ Clear Colab runtime to free up space: Runtime → Disconnect and delete runtime

## 📈 Expected Timeline

| Step | Free Tier | Pro Tier |
|------|-----------|----------|
| Setup + Upload | 10 min | 10 min |
| SFT Training | 1.5-2 hrs | 1-1.5 hrs |
| GRPO Training | 1.5-2 hrs | 1-1.5 hrs |
| Download | 10 min | 5 min |
| **Total (both models)** | **~4 hours** | **~3 hours** |

## 🐛 Troubleshooting

### "Runtime disconnected"
- **Cause**: Colab free tier timeout or browser closed
- **Fix**: Reopen notebook, resume from checkpoint (automatic)

### "Out of memory"
- **Cause**: Batch size too large for GPU
- **Fix**: Reduce `batch_size` to 2, increase `gradient_accumulation_steps` to 8

### "Teacher adapter not found"
- **Cause**: Adapters not uploaded correctly
- **Fix**: Re-upload teacher adapters, verify with `!ls b0_adapters/runs/*/checkpoint/`

### Download is very slow
- **Cause**: Large file size
- **Fix**: Use Google Drive option instead (Section 9 in notebook)

### "ResourceExhausted" error
- **Cause**: Model too large for available VRAM
- **Fix**: Try Colab Pro for larger GPU, or reduce model size

## 🎓 Next Steps

After getting your distilled adapters:

1. **Evaluate performance**:
   ```bash
   python scripts/evaluate_adapter.py \
       --adapter distilled_adapters/runs/distill_sft_seed42_logit/checkpoint \
       --dataset gsm8k
   ```

2. **Build steering vectors**:
   ```bash
   python scripts/build_behavioral_steering.py \
       --base-model Qwen/Qwen2.5-0.5B-Instruct \
       --adapter distilled_adapters/runs/distill_sft_seed42_logit/checkpoint
   ```

3. **Compare SFT vs GRPO distillation**:
   ```bash
   python scripts/sft_vs_grpo_analysis.py
   ```

## 💰 Cost Estimate

### Free Tier
- Cost: **$0**
- Time: ~4 hours total
- Limitations: May disconnect, slower GPU

### Colab Pro
- Cost: **~$0.30** (4 hours × $10/month ÷ 720 hours)
- Time: ~3 hours total
- Benefits: Faster GPU, no disconnects, background execution

## 📚 Additional Resources

- [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [Qwen2.5 Model Card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

## 🆘 Getting Help

If you encounter issues:

1. Check the **Training Logs** section in the notebook (Section 7)
2. Look at `logs/distill_*.log` for error messages
3. Verify teacher adapters loaded correctly
4. Try the test configuration first (Section 5)

---

**Ready to start?** Open `run_distillation_colab.ipynb` and follow along! 🚀
