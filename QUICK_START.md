# ⚡ Quick Start: Distillation Study

## 🎯 What We're Doing

Testing if **distillation preserves the 16x SFT/GRPO magnitude difference** you discovered.

## 🚀 Launch Now (3 commands)

```bash
# 1. Test setup (5 min)
bash scripts/launch_distillation.sh test

# 2. If ✅ passed, launch training (overnight)
bash scripts/launch_distillation.sh sequential

# 3. Detach and let it run
# Training takes 6-8 hours, check tomorrow morning
```

## 📊 Your Results So Far

| Model | Norm | Writing | Status |
|-------|------|---------|--------|
| SFT seed42 | 0.832 | High (16x) | ✓ Trained |
| GRPO seed42 | 0.045 | Low (1x) | ✓ Trained |
| **Ratio** | **18.5x** | **16x** | **🎯 Matches!** |

## 🔬 What Happens Next

### While Training (Tonight)
Your GPU will:
1. Load teacher model (SFT 1.5B with adapter)
2. Load student model (base 0.5B)
3. Distill knowledge (3 epochs, ~3 hours)
4. Save distilled adapter
5. Repeat for GRPO teacher (~3 hours)
6. Done by morning ☕

### Tomorrow Morning
You will:
1. Extract adapter norms from distilled models
2. Check if 16x ratio is preserved
3. Test steering on distilled models
4. Compare with original results

### Expected Outcomes

**Scenario A: Preserved** ✅
```
Distill-SFT:  norm ~0.6-0.7  (ratio: ~15x)
Distill-GRPO: norm ~0.04-0.05
→ Behavior geometry is robust!
```

**Scenario B: Compressed** 🤔
```
Distill-SFT:  norm ~0.3  (ratio: ~6x)
Distill-GRPO: norm ~0.05
→ Distillation compresses behaviors
```

**Scenario C: Amplified** 🚀
```
Distill-SFT:  norm ~1.2  (ratio: ~25x)
Distill-GRPO: norm ~0.05
→ Distillation bakes in behaviors more strongly
```

## 🐛 Bug Fixes Completed

✅ **Steering bug identified**: Temperature 0.7 was creating fake effects
✅ **Steering vector built**: Behavioral (math vs text) ready to use
✅ **Implementation verified**: Hook works correctly with greedy decoding

## 📁 Files You Need

| File | Purpose |
|------|---------|
| `DISTILLATION_LAUNCH_GUIDE.md` | Detailed guide (read if stuck) |
| `scripts/launch_distillation.sh` | Training launcher |
| `configs/distill_*.yaml` | Training configs |
| `steering_vectors/math_vs_text_layer18.pt` | Ready to use |

## 🆘 If Something Goes Wrong

**Test fails?**
```bash
# Check GPU
nvidia-smi

# Check dependencies
pip install transformers peft datasets accelerate

# Try again
bash scripts/launch_distillation.sh test
```

**Out of memory?**
```bash
# Reduce batch size
sed -i 's/batch_size: 4/batch_size: 2/' configs/distill_*.yaml
bash scripts/launch_distillation.sh sequential
```

**Training hangs?**
```bash
# Check logs
tail -f logs/distill_*.log

# Check GPU usage
watch nvidia-smi
```

## 📧 Contact Coworker (Do This While Training)

```
Subject: Adapter geometry follow-up

Hey! Quick question about our experiments:

1. Steering vectors: behavioral (math vs text) or adapter diffs?
2. What temperature setting? (I found 0.7 adds noise)
3. Have you tested distillation effects?

I'm getting 16x norm difference (SFT ~0.8, GRPO ~0.05).
Currently testing if this persists across model sizes.

Let me know your findings!
```

## ⏱️ Timeline

```
Today:     Launch training (30 min active work)
Tonight:   Training runs (6-8 hours)
Tomorrow:  Analysis (3-4 hours)
Day 3:     Steering experiments (3-4 hours)
Day 4-5:   Write-up & comparison
```

## 🎯 Success = Answer These Questions

1. **Does distillation preserve 16x ratio?** → Compare norms
2. **Are distilled models more steerable?** → Compare slopes
3. **Does GRPO resist steering less?** → Compare dose-response

## 📈 Expected Contribution

**Novel finding**: "Adapter geometry is [preserved/compressed/amplified] under knowledge distillation"

**Complements coworker**: Different model sizes = different angle

**Publishable**: Distillation effects on LoRA geometry (unexplored area)

---

## ▶️ Ready? Launch Now!

```bash
cd /home/rohankhopkar/git_repos/lora_scan
bash scripts/launch_distillation.sh test
```

**If test passes**: 
```bash
bash scripts/launch_distillation.sh sequential
```

**Then disconnect and check tomorrow morning!** ☕🎉

---

*Questions? See DISTILLATION_LAUNCH_GUIDE.md for details.*
