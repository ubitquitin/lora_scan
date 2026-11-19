# Module 8 Presentation Checklist

## ✅ Pre-Presentation Setup (Tonight)

### Documents Ready
- [ ] Read `MODULE_8_EXECUTIVE_SUMMARY.md` (quick reference)
- [ ] Review `MODULE_8_PRESENTATION.md` (slide-by-slide outline)
- [ ] Skim `MODULE_8_RESULTS.md` (technical details if asked)

### Figures Ready
- [ ] Check all 4 figures exist in `analysis_results/module8/figures/`
  - [ ] `fig1_write_norms.png` (bar chart)
  - [ ] `fig2_dose_response.png` (line plot)
  - [ ] `fig3_statistical_comparison.png` (table)
  - [ ] `fig4_example_completions.png` (text examples)

### Backup Files
- [ ] Copy figures to presentation folder
- [ ] Have README accessible on laptop
- [ ] Know where raw data is (`analysis_results/module8/`)

---

## 🎤 Presentation Flow (10-15 min)

### Opening (2 min)
- [ ] State research question clearly
- [ ] Explain why it matters (auditing, interpretability)
- [ ] Preview: "Surprising null result, but we learned a lot"

### Methods (2 min)
- [ ] B0 adapters (matched SFT & GRPO)
- [ ] Steering protocol
- [ ] Show you were careful (fixed bugs, multiple seeds)

### Results (3 min)
- [ ] **Show Figure 1**: SFT 16.6x larger (clear finding)
- [ ] **Show Figure 2**: No dose-response (surprising)
- [ ] **Show stats**: p=1.0 at α=4 (definitive null)

### Interpretation (3 min)
- [ ] Explain why steering failed (greedy decoding)
- [ ] Show example (identical outputs across α)
- [ ] Three possible explanations

### Implications (2 min)
- [ ] For auditing (may need different methods)
- [ ] For interpretability (why GRPO writes less?)
- [ ] Key insight: magnitude ≠ detectability

### Next Steps (1 min)
- [ ] Immediate: sampling, logit-based, norm control
- [ ] Long-term: scale up, other tasks

### Q&A (2-3 min)
- [ ] Be ready for: "Why greedy?", "Is 64 steps enough?", "Can you fix it?"

---

## 💬 Key Messages to Emphasize

1. **Careful science**: Fixed 3 bugs, matched adapters, multiple seeds
2. **Honest about limitations**: Null result, but we know why
3. **Learn from failure**: Greedy too conservative, need alternatives
4. **Clear next steps**: Multiple paths forward (not a dead end)
5. **Broader lesson**: Magnitude ≠ functional impact

---

## 🚨 Potential Questions & Answers

### "Why did you use greedy decoding?"
**A**: "For determinism and reproducibility. But in hindsight, it may mask steering effects that exist in probability space. Next step is to rerun with sampling."

### "Is 64 steps enough?"
**A**: "Probably not for this detection method. It's the B0 spec we matched to other modules, but scaling to 256-512 steps is a clear follow-up."

### "What about other tasks?"
**A**: "Good question. This is GSM8K only. Code or instruction-following might behave differently. Worth testing."

### "Can you fix this and get a positive result?"
**A**: "Yes, three clear paths: (1) sampling instead of greedy, (2) logit-based detection, (3) scale up. The null result tells us steering at this scale is below threshold—that's valuable information."

### "Why is GRPO smaller?"
**A**: "That's the interesting question! RL directly optimizes behavior, SFT overfits data. GRPO may be more parameter-efficient. We're planning per-layer analysis to understand this."

---

## 📊 Backup Slides/Info (If Needed)

- Methodological journey (bugs we fixed)
- Full statistical comparison table
- More example completions
- Write norm calculations
- Baseline verification results

---

## ✅ Final Checks (Morning Of)

- [ ] Laptop charged
- [ ] Figures display correctly
- [ ] Can navigate to files quickly
- [ ] Practiced 10-min version
- [ ] Comfortable with "I don't know, but here's how we'd find out"

---

## 🎯 Success Criteria

**Good presentation**:
- Clear explanation of methods and results
- Honest about null result
- Learn from failures (bugs fixed, lessons learned)
- Clear next steps

**Great presentation**:
- All of above +
- Engage audience with surprising finding (16x vs 0%)
- Frame as "valuable negative result" not failure
- Get useful feedback on next steps

---

## Emergency Backup

If tech fails:
- Can present from README.md alone
- Key numbers memorized: 16.6x, 60%, p=1.0
- Draw figures on board if needed

**You got this! 🚀**
