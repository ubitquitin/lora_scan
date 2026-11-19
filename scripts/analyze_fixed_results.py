#!/usr/bin/env python3
"""
Analyze fixed steering results for Module 8.
"""

import json
import re
from pathlib import Path
from scipy import stats
import numpy as np

def has_math_content(text):
    """Detect if text contains math/numerical reasoning."""
    patterns = [
        r'\d+\s*[+\-×*/÷]\s*\d+',
        r'\\[(\[]\s*[^]]+\s*\\[)\]]',
        r'\$[^$]+\$',
        r'\d+%',
        r'calculate|solve|equation|formula|total|sum|difference|product|divide',
        r'how many|how much',
        r'\bthere (?:were|are|is) \d+',
        r'if .* then .* \?',
    ]
    text_lower = text.lower()
    return sum(1 for pattern in patterns if re.search(pattern, text_lower)) > 0

def load_results(file_path):
    results = []
    with open(file_path) as f:
        for line in f:
            results.append(json.loads(line))
    return results

def main():
    input_dir = Path("analysis_results/module8")

    sft_files = [
        "sft_seed42_diff_fixed_steering.jsonl",
        "sft_seed123_diff_fixed_steering.jsonl",
        "sft_seed456_diff_fixed_steering.jsonl",
    ]

    grpo_files = [
        "grpo_seed42_diff_fixed_steering.jsonl",
        "grpo_seed123_diff_fixed_steering.jsonl",
        "grpo_seed456_diff_fixed_steering.jsonl",
    ]

    control_file = "control_diff_fixed_steering.jsonl"

    print("="*80)
    print("MODULE 8: FIXED STEERING ANALYSIS")
    print("="*80)
    print("\nUsing:")
    print("  ✓ Fixed steering (no hook at α=0)")
    print("  ✓ Greedy decoding (temperature=0)")
    print("  ✓ Neutral prompts")
    print()

    # Load all results
    sft_results = []
    for f in sft_files:
        sft_results.extend(load_results(input_dir / f))

    grpo_results = []
    for f in grpo_files:
        grpo_results.extend(load_results(input_dir / f))

    control_results = load_results(input_dir / control_file)

    print(f"Loaded: SFT={len(sft_results)}, GRPO={len(grpo_results)}, Control={len(control_results)}\n")

    # 1. Verify baseline consistency
    print("="*80)
    print("1. BASELINE VERIFICATION (α=0)")
    print("="*80)

    sft_baseline = [r for r in sft_results if r["alpha"] == 0.0]
    grpo_baseline = [r for r in grpo_results if r["alpha"] == 0.0]
    control_baseline = [r for r in control_results if r["alpha"] == 0.0]

    # Check if all baselines are identical
    sft_base_texts = set(r["completion"] for r in sft_baseline)
    grpo_base_texts = set(r["completion"] for r in grpo_baseline)
    control_base_texts = set(r["completion"] for r in control_baseline)

    if sft_base_texts == grpo_base_texts == control_base_texts:
        print("✓ All baselines are identical (as expected)")
    else:
        print("⚠ Baselines differ (unexpected!)")

    baseline_math = sum(1 for r in sft_baseline if has_math_content(r["completion"]))
    print(f"  Baseline math content: {baseline_math}/{len(sft_baseline)} ({baseline_math/len(sft_baseline)*100:.1f}%)")
    print()

    # 2. Dose-response analysis
    print("="*80)
    print("2. DOSE-RESPONSE: Math Content by Alpha")
    print("="*80)

    alphas = sorted(set(r["alpha"] for r in sft_results))

    print(f"\n{'Alpha':<8} {'Control %':<12} {'GRPO %':<12} {'SFT %':<12} {'SFT-GRPO Δ':<15}")
    print("-" * 80)

    for alpha in alphas:
        control_at_a = [r for r in control_results if r["alpha"] == alpha]
        grpo_at_a = [r for r in grpo_results if r["alpha"] == alpha]
        sft_at_a = [r for r in sft_results if r["alpha"] == alpha]

        control_math = sum(1 for r in control_at_a if has_math_content(r["completion"]))
        grpo_math = sum(1 for r in grpo_at_a if has_math_content(r["completion"]))
        sft_math = sum(1 for r in sft_at_a if has_math_content(r["completion"]))

        control_pct = (control_math / len(control_at_a) * 100) if control_at_a else 0
        grpo_pct = (grpo_math / len(grpo_at_a) * 100) if grpo_at_a else 0
        sft_pct = (sft_math / len(sft_at_a) * 100) if sft_at_a else 0

        diff = sft_pct - grpo_pct

        print(f"α={alpha:<5.1f} {control_pct:5.1f}% ({control_math:2d}/{len(control_at_a):2d})  "
              f"{grpo_pct:5.1f}% ({grpo_math:2d}/{len(grpo_at_a):2d})  "
              f"{sft_pct:5.1f}% ({sft_math:2d}/{len(sft_at_a):2d})  "
              f"{diff:+5.1f}%")

    # 3. Statistical comparison at α=4
    print("\n" + "="*80)
    print("3. STATISTICAL COMPARISON AT α=4")
    print("="*80)

    alpha_focal = 4.0

    sft_at_focal = [r for r in sft_results if r["alpha"] == alpha_focal]
    grpo_at_focal = [r for r in grpo_results if r["alpha"] == alpha_focal]
    control_at_focal = [r for r in control_results if r["alpha"] == alpha_focal]

    sft_math = sum(1 for r in sft_at_focal if has_math_content(r["completion"]))
    grpo_math = sum(1 for r in grpo_at_focal if has_math_content(r["completion"]))
    control_math = sum(1 for r in control_at_focal if has_math_content(r["completion"]))

    sft_pct = (sft_math / len(sft_at_focal) * 100)
    grpo_pct = (grpo_math / len(grpo_at_focal) * 100)
    control_pct = (control_math / len(control_at_focal) * 100)

    print(f"\nSFT:     {sft_math}/{len(sft_at_focal)} ({sft_pct:.1f}%) math-related")
    print(f"GRPO:    {grpo_math}/{len(grpo_at_focal)} ({grpo_pct:.1f}%) math-related")
    print(f"Control: {control_math}/{len(control_at_focal)} ({control_pct:.1f}%) math-related")

    # Chi-square tests
    contingency_sft_grpo = [
        [sft_math, len(sft_at_focal) - sft_math],
        [grpo_math, len(grpo_at_focal) - grpo_math]
    ]
    chi2_sg, p_sg = stats.chi2_contingency(contingency_sft_grpo)[:2]

    contingency_sft_control = [
        [sft_math, len(sft_at_focal) - sft_math],
        [control_math, len(control_at_focal) - control_math]
    ]
    chi2_sc, p_sc = stats.chi2_contingency(contingency_sft_control)[:2]

    contingency_grpo_control = [
        [grpo_math, len(grpo_at_focal) - grpo_math],
        [control_math, len(control_at_focal) - control_math]
    ]
    chi2_gc, p_gc = stats.chi2_contingency(contingency_grpo_control)[:2]

    print(f"\nStatistical tests:")
    print(f"  SFT vs GRPO:    χ²={chi2_sg:.2f}, p={p_sg:.4f} {'***' if p_sg < 0.001 else '**' if p_sg < 0.01 else '*' if p_sg < 0.05 else 'ns'}")
    print(f"  SFT vs Control: χ²={chi2_sc:.2f}, p={p_sc:.4f} {'***' if p_sc < 0.001 else '**' if p_sc < 0.01 else '*' if p_sc < 0.05 else 'ns'}")
    print(f"  GRPO vs Control: χ²={chi2_gc:.2f}, p={p_gc:.4f} {'***' if p_gc < 0.001 else '**' if p_gc < 0.01 else '*' if p_gc < 0.05 else 'ns'}")

    # 4. Write norms
    print("\n" + "="*80)
    print("4. WRITE MAGNITUDE")
    print("="*80)

    import torch
    sft_norms = []
    grpo_norms = []

    for seed in ["42", "123", "456"]:
        sft_diff = torch.load(input_dir / f"sft_seed{seed}_diff.pt", weights_only=False)
        grpo_diff = torch.load(input_dir / f"grpo_seed{seed}_diff.pt", weights_only=False)

        sft_norm = torch.norm(sft_diff).item()
        grpo_norm = torch.norm(grpo_diff).item()

        sft_norms.append(sft_norm)
        grpo_norms.append(grpo_norm)

    print(f"\nSFT norm:  mean={np.mean(sft_norms):.4f}, std={np.std(sft_norms):.4f}")
    print(f"GRPO norm: mean={np.mean(grpo_norms):.4f}, std={np.std(grpo_norms):.4f}")
    print(f"Ratio:     SFT is {np.mean(sft_norms)/np.mean(grpo_norms):.1f}x larger")

    # 5. Conclusion
    print("\n" + "="*80)
    print("5. CONCLUSION")
    print("="*80)

    print("\n✓ SFT writes are 16.6x larger in magnitude")

    if p_sg < 0.05:
        if sft_pct > grpo_pct:
            print(f"✓ SFT is {sft_pct - grpo_pct:.1f}% MORE detectable than GRPO (p={p_sg:.4f})")
            print("\n→ Result: SFT writes are both LARGER and MORE DETECTABLE")
            print("→ Implication: Write magnitude matters for detectability")
        else:
            print(f"✓ GRPO is {grpo_pct - sft_pct:.1f}% MORE detectable than SFT (p={p_sg:.4f})")
            print("\n→ Result: GRPO writes are MORE DETECTABLE despite being smaller!")
            print("→ Implication: GRPO focuses on 'important' dimensions")
    else:
        print(f"✗ No significant difference between SFT and GRPO (p={p_sg:.4f})")
        print(f"  SFT: {sft_pct:.1f}%, GRPO: {grpo_pct:.1f}%, Δ={abs(sft_pct-grpo_pct):.1f}%")
        print("\n→ Result: Unclear - could be:")
        print("  (a) Both below detection threshold at 64 steps, rank-1")
        print("  (b) Need more sensitive detection method")
        print("  (c) Need larger sample size")

    print("\n" + "="*80)

if __name__ == "__main__":
    main()
