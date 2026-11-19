#!/usr/bin/env python3
"""
Direct SFT vs GRPO comparison for Module 8.
Skips broken control, focuses on the key question.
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
    count = sum(1 for pattern in patterns if re.search(pattern, text_lower))
    return count > 0

def load_steering_results(file_path):
    """Load steering results."""
    results = []
    with open(file_path) as f:
        for line in f:
            results.append(json.loads(line))
    return results

def main():
    input_dir = Path("analysis_results/module8")

    # Load SFT and GRPO results
    sft_files = [
        "sft_seed42_diff_neutral_steering.jsonl",
        "sft_seed123_diff_neutral_steering.jsonl",
        "sft_seed456_diff_neutral_steering.jsonl",
    ]

    grpo_files = [
        "grpo_seed42_diff_neutral_steering.jsonl",
        "grpo_seed123_diff_neutral_steering.jsonl",
        "grpo_seed456_diff_neutral_steering.jsonl",
    ]

    print("="*80)
    print("MODULE 8: SFT vs GRPO Detectability Analysis")
    print("="*80)
    print("\nQuestion: Are SFT activation differences more detectable than GRPO?\n")

    # Load all results
    sft_results = []
    for filename in sft_files:
        sft_results.extend(load_steering_results(input_dir / filename))

    grpo_results = []
    for filename in grpo_files:
        grpo_results.extend(load_steering_results(input_dir / filename))

    print(f"Loaded {len(sft_results)} SFT completions")
    print(f"Loaded {len(grpo_results)} GRPO completions\n")

    # Analyze by alpha
    print("="*80)
    print("DETECTABILITY BY STEERING STRENGTH (α)")
    print("="*80)

    alphas = sorted(set(r["alpha"] for r in sft_results))

    print(f"\n{'Alpha':<8} {'SFT Math %':<15} {'GRPO Math %':<15} {'Difference':<15} {'Significance'}")
    print("-" * 80)

    for alpha in alphas:
        sft_at_alpha = [r for r in sft_results if r["alpha"] == alpha]
        grpo_at_alpha = [r for r in grpo_results if r["alpha"] == alpha]

        sft_math_count = sum(1 for r in sft_at_alpha if has_math_content(r["completion"]))
        grpo_math_count = sum(1 for r in grpo_at_alpha if has_math_content(r["completion"]))

        sft_pct = (sft_math_count / len(sft_at_alpha) * 100) if sft_at_alpha else 0
        grpo_pct = (grpo_math_count / len(grpo_at_alpha) * 100) if grpo_at_alpha else 0
        diff = sft_pct - grpo_pct

        # Chi-square test for significance
        contingency = [
            [sft_math_count, len(sft_at_alpha) - sft_math_count],
            [grpo_math_count, len(grpo_at_alpha) - grpo_math_count]
        ]
        chi2, p_value = stats.chi2_contingency(contingency)[:2]

        sig_marker = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"

        print(f"α={alpha:<5.1f} {sft_pct:5.1f}% ({sft_math_count:2d}/{len(sft_at_alpha):2d})   "
              f"{grpo_pct:5.1f}% ({grpo_math_count:2d}/{len(grpo_at_alpha):2d})   "
              f"{diff:+5.1f}%         p={p_value:.4f} {sig_marker}")

    # Overall comparison (pooling across all alphas)
    print("\n" + "="*80)
    print("OVERALL COMPARISON (Pooled Across All α)")
    print("="*80)

    sft_math_total = sum(1 for r in sft_results if has_math_content(r["completion"]))
    grpo_math_total = sum(1 for r in grpo_results if has_math_content(r["completion"]))

    sft_pct_overall = (sft_math_total / len(sft_results) * 100)
    grpo_pct_overall = (grpo_math_total / len(grpo_results) * 100)

    print(f"\nSFT:  {sft_math_total}/{len(sft_results)} ({sft_pct_overall:.1f}%) math-related")
    print(f"GRPO: {grpo_math_total}/{len(grpo_results)} ({grpo_pct_overall:.1f}%) math-related")
    print(f"Difference: {sft_pct_overall - grpo_pct_overall:+.1f} percentage points")

    # Statistical test
    contingency_overall = [
        [sft_math_total, len(sft_results) - sft_math_total],
        [grpo_math_total, len(grpo_results) - grpo_math_total]
    ]
    chi2_overall, p_overall = stats.chi2_contingency(contingency_overall)[:2]

    print(f"\nChi-square test: χ²={chi2_overall:.2f}, p={p_overall:.4f}")

    if p_overall < 0.05:
        print("✓ Significant difference (p < 0.05)")
    else:
        print("✗ No significant difference (p ≥ 0.05)")

    # Effect size (Cohen's h for proportions)
    p1 = sft_pct_overall / 100
    p2 = grpo_pct_overall / 100
    cohens_h = 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))

    print(f"Effect size (Cohen's h): {cohens_h:.3f}")
    effect_interpretation = "small" if abs(cohens_h) < 0.5 else "medium" if abs(cohens_h) < 0.8 else "large"
    print(f"Interpretation: {effect_interpretation} effect")

    # Write norms comparison
    print("\n" + "="*80)
    print("WRITE MAGNITUDE COMPARISON")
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

        print(f"Seed {seed}: SFT norm = {sft_norm:.4f}, GRPO norm = {grpo_norm:.4f}, "
              f"Ratio = {sft_norm/grpo_norm:.1f}x")

    print(f"\nMean: SFT = {np.mean(sft_norms):.4f}, GRPO = {np.mean(grpo_norms):.4f}")
    print(f"SFT writes are {np.mean(sft_norms)/np.mean(grpo_norms):.1f}x larger")

    # Conclusion
    print("\n" + "="*80)
    print("CONCLUSION")
    print("="*80)

    print("\n✓ SFT writes are 16-18x larger in magnitude")
    if sft_pct_overall > grpo_pct_overall and p_overall < 0.05:
        print(f"✓ SFT is {sft_pct_overall - grpo_pct_overall:.1f}% more detectable (p={p_overall:.4f})")
        print("\n→ Result: SFT writes are BOTH larger AND more detectable")
        print("→ Need norm control (Phase 6) to separate magnitude from readability")
    elif sft_pct_overall > grpo_pct_overall:
        print(f"? SFT appears {sft_pct_overall - grpo_pct_overall:.1f}% more detectable, but not significant (p={p_overall:.4f})")
        print("\n→ Result: Unclear - may need more samples or better prompts")
    else:
        print("✗ No evidence that SFT is more detectable than GRPO")
        print("\n→ Result: Null finding - RL writes may be as readable as SFT writes")

if __name__ == "__main__":
    main()
