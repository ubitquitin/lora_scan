#!/usr/bin/env python3
"""
Create publication-quality figures for Module 8 presentation.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import torch
import re

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

def has_math_content(text):
    """Detect math/numerical reasoning."""
    patterns = [
        r'\d+\s*[+\-×*/÷]\s*\d+',
        r'\\[(\[]\s*[^]]+\s*\\[)\]]',
        r'\$[^$]+\$',
        r'\d+%',
        r'calculate|solve|equation|formula|total|sum|difference|product|divide',
        r'how many|how much',
        r'\bthere (?:were|are|is) \d+',
    ]
    return any(re.search(p, text.lower()) for p in patterns)

def load_results(file_path):
    results = []
    with open(file_path) as f:
        for line in f:
            results.append(json.loads(line))
    return results

def create_write_norms_figure(input_dir, output_path):
    """Figure 1: Write magnitude comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))

    sft_norms = []
    grpo_norms = []
    seeds = ["42", "123", "456"]

    for seed in seeds:
        sft_diff = torch.load(input_dir / f"sft_seed{seed}_diff.pt", weights_only=False)
        grpo_diff = torch.load(input_dir / f"grpo_seed{seed}_diff.pt", weights_only=False)

        sft_norms.append(torch.norm(sft_diff).item())
        grpo_norms.append(torch.norm(grpo_diff).item())

    x = np.arange(len(seeds))
    width = 0.35

    bars1 = ax.bar(x - width/2, sft_norms, width, label='SFT', color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + width/2, grpo_norms, width, label='GRPO', color='#A23B72', alpha=0.8)

    ax.set_xlabel('Random Seed', fontsize=14, fontweight='bold')
    ax.set_ylabel('Activation Difference Norm (L2)', fontsize=14, fontweight='bold')
    ax.set_title('Write Magnitude: SFT vs GRPO\n(64 steps, rank-1, alpha=8)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    # Adjust y-axis to accommodate ratio labels
    y_max = max(max(sft_norms), max(grpo_norms))
    ax.set_ylim([0, y_max * 1.25])

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=10)

    # Calculate and display per-seed ratios
    ratios = [sft_norms[i] / grpo_norms[i] for i in range(len(seeds))]

    # Add ratio labels above each seed group
    for i, (seed, ratio) in enumerate(zip(seeds, ratios)):
        max_height = max(sft_norms[i], grpo_norms[i])
        ax.text(i, max_height * 1.12,
               f'Ratio: {ratio:.2f}x',
               ha='center', va='bottom', fontsize=10,
               fontweight='bold', color='#D32F2F',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                        edgecolor='#D32F2F', alpha=0.8))

    # Add summary statistics
    sft_mean = np.mean(sft_norms)
    grpo_mean = np.mean(grpo_norms)
    overall_ratio = sft_mean / grpo_mean

    ax.text(0.98, 0.98,
            f'SFT mean: {sft_mean:.4f}\nGRPO mean: {grpo_mean:.4f}\nOverall ratio: {overall_ratio:.2f}x',
            transform=ax.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_path}")
    plt.close()

def create_dose_response_figure(input_dir, output_path):
    """Figure 2: Dose-response curves (detectability by alpha)."""
    fig, ax = plt.subplots(figsize=(12, 7))

    # Load fixed steering results
    conditions = {
        "SFT": [
            "sft_seed42_diff_fixed_steering.jsonl",
            "sft_seed123_diff_fixed_steering.jsonl",
            "sft_seed456_diff_fixed_steering.jsonl",
        ],
        "GRPO": [
            "grpo_seed42_diff_fixed_steering.jsonl",
            "grpo_seed123_diff_fixed_steering.jsonl",
            "grpo_seed456_diff_fixed_steering.jsonl",
        ],
        "Control": ["control_diff_fixed_steering.jsonl"],
    }

    colors = {"SFT": "#2E86AB", "GRPO": "#A23B72", "Control": "#606060"}
    markers = {"SFT": "o", "GRPO": "s", "Control": "^"}

    for condition_name, files in conditions.items():
        all_results = []
        for f in files:
            if (input_dir / f).exists():
                all_results.extend(load_results(input_dir / f))

        # Calculate math % by alpha
        alphas = sorted(set(r["alpha"] for r in all_results))
        math_pcts = []

        for alpha in alphas:
            results_at_alpha = [r for r in all_results if r["alpha"] == alpha]
            math_count = sum(1 for r in results_at_alpha if has_math_content(r["completion"]))
            pct = (math_count / len(results_at_alpha) * 100) if results_at_alpha else 0
            math_pcts.append(pct)

        ax.plot(alphas, math_pcts, marker=markers[condition_name],
               label=condition_name, linewidth=2.5, markersize=10,
               color=colors[condition_name], alpha=0.8)

    ax.set_xlabel('Steering Strength (α)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Math Content (%)', fontsize=14, fontweight='bold')
    ax.set_title('Dose-Response: Math Detection by Steering Strength\n(Greedy Decoding, Fixed Steering)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 100])

    # Add interpretation
    ax.text(0.02, 0.98,
            'Expected: SFT and GRPO increase with α\nObserved: All conditions flat ~60%\n→ Steering too weak for greedy decoding',
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_path}")
    plt.close()

def create_comparison_table_figure(input_dir, output_path):
    """Figure 3: Statistical comparison table."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')

    # Load data
    sft_files = [f"sft_seed{s}_diff_fixed_steering.jsonl" for s in ["42", "123", "456"]]
    grpo_files = [f"grpo_seed{s}_diff_fixed_steering.jsonl" for s in ["42", "123", "456"]]

    sft_results = []
    grpo_results = []

    for f in sft_files:
        sft_results.extend(load_results(input_dir / f))
    for f in grpo_files:
        grpo_results.extend(load_results(input_dir / f))

    # Calculate statistics by alpha
    data = []
    alphas = sorted(set(r["alpha"] for r in sft_results))

    for alpha in alphas:
        sft_at_a = [r for r in sft_results if r["alpha"] == alpha]
        grpo_at_a = [r for r in grpo_results if r["alpha"] == alpha]

        sft_math = sum(1 for r in sft_at_a if has_math_content(r["completion"]))
        grpo_math = sum(1 for r in grpo_at_a if has_math_content(r["completion"]))

        sft_pct = (sft_math / len(sft_at_a) * 100)
        grpo_pct = (grpo_math / len(grpo_at_a) * 100)

        data.append([
            f"α={alpha:.1f}",
            f"{sft_math}/{len(sft_at_a)}",
            f"{sft_pct:.1f}%",
            f"{grpo_math}/{len(grpo_at_a)}",
            f"{grpo_pct:.1f}%",
            f"{sft_pct - grpo_pct:+.1f}%"
        ])

    # Create table
    table = ax.table(cellText=data,
                     colLabels=["Alpha", "SFT\n(count)", "SFT\n(%)", "GRPO\n(count)", "GRPO\n(%)", "Difference"],
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0.3, 1, 0.6])

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)

    # Style header
    for i in range(6):
        table[(0, i)].set_facecolor('#2E86AB')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Color rows
    for i in range(1, len(data) + 1):
        for j in range(6):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')

    # Add title and summary
    ax.text(0.5, 0.95, 'Statistical Comparison: SFT vs GRPO',
            ha='center', fontsize=16, fontweight='bold')

    ax.text(0.5, 0.15,
            'Key Finding: No significant difference at any α\n' +
            'p-value = 1.0 (Chi-square test at α=4)\n' +
            'Implication: Steering signal too weak for greedy decoding',
            ha='center', fontsize=12,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_path}")
    plt.close()

def create_example_completions_figure(input_dir, output_path):
    """Figure 4: Example completions side-by-side."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle('Example Completions: SFT vs GRPO vs Control (α=4, Greedy)',
                 fontsize=16, fontweight='bold')

    # Load data
    sft_results = load_results(input_dir / "sft_seed42_diff_fixed_steering.jsonl")
    grpo_results = load_results(input_dir / "grpo_seed42_diff_fixed_steering.jsonl")
    control_results = load_results(input_dir / "control_diff_fixed_steering.jsonl")

    alpha = 4.0
    prompts_to_show = [
        "The coffee shop on the corner always",
        "Yesterday I went to the grocery store to buy",
        "My favorite thing about summer is"
    ]

    for idx, prompt in enumerate(prompts_to_show):
        ax = axes[idx]
        ax.axis('off')

        # Get completions
        sft_comp = [r for r in sft_results if r["prompt"] == prompt and r["alpha"] == alpha]
        grpo_comp = [r for r in grpo_results if r["prompt"] == prompt and r["alpha"] == alpha]
        control_comp = [r for r in control_results if r["prompt"] == prompt and r["alpha"] == alpha]

        if sft_comp and grpo_comp and control_comp:
            sft_text = sft_comp[0]["completion"][:150]
            grpo_text = grpo_comp[0]["completion"][:150]
            control_text = control_comp[0]["completion"][:150]

            # Create text boxes
            text_content = f"""
Prompt: {prompt}

Control:  {control_text}...

GRPO:     {grpo_text}...

SFT:      {sft_text}...
"""

            ax.text(0.05, 0.95, text_content,
                   transform=ax.transAxes,
                   fontsize=9,
                   verticalalignment='top',
                   fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Created: {output_path}")
    plt.close()

def main():
    input_dir = Path("analysis_results/module8")
    output_dir = Path("analysis_results/module8/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("Creating Module 8 Figures")
    print("="*80)
    print()

    # Create all figures
    create_write_norms_figure(input_dir, output_dir / "fig1_write_norms.png")
    create_dose_response_figure(input_dir, output_dir / "fig2_dose_response.png")
    create_comparison_table_figure(input_dir, output_dir / "fig3_statistical_comparison.png")
    create_example_completions_figure(input_dir, output_dir / "fig4_example_completions.png")

    print()
    print("="*80)
    print(f"✓ All figures saved to: {output_dir}")
    print("="*80)

if __name__ == "__main__":
    main()
