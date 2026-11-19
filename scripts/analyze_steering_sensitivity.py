#!/usr/bin/env python3
"""
Analyze steering experiment results.
Computes steering sensitivity (slope) for each model.
"""

import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def compute_sensitivity(alphas, lengths):
    """Compute linear sensitivity (slope of alpha vs length)."""
    # Fit line: length = sensitivity * alpha + baseline
    coeffs = np.polyfit(alphas, lengths, 1)
    sensitivity = coeffs[0]  # Slope
    baseline = coeffs[1]     # Intercept
    return sensitivity, baseline

def main():
    print("=" * 80)
    print("STEERING SENSITIVITY ANALYSIS")
    print("=" * 80)
    print()

    # Load results
    results_file = Path("analysis_results/steering_experiments.json")
    if not results_file.exists():
        print(f"❌ Results not found: {results_file}")
        print("   Run: python scripts/run_all_steering_experiments.py")
        return

    with open(results_file) as f:
        data = json.load(f)

    # Analyze each category
    sensitivities = {}

    for category, models in data.items():
        print(f"\n{category}")
        print("-" * 80)

        category_sens = {}

        for model_name, prompts in models.items():
            # Aggregate across all prompts
            all_alphas = []
            all_lengths = []

            for prompt_key, prompt_data in prompts.items():
                for alpha_key, alpha_data in prompt_data["results"].items():
                    alpha = float(alpha_key.split("_")[1])
                    length = alpha_data["avg_length"]
                    all_alphas.append(alpha)
                    all_lengths.append(length)

            # Compute sensitivity
            sensitivity, baseline = compute_sensitivity(all_alphas, all_lengths)

            category_sens[model_name] = {
                "sensitivity": sensitivity,
                "baseline": baseline,
                "alphas": all_alphas,
                "lengths": all_lengths
            }

            print(f"  {model_name:20s} sensitivity={sensitivity:+.3f} words/α  "
                  f"baseline={baseline:.1f} words")

        sensitivities[category] = category_sens

    print()
    print("=" * 80)
    print("COMPARISON")
    print("=" * 80)
    print()

    # Compare SFT vs GRPO sensitivity
    for category in sensitivities:
        print(f"\n{category}:")

        models = sensitivities[category]
        sft_models = [k for k in models.keys() if "SFT" in k]
        grpo_models = [k for k in models.keys() if "GRPO" in k]

        if sft_models and grpo_models:
            sft_sens = models[sft_models[0]]["sensitivity"]
            grpo_sens = models[grpo_models[0]]["sensitivity"]

            ratio = abs(sft_sens) / abs(grpo_sens) if grpo_sens != 0 else float('inf')

            print(f"  SFT sensitivity:  {sft_sens:+.3f}")
            print(f"  GRPO sensitivity: {grpo_sens:+.3f}")
            print(f"  Ratio: {ratio:.2f}x")

            if ratio > 1.5:
                print(f"  → SFT is {ratio:.1f}x MORE sensitive to steering")
            elif ratio < 0.67:
                print(f"  → GRPO is {1/ratio:.1f}x MORE sensitive to steering")
            else:
                print(f"  → Similar steering sensitivity")

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for idx, (category, models) in enumerate(sensitivities.items()):
        ax = axes[idx]

        for model_name, data in models.items():
            # Aggregate by alpha
            alpha_dict = {}
            for alpha, length in zip(data["alphas"], data["lengths"]):
                if alpha not in alpha_dict:
                    alpha_dict[alpha] = []
                alpha_dict[alpha].append(length)

            alphas = sorted(alpha_dict.keys())
            mean_lengths = [np.mean(alpha_dict[a]) for a in alphas]
            std_lengths = [np.std(alpha_dict[a]) for a in alphas]

            # Plot
            color = 'blue' if 'SFT' in model_name else 'red'
            linestyle = '-' if 'distilled' not in model_name else '--'

            ax.errorbar(alphas, mean_lengths, yerr=std_lengths,
                       marker='o', label=model_name, color=color,
                       linestyle=linestyle, capsize=5, alpha=0.7)

        ax.set_xlabel("Steering Strength (α)", fontsize=12)
        ax.set_ylabel("Completion Length (words)", fontsize=12)
        ax.set_title(category, fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_plot = Path("analysis_results/steering_sensitivity_plot.png")
    plt.savefig(output_plot, dpi=300, bbox_inches='tight')
    print()
    print(f"✓ Saved plot to: {output_plot}")

    # Save summary
    summary = {
        "sensitivities": {
            cat: {model: {"sensitivity": data["sensitivity"], "baseline": data["baseline"]}
                  for model, data in models.items()}
            for cat, models in sensitivities.items()
        }
    }

    summary_file = Path("analysis_results/steering_sensitivity_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"✓ Saved summary to: {summary_file}")
    print()

if __name__ == "__main__":
    main()
