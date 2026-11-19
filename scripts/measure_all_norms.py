#!/usr/bin/env python3
"""
Measure adapter norms for all models (original + distilled).
This is the KEY measurement for the distillation study.
"""

import torch
import json
from pathlib import Path
from safetensors.torch import load_file

def measure_adapter_norm(adapter_path):
    """Compute L2 norm of all adapter weights."""
    adapter_path = Path(adapter_path)

    # Load adapter weights
    if (adapter_path / "adapter_model.safetensors").exists():
        weights = load_file(adapter_path / "adapter_model.safetensors")
    else:
        weights = torch.load(adapter_path / "adapter_model.bin")

    # Compute total L2 norm across all parameters
    total_norm = 0.0
    param_count = 0

    for name, param in weights.items():
        param_norm = torch.norm(param.float(), p=2).item()
        total_norm += param_norm ** 2
        param_count += param.numel()

    total_norm = total_norm ** 0.5

    return {
        "total_norm": total_norm,
        "param_count": param_count,
        "avg_norm_per_param": total_norm / (param_count ** 0.5)
    }

def main():
    print("=" * 80)
    print("ADAPTER NORM MEASUREMENT")
    print("=" * 80)
    print()

    # Define all adapters to measure
    adapters = {
        "Original 1.5B Models": {
            "SFT (seed42)": "b0_adapters/runs/fe922ae54b/checkpoint",
            "GRPO (seed42)": "b0_adapters/runs/7134f66f6e/checkpoint",
        },
        "Distilled 0.5B Models": {
            "SFT distilled": "distilled_adapters/runs/distill_sft_seed42/checkpoint",
            "GRPO distilled": "distilled_adapters/runs/distill_grpo_seed42/checkpoint",
        }
    }

    results = {}

    for category, models in adapters.items():
        print(f"\n{category}")
        print("-" * 80)

        category_results = {}

        for name, path in models.items():
            path = Path(path)
            if not path.exists():
                print(f"  {name:20s} ⚠️  NOT FOUND: {path}")
                continue

            try:
                stats = measure_adapter_norm(path)
                category_results[name] = stats

                print(f"  {name:20s} norm={stats['total_norm']:.4f}  "
                      f"params={stats['param_count']:,}  "
                      f"avg={stats['avg_norm_per_param']:.6f}")
            except Exception as e:
                print(f"  {name:20s} ❌ ERROR: {e}")

        results[category] = category_results

    print()
    print("=" * 80)
    print("RATIO ANALYSIS")
    print("=" * 80)
    print()

    # Original ratio (1.5B)
    if "SFT (seed42)" in results["Original 1.5B Models"] and \
       "GRPO (seed42)" in results["Original 1.5B Models"]:
        sft_orig = results["Original 1.5B Models"]["SFT (seed42)"]["total_norm"]
        grpo_orig = results["Original 1.5B Models"]["GRPO (seed42)"]["total_norm"]
        ratio_orig = sft_orig / grpo_orig

        print(f"Original 1.5B Models:")
        print(f"  SFT norm:  {sft_orig:.4f}")
        print(f"  GRPO norm: {grpo_orig:.4f}")
        print(f"  Ratio:     {ratio_orig:.2f}x  ← Your original finding")
        print()

    # Distilled ratio (0.5B)
    if "SFT distilled" in results["Distilled 0.5B Models"] and \
       "GRPO distilled" in results["Distilled 0.5B Models"]:
        sft_dist = results["Distilled 0.5B Models"]["SFT distilled"]["total_norm"]
        grpo_dist = results["Distilled 0.5B Models"]["GRPO distilled"]["total_norm"]
        ratio_dist = sft_dist / grpo_dist

        print(f"Distilled 0.5B Models:")
        print(f"  SFT norm:  {sft_dist:.4f}")
        print(f"  GRPO norm: {grpo_dist:.4f}")
        print(f"  Ratio:     {ratio_dist:.2f}x  ← After distillation")
        print()

        # Comparison
        if ratio_orig and ratio_dist:
            change = ((ratio_dist - ratio_orig) / ratio_orig) * 100
            print(f"Ratio Change: {change:+.1f}%")
            print()

            if abs(change) < 20:
                print("✓ PRESERVED: Distillation maintained the ratio!")
            elif change > 20:
                print("↑ AMPLIFIED: Distillation increased the ratio!")
            else:
                print("↓ COMPRESSED: Distillation decreased the ratio!")

    # Save results
    output_file = Path("analysis_results/adapter_norms_comparison.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print()
    print(f"✓ Saved detailed results to: {output_file}")
    print()

if __name__ == "__main__":
    main()
