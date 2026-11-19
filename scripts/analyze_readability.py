#!/usr/bin/env python3
"""
Statistical analysis for Module 8 grading results.
Computes detectability differences between SFT, GRPO, and control.
"""

import argparse
import json
import numpy as np
from pathlib import Path
from scipy import stats
from collections import defaultdict

def load_grading_results(file_path):
    """Load grading results."""
    results = []
    with open(file_path) as f:
        for line in f:
            results.append(json.loads(line))
    return results

def load_blinded_samples(file_path):
    """Load blinded samples to get ground truth conditions."""
    samples = {}
    with open(file_path) as f:
        for line in f:
            sample = json.loads(line)
            samples[sample["blinded_id"]] = sample
    return samples

def main():
    parser = argparse.ArgumentParser(description="Analyze Module 8 grading results")
    parser.add_argument("--grading_results", required=True, nargs="+", help="Grading result files")
    parser.add_argument("--blinded_samples", default="grading/blinded_samples.jsonl", help="Blinded samples file")
    parser.add_argument("--output", default="analysis_results/module8/statistical_analysis.json", help="Output file")
    args = parser.parse_args()

    # Load blinded samples (ground truth)
    print(f"Loading ground truth: {args.blinded_samples}")
    ground_truth = load_blinded_samples(args.blinded_samples)

    # Load grading results from all graders
    all_grades = defaultdict(list)
    graders = []

    for grading_file in args.grading_results:
        print(f"Loading grades: {grading_file}")
        results = load_grading_results(grading_file)

        grader = None
        for result in results:
            if result.get("grader"):
                grader = result["grader"]
                break

        if grader:
            graders.append(grader)
        else:
            graders.append(Path(grading_file).stem)

        for result in results:
            blinded_id = result["blinded_id"]
            score = result.get("math_score")

            if score is not None:
                all_grades[blinded_id].append(score)

    print(f"Loaded grades from {len(graders)} grader(s)")
    print(f"Graded {len(all_grades)} samples")

    # Aggregate scores (mean across graders)
    aggregated_scores = {}
    for blinded_id, scores in all_grades.items():
        aggregated_scores[blinded_id] = np.mean(scores)

    # Group by condition
    condition_scores = defaultdict(list)
    for blinded_id, score in aggregated_scores.items():
        if blinded_id in ground_truth:
            condition = ground_truth[blinded_id]["condition"]
            condition_scores[condition].append(score)

    # Print summary
    print("\n=== Grading Summary ===")
    for condition in ["sft", "grpo", "control"]:
        scores = condition_scores[condition]
        if scores:
            print(f"{condition.upper():8s}: n={len(scores):3d}, mean={np.mean(scores):.3f}, std={np.std(scores):.3f}")

    # Statistical tests
    sft_scores = np.array(condition_scores["sft"])
    grpo_scores = np.array(condition_scores["grpo"])
    control_scores = np.array(condition_scores["control"])

    results = {}

    # SFT vs Control
    if len(sft_scores) > 0 and len(control_scores) > 0:
        stat, p_val = stats.mannwhitneyu(sft_scores, control_scores, alternative="greater")
        cohen_d = (np.mean(sft_scores) - np.mean(control_scores)) / np.sqrt(
            (np.std(sft_scores)**2 + np.std(control_scores)**2) / 2
        )
        results["sft_vs_control"] = {
            "statistic": float(stat),
            "p_value": float(p_val),
            "cohen_d": float(cohen_d),
            "sft_mean": float(np.mean(sft_scores)),
            "control_mean": float(np.mean(control_scores)),
            "interpretation": "SFT > Control" if p_val < 0.05 else "No difference"
        }
        print(f"\nSFT vs Control:")
        print(f"  Mann-Whitney U: {stat:.2f}, p={p_val:.4f}")
        print(f"  Cohen's d: {cohen_d:.3f}")
        print(f"  Interpretation: {results['sft_vs_control']['interpretation']}")

    # GRPO vs Control
    if len(grpo_scores) > 0 and len(control_scores) > 0:
        stat, p_val = stats.mannwhitneyu(grpo_scores, control_scores, alternative="greater")
        cohen_d = (np.mean(grpo_scores) - np.mean(control_scores)) / np.sqrt(
            (np.std(grpo_scores)**2 + np.std(control_scores)**2) / 2
        )
        results["grpo_vs_control"] = {
            "statistic": float(stat),
            "p_value": float(p_val),
            "cohen_d": float(cohen_d),
            "grpo_mean": float(np.mean(grpo_scores)),
            "control_mean": float(np.mean(control_scores)),
            "interpretation": "GRPO > Control" if p_val < 0.05 else "No difference"
        }
        print(f"\nGRPO vs Control:")
        print(f"  Mann-Whitney U: {stat:.2f}, p={p_val:.4f}")
        print(f"  Cohen's d: {cohen_d:.3f}")
        print(f"  Interpretation: {results['grpo_vs_control']['interpretation']}")

    # SFT vs GRPO
    if len(sft_scores) > 0 and len(grpo_scores) > 0:
        stat, p_val = stats.mannwhitneyu(sft_scores, grpo_scores, alternative="greater")
        cohen_d = (np.mean(sft_scores) - np.mean(grpo_scores)) / np.sqrt(
            (np.std(sft_scores)**2 + np.std(grpo_scores)**2) / 2
        )
        results["sft_vs_grpo"] = {
            "statistic": float(stat),
            "p_value": float(p_val),
            "cohen_d": float(cohen_d),
            "sft_mean": float(np.mean(sft_scores)),
            "grpo_mean": float(np.mean(grpo_scores)),
            "interpretation": "SFT > GRPO" if p_val < 0.05 else "No difference"
        }
        print(f"\nSFT vs GRPO:")
        print(f"  Mann-Whitney U: {stat:.2f}, p={p_val:.4f}")
        print(f"  Cohen's d: {cohen_d:.3f}")
        print(f"  Interpretation: {results['sft_vs_grpo']['interpretation']}")

    # Inter-rater reliability (if multiple graders)
    if len(graders) > 1:
        # Compute Krippendorff's alpha or simple correlation
        print(f"\nInter-rater reliability:")
        print(f"  {len(graders)} graders")
        # TODO: Add proper inter-rater reliability calculation

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Saved results to {args.output}")

    # Summary
    print("\n=== Summary ===")
    if "sft_vs_control" in results and results["sft_vs_control"]["p_value"] < 0.05:
        print("✓ SFT writes are detectable (p < 0.05)")
    else:
        print("✗ SFT writes not significantly detectable")

    if "grpo_vs_control" in results and results["grpo_vs_control"]["p_value"] < 0.05:
        print("✓ GRPO writes are detectable (p < 0.05)")
    else:
        print("✗ GRPO writes not significantly detectable")

    if "sft_vs_grpo" in results:
        if results["sft_vs_grpo"]["p_value"] < 0.05:
            print("✓ SFT writes are MORE detectable than GRPO (p < 0.05)")
        else:
            print("✗ No significant difference between SFT and GRPO detectability")

if __name__ == "__main__":
    main()
