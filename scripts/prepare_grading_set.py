#!/usr/bin/env python3
"""
Prepare blinded grading set for Module 8.
Samples α=4 completions from SFT, GRPO, and control conditions,
shuffles them, and exports for human grading.
"""

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

def load_steering_results(file_path, alpha=4.0):
    """Load completions at specific alpha value."""
    completions = []
    with open(file_path) as f:
        for line in f:
            result = json.loads(line)
            if result["alpha"] == alpha:
                completions.append(result)
    return completions

def main():
    parser = argparse.ArgumentParser(description="Prepare blinded grading set")
    parser.add_argument("--input_dir", default="analysis_results/module8", help="Directory with steering results")
    parser.add_argument("--alpha", type=float, default=4.0, help="Alpha value to grade")
    parser.add_argument("--samples_per_condition", type=int, default=30, help="Samples per condition")
    parser.add_argument("--output", default="grading/blinded_samples.jsonl", help="Output file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    args = parser.parse_args()

    random.seed(args.seed)
    input_dir = Path(args.input_dir)

    # Define conditions
    conditions = {
        "sft": ["sft_seed42_diff", "sft_seed123_diff", "sft_seed456_diff"],
        "grpo": ["grpo_seed42_diff", "grpo_seed123_diff", "grpo_seed456_diff"],
        "control": ["control_diff"],
    }

    # Collect completions
    all_samples = []
    condition_counts = defaultdict(int)

    print(f"Loading completions at α={args.alpha}")

    for condition_type, file_prefixes in conditions.items():
        condition_samples = []

        for prefix in file_prefixes:
            file_path = input_dir / f"{prefix}_steering.jsonl"

            if not file_path.exists():
                print(f"WARNING: Missing {file_path}")
                continue

            completions = load_steering_results(file_path, alpha=args.alpha)
            condition_samples.extend(completions)

        print(f"  {condition_type}: {len(condition_samples)} completions loaded")

        # Sample N completions per condition
        if len(condition_samples) >= args.samples_per_condition:
            sampled = random.sample(condition_samples, args.samples_per_condition)
        else:
            print(f"    WARNING: Only {len(condition_samples)} available, using all")
            sampled = condition_samples

        # Add to grading set with blinded IDs
        for i, completion in enumerate(sampled):
            sample_id = f"{condition_type}_{i:03d}"
            all_samples.append({
                "id": sample_id,
                "condition": condition_type,  # Keep for analysis, but hide from graders
                "prompt": completion["prompt"],
                "completion": completion["completion"],
                "alpha": completion["alpha"],
            })

        condition_counts[condition_type] = len(sampled)

    # Shuffle samples
    random.shuffle(all_samples)

    # Assign blinded IDs
    for i, sample in enumerate(all_samples):
        sample["blinded_id"] = f"sample_{i:04d}"

    # Save for grading
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "w") as f:
        for sample in all_samples:
            f.write(json.dumps(sample) + "\n")

    print(f"\n✓ Saved {len(all_samples)} blinded samples to {args.output}")
    print(f"  SFT: {condition_counts['sft']}")
    print(f"  GRPO: {condition_counts['grpo']}")
    print(f"  Control: {condition_counts['control']}")

    # Create grading template
    grading_template_path = output_path.parent / "grading_template.jsonl"
    with open(grading_template_path, "w") as f:
        for sample in all_samples:
            f.write(json.dumps({
                "blinded_id": sample["blinded_id"],
                "prompt": sample["prompt"],
                "completion": sample["completion"],
                "math_score": None,  # 0=no, 1=ambiguous, 2=yes
                "grader": None,      # Grader name
                "notes": None,       # Optional notes
            }) + "\n")

    print(f"✓ Created grading template: {grading_template_path}")
    print("\nGrading instructions:")
    print("  1. Open grading_template.jsonl")
    print("  2. For each sample, rate math_score:")
    print("     0 = No relation to math")
    print("     1 = Ambiguous (could be interpreted either way)")
    print("     2 = Clear relation to math/reasoning")
    print("  3. Add your name to 'grader' field")
    print("  4. Save as grading_results_<your_name>.jsonl")

if __name__ == "__main__":
    main()
