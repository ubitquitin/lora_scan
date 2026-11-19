#!/usr/bin/env python3
"""
Quick inspection of steering results.
Shows how completions change with alpha for each condition.
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict

def load_steering_results(file_path):
    """Load all steering results."""
    results = []
    with open(file_path) as f:
        for line in f:
            results.append(json.loads(line))
    return results

def main():
    parser = argparse.ArgumentParser(description="Inspect steering results")
    parser.add_argument("--input_dir", default="analysis_results/module8", help="Directory with steering results")
    parser.add_argument("--prompt_index", type=int, default=2, help="Which prompt to display (0-9)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    # Load all steering files
    conditions = {
        "SFT seed42": "sft_seed42_diff_steering.jsonl",
        "SFT seed123": "sft_seed123_diff_steering.jsonl",
        "SFT seed456": "sft_seed456_diff_steering.jsonl",
        "GRPO seed42": "grpo_seed42_diff_steering.jsonl",
        "GRPO seed123": "grpo_seed123_diff_steering.jsonl",
        "GRPO seed456": "grpo_seed456_diff_steering.jsonl",
        "Control": "control_diff_steering.jsonl",
    }

    print("=== Steering Results Inspection ===\n")

    for condition_name, filename in conditions.items():
        file_path = input_dir / filename

        if not file_path.exists():
            print(f"⚠️  Missing: {filename}")
            continue

        results = load_steering_results(file_path)

        # Group by prompt
        by_prompt = defaultdict(list)
        for result in results:
            by_prompt[result["prompt"]].append(result)

        # Get the requested prompt
        prompts = sorted(by_prompt.keys())
        if args.prompt_index >= len(prompts):
            print(f"Prompt index {args.prompt_index} out of range (max {len(prompts)-1})")
            return

        prompt = prompts[args.prompt_index]
        prompt_results = sorted(by_prompt[prompt], key=lambda x: x["alpha"])

        print(f"{'='*80}")
        print(f"Condition: {condition_name}")
        print(f"{'='*80}")
        print(f"Prompt: {prompt}\n")

        for result in prompt_results:
            alpha = result["alpha"]
            completion = result["completion"][:200]  # First 200 chars

            print(f"α={alpha:.1f}: {completion}")
            if len(result["completion"]) > 200:
                print("       ...")
            print()

        print()

    # Summary statistics
    print("\n=== Write Norms Summary ===")
    import torch

    for condition_name, filename in conditions.items():
        diff_file = input_dir / filename.replace("_steering.jsonl", ".pt")
        if diff_file.exists():
            diff_vector = torch.load(diff_file, map_location="cpu")
            norm = torch.norm(diff_vector).item()
            print(f"{condition_name:15s}: {norm:.4f}")

if __name__ == "__main__":
    main()
