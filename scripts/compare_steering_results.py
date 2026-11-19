#!/usr/bin/env python3
"""
Compare steering results across SFT, GRPO, and Control.
Shows dose-response relationship and detectability.
"""

import argparse
import json
import re
from pathlib import Path
from collections import defaultdict

def has_math_content(text):
    """Detect if text contains math/numerical reasoning."""
    # Math indicators
    patterns = [
        r'\d+\s*[+\-×*/÷]\s*\d+',  # Arithmetic operations
        r'\\[(\[]\s*[^]]+\s*\\[)\]]',  # LaTeX math
        r'\$[^$]+\$',  # Inline math
        r'\d+%',  # Percentages
        r'calculate|solve|equation|formula|total|sum|difference|product',  # Math keywords
        r'how many|how much',  # Word problem phrases
        r'\bthere (?:were|are) \d+',  # Counting constructions
        r'if .* then',  # Conditional reasoning
    ]

    text_lower = text.lower()
    for pattern in patterns:
        if re.search(pattern, text_lower):
            return True
    return False

def load_steering_results(file_path):
    """Load steering results."""
    results = []
    with open(file_path) as f:
        for line in f:
            results.append(json.loads(line))
    return results

def main():
    parser = argparse.ArgumentParser(description="Compare steering results")
    parser.add_argument("--input_dir", default="analysis_results/module8", help="Directory with steering results")
    parser.add_argument("--prompt", type=str, default=None, help="Specific prompt to analyze (or None for all)")
    parser.add_argument("--alpha", type=float, default=4.0, help="Alpha value to compare")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    # Load all neutral steering results
    conditions = {
        "SFT": [
            "sft_seed42_diff_neutral_steering.jsonl",
            "sft_seed123_diff_neutral_steering.jsonl",
            "sft_seed456_diff_neutral_steering.jsonl",
        ],
        "GRPO": [
            "grpo_seed42_diff_neutral_steering.jsonl",
            "grpo_seed123_diff_neutral_steering.jsonl",
            "grpo_seed456_diff_neutral_steering.jsonl",
        ],
        "Control": [
            "control_diff_neutral_steering.jsonl",
        ],
    }

    print("=== Module 8: Steering Comparison ===\n")

    # 1. Dose-response: Math frequency by alpha
    print("1. DOSE-RESPONSE: Math Frequency by Alpha\n")

    for condition_name, files in conditions.items():
        all_results = []
        for filename in files:
            file_path = input_dir / filename
            if file_path.exists():
                all_results.extend(load_steering_results(file_path))

        # Group by alpha
        by_alpha = defaultdict(list)
        for result in all_results:
            by_alpha[result["alpha"]].append(result)

        print(f"{condition_name}:")
        for alpha in sorted(by_alpha.keys()):
            results = by_alpha[alpha]
            math_count = sum(1 for r in results if has_math_content(r["completion"]))
            total = len(results)
            pct = (math_count / total * 100) if total > 0 else 0
            print(f"  α={alpha:.1f}: {math_count:3d}/{total:3d} ({pct:5.1f}%) contain math")
        print()

    # 2. Compare specific examples
    print(f"\n2. EXAMPLES AT α={args.alpha}\n")

    # Load all results at this alpha
    all_by_condition = {}
    for condition_name, files in conditions.items():
        all_results = []
        for filename in files:
            file_path = input_dir / filename
            if file_path.exists():
                results = load_steering_results(file_path)
                all_results.extend([r for r in results if r["alpha"] == args.alpha])
        all_by_condition[condition_name] = all_results

    # Group by prompt
    prompts = sorted(set(r["prompt"] for results in all_by_condition.values() for r in results))

    if args.prompt:
        # Show specific prompt
        prompts = [p for p in prompts if args.prompt.lower() in p.lower()]

    for prompt in prompts[:5]:  # Show first 5 prompts
        print(f"{'='*80}")
        print(f"Prompt: {prompt}")
        print(f"{'='*80}\n")

        for condition_name in ["Control", "GRPO", "SFT"]:
            results = [r for r in all_by_condition[condition_name] if r["prompt"] == prompt]

            if results:
                # Show first completion for this condition
                completion = results[0]["completion"][:200]
                has_math = has_math_content(results[0]["completion"])
                math_marker = "🔢 MATH" if has_math else "📝 TEXT"

                print(f"{condition_name:8s} {math_marker}: {completion}...")
                if len(results[0]["completion"]) > 200:
                    print(" " * 24 + "(...)")
                print()

        print()

    # 3. Statistical summary
    print("\n3. STATISTICAL SUMMARY\n")

    for condition_name, files in conditions.items():
        all_results = []
        for filename in files:
            file_path = input_dir / filename
            if file_path.exists():
                all_results.extend(load_steering_results(file_path))

        # Filter to specific alpha
        results_at_alpha = [r for r in all_results if r["alpha"] == args.alpha]

        if results_at_alpha:
            math_count = sum(1 for r in results_at_alpha if has_math_content(r["completion"]))
            total = len(results_at_alpha)
            pct = (math_count / total * 100) if total > 0 else 0

            print(f"{condition_name:8s} at α={args.alpha}: {math_count:3d}/{total:3d} ({pct:5.1f}%) math-related")

    print("\n" + "="*80)
    print("Key Question: Is SFT math% > GRPO math% > Control math%?")
    print("="*80)

if __name__ == "__main__":
    main()
