#!/usr/bin/env python3
"""
Quick verification of steering bug.
Tests if control (zero vector) produces different outputs as alpha increases.
If yes → bug (temperature noise). If no → steering works correctly.
"""

import torch
import argparse
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--diff", default="analysis_results/module8/control_diff.pt")
    parser.add_argument("--temperature", type=float, default=0.0, help="Use 0.0 to remove noise")
    parser.add_argument("--alphas", default="0,2,4,8")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--n_runs", type=int, default=5, help="Repeat each alpha this many times")
    args = parser.parse_args()

    # Load model
    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model.eval()

    # Load control diff (should be zero)
    print(f"\nLoading diff: {args.diff}")
    diff_vec = torch.load(args.diff, map_location="cpu", weights_only=False)
    if diff_vec.dim() == 1:
        diff_vec = diff_vec.unsqueeze(0)

    diff_norm = torch.norm(diff_vec).item()
    print(f"Diff vector norm: {diff_norm:.6f}")

    if diff_norm > 0.001:
        print("⚠️  WARNING: Control diff is not zero! Expected ~0.0")
    else:
        print("✓ Control diff is zero (as expected)")

    # Parse alphas
    alphas = [float(a.strip()) for a in args.alphas.split(",")]

    print(f"\nTest configuration:")
    print(f"  Prompt: '{args.prompt}'")
    print(f"  Alphas: {alphas}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Runs per alpha: {args.n_runs}")
    print(f"\nGenerating...")

    # Generate with steering
    results = []

    for alpha in alphas:
        for run in range(args.n_runs):
            # Prepare hook if alpha > 0
            if alpha > 0:
                hook_vec = (diff_vec * alpha).to(model.device).to(model.dtype)

                def steering_hook(module, input, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    steered = hidden + hook_vec
                    return (steered,) + output[1:] if isinstance(output, tuple) else steered

                handle = model.model.layers[-1].register_forward_hook(steering_hook)

            # Generate
            inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    temperature=args.temperature if args.temperature > 0 else None,
                    do_sample=args.temperature > 0,
                    pad_token_id=tokenizer.pad_token_id,
                )

            completion = tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Remove prompt
            if completion.startswith(args.prompt):
                completion = completion[len(args.prompt):].strip()

            results.append({
                "alpha": alpha,
                "run": run,
                "completion": completion,
                "length": len(completion.split()),
            })

            # Remove hook
            if alpha > 0:
                handle.remove()

    # Analysis
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)

    # Group by alpha
    from collections import defaultdict
    by_alpha = defaultdict(list)
    for r in results:
        by_alpha[r["alpha"]].append(r)

    print("\nCompletion lengths:")
    for alpha in alphas:
        runs = by_alpha[alpha]
        lengths = [r["length"] for r in runs]
        mean_len = sum(lengths) / len(lengths)
        std_len = (sum((x - mean_len)**2 for x in lengths) / len(lengths)) ** 0.5

        print(f"  α={alpha:4.1f}: {mean_len:5.1f} ± {std_len:4.1f} words")

    print("\nFirst completion for each alpha:")
    for alpha in alphas:
        first = by_alpha[alpha][0]
        print(f"\n  α={alpha:.1f}: {first['completion'][:100]}...")

    # Check variance
    print("\n" + "="*80)
    print("BUG CHECK")
    print("="*80)

    baseline_runs = by_alpha[0.0]
    baseline_completions = [r["completion"] for r in baseline_runs]

    # Check if all baseline completions are identical
    if len(set(baseline_completions)) == 1:
        print("✓ PASS: α=0 produces identical outputs (greedy decoding working)")
    else:
        print(f"❌ FAIL: α=0 produces {len(set(baseline_completions))} different outputs")
        print("  → Temperature > 0 is adding noise")

    # Check if completions change with alpha (they shouldn't for zero vector)
    if diff_norm < 0.001:  # Zero vector
        all_completions = [r["completion"] for r in results]
        if args.temperature == 0.0 and len(set(all_completions)) == 1:
            print("✓ PASS: Zero vector + greedy → no steering effect")
        else:
            unique_per_alpha = {a: len(set([r["completion"] for r in by_alpha[a]])) for a in alphas}
            print(f"⚠️  WARNING: Outputs vary across alphas: {unique_per_alpha}")
            if args.temperature > 0:
                print("  → This is expected with temperature > 0")
            else:
                print("  → This suggests a steering bug!")

    # Save results
    output_file = "steering_verification_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Saved detailed results to {output_file}")

if __name__ == "__main__":
    main()
