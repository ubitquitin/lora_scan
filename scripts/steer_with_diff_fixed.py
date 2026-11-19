#!/usr/bin/env python3
"""
Fixed steering script for Module 8.
Properly handles alpha=0 baseline (no hook registered).
"""

import argparse
import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import sys

class ActivationSteeringHook:
    """Hook to add steering vector to activations."""
    def __init__(self, steering_vector, alpha):
        self.steering_vector = steering_vector
        self.alpha = alpha

    def __call__(self, module, input, output):
        """Add steering to last hidden state."""
        if isinstance(output, tuple):
            hidden_states = output[0]
        else:
            hidden_states = output

        # Steering vector shape: (1, hidden_dim)
        # Hidden states shape: (batch, seq_len, hidden_dim)
        # Add steering to all positions (broadcast)
        steered = hidden_states + self.alpha * self.steering_vector.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype
        )

        if isinstance(output, tuple):
            return (steered,) + output[1:]
        return steered

def load_model_and_tokenizer(model_id, load_in_4bit=True):
    """Load base model for steering."""
    model_kwargs = {
        "trust_remote_code": False,
        "device_map": "auto",
    }

    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer

def generate_baseline(model, tokenizer, prompts, max_new_tokens=128, temperature=0.7):
    """Generate without any steering (true baseline)."""
    results = []

    for prompt in tqdm(prompts, desc="Baseline (α=0)"):
        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=tokenizer.pad_token_id,
                )

            completion = tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Remove prompt
            if completion.startswith(prompt):
                completion = completion[len(prompt):].strip()

            results.append({
                "prompt": prompt,
                "alpha": 0.0,
                "completion": completion,
            })

        except Exception as e:
            print(f"Error with prompt '{prompt[:50]}...': {e}", file=sys.stderr)
            results.append({
                "prompt": prompt,
                "alpha": 0.0,
                "completion": f"ERROR: {str(e)}",
            })

    return results

def generate_with_steering(model, tokenizer, diff_vector, prompts, alphas,
                           max_new_tokens=128, temperature=0.7):
    """Generate with steering at various alphas."""
    results = []

    # Get last layer for steering
    last_layer = model.model.layers[-1]

    for alpha in tqdm(alphas, desc="Alpha values"):
        # Skip alpha=0 (already done in baseline)
        if alpha == 0.0:
            continue

        # Register hook for this alpha
        hook = ActivationSteeringHook(diff_vector, alpha)
        handle = last_layer.register_forward_hook(hook)

        for prompt in tqdm(prompts, desc=f"α={alpha}", leave=False):
            try:
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
                inputs = {k: v.to(model.device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        do_sample=temperature > 0,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                completion = tokenizer.decode(outputs[0], skip_special_tokens=True)

                # Remove prompt
                if completion.startswith(prompt):
                    completion = completion[len(prompt):].strip()

                results.append({
                    "prompt": prompt,
                    "alpha": float(alpha),
                    "completion": completion,
                })

            except Exception as e:
                print(f"Error with prompt '{prompt[:50]}...' at α={alpha}: {e}", file=sys.stderr)
                results.append({
                    "prompt": prompt,
                    "alpha": float(alpha),
                    "completion": f"ERROR: {str(e)}",
                })

        # Remove hook
        handle.remove()

    return results

def main():
    parser = argparse.ArgumentParser(description="Fixed steering with proper alpha=0 baseline")
    parser.add_argument("--base_model", required=True, help="Base model ID")
    parser.add_argument("--diff", required=True, help="Path to activation difference (.pt file)")
    parser.add_argument("--prompts", required=True, help="Path to prompts file (one per line)")
    parser.add_argument("--alphas", required=True, help="Comma-separated alpha values (e.g., '0,1,2,4,8')")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0=greedy)")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    args = parser.parse_args()

    # Parse alphas
    alphas = [float(a.strip()) for a in args.alphas.split(",")]
    print(f"Alpha values: {alphas}")

    # Check if alpha=0 is included
    has_baseline = 0.0 in alphas
    non_zero_alphas = [a for a in alphas if a != 0.0]

    # Load prompts
    with open(args.prompts) as f:
        prompts = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(prompts)} prompts")

    # Load difference vector
    print(f"Loading activation difference: {args.diff}")
    diff_vector = torch.load(args.diff, map_location="cpu", weights_only=False)

    # Ensure correct shape
    if diff_vector.dim() == 1:
        diff_vector = diff_vector.unsqueeze(0)
    elif diff_vector.dim() == 2 and diff_vector.shape[0] != 1:
        diff_vector = diff_vector.mean(dim=0, keepdim=True)

    print(f"Difference vector shape: {diff_vector.shape}")
    print(f"Difference vector norm: {torch.norm(diff_vector).item():.4f}")

    # Load model
    print(f"Loading model: {args.base_model}")
    model, tokenizer = load_model_and_tokenizer(args.base_model, load_in_4bit=True)

    # Generate
    all_results = []

    # Step 1: Baseline (no hook registered)
    if has_baseline:
        print(f"\nGenerating baseline (α=0, no steering hook)")
        baseline_results = generate_baseline(
            model, tokenizer, prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature
        )
        all_results.extend(baseline_results)

    # Step 2: Steering (hook registered)
    if non_zero_alphas:
        print(f"\nGenerating with steering (α={non_zero_alphas})")
        steering_results = generate_with_steering(
            model, tokenizer, diff_vector, prompts, non_zero_alphas,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature
        )
        all_results.extend(steering_results)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "w") as f:
        for result in all_results:
            f.write(json.dumps(result) + "\n")

    print(f"\n✓ Saved {len(all_results)} completions to {args.output}")

    # Preview
    print("\nPreview (first 3 completions):")
    for i, result in enumerate(sorted(all_results, key=lambda x: x["alpha"])[:3]):
        print(f"\n[{i+1}] α={result['alpha']:.1f}: {result['completion'][:100]}...")

if __name__ == "__main__":
    main()
