#!/usr/bin/env python3
"""
Steer a base model with activation differences.
For Module 8: Test if SFT/GRPO activation differences produce math-related outputs.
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

        # Add steering to all positions (broadcast across sequence)
        # steering_vector shape: (1, hidden_dim)
        # hidden_states shape: (batch, seq_len, hidden_dim)
        steered = hidden_states + self.alpha * self.steering_vector.to(hidden_states.device)

        if isinstance(output, tuple):
            return (steered,) + output[1:]
        return steered

def load_model_and_tokenizer(model_id, load_in_4bit=True):
    """Load base model for steering."""
    print(f"Loading model: {model_id}")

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

def steer_and_generate(model, tokenizer, diff_vector, prompts, alphas, max_new_tokens=128, temperature=0.7):
    """Generate text with steering at different strengths."""
    results = []

    # Get the last layer for steering
    # For Qwen2.5, it's model.model.layers[-1]
    last_layer = model.model.layers[-1]

    for alpha in tqdm(alphas, desc="Alpha values"):
        # Register hook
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

                # Remove prompt from completion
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
    parser = argparse.ArgumentParser(description="Steer model with activation difference")
    parser.add_argument("--base_model", required=True, help="Base model ID")
    parser.add_argument("--diff", required=True, help="Path to activation difference (.pt file)")
    parser.add_argument("--prompts", required=True, help="Path to prompts file (one per line)")
    parser.add_argument("--alphas", required=True, help="Comma-separated alpha values (e.g., '0,1,2,4,8')")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    args = parser.parse_args()

    # Parse alphas
    alphas = [float(a.strip()) for a in args.alphas.split(",")]
    print(f"Alpha values: {alphas}")

    # Load prompts
    with open(args.prompts) as f:
        prompts = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(prompts)} prompts")

    # Load difference vector
    print(f"Loading activation difference: {args.diff}")
    diff_vector = torch.load(args.diff, map_location="cpu")

    # Ensure it's the right shape: (1, hidden_dim)
    if diff_vector.dim() == 1:
        diff_vector = diff_vector.unsqueeze(0)
    elif diff_vector.dim() == 2 and diff_vector.shape[0] != 1:
        # If it's (batch, hidden), take mean
        diff_vector = diff_vector.mean(dim=0, keepdim=True)

    print(f"Difference vector shape: {diff_vector.shape}")
    print(f"Difference vector norm: {torch.norm(diff_vector).item():.4f}")

    # Load model
    model, tokenizer = load_model_and_tokenizer(args.base_model, load_in_4bit=True)

    # Generate with steering
    print(f"\nGenerating with {len(prompts)} prompts × {len(alphas)} alphas = {len(prompts) * len(alphas)} completions")
    results = steer_and_generate(
        model, tokenizer, diff_vector, prompts, alphas,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature
    )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    print(f"\n✓ Saved {len(results)} completions to {args.output}")

    # Preview results
    print("\nPreview (first 3 completions):")
    for i, result in enumerate(results[:3]):
        print(f"\n[{i+1}] Prompt: {result['prompt']}")
        print(f"    α={result['alpha']:.1f}: {result['completion'][:100]}...")

if __name__ == "__main__":
    main()
