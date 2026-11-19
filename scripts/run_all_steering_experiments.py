#!/usr/bin/env python3
"""
Run steering experiments on all models (original + distilled).
Tests if SFT/GRPO respond differently to behavioral steering.
"""

import torch
import json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse

def generate_with_steering(model, tokenizer, prompt, steering_vector, layer, alphas,
                          temperature=0.0, max_new_tokens=50, num_samples=3):
    """Generate text with steering at different strengths."""

    results = {}

    for alpha in alphas:
        completions = []

        for _ in range(num_samples):
            # Setup steering hook
            handles = []

            def steering_hook(alpha, vector):
                def hook(module, input, output):
                    if isinstance(output, tuple):
                        output = (output[0] + alpha * vector.to(output[0].device), *output[1:])
                    else:
                        output = output + alpha * vector.to(output.device)
                    return output
                return hook

            # Apply hook
            target_layer = model.model.layers[layer]
            handle = target_layer.register_forward_hook(steering_hook(alpha, steering_vector))
            handles.append(handle)

            # Generate
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
                "do_sample": temperature > 0,
            }

            if temperature > 0:
                gen_kwargs["temperature"] = temperature

            with torch.no_grad():
                outputs = model.generate(**inputs, **gen_kwargs)

            completion = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:],
                                         skip_special_tokens=True)
            completions.append(completion)

            # Remove hook
            for h in handles:
                h.remove()

        results[f"alpha_{alpha}"] = {
            "completions": completions,
            "avg_length": sum(len(c.split()) for c in completions) / len(completions)
        }

    return results

def load_model_with_adapter(base_model, adapter_path, device="cuda"):
    """Load model with LoRA adapter."""
    print(f"  Loading base: {base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map=device,
    )

    print(f"  Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", help="Device to use")
    parser.add_argument("--temperature", type=float, default=0.0,
                       help="Sampling temperature (0=greedy)")
    parser.add_argument("--num_samples", type=int, default=3,
                       help="Samples per alpha")
    args = parser.parse_args()

    print("=" * 80)
    print("STEERING EXPERIMENTS")
    print("=" * 80)
    print()

    # Test prompts (mix of math and narrative)
    test_prompts = [
        "Solve this problem step by step:",
        "Write a story about:",
        "Calculate the following:",
    ]

    # Steering strengths to test
    alphas = [0.0, 1.0, 2.0, 4.0, 8.0]

    # Define experiments
    experiments = {
        "1.5B Original Models": {
            "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
            "steering_vector": "steering_vectors/math_vs_text_layer18.pt",
            "steering_layer": 18,
            "adapters": {
                "SFT": "b0_adapters/runs/fe922ae54b/checkpoint",
                "GRPO": "b0_adapters/runs/7134f66f6e/checkpoint",
            }
        },
        "0.5B Distilled Models": {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "steering_vector": "steering_vectors/math_vs_text_layer12_0.5B.pt",
            "steering_layer": 12,
            "adapters": {
                "SFT distilled": "distilled_adapters/runs/distill_sft_seed42/checkpoint",
                "GRPO distilled": "distilled_adapters/runs/distill_grpo_seed42/checkpoint",
            }
        }
    }

    all_results = {}

    for category, config in experiments.items():
        print(f"\n{category}")
        print("-" * 80)

        # Load steering vector
        steering_vec_path = Path(config["steering_vector"])
        if not steering_vec_path.exists():
            print(f"⚠️  Steering vector not found: {steering_vec_path}")
            print(f"   Run: bash scripts/build_0.5B_steering.sh")
            continue

        steering_vector = torch.load(steering_vec_path)
        print(f"  Steering vector: {steering_vec_path.name} (norm={torch.norm(steering_vector):.4f})")
        print()

        tokenizer = AutoTokenizer.from_pretrained(config["base_model"])

        category_results = {}

        for adapter_name, adapter_path in config["adapters"].items():
            adapter_path = Path(adapter_path)
            if not adapter_path.exists():
                print(f"  {adapter_name}: ⚠️  NOT FOUND")
                continue

            print(f"  Testing: {adapter_name}")

            # Load model
            model = load_model_with_adapter(
                config["base_model"],
                str(adapter_path),
                device=args.device
            )

            adapter_results = {}

            # Test each prompt
            for prompt_idx, prompt in enumerate(test_prompts):
                print(f"    Prompt {prompt_idx + 1}/{len(test_prompts)}: '{prompt[:30]}...'")

                results = generate_with_steering(
                    model, tokenizer, prompt,
                    steering_vector, config["steering_layer"],
                    alphas, temperature=args.temperature,
                    num_samples=args.num_samples
                )

                adapter_results[f"prompt_{prompt_idx}"] = {
                    "prompt": prompt,
                    "results": results
                }

            category_results[adapter_name] = adapter_results

            # Cleanup
            del model
            torch.cuda.empty_cache()
            print()

        all_results[category] = category_results

    # Save results
    output_file = Path("analysis_results/steering_experiments.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print()
    print(f"✓ Saved detailed results to: {output_file}")
    print()
    print("Next step: Analyze with scripts/analyze_steering_sensitivity.py")
    print()

if __name__ == "__main__":
    main()
