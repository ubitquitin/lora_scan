#!/usr/bin/env python3
"""
Build behavioral steering vectors from contrastive prompts.
This creates task-specific steering directions (e.g., math vs text reasoning).
"""

import argparse
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import json

# Prompt sets for different steering directions
PROMPT_SETS = {
    "math_vs_text": {
        "positive": [  # Math/reasoning prompts
            "Let's solve this step-by-step:",
            "To calculate the answer, first we need to:",
            "Breaking this down mathematically:",
            "First, let's identify what we know:",
            "We can solve this by:",
            "The solution requires us to:",
            "Step 1:",
            "Let me work through this systematically:",
            "To find the answer:",
            "Calculating step by step:",
            "Let's use the formula:",
            "First, we calculate:",
            "The mathematical approach is:",
            "Solving for x:",
            "Let's compute:",
        ],
        "negative": [  # Text/narrative prompts
            "Once upon a time,",
            "In a distant land,",
            "The story begins with",
            "Long ago,",
            "It was a dark and stormy night when",
            "In the heart of the city,",
            "The old man remembered when",
            "She walked into the room and",
            "The forest was quiet except for",
            "They say that in ancient times,",
            "The legend tells of",
            "Far from here,",
            "In the beginning,",
            "The journey started when",
            "Many years ago,",
        ],
    },
    "concise_vs_verbose": {
        "positive": [  # Concise prompts
            "Answer:",
            "The answer is",
            "Result:",
            "Simply put:",
            "In short:",
            "Briefly:",
            "The key point:",
            "Bottom line:",
            "Summary:",
            "Final answer:",
        ],
        "negative": [  # Verbose prompts
            "Let me explain in detail:",
            "To fully understand this, we must consider:",
            "There are many factors to consider here:",
            "This is a complex topic that requires:",
            "Let's explore all the nuances:",
            "To elaborate on this point:",
            "It's important to understand the full context:",
            "We should examine this from multiple angles:",
            "Let me walk you through this thoroughly:",
            "To paint the complete picture:",
        ],
    },
    "cot_vs_direct": {
        "positive": [  # Chain-of-thought
            "Let's think step by step.",
            "First, let's break this down.",
            "We'll solve this systematically.",
            "Step by step:",
            "Let's work through this carefully.",
            "Thinking through this logically:",
            "Breaking this into steps:",
            "Let's approach this methodically:",
        ],
        "negative": [  # Direct answer
            "The answer is:",
            "Answer:",
            "Result:",
            "Conclusion:",
            "Final answer:",
            "Simply:",
            "In brief:",
            "To conclude:",
        ],
    },
}

def extract_final_token_activations(model, tokenizer, prompts, layer_idx):
    """Extract final token activations at specified layer."""
    activations = []

    for prompt in tqdm(prompts, desc=f"Extracting at layer {layer_idx}", leave=False):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
            # hidden_states: tuple of (embed, layer0, layer1, ..., layerN)
            # Layer output is at index layer_idx + 1
            layer_output = outputs.hidden_states[layer_idx + 1]

            # Take final token activation
            final_token = layer_output[0, -1, :].cpu().float()
            activations.append(final_token)

    return torch.stack(activations)

def extract_mean_activations(model, tokenizer, prompts, layer_idx):
    """Extract mean sequence activations at specified layer."""
    activations = []

    for prompt in tqdm(prompts, desc=f"Extracting at layer {layer_idx}", leave=False):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
            layer_output = outputs.hidden_states[layer_idx + 1]

            # Mean over sequence (excluding padding)
            attention_mask = inputs["attention_mask"].unsqueeze(-1).float()  # (1, seq, 1)
            masked = layer_output * attention_mask
            mean_activation = masked.sum(dim=1) / attention_mask.sum(dim=1)
            activations.append(mean_activation[0].cpu().float())

    return torch.stack(activations)

def main():
    parser = argparse.ArgumentParser(description="Build behavioral steering vectors")
    parser.add_argument("--model", required=True, help="Base model ID")
    parser.add_argument("--task", required=True, choices=list(PROMPT_SETS.keys()),
                       help="Task for steering vector")
    parser.add_argument("--layer", type=int, default=None, help="Layer index (default: middle layer)")
    parser.add_argument("--pooling", default="final", choices=["final", "mean"],
                       help="How to pool activations: final token or mean over sequence")
    parser.add_argument("--normalize", action="store_true", help="Normalize vector to unit norm")
    parser.add_argument("--output", required=True, help="Output .pt file")
    parser.add_argument("--custom_positive", type=str, help="Path to custom positive prompts (one per line)")
    parser.add_argument("--custom_negative", type=str, help="Path to custom negative prompts (one per line)")
    args = parser.parse_args()

    # Load prompts
    if args.custom_positive and args.custom_negative:
        print("Using custom prompts")
        with open(args.custom_positive) as f:
            positive_prompts = [line.strip() for line in f if line.strip()]
        with open(args.custom_negative) as f:
            negative_prompts = [line.strip() for line in f if line.strip()]
    else:
        prompt_set = PROMPT_SETS[args.task]
        positive_prompts = prompt_set["positive"]
        negative_prompts = prompt_set["negative"]

    print(f"Task: {args.task}")
    print(f"Positive prompts: {len(positive_prompts)}")
    print(f"Negative prompts: {len(negative_prompts)}")

    # Load model
    print(f"\nLoading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()

    n_layers = len(model.model.layers)
    hidden_size = model.config.hidden_size

    # Determine layer
    if args.layer is None:
        target_layer = n_layers // 2  # Middle layer
        print(f"Using middle layer: {target_layer} (of {n_layers})")
    else:
        target_layer = args.layer
        print(f"Using specified layer: {target_layer} (of {n_layers})")

    # Extract activations
    print(f"\nExtracting activations (pooling: {args.pooling})...")

    extract_fn = extract_final_token_activations if args.pooling == "final" else extract_mean_activations

    positive_acts = extract_fn(model, tokenizer, positive_prompts, target_layer)
    negative_acts = extract_fn(model, tokenizer, negative_prompts, target_layer)

    print(f"Positive activations: {positive_acts.shape}")
    print(f"Negative activations: {negative_acts.shape}")

    # Compute steering vector (difference of means)
    positive_mean = positive_acts.mean(dim=0)
    negative_mean = negative_acts.mean(dim=0)
    steering_vector = positive_mean - negative_mean

    print(f"\nSteering vector shape: {steering_vector.shape}")
    print(f"Raw norm: {torch.norm(steering_vector).item():.4f}")

    # Normalize if requested
    if args.normalize:
        steering_vector = steering_vector / torch.norm(steering_vector)
        print(f"Normalized to unit norm: {torch.norm(steering_vector).item():.4f}")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save vector and metadata
    checkpoint = {
        "steering_vector": steering_vector,
        "model": args.model,
        "task": args.task,
        "layer": target_layer,
        "pooling": args.pooling,
        "normalized": args.normalize,
        "n_positive_prompts": len(positive_prompts),
        "n_negative_prompts": len(negative_prompts),
        "positive_prompts": positive_prompts[:5],  # Save first 5 as examples
        "negative_prompts": negative_prompts[:5],
        "hidden_size": hidden_size,
        "raw_norm": torch.norm(positive_mean - negative_mean).item(),
    }

    torch.save(checkpoint, args.output)
    print(f"\n✓ Saved steering vector to {args.output}")

    # Save metadata as JSON
    json_path = output_path.with_suffix(".json")
    json_metadata = {k: v for k, v in checkpoint.items() if k != "steering_vector"}
    json_metadata["steering_vector_norm"] = torch.norm(checkpoint["steering_vector"]).item()

    with open(json_path, "w") as f:
        json.dump(json_metadata, f, indent=2)

    print(f"✓ Saved metadata to {json_path}")

    # Statistics
    print("\n" + "="*60)
    print("STEERING VECTOR STATISTICS")
    print("="*60)
    print(f"Task: {args.task}")
    print(f"Layer: {target_layer} / {n_layers}")
    print(f"Pooling: {args.pooling}")
    print(f"Norm: {torch.norm(checkpoint['steering_vector']).item():.4f}")
    print(f"Mean: {checkpoint['steering_vector'].mean().item():.6f}")
    print(f"Std: {checkpoint['steering_vector'].std().item():.6f}")
    print(f"Min: {checkpoint['steering_vector'].min().item():.4f}")
    print(f"Max: {checkpoint['steering_vector'].max().item():.4f}")

    # Cosine similarity between positive and negative means
    cos_sim = torch.nn.functional.cosine_similarity(
        positive_mean.unsqueeze(0),
        negative_mean.unsqueeze(0)
    ).item()
    print(f"\nCosine similarity (positive vs negative means): {cos_sim:.4f}")
    print(f"Steering direction separability: {1 - cos_sim:.4f}")

    if (1 - cos_sim) < 0.1:
        print("⚠️  WARNING: Low separability! Prompts may be too similar.")
        print("   Consider using more contrastive prompts.")
    else:
        print("✓ Good separability - prompts are sufficiently different")

if __name__ == "__main__":
    main()
