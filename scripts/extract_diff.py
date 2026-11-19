#!/usr/bin/env python3
"""
Extract activation differences between base and fine-tuned models.
Simplified wrapper around diffing-toolkit for Module 8.
"""

import argparse
import torch
from pathlib import Path
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
from tqdm import tqdm
import numpy as np

def load_model_and_tokenizer(model_id, adapter_path=None, load_in_4bit=True):
    """Load model with optional LoRA adapter."""
    print(f"Loading base model: {model_id}")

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

    if adapter_path and adapter_path != "none":
        print(f"Loading adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer

def extract_activations(model, tokenizer, texts, hook_point="decoder_block_output", pooling="mean"):
    """Extract activations from model."""
    activations = []

    for text in tqdm(texts, desc="Extracting activations"):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states  # tuple of (batch, seq, hidden)

            # Use last layer's hidden states
            last_hidden = hidden_states[-1]  # (batch, seq, hidden)

            # Apply pooling
            if pooling == "mean":
                # Mean over sequence (excluding padding)
                attention_mask = inputs["attention_mask"].unsqueeze(-1)  # (batch, seq, 1)
                pooled = (last_hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
            elif pooling == "last":
                # Last non-padding token
                seq_lengths = inputs["attention_mask"].sum(dim=1) - 1
                pooled = last_hidden[0, seq_lengths[0], :]
            else:
                raise ValueError(f"Unknown pooling: {pooling}")

            activations.append(pooled.cpu())

    return torch.stack(activations)

def main():
    parser = argparse.ArgumentParser(description="Extract activation differences for Module 8")
    parser.add_argument("--base_model", required=True, help="Base model ID (e.g., Qwen/Qwen2.5-1.5B-Instruct)")
    parser.add_argument("--adapter", required=True, help="Path to adapter or 'none' for control")
    parser.add_argument("--text_source", default="fineweb", choices=["wikipedia", "fineweb", "c4"], help="Text source for unrelated data (fineweb recommended)")
    parser.add_argument("--n_samples", type=int, default=1000, help="Number of samples to extract")
    parser.add_argument("--hook_point", default="decoder_block_output", help="Hook point (unused for now)")
    parser.add_argument("--pooling", default="mean", choices=["mean", "last"], help="Pooling strategy")
    parser.add_argument("--output", required=True, help="Output file path (.pt)")
    args = parser.parse_args()

    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print(f"Loading {args.n_samples} samples from {args.text_source}...")
    if args.text_source == "wikipedia":
        # Use modern Wikipedia dataset format
        dataset = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True, trust_remote_code=True)
        texts = []
        for i, example in enumerate(dataset):
            if i >= args.n_samples:
                break
            texts.append(example["text"][:1000])  # First 1000 chars
    elif args.text_source == "fineweb":
        # FineWeb sample (used by diffing-toolkit)
        dataset = load_dataset("science-of-finetuning/fineweb-1m-sample", split="train", streaming=True)
        texts = []
        for i, example in enumerate(dataset):
            if i >= args.n_samples:
                break
            texts.append(example["text"][:1000])
    elif args.text_source == "c4":
        # C4 dataset (large web corpus)
        dataset = load_dataset("allenai/c4", "en", split="train", streaming=True, trust_remote_code=True)
        texts = []
        for i, example in enumerate(dataset):
            if i >= args.n_samples:
                break
            texts.append(example["text"][:1000])
    else:
        raise ValueError(f"Unknown text source: {args.text_source}")

    print(f"Loaded {len(texts)} text samples")

    # Extract activations with adapter
    load_in_4bit = True
    model, tokenizer = load_model_and_tokenizer(
        args.base_model,
        adapter_path=args.adapter if args.adapter != "none" else None,
        load_in_4bit=load_in_4bit
    )

    print("Extracting activations...")
    activations = extract_activations(model, tokenizer, texts, args.hook_point, args.pooling)

    # If adapter is "none", compute base - base (should be ~zero)
    if args.adapter == "none":
        print("Computing control (base - base, should be ~zero)...")

        # Extract activations twice to measure numerical noise
        del model
        torch.cuda.empty_cache()

        model2, tokenizer2 = load_model_and_tokenizer(
            args.base_model,
            adapter_path=None,
            load_in_4bit=load_in_4bit
        )

        print("Extracting base activations again...")
        activations2 = extract_activations(model2, tokenizer2, texts, args.hook_point, args.pooling)

        # Compute difference (should be near zero, just numerical noise)
        diff = activations.mean(dim=0) - activations2.mean(dim=0)
        norm = torch.norm(diff).item()

        print(f"Control difference computed:")
        print(f"  Shape: {diff.shape}")
        print(f"  Norm: {norm:.6f} (should be near zero)")

        torch.save(diff, args.output)
        print(f"✓ Saved control to {args.output}")
        return

    # Load base model activations for difference
    print("Loading base model for difference...")
    del model
    torch.cuda.empty_cache()

    base_model, base_tokenizer = load_model_and_tokenizer(
        args.base_model,
        adapter_path=None,
        load_in_4bit=load_in_4bit
    )

    print("Extracting base activations...")
    base_activations = extract_activations(base_model, base_tokenizer, texts, args.hook_point, args.pooling)

    # Compute difference
    diff = activations.mean(dim=0) - base_activations.mean(dim=0)

    # Compute norm
    norm = torch.norm(diff).item()

    print(f"Activation difference computed:")
    print(f"  Shape: {diff.shape}")
    print(f"  Norm: {norm:.4f}")

    # Save
    torch.save(diff, args.output)
    print(f"✓ Saved to {args.output}")

if __name__ == "__main__":
    main()
