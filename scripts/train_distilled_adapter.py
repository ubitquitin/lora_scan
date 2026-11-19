#!/usr/bin/env python3
"""
Train distilled LoRA adapters using knowledge distillation.
Student model learns from teacher model (with adapter).
"""

import argparse
import torch
import yaml
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import load_dataset
import torch.nn.functional as F
from typing import Dict, Optional

# Optional import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

class DistillationTrainer(Trainer):
    """Custom trainer for knowledge distillation."""

    def __init__(
        self,
        teacher_model,
        distillation_alpha: float = 0.5,
        temperature: float = 2.0,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        self.distillation_alpha = distillation_alpha
        self.temperature = temperature

        # Move teacher to same device as student
        self.teacher_model.to(self.model.device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute combined distillation + task loss."""

        # Student forward pass
        outputs = model(**inputs)
        student_logits = outputs.logits

        # Task loss (standard language modeling)
        labels = inputs["labels"]
        task_loss = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
        )

        # Teacher forward pass (no gradients)
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**inputs)
            teacher_logits = teacher_outputs.logits

        # Distillation loss (KL divergence)
        distill_loss = F.kl_div(
            F.log_softmax(student_logits / self.temperature, dim=-1),
            F.softmax(teacher_logits / self.temperature, dim=-1),
            reduction="batchmean",
        ) * (self.temperature ** 2)

        # Combined loss
        loss = (
            self.distillation_alpha * distill_loss +
            (1 - self.distillation_alpha) * task_loss
        )

        # Log components
        if self.state.global_step % 10 == 0:
            self.log({
                "distill_loss": distill_loss.item(),
                "task_loss": task_loss.item(),
                "total_loss": loss.item(),
            })

        return (loss, outputs) if return_outputs else loss


def load_teacher(config: Dict):
    """Load teacher model with adapter."""
    print(f"Loading teacher base: {config['teacher_model']}")
    teacher = AutoModelForCausalLM.from_pretrained(
        config["teacher_model"],
        torch_dtype=torch.float16,
        device_map="auto",
    )

    if config.get("teacher_adapter"):
        print(f"Loading teacher adapter: {config['teacher_adapter']}")
        teacher = PeftModel.from_pretrained(teacher, config["teacher_adapter"])
        teacher = teacher.merge_and_unload()

    teacher.eval()
    return teacher


def load_student(config: Dict):
    """Load student model and attach LoRA."""
    print(f"Loading student base: {config['base_model']}")
    student = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # Attach LoRA
    adapter_config = config["adapter"]
    lora_config = LoraConfig(
        r=adapter_config["lora_r"],
        lora_alpha=adapter_config["lora_alpha"],
        target_modules=adapter_config["target_modules"],
        lora_dropout=adapter_config.get("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
    )

    student = get_peft_model(student, lora_config)
    student.print_trainable_parameters()

    return student


def prepare_dataset(config: Dict, tokenizer):
    """Load and prepare training dataset."""
    dataset_name = config["training"]["dataset"]

    print(f"Loading dataset: {dataset_name}")

    if dataset_name == "openai/gsm8k":
        dataset = load_dataset(dataset_name, "main")

        def format_gsm8k(example):
            return {
                "text": f"Question: {example['question']}\n\nAnswer: {example['answer']}"
            }

        dataset = dataset.map(format_gsm8k, remove_columns=dataset["train"].column_names)

    elif dataset_name == "HuggingFaceH4/ultrachat_200k":
        dataset = load_dataset(dataset_name, split="train_sft")

        def format_ultrachat(example):
            messages = example["messages"]
            text = "\n\n".join([f"{m['role']}: {m['content']}" for m in messages])
            return {"text": text}

        dataset = dataset.map(format_ultrachat, remove_columns=dataset.column_names)

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Tokenize
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=config["training"].get("max_length", 512),
            padding=False,
        )

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )

    return tokenized


def main():
    parser = argparse.ArgumentParser(description="Train distilled adapter")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    print("="*60)
    print("DISTILLATION TRAINING")
    print("="*60)
    print(f"Teacher: {config['teacher_model']}")
    print(f"Student: {config['base_model']}")
    print(f"Dataset: {config['training']['dataset']}")
    print(f"Output: {config['output_dir']}")
    print("="*60)

    # Initialize W&B if requested
    if args.wandb:
        if not WANDB_AVAILABLE:
            print("⚠️  WARNING: wandb not available, skipping W&B logging")
            print("   Install with: pip install wandb")
        else:
            wandb.init(
                project="lora-distillation",
                name=Path(config["output_dir"]).name,
                config=config,
            )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load models
    teacher = load_teacher(config)
    student = load_student(config)

    # Prepare dataset
    dataset = prepare_dataset(config, tokenizer)

    # Training arguments
    training_config = config["training"]
    output_dir = config["output_dir"]

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=int(training_config.get("num_epochs", 3)),
        per_device_train_batch_size=int(training_config.get("batch_size", 4)),
        gradient_accumulation_steps=int(training_config.get("gradient_accumulation_steps", 4)),
        learning_rate=float(training_config.get("lr", 2e-5)),
        warmup_steps=int(training_config.get("warmup_steps", 100)),
        logging_steps=10,
        save_steps=int(training_config.get("save_steps", 500)),
        save_total_limit=2,
        fp16=True,
        report_to="wandb" if (args.wandb and WANDB_AVAILABLE) else "none",
        gradient_checkpointing=True,
        optim="adamw_torch",
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Initialize distillation trainer
    distill_config = config.get("distillation", {})
    trainer = DistillationTrainer(
        teacher_model=teacher,
        distillation_alpha=float(distill_config.get("alpha", 0.5)),
        temperature=float(distill_config.get("temperature", 2.0)),
        model=student,
        args=training_args,
        train_dataset=dataset["train"],
        data_collator=data_collator,
    )

    # Train (resume from checkpoint if exists)
    print("\nStarting training...")

    # Check for existing checkpoint to resume from
    checkpoint_dir = Path(output_dir)
    checkpoints = list(checkpoint_dir.glob("checkpoint-*"))
    resume_from = None
    if checkpoints:
        # Get latest checkpoint
        resume_from = str(max(checkpoints, key=lambda p: int(p.name.split("-")[1])))
        print(f"📁 Resuming from checkpoint: {resume_from}")

    trainer.train(resume_from_checkpoint=resume_from)

    # Save final model
    print(f"\nSaving final model to {output_dir}/checkpoint")
    trainer.save_model(f"{output_dir}/checkpoint")

    print("✓ Training complete!")

    # Save config for reproducibility
    config_path = Path(output_dir) / "distillation_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    print(f"✓ Saved config to {config_path}")


if __name__ == "__main__":
    main()
