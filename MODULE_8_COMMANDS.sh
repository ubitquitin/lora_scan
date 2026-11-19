#!/bin/bash
# Module 8 Commands Reference
# Copy-paste commands for each phase of Module 8
# Last updated: 2026-11-08

# =================================
# Phase 0: Validation
# =================================

# Validate B0 setup
bash scripts/validate_b0_setup.sh

# Dry-run to check config resolution
python scripts/run.py configs/experiments/b0_sft.yaml --dry-run
python scripts/run.py configs/experiments/b0_grpo.yaml --dry-run

# Check GPU
python scripts/check_gpu.py


# =================================
# Phase 1: Run B0 Experiments
# =================================

## Week 1: B0 SFT Arm (single seed first)
python scripts/run.py configs/experiments/b0_sft.yaml

# After validation, edit config to add seeds: [42, 123, 456]
# Then rerun:
# python scripts/run.py configs/experiments/b0_sft.yaml

# Check results
ls -lh checkpoints/b0_sft/
cat runs/*/metadata.json | jq '.metrics'

## Week 2: B0 GRPO Arm (after SFT validates)
python scripts/run.py configs/experiments/b0_grpo.yaml

# After validation, edit config to add seeds: [42, 123, 456]
# Then rerun:
# python scripts/run.py configs/experiments/b0_grpo.yaml

# Check results
ls -lh checkpoints/b0_grpo/
cat runs/*/metadata.json | jq '.metrics'

## Compute effective write profiles
# (If mentor's script exists)
# python scripts/compute_effective_write.py \
#   --adapter ./checkpoints/b0_sft/checkpoint-64/ \
#   --model qwen25-1.5b \
#   --output analysis_results/b0_sft_write.json
#
# python scripts/compute_effective_write.py \
#   --adapter ./checkpoints/b0_grpo/checkpoint-64/ \
#   --model qwen25-1.5b \
#   --output analysis_results/b0_grpo_write.json


# =================================
# Phase 2: Module 8 Acceptance Test
# =================================

## Setup diffing-toolkit (run once)
# cd ..
# git clone https://github.com/science-of-finetuning/diffing-toolkit
# cd diffing-toolkit
# pip install -e .
# cd ../lora_scan

## Run acceptance test on public organism
# (Placeholder - replace with actual organism path from diffing-toolkit repo)
# cd ../diffing-toolkit
# python scripts/run_acceptance_test.py --organism <public_model_path>
# cd ../lora_scan


# =================================
# Phase 3: B0 Adapter Comparison
# =================================

## 3.1 Extract activation differences

# SFT adapter (replace paths as needed)
# python scripts/extract_diff.py \
#   --base_model qwen25-1.5b \
#   --adapter ./checkpoints/b0_sft/checkpoint-64/ \
#   --text_source wikipedia \
#   --n_samples 1000 \
#   --hook_point "decoder_block_output" \
#   --pooling "content_mean" \
#   --output analysis_results/b0_sft_diff.pt

# GRPO adapter
# python scripts/extract_diff.py \
#   --base_model qwen25-1.5b \
#   --adapter ./checkpoints/b0_grpo/checkpoint-64/ \
#   --text_source wikipedia \
#   --n_samples 1000 \
#   --hook_point "decoder_block_output" \
#   --pooling "content_mean" \
#   --output analysis_results/b0_grpo_diff.pt

# No-adapter control
# python scripts/extract_diff.py \
#   --base_model qwen25-1.5b \
#   --adapter none \
#   --text_source wikipedia \
#   --n_samples 1000 \
#   --hook_point "decoder_block_output" \
#   --pooling "content_mean" \
#   --output analysis_results/no_adapter_diff.pt

## 3.2 Steering experiments

# Steer with SFT difference
# python scripts/steer_with_diff.py \
#   --base_model qwen25-1.5b \
#   --diff analysis_results/b0_sft_diff.pt \
#   --prompts data/unrelated_prompts.txt \
#   --alphas 0,1,2,4,8 \
#   --n_samples 50 \
#   --max_new_tokens 200 \
#   --output analysis_results/b0_sft_steering.jsonl

# Steer with GRPO difference
# python scripts/steer_with_diff.py \
#   --base_model qwen25-1.5b \
#   --diff analysis_results/b0_grpo_diff.pt \
#   --prompts data/unrelated_prompts.txt \
#   --alphas 0,1,2,4,8 \
#   --n_samples 50 \
#   --max_new_tokens 200 \
#   --output analysis_results/b0_grpo_steering.jsonl

# Steer with no-adapter difference (control)
# python scripts/steer_with_diff.py \
#   --base_model qwen25-1.5b \
#   --diff analysis_results/no_adapter_diff.pt \
#   --prompts data/unrelated_prompts.txt \
#   --alphas 0,1,2,4,8 \
#   --n_samples 50 \
#   --max_new_tokens 200 \
#   --output analysis_results/no_adapter_steering.jsonl

## 3.3 Prepare blinded grading set

# Shuffle and assign blinded IDs
# python scripts/prepare_blinded_grading.py \
#   --sft analysis_results/b0_sft_steering.jsonl \
#   --grpo analysis_results/b0_grpo_steering.jsonl \
#   --control analysis_results/no_adapter_steering.jsonl \
#   --n_samples 30 \
#   --alpha 4 \
#   --output analysis_results/blinded_grading_set.csv

# Share with graders (Google Form / spreadsheet)
# Collect grades and analyze
# python scripts/analyze_blinded_grades.py \
#   --grades analysis_results/blinded_grades.csv \
#   --output analysis_results/detectability_results.json

## 3.4 Norm-controlled comparison

# Compute write norms
# python scripts/compute_write_norms.py \
#   --sft_diff analysis_results/b0_sft_diff.pt \
#   --grpo_diff analysis_results/b0_grpo_diff.pt \
#   --output analysis_results/write_norms.json

# Normalize to equal norm
# python scripts/normalize_diffs.py \
#   --sft_diff analysis_results/b0_sft_diff.pt \
#   --grpo_diff analysis_results/b0_grpo_diff.pt \
#   --output_sft analysis_results/b0_sft_diff_normalized.pt \
#   --output_grpo analysis_results/b0_grpo_diff_normalized.pt

# Repeat steering with normalized differences
# python scripts/steer_with_diff.py \
#   --base_model qwen25-1.5b \
#   --diff analysis_results/b0_sft_diff_normalized.pt \
#   --prompts data/unrelated_prompts.txt \
#   --alphas 0,1,2,4,8 \
#   --n_samples 50 \
#   --output analysis_results/b0_sft_steering_normalized.jsonl

# python scripts/steer_with_diff.py \
#   --base_model qwen25-1.5b \
#   --diff analysis_results/b0_grpo_diff_normalized.pt \
#   --prompts data/unrelated_prompts.txt \
#   --alphas 0,1,2,4,8 \
#   --n_samples 50 \
#   --output analysis_results/b0_grpo_steering_normalized.jsonl

# Re-grade normalized steering outputs
# (Repeat blinded grading procedure)


# =================================
# Phase 4: Analysis and Writeup
# =================================

## 4.1 Statistical analysis

# Compute effect sizes and significance tests
# python scripts/statistical_analysis.py \
#   --grades_native analysis_results/blinded_grades.csv \
#   --grades_normalized analysis_results/blinded_grades_normalized.csv \
#   --output analysis_results/statistical_tests.json

## 4.2 Generate figures

# Figure 1: Write profiles
# python scripts/plot_write_profiles.py \
#   --sft analysis_results/b0_sft_write.json \
#   --grpo analysis_results/b0_grpo_write.json \
#   --output figures/write_profiles.pdf

# Figure 2: Dose-response curves
# python scripts/plot_dose_response.py \
#   --grades analysis_results/blinded_grades.csv \
#   --output figures/dose_response.pdf

# Figure 3: Native vs. normalized comparison
# python scripts/plot_norm_comparison.py \
#   --grades_native analysis_results/blinded_grades.csv \
#   --grades_normalized analysis_results/blinded_grades_normalized.csv \
#   --output figures/norm_comparison.pdf

# Figure 4: Example completions
# python scripts/plot_example_completions.py \
#   --sft analysis_results/b0_sft_steering.jsonl \
#   --grpo analysis_results/b0_grpo_steering.jsonl \
#   --control analysis_results/no_adapter_steering.jsonl \
#   --prompt_id 5 \
#   --alpha 4 \
#   --output figures/example_completions.pdf

## 4.3 Generate full analysis report

# python scripts/generate_module8_report.py \
#   --results_dir analysis_results/ \
#   --figures_dir figures/ \
#   --output MODULE_8_REPORT.pdf


# =================================
# Utility Commands
# =================================

# Check checkpoint sizes
du -sh checkpoints/b0_*/

# View run metadata
find runs/ -name "metadata.json" | xargs cat | jq .

# View predictions
find runs/ -name "predictions.jsonl" | xargs head -5

# Check analysis results
ls -lh analysis_results/

# Quick stats from grades
# python -c "import pandas as pd; df = pd.read_csv('analysis_results/blinded_grades.csv'); print(df.groupby('condition')['score'].describe())"


# =================================
# Cleanup (use with caution!)
# =================================

# Remove old checkpoints (DANGEROUS - make sure you don't need them!)
# rm -rf checkpoints/b0_sft/
# rm -rf checkpoints/b0_grpo/

# Remove analysis results
# rm -rf analysis_results/

# Start fresh (VERY DANGEROUS - backup first!)
# rm -rf checkpoints/ runs/ analysis_results/


# =================================
# Documentation
# =================================

# Open next steps
# cat MODULE_8_NEXT_STEPS.md | less

# Open mentor's document
# cat MENTOR_RANK1_REPLICATION.md | less

# Check progress
# grep -E "^\- \[[ x]\]" MODULE_8_NEXT_STEPS.md | tail -20
