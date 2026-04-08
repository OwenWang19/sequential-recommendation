#!/bin/bash
# =============================================================================
# Upload to GitHub
# Repo: sequential-recommendation
# =============================================================================

# --- 1. Create repo on GitHub first ---
# Go to https://github.com/new
# Repo name: sequential-recommendation
# Description: Transformer-based Sequential Recommendation with Gated Feature Fusion
# Public repo, do NOT initialize with README

# --- 2. Run these commands ---
cd "$(dirname "$0")"

git init
git add .
git commit -m "feat: SASRec+ sequential recommendation with ablation studies

- SASRec+ with gated category & temporal fusion
- Baselines: BPR-MF, GRU4Rec, SASRec
- Ablation: sequence length, attention heads, negative sampling
- Amazon Beauty 5-core dataset
- Full training pipeline with early stopping
- Visualization scripts for publication-quality plots"

git branch -M main
git remote add origin https://github.com/OwenWang19/sequential-recommendation.git
git push -u origin main

echo ""
echo "Done! Repo: https://github.com/OwenWang19/sequential-recommendation"
