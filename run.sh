#!/bin/bash
# =============================================================================
# Sequential Recommendation - Full Pipeline
# =============================================================================
# Usage: bash run.sh [step]
#   step: all | data | train | ablation | plot
# =============================================================================

set -e

STEP=${1:-all}

echo "============================================"
echo "  Sequential Recommendation Pipeline"
echo "============================================"

# --- Step 1: Data ---
if [[ "$STEP" == "all" || "$STEP" == "data" ]]; then
    echo ""
    echo "[Step 1/4] Downloading and preprocessing data..."
    python data_preprocessing.py
fi

# --- Step 2: Train best model ---
if [[ "$STEP" == "all" || "$STEP" == "train" ]]; then
    echo ""
    echo "[Step 2/4] Training SASRec+ (best model)..."
    python train.py \
        --model sasrec_plus \
        --epochs 50 \
        --batch_size 256 \
        --lr 1e-3 \
        --embed_dim 64 \
        --num_heads 2 \
        --num_layers 2 \
        --max_seq_len 50 \
        --patience 10 \
        --save_dir checkpoints
fi

# --- Step 3: Run ablation studies ---
if [[ "$STEP" == "all" || "$STEP" == "ablation" ]]; then
    echo ""
    echo "[Step 3/4] Running ablation studies..."
    python run_ablation.py
fi

# --- Step 4: Generate plots ---
if [[ "$STEP" == "all" || "$STEP" == "plot" ]]; then
    echo ""
    echo "[Step 4/4] Generating plots..."
    python visualize.py
fi

echo ""
echo "============================================"
echo "  Pipeline Complete!"
echo "  Plots saved to: plots/"
echo "  Checkpoints saved to: checkpoints/"
echo "============================================"
