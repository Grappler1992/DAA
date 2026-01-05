#!/bin/bash
# DAA (Decompose, Align, and Adapt) Training Script
# Zero-Shot Setting: UV (Unseen Verb)
# This is the PRIMARY target setting for DAA evaluation
#
# Usage: ./scripts/training/UV_DAA.sh

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

# Create logs directory if it doesn't exist
mkdir -p logs

# Log file with timestamp
LOG_FILE="logs/UV_DAA_$(date +%Y%m%d_%H%M%S).log"

# Check if already running in background
if [ -f "logs/UV_DAA.pid" ]; then
    PID=$(cat logs/UV_DAA.pid)
    if ps -p $PID > /dev/null 2>&1; then
        echo "UV_DAA training is already running (PID: $PID)"
        echo "Log file: $(ls -t logs/UV_DAA_*.log | head -1)"
        exit 1
    fi
fi

# Function to run the actual training
run_training() {
    let port=$RANDOM%5000+5000
    let id=$RANDOM%5000+5000
    gpu_num=2
    export WANDB_API_KEY="068d1e49777f840604ce937322e67fc54531c055"
    export WANDB__SERVICE_WAIT=300
    export CUDA_VISIBLE_DEVICES=0,1

    echo "=========================================="
    echo "Starting UV_DAA Training"
    echo "Date: $(date)"
    echo "Port: $port"
    echo "ID: $id"
    echo "GPUs: $CUDA_VISIBLE_DEVICES"
    echo "Log: $LOG_FILE"
    echo "=========================================="

    torchrun --rdzv_id $id --rdzv_backend=c10d --nproc_per_node=$gpu_num --rdzv_endpoint=127.0.0.1:$port \
             main.py \
             --pretrained checkpoints/pretrained_detr/detr-r50-hicodet.pth \
             --clip_dir_vit checkpoints/pretrained_clip/ViT-B-16.pt \
             --output-dir checkpoints/UV_DAA \
             --wandb_run_name "UV_DAA_KLReg_FreezeProj_20ep" \
             --dataset hicodet --zs --zs_type unseen_verb --num_classes 117 \
             --num-workers 4 --epochs 20 --batch-size 8 \
             --use_hotoken --use_prompt --use_exp --CSC --N_CTX 36 \
             --use_insadapter --adapt_dim 32 --use_prior --adapter_alpha 1. \
             --use_attributes \
             --attr_rank 64 \
             --attr_loss_weight 0.5 \
             --attr_json_path data/hico_verb_attributes.json \
             --attr_gating learnable \
             --attr_combine_weight 0.5 \
             --unseen_verb_reg_weight 0.1 \
             --freeze_text_proj \
             --lr-vit 1e-4 --lr-head 1e-3 --lr-drop 10 \
             --print-interval 100

    echo ""
    echo "=========================================="
    echo "UV_DAA Training Finished"
    echo "Date: $(date)"
    echo "=========================================="

    rm -f logs/UV_DAA.pid
}

# Run in background with nohup
echo "Starting UV_DAA training in background..."
echo "Log file: $LOG_FILE"
nohup bash -c "$(declare -f run_training); run_training" > "$LOG_FILE" 2>&1 &
echo $! > logs/UV_DAA.pid
echo "Training started with PID: $(cat logs/UV_DAA.pid)"
echo "To check progress: tail -f $LOG_FILE"
echo "To stop: kill \$(cat logs/UV_DAA.pid)"

# Hyperparameters for DAA:
# --use_attributes: Enable attribute-aware attention
# --attr_rank 64: Low-rank bottleneck dimension (range: 32-128)
# --attr_loss_weight 0.5: Auxiliary loss weight (range: 0.1-1.0)
# --attr_gating learnable: Use learnable scalars (CMD-SE style)
# --attr_combine_weight 0.0: MODIFIED - DAA completely disabled for baseline test
#                             Original: 0.5 (50-50 mixing)
#                             Purpose: Test if DAA hurts Unseen performance
#                             Expected: Unseen score +5~10% (17.66 → 23~28)
# --N_CTX 36: Increased from 24 to accommodate 3 attribute types (12 tokens each)
# --lr_vit 1e-4: Learning rate for CLIP prompt learners
# --lr_head 1e-3: Learning rate for attribute modules
