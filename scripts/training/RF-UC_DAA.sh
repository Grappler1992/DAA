#!/bin/bash
# DAA (Decompose, Align, and Adapt) Training Script
# Zero-Shot Setting: RF-UC (Rare First - Unseen Composition)
# Tests generalization on rare HOI compositions
#
# Usage: ./scripts/training/RF-UC_DAA.sh

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

# Create logs directory if it doesn't exist
mkdir -p logs

# Log file with timestamp
LOG_FILE="logs/RF-UC_DAA_$(date +%Y%m%d_%H%M%S).log"

# Check if already running in background
if [ -f "logs/RF-UC_DAA.pid" ]; then
    PID=$(cat logs/RF-UC_DAA.pid)
    if ps -p $PID > /dev/null 2>&1; then
        echo "RF-UC_DAA training is already running (PID: $PID)"
        echo "Log file: $(ls -t logs/RF-UC_DAA_*.log | head -1)"
        exit 1
    fi
fi

# Function to run the actual training
run_training() {
    let port=$RANDOM%5000+5000
    let id=$RANDOM%5000+5000
    gpu_num=4
    export WANDB_API_KEY="068d1e49777f840604ce937322e67fc54531c055"
    export WANDB__SERVICE_WAIT=300
    export CUDA_VISIBLE_DEVICES=0,1,2,3

    echo "=========================================="
    echo "Starting RF-UC_DAA Training"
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
             --output-dir checkpoints/RF-UC_DAA \
             --wandb_run_name "RF-UC_DAA_Alpha0.5_20ep" \
             --dataset hicodet --zs --zs_type rare_first --num_classes 117 \
             --num-workers 8 --epochs 20 --batch-size 16 \
             --use_hotoken --use_prompt --use_exp --CSC --N_CTX 36 \
             --use_insadapter --adapt_dim 32 --use_prior --adapter_alpha 1. \
             --use_attributes \
             --attr_rank 64 \
             --attr_loss_weight 0.5 \
             --attr_json_path data/hico_verb_attributes.json \
             --attr_gating learnable \
             --attr_combine_weight 0.5 \
             --lr-vit 1e-4 --lr-head 1e-3 --lr-drop 10 \
             --print-interval 100

    echo ""
    echo "=========================================="
    echo "RF-UC_DAA Training Finished"
    echo "Date: $(date)"
    echo "=========================================="

    rm -f logs/RF-UC_DAA.pid
}

# Run in background with nohup
echo "Starting RF-UC_DAA training in background..."
echo "Log file: $LOG_FILE"
nohup bash -c "$(declare -f run_training); run_training" > "$LOG_FILE" 2>&1 &
echo $! > logs/RF-UC_DAA.pid
echo "Training started with PID: $(cat logs/RF-UC_DAA.pid)"
echo "To check progress: tail -f $LOG_FILE"
echo "To stop: kill \$(cat logs/RF-UC_DAA.pid)"

# Note: RF-UC focuses on rare compositions (e.g., "ride elephant").
# Attribute decomposition should help compose known verbs with rare objects.
