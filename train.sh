#!/bin/bash
# train.sh - Run all 24 ADMET tasks with DDP (multi-GPU) support
# Total: 24 tasks × 10 runs = 240 training runs

set -e  # Exit on error

# All 24 ADMET tasks
TASKS=(
    "HIA"
    "OB"
    "p-gp inhibitor"
    "p-gp substrates"
    "BBB"
    "Respiratory toxicity"
    "Hepatotoxicity"
    "half-life"
    "CL"
    "Cardiotoxicity1"
    "Cardiotoxicity10"
    "Cardiotoxicity30"
    "Cardiotoxicity5"
    "CYP1A2"
    "CYP2C19"
    "CYP2C9"
    "CYP2D6"
    "CYP3A4"
    "Acute oral toxicity (LD50)"
    "IGC50"
    "ESOL"
    "logD"
    "Caco-2 permeability"
    "PPB"
)

# ========================== DDP Configuration ==========================
# Number of GPUs to use for distributed training
NUM_GPUS=8
# Set to "True" to enable DDP, "False" for single-GPU training
USE_DDP=True
# Number of independent runs for each task
NUM_RUNS=10

# Create result and log directories
mkdir -p ./result
mkdir -p ./log
mkdir -p ./checkpoints

echo "==========================================="
echo "Starting ADMET benchmark training"
echo "Total tasks: ${#TASKS[@]}"
echo "Runs per task: $NUM_RUNS"
echo "Total training runs: $((${#TASKS[@]} * NUM_RUNS))"
if [ "$USE_DDP" = "True" ]; then
    echo "Mode: Distributed (DDP) with $NUM_GPUS GPUs"
else
    echo "Mode: Single GPU"
fi
echo "==========================================="

# Track overall progress
TOTAL_RUNS=$((${#TASKS[@]} * NUM_RUNS))
GLOBAL_COMPLETED=0

# Outer loop: 10 runs
for run in $(seq 1 $NUM_RUNS); do
    echo ""
    echo "######################################################"
    echo "# Starting Run $run/$NUM_RUNS"
    echo "######################################################"

    # Inner loop: 24 tasks
    for i in {0..23}; do
        TASK=${TASKS[$i]}
        GLOBAL_COMPLETED=$((GLOBAL_COMPLETED + 1))
        echo ""
        echo "==========================================="
        echo "[$GLOBAL_COMPLETED/$TOTAL_RUNS] Run $run/$NUM_RUNS - Task: $TASK (Index: $i)"
        echo "==========================================="

        if [ "$USE_DDP" = "True" ]; then
            # Multi-GPU training with torchrun
            torchrun --nproc_per_node=$NUM_GPUS train.py \
                --primary_task_index $i \
                --distributed True \
                --use_primary_centered_gate True \
                --use_chebnet True \
                --use_contrastive True \
                --num_epochs 200 \
                --patience 50 \
                --batch_size 128 \
                --lr 1e-3 \
                --dropout 0.1
        else
            # Single-GPU training
            python train.py \
                --primary_task_index $i \
                --device 0 \
                --distributed False \
                --use_primary_centered_gate True \
                --use_chebnet True \
                --use_contrastive True \
                --num_epochs 200 \
                --patience 50 \
                --batch_size 128 \
                --lr 1e-3 \
                --dropout 0.1
        fi

        echo "Completed: Run $run - $TASK"
    done

    echo ""
    echo "######################################################"
    echo "# Completed Run $run/$NUM_RUNS"
    echo "######################################################"
done

echo ""
echo "==========================================="
echo "All training completed!"
echo "Total runs completed: $GLOBAL_COMPLETED"
echo "Results saved in ./result/"
echo "Logs saved in ./log/"
echo "==========================================="
echo ""
