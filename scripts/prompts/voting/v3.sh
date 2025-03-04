#!/bin/bash

# Aggregated Majority

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

# List of seeds
#seeds=(1924 1913 1941 1830 1204 1453 1940 1974 1981 1994)
seeds=(1924 1913 1941 1830 1204)

# List of models
models=("llama3.1:latest" "mistral:latest" "orca2:7b")

# Loop over each seed and directory, and run the Python scripts
for seed in "${seeds[@]}"; do
    for dir in "${directories[@]}"; do
        echo "Processing directory: $dir with seed: $seed"
        
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../../log/prompts/voting/v3/$seed/"  \
        --in_dir "../../../data/ccer/cleaned/original/" \
        --sample_dir "../../../data/ccer/cleaned/sample/sgtrt5/intersection/PT/" \
        --seed "$seed" \
        --serialization "DITTO" \
        --task_description "EXPLAIN"
        
        for model in "${models[@]}"; do
            python ../run_prompt.py \
            --dataset "$dir" \
            --model "$model"\
            --logdir "../../../log/responses/voting/v3/$seed/$model/"  \
            --in_dir "../../../log/prompts/voting/v3/$seed/"
        done
    done
done
