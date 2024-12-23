#!/bin/bash

#V1: Do models exhibit complementarity?

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

# List of seeds
models=("llama3.1:latest" "mistral:latest" "orca2:7b")

# List of seeds
seeds=(1924 1913 1941 1830 1204 1453 1940 1974 1981 1994)

# Loop over each seed and directory, and run the Python scripts
for dir in "${directories[@]}"; do
    echo "Processing directory: $dir with seed: $seed"
    
    python ../build_prompt.py \
    --dataset "$dir" \
    --logdir "../../../log/prompts/voting/v1/weighted/"  \
    --in_dir "../../../data/ccer/duplicated/original/" \
    --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/FT/" \
    --seed 1924 \
    --serialization "DITTO" \
    --task_description "EXPLAIN" 
    
    for model in "${models[@]}"; do
        python ../run_prompt.py \
        --dataset "$dir" \
        --model "$model"\
        --logdir "../../../log/responses/voting/v1/weighted/$model/"  \
        --in_dir "../../../log/prompts/voting/v1/weighted/"
    done
done

# Loop over each seed and directory, and run the Python scripts
for seed in "${seeds[@]}"; do
    for dir in "${directories[@]}"; do
        echo "Processing directory: $dir with seed: $seed"
        
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../../log/prompts/voting/v1/seeds/$seed/"  \
        --in_dir "../../../data/ccer/duplicated/original/" \
        --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/PT/" \
        --seed "$seed" \
        --serialization "DITTO" \
        --task_description "EXPLAIN"
        
        for model in "${models[@]}"; do
            python ../run_prompt.py \
            --dataset "$dir" \
            --model "$model"\
            --logdir "../../../log/responses/voting/v1/seeds/$seed/$model/"  \
            --in_dir "../../../log/prompts/voting/v1/seeds/$seed/"
        done
    done
done
