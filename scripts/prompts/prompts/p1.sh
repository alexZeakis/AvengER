#!/bin/bash

#P1: How does In-Context Learning affect effectiveness?

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9" )

models=("llama3.1:latest")

# Loop over each directory and run the Python script
for dir in "${directories[@]}"; do
    echo "Processing directory: $dir"
    
    python ../build_prompt.py \
    --dataset "$dir" \
    --logdir "../../../log/prompts/prompts/p1/ZS/"  \
    --in_dir "../../../data/ccer/cleaned/original/" \
    --sample_dir "../../../data/ccer/cleaned/sample/sgtrt5/intersection/PT/" \
    --seed 1924 \
    --serialization "DITTO" \
    --task_description "SELECT"
    
    for model in "${models[@]}"; do
        python ../run_prompt.py \
        --dataset "$dir" \
        --model "$model"\
        --logdir "../../../log/responses/prompts/p1/ZS/$model/"  \
        --in_dir "../../../log/prompts/prompts/p1/ZS/"
    done
    
    python ../build_prompt.py \
    --dataset "$dir" \
    --logdir "../../../log/prompts/prompts/p1/FS/"  \
    --in_dir "../../../data/ccer/cleaned/original/" \
    --sample_dir "../../../data/ccer/cleaned/sample/sgtrt5/intersection/PT/" \
    --seed 1924 \
    --serialization "DITTO" \
    --task_description "SELECT" \
    --examples "SELECT"
    
    for model in "${models[@]}"; do
        python ../run_prompt.py \
        --dataset "$dir" \
        --model "$model"\
        --logdir "../../../log/responses/prompts/p1/FS/$model/"  \
        --in_dir "../../../log/prompts/prompts/p1/FS/"
    done

done
