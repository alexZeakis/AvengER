#!/bin/bash

# Running Hybrid Post-Blocking strategy

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

# List of block types
blocks=("sgtrt5/q2i")

# Loop over each directory
for dir in "${directories[@]}"; do
    echo "Processing directory: $dir"
    
    # Loop over each block type
    for block in "${blocks[@]}"; do
        echo "Using block: $block"

        # Run build_prompt.py
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../../log/prompts/blocking/b3/$block/MATCH/" \
        --in_dir "../../../data/ccer/cleaned/original/" \
        --sample_dir "../../../data/ccer/cleaned/sample/${block}/PT/" \
        --serialization "DITTO" \
        --task_description "MATCH" \
        --reverse True
        
        # Run run_prompt.py
        python ../run_prompt.py \
        --dataset "$dir" \
        --model "google/flan-t5-xl" \
        --logdir "../../../log/responses/blocking/b3/$block/MATCH/" \
        --in_dir "../../../log/prompts/blocking/b3/$block/MATCH/" \
        --log_prob True

        # Run build_prompt.py
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../../log/prompts/blocking/b3/$block/SELECT/" \
        --in_dir "../../../data/ccer/cleaned/original/" \
        --sample_dir "../../../data/ccer/cleaned/sample/${block}/COMEM/" \
        --serialization "DITTO" \
        --task_description "SELECT" 
        
        # Run run_prompt.py
        python ../run_prompt.py \
        --dataset "$dir" \
        --model "llama3.1:latest" \
        --logdir "../../../log/responses/blocking/b3/$block/SELECT/" \
        --in_dir "../../../log/prompts/blocking/b3/$block/SELECT/"
        
    done
done

