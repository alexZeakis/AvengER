#!/bin/bash

# B2: How does Blocking Granularity affect the results?

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

# List of block types
blocks=("sparkly/q2i" "sgtrt5/q2i" "sgtrt5/intersection")

# Loop over each directory
for dir in "${directories[@]}"; do
    echo "Processing directory: $dir"
    
    # Loop over each block type
    for block in "${blocks[@]}"; do
        echo "Using block: $block with log_dir: $log_dir and sample_dir: $sample_dir"
        
        # Run build_prompt.py
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../../log/prompts/blocking/b2/$block/" \
        --in_dir "../../../data/ccer/duplicated/original/" \
        --sample_dir "../../../data/ccer/duplicated/sample/${block}/PT/" \
        --seed 1924 \
        --serialization "DITTO" \
        --task_description "SELECT"
        
        # Run run_prompt.py
        python ../run_prompt.py \
        --dataset "$dir" \
        --model "llama3.1:latest" \
        --logdir "../../../log/responses/blocking/b2/$block/" \
        --in_dir "../../../log/prompts/blocking/b2/$block/"
    done
done

