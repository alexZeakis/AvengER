#!/bin/bash

#V2: How do different voting strategies perform?

# List of directories
#directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")
directories=("D8")

# List of seeds
#models=("llama3.1:latest" "qwen2.5:32b")
models=("qwen2.5:32b")

# Loop over each seed and directory, and run the Python scripts
for dir in "${directories[@]}"; do
    python ../build_prompt.py \
    --dataset "$dir" \
    --logdir "../../../log/prompts/voting/v5/judge/"  \
    --in_dir "../../../data/ccer/duplicated/original/" \
    --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/PT/" \
    --seed 1924 \
    --serialization "DITTO" \
    --task_description "SELECT" \
    --experts "../../../log/responses/prompts/p2/EXPLAIN/" 
    
    for model in "${models[@]}"; do
        python ../run_prompt.py \
        --dataset "$dir" \
        --model "$model"\
        --logdir "../../../log/responses/voting/v5/judge/$model/"  \
        --in_dir "../../../log/prompts/voting/v5/judge/"
    done
done
