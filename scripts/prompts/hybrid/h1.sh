#!/bin/bash

#H1: How does an ensemble of fine-tuned models perform?

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

# Loop over each seed and directory, and run the Python scripts
for dir in "${directories[@]}"; do
    echo "Processing directory: $dir with seed: $seed"
    
    python build_prompt.py \
    --dataset "$dir" \
    --logdir "../../../log/prompts/hybrid/"  \
    --in_dir "../../../data/ccer/duplicated/original/" \
    --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/PT/" \
    --seed 1924 \
    --serialization "DITTO" \
    --task_description "SELECT" \
    --experts "../../../log/responses/fine_tuning/f1/"  
    
    python run_prompt.py \
    --dataset "$dir" \
    --model "qwen2.5:32b"\
    --logdir "../../../log/responses/hybrid/"  \
    --in_dir "../../../log/prompts/hybrid/"
done
