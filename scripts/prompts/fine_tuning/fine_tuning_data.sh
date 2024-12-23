#!/bin/bash

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

seeds=(1924 1913 1941 1830 1204 1453 1940 1974 1981 1994)

# Loop over each seed and directory, and run the Python scripts
for dir in "${directories[@]}"; do
    for seed in "${seeds[@]}"; do

        echo "Processing directory: $dir with seed: $seed"
        
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../../log/prompts/fine_tuning/data/train/$seed/"  \
        --in_dir "../../../data/ccer/duplicated/original/" \
        --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/FT/" \
        --seed $seed \
        --serialization "DITTO" \
        --task_description "EXPLAIN"
    
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../../log/prompts/fine_tuning/data/test/$seed/"  \
        --in_dir "../../../data/ccer/duplicated/original/" \
        --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/PT/" \
        --seed $seed \
        --serialization "DITTO" \
        --task_description "EXPLAIN"
    done
    
    python ../build_prompt.py \
    --dataset "$dir" \
    --logdir "../../../log/prompts/fine_tuning/data/test_q2i/1924/"  \
    --in_dir "../../../data/ccer/duplicated/original/" \
    --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/q2i/PT/" \
    --seed 1924 \
    --serialization "DITTO" \
    --task_description "EXPLAIN"
done
