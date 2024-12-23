#!/bin/bash

#P3: Does enhancing a prompt with an explanation or a confidence measure improve a model?


# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

# List of models
models=("llama3.1:latest" "mistral:latest" "orca2:7b")

prompts=("SELECT" "EXPLAIN" "CONFIDENCE")

for prompt in "${prompts[@]}"; do
    for dir in "${directories[@]}"; do
        echo "Processing directory: $dir with seed: $seed"
            
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../log/prompts/prompts/p2/$prompt/"  \
        --in_dir "../../data/ccer/duplicated/original/" \
        --sample_dir "../../data/ccer/duplicated/sample/sgtrt5/intersection/PT/" \
        --seed 1924 \
        --serialization "DITTO" \
        --task_description "$prompt" \
        
        for model in "${models[@]}"; do
            python ../run_prompt.py \
            --dataset "$dir" \
            --model "$model"\
            --logdir "../../log/responses/prompts/p2/$prompt/$model/"  \
            --in_dir "../../log/prompts/prompts/p2/$prompt/"
        done
    done
done
