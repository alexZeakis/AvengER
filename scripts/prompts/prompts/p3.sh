#!/bin/bash

#P2: Is the performance of a model affected by the Serialization of an entity?

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9" )

## List of serialization options
#serializations=("DITTO" "schema_agnostic" "llm")
## Corresponding in_dir for each serialization option
#in_dirs=("../../../data/ccer/duplicated/original/" "../../../data/ccer/duplicated/original/" "../../../data/ccer/duplicated/llm/")

# List of serialization options
serializations=( "schema_agnostic" "llm")
# Corresponding in_dir for each serialization option
in_dirs=("../../../data/ccer/duplicated/original/" "../../../data/ccer/duplicated/llm/")

# Loop over each directory
for dir in "${directories[@]}"; do
    echo "Processing directory: $dir"

    # Loop over each serialization and corresponding in_dir
    for i in "${!serializations[@]}"; do
        serialization="${serializations[$i]}"
        in_dir="${in_dirs[$i]}"
        
        echo "Using serialization: $serialization and in_dir: $in_dir"
        
        python ../build_prompt.py \
        --dataset "$dir" \
        --logdir "../../../log/prompts/prompts/p3/$serialization/"  \
        --in_dir "$in_dir" \
        --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/PT/" \
        --seed 1924 \
        --serialization "$serialization" \
        --task_description "SELECT"
        
        python ../run_prompt.py \
        --dataset "$dir" \
        --model "llama3.1:latest" \
        --logdir "../../../log/responses/prompts/p3/$serialization/"  \
        --in_dir "../../../log/prompts/prompts/p3/$serialization/"
    done
done
