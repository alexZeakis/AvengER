#!/bin/bash

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9" )

# Loop over each directory and run the Python script
for dir in "${directories[@]}"; do
    echo "Processing directory: $dir"
    python serialization.py \
    --dataset "$dir" \
    --model "sgtrt5" \
    --logfile "../../../log/blocking/serialization.txt" \
    --in_dir "../../../data/ccer/duplicated/original/" \
    --out_dir "../../../embeddings/" \
    --device "cuda:1"
    
    python blocking.py \
    --dataset "$dir" \
    --model "sgtrt5" \
    --logdir "../../../log/blocking/"  
    --in_dir "../../../data/ccer/duplicated/original/" 
    --emb_dir "../../../embeddings/" 
    --device "cuda:1" 
    --k 10
done
