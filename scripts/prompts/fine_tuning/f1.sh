#!/bin/bash

#F1: How does fine-tuning affects the performance of a model?

python create_dataset.py \
   --in_dir "../../../log/prompts/fine_tuning/data/train/" \
   --out_dir "../../../log/prompts/fine_tuning/f1/" \
   --mode "train" \
   --seeds 1924
python create_dataset.py \
   --in_dir "../../../log/prompts/fine_tuning/data/test/" \
   --out_dir "../../../log/prompts/fine_tuning/f1/" \
   --mode "test" \
   --seeds 1924

models=("llama3.1" "llama3.1-instruct" "mistral-v0.3" "mistral-v0.3-instruct")

for model in "${models[@]}"; do
    python train_model.py \
       --in_dir "../../../log/prompts/fine_tuning/f1/" \
       --log_dir "../../../log/fine_tuning/f1/" \
       --out_dir "../../../log/fine_tuning/f1/" \
       --model "$model"
    
    directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9" )
    # Loop over each directory and run the Python script
    for dir in "${directories[@]}"; do
        echo "Processing directory: $dir"
        python test_model.py \
           --dataset "$dir" \
           --model_path "../../../log/fine_tuning/f1/$model/" \
           --in_dir "../../../log/prompts/fine_tuning/f1/" \
           --log_dir "../../../log/responses/fine_tuning/f1/$model/" \
        #break
    done
done