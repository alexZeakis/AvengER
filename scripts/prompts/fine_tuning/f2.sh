#!/bin/bash

#F2: How does training size affect the performance of a fine-tuned model?

sizes=(0.33 0.66 1.0 1.0 1.0)
seeds=("1924" "1924" "1924" "1924 1913 1941" "1924 1913 1941 1830 1204")

# Models
model="mistral-v0.3-instruct"

# Define the number of seeds for each iteration
num_seeds=(1 3 5)

# Run each iteration with a different number of seeds
for i in "${!sizes[@]}"; do
    size=${sizes[i]}
    seed=${seeds[i]}
    
    # Run the dataset creation with the selected seeds for train and test modes
    python create_dataset.py \
       --in_dir "../../../log/prompts/fine_tuning/data/train/" \
       --out_dir "../../../log/prompts/fine_tuning/f2/data_$i/" \
       --mode "train" \
       --seeds $seed

    python create_dataset.py \
       --in_dir "../../../log/prompts/fine_tuning/data/test/" \
       --out_dir "../../../log/prompts/fine_tuning/f2/data_$i/" \
       --mode "test" \
       --seeds 1924

    # Run the model training
    python train_model.py \
       --in_dir "../../../log/prompts/fine_tuning/f2/data_$i/" \
       --log_dir "../../../log/fine_tuning/f2/model_$i/" \
       --out_dir "../../../log/fine_tuning/f2/model_$i/" \
       --model "$model"

    # Run the test on different datasets
    directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")
    for dir in "${directories[@]}"; do
        echo "Processing directory: $dir"
        python test_model.py \
           --dataset "$dir" \
           --model_path "../../../log/fine_tuning/f2/model_$i/$model/" \
           --in_dir "../../../log/prompts/fine_tuning/f2/data_$i/" \
           --log_dir "../../../log/responses/fine_tuning/f2/model_$i/"
    done
    
    echo "Completed iteration $((i + 1))"
done
