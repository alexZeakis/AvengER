#!/bin/bash

#F5: How does the model behave when it is trained to produce more detailed answers?

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

for dir in "${directories[@]}"; do   
    python ../build_prompt.py \
    --dataset "$dir" \
    --logdir "../../../log/prompts/fine_tuning/f5/JUSTIFY/"  \
    --in_dir "../../../data/ccer/duplicated/original/" \
    --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/FT/" \
    --seed 1924 \
    --serialization "DITTO" \
    --task_description "JUSTIFY" \
    
    python ../run_prompt.py \
    --dataset "$dir" \
    --model "llama3.1:latest" \
    --logdir "../../../log/responses/fine_tuning/f5/JUSTIFY/"  \
    --in_dir "../../../log/prompts/fine_tuning/f5/JUSTIFY/"

    python ../build_prompt.py \
    --dataset "$dir" \
    --logdir "../../../log/prompts/fine_tuning/data/train_justify/1924/"  \
    --in_dir "../../../data/ccer/duplicated/original/" \
    --sample_dir "../../../data/ccer/duplicated/sample/sgtrt5/intersection/FT/" \
    --seed 1924 \
    --serialization "DITTO" \
    --task_description "EXPLAIN"
done

python create_dataset.py \
   --in_dir "../../../log/prompts/fine_tuning/data/train_justify/" \
   --out_dir "../../../log/prompts/fine_tuning/f5/data/" \
   --mode "train" \
   --seeds 1924 \
   --expl_dir "../../../log/responses/fine_tuning/f5/JUSTIFY/"
python create_dataset.py \
   --in_dir "../../../log/prompts/fine_tuning/data/test/" \
   --out_dir "../../../log/prompts/fine_tuning/f5/data/" \
   --mode "test" \
   --seeds 1924


models=("llama3.1-instruct" "mistral-v0.3-instruct")

for model in "${models[@]}"; do

    python train_model.py \
       --in_dir "../../../log/prompts/fine_tuning/f5/data/" \
       --log_dir "../../../log/fine_tuning/f5/" \
       --out_dir "../../../log/fine_tuning/f5/" \
       --model "$model"

    directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9" )
    # Loop over each directory and run the Python script
    for dir in "${directories[@]}"; do
        echo "Processing directory: $dir"
        python test_model.py \
           --dataset "$dir" \
           --model_path "../../../log/fine_tuning/f5/$model/" \
           --in_dir "../../../log/prompts/fine_tuning/f5/data/" \
           --log_dir "../../../log/responses/fine_tuning/f5/$model/" \
        #break
    done
done   