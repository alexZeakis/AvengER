#!/bin/bash

#F3: How does fine-tuning affect the position bias of a model?

# List of directories
directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9")

# List of seeds
seeds=(1924 1913 1941 1830 1204 1453 1940 1974 1981 1994)

#model="mistral-v0.3-instruct"
model="llama3.1"

<<xom
for dir in "${directories[@]}"; do
   # Loop over each seed and directory, and run the Python scripts
   for seed in "${seeds[@]}"; do
       python ../build_prompt.py \
       --dataset "$dir" \
       --logdir "../../../log/prompts/fine_tuning/f3/pretrained/$seed/"  \
       --in_dir "../../../data/ccer/cleaned/original/" \
       --sample_dir "../../../data/ccer/cleaned/sample/sgtrt5/intersection/PT/" \
       --seed "$seed" \
       --serialization "DITTO" \
       --task_description "EXPLAIN"
       
       python ../run_prompt.py \
       --dataset "$dir" \
       --model "llama3.1:latest"\
       --logdir "../../../log/responses/fine_tuning/f3/pretrained/$seed/" \
       --in_dir "../../../log/prompts/fine_tuning/f3/pretrained/$seed/" 
   done
done
xom

<<xom 
python create_dataset.py \
   --in_dir "../../../log/prompts/fine_tuning/data/train/" \
   --out_dir "../../../log/prompts/fine_tuning/f3/" \
   --mode "train" \
   --seeds 1924
     
python train_model.py \
   --in_dir "../../../log/prompts/fine_tuning/f3/" \
   --log_dir "../../../log/fine_tuning/f3/" \
   --out_dir "../../../log/fine_tuning/f3/" \
   --model "$model"       
xom
  
for seed in "${seeds[@]}"; do
   python create_dataset.py \
     --in_dir "../../../log/prompts/fine_tuning/data/test/" \
     --out_dir "../../../log/prompts/fine_tuning/f3/finetuned/$seed/" \
     --mode "test" \
     --seeds $seed

   for dir in "${directories[@]}"; do
      echo "Processing directory: $dir with seed: $seed"
      
      python test_model.py \
        --dataset "$dir" \
        --model_path "../../../log/fine_tuning/f1/$model/" \
        --in_dir "../../../log/prompts/fine_tuning/f3/finetuned/$seed/"  \
        --log_dir "../../../log/responses/fine_tuning/f3/fine_tuned_2/$seed/" 
   done
done   

