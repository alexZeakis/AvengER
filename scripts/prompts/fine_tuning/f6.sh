#!/bin/bash

#F6: Evaluate Table-Llama-3.1?

<<xom
python create_dataset.py \
   --in_dir "../../../log/prompts/fine_tuning/data/train/" \
   --out_dir "../../../log/prompts/fine_tuning/f1/" \
   --mode "train" \
   --seeds 1924
xom
python create_dataset.py \
   --in_dir "../../../log/prompts/fine_tuning/data/test/" \
   --out_dir "../../../log/prompts/fine_tuning/f6/" \
   --mode "test" \
   --seeds 1924

directories=("D2" "D3" "D4" "D5" "D6" "D7" "D8" "D9" )
# Loop over each directory and run the Python script
for dir in "${directories[@]}"; do
    echo "Processing directory: $dir"
    python test_model.py \
       --dataset "$dir" \
       --model_path "/mnt/data/entity_matching_embeddings/tablegpt/fine_tune/out/llama3.1/" \
       --in_dir "../../../log/prompts/fine_tuning/f6/" \
       --log_dir "../../../log/responses/fine_tuning/f6/" \
    #break
done
