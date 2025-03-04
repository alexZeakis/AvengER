# AvengER
AvengER: Ensembling and Fine-Tuning LLMs for SELECT Prompts in Entity Resolution

```
python3.10 -m venv AvengER_Env
source AvengER_Env/bin/activate
pip install -r requirements.txt
```

# Instructions

## Datasets
### Blocking
To run S-GTR-T5:
```
./run_blocking.sh
```

### Sampling Datasets
To sample the datasets and keep the results of S-GTR-T5:
```
python sample_datasets.py
```

To pick examples based on the unsampled entities of S-GTR-T5:
```
python example_datasets.py
```

To pick data for fine-tuning based on the unsampled entities of S-GTR-T5:
```
python unseen_datasets.py
```

## Experiments


### Main Results
####TODO

## Evaluations
####TODO

