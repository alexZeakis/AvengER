# AvengER
AvengER: Ensembling and Fine-Tuning LLMs for SELECT Prompts in Entity Resolution

# Instructions

## Environment
To create environment, run:
```
python3.10 -m venv AvengER_Env
source AvengER_Env/bin/activate
pip install -r requirements.txt
```

## Datasets
Datasets can be found [here](data/ccer/cleaned/).

## Experiments
- Datasets: [Blocking](scripts/blocking/sgtrt5/README.md) [Sampling](scripts/datasets/README.md)
- Post-Blocking Strategies: [Experiments](scripts/prompts/blocking/README.md) [Evaluations](scripts/evaluate/blocking/README.md)
- Prompts: [Experiments](scripts/prompts/prompts/README.md) [Evaluations](scripts/evaluate/prompts/README.md)
- Voting: [Experiments](scripts/prompts/voting/README.md) [Evaluations](scripts/evaluate/voting/README.md)
- Fine-Tuning: [Experiments](scripts/prompts/fine_tuning/README.md) [Evaluations](scripts/evaluate/fine_tuning/README.md)

## Models
You can find the fine-tuned version of Mistral [here](https://huggingface.co/alexZeakis/AvengER-mistral-v0.3/) and the fine-tuned version of Llama [here](https://huggingface.co/alexZeakis/AvengER-llama-3.1/).


