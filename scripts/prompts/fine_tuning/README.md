# Fine-Tuning

To create all prompts for training and testing, run
```
./fine_tuning_data.sh
```

To fine-tune and test models, run:
```
./f1.sh
```

To run tests on multiple permutations on prompts and test sensitivity of fine-tuned models, run:
```
./f3.sh
```

To fine-tune models on prompts with no Post-Blocking, run:
```
./f4.sh
```

Notice that each experiment will fine-tune a model. In case the model is already fine-tuned, e.g. executed f1.sh and then f3.sh, comment the appropriate lines in f3.sh, to avoid redundant computations.