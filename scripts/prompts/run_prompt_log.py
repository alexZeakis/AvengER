from functools import partial
import math
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class MatchingSQ:
    def __init__(self, model_name="google/flan-t5-xl"):
        torch.nn.CrossEntropyLoss = partial(torch.nn.CrossEntropyLoss, reduction="none")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, device_map="auto",
                                                      torch_dtype=torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def cal_log_probs(self, sources, targets, ):
        inputs = self.tokenizer(text=sources, text_target=targets, padding=True,
                                truncation=True, return_tensors="pt").to("cuda")
        inputs["labels"][inputs["labels"] == self.tokenizer.pad_token_id] = -100
        with torch.inference_mode():
            outputs = self.model(**inputs, return_dict=True)
            log_probs = (-outputs.loss).view(inputs.labels.size(0), -1).mean(dim=1)
        return log_probs.tolist()

    def rank(self, prompt, N=4, keep_neg=False):
        result = {}
        targets = ["Yes", "No"]
        for cid, batch_prompt in prompt.items():
            local_probs = self.cal_log_probs(batch_prompt, targets)
            if local_probs[0] >= local_probs[1]: # if Yes >= No
                result[cid] = math.exp(local_probs[0])
            else:
                if keep_neg:
                    result[cid] = -math.exp(local_probs[1])
                else: #this can be filtered, since we only want Positive
                    pass 
        result = sorted(result.items(), key=lambda x: x[1], reverse=True)
        result = result[:N]
        return result
