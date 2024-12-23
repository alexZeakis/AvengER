import re
import os
import json
import pandas as pd
from collections import Counter

def calc_recall(true, preds):
    return len(true & preds) / len(true)

def calc_precision(true, preds):
    return len(true & preds) / len(preds)

def f1_score(precision, recall):
    if precision + recall == 0:
        return 0
    return 2 * (precision * recall) / (precision + recall)

def evaluate(true, preds):
    recall = calc_recall(true, preds)
    precision = calc_precision(true, preds)
    f1 = f1_score(precision, recall)
    return recall, precision, f1

def find_integers(input_string):
    # Use regular expression to find all integers in the string
    integers = re.findall(r'-?\b\d+\b', input_string)
    # Convert the found integers from strings to integers
    integers = [int(num) for num in integers]
    return integers


def find_integers_in_brackets(text):
    # Use regex to find all numbers enclosed in square brackets
    integers = re.findall(r'\[(\d+)\]', text)
    # Convert the found integers from strings to integers
    integers = [int(num) for num in integers]
    return integers

def find_integers_in_brackets_orca(text):
    # Use regex to find all numbers enclosed in square brackets
    # pattern = r'### Final answer: \[(\d+)\]'
    pattern = r'### Final answer:\s*(?:\{[^}]+\}\s*)?\[(\d+)\]'
    integers = re.findall(pattern, text)
    # Convert the found integers from strings to integers
    integers = [int(num) for num in integers]
    if len(integers) == 0: #Most likely answered None or paraphrased this one.
        integers = [0]
        # print(text)
    return integers

def find_integer(response, path):
    if 'llama' in path:
        t_preds = find_integers_in_brackets(response)
    elif 'mistral' in path:
        t_preds = find_integers_in_brackets(response)
        if len(t_preds)==0:
            t_preds = find_integers(response) 
    elif 'orca' in path:
        t_preds = find_integers_in_brackets_orca(response)
    else:
        t_preds = find_integers_in_brackets(response)
        if len(t_preds)==0:
            t_preds = find_integers(response)
    return t_preds


def find_confidence_specific(response):
    if re.search(r'[\[\{\(]?Certain[\]\}\)]?', response, re.IGNORECASE):
        conf = 1.0
    elif re.search(r'[\[\{\(]?Moderately-Certain[\]\}\)]?', response, re.IGNORECASE):
        conf = 0.5
    elif re.search(r'[\[\{\(]?Uncertain[\]\}\)]?', response, re.IGNORECASE):
        conf = 0
    else: # cannot find the confidence answer
        conf = 0.5
    return conf

def find_confidence(response, path):
    if 'llama' in path:
        conf = find_confidence_specific(response)
    elif 'mistral' in path:
        conf = find_confidence_specific(response)
    elif 'orca' in path:
        # conf = find_confidence_specific(response)
        conf = 1.0 # orca gives detailed answers, it should be always 1
    else: #cannot find the confidence answer
        conf = 0.5
    return conf

def are_close(value1, value2, threshold=0.002):
    return abs(value1 - value2) < threshold

def calc_scores(dir_path):
    scores = []
    for file in os.listdir(dir_path):
        # print(file)
        if not file.endswith('.json'):
            continue
        true, preds = [], []
        total_time = 0
        with open(dir_path + file) as f:
            j = json.load(f)
            
            total_size = 0
            for line in j['responses']:
                
                t_preds = find_integer(line['response'], dir_path)
                    
                if len(t_preds)==0:
                    pred = -1 # llm gave no prediction
                elif len(t_preds) == 1:
                    pred = t_preds[0] # only one prediction, desired behavior
                else:
                    pred = t_preds[-1] # probably the last number is the predicted one
                
                # if pred > 0 and pred - 1 >= len(j['options']): # error in prediction
                #     pred = -1
                
                if line['ground_truth'] != -1:    
                    true.append((line['query_id'], line['answer']))
                
                if pred > 0: # not "error or None of the above" #TODO
                    preds.append((line['query_id'], pred))
                total_time += line['time']
                total_size += len(line['response'])
            total_size /= len(j['responses'])
        
        true = set(true)
        # true = set(ground_results) #TODO: Original ground_truth
        preds = set(preds)
        
        recall, precision, f1 = evaluate(true, preds)
        
        log = {k:v for k,v in j['settings'].items() if k not in ['in_dir', 'logdir']}
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        log['time'] = total_time
        log['size'] = total_size
        scores.append(log)
        
    scores = pd.DataFrame(scores)
    return scores

comem_select = {'D2': 74.37, 'D3': 49.50, 'D4': 78.91, 'D5': 76.27,
                'D6': 54.77, 'D7': 69.66, 'D8': 42.33, 'D9': 68.79,}
comem_comem = {'D2': 87.62, 'D3': 69.63, 'D4': 90.85, 'D5': 96.74,
                'D6': 84.16, 'D7': 84.82, 'D8': 86.37, 'D9': 84.68,}


def combine_results(log_dir, index=None, values='f1'):
    r_index = 'model' if index is None else index
    df = pd.DataFrame()
    for r_dir in os.listdir(log_dir):
        scores = calc_scores(log_dir+r_dir+"/")
        scores = scores.pivot(index=r_index, columns='dataset', values=values)
        if index is None:
            scores.index = [r_dir]
        df = pd.concat([df, scores])
    return df

def most_frequent_item(lst):
    count = Counter(lst)
    most_common = count.most_common(2)  # Get the two most common items
    
    if len(most_common) == 1:
        return most_common[0][0]  # Only one unique item in the list
    
    if most_common[0][1] == most_common[1][1]:
        return -1  # There's a tie
    else:
        return most_common[0][0]  # The item with the most occurrences

def calc_scores_majority_vote(dir_path, dirs=None):
    scores = []
    model_dirs = os.listdir(dir_path)      
    for file in os.listdir(dir_path+model_dirs[0]):
        if not file.endswith('.json'):
            continue
        
        total_time = 0
        true, preds = [], []
        total_preds = {}
        for model_dir in model_dirs:
            if dirs is not None and model_dir not in dirs:
                continue
            with open(dir_path + model_dir+ "/"+ file) as f:
                j = json.load(f)
                
                for line in j['responses']:
                    
                    t_preds = find_integer(line['response'], model_dir)
                        
                    if len(t_preds)==0:
                        pred = -1 # llm gave no prediction
                    elif len(t_preds) == 1:
                        pred = t_preds[0] # only one prediction, desired behavior
                    else:
                        pred = t_preds[-1] # probably the last number is the predicted one
                    
                    # if pred > 0 and pred - 1 >= len(j['options']): # error in prediction
                    #     pred = -1
                    
                    if line['ground_truth'] != -1:    
                        true.append((line['query_id'], line['answer']))
                    
                    if pred > 0: # not "error or None of the above" #TODO
                        # preds.append((line['query_id'], pred))
                        if line['query_id'] not in total_preds:
                            total_preds[line['query_id']] = []
                        total_preds[line['query_id']].append(pred)
                    total_time += line['time']
        
        for k, votes in total_preds.items():
            pred = most_frequent_item(votes)
            preds.append((k, pred))
            
        true = set(true)
        # true = set(ground_results) #TODO: Original ground_truth
        preds = set(preds)
        
        recall, precision, f1 = evaluate(true, preds)
        
        log = {k:v for k,v in j['settings'].items() if k not in ['in_dir', 'logdir']}
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        log['time'] = total_time
        scores.append(log)
        
    scores = pd.DataFrame(scores)
    return scores


def calc_scores_any_vote(dir_path):
    scores = []
    model_dirs = os.listdir(dir_path)      
    for file in os.listdir(dir_path+model_dirs[0]):
        total_time = 0
        true, preds = [], []
        for model_dir in model_dirs:
            with open(dir_path + model_dir+ "/"+ file) as f:
                j = json.load(f)
                
                for line in j['responses']:
                    
                    t_preds = find_integer(line['response'], model_dir)
                        
                    if len(t_preds)==0:
                        pred = -1 # llm gave no prediction
                    elif len(t_preds) == 1:
                        pred = t_preds[0] # only one prediction, desired behavior
                    else:
                        pred = t_preds[-1] # probably the last number is the predicted one
                    
                    # if pred > 0 and pred - 1 >= len(j['options']): # error in prediction
                    #     pred = -1
                    
                    if line['ground_truth'] != -1:    
                        true.append((line['query_id'], line['answer']))
                    
                    if pred > 0: # not "error or None of the above" #TODO
                        preds.append((line['query_id'], pred))
                    total_time += line['time']
        
        true = set(true)
        # true = set(ground_results) #TODO: Original ground_truth
        preds = set(preds)
        
        recall, precision, f1 = evaluate(true, preds)
        
        log = {k:v for k,v in j['settings'].items() if k not in ['in_dir', 'logdir']}
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        log['time'] = total_time
        scores.append(log)
        
    scores = pd.DataFrame(scores)
    return scores

def calc_scores_weighted_vote(dir_path, weights):
    scores = []
    model_dirs = os.listdir(dir_path)
    
    # Ensure the length of weights matches the number of models
    assert len(weights) == len(model_dirs), "The number of weights must match the number of models."
    
    for file in os.listdir(dir_path + model_dirs[0]):
        total_time = 0
        true, preds = [], []
        total_preds = {}
        
        for i, model_dir in enumerate(model_dirs):
            with open(dir_path + model_dir + "/" + file) as f:
                j = json.load(f)
                
                for line in j['responses']:
                    t_preds = find_integer(line['response'], model_dir)
                    
                    if len(t_preds) == 0:
                        pred = -1  # llm gave no prediction
                    elif len(t_preds) == 1:
                        pred = t_preds[0]  # only one prediction, desired behavior
                    else:
                        pred = t_preds[-1]  # probably the last number is the predicted one
                    
                    if line['ground_truth'] != -1:
                        true.append((line['query_id'], line['answer']))
                    
                    if pred > 0:  # not "error or None of the above"
                        if line['query_id'] not in total_preds:
                            total_preds[line['query_id']] = []
                        # Store predictions along with their associated weight
                        m = model_dir.replace('%3A', ':')
                        total_preds[line['query_id']].append((pred, weights[m]))
                    total_time += line['time']
        
        # Perform weighted voting
        for k, weighted_votes in total_preds.items():
            # Aggregate predictions based on weighted voting
            vote_count = {}
            for pred, weight in weighted_votes:
                if pred not in vote_count:
                    vote_count[pred] = 0
                vote_count[pred] += weight
            
            # Find the prediction with the highest weighted sum
            pred = max(vote_count, key=vote_count.get)
            preds.append((k, pred))
        
        true = set(true)
        preds = set(preds)
        
        recall, precision, f1 = evaluate(true, preds)
        
        log = {k: v for k, v in j['settings'].items() if k not in ['in_dir', 'logdir']}
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        log['time'] = total_time
        scores.append(log)
    
    scores = pd.DataFrame(scores)
    return scores

def calc_scores_confidence_vote(dir_path):
    scores = []
    model_dirs = os.listdir(dir_path)
    
    for file in os.listdir(dir_path + model_dirs[0]):
        total_time = 0
        true, preds = [], []
        total_preds = {}
        
        for i, model_dir in enumerate(model_dirs):
            with open(dir_path + model_dir + "/" + file) as f:
                j = json.load(f)
                
                for line in j['responses']:
                    t_preds = find_integer(line['response'], model_dir)
                    confidence = find_confidence(line['response'], model_dir)
                    
                    if len(t_preds) == 0:
                        pred = -1  # llm gave no prediction
                    elif len(t_preds) == 1:
                        pred = t_preds[0]  # only one prediction, desired behavior
                    else:
                        pred = t_preds[-1]  # probably the last number is the predicted one
                    
                    if line['ground_truth'] != -1:
                        true.append((line['query_id'], line['answer']))
                    
                    if pred > 0:  # not "error or None of the above"
                        if line['query_id'] not in total_preds:
                            total_preds[line['query_id']] = []
                        # Store predictions along with their associated weight
                        m = model_dir.replace('%3A', ':')
                        total_preds[line['query_id']].append((pred, confidence))
                    total_time += line['time']
        
        # Perform weighted voting
        for k, weighted_votes in total_preds.items():
            # Aggregate predictions based on weighted voting
            vote_count = {}
            for pred, weight in weighted_votes:
                if pred not in vote_count:
                    vote_count[pred] = 0
                vote_count[pred] += weight
            
            # Find the prediction with the highest weighted sum
            pred = max(vote_count, key=vote_count.get)
            preds.append((k, pred))
        
        true = set(true)
        preds = set(preds)
        
        recall, precision, f1 = evaluate(true, preds)
        
        log = {k: v for k, v in j['settings'].items() if k not in ['in_dir', 'logdir']}
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        log['time'] = total_time
        scores.append(log)
    
    scores = pd.DataFrame(scores)
    return scores

def transform_series(scores, cols=None):
    scores = scores[['dataset', 'f1']].set_index('dataset')
    if cols is None:
        scores = scores.T.values[0]
    else:
        # valid_cols = [col for col in cols if col in scores.index]
        # scores = scores.loc[valid_cols].T.values[0]
        scores = scores.reindex(cols, fill_value=0).T.values[0]
    return scores