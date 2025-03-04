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

def find_true(dir_path):
    total_true = {}
    for file in os.listdir(dir_path):
        if not file.endswith('.json'):
            continue
        with open(dir_path + file) as f:
            j = json.load(f)
            true = []
            for line in j['responses']:
                if line['ground_truth'] != -1:    
                    true.append((line['query_id'], line['ground_truth']))
            
        total_true[j['settings']['dataset']] = set(true)
    return total_true

def calc_scores(dir_path, total_true=None):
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
        
        if total_true is None:
            true = set(true)
        else:
             true = total_true[j['settings']['dataset']]
        # true = set(ground_results) #TODO: Original ground_truth
        preds = set(preds)
        
        # if 'D2' in file:
        #     print(preds)
        recall, precision, f1 = evaluate(true, preds)
        
        log = {k:v for k,v in j['settings'].items() if k not in ['in_dir', 'logdir']}
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        log['time'] = total_time
        log['size'] = total_size
        log['len'] = len(j['responses'])
        scores.append(log)
        
    scores = pd.DataFrame(scores)
    return scores



def find_preds_file(response_file, ground=False):
    true, preds = [], []
    total_time = 0
    total_size = 0
    with open(response_file) as f:
        j = json.load(f)
        if ground:
            # prompt_file = response_file.replace('responses', 'prompts')
            prompt_file = j['settings']['logdir'] + j['settings']['dataset'] + '.json'
            options = {}
            with open(prompt_file) as f:
                j2 = json.load(f)
                for line in j2['prompts']:
                    options[line['query_id']] = line['options']
        
        m = j['settings']['model']
        for line in j['responses']:
            qid = line['query_id']
            
            t_preds = find_integer(line['response'], m)
            
            if len(t_preds)==0:
                pred = -1 # llm gave no prediction
            elif len(t_preds) == 1:
                pred = t_preds[0] # only one prediction, desired behavior
            else:
                pred = t_preds[-1] # probably the last number is the predicted one
            
            if line['ground_truth'] != -1:    
                if ground:
                    true.append((qid, line['ground_truth']))
                else:
                    true.append((qid, line['answer']))

            if ground:
                if 0 < pred <= len(options[qid]):
                    pred = options[qid][pred-1]
                else:
                    pred = -1
            
            if pred > 0: # not "error or None of the above"
                preds.append((qid, pred))
            total_time += line['time']
            total_size += len(line['response'])
        total_size /= len(j['responses'])            
    return {'seed': j['settings']['seed'], 'dataset': j['settings']['dataset'],
            'model': j['settings']['model'],
            'preds': preds, 'true': true,
            'time': total_time, 'size': total_size}
    

def calc_scores_2(dir_path, total_true=None):
    scores = []
    for file in os.listdir(dir_path):
        log = find_preds_file(dir_path + file, ground=total_true is not None)
        if total_true is None:
            true = set(log.pop('true'))
        else:
             true = total_true[file.split('.')[0]]
        
        preds = set([(k,v) for (k,v) in log.pop('preds')])
        
        # if 'D2' in file:
        #     print(true)
        #     print(preds)  
        
        recall, precision, f1 = evaluate(true, preds)
        
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        scores.append(log)
        
    scores = pd.DataFrame(scores)
    return scores



def transform_series(scores, cols=None, measure='f1'):
    scores = scores[['dataset', measure]].set_index('dataset')
    if cols is None:
        scores = scores.T.values[0]
    else:
        # valid_cols = [col for col in cols if col in scores.index]
        # scores = scores.loc[valid_cols].T.values[0]
        scores = scores.reindex(cols, fill_value=0).T.values[0]
    return scores


def transform_series_2(scores, extras={}, metric='f1'):
    x = scores[['dataset', metric]].set_index('dataset')
    x.loc['Mean', :] = x.mean()
    x.loc['Rsp. Size', :] = scores['size'].mean()
    x.loc['Time', :] = scores['time'].mean()
    x = x.to_dict()[metric]
    
    for col in ['model']:
        x[col] = scores[col][0]
        
    for k,v in extras.items():
        x[k] = v

    return x

# Function to apply styles
def highlight_values(series):
    # Get indices of the highest and second-highest values
    sorted_vals = series.drop_duplicates().sort_values(ascending=False)
    first_val = sorted_vals.iloc[0]
    if sorted_vals.shape[0] > 1: 
        second_val = sorted_vals.iloc[1]
    
    res = []
    for index, row in series.items():
        if row == first_val:
            res += [fr'\textbf{{{row}}}']
        elif second_val is not None and row == second_val:
            res += [fr'\underline{{{row}}}']
        else:
            res += [fr'{row}']
    return res

# Apply the styling for LaTeX
def latex_style(df):
    columns_to_style = ['D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8', 'D9', 'Mean']
    styled_df = df.copy()
    for col in columns_to_style:
        if col in df.columns:
            styled_df[col] = highlight_values(df[col])
    return styled_df