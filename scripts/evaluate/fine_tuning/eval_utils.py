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
            
            fine_tune = 'fine_tuning' in j['settings']['model']
            # fine_tune = False
            
            total_size = 0
            for line in j['responses']:
                
                t_preds = find_integer(line['response'], dir_path)
                # if 'D2' in file:
                #     print(line['query_id'], t_preds)
                    
                if len(t_preds)==0:
                    pred = -1 # llm gave no prediction
                elif len(t_preds) == 1:
                    pred = t_preds[0] # only one prediction, desired behavior
                else:
                    if fine_tune:
                        pred = t_preds[0] # Fine-Tuned were trained to report answer at beginning.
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
        if '/' in log['model']:
            log['model'] = log['model'].split('/')[-2]
        log['model'] = log['model'].replace(':latest', '')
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


# def combine_results(log_dir, index=None, values='f1'):
#     r_index = 'model' if index is None else index
#     df = pd.DataFrame()
#     for r_dir in os.listdir(log_dir):
#         scores = calc_scores(log_dir+r_dir+"/")
#         scores = scores.pivot(index=r_index, columns='dataset', values=values)
#         if index is None:
#             scores.index = [r_dir]
#         df = pd.concat([df, scores])
#     return df

def combine_results(log_dir, extras=[]):
    df = []
    for r_dir in os.listdir(log_dir):
        scores = calc_scores(log_dir+r_dir+"/")
        df += [transform_series(scores, extras)]        
    return df

# def transform_series(scores, cols=None):
#     scores = scores[['dataset', 'f1']].set_index('dataset')
#     if cols is None:
#         scores = scores.T.values[0]
#     else:
#         # valid_cols = [col for col in cols if col in scores.index]
#         # scores = scores.loc[valid_cols].T.values[0]
#         scores = scores.reindex(cols, fill_value=0).T.values[0]
#     return scores

def transform_series(scores, extras):
    x = scores[['dataset', 'f1']].set_index('dataset')
    x.loc['Mean', :] = x.mean()
    x.loc['Rsp. Size', :] = scores['size'].mean()
    x = x.to_dict()['f1']
    
    for col in ['model']:
        x[col] = scores[col][0]

    for col in extras:
        x[col] = extras[col]
        
    # for col in extras:
    #     x[col] = scores[col]
    # print(x)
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