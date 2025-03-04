import re
import os
import json
import pandas as pd
from collections import Counter


def find_unexamined_ids(prompt_path, response_path):
    # judge_path = '../../../log/prompts/voting/v2/judge/'
    original_ids = []
    for file in os.listdir(prompt_path):
        j = json.load(open(prompt_path+file))
        for r in j['prompts']:
            original_ids.append((j['settings']['dataset'], r['query_id']))
    original_ids = set(original_ids)
    
    # judge_path = '../../../log/responses/voting/v2/judge/qwen2.5%3A32b/'
    examined_ids = []
    for file in os.listdir(response_path):
        j = json.load(open(response_path+file))
        for r in j['responses']:
            examined_ids.append((j['settings']['dataset'], r['query_id']))
    examined_ids = set(examined_ids)
    
    return original_ids - examined_ids

def calc_recall(true, preds):
    if len(preds) == 0:
        return 0
    return len(true & preds) / len(true)

def calc_precision(true, preds):
    if len(preds) == 0:
        return 0    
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
        conf = 0.75
    elif re.search(r'[\[\{\(]?Uncertain[\]\}\)]?', response, re.IGNORECASE):
        conf = 0.5
    else: # cannot find the confidence answer
        conf = 0.75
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
        conf = 0.75
    return conf

def are_close(value1, value2, threshold=0.002):
    return abs(value1 - value2) < threshold



def find_json_files(directory):
    """
    Recursively finds all JSON files in a given directory.

    Args:
        directory (str): The directory to search in.

    Returns:
        list: A list of paths to JSON files.
    """
    json_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.json'):
                json_files.append(os.path.join(root, file))
    return json_files



def find_preds_file(response_file, ground=False, weights=None, conf=False, ids=None):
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
            
            if ids is not None and (j['settings']['dataset'], qid) in ids: # For Qwen judge
                continue
            
            t_preds = find_integer(line['response'], m)
            if conf:
                confidence = find_confidence(line['response'], m)
                
            # if 'D3' in response_file:
            #     if qid == 24:
            #         print(j['settings']['model'], line['response'])                
            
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
                if weights is not None:
                    if type(weights)==dict:
                        w = weights[m]
                    else: # constant, i.e. w=1
                        w = weights
                else:
                    w = 0
                # w = weights[m] if weights is not None else 0
                if conf:
                    w = confidence
                preds.append((qid, pred, w))
            total_time += line['time']
            total_size += len(line['response'])
        total_size /= len(j['responses'])            
    return {'seed': j['settings'].get('seed'),
            'dataset': j['settings']['dataset'],
            'model': j['settings']['model'],
            'preds': preds, 'true': true,
            'time': total_time, 'size': total_size}
    

def calc_scores(dir_path, ids=None, ground=False, true=None):
    scores = []
    for file in os.listdir(dir_path):
        log = find_preds_file(dir_path + file, ids=ids, ground=ground)
        if true is None:
            temp_true = set(log.pop('true'))
        else:
            temp_true = true[file[:2]]
        preds = set([(k,v) for (k,v,_) in log.pop('preds')])
        
        # if 'D3' in file:
        #     print(preds)
        #     print(true)
        
        recall, precision, f1 = evaluate(temp_true, preds)
        
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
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
    
    
def find_true(dir_path, ground=False):
    scores = {}
    for file in os.listdir(dir_path):
        log = find_preds_file(dir_path + file, ids=None, ground=ground)
        scores[file[:2]] = set(log.pop('true'))
    return scores


def calc_scores_weighted_vote(dir_path, weights=None, conf=False, ground=False,
                              ids=None, true=None):
    
    # out = open('temp_2.txt', 'w')
    scores = []
    total_logs = {}     
    files = find_json_files(dir_path)
    total_size = {}
    for file in files:
        log = find_preds_file(file, weights=weights, conf=conf, ground=ground)
        if log['dataset'] not in total_logs:
            total_logs[log['dataset']] = []
            total_size[log['dataset']] = 0
        total_logs[log['dataset']].append(log)
        total_size[log['dataset']] += log['size']
    for k in total_size.keys():
        total_size[k] = total_size[k] / len(total_logs[k])
        
    for dataset, log_list in total_logs.items():
        total_preds = {}
        for log in log_list:
            temp_true = log['true']
            for k, v, w in log['preds']:
                if k not in total_preds:
                    total_preds[k] = []
                total_preds[k].append((v, w))
                
        preds = []
        for k, weighted_votes in total_preds.items():
            if ids is not None and (dataset, k) in ids: # For Qwen judge
                continue
            if weights is None and not conf:
                for pred, weight in weighted_votes:
                    preds.append((k, pred))
            else:
                # out.write('{},{},{}\n'.format(dataset, k, weighted_votes))
                vote_count = {}
                for pred, weight in weighted_votes:
                    if pred not in vote_count:
                        vote_count[pred] = 0
                    vote_count[pred] += weight
                
                # Find predictions with the highest weighted sum
                max_weight = max(vote_count.values())
                tied_preds = [pred for pred, weight in vote_count.items() if weight == max_weight]

                if len(tied_preds) == 1: #no ties
                    preds.append((k, tied_preds[0]))
                    
                        # v2 = None
                        # for k2, v in temp_true:
                        #     if k2 == k:
                        #         v2 = v
                        # if v2 is not None and tied_preds[0] != v2:
                        #     print(k)
                    # out.write('{},{},{}\n'.format(dataset, k, tied_preds[0]))
        
        if true is None:
            # temp_true = set(log.pop('true'))
            temp_true = set(temp_true)
        else:
            temp_true = true[dataset]
        
        # print(len(true))
        preds = set(preds)
        recall, precision, f1 = evaluate(temp_true, preds)
        
        log = {}
        log['dataset'] = dataset
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        log['size'] = total_size[dataset]
        # log['time'] = total_time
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

def calc_scores_hybrid_weighted_vote(dir_path, judge_path, weights=None,
                                     conf=False, ground=False, threshold=0.5,
                                     ids=None, true=None):

    # out = open('temp_2.txt', 'w')
    judge_votes = {}
    files = find_json_files(judge_path)
    for file in files:
        log = find_preds_file(file, ground=ground)
        for k, v, _ in log['preds']:
            judge_votes[(log['dataset'], k)] = v
    
    # out = open('temp_2.txt', 'w')
    scores = []
    total_logs = {}     
    files = find_json_files(dir_path)
    total_size = {}
    for file in files:
        log = find_preds_file(file, weights=weights, conf=conf, ground=ground)
        if log['dataset'] not in total_logs:
            total_logs[log['dataset']] = []
            total_size[log['dataset']] = 0
        total_logs[log['dataset']].append(log)
        total_size[log['dataset']] += log['size']
    for k in total_size.keys():
        total_size[k] = total_size[k] / len(total_logs[k])
        
    for dataset, log_list in total_logs.items():
        judge_used = 0
        total_preds = {}
        for log in log_list:
            # true = log['true']
            # if ids is not None: # For Qwen judge
                # true = {(k,v) for (k,v) in log['true'] if (dataset,k) not in ids}
            # else:
            temp_true = {(k,v) for (k,v) in log['true']} 
            for k, v, w in log['preds']:
                if k not in total_preds:
                    total_preds[k] = []
                total_preds[k].append((v, w))
                
        preds = []
        for k, weighted_votes in total_preds.items():
            if ids is not None and (dataset, k) in ids: # For Qwen judge
                continue
            if weights is None and not conf:
                for pred, weight in weighted_votes:
                    preds.append((k, pred))
            else:
                # out.write('{},{},{}\n'.format(dataset, k, weighted_votes))
                vote_count = {}
                for pred, weight in weighted_votes:
                    if pred not in vote_count:
                        vote_count[pred] = 0
                    vote_count[pred] += weight
                
                vote_count = sorted(vote_count.items(), key=lambda x: x[1], reverse=True)
                # Find predictions with the highest weighted sum
                sum_weights = sum([v[1] for v in vote_count])
                
                top_vote = vote_count[0]
                if top_vote[1] / sum_weights - threshold <= 0.0000001: #let the judge decide
                    judge_vote = judge_votes.get((dataset, k))
                    if judge_vote is not None:
                        preds.append((k, judge_vote))
                        judge_used += 1
                    # else:
                    #     preds.append((k, top_vote[0]))
                else: # ensemble confident about result
                    preds.append((k, top_vote[0]))
                    # out.write('{},{},{}\n'.format(dataset, k, tied_preds[0]))

        if true is None:
            # temp_true = set(log.pop('true'))
            # true = set(true)
            temp_true = set(temp_true)
        else:
            temp_true = true[dataset]
        
        # print(len(true))
        preds = set(preds)
        recall, precision, f1 = evaluate(temp_true, preds)                    
                    
        # preds = set(preds)
        # # if 'D3' in dataset:
        # #     print(preds)        
        # #     print(true)
        # recall, precision, f1 = evaluate(true, preds)
        
        log = {}
        log['dataset'] = dataset
        log['recall'] = recall
        log['precision'] = precision
        log['f1'] = f1
        log['judge_used'] = judge_used / len(preds)
        log['size'] = total_size[dataset]
        # log['time'] = total_time
        scores.append(log)
        
    scores = pd.DataFrame(scores)
    return scores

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

def transform_series_2(scores, extras={}):
    x = scores[['dataset', 'f1']].set_index('dataset')
    x.loc['Mean', :] = x.mean()
    x.loc['Rsp. Size', :] = scores['size'].mean()
    x = x.to_dict()['f1']
    for k,v in extras.items():
        x[k] = v
    return x
