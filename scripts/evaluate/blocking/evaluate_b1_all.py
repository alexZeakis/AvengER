import json
from collections import Counter
import pandas as pd
import os

def calc_recall(true, preds):
    return len(true & preds) / len(true)

def calc_precision(true, preds):
    return len(true & preds) / len(preds)

def calc_f1(precision, recall):
    return 2 * precision * recall / (precision+recall)

def avg(x):
    return sum(x) / len(x)

def calc_avg_k(preds):
    c = Counter()
    for e in preds:
        c.update([e[0] ])
    return avg(c.values())

def fetch_k(results, k, M):
    final = []
    for i in range(k):
        final += results[i::M]
    final = [(e[0], e[1]) for e in final]
    return final

d_dir = '../../data/ccer_duplicated/'

with open(f'../../log/blocking/blocking_results_sgtrt5.txt') as f:
    stats = []
    for line in f:
        j = json.loads(line)
        
        gt = pd.read_csv(d_dir + j['dataset'] + "/gt.csv")
        gt = set(gt.apply(lambda x: (x[0], x[1]), axis=1).values)
        
        # for pref in ['q2i', 'i2q', 'union', 'intersection']:
        # for pref in ['q2i', 'i2q', 'intersection']:    
        #     for k in [1, 5, 10]:
        for (pref, k) in [('q2i', 1), ('q2i', 5), ('q2i', 10),
                          ('i2q', 1), ('i2q', 5), ('i2q', 10),
                          ('intersection', 10)]:
                results = j[pref+"_results"]
                results = sorted(results, key=lambda e: (e[0], e[2]), 
                                 reverse=True)
                preds = set(fetch_k(results, k, M=10))
                
                recall = calc_recall(gt, preds)
                precision = calc_precision(gt, preds)
                f1 = calc_f1(precision, recall)
                avg_k = calc_avg_k(preds)
                
                # stats += [(j['dataset'], pref, k, len(preds), precision, 
                #            recall, f1, avg_k)]
                
                stats.loc[stats.Direction=='q2i']['F1'].plot.line()
                
        break
                
        #         break
        #     break
        # break

stats = pd.DataFrame(stats, columns=['Dataset', 'Direction', 'k', 'Size',
                                     'Precision', 'Recall', 'F1', 'avg_k'])