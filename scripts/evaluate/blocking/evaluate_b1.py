import json
from collections import Counter
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

prop_cycle = plt.rcParams['axes.prop_cycle']
colors2 = prop_cycle.by_key()['color']

def export_legend(legend, filename="legend.png", expand=[-5,-5,5,5]):
    fig  = legend.figure
    fig.canvas.draw()
    bbox  = legend.get_window_extent()
    bbox = bbox.from_extents(*(bbox.extents + np.array(expand)))
    bbox = bbox.transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(filename, dpi="figure", bbox_inches=bbox)    
    
def save_legend(methods, filename):
    fig = plt.figure()
    fig.add_subplot(111)
    
    plt.rcParams.update({'font.size': 20, 'hatch.linewidth': 2})
    
    leg = []
    for no, t in enumerate(methods):
        leg.append(Line2D([], [], color=colors2[no], fillstyle='none', 
                          label=t))
            
    leg = fig.legend(handles=leg, ncol=len(leg), bbox_to_anchor=(1.5, 1.5))    
    export_legend(leg, filename)
    plt.show() 

def get_time(sampled_ids):
    stats = []
    for method in ['sgtrt5']:
        with open(f'../../../log/blocking/blocking_{method}.txt') as f:
            for idx, line in enumerate(f):
                j = json.loads(line)
                true_size = len(sampled_ids[j['dataset']])
                size = j['q2i_len'] // 10
                for pref in ['q2i', 'i2q', 'intersection']:
                    avg_time = j[pref+'_time'] / size
                    true_time = avg_time * true_size
                    stats += [(method, j['dataset'], pref, true_time)]
                    
    stats = pd.DataFrame(stats, columns=['Method', 'Dataset', 'Direction', 'Time'])
    grouped = stats.groupby(['Method', 'Dataset'])[['Time']].sum()
    grouped2 = grouped.reset_index(drop=False)
    grouped2['Direction'] = 'true_intersection'
    stats = pd.concat([stats, grouped2])
    stats = stats[stats['Direction'] != 'intersection']
    stats['Direction'] = stats['Direction'].replace('true_intersection', 'intersection')
    stats = stats.set_index(['Method', 'Dataset', 'Direction'])
    stats = stats['Time'].to_dict()
    return stats

def calc_recall(true, preds):
    if len(true) == 0:
        return 0
    return len(true & preds) / len(true)

def calc_precision(true, preds):
    if len(preds) == 0:
        return 0
    return len(true & preds) / len(preds)

def calc_f1(precision, recall):
    if precision + recall == 0:
        return 0
    return 2 * precision * recall / (precision+recall)

def avg(x):
    if len(x) == 0:
        return 0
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


d_dir = '../../../data/ccer/cleaned/original/'

# # Prepare subplots with 4 rows and 2 columns
# fig, axes = plt.subplots(4, 2, figsize=(15, 20))
# axes = axes.flatten()  # Flatten the array to index it in a 1D format

with open('../../../log/datasets/sampled_ids.json') as f:
    sampled_ids = json.load(f)
time_stats = get_time(sampled_ids)

# Open and process the file
stats = []
for method in ['sgtrt5']:
    with open(f'../../../log/blocking/blocking_results_{method}.txt') as f:
        for idx, line in enumerate(f):
            j = json.loads(line)
            print(j['dataset'])
            
            sids = set(sampled_ids[j['dataset']])
    
            gt = pd.read_csv(d_dir + j['dataset'] + "/gt.csv")
            gt = set(gt.apply(lambda x: (x[0], x[1]), axis=1).values)
            gt = set([x for x in gt if x[0] in sids])
            
            if method == 'sgtrt5':
                for pref in ['q2i', 'i2q', 'intersection']:
                    results = [e for e in j[f'{pref}_results'] if e[0] in sids]
                    results = sorted(results, key=lambda e: (e[0], e[2]), reverse=True)
                    
                    temp_time = time_stats[(method, j['dataset'], pref)]
                    
                    for k in range(1,11):
                        preds = set(fetch_k(results, k, M=10))
                        recall = calc_recall(gt, preds)
                        precision = calc_precision(gt, preds)
                        f1 = calc_f1(precision, recall)
                        avg_k = calc_avg_k(preds)
                        stats += [(j['dataset'], method, pref, k, precision, recall, f1, avg_k, temp_time)]
            else:
                temp_time = time_stats[(method, j['dataset'], 'q2i')]
                results = [e for e in j['q2i_results'] if e[0] in sids]
                preds = set(fetch_k(results, 10, M=10))
                recall = calc_recall(gt, preds)
                precision = calc_precision(gt, preds)
                f1 = calc_f1(precision, recall)
                avg_k = calc_avg_k(preds)
                stats += [(j['dataset'], method, 'q2i', 10, precision, recall, f1, avg_k, temp_time)] 
stats = pd.DataFrame(stats, columns=['Dataset', 'Method', 'Direction', 'k',
                                     'Precision', 'Recall', 'F1', 'avg_k', 'Time@10'])


for dataset in stats.Dataset.unique():
    stats2 = stats.loc[(stats.Dataset == dataset) & (stats.Method == 'sgtrt5')]
    stats2 = stats2.pivot(index='k', columns='Direction', values='F1')
    stats2 = stats2[['q2i', 'i2q', 'intersection']]
    fig, ax = plt.subplots(figsize=(4, 2))
    # plt.rcParams.update({'font.size': 15, 'font.weight': 'normal'})
    plt.rcParams.update({'font.size': 20, 'hatch.linewidth': 2})
    
    stats2.plot.line(ax=ax, legend=None)
    
    # Set labels and title for the subplot
    ax.set_xlabel('Blocking k')
    ax.set_xticks(range(2,11,2))
    ax.set_ylabel('Blocking F1')
    dataset_proper = 'D{}'.format(int(dataset[-1])-1)
    ax.set_title(dataset_proper)
    # ax.legend(loc='lower right')
    
    plt.tight_layout()
    fig.savefig(f"../figures/blocking_{dataset}.pdf")
    plt.show()
    
    
save_legend(['Left-to-Right', 'Right-to-Left', 'Reciprocal'],
            "../figures/blocking_legend.pdf")    


stats2 = stats.loc[stats.k == 10]
stats2 = stats2.drop(columns=['Dataset'])
stats2 = stats2.groupby(['Method', 'Direction']).mean()
stats2 = stats2.round(2)

stats3 = stats.loc[(stats.k == 10) & (stats.Direction=='intersection') & (stats.Method=='sgtrt5')]
stats3 = stats3[['Dataset', 'avg_k']].set_index('Dataset')
# stats3 = stats3.avg_k.apply(int)