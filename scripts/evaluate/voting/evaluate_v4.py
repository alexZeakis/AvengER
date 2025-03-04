from eval_utils import calc_scores_weighted_vote, \
     transform_series, calc_scores, calc_scores_hybrid_weighted_vote, find_true
import pandas as pd
import json
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

prop_cycle = plt.rcParams['axes.prop_cycle']
colors2 = prop_cycle.by_key()['color']


def export_legend(legend, filename="legend.png", expand=[-5,-5,5,5]):
    fig  = legend.figure
    fig.canvas.draw()
    bbox  = legend.get_window_extent()
    bbox = bbox.from_extents(*(bbox.extents + np.array(expand)))
    bbox = bbox.transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(filename, dpi="figure", bbox_inches=bbox)   

def mean(x):
    y = [yy for yy in x if yy>0]
    return sum(y) / len(y)

def measure_responses(d_dir):
    lens = {}
    for file in os.listdir(d_dir):
        j = json.load(open(d_dir+file))
        lens[j['settings']['dataset']] = len(j['responses'])
    return lens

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

#V3: How do different external voting strategies perform?

true = find_true('../../../log/responses/voting/v3/1924/llama3.1%3Alatest/', ground=True)

cols = [f'D{i}' for i in range(2,10)]

scores_j = calc_scores('../../../log/responses/voting/v2/judge/qwen2.5%3A32b/', ground=True, true=true)
judge_s = transform_series(scores_j, cols)

scores_i = calc_scores_weighted_vote('../../../log/responses/voting/v3/', weights=1, ground=True)
vote_s = transform_series(scores_i, cols)

votes = []
judge_used = []
for t in range(1,11):
# for t in range(10,11):
    threshold = t / 10
    # if threshold != 1.0:
    #     continue
    print(threshold)
    scores = calc_scores_hybrid_weighted_vote('../../../log/responses/voting/v3/',
                                    '../../../log/responses/voting/v2/judge/qwen2.5%3A32b/',
                                    weights=1, ground=True, threshold=threshold)
    for index, score in scores.iterrows():
        judge_used.append((threshold, score['judge_used'], score['dataset']))
    s = transform_series(scores, cols)

    votes.append((threshold, mean(s), mean(judge_s), mean(vote_s)))
    # break

plt.rcParams.update({'font.size': 20, 'hatch.linewidth': 2})
votes = pd.DataFrame(votes, columns=['Threshold', 'Hybrid', 'External', 'Internal'])
votes = votes.set_index('Threshold')
ax = votes.plot.line(legend=None)
ax.set_ylabel('F1 Score')
ax.set_xlabel('Threshold θ')
#ax.legend(loc='upper right', bbox_to_anchor=(0, 1.5), ncol=1)
plt.tight_layout()
plt.savefig("../figures/hybrid_voting.pdf")
plt.show()

plt.rcParams.update({'font.size': 20, 'hatch.linewidth': 2})
judge_used = pd.DataFrame(judge_used).pivot(index=0, columns=2, values=1)
judge_used_means = judge_used.mean(axis=1)
ax = judge_used_means.plot.line()
ax.set_ylabel('Average Frequency \n Judge Decisions')
ax.set_xlabel('Threshold θ')
plt.tight_layout()
plt.savefig("../figures/hybrid_percentage.pdf")
plt.show()


save_legend(['Hybrid', 'External', 'Internal'],
            "../figures/hybrid_legend.pdf")  