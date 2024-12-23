from eval_utils import calc_scores_weighted_vote, \
     transform_series, calc_scores, calc_scores_hybrid_weighted_vote, find_true
import pandas as pd
import json
import os
import matplotlib.pyplot as plt

def mean(x):
    y = [yy for yy in x if yy>0]
    return sum(y) / len(y)

def measure_responses(d_dir):
    lens = {}
    for file in os.listdir(d_dir):
        j = json.load(open(d_dir+file))
        lens[j['settings']['dataset']] = len(j['responses'])
    return lens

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

votes = pd.DataFrame(votes, columns=['Threshold', 'Hybrid', 'External', 'Internal'])
votes = votes.set_index('Threshold')
ax = votes.plot.line()
ax.set_ylabel('F1 Score')
ax.set_xlabel('Threshold θ')
plt.savefig("../figures/hybrid_voting.pdf")
plt.show()

judge_used = pd.DataFrame(judge_used).pivot(index=0, columns=2, values=1)
judge_used_means = judge_used.mean(axis=1)
ax = judge_used_means.plot.line()
ax.set_ylabel('Average Frequency Judge Decisions')
ax.set_xlabel('Threshold θ')
plt.savefig("../figures/hybrid_percentage.pdf")
plt.show()