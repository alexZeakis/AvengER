from eval_utils import combine_results, calc_scores_weighted_vote, \
     transform_series, calc_scores, calc_scores_hybrid_weighted_vote, \
     latex_style, transform_series_2, find_true
import pandas as pd
import os

#V2: How do different internal voting strategies perform?

cols = [f'D{i}' for i in range(2,10)]

weights = combine_results('../../../log/responses/voting/v1/weighted/', 'model')
weights = weights.mean(axis=1)
weights = weights / weights.sum() # normalize to sum up to 1
weights = weights.to_dict()

templ = '../../../log/responses/prompts/p2/{}/'

df = []

# Internal Voting
for tsk in ['SELECT', 'EXPLAIN', 'CONFIDENCE']:
    # df = combine_results('../../../log/responses/prompts/p2/SELECT/', 'model')
    scores = calc_scores_weighted_vote(f'../../../log/responses/prompts/p2/{tsk}/llama3.1%3Alatest/', weights=1)
    extras = {'Task Description': tsk, 'Model': 'Llama-3.1', 'Vote': 'Single'}
    df += [transform_series_2(scores, extras=extras)]
    scores = calc_scores_weighted_vote(f'../../../log/responses/prompts/p2/{tsk}/', weights=1)
    extras = {'Task Description': tsk, 'Model': 'Ensemble', 'Vote': 'Majority'}
    df += [transform_series_2(scores, extras=extras)]
    scores = calc_scores_weighted_vote(f'../../../log/responses/prompts/p2/{tsk}/', weights)
    extras = {'Task Description': tsk, 'Model': 'Ensemble', 'Vote': 'Weighted'}
    df += [transform_series_2(scores, extras=extras)]
scores = calc_scores_weighted_vote('../../../log/responses/prompts/p2/CONFIDENCE/', conf=True)
extras = {'Task Description': 'CONFIDENCE', 'Model': 'Ensemble', 'Vote': 'Confidence'}
df += [transform_series_2(scores, extras=extras)]
scores = calc_scores_weighted_vote('../../../log/responses/voting/v3/', weights=1, ground=True)
extras = {'Task Description': 'EXPLAIN', 'Model': 'Ensemble', 'Vote': 'Aggregated-Majority'}
df += [transform_series_2(scores, extras=extras)]

# idir = '../../../log/responses/voting/v4/'
# for rdir in os.listdir(idir):
#     print(rdir)
#     scores = calc_scores_weighted_vote(idir+rdir, weights=1)
#     extras = {'Task Description': "EXPLAIN", 'Model': 'Ensemble', 'Vote': 'Majority-Debate-'+rdir}
#     df += [transform_series_2(scores, extras=extras)]

# # External Voting

true = find_true('../../../log/responses/voting/v3/1924/llama3.1%3Alatest/', ground=True)
scores = calc_scores('../../../log/responses/voting/v2/judge/llama3.1%3Alatest/')
extras = {'Task Description': 'EXPLAIN', 'Model': 'Ensemble', 'Vote': 'Judge-Llama-3.1'}
df += [transform_series_2(scores, extras=extras)]
scores = calc_scores('../../../log/responses/voting/v2/judge/qwen2.5%3A32b/', ground=True, true=true)
extras = {'Task Description': 'EXPLAIN', 'Model': 'Ensemble', 'Vote': 'Judge-Qwen-2.5'}
df += [transform_series_2(scores, extras=extras)]
scores = calc_scores_hybrid_weighted_vote('../../../log/responses/voting/v3/',
                                '../../../log/responses/voting/v2/judge/qwen2.5%3A32b/',
                                weights=1, ground=True, threshold=0.6, true=true)
extras = {'Task Description': 'EXPLAIN', 'Model': 'Ensemble', 'Vote': 'Hybrid-θ=0.6'}
df += [transform_series_2(scores, extras=extras)]


df = pd.DataFrame(df)
df = df.round(2)
df['Rsp. Size'] = df['Rsp. Size'].astype(int)
df = df.set_index(['Task Description', 'Model', 'Vote'])
df = df.loc[~df.index.duplicated(keep='first')]

df = latex_style(df)
df = df.reset_index()

# Export as LaTeX
latex_code = df.to_latex(index=False, escape=False, multirow=False)  # Disable escaping for LaTeX syntax