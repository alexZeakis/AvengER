import pandas as pd
from eval_utils import combine_results, latex_style, calc_scores, transform_series
from eval_utils1 import calc_scores_weighted_vote, transform_series_2

df = []
# F1: Fine-Tuning vs Pre-trained
extras = {'Task Description': 'EXPLAIN', 'Type': 'PT', 'Vote': 'Single', 'Post-Blocking Refinement': 'Reciprocal Pruning'}
scores = calc_scores('../../../log/responses/prompts/p2/EXPLAIN/llama3.1%3Alatest/')
df += [transform_series(scores, extras=extras)]
scores = calc_scores('../../../log/responses/prompts/p2/EXPLAIN/mistral%3Alatest/')
df += [transform_series(scores, extras=extras)]
extras = {'Task Description': 'EXPLAIN', 'Type': 'FT', 'Vote': 'Single', 'Post-Blocking Refinement': 'Reciprocal Pruning'}
scores = combine_results('../../../log/responses/fine_tuning/f1/', extras=extras)
df += scores

# F2: Justify Training
extras = {'Task Description': 'EXPLAIN', 'Type': 'FT-Justify', 'Vote': 'Single', 'Post-Blocking Refinement': 'Reciprocal Pruning'}
scores = calc_scores('../../../log/responses/fine_tuning/f5/llama3.1-instruct/')
df += [transform_series(scores, extras=extras)]
scores = calc_scores('../../../log/responses/fine_tuning/f5/mistral-v0.3-instruct/')
df += [transform_series(scores, extras=extras)]

# F3: Training Size
for k,v in [('0','1/3x'), ('1','2/3x'), ('3','3x'), ('4','5x')]:
    extras = {'Task Description': 'EXPLAIN', 'Type': f'FT-{v}', 'Vote': 'Single', 'Post-Blocking Refinement': 'Reciprocal Pruning'}
    scores = calc_scores(f'../../../log/responses/fine_tuning/f2/model_{k}/')
    df += [transform_series(scores, extras=extras)]

# F4: Position Bias Mitigation
extras = {'Task Description': 'EXPLAIN', 'Type': 'FT-Justify', 'Vote': 'Single', 'Post-Blocking Refinement': 'Left-to-Right Ranking@10'}
scores = calc_scores('../../../log/responses/fine_tuning/f4/')
df += [transform_series(scores, extras=extras)]

# F5: Complementarity
scores = calc_scores_weighted_vote('../../../log/responses/fine_tuning/f1/', weights=1)
extras = {'Task Description': 'EXPLAIN', 'model': 'Ensemble-FT', 'Vote': 'Majority', 'Post-Blocking Refinement': 'Reciprocal Pruning', 'Type': 'FT'}
df += [transform_series_2(scores, extras=extras)]
scores = calc_scores_weighted_vote('../../../log/responses/fine_tuning/f1/')
extras = {'Task Description': 'EXPLAIN', 'model': 'Ensemble-FT', 'Vote': 'Any', 'Post-Blocking Refinement': 'Reciprocal Pruning', 'Type': 'FT'}
df += [transform_series_2(scores, extras=extras)]

df = pd.DataFrame(df)
df = df.round(2)
df['Rsp. Size'] = df['Rsp. Size'].astype(int)
# df.examples = df.examples.apply(lambda x: 'ZS' if x is None else 'FS')
models_map = {'llama3.1': 'Llama-3.1', 
              'llama3.1-instruct': 'Llama-3.1-instruct',
              'mistral':'Mistral-v0.3',
              'mistral-v0.3':'Mistral-v0.3',
              'mistral-v0.3-instruct': 'Mistral-v0.3-instruct',
              'Ensemble-FT': 'Ensemble:FT',}
df.model = df.model.apply(lambda x: models_map[x])
df = df.set_index(['Task Description', 'model', 'Type', 'Vote', 'Post-Blocking Refinement'])
df = df.loc[~df.index.duplicated(keep='first')]

df = latex_style(df)
df = df.reset_index()

# # Export as LaTeX
latex_code = df.to_latex(index=False, escape=False, multirow=False)  # Disable escaping for LaTeX syntax