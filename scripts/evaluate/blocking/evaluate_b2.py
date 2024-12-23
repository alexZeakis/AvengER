import pandas as pd
from eval_utils import calc_scores, calc_scores_2, find_true, transform_series, latex_style, transform_series_2

#B2: How does Blocking Granularity affect the results?


true = find_true('../../../log/responses/blocking/b2/sgtrt5/q2i/')

df = []
scores = calc_scores_2('../../../log/responses/blocking/b2/sgtrt5/q2i/', total_true=true)
extras = {'Task Description': 'SELECT', 'Post-Blocking Refinement': 'Left-to-Right Ranking@10'}
df += [transform_series_2(scores, extras=extras)]

scores = calc_scores_2('../../../log/responses/blocking/b2/sgtrt5/intersection/', total_true=true)
extras = {'Task Description': 'SELECT', 'Post-Blocking Refinement': 'Reciprocal Pruning'}
df += [transform_series_2(scores, extras=extras)]

scores = calc_scores_2('../../../log/responses/blocking/b3/sgtrt5/q2i/SELECT/', total_true=true)
extras = {'Task Description': 'SELECT', 'Post-Blocking Refinement': 'Hybrid@4'}
df += [transform_series_2(scores, extras=extras)]

# df.loc['S-GTR-T5-1D'] = transform_series(scores, cols, measure='f1')
# scores = calc_scores_2('../../../log/responses/blocking/b2/sgtrt5/intersection/', total_true=true)
# df.loc['S-GTR-T5-Reciprocal'] = transform_series(scores, cols, measure='f1')
# # scores = calc_scores_2('../../../log/responses/blocking/b2/sparkly/q2i/', total_true=true)
# df.loc['Sparkly-1D'] = transform_series(scores, cols, measure='f1')
# # scores = calc_scores_2('../../../log/responses/blocking/b3/sparkly/q2i/SELECT/', total_true=true)
# df.loc['Sparkly-ComEM'] = transform_series(scores, cols, measure='f1')
# scores = calc_scores_2('../../../log/responses/blocking/b3/sgtrt5/q2i/SELECT/', total_true=true)
# df.loc['S-GTR-T5-ComEM'] = transform_series(scores, cols, measure='f1')

df = pd.DataFrame(df)
df = df.round(2)
df['Rsp. Size'] = df['Rsp. Size'].astype(int)
models_map = {'llama3.1:latest': 'Llama-3.1', 
              'mistral:latest':'Mistral-v0.3',
              'orca2:7b': 'Orca-2' }
df.model = df.model.apply(lambda x: models_map[x])
df = df.set_index(['Task Description', 'Post-Blocking Refinement', 'model'])
df = df.loc[~df.index.duplicated(keep='first')]

df = latex_style(df)
df = df.reset_index()

# # Export as LaTeX
latex_code = df.to_latex(index=False, escape=False, multirow=False)  # Disable escaping for LaTeX syntax