import pandas as pd
from eval_utils import calc_scores, transform_series, combine_results, latex_style

#P1: How does In-Context Learning affect effectiveness?

df = []
# P1: In-Context Learning
scores = calc_scores('../../../log/responses/prompts/p1/ZS/llama3.1%3Alatest/')
df += [transform_series(scores)]
scores = calc_scores('../../../log/responses/prompts/p1/FS/llama3.1%3Alatest/')
df += [transform_series(scores)]

# P2: Serialization
scores = combine_results('../../../log/responses/prompts/p3/')
df += scores

# P3: Task Description
scores = combine_results('../../../log/responses/prompts/p2/SELECT/')
df += scores
scores = combine_results('../../../log/responses/prompts/p2/EXPLAIN/')
df += scores
scores = combine_results('../../../log/responses/prompts/p2/CONFIDENCE/')
df += scores

df = pd.DataFrame(df)
df = df.round(2)
df['Rsp. Size'] = df['Rsp. Size'].astype(int)
df.examples = df.examples.apply(lambda x: 'ZS' if x is None else 'FS')
models_map = {'llama3.1:latest': 'Llama-3.1', 
              'mistral:latest':'Mistral-v0.3',
              'orca2:7b': 'Orca-2' }
df.model = df.model.apply(lambda x: models_map[x])
df = df.set_index(['task_description', 'serialization', 'examples', 'model'])
df = df.loc[~df.index.duplicated(keep='first')]

df = latex_style(df)
df = df.reset_index()

# # Export as LaTeX
latex_code = df.to_latex(index=False, escape=False, multirow=False)  # Disable escaping for LaTeX syntax
