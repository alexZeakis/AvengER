import eval_utils_voting as euv
import eval_utils_fine_tuning as euft
import pandas as pd

def mean(x):
    return sum(x)/len(x)

df = []

true = euv.find_true('../../../log/responses/voting/v3/1924/llama3.1%3Alatest/', ground=True)
scores = euv.calc_scores_hybrid_weighted_vote('../../../log/responses/voting/v3/',
                                              '../../../log/responses/voting/v2/judge/qwen2.5%3A32b/',
                                              weights=1, ground=True, threshold=0.6, true=true)
extras = {'Task Description': 'EXPLAIN', 'Model': 'Ensemble', 'Vote': 'Hybrid-θ=0.6', 'Type': 'Pre-trained'}
df += [euv.transform_series_2(scores, extras=extras)]

scores = euft.calc_scores('../../../log/responses/fine_tuning/f1/mistral-v0.3-instruct/')
extras = {'Task Description': 'EXPLAIN', 'Model': 'Mistral-v0.3-Instruct', 'Vote': 'Single', 'Type': 'Fine-Tuned'}
df += [euft.transform_series(scores, extras=extras)]

scores = {'Task Description': 'SELECT', 'Model': 'GPT-3.5', 'Vote': 'Single', 'Type': 'Pre-Trained'}
scores.update({k:v/100 for k,v in euv.comem_comem.items()})
scores['Mean'] = mean(euv.comem_comem.values())/100
df += [scores]


df = pd.DataFrame(df)
df = df.round(2)
df['Rsp. Size'] = df['Rsp. Size'].fillna(0).astype(int)
df = df.set_index(['Task Description', 'Model', 'Type', 'Vote'])
df = df.loc[~df.index.duplicated(keep='first')]

df = euv.latex_style(df)
df = df.reset_index()

# Export as LaTeX
latex_code = df.to_latex(index=False, escape=False, multirow=False)  # Disable escaping for LaTeX syntax