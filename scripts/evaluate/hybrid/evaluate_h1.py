from eval_utils import combine_results, transform_series, calc_scores, \
    comem_comem, calc_scores_majority_vote, calc_scores_any_vote
import pandas as pd

#H1: How does an ensemble of fine-tuned models perform?

# cols = [f'D{i}' for i in range(2,10)]
# df = pd.DataFrame(columns=cols)

df = combine_results('../../../log/responses/fine_tuning/f1/', 'model')

scores1 = calc_scores('../../../log/responses/hybrid/')
df.loc['Judge-Vote-qwen'] = transform_series(scores1, df.columns)

scores2 = calc_scores_majority_vote('../../../log/responses/fine_tuning/f1/')
df.loc['Majority-Vote'] = transform_series(scores2, df.columns)

scores3 = calc_scores_any_vote('../../../log/responses/fine_tuning/f1/')
df.loc['Any-Vote'] = transform_series(scores3, df.columns)

df.loc['ComEM'] = pd.Series(comem_comem) / 100



df2_1 = scores1[['dataset', 'f1', 'recall', 'precision']].set_index('dataset')
df2_2 = scores2[['dataset', 'f1', 'recall', 'precision']].set_index('dataset')
df2_3 = scores3[['dataset', 'f1', 'recall', 'precision']].set_index('dataset')
df2 = pd.concat([df2_1, df2_2, df2_3], axis=1).T
