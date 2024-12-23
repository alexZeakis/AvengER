import pandas as pd
from eval_utils import calc_scores, transform_series, find_true
import json

pref = '/home/alex/Desktop/repos/Entity_Matching/positionBiasER/data/ccer/duplicated/'

sampled_ids = {}
for col in [f'D{i}' for i in range(2,10)]:
    df = pd.read_csv(pref + f'sample_2/sgtrt5/intersection/PT/{col}_sample.csv')
    sampled_ids[col] = list(set([int(x) for x in df.D1.values]))

with open('../../../log/datasets/sampled_ids.json', 'w') as f:
    f.write(json.dumps(sampled_ids, indent=4))


# for col in [f'D{i}' for i in range(2,10)]:
#     df1 = pd.read_csv(pref + f'sample_2/sgtrt5/intersection/PT/{col}_sample.csv')
#     df2 = pd.read_csv(pref + f'sample/sgtrt5/intersection/PT/{col}_sample.csv')
#     print(col, df1.equals(df2))


# pref = '/home/alex/Desktop/repos/Entity_Matching/positionBiasER/data/ccer/duplicated/sample/'
# l = [('sparkly', 'q2i'), ('sgtrt5', 'q2i'), ('sgtrt5', 'intersection')]
# ddf = pd.DataFrame()
# for (block, direc) in l:
#     df = pd.read_csv(pref + block + "/" + direc + "/PT/D2_sample.csv")
#     d = {row['D1']: row['True'] for _, row in df.iterrows()}
#     temp_df = pd.DataFrame.from_dict(d, orient='index', columns=[block + "_" + direc])
#     if ddf.empty:
#         ddf = temp_df
#     else:
#         ddf = pd.concat([ddf, temp_df], axis=1)
# # # sample_rec = pd.read_csv('sgtrt5/intersection/PT/D2_sample.csv')













# true_1 = find_true('../../../log/responses/blocking/b2/sgtrt5_intersection/')
# true_2 = find_true('../../../log/responses/blocking/b2/sgtrt5_q2i/')
# print(len(true_1['D2'] & true_2['D2']))



# set([(row['D1'], row['True']) for _, row in sample_q2i.iterrows()])

# true_1 = find_true('../../../log/responses/blocking/b2/sparkly_q2i/')
# true_2 = find_true('../../../log/responses/blocking/b2/sgtrt5_q2i/')

# sample_q2i_comem = pd.read_csv('/home/alex/Desktop/repos/Entity_Matching/positionBiasER/data/ccer/duplicated/sample/sgtrt5/q2i/COMEM/D2_sample.csv')
# sample_q2i = pd.read_csv('/home/alex/Desktop/repos/Entity_Matching/positionBiasER/data/ccer/duplicated/sample/sgtrt5/q2i/PT/D2_sample.csv')
# sample_rec = pd.read_csv('/home/alex/Desktop/repos/Entity_Matching/positionBiasER/data/ccer/duplicated/sample/sgtrt5/intersection/PT/D2_sample.csv')

# sample_q2i_s = set(sample_q2i.D1.unique())
# sample_q2i_comem_s = set(sample_q2i_comem.D1.unique())
# sample_rec_s = set(sample_rec.D1.unique())

# qid = 9

# # sample_q2i_s & sample_q2i_comem_s

# df1 = sample_q2i_comem.loc[sample_q2i_comem.D1 == qid]
# df1['Type'] = 'ComEM'
# df2 = sample_q2i.loc[sample_q2i.D1 == qid]
# df2['Type'] = '1D'
# df3 = sample_rec.loc[sample_rec.D1 == qid]
# df3['Type'] = 'Reciprocal'
# df = pd.concat([df1, df2, df3], axis=0)