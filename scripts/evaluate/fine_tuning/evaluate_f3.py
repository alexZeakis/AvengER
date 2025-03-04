from eval_utils import combine_results
import matplotlib.pyplot as plt
import pandas as pd

#F3: How does fine-tuning affect the position bias of a model?

dmap = {f'D{no+1}':f'D{no}' for no in range(1,9) }

plt.rcParams.update({'font.size': 12, 'font.weight': 'normal'})

df = combine_results('../../../log/responses/fine_tuning/f3/pretrained/', ['seed'])
df = pd.DataFrame(df)
df = df.rename(columns=dmap)
df = df[dmap.values()]
ax = df.plot.box()
ax.set_xlabel('Datasets')
ax.set_ylabel('F1')
ax.set_ylim(0.55, 1)
plt.savefig("../figures/reciprocal_PT.pdf")
df2 = df.describe()
print('Mean Variance:', df2.loc['std', :].mean())

df = combine_results('../../../log/responses/fine_tuning/f3/finetuned/')
df = pd.DataFrame(df)
df = df.rename(columns=dmap)
df = df[dmap.values()]
ax = df.plot.box()
ax.set_xlabel('Datasets')
ax.set_ylabel('F1')
ax.set_ylim(0.55, 1)
plt.savefig("../figures/reciprocal_FT.pdf")
df2 = df.describe()
print('Mean Variance:', df2.loc['std', :].mean())