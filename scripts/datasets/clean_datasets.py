import os
import pandas as pd
from utils import settings

def read_csv_file(file, d_dir):
    sep_map = {'D3': '#', 'D4': '%', "D9": ">"}
    try:
        sep = sep_map.get(d_dir, "|")
        df = pd.read_csv(file, sep=sep)
    except:
        df = pd.read_csv(file, sep=',')
    return df

def transform_datasets(in_dir, out_dir, allow_duplicates=True):
    total_d = {}
    for d_dir in os.listdir(in_dir):
        # print(d_dir)
        temp_d = {}
        for file in os.listdir(in_dir+d_dir):
            if (allow_duplicates and 'clean' in file) or (not allow_duplicates and 'clean' not in file):
                continue
            df = read_csv_file(in_dir+d_dir+"/"+file, d_dir)
            if 'aggregate value' in df.columns:
                df = df.drop(columns='aggregate value')
            # print("\t", file, df.shape)
            file2 = file.replace('clean', '')
            os.makedirs(os.path.dirname(out_dir+d_dir+"/"+file2), exist_ok=True)
            df.to_csv(out_dir+d_dir+"/"+file2, index=False, header=True, sep=',')
            temp_d[file2[:-4]] = df.shape[0]  # save shape of file
        total_d[d_dir] = temp_d
        
    original_order = settings['original']
    new_total_d = {}
    for temp_d_k, temp_d in total_d.items():
        keys = list(temp_d.keys())
        keys.remove('gt')
        key1, key2 = keys
        if temp_d[key1] > temp_d[key2]: # swap if D2 < D1
            key1, key2 = key2, key1 
        elif temp_d[key1] == temp_d[key2]: # Special case in Abt-Buy:
            key1, key2 = 'abt', 'buy'    
        swap = (key1,key2) != (original_order[temp_d_k]['D1'], original_order[temp_d_k]['D2'])
        
        new_total_d[temp_d_k] = {'D1': temp_d[key1], 'D2': temp_d[key2], 'gt': temp_d['gt'],
                                 'D1_name': key1, 'D2_name': key2, 'swap': swap}

        # If swap is true, modify the gt.csv accordingly
        if swap:
            gt_file = out_dir + temp_d_k + "/gt.csv"
            gt_df = pd.read_csv(gt_file)  # Read the ground truth file
            gt_df = gt_df.rename(columns={'D1': 'temp_D1', 'D2': 'D1'})  # Swap D1 and D2 columns
            gt_df = gt_df.rename(columns={'temp_D1': 'D2'})  # Finish the swap
            gt_df = gt_df[['D1', 'D2']]
            gt_df.to_csv(gt_file, index=False, header=True, sep=',')
        
    total_d = pd.DataFrame(new_total_d)
    return total_d
    

if __name__ == "__main__":
    
    in_dir = '../../data/ccer/original/'
    out_duplicated_dir = '../../data/ccer/duplicated/original/'
    out_deduplicated_dir = '../../data/ccer/deduplicated/original/'
    
    stats_duplicated = transform_datasets(in_dir, out_duplicated_dir, True)
    stats_deduplicated = transform_datasets(in_dir, out_deduplicated_dir, False)
    
    total_stats = pd.concat([stats_duplicated, stats_deduplicated], 
                            keys=["Duplicated", "Deduplicated"], 
                            names=["Status"])
