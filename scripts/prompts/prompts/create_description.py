#!/usr/bin/env python
import argparse

import os
import pandas as pd
from time import time
import json

def serialize(row, serialization='DITTO'):
    desc = ''
    for col, val in row.items():
        if pd.isna(val):
            continue
        if serialization == 'DITTO':
            desc += f' [COL] {col} [VAL] {val}'
        elif serialization == 'schema_agnostic':
            desc += f' {val}'    
    return desc

if __name__ == '__main__':
    # Create the parser
    parser = argparse.ArgumentParser(description='Example script using argparse')

    # Add the arguments
    parser.add_argument('--dataset', type=str, required=True, help='Path to the dataset')
    parser.add_argument('--model', type=str, required=True, help='Path to the model')
    parser.add_argument('--logdir', type=str, required=True, help='Log Directory')
    parser.add_argument('--in_dir', type=str, required=True, help='Input directory')
    parser.add_argument('--out_dir', type=str, required=True, help='Output directory')

    # Parse the arguments
    args = parser.parse_args()
    
    print(args)
    
    for file in os.listdir(args.in_dir + args.dataset + "/"):
        if 'gt' in file:
            continue
        path = args.in_dir + args.dataset + "/" + file
        df = pd.read_csv(path, sep=",", index_col=0)
        # df = df.fillna('')
        print("\n", file, df.shape)
        
        path2 = args.out_dir + args.dataset + "/" + file
        os.makedirs(os.path.dirname(path2), exist_ok=True)

        llm_time = time()
        responses = {}
        for no, (index, row) in enumerate(df.iterrows()):
            if no % 10 == 0:
                print('Query {}/{}, {}\r'.format(no, df.shape[0], len(responses)), end='')

            desc = serialize(row)
            prompt = "Given this concatenated entity description: \n {} \n Generate a meaningful entity description in natural language. In the output give only the new description.".format(desc)
            
            try:
                import ollama
                response = ollama.generate(model=args.model, prompt=prompt,
                                           options={"temperature":0})
                response = response['response']
            except:
                continue
                
            responses[index] = response
        llm_time = time() - llm_time
        
        df = pd.DataFrame(pd.Series(responses)).reset_index(drop=False)
        df.columns = ['id', 'description']
        df.to_csv(path2, index=False, header=True)
        print("\n", df.shape)
        
        log = {'time': llm_time, 'dir': args.dataset, 'file': file, 
               'model': args.model, 'queries':len(responses)}
        path2 = args.logdir + 'create_descriptions.txt'
        os.makedirs(os.path.dirname(path2), exist_ok=True)
        with open(path2, 'a') as f:
            f.write(json.dumps(log)+"\n")