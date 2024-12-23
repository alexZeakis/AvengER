import os
from time import time
import argparse
import json
import ollama
import traceback
from run_prompt_log import MatchingSQ
import pandas as pd

if __name__ == '__main__':

    # Create the parser
    parser = argparse.ArgumentParser(description='Example script using argparse')
    
    # Add the arguments
    parser.add_argument('--dataset', type=str, required=True, help='Path to the dataset')
    parser.add_argument('--model', type=str, required=True, help='Path to the llm model')
    parser.add_argument('--logdir', type=str, required=True, help='Log Directory')
    parser.add_argument('--in_dir', type=str, required=True, help='Input directory')
    parser.add_argument('--log_prob', type=bool, default=False, required=False, help='Log Probability')
    
    # Parse the arguments
    args = parser.parse_args()

    # Print the values of the arguments
    print(f'Dataset: {args.dataset}, Model: {args.model}')
    
    path = args.in_dir + args.dataset + ".json"
    
    with open(path) as f:
        j = json.load(f)
        
    responses = []
    # q_99 = j['settings'].get('len_q99', 0)
    # q_99 = 8000 # TODO: Change this
    # missed = 0
    
    if args.log_prob:
        msq = MatchingSQ(args.model)
    
    for no, prompt in enumerate(j['prompts']):
        if no % 10 == 0:
            print('Query {}/{}\r'.format(no, len(j['prompts'])), end='')
            
        # if prompt['query_id'] not in unexamined: #TODO
        #     continue
        # if len(prompt['prompt']) >= q_99:
        #     missed += 1
        #     continue

        query_time = time()
        
        if args.log_prob:
            # response = msq.rank(prompt['prompt'], keep_neg=True)
            response = msq.rank(prompt['prompt'])
            query_time = time() - query_time
            log = {'dataset': args.dataset, 'query_id': prompt['query_id'],
                   'ground_truth': prompt['ground_truth'], 'response': response,
                   'time': query_time
                   }
            responses.append(log)
        else:
            if '32B' in args.model:
                options = {"temperature":0, 'num_predict': 64}
            else:
                options = {"temperature":0}
                
            try:
                import ollama
                response = ollama.generate(model=args.model, prompt=prompt['prompt'],
                                           options=options)
                response = response['response']
            except:
                traceback.print_exc() 
                continue                
            query_time = time() - query_time
            
            log = {'dataset': args.dataset,
                   'query_id': prompt['query_id'], 'ground_truth': prompt['ground_truth'], 
                    'answer': prompt['answer'], 'response': response, 'time': query_time
                   }
            responses.append(log)

    # print('\nMissed: ', missed)
    j['settings']['model'] = args.model
    path2 = args.logdir + args.dataset + ".json"
    os.makedirs(os.path.dirname(path2), exist_ok=True)
    with open(path2, 'w') as f:
        logs = {'settings': j['settings'], 'responses': responses}
        f.write(json.dumps(logs, indent=4))
    
    if args.log_prob:
        total = []
        for r in responses:
            for x in r['response']:
                total.append((r['query_id'], x[0], x[1], r['ground_truth']))
        total = pd.DataFrame(total, columns=['D1','D2','Score','True'])
        path2 = j['settings']['sample_dir'].replace('PT', 'COMEM') + j['settings']['dataset'] + "_sample.csv"
        os.makedirs(os.path.dirname(path2), exist_ok=True)
        total.to_csv(path2, header=True, index=False)
