import os
import argparse
import json

if __name__ == '__main__':

    # Create the parser
    parser = argparse.ArgumentParser(description='Example script using argparse')
    
    # Add the arguments
    parser.add_argument('--in_dir', type=str, required=True, help='Input directory')
    parser.add_argument('--out_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'test'], 
                        help='Mode of data.')
    parser.add_argument('--seeds', nargs='+', required=True, type=int, help='A list of integers.')    
    parser.add_argument('--size', required=False, default=1.0, 
                        type=float, help='Percentage of data to use.')
    parser.add_argument('--expl_dir', type=str, required=False, help='Explanation directory')
    
    # Parse the arguments
    args = parser.parse_args()
    
    expl = None
    if args.expl_dir is not None:
        expl = {}
        for file in os.listdir(args.expl_dir):
            with open(args.expl_dir+"/"+file) as f:
                j = json.load(f)
            dataset = j['settings']['dataset']  
            expl[dataset] = {}
            for r in j['responses']:
                expl[dataset][r['query_id']] = r['response']
    
    prompts = []    
    for seed in args.seeds: 
        for file in os.listdir(args.in_dir+str(seed)):
            with open(args.in_dir+str(seed)+"/"+file) as f:
                j = json.load(f)
                
            dataset = j['settings']['dataset']    
            # seed = j['settings']['seed'] 
            
            size = int(len(j['prompts']) * args.size)
            original_prompts = j['prompts'][:size]
            
            for no, p in enumerate(original_prompts):
                if no % 50 == 0:
                    print('Query {}/{}\r'.format(no, len(original_prompts)), end='')
        
                if args.mode == 'train':
                    if expl is None:
                        conv = [
                            {"from":"human", "value": p['prompt']},
                            {"from":"gpt", "value":f"[{p['answer']}]"}
                            ]
                    else:
                        e = expl[dataset][p['query_id']]
                        conv = [
                            {"from":"human", "value": p['prompt']},
                            {"from":"gpt", "value":f"[{p['answer']}], {e}"}
                            ]
                elif args.mode == 'test':
                    conv = [
                        {"from":"human", "value": p['prompt']},
                        ]
                    
                d = {'id': '{}_{}_{}'.format(dataset, seed, p['query_id']),
                     'conversations': conv,
                     'true': p['answer'], 'gt': p['ground_truth']
                     }    
                prompts.append(d)
                
            if args.mode == 'test':
                path2 = args.out_dir + file.replace(".json", "_test.json")
                os.makedirs(os.path.dirname(path2), exist_ok=True)
                with open(path2, 'w') as f:
                    f.write(json.dumps(prompts, indent=4))        
                prompts = []
        
        if args.mode == 'train':        
            path2 = args.out_dir + "train.json"
            os.makedirs(os.path.dirname(path2), exist_ok=True)
            with open(path2, 'w') as f:
                f.write(json.dumps(prompts, indent=4))
