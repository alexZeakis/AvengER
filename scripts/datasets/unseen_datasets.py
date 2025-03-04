import pandas as pd
import json
from random import sample, seed
import os

def get_sample(set_pos, set_neg, sample_pos_no, sample_neg_no):
    new_pos_sample = min(sample_pos_no, len(set_pos))
    new_neg_sample = min(sample_neg_no, len(set_neg))
    
    # SAMPLE QUERY ENTITIES
    sample_pos = set(sample(list(set_pos), new_pos_sample))
    sample_neg = set(sample(list(set_neg), new_neg_sample))
    sample_total = sample_pos | sample_neg
    return {'pos': len(sample_pos), 'neg': len(sample_neg), 
            'total':len(sample_total),  'sample': sample_total}

def get_examples(no_pos, no_neg, t_edges, blocking_model):
    out_data_dir = or_out_data_dir + "/" + blocking_model + "/" + t_edges.split("_")[0] + "/FT/"
    out_data_dir_2 = or_out_data_dir + "/" + blocking_model + "/" + t_edges.split("_")[0] + "/PT/"
    
    for d_dir in os.listdir(in_data_dir):
        print(d_dir)
        gt = pd.read_csv(in_data_dir+d_dir+"/gt.csv")
        gt = gt.set_index('D1')['D2'].to_dict()
        
        with open(in_log_dir+'blocking/blocking_results_'+blocking_model + '.txt') as o:
            for line in o:
                j = json.loads(line)
                if j['dataset'] == d_dir:
                    break
                
        edges = set([(x,y) for (x,y,_) in j[t_edges]])
        # D1_pred = set([x[0] for x in edges]) # this can be lower than |D1|
        block_options = {}
        for edge in j[t_edges]:
            if edge[0] not in block_options:
                block_options[edge[0]] = set([edge[1]])
            else:
                block_options[edge[0]].add(edge[1])        


        sample_edges = pd.read_csv(out_data_dir + d_dir + '_sample.csv')
        sample_edges = set([(x,y) for (x,y,_,_) in sample_edges.values])
        
        
        rem_edges = edges - sample_edges
        # print(len(edges), len(sample_edges), len(rem_edges))
        q_entities = set([x for (x,y) in rem_edges])
        
        D1_pos, D1_neg = set(), set()
        for q in q_entities:
            if q not in gt:
                D1_neg.add(q)
            else:
                if gt[q] in block_options[q]:
                    D1_pos.add(q)
                else:
                    D1_neg.add(q)
        print('\t\tPopulation: Positive: {}, Negative: {}'.format(len(D1_pos), len(D1_neg)))
    
        log = get_sample(D1_pos, D1_neg, no_pos, no_neg)
        examples = log['sample']
        
        example_edges = [e for e in rem_edges if e[0] in examples]
        example_edges = pd.DataFrame(example_edges, columns=['D1', 'D2'])
        example_edges['True'] = example_edges.D1.apply(lambda x: gt.get(x, -1))
        example_edges['Options'] = example_edges.D1.apply(lambda x: list(block_options[x]))
        os.makedirs(os.path.dirname(out_data_dir_2), exist_ok=True)
        example_edges.to_csv(out_data_dir_2 + d_dir + '_sample.csv', index=False, header=True)

if __name__ == '__main__':
    seed(1924)
    in_log_dir = '../../log/'
    in_data_dir = '../../data/ccer/cleaned/original/'
    or_out_data_dir = '../../data/ccer/cleaned/sample/'
    get_examples(300, 100, 'intersection_results', 'sgtrt5')
