import pandas as pd
import json
from random import sample, seed
from collections import Counter
import os

seed(1924)

def get_sample(set_pos, set_neg, sample_pos_no, sample_neg_no):
    new_pos_sample = min(sample_pos_no, len(set_pos))
    new_neg_sample = min(sample_neg_no, len(set_neg))
    
    # SAMPLE QUERY ENTITIES
    sample_pos = set(sample(list(set_pos), new_pos_sample))
    sample_neg = set(sample(list(set_neg), new_neg_sample))
    sample_total = sample_pos | sample_neg
    return {'pos': len(sample_pos), 'neg': len(sample_neg), 
            'total':len(sample_total),  'sample': sample_total}

def print_stats(l):
    c = Counter()
    c.update([x[0] for x in l])
    return sum(c.values()) / len(c.values())

def calc_recall(true, preds):
    return len(true & preds) / len(true)

def calc_precision(true, preds):
    return len(true & preds) / len(preds)

def calc_f1(precision, recall):
    return 2 * precision * recall / (precision+recall)

in_log_dir = '../../log/'
in_data_dir = '../../data/ccer/cleaned/original/'
or_out_data_dir = '../../data/ccer/cleaned/sample/'


def create_sample(no_pos, no_neg, t_edges, blocking_model):
    """
    Generate a sample of IDs from the blocking results.

    Args:
        no_pos (int): Number of positive samples to select.
        no_neg (int): Number of negative samples to select.
        t_edges (str): Key for edges in the JSON blocking results.
        blocking_model (str): Name of the blocking model.

    Returns:
        dict: A dictionary with dataset names as keys and sampled IDs as values.
    """
    sampled_ids = {}

    for d_dir in os.listdir(in_data_dir):
        print(d_dir)
        gt_df = pd.read_csv(in_data_dir + d_dir + "/gt.csv")
        gt_set = set(gt_df.apply(lambda x: (x[0], x[1]), axis=1).values)
        D1_keys = set(gt_df.D1.values)

        with open(in_log_dir + 'blocking/blocking_results_' + blocking_model + '.txt') as o:
            for line in o:
                j = json.loads(line)
                if j['dataset'] == d_dir:
                    break
        
        edges = set([tuple(x) for x in j[t_edges]])
        D1_pred = set([x[0] for x in edges])

        D1_pos = D1_pred & D1_keys
        D1_neg = D1_pred - D1_keys
        print('\tPopulation: Positive: {}, Negative: {}'.format(len(D1_pos), len(D1_neg)))

        sample_log = get_sample(D1_pos, D1_neg, no_pos, no_neg)
        D1_sample_total = sample_log.pop('sample')
        print('\tSample: Positive: {}, Negative: {}, Total: {}'.format(sample_log['pos'], sample_log['neg'], sample_log['total']))

        sampled_ids[d_dir] = D1_sample_total
        
        with open('../../../log/datasets/sampled_ids.json', 'w') as f:
            f.write(json.dumps(sampled_ids, indent=4))

    return sampled_ids

def filter_results(sampled_ids, t_edges, blocking_model):
    """
    Filter blocking results using the sampled IDs.

    Args:
        sampled_ids (dict): Dictionary of sampled IDs for each dataset.
        t_edges (str): Key for edges in the JSON blocking results.
        blocking_model (str): Name of the blocking model.

    Returns:
        dict: A dictionary with filtered results and evaluation metrics for each dataset.
    """
    stats_df = {}
    

    for d_dir in os.listdir(in_data_dir):
        if d_dir not in sampled_ids:
            continue

        print(d_dir)
        gt_df = pd.read_csv(in_data_dir + d_dir + "/gt.csv")
        gt_set = set(gt_df.apply(lambda x: (x[0], x[1]), axis=1).values)
        gt_dict = {x: y for x, y in gt_set}

        with open(in_log_dir + 'blocking/blocking_results_' + blocking_model + '.txt') as o:
            for line in o:
                j = json.loads(line)
                if j['dataset'] == d_dir:
                    break

        edges = set([tuple(x) for x in j[t_edges]])
        D1_sample_total = sampled_ids[d_dir]

        sample_edges = set([tuple(x) for x in edges if x[0] in D1_sample_total])
        len_edge = len(j[t_edges][0])

        if len_edge == 3:
            columns = ['D1', 'D2', 'Score']
        else:
            columns = ['D1', 'D2']

        sample_edges_df = pd.DataFrame(sample_edges, columns=columns)
        sample_edges_df['True'] = sample_edges_df.D1.apply(lambda x: gt_dict.get(x, -1))
        print('\tSample edges: {}'.format(sample_edges_df.shape[0]))

        out_data_dir = or_out_data_dir + blocking_model + "/" + t_edges.split("_")[0] + "/" + "PT/"
        path2 = out_data_dir + d_dir + '_sample.csv'
        print(path2)
        os.makedirs(os.path.dirname(path2), exist_ok=True)
        sample_edges_df.to_csv(path2, index=False, header=True)

        # EVALUATING SAMPLE
        preds = set(sample_edges_df.apply(lambda x: (int(x['D1']), int(x['D2'])), axis=1).values)
        true = set(sample_edges_df.loc[sample_edges_df['True'] != -1].apply(lambda x: (int(x['D1']), int(x['True'])), axis=1).values)

        precision = calc_precision(true, preds)
        recall = calc_recall(true, preds)
        f1 = calc_f1(precision, recall)
        print('\tPrecision: {:.2f}, Recall: {:.2f}, F1: {:.2f}'.format(precision, recall, f1))

        stats_df[d_dir] = {
            'evaluation': {'precision': precision, 'recall': recall, 'f1': f1},
            # 'sample': {'original': {'pos': len(D1_pos), 'neg': len(D1_neg), 'total': len(edges)}},
        }

    return stats_df

sampled_ids = create_sample(300, 100, 'intersection_results', 'sgtrt5')
# with open('../../log/datasets/sampled_ids.json') as f:
    # sampled_ids = json.load(f)
stats = filter_results(sampled_ids, 'intersection_results', 'sgtrt5')
stats = filter_results(sampled_ids, 'q2i_results', 'sgtrt5')
