import pdb
import torch
import pandas as pd
import numpy as np
import networkx as nx
import os
import json
import zipfile
from urllib import request
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix, accuracy_score

from blacklist import generate_blacklist_from_opensanctions, apply_blacklist_to_nodes

SOURCES_PREFIX=['Bahamas Leaks', 'Offshore Leaks', 'Panama Papers', 'Pandora Papers', 'Paradise Papers']
def get_shortened_source(source):
    if isinstance(source, float):
        return source
    for prefix in SOURCES_PREFIX:
        if source.startswith(prefix):
            return prefix
    return source
def generate_blacklist_from_config(file_path, nodes, format='json'):
    if format == 'json':
        with open(file_path, 'r', encoding='utf-8') as fin:
            config = json.loads(fin.read())
    else:
        raise ValueError(f"generate_blacklist_from_opensanctions does not support {format}")
    datasets = config['datasets']
    uniform_case = config['uniform_case']
    use_txt = config['use_txt']
    use_csv = config['use_csv']
    use_today = config['use_today']
    uniform_case = config['uniform_case']
    remove_specials = config['remove_specials']
    blacklist_names, links_used = generate_blacklist_from_opensanctions(datasets, use_csv=use_csv, use_txt=use_txt, use_today=use_today)
    #nodes, relationships = read_offshore('.cache')
    blacklist = apply_blacklist_to_nodes(blacklist_names,list(nodes.values()), uniform_case=uniform_case, remove_specials=remove_specials) 
    print(f"Using {blacklist.shape[0]} blacklisted nodes", flush=True)
    return blacklist

def powerset(iterable):
    from itertools import chain, combinations
    """Generate the powerset of a given iterable, sorted by subset size."""
    s = list(iterable)
    return [list(x) for x in chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))]

def read_offshore(cache_path, fill_na_sourceID=True, drop_duplicates=True, duplicate_removal_key=None, sub_same_as=False):
    """
    - Add to each relationship the sourceID of the start and end nodes as start_sourceID and end_sourceID
    if fill_na_sourceID is true performs the following:
        - Fills nan sourceID values of relationships with start_sourceID
        - For every relationship where the start_sourceID end_sourceID don't match, if the rel_type of said 
          relationship does not contain 'same' or 'similar', adds a duplicate edge where sourceID of that edge
          is the other sourceID (of the other end of the relationship)
    """
    LINK='https://offshoreleaks-data.icij.org/offshoreleaks/csv/full-oldb.LATEST.zip'
    ZIP_FILE = 'full-oldb.LATEST.zip'
    def add_path(file):
        return os.path.join(cache_path, file)
    # Read the offshore dataset
    

    # Each one of these files contains a table of information about a type
    # of nodes.
    files= {'addresses': add_path('nodes-addresses.csv'), 'entities': add_path('nodes-entities.csv'), 'intermediaries': add_path('nodes-intermediaries.csv'), 'officers': add_path('nodes-officers.csv'), 'others': add_path('nodes-others.csv'), 'relationships': add_path('relationships.csv')}
    for _, f in files.items():
        if not os.path.isfile(f):
            if not os.path.isdir(cache_path):
                os.mkdir(cache_path)
            request.urlretrieve(LINK, os.path.join(cache_path, ZIP_FILE))
            with zipfile.ZipFile(os.path.join(cache_path, ZIP_FILE)) as zip_ref:
                zip_ref.extractall(cache_path)
            break
    addresses = pd.read_csv(files['addresses'])
    entities = pd.read_csv(files['entities'], low_memory=False)
    intermediaries = pd.read_csv(files['intermediaries'], low_memory=False)
    officers = pd.read_csv(files['officers'], low_memory=False)
    others = pd.read_csv(files['others'], low_memory=False)
    # Formatting
    entities['name'] = entities['name'].apply(lambda x: str(x).strip())
    intermediaries['name'] = intermediaries['name'].apply(lambda x: str(x).strip())
    officers['name'] = officers['name'].apply(lambda x: str(x).strip())
    others['name'] = others['name'].apply(lambda x: str(x).strip())
    addresses['name'] = addresses['name'].apply(lambda x: str(x).strip())
    # This table contains the edges (relationships) in the network
    # The columns `node_start_id` and `node_start_end` contain the 
    # source and destination of each relationship
    node_dfs =  {'addresses': addresses, 'entities': entities, 'intermediaries': intermediaries, 'officers': officers, 'others': others}
    relationships = pd.read_csv(files['relationships'], low_memory=False)
    if drop_duplicates:
        if duplicate_removal_key is not None and any([k not in relationships.columns for k in duplicate_removal_key]):
            raise ValueError(f"The columns {duplicate_removal_key} are not in the relationships table")
        relationships = relationships.drop_duplicates(subset=duplicate_removal_key, ignore_index=True)
    if fill_na_sourceID:
        print(f"size {relationships.shape[0]}")
        all_nodes = pd.concat(list(node_dfs.values()), axis=0).drop_duplicates()
        #relationships['start_sourceID'] = relationships.apply(lambda row: all_nodes[all_nodes['node_id'] == row['node_id_start']].iloc[0]['node_id'], axis=1)
        #relationships['end_sourceID'] = relationships.apply(lambda row: all_nodes[all_nodes['node_id'] == row['node_id_end']].iloc[0]['node_id'], axis=1)
        relationships = relationships.merge(all_nodes[['node_id','sourceID']].rename(columns={'sourceID':'start_sourceID'}), left_on='node_id_start', right_on='node_id', how='left').drop(labels=['node_id'], axis=1)
        relationships = relationships.merge(all_nodes[['node_id','sourceID']].rename(columns={'sourceID':'end_sourceID'}), left_on='node_id_end', right_on='node_id', how='left').drop(labels=['node_id'], axis=1)
        print(f"size {relationships.shape[0]}")
        # fill na sources according to start_sourceID
        relationships['sourceID'] = relationships['sourceID'].fillna(relationships['start_sourceID'])
        # Add a new row for each  
        new_rows = relationships[((relationships['start_sourceID'].apply(get_shortened_source)) != (relationships['end_sourceID'].apply(get_shortened_source))) & (relationships['rel_type'].str.contains('same') == False) & (relationships['rel_type'].str.contains('similar') == False)].copy()
        if new_rows.shape[0] > 0:
            print("Adding new rows for cross-source edges")
            new_rows['sourceID'] = new_rows.apply(lambda x: x['start_sourceID'] if x['start_sourceID'] != x['sourceID'] else x['end_sourceID'],axis=1)
            relationships = pd.concat([relationships, new_rows], axis=0, ignore_index=True)
    if sub_same_as:
        same_as_rels = relationships[
                ~(relationships['rel_type'].str.contains('probably'))
                &
                (
                    (relationships['rel_type'].str.contains('same_company'))
                    |
                    (relationships['rel_type'].str.contains('same_as'))
                    |
                    (relationships['rel_type'].str.contains('same_id'))
                    )
                # &
                # (relationships['rel_type'].str.contains('same_name_as'))
                ]
        rep_dict = {old: new for old, new in zip(same_as_rels['node_id_start'], same_as_rels['node_id_end'])}
        #relationships = relationships[~(relationships['rel_type'].str.contains('same'))]
        #relationships = relationships.loc[relationships.index.difference(same_as_rels.index)]
        relationships['node_id_start'] = relationships['node_id_start'].map(lambda x : rep_dict.get(x,x))
        relationships['node_id_end'] = relationships['node_id_end'].map(lambda x : rep_dict.get(x,x))
    for name, df in node_dfs.items():
        df['node_type'] = name
    return node_dfs, relationships

def turn_to_ndarray(obj):
    if isinstance(obj, torch.Tensor): 
        return obj.numpy()
    elif isinstance(obj, pd.DataFrame): 
        return obj.to_numpy()
    elif isinstance(obj, np.ndarray): 
        return obj


def top_k_recall(y_true, y_prob, k):
    y_true = turn_to_ndarray(y_true).ravel()
    y_prob = turn_to_ndarray(y_prob).ravel()
    df = pd.DataFrame({'label':y_true, 'prob':y_prob})
    pos_in_k = df.sort_values(by='prob', ascending=False).head(n=k)['label'].sum()
    total_pos = np.sum(y_true)
    return pos_in_k/total_pos
    

def evaluate_predictions(y_true, y_score, y_prob, y_pred):
    """
    y_true: labels of nodes as 0 (non anomaly) and 1 (anomaly)
    y_score: non thresholded scores
    y_prob: the probabilities
    """
    stats = {}
    inv_y_true = 1-y_true
    inv_y_pred = 1-y_pred
    inv_y_prob = 1-y_prob
    stats['aucroc'] = roc_auc_score(y_true=y_true, y_score=y_score)
    stats['accuracy'] = accuracy_score(y_true=y_true, y_pred=y_pred)
    label_prob_df = pd.DataFrame({'label':turn_to_ndarray(y_true).ravel(), 'prob':turn_to_ndarray(y_prob).ravel()})
    label_prob_sorted_df = label_prob_df.sort_values(by='prob', ascending=False).reset_index(drop=True)
    anom_prob = label_prob_sorted_df[label_prob_sorted_df['label'] == 1]
    stats['total_test_set_size'] = y_true.shape[0]
    for i in range(min(10, anom_prob.shape[0])):
        stats[f'top_{i}_location'] = int(anom_prob.iloc[i].name)
    for k in np.arange(1000, int(y_true.shape[0]/10),1000) :
        recall_at_k = top_k_recall(y_true=y_true, y_prob=y_prob, k=k)
        stats[f'recall_at_{k}'] = recall_at_k
    for label, (true, pred, prob) in [('anom', (y_true, y_pred, y_prob)), ('nonanon', (inv_y_true, inv_y_pred, inv_y_prob))]:
        stats[f'{label}_precision'] = precision_score(y_true=true, y_pred=pred, zero_division=0)
        stats[f'{label}_recall'] = recall_score(y_true=true, y_pred=pred)

        tn, fp, fn, tp = confusion_matrix(y_true=true, y_pred=pred).ravel()
        stats[f'{label}_TN'] = tn
        stats[f'{label}_TP'] = tp
        stats[f'{label}_FN'] = fn
        stats[f'{label}_FP'] = fp
    return stats

def change_to_ohe(df, col):
    vals = df[col].unique().tolist()
    if set(vals).intersection(set(df.columns.tolist())):
        raise ValueError("A value in the categorical column already exists as a column in the df")
    return df.join(pd.get_dummies(df['node_type']).astype(int)).drop(labels=[col], axis=1), vals
