import numpy as np
import pandas as pd
import pdb
import json
from functools import partial

import torch
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split, cross_val_score

from pygod.detector import CoLA, GAE
from pygod.metric import eval_roc_auc, eval_recall_at_k
from sklearn.preprocessing import StandardScaler

from utils import read_offshore, evaluate_predictions, powerset, generate_blacklist_from_config, change_to_ohe, SOURCES_PREFIX

import argparse

parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--source', help='The leak source in ICIJ', required=True)
parser.add_argument('--centralities_file', help='File containig the centralities of the nodes', required=True)
parser.add_argument('--blacklist_config', help='config for blacklist', required=True)
parser.add_argument('--output_file', help='results output json', required=True)
args = parser.parse_args()

centralities_file = args.centralities_file
source = args.source
if source not in SOURCES_PREFIX:
    raise ValueError("Pass one of the sources:", SOURCES_PREFIX)
blacklist_config = args.blacklist_config
output_file = args.output_file
node_tables, relationships = read_offshore('.cache', 
                               drop_duplicates=True, 
                               duplicate_removal_key=['node_id_start', 'node_id_end'],
                               fill_na_sourceID=False, 
                               sub_same_as=False)

# filter out non panama papers
source_relationships = relationships[~(relationships['sourceID'].isna())]
source_relationships = source_relationships[source_relationships['sourceID'].str.startswith(source)].copy()
"""
# Data preperation
Read the centralities table
"""
centrality_df = pd.read_csv(centralities_file, index_col=0)
"""
The data table is the table that will contain, for each vertex, its
features (centralities) and its label. Right now it contains 
the features only.
"""
data_df = centrality_df.copy()
# Create the dataset
centrality_features = ['eigenvector_centrality', 'pagerank', 'degree_centrality', 'betweenness_centrality']
# Add node type as an attribute
node_df = pd.concat([df for df in node_tables.values()], axis=0, ignore_index=True).drop_duplicates(subset=['node_id'])
old_size = data_df.shape[0]
data_df = data_df.merge(node_df[['node_id', 'node_type']].rename(columns={'node_id':'vertex'}), on='vertex', how='left')
assert(old_size == data_df.shape[0])
print(data_df.head())
# Add the columns 'node_type_cols' instead of 'node_type', which are one-hot-encodings of 'node_type' values
data_df, node_type_features = change_to_ohe(data_df, 'node_type')
# Standardize features
data_df[centrality_features] = StandardScaler().fit_transform(data_df[centrality_features])
print(data_df.head())
"""
## Read the blacklist table
"""
blacklist = generate_blacklist_from_config(blacklist_config, nodes=node_tables, format='json')
blacklist_nodes_set = set(blacklist['node_id'].to_numpy().tolist())
"""
Add a column to the data table that will contain, for each vertex
whether its an anomaly (blacklisted) or not. 0=not anomaly, 1=anomaly
"""
data_df['label'] = data_df['vertex'].apply(lambda x: x in blacklist_nodes_set).astype(int)
value_counts = data_df['label'].value_counts()
print("Distribution of anomalies:")
print(f"Non-anomaly (0): {value_counts[0]:,d} ({value_counts[0]/len(data_df):.3%})")
print(f"Anomaly (1):     {value_counts[1]:,d} ({value_counts[1]/len(data_df):.3%})")
"""
Rename the vertices according to their index in data_df
"""
#data_df_copy = data_df.copy()
data_df = data_df.reset_index(drop=True)
vertex_to_id_map = data_df['vertex'].reset_index().set_index('vertex').to_dict()['index']
source_relationships['node_id_start'] = source_relationships['node_id_start'].map(vertex_to_id_map)
source_relationships['node_id_end'] = source_relationships['node_id_end'].map(vertex_to_id_map)
"""
Add node features
"""
#features = ['degree_centrality']
scores = []
test_size = 0.1
"""
Number of times we will execute the pipeline
"""
seed=47
num_iterations = 5
directed = 1
for method_name, method in [
        ('CoLA', partial(CoLA)),
        ('GAE', partial(GAE)),
        ]:
    for use_node_type in [True, False]:
        for sub_features in [list(x) for x in powerset(centrality_features)]:
            if use_node_type:
                sub_features = sub_features + node_type_features
            if len(sub_features) < 1:
                continue
            print(f"{method_name}, {sub_features}")
            data = Data(edge_index=torch.tensor(source_relationships[['node_id_start', 'node_id_end']].to_numpy().T), x=torch.tensor(data_df[sub_features].to_numpy(), dtype=torch.float), y=torch.tensor(data_df['label'].to_numpy()))
            #for i in range(data_df_copy.shape[0]):
            #    row = data_df_copy.iloc[i]
            #    vertex_id = row['vertex']
            #    feats = row[features].tolist()
            #    label = row['label']
            #    id = vertex_to_id_map[vertex_id]
            #    assert(data.y[id]==label)
            #    assert(torch.equal(data.x[id,:],torch.tensor(feats, dtype=torch.float)))
            #for u, v in source_relationships[['node_id_start', 'node_id_end']]:
            #    vid = vertex_to_id_map[v]
            #    uid = vertex_to_id_map[u]
            #
            if not directed:
                data.edge_index = to_undirected(data.edge_index)
            random_state = np.random.RandomState(seed)
            for i in range(num_iterations):
                idxes = np.arange(data.x.shape[0])
                labels = data_df['label'].to_numpy()
                X_train, X_test, y_train, y_test = train_test_split(idxes, labels, test_size=test_size, stratify=labels, random_state=random_state)
                stats = []
                detector = method(gpu=0, verbose=0)
                detector.fit(data)
                pred, score, prob = detector.predict(
                        data,
                        return_pred=True,
                        return_prob=True,
                        return_score=True)

                y_true = y_test
                y_score = score[X_test]
                y_pred = pred[X_test]
                y_prob = prob[X_test]
                stats.append(evaluate_predictions(y_true=y_true, y_score=y_score, y_pred=y_pred, y_prob=y_prob))
            stats = {key: np.mean([d[key] for d in stats]) for key in stats[0].keys()}
            print(f"{method_name}: {stats['aucroc']}")
            sub_features += 'directed' if directed else 'undirected'
            with open(output_file, 'a') as fout:
                fout.write(json.dumps({**stats, **{'method':method_name, 'features':sub_features, 'num_iterations': num_iterations}}) +'\n')
            #for key, value in stats.items():
            #    print(f"{key}: {float(value):.3f}")
