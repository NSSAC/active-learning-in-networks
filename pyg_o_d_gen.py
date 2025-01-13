import numpy as np
import pandas as pd
#import pdb
import json
from functools import partial

import torch
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split

from pygod.detector import CoLA, GAE
methods = {
        'CoLA': partial(CoLA),
        'GAE': partial(GAE),
        }

from sklearn.preprocessing import StandardScaler

from utils import evaluate_predictions, powerset, change_to_ohe, flatten

import argparse

parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--edges_file', help='Path to the edge list', required=True)
parser.add_argument('--output', help='Path to output file', required=True)
parser.add_argument('--source_col_label', help='column name of the source node of an edge', required=False, default='source_id')
parser.add_argument('--target_col_label', help='column name of the source node of an edge', required=False, default='target_id')
parser.add_argument('--node_id_col_label', help='column name of the node ID in the produced table', required=False, default='node_id')
parser.add_argument('--undirected', action='store_false', dest='directed',
                   help='If specified, treat the graph as undirected (default: directed)')
parser.add_argument('--features_files', nargs='+', help='File containig the centralities of the nodes', required=True)
parser.add_argument('--numeric_feature_columns', required=False, nargs='*')
parser.add_argument('--std_feature_columns', required=False, nargs='*')
parser.add_argument('--categorical_feature_columns', required=False, nargs='*')
parser.add_argument('--blacklist_file', help='file containing the blacklisted nodes', required=True)
parser.add_argument('--powerset_features', action='store_true')
parser.add_argument('--individual_features', action='store_true')
parser.add_argument('--ignore_missing_features', action='store_true')
parser.add_argument('--method_name', help='The method used for anomaly detection', choices=methods.keys())
parser.add_argument('--test_size', required=False, default=0.1, type=float)
parser.add_argument('--seed', required=False, default=47, type=int)
parser.add_argument('--num_iterations', required=False, default=5, type=int)

args = parser.parse_args()

edges_file = args.edges_file
source_col_label = args.source_col_label
target_col_label = args.target_col_label
node_id_col_label = args.node_id_col_label 
features_files = args.features_files
categorical_feature_columns = args.categorical_feature_columns if args.categorical_feature_columns is not None else []
numeric_feature_columns = args.numeric_feature_columns if args.numeric_feature_columns is not None else []
std_feature_columns = args.std_feature_columns if args.std_feature_columns is not None else []
blacklist_file = args.blacklist_file
output = args.output
powerset_features = args.powerset_features
individual_features = args.individual_features
ignore_missing_features = args.ignore_missing_features
directed = args.directed
method_name = args.method_name
method = methods[method_name] 
test_size = args.test_size
seed = args.seed
num_iterations = args.num_iterations

assert len(set(numeric_feature_columns).intersection(set(std_feature_columns))) == 0, "A feature must either be an std feature or a numeric feature, not both"
assert len(set(numeric_feature_columns).intersection(set(categorical_feature_columns))) == 0, "A feature must either be an categorical feature or a numeric feature, not both"
assert len(set(std_feature_columns).intersection(set(categorical_feature_columns))) == 0, "A feature must either be an categorical feature or a std feature, not both"

relationships = pd.read_csv(edges_file)
# filter out non panama papers
"""
# Data preperation
Read the centralities table
"""
feature_tables = []
for file in features_files:
    feature_tables.append(pd.read_csv(file))
data_df = pd.concat([table.set_index(node_id_col_label) for table in feature_tables], axis=1).reset_index()
if not all([feature_tables[0].shape[0] == table.shape[0] for table in feature_tables]):
    print("There is a mismatch in feature table sizes. Filling missing values with 0")
    data_df = data_df.fillna(0)
# if no columns are passed assume all columns are numerical features
if numeric_feature_columns is None and categorical_feature_columns is None and std_feature_columns is None:
    numeric_feature_columns  = [col for col in data_df.columns if col != node_id_col_label]
"""
The data table is the table that will contain, for each vertex, its
features (centralities) and its label. Right now it contains 
the features only.
"""
if ignore_missing_features:
    numeric_feature_columns = [col for col in numeric_feature_columns if col in data_df.columns]
    std_feature_columns = [col for col in std_feature_columns if col in data_df.columns]
    categorical_feature_columns = [col for col in categorical_feature_columns if col in data_df.columns]
# Standardize features
if std_feature_columns is not None and len(std_feature_columns) > 0:
    data_df[std_feature_columns] = StandardScaler().fit_transform(data_df[std_feature_columns])
# Add node type as an attribute
# Add the columns 'node_type_cols' instead of 'node_type', which are one-hot-encodings of 'node_type' values
ohe_feature_columns = []
if categorical_feature_columns is not None:
    for cat_feat in categorical_feature_columns:
        data_df, ohe_columns = change_to_ohe(data_df, cat_feat)
        ohe_feature_columns.append((cat_feat, ohe_columns))
"""
## Read the blacklist table
"""
blacklist_csv = pd.read_csv(blacklist_file)
blacklist_nodes_set = set(blacklist_csv[node_id_col_label].to_numpy().tolist())
"""
Add a column to the data table that will contain, for each vertex
whether its an anomaly (blacklisted) or not. 0=not anomaly, 1=anomaly
"""
data_df['label'] = data_df[node_id_col_label].apply(lambda x: x in blacklist_nodes_set).astype(int)
value_counts = data_df['label'].value_counts()
print("Distribution of anomalies:")
print(f"Non-anomaly (0): {value_counts[0]:,d} ({value_counts[0]/len(data_df):.3%})")
print(f"Anomaly (1):     {value_counts[1]:,d} ({value_counts[1]/len(data_df):.3%})")
"""
Rename the vertices according to their index in data_df
"""
#data_df_copy = data_df.copy()
data_df = data_df.reset_index(drop=True)
vertex_to_id_map = data_df[node_id_col_label].reset_index().set_index(node_id_col_label).to_dict()['index']
relationships[source_col_label] = relationships[source_col_label].map(vertex_to_id_map)
relationships[target_col_label] = relationships[target_col_label].map(vertex_to_id_map)


"""
Add node features
"""
scores = []
"""
Number of times we will execute the pipeline
"""
all_features = numeric_feature_columns+std_feature_columns+[cols for _, cols in  ohe_feature_columns]
if powerset_features:
    feature_sets = powerset(all_features)
elif individual_features:
    feature_sets = [[feature] for feature in all_features]
else:
    feature_sets = [all_features] 
for sub_features in feature_sets:
    if len(sub_features) < 1:
        continue
    print(f"{method_name}, {sub_features}")
    sub_features = flatten(sub_features)
    data = Data(edge_index=torch.tensor(relationships[[source_col_label,target_col_label]].to_numpy().T), x=torch.tensor(data_df[sub_features].to_numpy(), dtype=torch.float), y=torch.tensor(data_df['label'].to_numpy()))
    #for i in range(data_df_copy.shape[0]):
    #    row = data_df_copy.iloc[i]
    #    vertex_id = row['vertex']
    #    feats = row[features].tolist()
    #    label = row['label']
    #    id = vertex_to_id_map[vertex_id]
    #    assert(data.y[id]==label)
    #    assert(torch.equal(data.x[id,:],torch.tensor(feats, dtype=torch.float)))
    #for u, v in source_relationships[[source_col_label,target_col_label]]:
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
    sub_features += ['directed'] if directed else ['undirected']
    with open(output, 'a') as fout:
        fout.write(json.dumps({**stats, **{'method':method_name, 'features':sub_features, 'num_iterations': num_iterations}}) +'\n')
    #for key, value in stats.items():
    #    print(f"{key}: {float(value):.3f}")
