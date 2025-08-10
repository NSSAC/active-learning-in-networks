import pickle
from time import time
from sklearn.ensemble import RandomForestClassifier
from skactiveml.classifier import SklearnClassifier
from skactiveml.pool import UncertaintySampling
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data
import os
import torch
import numpy as np
import pandas as pd
import json
import yaml
from functools import partial

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import evaluate_predictions, powerset, change_to_ohe, flatten, dumb_perturb_flip_0_to_1, dumb_perturb_flip_1_to_0, feature_perturb_flip, feature_perturb_set, random_perturb_set, feature_perturb_set_correctly, active_learning_full_labeling, active_learning_full_missing_value, turn_to_ndarray, active_learning_threshold_labeling, multi_feature_perturb_flip, multi_feature_std_perturb_flip, multi_feature_std_sum_squares_perturb_flip, active_learning_oracle_perfect, active_learning_oracle_uniform, active_learning_oracle_nonuniform_label, process_mapping, active_learning_oracle_nonuniform_feature_bins, error_prob_feature_functional_map, active_learning_oracle_nonuniform_feature_functional, persistent_error_prob_array, feature_perturb_set_correctly_with_error, perturb_set_correctly_with_error, active_learning_oracle_bias, USPlusGNNTakeTwo, cluster_igraph, single_cluster, active_learning_interm_functions, aggregate_count_neighbors, AlfNet, active_learning_cc_aggregate_functions, USCC, RandomSampler, USPlusGNN, USPlusGNNScores, US, cluster_metis, active_learning_easy_start, active_learning_full_information, early_stopping_funcs, cluster_leiden_paper, AlfNetHeirarchical
from ml import methods

import argparse

def filter_out_gt(node_id_to_value, node_id, value):
    if node_id_to_value[node_id] <= value:
        return True
    else:
        return False


active_learning_oracle_error_prob_func_count_conditionals={
        'filter_out_gt': filter_out_gt 
        }

active_learning_initial_labeling_strategies = {
        'active_learning_full_labeling': active_learning_full_labeling,
        'active_learning_threshold_labeling': active_learning_threshold_labeling,
        'active_learning_full_missing_value': active_learning_full_missing_value,
        'active_learning_easy_start': active_learning_easy_start,
        'active_learning_full_information':active_learning_full_information
        }

clustering = {
        'nop': single_cluster,
        'edge_betweenness': cluster_igraph,
        'edge_betweenness_paper': cluster_leiden_paper,
        'edge_betweenness_metis': cluster_metis
        }
perturb_strategies = {
        'dumb_1_to_0': dumb_perturb_flip_1_to_0,
        'dumb_0_to_1': dumb_perturb_flip_0_to_1,
        'feature': feature_perturb_flip,
        'multi_feature_norm_sum': multi_feature_perturb_flip,
        'multi_feature_norm_sum_square': multi_feature_perturb_flip,
        'multi_feature_std_sum': multi_feature_std_perturb_flip,
        'multi_feature_std_sum_square': multi_feature_std_sum_squares_perturb_flip,
        'feature_set': feature_perturb_set,
        'feature_set_correct_uniform_error': feature_perturb_set_correctly_with_error,
        'set_correct_uniform_error':perturb_set_correctly_with_error,
        'random_set': random_perturb_set,
        'feature_set_correct':feature_perturb_set_correctly,
        }
    
active_learning_sampling_strategies = {
        'uncertainty_sampling_entropy': US,
        'random_sampling': RandomSampler,
        'us_plus_gnn':USPlusGNN,
        'us_plus_gnn_scores':USPlusGNNScores,
        'alfneth': AlfNetHeirarchical,
        'alfnet': AlfNet,
        'us_cc': USCC
        }

feature_perturb_strategies = ['feature', 'feature_set', 'random_set', 'feature_set_correct', 'multi_feature_norm_sum', 'multi_feature_norm_sum_square', 'multi_feature_std_sum', 'multi_feature_std_sum_square', 'feature_set_correct_uniform_error', 'set_correct_uniform_error']

active_learning_oracle_strategies = {
        'perfect': active_learning_oracle_perfect,
        'uniform': active_learning_oracle_uniform,
        'nonuniform_label': active_learning_oracle_nonuniform_label,
        'nonuniform_feature': active_learning_oracle_nonuniform_feature_bins,
        'nonuniform_feature_functional': active_learning_oracle_nonuniform_feature_functional,
        'nonuniform_bias':active_learning_oracle_bias,
        }
active_learning_cost_func_types = {
        'nop': lambda x: 1,
        'inv': lambda x: 1/x,
        'entropy': lambda p_1: np.nan_to_num(-(np.log(p_1)*p_1 + (1-p_1)*np.log(1-p_1)))
        }

gnn_methods = ['CoLA', 'GAE', 'GAE_s']

parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--edge_classification', action='store_true')
parser.add_argument('--edges_file', help='Path to the edge list', required=True)
parser.add_argument('--nodes_file', help='Path to the node list', required=False)
parser.add_argument('--source_col_label', help='column name of the source node of an edge', required=False, default='source_id')
parser.add_argument('--target_col_label', help='column name of the source node of an edge', required=False, default='target_id')
parser.add_argument('--train_test_mask_col_label', help='column name of the train/test mask (0:train, 1:val, 2: test)', required=False)
parser.add_argument('--node_id_col_name', help='column name of the node ID in the produced table', required=False, default='node_id')
parser.add_argument('--entity_id_col_label', help='column name of the ID of entities being classified in the produced table', required=False, default='node_id')
parser.add_argument('--features_files', nargs='+', help='File containig the centralities of the nodes', required=True)
parser.add_argument('--numeric_feature_columns', required=False, action='append', nargs='*', default=[])
parser.add_argument('--std_feature_columns', required=False, action='append', nargs='*', default=[])
parser.add_argument('--categorical_feature_columns', required=False, action='append', nargs='*', default=[])
parser.add_argument('--ohe_categorical_features', required=False, action='store_true', help="Whether to one-hot-encode categorical features or not")
parser.add_argument('--blacklist_file', help='file containing the blacklisted nodes', required=False)
parser.add_argument('--input_label_col', help='Column containing the labels (1 is anomalous)', required=False)
parser.add_argument('--powerset_features', action='store_true')
parser.add_argument('--individual_features', action='store_true')
parser.add_argument('--ignore_missing_features', action='store_true')
parser.add_argument('--undirected', action='store_false', dest='directed',
                   help='If specified, treat the graph as undirected (default: directed)')
parser.add_argument('--output', help='results output json', required=False)
parser.add_argument('--log', help='file to write the logs from the experiment', required=False)
parser.add_argument('--log_freq', help='Cycle frequency to log', required=False, default=1, type=int)
parser.add_argument('--class_weight', help='Model uses class weights', action='store_true')
parser.add_argument('--method_name', help='The method used for anomaly detection', choices=methods.keys())
parser.add_argument('--test_size', required=False, default=0.1, type=float)
parser.add_argument('--train_test_seed', required=False, default=47, type=int)
parser.add_argument('--perturb_seed', required=False, default=47, type=int)
#parser.add_argument('--num_perturb_iterations', required=False, default=5, type=int)
parser.add_argument('--perturb_count', required=False, type=int)
parser.add_argument('--perturb_strategy_name', required=False, choices=perturb_strategies.keys())
parser.add_argument('--perturb_feature', required=False)
parser.add_argument('--perturb_features', required=False, action='append', nargs='*', default=[])
parser.add_argument('--perturb_ascending', type=int, required=False, choices=[0,1], default=0)
parser.add_argument('--perturb_p2n', type=int, required=False, choices=[0,1])
parser.add_argument('--perturb_error_prob', type=float, required=False)
parser.add_argument('--save_anomaly_scores', type=str, required=False, help='Saves the anomaly scores from the first iteration')
parser.add_argument('--active_learning', action='store_true', required=False, help='Uses active learning')
parser.add_argument('--active_learning_early_stopping_criteria', type=json.loads, required=False, default={})
parser.add_argument('--active_learning_initial_label_name', type=str, required=False, help='Strategy to initially label samples', choices=active_learning_initial_labeling_strategies.keys())
parser.add_argument('--active_learning_initial_label_kwargs', type=json.loads, default={})
parser.add_argument('--active_learning_score_feature', type=str, required=False, help='Strategy to initially label samples')
parser.add_argument('--active_learning_cycles', type=int, required=False, help='Number of cycles of active learning', default=20)
parser.add_argument('--active_learning_batch_size', type=int, required=False, help='Number of samples to ask the oracle for', default=20)
parser.add_argument('--active_learning_repeat_samples', action='store_true', required=False, help='Relabeling samples possible?')
parser.add_argument('--active_learning_threshold', type=int, required=False, help='Threshold to label accordingly')
parser.add_argument('--active_learning_ulscores_location', type=str, required=False)
parser.add_argument('--active_learning_partial_fit', action='store_true', required=False)
parser.add_argument('--active_learning_fit_us', action='store_true', required=False)
parser.add_argument('--active_learning_cost_feature', type=str, required=False)
parser.add_argument('--active_learning_cost_func_type', type=str, choices=active_learning_cost_func_types, required=False, default='nop')
parser.add_argument('--active_learning_oracle_strategy', type=str, choices=active_learning_oracle_strategies.keys(), required=False, default='perfect')
parser.add_argument('--active_learning_oracle_error_prob', type=float, required=False, default=0.0)
parser.add_argument('--active_learning_oracle_error_prob_map', nargs='+', required=False)
parser.add_argument('--active_learning_oracle_error_prob_alpha', type=float, required=False)
parser.add_argument('--active_learning_oracle_error_prob_func_count_conditional', choices=active_learning_oracle_error_prob_func_count_conditionals.keys(), required=False)
parser.add_argument('--active_learning_oracle_error_prob_func_count_conditional_column', type=str, required=False)
parser.add_argument('--active_learning_oracle_error_prob_func_count_conditional_degree_limit', type=int, required=False)

parser.add_argument('--active_learning_oracle_error_prob_depth', type=int, required=False)
parser.add_argument('--active_learning_oracle_error_prob_feature', type=str, required=False)
parser.add_argument('--active_learning_oracle_error_prob_func', choices=error_prob_feature_functional_map.keys(), type=str, required=False)
parser.add_argument('--active_learning_oracle_error_prob_func_constant', type=float, required=False, default=0)
parser.add_argument('--active_learning_oracle_error_prob_func_scaler', type=float, required=False, default=1)
parser.add_argument('--active_learning_oracle_error_prob_func_max', type=float, required=False, default=1)
parser.add_argument('--active_learning_oracle_error_prob_func_min', type=float, required=False, default=0)
parser.add_argument('--active_learning_sampling_strategy', type=str, choices=active_learning_sampling_strategies.keys(), required=False, default='uncertainty_sampling_entropy')
parser.add_argument('--active_learning_sampling_strategy_kwargs', type=json.loads, default={})
parser.add_argument('--active_learning_clustering', type=str, choices=clustering.keys(), required=False, default='nop')
parser.add_argument('--active_learning_clustering_kwargs', type=json.loads, default={})
parser.add_argument('--active_learning_interm_function', type=str, choices=active_learning_interm_functions.keys(), default=None)
parser.add_argument('--active_learning_interm_function_kwargs', type=json.loads, default={})
parser.add_argument('--active_learning_cc_aggregate_function', type=str, choices=active_learning_cc_aggregate_functions.keys(), default=None)
parser.add_argument('--active_learning_cc_aggregate_function_kwargs', type=json.loads, default={})

parser.add_argument('--path_to_save_model', required=False, type=str)
parser.add_argument('--path_to_save_test_idx', required=False, type=str)

args = parser.parse_args()
args.categorical_feature_columns = flatten(args.categorical_feature_columns)
args.numeric_feature_columns = flatten(args.numeric_feature_columns)
args.std_feature_columns = flatten(args.std_feature_columns)

print("Start parameters")
print(yaml.dump(vars(args)))
print("End parameters")

edge_classification = args.edge_classification
edges_file = args.edges_file
nodes_file = args.nodes_file
source_col_label = args.source_col_label
target_col_label = args.target_col_label
train_test_mask_col_label = args.train_test_mask_col_label
entity_id_col_label = args.entity_id_col_label 
node_id_col_name = args.node_id_col_name
features_files = args.features_files
blacklist_file = args.blacklist_file
input_label_col = args.input_label_col
output = args.output
log = args.log
log_freq = args.log_freq
class_weight = args.class_weight
categorical_feature_columns = args.categorical_feature_columns
ohe_categorical_features = args.ohe_categorical_features
numeric_feature_columns = args.numeric_feature_columns
std_feature_columns = args.std_feature_columns
powerset_features = args.powerset_features
individual_features = args.individual_features
ignore_missing_features = args.ignore_missing_features
directed = args.directed
method_name = args.method_name
method = methods[method_name] 
test_size = args.test_size
train_test_seed = args.train_test_seed
save_anomaly_scores = args.save_anomaly_scores 
path_to_save_model = args.path_to_save_model
path_to_save_test_idx = args.path_to_save_test_idx
perturb_seed = args.perturb_seed
#num_perturb_iterations = args.num_perturb_iterations
perturb_count=args.perturb_count
perturb_strategy_name = args.perturb_strategy_name
if perturb_strategy_name in feature_perturb_strategies  and ((args.perturb_feature is None and args.perturb_features is None) or args.perturb_p2n is None or args.perturb_ascending is None):
    raise ValueError("Please pass a feature to sort by for perturbation, ascending/descending, and pos_to_neg")
elif perturb_strategy_name in feature_perturb_strategies  :
    perturb_feature = args.perturb_feature
    perturb_features = args.perturb_features
    if len(perturb_features) > 0 and perturb_feature is not None:
        raise ValueError("You can't have both a perturb feature and a list of perturb features")
    elif perturb_feature is not None:
        perturb_features = [perturb_feature]
    if    len(perturb_features) == 1:
        perturb_features = perturb_features[0]

    perturb_ascending = args.perturb_ascending
    perturb_pos_to_neg = args.perturb_p2n
    perturb_strategy = partial(perturb_strategies[perturb_strategy_name], feature=perturb_features, ascending=bool(perturb_ascending), pos_to_neg=bool(perturb_pos_to_neg))
    perturb_error_prob = args.perturb_error_prob
else:
    perturb_strategy = perturb_strategies[perturb_strategy_name] if perturb_strategy_name is not None else None
    
active_learning = args.active_learning
if active_learning:
    active_learning_initial_label_name = args.active_learning_initial_label_name
    active_learning_initial_label_strategy = active_learning_initial_labeling_strategies[active_learning_initial_label_name]
    active_learning_early_stopping_criteria = args.active_learning_early_stopping_criteria
    active_learning_initial_label_kwargs = args.active_learning_initial_label_kwargs
    active_learning_score_feature = args.active_learning_score_feature
    active_learning_cycles = args.active_learning_cycles
    active_learning_batch_size = args.active_learning_batch_size
    active_learning_threshold = args.active_learning_threshold
    active_learning_repeat_samples = args.active_learning_repeat_samples
    active_learning_ulscores_location = args.active_learning_ulscores_location 
    active_learning_partial_fit = args.active_learning_partial_fit
    active_learning_fit_us = args.active_learning_fit_us
    active_learning_cost_feature = args.active_learning_cost_feature  
    active_learning_cost_func_type = args.active_learning_cost_func_type
    active_learning_cost_func = active_learning_cost_func_types[active_learning_cost_func_type]
    active_learning_sampling_strategy = active_learning_sampling_strategies[args.active_learning_sampling_strategy]
    active_learning_sampling_strategy_kwargs = args.active_learning_sampling_strategy_kwargs
    active_learning_clustering = clustering[args.active_learning_clustering]
    active_learning_clustering_kwargs = args.active_learning_clustering_kwargs
    active_learning_interm_function = active_learning_interm_functions[args.active_learning_interm_function]
    active_learning_interm_function_kwargs = args.active_learning_interm_function_kwargs
    active_learning_cc_aggregate_function = active_learning_cc_aggregate_functions[args.active_learning_cc_aggregate_function]
    active_learning_cc_aggregate_function_kwargs = args.active_learning_cc_aggregate_function_kwargs 
    active_learning_oracle_strategy = active_learning_oracle_strategies[args.active_learning_oracle_strategy]
    active_learning_oracle_error_prob_map = args.active_learning_oracle_error_prob_map
    active_learning_oracle_error_prob_feature = args.active_learning_oracle_error_prob_feature
    active_learning_oracle_error_prob_alpha = args.active_learning_oracle_error_prob_alpha
    active_learning_oracle_error_prob_depth = args.active_learning_oracle_error_prob_depth
    if active_learning_oracle_error_prob_map is not None:
        active_learning_oracle_error_prob_map = process_mapping(active_learning_oracle_error_prob_map)
    active_learning_oracle_error_prob = args.active_learning_oracle_error_prob
    active_learning_oracle_error_prob_func = args.active_learning_oracle_error_prob_func
    active_learning_oracle_error_prob_func_constant = args.active_learning_oracle_error_prob_func_constant
    active_learning_oracle_error_prob_func_scaler = args.active_learning_oracle_error_prob_func_scaler
    active_learning_oracle_error_prob_func_max = args.active_learning_oracle_error_prob_func_max 
    active_learning_oracle_error_prob_func_min = args.active_learning_oracle_error_prob_func_min 
    active_learning_oracle_error_prob_func_count_conditional = args.active_learning_oracle_error_prob_func_count_conditional
    if active_learning_oracle_error_prob_func_count_conditional is not None:
        active_learning_oracle_error_prob_func_count_conditional_f = active_learning_oracle_error_prob_func_count_conditionals[active_learning_oracle_error_prob_func_count_conditional]
    active_learning_oracle_error_prob_func_count_conditional_column=args.active_learning_oracle_error_prob_func_count_conditional_column
    active_learning_oracle_error_prob_func_count_conditional_degree_limit = args.active_learning_oracle_error_prob_func_count_conditional_degree_limit

if method_name in gnn_methods:
    gnn=True
else:
    gnn=False


assert (individual_features and powerset_features) == False, "You can't do individual features and powerset"
assert len(set(numeric_feature_columns).intersection(set(std_feature_columns))) == 0, "A feature must either be an std feature or a numeric feature, not both"
assert len(set(numeric_feature_columns).intersection(set(categorical_feature_columns))) == 0, "A feature must either be an categorical feature or a numeric feature, not both"
assert len(set(std_feature_columns).intersection(set(categorical_feature_columns))) == 0, "A feature must either be an categorical feature or a std feature, not both"

relationships = pd.read_csv(edges_file)
if edge_classification:
    if nodes_file is None:
        raise ValueError("If doing edge classification, you must pass the file of the node csv")
    nodes = pd.read_csv(nodes_file)
# filter out non panama papers
"""
# Data preperation
Read the centralities table
"""
feature_tables = []
for file in features_files:
    feature_tables.append(pd.read_csv(file))
data_df = pd.concat([table.set_index(entity_id_col_label) for table in feature_tables], axis=1).reset_index()
if not all([feature_tables[0].shape[0] == table.shape[0] for table in feature_tables]):
    print("There is a mismatch in feature table sizes. Filling missing values with 0")
    data_df = data_df.fillna(0)
if ignore_missing_features:
    numeric_feature_columns = [col for col in numeric_feature_columns if col in data_df.columns]
    std_feature_columns = [col for col in std_feature_columns if col in data_df.columns]
    categorical_feature_columns = [col for col in categorical_feature_columns if col in data_df.columns]
# if no columns are passed assume all columns are numerical features
if (numeric_feature_columns is None or len(numeric_feature_columns) == 0) and (categorical_feature_columns is None or len(categorical_feature_columns) == 0) and (std_feature_columns is None or len(std_feature_columns) == 0):
    numeric_feature_columns  = [col for col in data_df.columns if col != entity_id_col_label]

ohe_feature_columns = []
if ohe_categorical_features:
    if categorical_feature_columns is not None:
        data_df, ohe_feature_columns = change_to_ohe(data_df, categorical_feature_columns)
    categorical_feature_columns = []
# Add anomaly labels
if blacklist_file is not None and input_label_col is not None:
    raise ValueError("Either pass a blacklist file or a column with the labels, not both")
if blacklist_file is not None:
    LABEL_COL='label'
    blacklist_csv = pd.read_csv(blacklist_file)
    blacklist_nodes_set = set(blacklist_csv[entity_id_col_label].to_numpy().tolist())
    data_df[LABEL_COL] = data_df[entity_id_col_label].apply(lambda x: x in blacklist_nodes_set).astype(int)
elif input_label_col is not None:
    LABEL_COL=input_label_col
value_counts = data_df[LABEL_COL].value_counts()
print("Distribution of anomalies:")
print(f"Non-anomaly (0): {value_counts[0]:,d} ({value_counts[0]/len(data_df):.3%})")
print(f"Anomaly (1):     {value_counts[1]:,d} ({value_counts[1]/len(data_df):.3%})")

# FILL NA TODO CHANGE
na_cols= data_df.isna().any()
if na_cols[na_cols==True].shape[0] > 0:
    print("columns", na_cols[na_cols==True],"contain NA. Filing with 0")
    data_df = data_df.fillna(0)

# Re-number nodes
data_df_Inum_id = data_df.sort_values(by=[entity_id_col_label]).reset_index(drop=True)
num_id = data_df_Inum_id.index.tolist()
if not edge_classification:
    node_id_to_num_id_map = data_df_Inum_id[entity_id_col_label].reset_index().set_index(entity_id_col_label).to_dict()['index']
else:
    node_id_to_num_id_map = nodes[node_id_col_name].reset_index().set_index(node_id_col_name).to_dict()['index']
relationships[source_col_label] = relationships[source_col_label].map(node_id_to_num_id_map)
relationships[target_col_label] = relationships[target_col_label].map(node_id_to_num_id_map)

##### Cluster
cluster_membership_Inum_id = active_learning_clustering(relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, data_df_Inum_id=data_df_Inum_id, directed=directed, **active_learning_clustering_kwargs )
active_learning_sampling_strategy_kwargs['cluster_membership_Inum_id'] = cluster_membership_Inum_id
#####

first_iteration = True
all_features = numeric_feature_columns+std_feature_columns+categorical_feature_columns+[cols for _, cols in  ohe_feature_columns]
if powerset_features:
    feature_sets = powerset(all_features)
elif individual_features:
    feature_sets = [[feature] for feature in all_features]
else:
    feature_sets = [all_features] 
for sub_features in feature_sets:
    if len(sub_features) < 1:
        continue
    if len(sub_features)>1 and 'ranking' in method_name:
        continue
    std_cols = [i for i, col in enumerate(sub_features) if col in std_feature_columns]
    std_cols_names = [col for _, col in enumerate(sub_features) if col in std_feature_columns]
    cat_cols = [i for i, col in enumerate(sub_features) if col in categorical_feature_columns]
    cat_cols_names = [col for _, col in enumerate(sub_features) if col in categorical_feature_columns]
    sub_features = flatten(sub_features)
    print(f"{method_name}, {sub_features}, std cols: {std_cols}, cat cols: {cat_cols}")
    stats = []
    labels_df_Inum_id = turn_to_ndarray(data_df_Inum_id[LABEL_COL])
    if len(cat_cols)>0:
        print("Warning: GNN does not process categorical features. Ignoring categorical features ...")
    # Making GNN graph object
    gnn_features = [f for f in sub_features if f not in cat_cols_names]
    gnn_features_df_Inum_id = data_df_Inum_id[gnn_features].copy()
    if len(std_cols_names) > 0:
        gnn_features_df_Inum_id[std_cols_names] = StandardScaler().fit_transform(gnn_features_df_Inum_id[std_cols_names])
    pyg_graph = Data(edge_index=torch.tensor(relationships[[source_col_label,target_col_label]].to_numpy().T), x=torch.tensor(gnn_features_df_Inum_id[gnn_features].to_numpy(), dtype=torch.float), y=torch.tensor(labels_df_Inum_id))
    if not directed:
        pyg_graph.edge_index = to_undirected(pyg_graph.edge_index)
    train_test_random_state = np.random.RandomState(train_test_seed)
    ml_method_random_state = np.random.RandomState(train_test_seed)
    if active_learning and active_learning_ulscores_location  is not None:            
        if edge_classification:
            raise ValueError("Active learning costs are not implemented for edge classification")
        ulscores_files = os.listdir(active_learning_ulscores_location) 
        ulscores_file = ulscores_files[train_test_seed%len(ulscores_files)]
        ulscores = pd.read_csv(os.path.join(active_learning_ulscores_location, ulscores_file))
        data_df_Inum_id = data_df_Inum_id.drop(columns=[active_learning_score_feature]).merge(ulscores, on=entity_id_col_label)
    perturb_random_state = np.random.RandomState(perturb_seed)
    if train_test_mask_col_label is None:
        X_train_num_id_Itrain_id, X_test_num_id_Itest_id, y_train_Itrain_id, y_test_Itest_id = train_test_split(num_id, labels_df_Inum_id, test_size=test_size, stratify=labels_df_Inum_id, random_state=train_test_random_state)
    else:
        X_train_num_id_Itrain_id = data_df_Inum_id[data_df_Inum_id[train_test_mask_col_label] != 2].index.tolist()
        X_test_num_id_Itest_id = data_df_Inum_id[data_df_Inum_id[train_test_mask_col_label] == 2].index.tolist()
        # ORDERED ACCORDING TO X_TRAIN_IDX
        y_train_Itrain_id = labels_df_Inum_id[X_train_num_id_Itrain_id]
        y_test_Itest_id = labels_df_Inum_id[X_test_num_id_Itest_id]
    if path_to_save_test_idx is not None:
        np.save(path_to_save_test_idx, X_test_num_id_Itest_id)
    aggregated_labeling_cost = 0
    if not gnn:
        X_train_full_Itrain_id, X_test_full_Itest_id, y_train_Itrain_id, y_test_Itest_id = data_df_Inum_id.loc[X_train_num_id_Itrain_id], data_df_Inum_id.loc[X_test_num_id_Itest_id], labels_df_Inum_id[X_train_num_id_Itrain_id], labels_df_Inum_id[X_test_num_id_Itest_id]
    ## Perturb
    if perturb_strategy is not None:
        perturbed_y_train = perturb_strategy(X_train_Itrain_id=X_train_full_Itrain_id, y_train_Itrain_id=y_train_Itrain_id, perturb_count=perturb_count, random_state=perturb_random_state, perturb_error_prob=perturb_error_prob)
    else:
        perturbed_y_train = y_train_Itrain_id.copy()
    if active_learning:
        if active_learning_oracle_error_prob_func_count_conditional  is not None:
            active_learning_oracle_error_prob_func_count_conditional_f = partial(active_learning_oracle_error_prob_func_count_conditional_f, node_id_to_value={node_id: value for node_id, value in zip(data_df_Inum_id[entity_id_col_label], data_df_Inum_id[active_learning_oracle_error_prob_func_count_conditional_column])}, value=active_learning_oracle_error_prob_func_count_conditional_degree_limit) 
        else:
            active_learning_oracle_error_prob_func_count_conditional_f = None
        # Initial data labeling
        y_train_revealed_Itrain_id = active_learning_initial_label_strategy(y_train_Itrain_id, data_df_Inum_id=X_train_full_Itrain_id, score_feature=active_learning_score_feature, active_learning_threshold=active_learning_threshold, random_state=train_test_random_state, **active_learning_initial_label_kwargs)
        # sampling strategy
        qs_random_state = np.random.RandomState()
        qs_random_state.set_state(train_test_random_state.get_state())
        qs = active_learning_sampling_strategy(random_state=qs_random_state)
        # training 
        #clf = SklearnClassifier(RandomForestClassifier(), classes=np.unique(labels_df_Inum_id))
        co_clf = SklearnClassifier(method(None, None, None, None, std_cols, cat_cols, random_state=ml_method_random_state, class_weight=class_weight, return_model_only=True), classes=np.unique(labels_df_Inum_id))
        cc_clf = None
        X_train_Itrain_id = turn_to_ndarray(X_train_full_Itrain_id[sub_features])
        X_test = turn_to_ndarray(X_test_full_Itest_id[sub_features])
        X_train_cc = None
        # candidates_train_id_set_INONE is node locations in the X_train_full_Itrain_id array NOT their node_id or even their renamed node_id (i.e. index)
        # TODO: make it a strategy later
        candidates_train_id_set_INON = set(np.argwhere(np.isnan(y_train_revealed_Itrain_id)).flatten().tolist())
        def reached_total_cycles(t, candidates_train_id_set_INON):
            return t >= active_learning_cycles or len(candidates_train_id_set_INON) == 0
        def candidates_is_empty(t, candidates_train_id_set_INON):
            return len(candidates_train_id_set_INON) == 0
        if active_learning_cycles == -1:
            termination_condition=candidates_is_empty
        else:
            termination_condition = reached_total_cycles
        t = 0
        cu_oracle_total_errors, cu_oracle_zero_to_one_errors, cu_oracle_one_to_zero_errors, cu_oracle_zero_queries, cu_oracle_one_queries = 0, 0, 0, 0, 0
        while not termination_condition(t, candidates_train_id_set_INON):
            cycle_log = {}
            s = time()
            candidate_train_id_list_Icand_id = list(candidates_train_id_set_INON)
            if active_learning_cost_feature is not None:
                cost = X_train_full_Itrain_id[active_learning_cost_feature]
                vec_func = np.vectorize(active_learning_cost_func)
                applied_cost = vec_func(cost)
            else:
                cost = None
                applied_cost = None
            query_train_id_Iquery_id = qs.query(X=X_train_Itrain_id, y=y_train_revealed_Itrain_id, clf=co_clf, batch_size=active_learning_batch_size, candidate_train_id_list_Icand_id=candidate_train_id_list_Icand_id, fit_clf=active_learning_fit_us, utility_weight=applied_cost, data_df_Inum_id=data_df_Inum_id, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, X_train_num_id_Itrain_id=X_train_num_id_Itrain_id, labels_df_full=labels_df_Inum_id, node_id_to_num_id_map=node_id_to_num_id_map, methods=methods, directed=directed, vectorization_functions=active_learning_cost_func_types,active_learning_cost_feature=active_learning_cost_feature, cc_clf=cc_clf, X_cc_train=X_train_cc, num_classes=np.unique(labels_df_Inum_id).shape[0],  **(active_learning_sampling_strategy_kwargs | {'cycle_log':cycle_log}))
            if active_learning_cost_feature is not None:
                labeling_cost = X_train_full_Itrain_id.iloc[query_train_id_Iquery_id][active_learning_cost_feature].sum()
                aggregated_labeling_cost += labeling_cost
            else:
                labeling_cost = None

            y_changed_Iquery_id, oracle_zero_queries, oracle_one_queries, oracle_zero_to_one_errors, oracle_one_to_zero_errors, oracle_total_errors, queried_node_ids, queried_node_probs, selected_node_idx = active_learning_oracle_strategy(y_train_Itrain_id, query_train_id_Iquery_id, active_learning_oracle_error_prob=active_learning_oracle_error_prob, active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_feature=active_learning_oracle_error_prob_feature, full_features=X_train_full_Itrain_id, entity_id_col_label=entity_id_col_label,active_learning_oracle_error_prob_func=active_learning_oracle_error_prob_func, active_learning_oracle_error_prob_func_constant=active_learning_oracle_error_prob_func_constant, active_learning_oracle_error_prob_func_scaler=active_learning_oracle_error_prob_func_scaler, active_learning_oracle_error_prob_func_max =active_learning_oracle_error_prob_func_max, active_learning_oracle_error_prob_func_min =active_learning_oracle_error_prob_func_min, active_learning_oracle_error_prob_alpha=active_learning_oracle_error_prob_alpha, active_learning_oracle_error_prob_depth=active_learning_oracle_error_prob_depth, source_col_label=source_col_label, target_col_label=target_col_label, relationships=relationships, node_id_to_num_id_map=node_id_to_num_id_map, active_learning_oracle_error_prob_func_count_conditional=active_learning_oracle_error_prob_func_count_conditional_f)
            y_train_revealed_Itrain_id[query_train_id_Iquery_id] = y_changed_Iquery_id
            cu_oracle_total_errors+=oracle_total_errors
            cu_oracle_zero_to_one_errors+=oracle_zero_to_one_errors
            cu_oracle_one_to_zero_errors+=oracle_one_to_zero_errors
            cu_oracle_zero_queries += oracle_zero_queries
            cu_oracle_one_queries += oracle_one_queries
            if not active_learning_repeat_samples:
                candidates_train_id_set_INON -= set(query_train_id_Iquery_id)
            # Train CO
            if active_learning_partial_fit :
                co_clf.partial_fit(X_train_Itrain_id, y_train_revealed_Itrain_id)
            else:
                co_clf.fit(X_train_Itrain_id, y_train_revealed_Itrain_id)
            # Find interm labels
            y_interm_Inum_id =  active_learning_interm_function(data_df_Inum_id, co_clf, y_train_revealed_Itrain_id, X_train_num_id_Itrain_id, sub_features=sub_features,labels_df_Inum_id=labels_df_Inum_id,  **(active_learning_interm_function_kwargs | {'cycle_log':cycle_log}))
            # Aggregate data using interm labels
            data_df_agg_I, agg_features_names = active_learning_cc_aggregate_function(relationships, source_col_label, target_col_label, directed=directed, data_df_I=data_df_Inum_id, y_interm_Inum_id=y_interm_Inum_id, num_classes = np.unique(labels_df_Inum_id).shape[0], **(active_learning_cc_aggregate_function_kwargs | {'cycle_log':cycle_log}))
            sub_features_cc = sub_features+agg_features_names

            std_cols_cc = [i for i, col in enumerate(sub_features_cc) if col in std_feature_columns or col in agg_features_names]
            std_cols_names_cc = [col for _, col in enumerate(sub_features_cc) if col in std_feature_columns or col in agg_features_names]
            cat_cols_cc = [i for i, col in enumerate(sub_features_cc) if col in categorical_feature_columns]
            cat_cols_names_cc = [col for _, col in enumerate(sub_features_cc) if col in categorical_feature_columns]
            # Fit CC
            X_train_cc = turn_to_ndarray(data_df_agg_I.loc[X_train_num_id_Itrain_id, sub_features_cc])
            X_test_cc = turn_to_ndarray(data_df_agg_I.loc[X_test_num_id_Itest_id, sub_features_cc])
            if cc_clf is None:
                cc_clf = SklearnClassifier(method(None, None, None, None, std_cols_cc, cat_cols_cc, random_state=ml_method_random_state, class_weight=class_weight, return_model_only=True), classes=np.unique(labels_df_Inum_id))
            cc_clf.fit(X_train_cc, y_train_revealed_Itrain_id)

            if (log is not None and t%log_freq == 0) or len(active_learning_early_stopping_criteria):
                y_prob = y_score = cc_clf.predict_proba(X_test_cc)[:, 1]
                y_pred = cc_clf.predict(X_test_cc)
                interm_stats = evaluate_predictions(y_true=y_test_Itest_id, y_score=y_prob, y_pred=y_pred, y_prob=y_prob)
                interm_stats = {key: float(val) for key, val in interm_stats.items()}
                vars_args = vars(args)
                if 'cluster_membership_Inum_id' in vars_args['active_learning_sampling_strategy_kwargs'].keys():
                    del vars_args['active_learning_sampling_strategy_kwargs']['cluster_membership_Inum_id']
            # log
            if log is not None and t%log_freq == 0:
                e = time()
                log_output = interm_stats | vars_args | cycle_log
                log_output['cycle'] = t
                log_output['labeling_cost'] = labeling_cost
                log_output['aggregated_labeling_cost'] = aggregated_labeling_cost 
                log_output['time_per_cycle'] = e-s
                log_output['oracle_zero_to_one_errors'] = int(oracle_zero_to_one_errors)
                log_output['oracle_one_to_zero_errors'] = int(oracle_one_to_zero_errors)
                log_output['oracle_zero_queries'] = int(oracle_zero_queries)
                log_output['oracle_one_queries'] = int(oracle_one_queries)
                log_output['oracle_total_errors'] = int(oracle_total_errors)
                log_output['cu_oracle_zero_to_one_errors'] = int(cu_oracle_zero_to_one_errors)
                log_output['cu_oracle_one_to_zero_errors'] = int(cu_oracle_one_to_zero_errors)
                log_output['cu_oracle_total_errors'] = int(cu_oracle_total_errors)
                log_output['cu_oracle_zero_queries'] = int(cu_oracle_zero_queries)
                log_output['cu_oracle_one_queries'] = int(cu_oracle_one_queries)
                log_output['queried_node_ids'] = queried_node_ids.to_list()
                log_output['queried_node_probs'] = [float(s) for s in queried_node_probs]
                log_output['selected_node_idx'] = selected_node_idx

                with open(log, 'a') as fout:
                    fout.write(json.dumps(log_output)+'\n')
            if len(active_learning_early_stopping_criteria):
                stat = active_learning_early_stopping_criteria['stat']
                target_value =active_learning_early_stopping_criteria['target_value']
                observed_value = (interm_stats | vars_args)[stat]
                func =active_learning_early_stopping_criteria['func']
                if early_stopping_funcs[func](observed_value, target_value):
                    print(f"Hit early stopping target: stat={stat}, target_value={target_value:.3f}, observed_value={observed_value:.3f}, func={func}")
                    break
            t+=1

        # Train CO
        if active_learning_partial_fit :
            co_clf.partial_fit(X_train_Itrain_id, y_train_revealed_Itrain_id)
        else:
            co_clf.fit(X_train_Itrain_id, y_train_revealed_Itrain_id)
        # Find interm labels
        y_interm_Inum_id =  active_learning_interm_function(data_df_Inum_id, co_clf, y_train_revealed_Itrain_id, X_train_num_id_Itrain_id, sub_features=sub_features,labels_df_Inum_id=labels_df_Inum_id, **active_learning_interm_function_kwargs)
        # Aggregate data using interm labels
        data_df_agg_I, agg_features_names = active_learning_cc_aggregate_function(relationships, source_col_label, target_col_label, directed=directed, data_df_I=data_df_Inum_id, y_interm_Inum_id=y_interm_Inum_id, num_classes = np.unique(labels_df_Inum_id).shape[0],**active_learning_cc_aggregate_function_kwargs)
        sub_features_cc = sub_features+agg_features_names
        std_cols_cc = [i for i, col in enumerate(sub_features_cc) if col in std_feature_columns or col in agg_features_names]
        std_cols_names_cc = [col for _, col in enumerate(sub_features_cc) if col in std_feature_columns or col in agg_features_names]
        cat_cols_cc = [i for i, col in enumerate(sub_features_cc) if col in categorical_feature_columns]
        cat_cols_names_cc = [col for _, col in enumerate(sub_features_cc) if col in categorical_feature_columns]
        X_train_cc = turn_to_ndarray(data_df_agg_I.loc[X_train_num_id_Itrain_id, sub_features_cc])
        X_test_cc = turn_to_ndarray(data_df_agg_I.loc[X_test_num_id_Itest_id, sub_features_cc])
        if cc_clf is None:
            cc_clf = SklearnClassifier(method(None, None, None, None, std_cols_cc, cat_cols_cc, random_state=ml_method_random_state, class_weight=class_weight, return_model_only=True), classes=np.unique(labels_df_Inum_id))
        cc_clf.fit(X_train_cc, y_train_revealed_Itrain_id)
        y_prob = y_score = cc_clf.predict_proba(X_test_cc)[:, 1]
        y_pred = cc_clf.predict(X_test_cc)
        if log is not None:
            interm_stats = evaluate_predictions(y_true=y_test_Itest_id, y_score=y_prob, y_pred=y_pred, y_prob=y_prob)
            interm_stats = {key: float(val) for key, val in interm_stats.items()}
            e = time()
            vars_args = vars(args)
            if 'cluster_membership_Inum_id' in vars_args['active_learning_sampling_strategy_kwargs'].keys():
                del vars_args['active_learning_sampling_strategy_kwargs']['cluster_membership_Inum_id']
            log_output = interm_stats | vars_args
            log_output['cycle'] = t
            with open(log, 'a') as fout:
                fout.write(json.dumps(log_output)+'\n')
        if path_to_save_model is not None:
            with open(path_to_save_model, 'wb') as fout:
                pickle.dump(cc_clf.estimator_, fout)
    else:
        if gnn:
            detector = method(gpu=0, verbose=0)
            detector.fit(pyg_graph)
            pred, score, prob = detector.predict(
                    pyg_graph,
                    return_pred=True,
                    return_prob=True,
                    return_score=True)

            y_true = y_test_Itest_id
            y_score = score[X_test_num_id_Itest_id]
            y_pred = pred[X_test_num_id_Itest_id]
            y_prob = prob[X_test_num_id_Itest_id]
            if first_iteration:
                first_iteration = False
                if save_anomaly_scores is not None:
                    id_to_vertex_map = {v: k for k, v in node_id_to_num_id_map.items()}
                    anomaly_score_df = pd.DataFrame([(id_to_vertex_map[i], a_score.item()) for i, a_score in enumerate(score)], columns=[entity_id_col_label, 'anomaly_scores'])
                    anomaly_score_df.to_csv(save_anomaly_scores, index=False)
                    
        else:
            y_prob, y_pred = method(X_train_full_Itrain_id[sub_features], X_test_full_Itest_id[sub_features], perturbed_y_train, y_test_Itest_id, std_cols, cat_cols, random_state=ml_method_random_state, class_weight = class_weight )
        if log is not None:
            interm_stats = evaluate_predictions(y_true=y_test_Itest_id, y_score=y_prob, y_pred=y_pred, y_prob=y_prob)
            interm_stats = {key: float(val) for key, val in interm_stats.items()}
            e = time()
            vars_args = vars(args)
            if 'cluster_membership_Inum_id' in vars_args['active_learning_sampling_strategy_kwargs'].keys():
                del vars_args['active_learning_sampling_strategy_kwargs']['cluster_membership_Inum_id']
            log_output = interm_stats | vars_args
            with open(log, 'a') as fout:
                fout.write(json.dumps(log_output)+'\n')
    """
    Evaluation: this function will determine how close anomalies are to the top of the ranking.
    A score of 1 means your model puts all the anomalies at the top.
    """
    #stats_summary = {
    #    key: {
    #        'mean': float(np.mean([d[key] for d in stats])),
    #        'std': float(np.std([d[key] for d in stats])),
    #        'values': [float(d[key]) for d in stats]
    #    }
    #    for key in stats[0].keys()
    #}
    #print(f"{method_name}: AUCROC={stats_summary['aucroc']['mean']:.4f} Precision={stats_summary['anom_precision']['mean']:.4f} Recall={stats_summary['anom_recall']['mean']:.4f}")
    #with open(output, 'a') as fout:
    #    fout.write(json.dumps({
    #        'stats':stats_summary 
    #        } | vars(args) | {'aggregated_labeling_cost': aggregated_labeling_cost}) + '\n')

