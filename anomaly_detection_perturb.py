import numpy as np
import pandas as pd
import json
import yaml

from sklearn.model_selection import train_test_split
from ml import LR, LR_std, SVM, SVM_std, RF, RF_std, isolation_forest_method, isolation_forest_method_std, direct_softmax, direct_softmax_inv, OSVM, OSVM_std, lof_std

from utils import evaluate_predictions, powerset, change_to_ohe, flatten, dumb_perturb_flip 

import argparse

methods = {
        'LR': LR,
        'LR_std': LR_std,
        'SVM': SVM,
        'SVM_std': SVM_std,
        'RF': RF,
        'RF_std': RF_std,
        'isolation_forest': isolation_forest_method,
        'isolation_forest_std': isolation_forest_method_std,
        'lof_std': lof_std,
        'ranking': direct_softmax,
        'OSVM': OSVM,
        'OSVM_std': OSVM_std,
        'reverse_ranking': direct_softmax_inv,
        }

LABEL_COL='label'
parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--features_files', nargs='+', help='File containig the centralities of the nodes', required=True)
parser.add_argument('--numeric_feature_columns', required=False, action='append', nargs='*', default=[])
parser.add_argument('--std_feature_columns', required=False, action='append', nargs='*', default=[])
parser.add_argument('--categorical_feature_columns', required=False, action='append', nargs='*', default=[])
parser.add_argument('--node_id_col_label', required=False, default='node_id')
parser.add_argument('--blacklist_file', help='file containing the blacklisted nodes', required=True)
parser.add_argument('--powerset_features', action='store_true')
parser.add_argument('--individual_features', action='store_true')
parser.add_argument('--ignore_missing_features', action='store_true')
parser.add_argument('--undirected', action='store_false', dest='directed',
                   help='If specified, treat the graph as undirected (default: directed)')
parser.add_argument('--output', help='results output json', required=True)
parser.add_argument('--method_name', help='The method used for anomaly detection', choices=methods.keys())
parser.add_argument('--test_size', required=False, default=0.1, type=float)
parser.add_argument('--train_test_seed', required=False, default=47, type=int)
parser.add_argument('--perturb_seed', required=False, default=47, type=int)
parser.add_argument('--num_iterations', required=False, default=5, type=int)
parser.add_argument('--perturb_count', required=True, type=int)

args = parser.parse_args()
args.categorical_feature_columns = flatten(args.categorical_feature_columns)
args.numeric_feature_columns = flatten(args.numeric_feature_columns)
args.std_feature_columns = flatten(args.std_feature_columns)

print("Start parameters")
print(yaml.dump(vars(args)))
print("End parameters")

features_files = args.features_files
node_id_col_label = args.node_id_col_label
blacklist_file = args.blacklist_file
output = args.output
categorical_feature_columns = args.categorical_feature_columns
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
perturb_seed = args.perturb_seed
num_iterations = args.num_iterations
perturb_count=args.perturb_count


train_test_random_state = np.random.RandomState(train_test_seed)
perturb_random_state = np.random.RandomState(perturb_seed)
assert (individual_features and powerset_features) == False, "You can't do individual features and powerset"
assert len(set(numeric_feature_columns).intersection(set(std_feature_columns))) == 0, "A feature must either be an std feature or a numeric feature, not both"
assert len(set(numeric_feature_columns).intersection(set(categorical_feature_columns))) == 0, "A feature must either be an categorical feature or a numeric feature, not both"
assert len(set(std_feature_columns).intersection(set(categorical_feature_columns))) == 0, "A feature must either be an categorical feature or a std feature, not both"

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
if ignore_missing_features:
    numeric_feature_columns = [col for col in numeric_feature_columns if col in data_df.columns]
    std_feature_columns = [col for col in std_feature_columns if col in data_df.columns]
    categorical_feature_columns = [col for col in categorical_feature_columns if col in data_df.columns]
# if no columns are passed assume all columns are numerical features
if (numeric_feature_columns is None or len(numeric_feature_columns) == 0) and (categorical_feature_columns is None or len(categorical_feature_columns) == 0) and (std_feature_columns is None or len(std_feature_columns) == 0):
    numeric_feature_columns  = [col for col in data_df.columns if col != node_id_col_label]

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
data_df[LABEL_COL] = data_df[node_id_col_label].apply(lambda x: x in blacklist_nodes_set).astype(int)
value_counts = data_df[LABEL_COL].value_counts()
print("Distribution of anomalies:")
print(f"Non-anomaly (0): {value_counts[0]:,d} ({value_counts[0]/len(data_df):.3%})")
print(f"Anomaly (1):     {value_counts[1]:,d} ({value_counts[1]/len(data_df):.3%})")

scores = []
all_features = numeric_feature_columns+std_feature_columns+[cols for _, cols in  ohe_feature_columns]
print(all_features)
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
    sub_features = flatten(sub_features)
    print(f"{method_name}, {sub_features}, std cols: {std_cols}")
    #pdb.set_trace()
    stats = []
    """
    ## Data preperation
    We slice the data table into a table containing the features of nodes, 
    and one containing the label of each node
    """
    feature_df = data_df[sub_features] 
    labels_df = data_df[LABEL_COL]

    """
    Split the data into train and test. Data is balanced -- the same proportion of anomalies
    is in the train and test sets
    """
    X_train, X_test, y_train, y_test = train_test_split(feature_df, labels_df, test_size=test_size, stratify=labels_df, random_state=train_test_random_state)
    unique_values, counts = np.unique(y_train, return_counts=True)
    total_length = len(y_train)
    counts_dict = dict(zip(unique_values, counts))

    print("Distribution of anomalies:")
    print(f"Non-anomaly (0): {counts_dict.get(0, 0):,d} ({counts_dict.get(0, 0)/total_length:.3%})")
    print(f"Anomaly (1):     {counts_dict.get(1, 0):,d} ({counts_dict.get(1, 0)/total_length:.3%})")
    """
    Put one of the functions defined abover here 
    This function must take the train and test data and return a score for each vertex in the 
    test set in [0,1]. The higher the score of a node the more likely it is to be an anomaly
    """

    K = 5000  # Change this to adjust the range you're evaluating

    success_count = 0  # To count successful iterations where an anomaly is in the top K
    precision_list = []  # To store precision at K for each iteration
    recall_list = []  # To store recall at K for each iteration

    for i in range(num_iterations):
        ## Perturb
        perturbed_X_train, perturbed_y_train = dumb_perturb_flip(X_train=X_train, y_train=y_train, perturb_count=perturb_count, random_state=perturb_random_state)
        y_prob, y_pred = method(perturbed_X_train, X_test, perturbed_y_train, y_test, std_cols)
        """
        Evaluation: this function will determine how close anomalies are to the top of the ranking.
        A score of 1 means your model puts all the anomalies at the top.
        """
        #aucroc = roc_auc_score(y_true=y_test, y_score=X_test_score)
        #for k in np.arange(1000, int(y_test.shape[0]/10),1000) :
        #    recall_at_k = eval_recall_at_k(label=y_test, score=X_test_score, k=k)
        #    print(f"Recall at {k}: {recall_at_k.item()}")
        stats.append(evaluate_predictions(y_true=y_test, y_score=y_prob, y_pred=y_pred, y_prob=y_prob))

        # Extract top K nodes for the test set
        X_test_top = X_test.copy() 
        X_test_top['score'] = y_prob 
        X_test_top[LABEL_COL] = y_test.values
        top_k = X_test_top.sort_values(by='score', ascending=False).head(K)

        if top_k[LABEL_COL].sum() > 0:
            success_count += 1

        # Calculate Precision@K and Recall@K
        precision_at_k = top_k[LABEL_COL].sum() / K
        recall_at_k = top_k[LABEL_COL].sum() / y_test.values.sum() 
        precision_list.append(precision_at_k)
        recall_list.append(recall_at_k)

        #print(f"Iteration {i + 1}:")
        #print(f"Precision@{K}: {precision_at_k:.3f}")
        #print(f"Recall@{K}: {recall_at_k:.3f}")

    success_rate = success_count / num_iterations  # Success Rate: % of iterations with anomaly in top K
    avg_precision = np.mean(precision_list)  # Average Precision@K across iterations
    avg_recall = np.mean(recall_list)  # Average Recall@K across iterations

    #print(f"Success Rate (Anomaly in Top {K}): {success_rate * 100:.2f}%")
    #print(f"Average Precision@{K}: {avg_precision:.3f}")
    #print(f"Average Recall@{K}: {avg_recall:.3f}")
    
    stats_summary = {
        key: {
            'mean': float(np.mean([d[key] for d in stats])),
            'std': float(np.std([d[key] for d in stats])),
            'values': [float(d[key]) for d in stats]
        }
        for key in stats[0].keys()
    }
    print(f"{method_name}: AUCROC={stats_summary['aucroc']['mean']:.4f} Precision={stats_summary['anom_precision']['mean']:.4f} Recall={stats_summary['anom_recall']['mean']:.4f}")
    with open(output, 'a') as fout:
        fout.write(json.dumps({
            'stats':stats_summary 
        } | vars(args)) + '\n')

