# %%
import pandas as pd
import numpy as np
import networkx as nx
import scipy as sc
import time
import json


from utils import read_offshore, evaluate_predictions, powerset, generate_blacklist_from_config, change_to_ohe, SOURCES_PREFIX

from sklearn.svm import OneClassSVM, SVC
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import argparse

parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--centralities_file', help='File containig the centralities of the nodes', required=True)
parser.add_argument('--blacklist_config', help='config for blacklist', required=True)
parser.add_argument('--output_file', help='results output json', required=True)
args = parser.parse_args()

centralities_file = args.centralities_file
blacklist_config = args.blacklist_config
output_file = args.output_file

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
node_tables, _ = read_offshore('.cache', 
drop_duplicates=True, 
duplicate_removal_key=['node_id_start', 'node_id_end'],
fill_na_sourceID=False, 
sub_same_as=False)
# Add node type as an attribute
node_df = pd.concat([df for df in node_tables.values()], axis=0, ignore_index=True).drop_duplicates()
old_size = data_df.shape
data_df = data_df.merge(node_df[['node_id', 'node_type']].rename(columns={'node_id':'vertex'}), on='vertex', how='left')
assert(old_size[0] == data_df.shape[0])
# Add the columns 'node_type_features' instead of 'node_type', which are one-hot-encodings of 'node_type' values
data_df, node_type_features = change_to_ohe(data_df, 'node_type')
"""
## Read the blacklist table
"""
blacklist = generate_blacklist_from_config(blacklist_config, node_tables, format='json')
blacklist_nodes_set = set(blacklist['node_id'].to_numpy().tolist())

"""
Add a column to the data table that will contain, for each vertex
whether its an anomaly (blacklisted) or not. 0=not anomaly, 1=anomaly
"""
data_df['label'] = data_df['vertex'].apply(lambda x: x in blacklist_nodes_set).astype(int)
value_counts = data_df['label'].value_counts()
print(value_counts)
print("Distribution of anomalies:")
print(f"Non-anomaly (0): {value_counts[0]:,d} ({value_counts[0]/len(data_df):.1%})")
print(f"Anomaly (1):     {value_counts[1]:,d} ({value_counts[1]/len(data_df):.1%})")

"""
# Anomaly detection 
"""

"""
We will select the columns in the data table that we want to use in choosing 
the anomaly
"""
#features = ['degree_centrality']
"""
This commented line chooses all the centralities
features = [col for col in centrality_df.columns if col!= 'vertex']
"""
"""
## 
Each one of these functions will produce an "anomaly ranking" for a set of vertices.
A function takes the features (e.g. centralities) (X) and labels (y) of two sets of vertices,
a train set and a test set. A function will "learn" from the train set how to rank nodes, then
it will use that knowledge to give a ranking to the test set.
Inputs: 
* X_train: features (e.g. centralities) of train set
* y_train: labels (anomaly or not) of train set
* X_test: features (e.g. centralities) of test set
* y_test: labels (anomaly or not) of test set
Output:
An array of values, one for each vertex in the test set. The higher the value of element i in
the returned vector, the more likely that the ith node is an anomaly

"""

"""
## Ranking based method
These methods will take the ranking on a single feature (centrality), and based on that
will determine anomalies -- the most basic method
"""

"""
This will make higher scores more likely to be anomlaies
"""
def direct_softmax(X_train, X_test, y_train, y_test, std_cols):
    if X_test.ndim > 1 & X_test.shape[1] != 1:
        raise ValueError(f"Direct softmax scoring expects a single score per sample. Given test samples have {X_test.shape[1]} features")
    y_prob = sc.special.softmax(X_test[X_test.columns[0]])
    y_pred = X_test[X_test.columns[0]]>0.5
    return y_prob, y_pred
"""
This will make lower scores more likely to be anomlaies
"""
def direct_softmax_inv(X_train, X_test, y_train, y_test, std_cols):
    if X_test.ndim > 1 & X_test.shape[1] != 1:
        raise ValueError(f"Direct softmax scoring expects a single score per sample. Given test samples have {X_test.shape[1]} features")
    y_prob = 1 - sc.special.softmax(X_test[X_test.columns[0]])
    y_pred = X_test[X_test.columns[0]]>0.5
    return y_prob, y_pred
"""
## Machine learning methods
These are machine learning methods. We train a model using the training data
and then ask it to classify the test data
"""

"""
RandomForest
"""
def RF(X_train, X_test, y_train, y_test, std_cols):
    model = RandomForestClassifier()
    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
RandomForest std
"""
def RF_std(X_train, X_test, y_train, y_test, std_columns):
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
)
    pipe = Pipeline([
        ('preprocessor', column_transformer),
        ('classifier', RandomForestClassifier())
    ])

    """
    # Fit the pipeline to your data
    """
    pipe.fit(X_train, np.ravel(y_train))
    y_pred = pipe.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = pipe.predict_proba(X_test)[:,1]
    return y_prob, y_pred

def isolation_forest_method(X_train, X_test, y_train, y_test, std_cols):
    """
    Train an Isolation Forest model on the training data and use it for anomaly detection
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train) 
    X_test_scaled = scaler.transform(X_test) 

    contamination = float(y_train.mean().iloc[0]) # Proportion of anomalies in the training data

    model = IsolationForest(contamination=contamination)
    model.fit(np.concatenate([X_train_scaled, X_test_scaled],axis = 0))

    y_scores = model.decision_function(X_test_scaled)
    y_pred = model.predict(X_test_scaled)
    y_pred = np.where(y_pred == -1, 1, 0)

    return y_scores, y_pred

"""
O-SVM
"""
def OSVM(X_train, X_test, y_train, y_test, std_cols):
    model = OneClassSVM()
    model = model.fit(np.concatenate([X_train, X_test], axis=0))
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.score_samples(X_test)
    return y_prob, y_pred
"""
O-SVM_std
"""
def OSVM_std(X_train, X_test, y_train, y_test, std_columns):
    """
    # Create a pipeline
    """
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
)
    pipe = Pipeline([
        ('preprocessor', column_transformer),
        ('scaler', StandardScaler()),
        ('classifier', OneClassSVM())
    ])

    """
    # Fit the pipeline to your data
    """
    pipe.fit(np.concatenate([X_train, X_test], axis=0))
    y_pred = pipe.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = pipe.score_samples(X_test)
    return y_prob, y_pred
"""
SVM
"""
def SVM(X_train, X_test, y_train, y_test, std_cols):
    model = SVC(probability=True)
    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
SVM_std
"""
def SVM_std(X_train, X_test, y_train, y_test, std_columns):
    """
    # Create a pipeline
    """
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', SVC(probability=True))
    ])

    """
    # Fit the pipeline to your data
    """
    pipe.fit(X_train, np.ravel(y_train))
    y_pred = pipe.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = pipe.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
Logistic regression
"""
def LR(X_train, X_test, y_train, y_test, std_cols):
    model = LogisticRegression()
    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
Logistic regression, but first the features are standardized
"""
def LR_std(X_train, X_test, y_train, y_test, std_columns):
    """
    # Create a pipeline
    """
    column_transformer = ColumnTransformer(
        [('scale', StandardScaler(), std_columns)],
        remainder='passthrough'
)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression())
    ])

    """
    # Fit the pipeline to your data
    """
    pipe.fit(X_train, np.ravel(y_train))
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:,1]
    return np.ravel(y_prob), y_pred
features = ['eigenvector_centrality', 'pagerank', 'degree_centrality', 'betweenness_centrality']
"""
The portion of data we will use a test set
"""
test_size = 0.1
"""
Number of times we will execute the pipeline
"""
num_iterations = 5
"""
Seed for the RNG
"""
seed=47
"""
this is the column that contains tha label (anomaly or not) of each vertex 
"""
labels = ['label'] 

best_aucroc = -np.inf
best_top_k = None  
best_method = None  
best_features = None 

if len(sys.argv) < 3:
    print("Pass the output file path as the last parameter")
output_file = sys.argv[2]
for method_name, method in [
        #('ranking', direct_softmax),
        #('reverse_ranking', direct_softmax_inv),
        #('LR', LR),
        #('LR_std', LR_std),
        #('SVM', SVM),
        #('SVM_std', SVM_std),
        ('RF', RF),
        #('RF_std', RF_std),
        #('IsolationForest', isolation_forest_method),
        #('OSVM', OSVM),
        #('OSVM_std', OSVM_std),
        ]:
    for sub_features in powerset(features):
        std_cols = list(range(len(sub_features)))
        sub_features = sub_features + node_type_features
        if len(sub_features) < 1:
            continue
        if len(sub_features)>1 and 'ranking' in method_name:
            continue
        print(f"{method_name}, {sub_features}, std cols: [{std_cols}]")
        stats = []
        """
        ## Data preperation
        We slice the data table into a table containing the features of nodes, 
        and one containing the label of each node
        """
        feature_df = data_df[['vertex'] + list(sub_features)]
        labels_df = data_df[labels]

        random_state = np.random.RandomState(seed)

        K = 100  # Change this to adjust the range you're evaluating

        success_count = 0  # To count successful iterations where an anomaly is in the top K
        precision_list = []  # To store precision at K for each iteration
        recall_list = []  # To store recall at K for each iteration
        aucroc_list = []

        for i in range(num_iterations):
            """
            Split the data into train and test. Data is balanced -- the same proportion of anomalies
            is in the train and test sets
            """
            X_train, X_test, y_train, y_test = train_test_split(feature_df, labels_df, test_size=test_size, stratify=labels_df, random_state=random_state)
            """
            Put one of the functions defined abover here 
            This function must take the train and test data and return a score for each vertex in the 
            test set in [0,1]. The higher the score of a node the more likely it is to be an anomaly
            """
            y_prob, y_pred = method(
                X_train.drop(columns=['vertex']),
                X_test.drop(columns=['vertex']),
                y_train,
                y_test
            )
            """
            Evaluation: this function will determine how close anomalies are to the top of the ranking.
            A score of 1 means your model puts all the anomalies at the top.
            """
            #aucroc = roc_auc_score(y_true=y_test, y_score=X_test_score)
            #for k in np.arange(1000, int(y_test.shape[0]/10),1000) :
            #    recall_at_k = eval_recall_at_k(label=y_test, score=X_test_score, k=k)
            #    print(f"Recall at {k}: {recall_at_k.item()}")
            eval_stats = evaluate_predictions(y_true=y_test, y_score=y_prob, y_pred=y_pred, y_prob=y_prob)
            stats.append(eval_stats)
            aucroc = eval_stats['aucroc']
            aucroc_list.append(aucroc)

            # Extract top K nodes for the test set
            X_test = X_test.copy() 
            X_test['score'] = y_prob 
            X_test['label'] = y_test.values
            top_k = X_test.sort_values(by='score', ascending=False).head(K)

            if top_k['label'].sum() > 0:
                success_count += 1

            # Calculate Precision@K and Recall@K
            precision_at_k = top_k['label'].sum() / K
            recall_at_k = top_k['label'].sum() / y_test.values.sum() 
            precision_list.append(precision_at_k)
            recall_list.append(recall_at_k)

            print(f"Iteration {i + 1}:")
            print(f"Precision@{K}: {precision_at_k:.3f}")
            print(f"Recall@{K}: {recall_at_k:.3f}")


        aucroc_array = np.array(aucroc_list)
        valid_aucroc = aucroc_array[~np.isnan(aucroc_array)]

        if len(valid_aucroc) > 0:
            avg_aucroc = np.mean(valid_aucroc)
        else:
            avg_aucroc = np.nan

        if not np.isnan(avg_aucroc) and avg_aucroc > best_aucroc:
            best_aucroc = avg_aucroc
            best_top_k = top_k.copy()
            best_method = method_name
            best_features = sub_features
        
        if best_top_k is not None:
            best_top_k.to_csv('topk.csv', index=False)
            print(f"Saved top K nodes from method '{best_method}' with features {best_features} achieving best AUC ROC: {best_aucroc}")
        else:
            print("No top K nodes to save.")

        success_rate = success_count / num_iterations  # Success Rate: % of iterations with anomaly in top K
        avg_precision = np.mean(precision_list)  # Average Precision@K across iterations
        avg_recall = np.mean(recall_list)  # Average Recall@K across iterations

        print(f"Success Rate (Anomaly in Top {K}): {success_rate * 100:.2f}%")
        print(f"Average Precision@{K}: {avg_precision:.3f}")
        print(f"Average Recall@{K}: {avg_recall:.3f}")
        
        stats = {key: np.mean([d[key] for d in stats]) for key in stats[0].keys()}
        print(f"{method_name}: {stats['aucroc']}")
        with open(output_file, 'a') as fout:
            fout.write(json.dumps({
                **stats,
                'method': method_name,
                'num_iterations': num_iterations,
                'features': sub_features,
            }) + '\n')

        #for key, value in stats.items():
        #    print(f"{key}: {float(value):.3f}")


# %%
