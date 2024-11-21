# %%
import pandas as pd
import numpy as np
import networkx as nx
import scipy as sc
import time


from utils import read_offshore, evaluate_predictions
from blacklist import generate_blacklist_from_opensanctions, apply_blacklist_to_nodes

from sklearn.svm import OneClassSVM, SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def eval_recall_at_k(label, score, k=None):
    import torch
    """
    Recall score for top k instances with the highest outlier scores.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.
    k : int, optional
        The number of instances to evaluate. ``None`` for
        recall. Default: ``None``.

    Returns
    -------
    recall_at_k : float
        Recall for top k instances with the highest outlier scores.
    """
    label = torch.tensor(label.to_numpy())
    score = torch.tensor(score)
    if k is None:
        k = sum(label)
    recall_at_k = sum(label[score.topk(k).indices]) / sum(label)
    return recall_at_k
"""
# Data preperation
Read the centralities table
"""
centrality_df = pd.read_csv('centralities.csv', index_col=0)
"""
The data table is the table that will contain, for each vertex, its
features (centralities) and its label. Right now it contains 
the features only.
"""
data_df = centrality_df.copy()

"""
## Read the blacklist table
"""
blacklist_names, links_used = generate_blacklist_from_opensanctions([('sanctions', '20241121')], use_csv=False, use_txt=True, use_today=False)
nodes, relationships = read_offshore('.cache')
blacklist = apply_blacklist_to_nodes(blacklist_names,list(nodes.values())) 
print(f"Using {blacklist.shape[0]} blacklisted nodes")
#blacklist = pd.read_csv('csv_txt_8sources_blacklist.csv')
#blacklist = pd.read_csv('csv_consol_blacklist.csv')
blacklist_nodes_set = set(blacklist['node_id'].to_numpy().tolist())

"""
Add a column to the data table that will contain, for each vertex
whether its an anomaly (blacklisted) or not. 0=not anomaly, 1=anomaly
"""
data_df['label'] = data_df['vertex'].apply(lambda x: x in blacklist_nodes_set).astype(int)

"""
# Anomaly detection 
"""

"""
We will select the columns in the data table that we want to use in choosing 
the anomaly
"""
features = ['eigenvector_centrality', 'pagerank', 'degree_centrality']
#features = ['degree_centrality']
"""
This commented line chooses all the centralities
features = [col for col in centrality_df.columns if col!= 'vertex']
this is the column that contains tha label (anomaly or not) of each vertex 
"""
labels = ['label'] 

"""
## Data preperation
We slice the data table into a table containing the features of nodes, 
and one containing the label of each node
"""
feature_df = data_df[features] 
labels_df = data_df[labels]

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
def direct_softmax(X_train, X_test, y_train, y_test):
    if X_test.ndim > 1 & X_test.shape[1] != 1:
        raise ValueError(f"Direct softmax scoring expects a single score per sample. Given test samples have {X_test.shape[1]} features")
    y_prob = sc.special.softmax(X_test[X_test.columns[0]])
    y_pred = X_test[X_test.columns[0]]>0.5
    return y_prob, y_pred
"""
This will make lower scores more likely to be anomlaies
"""
def direct_softmax_inv(X_train, X_test, y_train, y_test):
    if X_test.ndim > 1 & X_test.shape[1] != 1:
        raise ValueError(f"Direct softmax scoring expects a single score per sample. Given test samples have {X_test.shape[1]} features")
    y_prob = sc.special.softmax(X_test[X_test.columns[0]])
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
def RF(X_train, X_test, y_train, y_test):
    model = RandomForestClassifier()
    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred


"""
O-SVM
"""
def OSVM(X_train, X_test, y_train, y_test):
    model = OneClassSVM()
    model = model.fit(np.concat([X_train, X_test], axis=0))
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.score_samples(X_test)
    return y_prob, y_pred
"""
SVM
"""
def SVM(X_train, X_test, y_train, y_test):
    model = SVC(probability=True)
    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
Logistic regression
"""
def LR(X_train, X_test, y_train, y_test):
    model = LogisticRegression()
    model = model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    #assert(np.equal(np.sum(model.predict_proba(X_test), axis=1).ravel(), np.ones(X_test.shape[0])).all())
    y_prob = model.predict_proba(X_test)[:,1]
    return y_prob, y_pred

"""
Logistic regression, but first the features are standardized
"""
def LR_std(X_train, X_test, y_train, y_test):
    """
    # Create a pipeline
    """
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
scores = []
"""
The portion of data we will use a test set
"""
test_size = 0.1
"""
Number of times we will execute the pipeline
"""
stats = []
num_iterations = 3
for i in range(num_iterations):
    """
    Split the data into train and test. Data is balanced -- the same proportion of anomalies
    is in the train and test sets
    """
    X_train, X_test, y_train, y_test = train_test_split(feature_df, labels_df, test_size=test_size, stratify=labels_df, random_state=47)
    """
    Put one of the functions defined abover here 
    This function must take the train and test data and return a score for each vertex in the 
    test set in [0,1]. The higher the score of a node the more likely it is to be an anomaly
    """
    y_prob, y_pred = LR_std(X_train, X_test, y_train, y_test)
    """
    Evaluation: this function will determine how close anomalies are to the top of the ranking.
    A score of 1 means your model puts all the anomalies at the top.
    """
    #aucroc = roc_auc_score(y_true=y_test, y_score=X_test_score)
    #for k in np.arange(1000, int(y_test.shape[0]/10),1000) :
    #    recall_at_k = eval_recall_at_k(label=y_test, score=X_test_score, k=k)
    #    print(f"Recall at {k}: {recall_at_k.item()}")
    #scores.append(aucroc)
    stats.append(evaluate_predictions(y_true=y_test, y_score=y_prob, y_pred=y_pred, y_prob=y_prob))
stats = {key: np.mean([d[key] for d in stats]) for key in stats[0].keys()}
for key, value in stats.items():
    print(f"{key}: {float(value):.3f}")

"""
# Print the average score for all train/test splits
"""
#print(f"Average AUC ROC score: {np.mean(scores)}")
    
#labels = model.predict(feature_df)


# %%
