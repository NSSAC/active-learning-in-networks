# %%
import pandas as pd
import numpy as np
import networkx as nx
import scipy as sc
import time

# Data preperation
## Read the centralities table
centrality_df = pd.read_csv('centralities.csv', index_col=0)
### The data table is the table that will contain, for each vertex, its
### features (centralities) and its label. Right now it contains 
### the features only.
data_df = centrality_df.copy()

## Read the blacklist table
blacklist = pd.read_csv('blacklist.csv').rename(columns={'0':'name'})
blacklist_nodes = []
for df in [entities, intermediaries, officers, others]:
    blacklist_nodes.append(blacklist.merge(df, on='name')['node_id'])
blacklist_nodes_set = set(pd.concat(blacklist_nodes, ignore_index=True).to_numpy().tolist())

### Add a column to the data table that will contain, for each vertex
### whether its an anomaly (blacklisted) or not. 0=not anomaly, 1=anomaly
data_df['label'] = data_df['vertex'].apply(lambda x: x in blacklist_nodes_set).astype(int)

# Anomaly detection 
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

### We will select the columns in the data table that we want to use in choosing 
### the anomaly
features = ['eigenvector_centrality', 'pagerank', 'degree_centrality']
### This commented line chooses all the centralities
### features = [col for col in centrality_df.columns if col!= 'vertex']
### this is the column that contains tha label (anomaly or not) of each vertex 
labels = ['label'] 

## Data preperation
### We slice the data table into a table containing the features of nodes, 
### and one containing the label of each node
feature_df = data_df[features] 
labels_df = data_df[labels]

### Each one of these functions takes the features (X) and labels (y) of a traininig
### and test datassets, and will "learn" from the train set and then make a decision
### on the test set

## Ranking based method
### These methods will take the ranking on a single feature (centrality), and based on that
### will determine anomalies -- the most basic method

### This will make higher scores more likely to be anomlaies
def direct_softmax(X_train, X_test, y_train, y_test):
    if X_test.ndim > 1 & X_test.shape[1] != 1:
        raise ValueError(f"Direct softmax scoring expects a single score per sample. Given test samples have {X_test.shape[1]} features")
    X_test_score = sc.special.softmax(X_test[X_test.columns[0]])
    return X_test_score
### This will make lower scores more likely to be anomlaies
def direct_softmax_inv(X_train, X_test, y_train, y_test):
    if X_test.ndim > 1 & X_test.shape[1] != 1:
        raise ValueError(f"Direct softmax scoring expects a single score per sample. Given test samples have {X_test.shape[1]} features")
    X_test_score = sc.special.softmax(X_test[X_test.columns[0]])
    return 1-X_test_score
## Machine learning methods
### These are machine learning methods. We train a model using the training data
### and then ask it to classify the test data

### Logistic regression
def LR(X_train, X_test, y_train, y_test):
    model = LogisticRegression()
    model = model.fit(X_train, y_train)
    y_score = model.predict_proba(X_test)[:,1]
    return y_score

### Logistic regression, but first the features are standardized
def LR_std(X_train, X_test, y_train, y_test):
    # Create a pipeline
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression())
    ])

    # Fit the pipeline to your data
    pipe.fit(X_train, np.ravel(y_train))
    y_score = pipe.predict_proba(X_test)[:,1]
    return np.ravel(y_score)
scores = []
### The portion of data we will use a test set
test_size = 0.1
### Number of times we will execute the pipeline
num_iterations = 5
for i in range(5):
    ### Split the data into train and test
    X_train, X_test, y_train, y_test = train_test_split(feature_df, labels_df, test_size=test_size, stratify=labels_df)
    ### Put one of the functions defined abover here 
    ### This function must take the train and test data and return
    ### a score for each vertex in the test set 
    X_test_score = LR_std(X_train, X_test, y_train, y_test)
    ### Evaluation: this function will determine how close anomalies are
    ### to the top of the ranking
    aucroc = roc_auc_score(y_true=y_test, y_score=X_test_score)
    scores.append(aucroc)

# Print the average score
print(f"Average AUC ROC score: {np.mean(scores)}")
    
#labels = model.predict(feature_df)


# %%
