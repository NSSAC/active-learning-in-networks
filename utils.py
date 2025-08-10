import time
import igraph as ig
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict

from sklearn import clone
from skactiveml.pool import UncertaintySampling
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data
import pdb
import torch
import pandas as pd
import numpy as np
import networkx as nx
import os
import json
import zipfile
from urllib import request
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix, accuracy_score, f1_score

from blacklist_opensanctions import generate_blacklist_from_opensanctions, apply_blacklist_to_nodes, generate_blacklist_from_config
import torch
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon

#from ml import LR, LR_std, SVM, SVM_std, RF, RF_std, isolation_forest_method, isolation_forest_method_std, direct_softmax, direct_softmax_inv, OSVM, OSVM_std, lof_std, XGB_std
active_learning_cost_func_types = {
        'nop': lambda x: 1,
        'inv': lambda x: 1/x,
        'entropy': lambda p_1: np.nan_to_num(-(np.log(p_1)*p_1 + (1-p_1)*np.log(1-p_1)))
        }
early_stopping_funcs = {
        'equal': lambda observed_value, target_value: observed_value == target_value,
        'gte': lambda observed_value, target_value: observed_value >= target_value,
        'lte': lambda observed_value, target_value: observed_value <= target_value,
        }

#def entropy(p, base=2, epsilon=1e-10):
#    """
#    Calculate Shannon entropy for discrete distributions.
#    
#    Parameters:
#    -----------
#    p : numpy.ndarray
#        Array of shape (n, c) where each row is a probability distribution
#    base : float
#        Logarithm base (2 for bits, e for nats, 10 for dits)
#    epsilon : float
#        Small value to avoid log(0) errors
#        
#    Returns:
#    --------
#    numpy.ndarray
#        Array of shape (n,) containing entropy for each row
#    """
#    # Clip to avoid log(0)
#    p = np.clip(p, epsilon, 1)
#    
#    # Normalize to ensure valid probability distributions
#    p = p / p.sum(axis=1, keepdims=True)
#    
#    # Calculate entropy: -sum(p * log(p))
#    if base == 2:
#        entropy_values = -np.sum(p * np.log2(p), axis=1)
#    elif base == np.e:
#        entropy_values = -np.sum(p * np.log(p), axis=1)
#    elif base == 10:
#        entropy_values = -np.sum(p * np.log10(p), axis=1)
#    else:
#        entropy_values = -np.sum(p * np.log(p) / np.log(base), axis=1)
#    
#    return entropy_values

#def kl_divergence(p, q, epsilon=1e-12):
#    """
#    Calculate KL divergence D(P||Q) for discrete distributions.
#    
#    Parameters:
#    -----------
#    p : numpy.ndarray
#        Array of shape (n, c) where each row is a probability distribution
#    q : numpy.ndarray
#        Array of shape (n, c) where each row is a probability distribution
#    epsilon : float
#        Small value to avoid log(0) errors
#        
#    Returns:
#    --------
#    numpy.ndarray
#        Array of shape (n,) containing KL divergence for each row
#    """
#    # Add epsilon to avoid log(0)
#    p = np.clip(p, epsilon, 1)
#    q = np.clip(q, epsilon, 1)
#    
#    # Normalize to ensure valid probability distributions
#    p = p / p.sum(axis=1, keepdims=True)
#    q = q / q.sum(axis=1, keepdims=True)
#    
#    # Calculate KL divergence: sum(p * log(p/q))
#    kl = np.sum(p * np.log(p / q), axis=1)
#    
    #return kl
def co_entropy(y_preds, y_probs, disagreement_num_classes, **kwargs):
    #kl_pq = kl_divergence(y_probs[0], y_probs[1])
    #kl_qp = kl_divergence(y_probs[1], y_probs[0])
    p_entropy = entropy(y_probs[0], axis=1)
    return p_entropy
def cc_entropy(y_preds, y_probs, disagreement_num_classes, **kwargs):
    #kl_pq = kl_divergence(y_probs[0], y_probs[1])
    #kl_qp = kl_divergence(y_probs[1], y_probs[0])
    q_entropy = entropy(y_probs[1], axis=1)
    return q_entropy
def max_entropy(y_preds, y_probs, disagreement_num_classes, **kwargs):
    #kl_pq = kl_divergence(y_probs[0], y_probs[1])
    #kl_qp = kl_divergence(y_probs[1], y_probs[0])
    p_entropy = entropy(y_probs[0], axis=1)
    q_entropy = entropy(y_probs[1], axis=1)
    return np.max([p_entropy.reshape(-1),q_entropy.reshape(-1)], axis=0)
def avg_entropy(y_preds, y_probs, disagreement_num_classes, **kwargs):
    #kl_pq = kl_divergence(y_probs[0], y_probs[1])
    #kl_qp = kl_divergence(y_probs[1], y_probs[0])
    p_entropy = entropy(y_probs[0], axis=1)
    q_entropy = entropy(y_probs[1], axis=1)
    return (p_entropy+q_entropy)/2
def get_disagreement_ranking(y_preds, y_probs, num_classes):
    '''
    Returns: np.array() where element [i] is the score from [0,1] where the higher it is, the more disagreeable the candidate.
    All samples with the same score have the same disagreeableness
    '''
    num_models = len(y_preds)
    sum_preds = np.sum([pred.reshape(-1) for pred in y_preds], axis=0)
    disagreemenet_level = np.min([sum_preds, num_models-sum_preds], axis=0)
    return disagreemenet_level/num_models
def qbc_to_co_us_scaledv2(y_preds, y_probs, disagreement_num_classes):
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_0_entropy = entropy(y_probs[0], axis=1)
    metric = model_0_entropy
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        d = metric[~disagreed_y]
        max_non_d = d.max()
        metric[disagreed_y] = metric[disagreed_y]+max_non_d
    return metric
def qbc_to_us_scaledv2(y_preds, y_probs, disagreement_num_classes):
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    metric = model_1_entropy
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        d = metric[~disagreed_y]
        max_non_d = d.max()
        metric[disagreed_y] = metric[disagreed_y]+max_non_d
    return metric
def qbc_to_max_us_scaledv2(y_preds, y_probs, disagreement_num_classes):
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    model_2_entropy = entropy(y_probs[0], axis=1)
    avg_ss = np.max([model_1_entropy.reshape(-1),model_2_entropy.reshape(-1)], axis=0)
    metric = avg_ss 
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        d = metric[~disagreed_y]
        max_non_d = d.max()
        metric[disagreed_y] = metric[disagreed_y]+max_non_d
    return metric
def qbc_to_avg_us_scaledv2(y_preds, y_probs, disagreement_num_classes):
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    model_2_entropy = entropy(y_probs[0], axis=1)
    avg_ss = (model_1_entropy+model_2_entropy)/2
    metric = avg_ss 
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        d = metric[~disagreed_y]
        max_non_d = d.max()
        metric[disagreed_y] = metric[disagreed_y]+max_non_d
    return metric
def qbc_to_co_us_cutoff(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_0_entropy = entropy(y_probs[0], axis=1)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        model_0_entropy[~disagreed_y] = epsilon*model_0_entropy[~disagreed_y]
        model_0_entropy[np.argsort(model_0_entropy)][:-batch_size]=0
    return model_0_entropy
def qbc_to_us_cutoff(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        model_1_entropy[~disagreed_y] = epsilon*model_1_entropy[~disagreed_y]
    return model_1_entropy
def qbc_to_max_us_cutoff(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    model_2_entropy = entropy(y_probs[0], axis=1)
    avg_ss = np.max([model_1_entropy.reshape(-1),model_2_entropy.reshape(-1)], axis=0)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        avg_ss  [~disagreed_y] = epsilon*avg_ss  [~disagreed_y]
    return avg_ss   
def qbc_to_avg_us_cutoff(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    model_2_entropy = entropy(y_probs[0], axis=1)
    avg_ss = (model_1_entropy+model_2_entropy)/2
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        avg_ss  [~disagreed_y] = epsilon*avg_ss  [~disagreed_y]
    return avg_ss   
def qbc_to_co_us_scaled(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_0_entropy = entropy(y_probs[0], axis=1)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        model_0_entropy[~disagreed_y] = epsilon*model_0_entropy[~disagreed_y]
    return model_0_entropy
def qbc_to_us_scaled(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        model_1_entropy[~disagreed_y] = epsilon*model_1_entropy[~disagreed_y]
    return model_1_entropy
def qbc_to_max_us_scaled(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    model_2_entropy = entropy(y_probs[0], axis=1)
    avg_ss = np.max([model_1_entropy.reshape(-1),model_2_entropy.reshape(-1)], axis=0)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        avg_ss  [~disagreed_y] = epsilon*avg_ss  [~disagreed_y]
    return avg_ss   
def qbc_to_avg_us_scaled(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    model_2_entropy = entropy(y_probs[0], axis=1)
    avg_ss = (model_1_entropy+model_2_entropy)/2
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        avg_ss  [~disagreed_y] = epsilon*avg_ss  [~disagreed_y]
    return avg_ss   
def qbc_to_co_us(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_0_entropy = entropy(y_probs[0], axis=1)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        model_0_entropy[~disagreed_y] = epsilon
    return model_0_entropy
def qbc_to_us(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        model_1_entropy[~disagreed_y] = epsilon
    return model_1_entropy
def qbc_to_max_us(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    model_2_entropy = entropy(y_probs[0], axis=1)
    avg_ss = np.max([model_1_entropy.reshape(-1),model_2_entropy.reshape(-1)], axis=0)
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        avg_ss  [~disagreed_y] = epsilon
    return avg_ss   
def qbc_to_avg_us(y_preds, y_probs, disagreement_num_classes, **kwargs):
    epsilon=1e-12 if 'epsilon' not in kwargs.keys() else kwargs['epsilon']
    disagreement_ranking = get_disagreement_ranking(y_preds, y_probs, disagreement_num_classes)
    max_disagreement_ranking = max(disagreement_ranking)
    disagreed_y = max_disagreement_ranking == disagreement_ranking
    model_1_entropy = entropy(y_probs[1], axis=1)
    model_2_entropy = entropy(y_probs[0], axis=1)
    avg_ss = (model_1_entropy+model_2_entropy)/2
    # If they don't disagree on any of them, ignore the disagreemenet function
    if disagreed_y.sum() != 0:
        avg_ss  [~disagreed_y] = epsilon
    return avg_ss   

def bi_entropy_avg_entropy_scaled(y_preds, y_probs, disagreement_num_classes, **kwargs):
    #kl_pq = kl_divergence(y_probs[0], y_probs[1])
    #kl_qp = kl_divergence(y_probs[1], y_probs[0])
    pq_entropy = entropy(y_probs[0], y_probs[1], axis=1)
    qp_entropy = entropy(y_probs[1], y_probs[0], axis=1)
    p_entropy = entropy(y_probs[0], axis=1)
    q_entropy = entropy(y_probs[1], axis=1)
    return (pq_entropy+qp_entropy)/2 + (p_entropy+q_entropy)/2
def jensenshannon_metric(y_preds, y_probs, disagreement_num_classes, **kwargs):
    return jensenshannon(y_probs[0], y_probs[1], axis=1)
def bi_entropy(y_preds, y_probs, disagreement_num_classes, **kwargs):
    kl_pq = entropy(y_probs[0], y_probs[1], axis=1)
    kl_qp = entropy(y_probs[1], y_probs[0], axis=1)
    return kl_pq+kl_qp
def alfnet_disagreement(y_preds, y_probs, disagreement_num_classes, **kwargs):
    num_nodes = y_preds[0].shape[0]
    #pred_matrix = np.stack(y_preds, axis=1)
    pred_counts = np.zeros((num_nodes, disagreement_num_classes))
    for y_pred in y_preds:
        for u in range(num_nodes):
            pred_counts[u, int(y_pred[u])]+=1
    pred_portions = pred_counts/len(y_preds)
    disagreement_scores = entropy(pred_portions, axis=1)
    #disagreement_scores = pd.Series(pred_portions[:, 0]).apply(active_learning_cost_func_types['entropy']).to_numpy()
    return disagreement_scores 


disagreement_functions  = {
        'alfnet': alfnet_disagreement,
        'bi_entropy': bi_entropy,
        'jensenshannon': jensenshannon_metric,
        'co_entropy': co_entropy,
        'cc_entropy': cc_entropy,
        'avg_entropy': avg_entropy,
        'max_entropy': max_entropy,
        'bi_entropy_avg_entropy_scaled': bi_entropy_avg_entropy_scaled,
        'qbc_to_co_us': qbc_to_co_us,
        'qbc_to_us': qbc_to_us,
        'qbc_to_avg_us': qbc_to_avg_us,
        'qbc_to_max_us': qbc_to_max_us,
        'qbc_to_co_us_scaled': qbc_to_co_us_scaled,
        'qbc_to_us_scaled': qbc_to_us_scaled,
        'qbc_to_avg_us_scaled': qbc_to_avg_us_scaled,
        'qbc_to_max_us_scaled': qbc_to_max_us_scaled,
        }

SOURCES_PREFIX=['Bahamas Leaks', 'Offshore Leaks', 'Panama Papers', 'Pandora Papers', 'Paradise Papers']
def flatten(original_list):
    flat = [item for sublist in original_list if sublist is not None for item in (sublist if isinstance(sublist, list) else [sublist])]
    return flat

def get_shortened_source(source):
    if isinstance(source, float):
        return source
    for prefix in SOURCES_PREFIX:
        if source.startswith(prefix):
            return prefix
    return source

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
    all_nodes = pd.concat(list(node_dfs.values()), axis=0).drop_duplicates()
    relationships = relationships.merge(all_nodes[['node_id','sourceID']].rename(columns={'sourceID':'start_sourceID'}), left_on='node_id_start', right_on='node_id', how='left').drop(labels=['node_id'], axis=1)
    relationships = relationships.merge(all_nodes[['node_id','sourceID']].rename(columns={'sourceID':'end_sourceID'}), left_on='node_id_end', right_on='node_id', how='left').drop(labels=['node_id'], axis=1)
    if drop_duplicates:
        if duplicate_removal_key is not None and any([k not in relationships.columns for k in duplicate_removal_key]):
            raise ValueError(f"The columns {duplicate_removal_key} are not in the relationships table")
        relationships = relationships.drop_duplicates(subset=duplicate_removal_key, ignore_index=True)
    if fill_na_sourceID:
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
    elif isinstance(obj, pd.Series): 
        return obj.to_numpy()
    elif isinstance(obj, np.ndarray): 
        return obj
    else:
        raise ValueError(f"Can't handle type {type(obj)}")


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
        stats[f'{label}_f1'] = f1_score(y_true=true, y_pred=pred)

        tn, fp, fn, tp = confusion_matrix(y_true=true, y_pred=pred).ravel()
        stats[f'{label}_TN'] = tn
        stats[f'{label}_TP'] = tp
        stats[f'{label}_FN'] = fn
        stats[f'{label}_FP'] = fp
    return stats

def change_to_ohe(df, cols):
    column_pairs = []
    for col in cols:
        vals = df[col].unique().tolist()
        col_names = [col+'_'+str(val) for val in vals]
        if set(col_names).intersection(set(df.columns.tolist())):
            raise ValueError("A value in the categorical column already exists as a column in the df")
        column_pairs.append((col, col_names))
    return pd.get_dummies(df, columns=cols, dtype=int), column_pairs
#def change_to_ohe(df, col):
#    vals = df[col].unique().tolist()
#    if set(vals).intersection(set(df.columns.tolist())):
#        raise ValueError("A value in the categorical column already exists as a column in the df")
#    return df.join(pd.get_dummies(df[col]).astype(int)).drop(labels=[col], axis=1), vals
def random_perturb_set(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True, **kwargs):
    # sets 'k' 1s in the y_train array by sorting them rows based on feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    print(f"Perturb_count: {perturb_count}")
    if perturb_count > y_train.shape[0]:
        print(f"Setting all y_train to {dest}")
        y_train[:] = dest
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        set_dest_idx = random_state.choice(np.arange(y_train.shape[0]), size=perturb_count, replace=False)
        y_train[:] = orig
        y_train[set_dest_idx] = dest
    print(f"0s: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%), 1s: {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")
    return y_train
def feature_perturb_set_correctly(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True, **kwargs):
    # sets all the true 1s/0s in the first 'k' samples as sorted by 'feature' to be 1/0
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    print(f"Perturb_count: {perturb_count}")
    if perturb_count > y_train.shape[0]:
        print(f"All the labels stay correct {dest}")
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        if isinstance(X_train_Itrain_id, np.ndarray):
            feature_col = X_train_Itrain_id[:,feature]
        elif isinstance(X_train_Itrain_id, pd.DataFrame):
            feature_col = turn_to_ndarray(X_train_Itrain_id[feature])
        sorted_indices = np.argsort(feature_col)
        if not ascending:
            sorted_indices = np.flip(sorted_indices)
        # the indices that the oracle will iterate through
        oracle_target = sorted_indices[:min(perturb_count, sorted_indices.shape[0])]
        # The true positives
        correct_dest = np.where(y_train == dest)[0]
        y_train[:] = orig
        # The indices of the true positives that the oracle will iterate through
        top_k_illicit = np.array(list(set(oracle_target).intersection(set(correct_dest))))
        y_train[top_k_illicit] = dest
        #print(f"y_train={dest} sample {feature_col[set_dest][:3]}, y_train={orig} sample  {feature_col[set_orig][:3]}")
    print(f"0s: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%), 1s: {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")
    return y_train
def feature_perturb_set(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True, **kwargs):
    # sets 'k' 1s in the y_train array by sorting them rows based on feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    print(f"Perturb_count: {perturb_count}")
    if perturb_count > y_train.shape[0]:
        print(f"Setting all y_train to {dest}")
        y_train[:] = dest
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        if isinstance(X_train_Itrain_id, np.ndarray):
            feature_col = X_train_Itrain_id[:,feature]
        elif isinstance(X_train_Itrain_id, pd.DataFrame):
            feature_col = turn_to_ndarray(X_train_Itrain_id[feature])
        sorted_indices = np.argsort(feature_col)
        if not ascending:
            sorted_indices = np.flip(sorted_indices)
        # These will be set to 'dest' correctly
        set_dest = sorted_indices[:min(perturb_count, sorted_indices.shape[0])]
        # These will be set to orig incorrectly (potentially)
        set_orig = sorted_indices[min(perturb_count, sorted_indices.shape[0]):]
        y_train[set_dest] = dest
        y_train[set_orig] = orig
        print(f"y_train={dest} sample {feature_col[set_dest][:3]}, y_train={orig} sample  {feature_col[set_orig][:3]}")
    print(f"0s: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%), 1s: {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")
    return y_train
def perturb_set_correctly_with_error(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True, **kwargs):
    # sets 'k' elements to 0/1 (pos_to_neg/!pos_to_neg) in the y_train array by sorting them rows based on feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    if 'perturb_error_prob' not in kwargs or kwargs['perturb_error_prob'] is None:
        raise ValueError("Please set error prob for feature_perturb_set_with_error")
    uniform_error_prob = kwargs['perturb_error_prob']
    print(f"Perturb_count: {perturb_count}")
    if perturb_count > y_train.shape[0]:
        print(f"All the labels stay correct {dest}")
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        # These will be set to 'dest' correctly
        true_dest_idxes = np.argwhere(y_train == dest)
        # The true dest samples which will be set to dest correctly
        set_dest = np.random.choice(true_dest_idxes.reshape(-1), size=(min(perturb_count, true_dest_idxes.shape[0])), replace=False)[:]
        uniform_sample = np.random.uniform(size=(set_dest.shape[0]))
        choices = (uniform_sample<uniform_error_prob).astype(int).squeeze()
        set_dest = set_dest[~(choices == 1)]
        y_train[:] = orig
        y_train[set_dest] = dest
    print(f"0s: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%), 1s: {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)", flush=True)
    return y_train
def feature_perturb_set_correctly_with_error(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True, **kwargs):
    # sets 'k' elements to 0/1 (pos_to_neg/!pos_to_neg) in the y_train array by sorting them rows based on feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    if 'perturb_error_prob' not in kwargs or kwargs['perturb_error_prob'] is None:
        raise ValueError("Please set error prob for feature_perturb_set_with_error")
    uniform_error_prob = kwargs['perturb_error_prob']
    print(f"Perturb_count: {perturb_count}")
    if perturb_count > y_train.shape[0]:
        print(f"All the labels stay correct {dest}")
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        if isinstance(X_train_Itrain_id, np.ndarray):
            feature_col = X_train_Itrain_id[:,feature]
        elif isinstance(X_train_Itrain_id, pd.DataFrame):
            feature_col = turn_to_ndarray(X_train_Itrain_id[feature])
        sorted_indices = np.argsort(feature_col)
        if not ascending:
            sorted_indices = np.flip(sorted_indices)
        # These will be set to 'dest' correctly
        true_dest_idxes = np.argwhere(y_train == dest)
        # feature_col value of the true dest
        true_dest_sorted_indices = sorted_indices[np.isin(sorted_indices, true_dest_idxes)]
        # The true dest samples which will be set to dest correctly
        set_dest = true_dest_sorted_indices[:min(perturb_count, true_dest_sorted_indices.shape[0])]
        uniform_sample = np.random.uniform(size=(set_dest.shape[0]))
        choices = (uniform_sample<uniform_error_prob).astype(int).squeeze()
        set_dest = set_dest[~(choices == 1)]
        y_train[:] = orig
        y_train[set_dest] = dest
        print(f"y_train={dest} sample {feature_col[set_dest][:3]}, y_train={orig} sample", flush=True)
    print(f"0s: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%), 1s: {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)", flush=True)
    return y_train
# Sort the indices by the target feature
# For the top-k elements, label them with some error probability e

def standardize(feature_cols):
    """
    Standardize each column of a NumPy array to have mean 0 and unit variance.
    
    Parameters:
    -----------
    feature_cols : numpy.ndarray
        Input array of shape (n, m) where n is the number of samples and 
        m is the number of features
        
    Returns:
    --------
    numpy.ndarray
        Array of shape (n, m+1) where the first m columns are the standardized
        features and the last column is the sum of the standardized features
    """
    # Get the shape of the input array
    n, m = feature_cols.shape
    
    # Create a new array to store the standardized features
    standardized_with_sum = np.zeros((n, m))
    
    # Standardize each column (z-score normalization)
    for i in range(m):
        col = feature_cols[:, i]
        col_mean = np.mean(col)
        col_std = np.std(col)
        
        # Handle the case where standard deviation is zero (constant column)
        if col_std == 0:
            standardized_with_sum[:, i] = 0  # zero for constant columns
        else:
            standardized_with_sum[:, i] = (col - col_mean) / col_std
    
    # Add the sum column
    
    return standardized_with_sum
def standardize_and_add_sum(feature_cols):
    """
    Standardize each column of a NumPy array to have mean 0 and unit variance,
    and add a new column that is the sum of the standardized columns.
    
    Parameters:
    -----------
    feature_cols : numpy.ndarray
        Input array of shape (n, m) where n is the number of samples and 
        m is the number of features
        
    Returns:
    --------
    numpy.ndarray
        Array of shape (n, m+1) where the first m columns are the standardized
        features and the last column is the sum of the standardized features
    """
    # Get the shape of the input array
    n, m = feature_cols.shape
    
    # Create a new array to store the standardized features and the sum
    standardized_with_sum = np.zeros((n, m + 1))
    
    # Standardize each column (z-score normalization)
    for i in range(m):
        col = feature_cols[:, i]
        col_mean = np.mean(col)
        col_std = np.std(col)
        
        # Handle the case where standard deviation is zero (constant column)
        if col_std == 0:
            standardized_with_sum[:, i] = 0  # zero for constant columns
        else:
            standardized_with_sum[:, i] = (col - col_mean) / col_std
    
    # Add the sum column
    standardized_with_sum[:, m] = np.sum(standardized_with_sum[:, :m], axis=1)
    
    return standardized_with_sum
def normalize(feature_cols):
    """
    Min-max normalize each column of a NumPy array and add a new column 
    that is the sum of the normalized columns.
    
    Parameters:
    -----------
    feature_cols : numpy.ndarray
        Input array of shape (n, m) where n is the number of samples and 
        m is the number of features
        
    Returns:
    --------
    numpy.ndarray
        Array of shape (n, m+1) where the first m columns are the normalized
        features and the last column is the sum of the normalized features
    """
    # Get the shape of the input array
    n, m = feature_cols.shape
    
    # Create a new array to store the normalized features and the sum
    normalized_with_sum = np.zeros((n, m))
    
    # Min-max normalize each column
    for i in range(m):
        col = feature_cols[:, i]
        col_min = np.min(col)
        col_max = np.max(col)
        
        # Handle the case where min equals max (constant column)
        if col_min == col_max:
            normalized_with_sum[:, i] = 0.5  # or any constant value between 0 and 1
        else:
            normalized_with_sum[:, i] = (col - col_min) / (col_max - col_min)
    
    # Add the sum column
    
    return normalized_with_sum

def normalize_and_add_sum(feature_cols):
    """
    Min-max normalize each column of a NumPy array and add a new column 
    that is the sum of the normalized columns.
    
    Parameters:
    -----------
    feature_cols : numpy.ndarray
        Input array of shape (n, m) where n is the number of samples and 
        m is the number of features
        
    Returns:
    --------
    numpy.ndarray
        Array of shape (n, m+1) where the first m columns are the normalized
        features and the last column is the sum of the normalized features
    """
    # Get the shape of the input array
    n, m = feature_cols.shape
    
    # Create a new array to store the normalized features and the sum
    normalized_with_sum = np.zeros((n, m + 1))
    
    # Min-max normalize each column
    for i in range(m):
        col = feature_cols[:, i]
        col_min = np.min(col)
        col_max = np.max(col)
        
        # Handle the case where min equals max (constant column)
        if col_min == col_max:
            normalized_with_sum[:, i] = 0.5  # or any constant value between 0 and 1
        else:
            normalized_with_sum[:, i] = (col - col_min) / (col_max - col_min)
    
    # Add the sum column
    normalized_with_sum[:, m] = np.sum(normalized_with_sum[:, :m], axis=1)
    
    return normalized_with_sum
def multi_feature_std_sum_squares_perturb_flip(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True):
    # flips 'k' 1s in the y_train array by sorting them rows based on feature
    features = feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    selected = np.where(y_train == orig)[0]
    print(f"Number of {orig}s: {selected.shape}. Perturb_count: {perturb_count}")
    if perturb_count > selected.shape[0]:
        print(f"Setting all {orig} to {dest}")
        y_train[selected] = dest
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        if isinstance(X_train_Itrain_id, np.ndarray):
            feature_cols = X_train_Itrain_id[:,features]
        elif isinstance(X_train_Itrain_id, pd.DataFrame):
            feature_cols = turn_to_ndarray(X_train_Itrain_id[features])
        selected_set = set(selected)
        ## mix the two columns into one
        standardized = standardize(feature_cols)
        feature_col = np.sum(np.square(standardized[:, :]), axis=1)
        sorted_indices = np.argsort(feature_col)
        if not ascending:
            sorted_indices = np.flip(sorted_indices)
        perturbed_idx = np.array([idx for idx in sorted_indices if idx in selected_set])[:perturb_count]
        y_train[perturbed_idx] = dest
    return y_train
def multi_feature_std_perturb_flip(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True):
    # flips 'k' 1s in the y_train array by sorting them rows based on feature
    features = feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    selected = np.where(y_train == orig)[0]
    print(f"Number of {orig}s: {selected.shape}. Perturb_count: {perturb_count}")
    if perturb_count > selected.shape[0]:
        print(f"Setting all {orig} to {dest}")
        y_train[selected] = dest
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        if isinstance(X_train_Itrain_id, np.ndarray):
            feature_cols = X_train_Itrain_id[:,features]
        elif isinstance(X_train_Itrain_id, pd.DataFrame):
            feature_cols = turn_to_ndarray(X_train_Itrain_id[features])
        selected_set = set(selected)
        ## mix the two columns into one
        standardized = standardize(feature_cols)
        feature_col = np.sum(standardized[:, :], axis=1)
        sorted_indices = np.argsort(feature_col)
        if not ascending:
            sorted_indices = np.flip(sorted_indices)
        perturbed_idx = np.array([idx for idx in sorted_indices if idx in selected_set])[:perturb_count]
        y_train[perturbed_idx] = dest
    return y_train
def multi_feature_perturb_flip_sum_squares(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True):
    # flips 'k' 1s in the y_train array by sorting them rows based on feature
    features = feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    selected = np.where(y_train == orig)[0]
    print(f"Number of {orig}s: {selected.shape}. Perturb_count: {perturb_count}")
    if perturb_count > selected.shape[0]:
        print(f"Setting all {orig} to {dest}")
        y_train[selected] = dest
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        if isinstance(X_train_Itrain_id, np.ndarray):
            feature_cols = X_train_Itrain_id[:,features]
        elif isinstance(X_train_Itrain_id, pd.DataFrame):
            feature_cols = turn_to_ndarray(X_train_Itrain_id[features])
        selected_set = set(selected)
        ## mix the two columns into one
        normalized = normalize(feature_cols)
        feature_col = np.sum(np.square(normalized), axis=1)
        sorted_indices = np.argsort(feature_col)
        if not ascending:
            sorted_indices = np.flip(sorted_indices)
        perturbed_idx = np.array([idx for idx in sorted_indices if idx in selected_set])[:perturb_count]
        y_train[perturbed_idx] = dest
    return y_train
def multi_feature_perturb_flip(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True):
    # flips 'k' 1s in the y_train array by sorting them rows based on feature
    features = feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    selected = np.where(y_train == orig)[0]
    print(f"Number of {orig}s: {selected.shape}. Perturb_count: {perturb_count}")
    if perturb_count > selected.shape[0]:
        print(f"Setting all {orig} to {dest}")
        y_train[selected] = dest
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        if isinstance(X_train_Itrain_id, np.ndarray):
            feature_cols = X_train_Itrain_id[:,features]
        elif isinstance(X_train_Itrain_id, pd.DataFrame):
            feature_cols = turn_to_ndarray(X_train_Itrain_id[features])
        selected_set = set(selected)
        ## mix the two columns into one
        normalized = normalize(feature_cols)
        feature_col = np.sum(normalized, axis=1)
        sorted_indices = np.argsort(feature_col)
        if not ascending:
            sorted_indices = np.flip(sorted_indices)
        perturbed_idx = np.array([idx for idx in sorted_indices if idx in selected_set])[:perturb_count]
        y_train[perturbed_idx] = dest
    return y_train

def feature_perturb_flip(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True):
    # flips 'k' 1s in the y_train array by sorting them rows based on feature
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    orig = 1 if pos_to_neg else 0
    dest = 0 if pos_to_neg else 1
    selected = np.where(y_train == orig)[0]
    print(f"Number of {orig}s: {selected.shape}. Perturb_count: {perturb_count}")
    if perturb_count > selected.shape[0]:
        print(f"Setting all {orig} to {dest}")
        y_train[selected] = dest
    elif perturb_count == 0:
        print("Not perturbing")
    elif perturb_count > 0:
        if isinstance(X_train_Itrain_id, np.ndarray):
            feature_col = X_train_Itrain_id[:,feature]
        elif isinstance(X_train_Itrain_id, pd.DataFrame):
            feature_col = turn_to_ndarray(X_train_Itrain_id[feature])
        selected_set = set(selected)
        sorted_indices = np.argsort(feature_col)
        if not ascending:
            sorted_indices = np.flip(sorted_indices)
        perturbed_idx = np.array([idx for idx in sorted_indices if idx in selected_set])[:perturb_count]
        y_train[perturbed_idx] = dest
    return y_train

def dumb_perturb_flip_0_to_1(X_train_Itrain_id, y_train, perturb_count, random_state):
    # Randomly flips 'k' 1s in the y_train array to 0
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    zeros = np.where(y_train == 0)[0]
    print(f"Number of 0's: {zeros.shape}. Perturb_count: {perturb_count}")
    if perturb_count > zeros.shape[0]:
        print("Setting all zeros to 1")
        y_train[zeros] = 1
    elif perturb_count > 0:
        perturbed_idx = random_state.choice(zeros, size=perturb_count, replace=False)
        y_train[perturbed_idx] = 1
    else:
        print("Not perturbing")
    return y_train
def dumb_perturb_flip_1_to_0(X_train_Itrain_id, y_train, perturb_count, random_state):
    # Randomly flips 'k' 1s in the y_train array to 0
    if perturb_count <0:
        raise ValueError("Can't perturb 0 values")
    y_train = turn_to_ndarray(y_train).copy()
    ones = np.where(y_train == 1)[0]
    print(f"Number of 1's: {ones.shape}. Perturb_count: {perturb_count}")
    if perturb_count > ones.shape[0]:
        print("Setting all ones to 0")
        y_train[ones] = 0
    elif perturb_count > 0:
        perturbed_idx = random_state.choice(ones, size=perturb_count, replace=False)
        y_train[perturbed_idx] = 0
    else:
        print("Not perturbing")
    return y_train
        
from skactiveml.utils import MISSING_LABEL
def active_learning_threshold_labeling(y_true, **kwargs):
    data_df_Inum_id = kwargs['data_df_Inum_id']
    feature = kwargs['score_feature']
    threshold = kwargs['active_learning_threshold']
    scores = turn_to_ndarray(data_df_Inum_id[feature])
    sorted_idx  = np.flip(np.argsort(scores))
    y = np.full(shape=y_true.shape, fill_value=MISSING_LABEL)
    y[sorted_idx[:threshold]]=1
    return y
def active_learning_full_labeling(y_true, **kwargs):
    data_df_Inum_id = kwargs['data_df_Inum_id']
    feature = kwargs['score_feature']
    scores = data_df_Inum_id[feature]
    # MinMax normalize the anomaly scores
    def minmax_normalize(array):
        min_val = np.min(array)
        max_val = np.max(array)
        normalized = (array - min_val) / (max_val - min_val)
        return normalized
    S = minmax_normalize(scores)
    # Label according to the scores
    def create_uniform_array(array, low=0.0, high=1.0):
        return np.random.uniform(low=low, high=high, size=array.shape)
    samples = create_uniform_array(S)
    sample_from_P_0 = (samples< S ).astype(int)
    return sample_from_P_0.to_numpy()
def active_learning_oracle_perfect(y_true, query_train_id_Iquery_id, entity_id_col_label, full_features, **kwargs):
    if len(query_train_id_Iquery_id) == 0:
        return np.array([]), 0, 0, 0, 0, 0, pd.Series(np.array([])), pd.Series(np.array([])), []
    return y_true[query_train_id_Iquery_id],  query_train_id_Iquery_id.shape[0]-y_true[ query_train_id_Iquery_id].sum(), y_true[ query_train_id_Iquery_id].sum(), 0, 0, 0, full_features[ entity_id_col_label].iloc[ query_train_id_Iquery_id], np.zeros(( query_train_id_Iquery_id.shape[0])), []

def try_to_convert_to_number(v):
    try:
        v = int(v)
    except ValueError:
        pass  # Keep as string if not an integer
    try:
        v = float(v)
        # Optional: convert to int if it's a whole number
        if v.is_integer():
            v = int(v)
    except:
        pass
    return v

def process_mapping(values):
    mapping = {}
    for item in values:
            try:
                k, v = item.split('=')
                # Convert key and value appropriately
                k = try_to_convert_to_number(k)
                v = try_to_convert_to_number(v)
                mapping[k] = v
            except ValueError:
                print(f"Warning: Skipping invalid key-value pair: {item}")
    return mapping
def logarithmic_shifted(values, scaler, constant, max_prob, min_prob):
    """Shifts the values to start from 1. Applies log10 to all the values. 
    Min-max normalizes them to be in the range [0,1]. Scales them up according
    to a scaler. Clips them up and down. 

    constant: shifts the function left and right
    scaler: scales the function"""
    # Applying the log function with a shift
    transformed_values= np.log10(values+max(0, 1-values.min())+constant)
    # min-max normalization
    min_v, max_v = transformed_values.min(), transformed_values.max()
    normalized = (transformed_values-min_v)/(max_v-min_v)
    # scaling
    scaled = scaler * normalized
    # clipping
    error_prob_array = np.maximum(min_prob, np.minimum(max_prob,scaled).to_numpy().reshape(-1,1))
    print(f"Average probabity of data {error_prob_array.sum()/error_prob_array.shape[0]}", flush=True)
    return error_prob_array


error_prob_feature_functional_map ={
        'linear': lambda x, scaler, constant, max_prob, min_prob: x*scaler + constant,
        'logarithmic': lambda x, scaler, constant, max_prob, min_prob: np.log10(x)*scaler + constant,
        'logarithmic_shifted': logarithmic_shifted,
        }

def count_edits(choices, y_true):
     one_queries = y_true.sum()
     zero_queries = y_true.shape[0]-one_queries
     zero_to_one_errors = (y_true[np.argwhere(choices == 1)] == 0).sum()
     one_to_zero_errors = (y_true[np.argwhere(choices == 1)] == 1).sum()
     return zero_to_one_errors, one_to_zero_errors, zero_queries, one_queries

class PersistentErrorProbArray:
      def __init__(self, error_prob_array):
          self.error_prob_array = error_prob_array
persistent_error_prob_array = None

assigned_labels = None
in_neighbors = None
out_neighbors = None
id_to_vertex_map = None
UNNASSIGNED_LABEL = -1
def active_learning_oracle_bias(y_true, query_train_id_Iquery_id, entity_id_col_label, full_features, **kwargs):
    relationships = kwargs['relationships']
    source_col_label = kwargs['source_col_label']
    target_col_label = kwargs['target_col_label']
    node_id_to_num_id_map = kwargs['node_id_to_num_id_map']
    error_prob_map = kwargs['active_learning_oracle_error_prob_map']
    error_prob_alpha = kwargs['active_learning_oracle_error_prob_alpha']
    depth = kwargs['active_learning_oracle_error_prob_depth']
    error_prob_max = kwargs['active_learning_oracle_error_prob_func_max']
    count_conditional = kwargs['active_learning_oracle_error_prob_func_count_conditional']
    if count_conditional is None:
        def nop(node_id): 
            return True
        count_conditional = nop

    global assigned_labels 
    global in_neighbors 
    global out_neighbors 
    global id_to_vertex_map
    # setup
    if assigned_labels is None:
        id_to_vertex_map = {id: vertex for vertex, id in node_id_to_num_id_map.items()}
        assigned_labels = {node_id: UNNASSIGNED_LABEL for node_id in node_id_to_num_id_map.keys()}
        graph_df = relationships.groupby([source_col_label]).agg({
                    target_col_label: lambda x: list(set([id_to_vertex_map[i] for i in x]))}
                 ).reset_index()
        graph_df[source_col_label] = graph_df[source_col_label].map(id_to_vertex_map)
        inv_graph_df = relationships.groupby([target_col_label]).agg({
                    source_col_label: lambda x: list(set([id_to_vertex_map[i] for i in x]))}
                 ).reset_index()
        inv_graph_df[target_col_label] = inv_graph_df[target_col_label].map(id_to_vertex_map)
        out_neighbors= {source: neighbors for source, neighbors in zip(graph_df[source_col_label], graph_df[target_col_label])}
        in_neighbors  = {source: neighbors for source, neighbors in zip(inv_graph_df[target_col_label], inv_graph_df[source_col_label])}
        #for source in graph_df[source_col_label]: 
        #    for target in graph_df[graph_df[source_col_label] == source].iloc[0][target_col_label]: 
        #        assert(relationships[(relationships[source_col_label] == node_id_to_num_id_map[source]) & (relationships[target_col_label] == node_id_to_num_id_map[target])].shape[0] == 1) 
        #for source in inv_graph_df[target_col_label]: 
        #    for target in inv_graph_df[inv_graph_df[target_col_label] == source].iloc[0][source_col_label]: 
        #        assert(relationships[(relationships[target_col_label] == node_id_to_num_id_map[source]) & (relationships[source_col_label] == node_id_to_num_id_map[target])].shape[0] == 1) 
    node_ids = full_features.iloc[query_train_id_Iquery_id][ entity_id_col_label]
    true_labels = y_true[query_train_id_Iquery_id]
    true_label_col = 'true_labels'
    count = pd.DataFrame({ entity_id_col_label:node_ids, true_label_col:true_labels})
    def count_labels(node_id, assigned_labels, in_neighbors, out_neighbors, d, visited=set()):
        if node_id in visited:
            return 0, 0
        visited.add(node_id)
        m0 = m1 = 0
        if count_conditional(node_id=node_id):
            m0= int(assigned_labels[node_id] == 0)
            m1= int(assigned_labels[node_id] == 1)
        if d != 0:
            for neighbor_set in [in_neighbors, out_neighbors]:
                if node_id in neighbor_set.keys():
                    for neighbor in neighbor_set[node_id]:
                            nm0, nm1 = count_labels(node_id=neighbor, assigned_labels=assigned_labels, in_neighbors=in_neighbors, out_neighbors=out_neighbors, d=d-1, visited=visited)
                            m0+=nm0
                            m1+=nm1
        return m0, m1


         
    count['counts'] = count.apply(lambda x: count_labels(node_id=x[ entity_id_col_label], assigned_labels=assigned_labels, in_neighbors=in_neighbors, out_neighbors=out_neighbors, d=depth), axis=1) 
    count['alpha(m1-m0)'] = count['counts'].apply(lambda x: error_prob_alpha*(x[1]-x[0]))
    count['error_prob'] = count.apply(lambda x: min(error_prob_max, error_prob_map[x[true_label_col]]+ (-1)**(x[true_label_col])*x['alpha(m1-m0)']) ,axis=1)
    
    uniform_sample = np.random.uniform(size=(query_train_id_Iquery_id.shape[0],1))
    choices = (uniform_sample<count['error_prob'].to_numpy().reshape(-1, 1)).astype(int).squeeze()
    zero_to_one_errors, one_to_zero_errors, zero_queries, one_queries = count_edits(choices, y_true[query_train_id_Iquery_id])
    y_revealed = (choices-y_true[query_train_id_Iquery_id])**2
    for i, q in enumerate(query_train_id_Iquery_id):
        assigned_labels[id_to_vertex_map[q]] = y_revealed[i]
    return y_revealed, zero_queries, one_queries, zero_to_one_errors, one_to_zero_errors, choices.sum(), full_features[ entity_id_col_label].iloc[query_train_id_Iquery_id], count['error_prob'].to_numpy().reshape(-1).tolist(), np.argwhere(choices == 1).reshape(-1).tolist()


def active_learning_oracle_nonuniform_feature_functional(y_true, query_train_id_Iquery_id, entity_id_col_label, full_features, **kwargs):
     error_prob_func = error_prob_feature_functional_map[kwargs['active_learning_oracle_error_prob_func']]
     error_prob_scaler = kwargs['active_learning_oracle_error_prob_func_scaler']
     error_prob_constant = kwargs['active_learning_oracle_error_prob_func_constant']
     error_prob_feature = kwargs['active_learning_oracle_error_prob_feature']
     error_prob_max = kwargs['active_learning_oracle_error_prob_func_max']
     error_prob_min = kwargs['active_learning_oracle_error_prob_func_min']
     features = full_features
     feature_col = features[error_prob_feature]
     global persistent_error_prob_array
     if persistent_error_prob_array is None:
         persistent_error_prob_array  = error_prob_func(feature_col, error_prob_scaler, error_prob_constant, error_prob_max, error_prob_min)
     error_prob_array = persistent_error_prob_array[query_train_id_Iquery_id]
     uniform_sample = np.random.uniform(size=(query_train_id_Iquery_id.shape[0],1))
     choices = (uniform_sample<error_prob_array).astype(int).squeeze()
     zero_to_one_errors, one_to_zero_errors, zero_queries, one_queries = count_edits(choices, y_true[query_train_id_Iquery_id])
     y_revealed = (choices-y_true[query_train_id_Iquery_id])**2
     return y_revealed, zero_queries, one_queries, zero_to_one_errors, one_to_zero_errors, choices.sum(), full_features[ entity_id_col_label].iloc[query_train_id_Iquery_id], error_prob_array.reshape(-1).tolist(), np.argwhere(choices == 1).reshape(-1).tolist()
def active_learning_oracle_nonuniform_feature_bins(y_true, query_train_id_Iquery_id, entity_id_col_label, full_features, **kwargs):
     error_prob_map = kwargs['active_learning_oracle_error_prob_map']
     error_prob_feature = kwargs['active_learning_oracle_error_prob_feature']
     features = kwargs['full_features']
     feature_col = features[error_prob_feature]
     values = feature_col.iloc[query_train_id_Iquery_id]
     if 'min' not in error_prob_map.keys():
         raise ValueError("The error probability map must contain the value used from max-highest bin and min-lowest bin")
     bins_values = [error_prob_map['min']]
     bins = []
     for key in sorted([k for k in error_prob_map.keys() if k != 'max' and k !='min']):
         bins.append(key)
         bins_values.append(error_prob_map[key])
     bins_values = np.array(bins_values)
     error_prob_bins = np.digitize(values,bins=bins)
     #error_prob_array = np.array([bins[i] for i in error_prob_bins])
     error_prob_array = bins_values[error_prob_bins].reshape(-1,1)
     uniform_sample = np.random.uniform(size=(query_train_id_Iquery_id.shape[0],1))
     choices = (uniform_sample<error_prob_array).astype(int).squeeze()
     zero_to_one_errors, one_to_zero_errors, zero_queries, one_queries = count_edits(choices, y_true[query_train_id_Iquery_id])
     y_revealed = (choices-y_true[query_train_id_Iquery_id])**2
     return y_revealed, zero_queries, one_queries, zero_to_one_errors, one_to_zero_errors, choices.sum(), full_features[ entity_id_col_label].iloc[query_train_id_Iquery_id], error_prob_array.reshape(-1).tolist(), np.argwhere(choices == 1).reshape(-1).tolist()

def active_learning_oracle_nonuniform_label(y_true, query_train_id_Iquery_id, entity_id_col_label, full_features, **kwargs):
     error_prob_map = kwargs['active_learning_oracle_error_prob_map']
     f = np.vectorize(lambda x: error_prob_map.get(x,x))
     error_prob_array = f(y_true[query_train_id_Iquery_id])
     error_prob_array.resize((query_train_id_Iquery_id.shape[0], 1))
     uniform_sample = np.random.uniform(size=(query_train_id_Iquery_id.shape[0],1))
     choices = (uniform_sample<error_prob_array).astype(int).squeeze()
     zero_to_one_errors, one_to_zero_errors, zero_queries, one_queries = count_edits(choices, y_true[query_train_id_Iquery_id])
     y_revealed = (choices-y_true[query_train_id_Iquery_id])**2
     return y_revealed, zero_queries, one_queries, zero_to_one_errors, one_to_zero_errors, choices.sum(), full_features[ entity_id_col_label].iloc[query_train_id_Iquery_id], error_prob_array.reshape(-1).tolist(), np.argwhere(choices == 1).reshape(-1).tolist()
def active_learning_oracle_uniform(y_true, query_train_id_Iquery_id, entity_id_col_label, full_features, **kwargs):
     error_prob = kwargs['active_learning_oracle_error_prob']
     uniform_sample = np.random.uniform(size=(query_train_id_Iquery_id.shape[0],1))
     choices = (uniform_sample<error_prob).astype(int).squeeze()
     zero_to_one_errors, one_to_zero_errors, zero_queries, one_queries = count_edits(choices, y_true[query_train_id_Iquery_id])
     y_revealed = (choices-y_true[query_train_id_Iquery_id])**2
     return y_revealed, zero_queries, one_queries, zero_to_one_errors, one_to_zero_errors, choices.sum(), full_features[ entity_id_col_label].iloc[query_train_id_Iquery_id], [error_prob] * query_train_id.shape[0], np.argwhere(choices == 1).reshape(-1).tolist()
    
class USPlusGNNTakeTwo:
    def __init__(self, random_state):
        self.random_state = random_state
        if not isinstance(self.random_state, np.random.RandomState):
            self.random_state = np.random.RandomState(self.random_state)
        self.us = UncertaintySampling(method='entropy', random_state=self.random_state)
        self.train_applied_cost = None

    def query(self, X, y, batch_size, candidate_train_id_list_Icand_id, **kwargs):
        #relationships = kwargs['relationships']
        #source_col = kwargs['source_col_label']
        #target_col = kwargs['target_col_label']
        data_df_Inum_id = kwargs['data_df_Inum_id']
        #std_cols_names = kwargs['gnn_features_std']
        #sub_features = kwargs['gnn_features_std']
        #directed = kwargs['directed']
        #labels_df_Inum_id = kwargs['labels_df_full']
        #methods = kwargs['methods']
        vectorization_functions = kwargs['vectorization_functions']
        active_learning_cost_func = vectorization_functions[kwargs['vectorization_function']]
        active_learning_cost_feature = kwargs['active_learning_cost_feature']
        #gnn_features_df_Inum_id = data_df_Inum_id[sub_features].copy()
        #if len(std_cols_names) > 0:
        #    gnn_features_df_Inum_id[std_cols_names] = StandardScaler().fit_transform(gnn_features_df_Inum_id[std_cols_names])
        #data = Data(edge_index=torch.tensor(relationships[[source_col,target_col]].to_numpy().T), x=torch.tensor(gnn_features_df_Inum_id[sub_features].to_numpy(), dtype=torch.float), y=torch.tensor(labels_df_Inum_id))
        ## Standardize features
        #if not directed:
        #    data.edge_index = to_undirected(data.edge_index)
        #detector =methods[kwargs['gnn_model_name']](gpu=0, verbose=0)
        #detector.fit(data)
        #pred, score, prob = detector.predict(
        #        data,
        #        return_pred=True,
        #        return_prob=True,
        #        return_score=True)
        score = data_df_Inum_id[active_learning_cost_feature].to_numpy()[kwargs['train_idxes']]
        vec_func = np.vectorize(active_learning_cost_func)
        applied_cost = vec_func(score)
            #self.train_applied_cost = applied_cost[kwargs['train_idxes']]
        query_train_id_Iquery_id =self.us.query(X=X, y=y, clf=kwargs['clf'], batch_size=batch_size, candidates=candidate_train_id_list_Icand_id, fit_clf=kwargs['fit_clf'], utility_weight=applied_cost)
        return query_train_id_Iquery_id 

class US:
    def __init__(self, random_state):
        self.random_state = random_state
        if not isinstance(self.random_state, np.random.RandomState):
            self.random_state = np.random.RandomState(self.random_state)
        self.us = UncertaintySampling(method='entropy', random_state=self.random_state)

    def query(self, X, y, batch_size, candidate_train_id_list_Icand_id, **kwargs):
        query_train_id_Iquery_id =self.us.query(X=X, y=y, clf=kwargs['clf'], batch_size=batch_size, candidates=candidate_train_id_list_Icand_id, fit_clf=kwargs['fit_clf'], utility_weight=kwargs['utility_weight'])
        return query_train_id_Iquery_id 
class USPlusGNNScores:
    def __init__(self, random_state):
        self.random_state = random_state
        if not isinstance(self.random_state, np.random.RandomState):
            self.random_state = np.random.RandomState(self.random_state)
        self.us = UncertaintySampling(method='entropy', random_state=self.random_state)
        self.scores = None

    def query(self, X, y, batch_size, candidate_train_id_list_Icand_id, **kwargs):
        if self.scores is None:
            gnn_features_std = kwargs['gnn_features_std']
            gnn_features_num = kwargs['gnn_features_num']
            gnn_features_ohe = kwargs['gnn_features_ohe']
            gnn_features = gnn_features_std+gnn_features_num+gnn_features_ohe
            data_df_Inum_id = kwargs['data_df_Inum_id']
            relationships = kwargs['relationships']
            source_col_label = kwargs['source_col_label']
            target_col_label = kwargs['target_col_label']
            directed = kwargs['directed']
            gnn_features_df_Inum_id = data_df_Inum_id[gnn_features].copy()
            if len(gnn_features_std) > 0:
                gnn_features_df_Inum_id[gnn_features_std] = StandardScaler().fit_transform(gnn_features_df_Inum_id[gnn_features_std])
            pyg_graph = Data(edge_index=torch.tensor(relationships[[source_col_label,target_col_label]].to_numpy().T), x=torch.tensor(gnn_features_df_Inum_id[gnn_features].to_numpy(), dtype=torch.float), y=torch.tensor(kwargs['labels_df_full']))
            # Standardize features
            if not directed:
                pyg_graph.edge_index = to_undirected(pyg_graph.edge_index)
            gnn_model=methods[kwargs['gnn_model_name']](gpu=0, verbose=0)
            gnn_model.fit(pyg_graph)
            pred, score, prob = gnn_model.predict(
                    pyg_graph,
                    return_pred=True,
                    return_prob=True,
                    return_score=True)
            score_df = pd.DataFrame(score, columns=['score'])
            train_score = score_df['score'] 
            self.scores = train_score.apply(active_learning_cost_func_types[kwargs['vectorization_function']]).to_numpy()
        query_train_id_Iquery_id =self.us.query(X=X, y=y, clf=kwargs['clf'], batch_size=batch_size, candidates=candidate_train_id_list_Icand_id, fit_clf=kwargs['fit_clf'], utility_weight=self.scores[kwargs['X_train_num_id_Itrain_id']])
        return query_train_id_Iquery_id 
class USPlusGNN:
    def __init__(self, random_state):
        self.random_state = random_state
        if not isinstance(self.random_state, np.random.RandomState):
            self.random_state = np.random.RandomState(self.random_state)
        self.us = UncertaintySampling(method='entropy', random_state=self.random_state)
        self.probs = None

    def query(self, X, y, batch_size, candidate_train_id_list_Icand_id, **kwargs):
        if self.probs is None:
            gnn_features_std = kwargs['gnn_features_std']
            gnn_features_num = kwargs['gnn_features_num']
            gnn_features_ohe = kwargs['gnn_features_ohe']
            gnn_features = gnn_features_std+gnn_features_num+gnn_features_ohe
            data_df_Inum_id = kwargs['data_df_Inum_id']
            relationships = kwargs['relationships']
            source_col_label = kwargs['source_col_label']
            target_col_label = kwargs['target_col_label']
            directed = kwargs['directed']
            gnn_features_df_Inum_id = data_df_Inum_id[gnn_features].copy()
            if len(gnn_features_std) > 0:
                gnn_features_df_Inum_id[gnn_features_std] = StandardScaler().fit_transform(gnn_features_df_Inum_id[gnn_features_std])
            pyg_graph = Data(edge_index=torch.tensor(relationships[[source_col_label,target_col_label]].to_numpy().T), x=torch.tensor(gnn_features_df_Inum_id[gnn_features].to_numpy(), dtype=torch.float), y=torch.tensor(kwargs['labels_df_full']))
            # Standardize features
            if not directed:
                pyg_graph.edge_index = to_undirected(pyg_graph.edge_index)
            gnn_model=methods[kwargs['gnn_model_name']](gpu=0, verbose=0)
            gnn_model.fit(pyg_graph)
            pred, score, prob = gnn_model.predict(
                    pyg_graph,
                    return_pred=True,
                    return_prob=True,
                    return_score=True)
            prob_df = pd.DataFrame(prob, columns=['prob'])
            train_probs = prob_df['prob'] 
            self.probs = train_probs.apply(active_learning_cost_func_types[kwargs['vectorization_function']]).to_numpy()
        query_train_id_Iquery_id =self.us.query(X=X, y=y, clf=kwargs['clf'], batch_size=batch_size, candidates=candidate_train_id_list_Icand_id, fit_clf=kwargs['fit_clf'], utility_weight=self.probs[kwargs['X_train_num_id_Itrain_id']])
        return query_train_id_Iquery_id 

class RandomSampler:
    def __init__(self, random_state):
        self.random_state = random_state
        if not isinstance(self.random_state, np.random.RandomState):
            self.random_state = np.random.RandomState(self.random_state)

    def query(self, X, y, batch_size, candidate_train_id_list_Icand_id, **kwargs):
        query_train_id_Iquery_id = self.random_state.choice(candidate_train_id_list_Icand_id, size=min(batch_size,len(candidate_train_id_list_Icand_id)), replace=False)
        return query_train_id_Iquery_id 
def select_idx(arr, idx):
    """Compact version for quick use"""
    import numpy as np
    
    if arr.ndim == 1:
        return arr[idx]
    elif arr.ndim == 2:
        return arr[idx, :]
    else:
        raise ValueError(f"Only 1D/2D arrays supported, got {arr.ndim}D")

def get_count_pairs(array, ascending=False):
    counts = np.unique(array, return_counts=True)
    value_count_pairs = [(value, count) for value, count in zip(counts[0], counts[1])]
    value_count_pairs = sorted(value_count_pairs, reverse=not ascending)
    return value_count_pairs
class AlfNetHeirarchical:
    def __init__(self, random_state):
        self.random_state = random_state
        if not isinstance(self.random_state, np.random.RandomState):
            self.random_state = np.random.RandomState(self.random_state)
        self.us = UncertaintySampling(method='entropy', random_state=self.random_state)
        self.initialized = False
        self.done_first_iteration = False

    def query(self, X, y, batch_size, candidate_train_id_list_Icand_id, **kwargs):
        if not self.initialized:
            self.initialized = True
            self.membership_Inum_id = np.array(kwargs['cluster_membership_Inum_id']) # The index here is the numID of the node
            self.num_id_to_train_id = {num_id: train_id for train_id, num_id in enumerate(kwargs['X_train_num_id_Itrain_id'])}
            self.num_id_in_train = set(self.num_id_to_train_id .keys())
            self.num_nodes = self.membership_Inum_id.shape[0]
            self.clusters = set(self.membership_Inum_id)
            self.membership_num_id_sets = {cluster: set() for cluster in self.clusters} # These sets contains the number IDs of train and test ndes
            for num_id, cluster in enumerate(self.membership_Inum_id):
                self.membership_num_id_sets[cluster].add(num_id)
            self.cluster_sizes = {cluster:len(self.membership_num_id_sets[cluster]) for cluster in self.clusters}
            self.biggest_cluster = sorted([(c, size) for c, size in self.cluster_sizes.items()], key=lambda x: x[1], reverse=True)[0][0]
        if len(candidate_train_id_list_Icand_id) <= batch_size:
            return candidate_train_id_list_Icand_id
        candidate_train_id_set = set(candidate_train_id_list_Icand_id)
        cluster_train_id_lists = {cluster: np.array([self.num_id_to_train_id[num_id] for num_id in self.membership_num_id_sets[cluster] if num_id in self.num_id_in_train and self.num_id_to_train_id[num_id] in candidate_train_id_set]) for cluster in self.clusters}
        cluster_train_id_lists = {cluster: cluster_list for cluster, cluster_list in cluster_train_id_lists.items() if cluster_list.shape[0] > 0}
        populated_clusters = list(cluster_train_id_lists.keys())
        def check_key(key):
            return key in kwargs.keys() and kwargs[key]
        sample_clusters = check_key('sample_clusters')
        use_majority_voting = check_key('use_majority_voting')
        if not self.done_first_iteration:
            self.done_first_iteration = True 
            query_train_id_Iquery_id = []
            # Pick clusters# stores, for each cluster, the number of training nodes in that cluster
            if batch_size>=len(populated_clusters):
                #if there less clusters than batch size, pick proportionally from each cluster
                pick_sizes = {c: int(batch_size*(cluster_train_id_lists[c].shape[0]/sum([cluster_train_id_lists[cluster].shape[0] for cluster in populated_clusters]))) for c in populated_clusters}
                if sum([v for v in pick_sizes.values()]) < batch_size:
                    c = 0
                    while sum([v for v in pick_sizes.values()]) < batch_size:
                        selected_cluster = populated_clusters[c]
                        if pick_sizes[selected_cluster] < cluster_train_id_lists[selected_cluster].shape[0]:
                            pick_sizes[selected_cluster]+=1
                        c = (c+1)%len(populated_clusters)

            else:
                pick_sizes = {c: 1 for c in self.random_state.choice([i for i in populated_clusters], replace=False, size=batch_size)}
            for cluster, num_choices in pick_sizes.items():
                query_train_id_Iquery_id.extend(self.random_state.choice(cluster_train_id_lists[cluster], size = num_choices, replace=False))
            query_train_id_Iquery_id = np.array(query_train_id_Iquery_id)
        else:
            # For each cluster, find the class portions of that cluster based on the true labels
            y_preds_Icand_id = []
            y_probs_Icand_id = []
            if use_majority_voting or sample_clusters:
                node_clusters_Itrain_id = self.membership_Inum_id[kwargs['X_train_num_id_Itrain_id']]
                node_clusters_Icand_id = node_clusters_Itrain_id[candidate_train_id_list_Icand_id]
                majority_label = {cluster : [0 for _ in range(kwargs['num_classes'])] for cluster in self.clusters}
                y_revealed_train_id_Irev_id = np.argwhere(~np.isnan(y))
                y_revealed_classes_Irev_id = y[y_revealed_train_id_Irev_id].flatten().astype(int)
                y_revealed_num_id_Irev_id = np.array(kwargs['X_train_num_id_Itrain_id'])[y_revealed_train_id_Irev_id].flatten()
                for num_id, cl in zip(y_revealed_num_id_Irev_id , y_revealed_classes_Irev_id):
                    majority_label[self.membership_Inum_id[num_id]][cl]+=1
                majority_label_proportions = {cluster: [0 if sum(total) == 0 else total[cl]/sum(total) for cl in range(kwargs['num_classes'])] for cluster, total in majority_label.items()}
            if use_majority_voting:
                
                y_mc_cand_prob_Icand_id = np.array([majority_label_proportions[cluster] for cluster in node_clusters_Icand_id])
                y_mc_cand_pred_Icand_id = np.argmax(y_mc_cand_prob_Icand_id, axis=1)
                y_preds_Icand_id.append(y_mc_cand_pred_Icand_id)
                y_probs_Icand_id.append(y_mc_cand_prob_Icand_id)
            # Classify all the candidate_train_id_list_Icand_id using all the classifiers passed
            if kwargs['fit_clf']:
                co_clf = clone(kwargs['clf']).fit(X, y)
                cc_clf = clone(kwargs['cc_clf']).fit(kwargs['X_cc_train'], y)
            else:
                co_clf = kwargs['clf']
                cc_clf = kwargs['cc_clf']
            X_co_cand_Icand_id = X[candidate_train_id_list_Icand_id]
            X_cc_cand_Icand_id = kwargs['X_cc_train'][candidate_train_id_list_Icand_id]
            y_co_cand_pred_Icand_id = co_clf.predict(X_co_cand_Icand_id) 
            y_cc_cand_pred_Icand_id = cc_clf.predict(X_cc_cand_Icand_id) 
            y_co_cand_prob_Icand_id = co_clf.predict_proba(X_co_cand_Icand_id) 
            y_cc_cand_prob_Icand_id = cc_clf.predict_proba(X_cc_cand_Icand_id) 
            y_preds_Icand_id.append(y_cc_cand_pred_Icand_id)
            y_probs_Icand_id.append(y_cc_cand_prob_Icand_id)
            y_preds_Icand_id.append(y_co_cand_pred_Icand_id)
            y_probs_Icand_id.append(y_co_cand_prob_Icand_id)
            # Come up with a disagreement score for each node
            disagreement_rankings_Icand_id = get_disagreement_ranking(y_preds_Icand_id, y_probs_Icand_id, kwargs['num_classes'])
            disagreement_rankings_counts = get_count_pairs(disagreement_rankings_Icand_id, ascending=False)
            for r, (rank_value, num_candidates_of_rank) in enumerate(disagreement_rankings_counts):
                kwargs['cycle_log'][f'rank_{r}'] = float(rank_value)
                kwargs['cycle_log'][f'rank_{r}_num_candidates'] = int(num_candidates_of_rank)
            remaining_samples = batch_size
            disgreement_function = disagreement_functions[kwargs['disagreement_function']]
            rank = 0
            candidate_ids = []
            while remaining_samples > 0 and rank < len(disagreement_rankings_counts):
                rank_value, num_candidates_of_rank = disagreement_rankings_counts[rank] 
                candidate_id_of_this_rank_Irank_id = np.argwhere(disagreement_rankings_Icand_id == rank_value).flatten()
                if num_candidates_of_rank <= remaining_samples:
                    candidate_ids.extend(candidate_id_of_this_rank_Irank_id.tolist())
                    remaining_samples-= num_candidates_of_rank
                else:
                    # calculate disagreement of these samples alone
                    disagreement_scores_Irank_id = disgreement_function ( [select_idx(a,candidate_id_of_this_rank_Irank_id) for a in y_preds_Icand_id], [select_idx(a,candidate_id_of_this_rank_Irank_id) for a in y_probs_Icand_id], kwargs['num_classes'], **kwargs)
                    if sample_clusters:
                        sorted_disagreement_scores_rank_ids = np.argsort(disagreement_scores_Irank_id)
                        cluster_id_for_rank_Irank_id = node_clusters_Icand_id[candidate_id_of_this_rank_Irank_id]
                        clusters_in_rank = set(np.unique(cluster_id_for_rank_Irank_id).tolist())
                        rank_ids_per_cluster = {cluster: np.argwhere(cluster_id_for_rank_Irank_id == cluster).flatten() for cluster in clusters_in_rank}
                        cluster_sum_disagreemenet = {cluster: disagreement_scores_Irank_id[rank_ids_per_cluster[cluster]].sum() for cluster in clusters_in_rank}
                        cluster_num_revealed = {cluster: sum(majority_label[cluster]) for cluster in clusters_in_rank}
                        disagreemenet_scores_scaled_per_cluster = [(cluster_sum_disagreemenet[cluster]/max(cluster_num_revealed[cluster],1), cluster) for cluster in clusters_in_rank]
                        candidate_id_per_cluster_sorted_by_disagreement = {}
                        for cluster in clusters_in_rank:
                            
                            # Get indices for this cluster
                            cluster_rank_ids_Icluster_id = rank_ids_per_cluster[cluster]
                            
                            # Get the disagreement scores for this cluster
                            cluster_scores_Icluster_id = disagreement_scores_Irank_id[cluster_rank_ids_Icluster_id]
                            
                            # Get the sort order (descending)
                            sorted_cluster_ids = np.argsort(cluster_scores_Icluster_id)[::-1]
                            
                            # Apply sort order to the cluster's rank indices
                            sorted_cluster_rank_ids = cluster_rank_ids_Icluster_id[sorted_cluster_ids ]
                            
                            # Map to candidate IDs
                            candidate_id_per_cluster_sorted_by_disagreement[cluster] = candidate_id_of_this_rank_Irank_id[sorted_cluster_rank_ids]
                        top_clusters = None
                        if sum([s for s, _ in disagreemenet_scores_scaled_per_cluster]) == 0:
                            self.random_state.shuffle(disagreemenet_scores_scaled_per_cluster)
                            top_clusters = disagreemenet_scores_scaled_per_cluster
                        else:
                            # sort the list of [(scaled disagreement for cluster, cluster)] based on scored
                            top_clusters = sorted(disagreemenet_scores_scaled_per_cluster, key=lambda p: p[0], reverse=True)
                            # select the top batch_size clusters in terms of scores up 
                        selected_top_clusters = top_clusters[:remaining_samples]

                            ## design decision: when there are less clusters than batch size, first, I oversample the top clusters based on their scaled scores. If that isn't enough, I sample one additional sample from each cluster after the top one
                            # find the portion of each top cluster from the batch (will be used if there are less clusters than batch size)
                        choices_per_cluster = {}
                        # Default case: there are more populated clusters than the batch size -- take the top disagreement from each cluster 
                        if remaining_samples <= len(clusters_in_rank):
                            choices_per_cluster = {cl: 1 for _, cl in selected_top_clusters}
                        else:
                            # there are less clusters than needed batch size. I NEED TO DOUBLE DIP AND CANT ADD MORE CLUSTERS
                            sum_top_clusters_disagreemenet_scores =sum([disagreemenet_score_scaled for disagreemenet_score_scaled, cluster in selected_top_clusters]) 
                            # If none of the clusters have non-zero disgreemenet scores, start them all with 1 node and then increase until you get the desired batch
                            if sum_top_clusters_disagreemenet_scores == 0:
                                choices_per_cluster = {cl: 1 for _, cl in selected_top_clusters}
                            else:
                                # If there are clusters with non-zero disagreement scores, have those provide samples proportional to their scores
                                for disagreemenet_scores_scaled, cluster in selected_top_clusters:
                                    scaled_number_of_nodes = int(remaining_samples*disagreemenet_scores_scaled/sum_top_clusters_disagreemenet_scores)
                                    choices_per_cluster[cluster] = min(scaled_number_of_nodes, (cluster_id_for_rank_Irank_id == cluster).sum())
                            
                            i = 0
                            while sum(choices_per_cluster.values()) < remaining_samples:
                                cluster = selected_top_clusters[i][1]
                                max_available = len(candidate_id_per_cluster_sorted_by_disagreement[cluster])
                                choices_per_cluster[cluster] = min(choices_per_cluster[cluster]+1, max_available)
                                i = (i+1)%len(selected_top_clusters)
                        for cluster, choices in choices_per_cluster.items():
                            candidate_ids.extend(candidate_id_per_cluster_sorted_by_disagreement[cluster][:choices].tolist())
                        remaining_samples-= sum(choices_per_cluster.values())
                        #candidate_ids = np.concatenate(candidate_per_cluster)
                    else:
                        disagreement_probs_Irank_id = disagreement_scores_Irank_id/disagreement_scores_Irank_id.sum() if disagreement_scores_Irank_id.sum()>0 else np.full(disagreement_scores_Irank_id.shape, 1/disagreement_scores_Irank_id.shape[0])
                        assert((disagreement_probs_Irank_id<0).sum() == 0)
                        # candidate_train_id_list_Icand_id is an array containing the locations of candidate_train_id_list_Icand_id in the X matrix
                        # candidate_idx is the index of the selected candidate_train_id_list_Icand_id in the candidate array
                        non_zero_probs_rank_ids = np.argwhere(disagreement_probs_Irank_id > 0)
                        zero_probs_rank_ids = np.argwhere(disagreement_probs_Irank_id == 0)
                        if non_zero_probs_rank_ids.shape[0] < remaining_samples:
                            rank_ids = np.concatenate([non_zero_probs_rank_ids.flatten(),
                                self.random_state.choice(zero_probs_rank_ids.flatten(), size=min(remaining_samples-non_zero_probs_rank_ids.shape[0], zero_probs_rank_ids.shape[0]), replace=False)]).tolist()
                            new_candidate_ids = candidate_id_of_this_rank_Irank_id[rank_ids]
                        else:
                            new_candidate_ids = self.random_state.choice(candidate_id_of_this_rank_Irank_id, size=min(remaining_samples, candidate_id_of_this_rank_Irank_id.shape[0]), p = disagreement_probs_Irank_id, replace=False)
                        remaining_samples -= new_candidate_ids.shape[0]
                        candidate_ids.extend(new_candidate_ids.tolist())
                rank+=1
            query_train_id_Iquery_id = np.array(candidate_train_id_list_Icand_id)[candidate_ids]


        assert(query_train_id_Iquery_id.shape[0]<=batch_size)
        return query_train_id_Iquery_id
class AlfNet:
    def __init__(self, random_state):
        self.random_state = random_state
        if not isinstance(self.random_state, np.random.RandomState):
            self.random_state = np.random.RandomState(self.random_state)
        self.us = UncertaintySampling(method='entropy', random_state=self.random_state)
        self.initialized = False
        self.done_first_iteration = False

    def query(self, X, y, batch_size, candidate_train_id_list_Icand_id, **kwargs):
        if not self.initialized:
            self.initialized = True
            self.membership_Inum_id = np.array(kwargs['cluster_membership_Inum_id']) # The index here is the numID of the node
            self.num_id_to_train_id = {num_id: train_id for train_id, num_id in enumerate(kwargs['X_train_num_id_Itrain_id'])}
            self.num_id_in_train = set(self.num_id_to_train_id .keys())
            self.num_nodes = self.membership_Inum_id.shape[0]
            self.clusters = set(self.membership_Inum_id)
            self.membership_num_id_sets = {cluster: set() for cluster in self.clusters} # These sets contains the number IDs of train and test ndes
            for num_id, cluster in enumerate(self.membership_Inum_id):
                self.membership_num_id_sets[cluster].add(num_id)
            self.cluster_sizes = {cluster:len(self.membership_num_id_sets[cluster]) for cluster in self.clusters}
            self.biggest_cluster = sorted([(c, size) for c, size in self.cluster_sizes.items()], key=lambda x: x[1], reverse=True)[0][0]
        if len(candidate_train_id_list_Icand_id) <= batch_size:
            return candidate_train_id_list_Icand_id
        candidate_train_id_set = set(candidate_train_id_list_Icand_id)
        cluster_train_id_lists = {cluster: np.array([self.num_id_to_train_id[num_id] for num_id in self.membership_num_id_sets[cluster] if num_id in self.num_id_in_train and self.num_id_to_train_id[num_id] in candidate_train_id_set]) for cluster in self.clusters}
        cluster_train_id_lists = {cluster: cluster_list for cluster, cluster_list in cluster_train_id_lists.items() if cluster_list.shape[0] > 0}
        populated_clusters = list(cluster_train_id_lists.keys())
        def check_key(key):
            return key in kwargs.keys() and kwargs[key]
        sample_clusters = check_key('sample_clusters')
        use_majority_voting = check_key('use_majority_voting')
        if not self.done_first_iteration:
            self.done_first_iteration = True 
            query_train_id_Iquery_id = []
            # Pick clusters# stores, for each cluster, the number of training nodes in that cluster
            if batch_size>=len(populated_clusters):
                #if there less clusters than batch size, pick proportionally from each cluster
                pick_sizes = {c: int(batch_size*(cluster_train_id_lists[c].shape[0]/sum([cluster_train_id_lists[cluster].shape[0] for cluster in populated_clusters]))) for c in populated_clusters}
                if sum([v for v in pick_sizes.values()]) < batch_size:
                    c = 0
                    cluster_list = list(self.clusters)
                    while sum([v for v in pick_sizes.values()]) < batch_size:
                        selected_cluster = populated_clusters[c]
                        if pick_sizes[selected_cluster] < cluster_train_id_lists[selected_cluster].shape[0]:
                            pick_sizes[selected_cluster]+=1
                        c = (c+1)%len(populated_clusters)

            else:
                pick_sizes = {c: 1 for c in self.random_state.choice([i for i in populated_clusters], replace=False, size=batch_size)}
            for cluster, num_choices in pick_sizes.items():
                query_train_id_Iquery_id.extend(self.random_state.choice(cluster_train_id_lists[cluster], size = num_choices, replace=False))
            query_train_id_Iquery_id = np.array(query_train_id_Iquery_id)
        else:
            # For each cluster, find the class portions of that cluster based on the true labels
            y_preds_Icand_id = []
            y_probs_Icand_id = []
            if use_majority_voting or sample_clusters:
                node_clusters_Itrain_id = self.membership_Inum_id[kwargs['X_train_num_id_Itrain_id']]
                node_clusters_Icand_id = node_clusters_Itrain_id[candidate_train_id_list_Icand_id]
                majority_label = {cluster : [0 for _ in range(kwargs['num_classes'])] for cluster in self.clusters}
                y_revealed_train_id_Irev_id = np.argwhere(~np.isnan(y))
                y_revealed_classes_Irev_id = y[y_revealed_train_id_Irev_id].flatten().astype(int)
                y_revealed_num_id_Irev_id = np.array(kwargs['X_train_num_id_Itrain_id'])[y_revealed_train_id_Irev_id].flatten()
                for num_id, cl in zip(y_revealed_num_id_Irev_id , y_revealed_classes_Irev_id):
                    majority_label[self.membership_Inum_id[num_id]][cl]+=1
                majority_label_proportions = {cluster: [0 if sum(total) == 0 else total[cl]/sum(total) for cl in range(kwargs['num_classes'])] for cluster, total in majority_label.items()}
            if use_majority_voting:
                
                y_mc_cand_prob_Icand_id = np.array([majority_label_proportions[cluster] for cluster in node_clusters_Icand_id])
                y_mc_cand_pred_Icand_id = np.argmax(y_mc_cand_prob_Icand_id, axis=1)
                y_preds_Icand_id.append(y_mc_cand_pred_Icand_id)
                y_probs_Icand_id.append(y_mc_cand_prob_Icand_id)
            # Classify all the candidate_train_id_list_Icand_id using all the classifiers passed
            if kwargs['fit_clf']:
                co_clf = clone(kwargs['clf']).fit(X, y)
                cc_clf = clone(kwargs['cc_clf']).fit(kwargs['X_cc_train'], y)
            else:
                co_clf = kwargs['clf']
                cc_clf = kwargs['cc_clf']
            X_co_cand_Icand_id = X[candidate_train_id_list_Icand_id]
            X_cc_cand_Icand_id = kwargs['X_cc_train'][candidate_train_id_list_Icand_id]
            y_co_cand_pred_Icand_id = co_clf.predict(X_co_cand_Icand_id) 
            y_cc_cand_pred_Icand_id = cc_clf.predict(X_cc_cand_Icand_id) 
            y_co_cand_prob_Icand_id = co_clf.predict_proba(X_co_cand_Icand_id) 
            y_cc_cand_prob_Icand_id = cc_clf.predict_proba(X_cc_cand_Icand_id) 
            if 'print_co_cc_prob' in kwargs.keys():
                path=kwargs['print_co_cc_prob']
                num = len(os.listdir(path) )
                ndf = pd.DataFrame(np.hstack([y_cc_cand_prob_Icand_id, y_co_cand_prob_Icand_id]), columns=['cc'+str(i) for i in range(y_cc_cand_prob_Icand_id.shape[1])]+['co'+str(i) for i in range(y_co_cand_prob_Icand_id.shape[1])], index =np.array(kwargs['X_train_num_id_Itrain_id'])[candidate_train_id_list_Icand_id])
                ndf.index.name='num_id'
                new_file_path = os.path.join(path, str(num)+'.pt')
                ndf.to_pickle(new_file_path)
            y_preds_Icand_id.append(y_cc_cand_pred_Icand_id)
            y_probs_Icand_id.append(y_cc_cand_prob_Icand_id)
            y_preds_Icand_id.append(y_co_cand_pred_Icand_id)
            y_probs_Icand_id.append(y_co_cand_prob_Icand_id)
            # Come up with a disagreement score for each node
            disgreement_function = disagreement_functions[kwargs['disagreement_function']]
            disagreement_scores_Icand_id = disgreement_function (y_preds_Icand_id,y_probs_Icand_id, kwargs['num_classes'], **kwargs)
            ## LATER
            if sample_clusters:
                # Calculate the disagreement score per cluster
                    # The candidate nums of candidates in each cluster
                cand_ids_of_each_cluster = {cluster: np.argwhere(node_clusters_Icand_id == cluster) for cluster in populated_clusters}
                    # cluster: disagreemeent scores of all the candidates in the cluster
                disagreement_scores_per_cluster = {cluster: pd.DataFrame({'score': disagreement_scores_Icand_id[cand_ids_of_each_cluster[cluster]].flatten(), 'cand_id': cand_ids_of_each_cluster[cluster].flatten()}) for cluster in populated_clusters}
                disagreement_scores_per_cluster = {cluster: disagreement_scores_per_cluster[cluster].sort_values(by='score', ascending=False) for cluster in populated_clusters}
                #disagreement_scores_per_cluster = {cluster: np.sort(disagreement_scores_Icand_id[cand_ids_of_each_cluster[cluster]].flatten())[::-1].flatten() for cluster in populated_clusters}
                    # cluster: total disagreement
                disagreemenet_scores_summed_per_cluster = {cluster: disagreement_scores_per_cluster[cluster]['score'].sum() for cluster in populated_clusters}
                # Divide the disagreement score of each cluster by the number of nodes already in that cluster
                    # cluster: number of annotated nodes in that cluster
                cluster_num_revealed = {cluster: sum(majority_label[cluster]) for cluster in populated_clusters}
                    # [((total disagreement in cluster)/(number of annotated nodes in that cluster) , cluster)]
                disagreemenet_scores_scaled_per_cluster = [(disagreemenet_scores_summed_per_cluster[cluster]/max(1,cluster_num_revealed [cluster]), cluster) for cluster in populated_clusters]
                if 'print_cluster_disag_count' in kwargs.keys():
                    top_disagreement_score = disagreement_scores_Icand_id.max()
                    num_top_per_cluster = {cluster: [(scores == top_disagreement_score).sum(), disagreemenet_scores_scaled_per_cluster[cluster], scores.shape[0]] for cluster, scores in disagreement_scores_per_cluster.items()}
                    ndf = pd.DataFrame.from_dict(num_top_per_cluster, orient='index', columns=['num_top', 'cluster_score', 'cluster_size'])
                    path=kwargs['print_cluster_disag_count' ]
                    num = len(os.listdir(path) )
                    new_file_path = os.path.join(path, str(num)+'.pt')
                    ndf.to_pickle(new_file_path)

                top_clusters = None
                if sum([s for s, _ in disagreemenet_scores_scaled_per_cluster]) == 0:
                    self.random_state.shuffle(disagreemenet_scores_scaled_per_cluster)
                    top_clusters = disagreemenet_scores_scaled_per_cluster
                else:
                    # sort the list of [(scaled disagreement for cluster, cluster)] based on scored
                    top_clusters = sorted(disagreemenet_scores_scaled_per_cluster, key=lambda p: p[0], reverse=True)
                    # select the top batch_size clusters in terms of scores up 
                selected_top_clusters = top_clusters[:batch_size]

                    ## design decision: when there are less clusters than batch size, first, I oversample the top clusters based on their scaled scores. If that isn't enough, I sample one additional sample from each cluster after the top one
                    # find the portion of each top cluster from the batch (will be used if there are less clusters than batch size)
                choices_per_cluster = {}
                # Default case: there are more populated clusters than the batch size -- take the top disagreement from each cluster 
                if batch_size <= len(cluster_train_id_lists):
                    choices_per_cluster = {cl: 1 for _, cl in selected_top_clusters}
                else:
                    # there are less clusters than needed batch size. I NEED TO DOUBLE DIP AND CANT ADD MORE CLUSTERS
                    sum_top_clusters_disagreemenet_scores =sum([disagreemenet_score_scaled for disagreemenet_score_scaled, cluster in selected_top_clusters]) 
                    # If none of the clusters have non-zero disgreemenet scores, start them all with 1 node and then increase until you get the desired batch
                    if sum_top_clusters_disagreemenet_scores == 0:
                        choices_per_cluster = {cl: 1 for _, cl in selected_top_clusters}
                    else:
                        # If there are clusters with non-zero disagreement scores, have those provide samples proportional to their scores
                        for disagreemenet_scores_scaled, cluster in selected_top_clusters:
                            scaled_number_of_nodes = int(batch_size*disagreemenet_scores_scaled/sum_top_clusters_disagreemenet_scores)
                            choices_per_cluster[cluster] = min(scaled_number_of_nodes, cluster_train_id_lists[cluster].shape[0])
                    
                    i = 0
                    while sum(choices_per_cluster.values()) < batch_size:
                        cluster = selected_top_clusters[i][1]
                        choices_per_cluster[cluster] = min(choices_per_cluster[cluster]+1, cluster_train_id_lists[cluster].shape[0])
                        i = (i+1)%len(selected_top_clusters)
                candidate_ids = pd.concat([disagreement_scores_per_cluster[cluster]['cand_id'].iloc[:choices] for cluster, choices in choices_per_cluster.items()]).to_numpy()
                #candidate_ids = np.concatenate(candidate_per_cluster)
            else:
                if disagreement_scores_Icand_id.sum() == 0:
                    candidate_ids = self.random_state.choice(len(candidate_train_id_list_Icand_id), size=batch_size, replace=False)
                else:
                    disagreement_probs_Icand_id = disagreement_scores_Icand_id/disagreement_scores_Icand_id.sum()
                    assert((disagreement_probs_Icand_id<0).sum() == 0)
                    # candidate_train_id_list_Icand_id is an array containing the locations of candidate_train_id_list_Icand_id in the X matrix
                    # candidate_idx is the index of the selected candidate_train_id_list_Icand_id in the candidate array
                    non_zero_probs = np.argwhere(disagreement_probs_Icand_id > 0)
                    zero_probs = np.argwhere(disagreement_probs_Icand_id == 0)
                    if non_zero_probs.shape[0] < batch_size:
                        candidate_ids = np.concatenate([non_zero_probs.flatten(),
                            self.random_state.choice(zero_probs.flatten(), size=batch_size-non_zero_probs.shape[0], replace=False)])
                    else:
                        candidate_ids = self.random_state.choice(len(candidate_train_id_list_Icand_id), size=batch_size, p = disagreement_probs_Icand_id, replace=False)

            query_train_id_Iquery_id = np.array(candidate_train_id_list_Icand_id)[candidate_ids]

        assert(query_train_id_Iquery_id.shape[0]<=batch_size)
        return query_train_id_Iquery_id

import leidenalg


import igraph as ig
import leidenalg
import numpy as np
from typing import Dict, List, Optional, Tuple

class RecursiveModularityClustering:
    """
    Implements recursive clustering based on modularity optimization
    using the Leiden algorithm, following the approach described in the paper.
    
    This implementation correctly calculates modularity changes with respect
    to the original graph and handles small clusters by merging them with
    their most connected neighbors.
    """
    
    def __init__(self, min_cluster_size: int = 200, verbose: bool = True):
        """
        Initialize the clustering algorithm.
        
        Args:
            min_cluster_size: Minimum cluster size (θ in the paper)
            verbose: Whether to print progress information
        """
        self.min_cluster_size = min_cluster_size
        self.original_graph = None
        self.current_partition = None
        self.final_clusters = []
        self.verbose = verbose
        self.iteration = 0
        
    def fit(self, graph: ig.Graph) -> Dict[int, int]:
        """
        Perform recursive modularity clustering on the graph.
        
        Args:
            graph: igraph.Graph object
            
        Returns:
            Dictionary mapping node indices to cluster IDs
        """
        self.original_graph = graph
        n_nodes = graph.vcount()
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Starting Recursive Modularity Clustering")
            print(f"Graph: {n_nodes:,} nodes, {graph.ecount():,} edges")
            print(f"Minimum cluster size: {self.min_cluster_size}")
            print(f"{'='*60}\n")
        
        # Initialize with all nodes in one cluster
        self.current_partition = {0: list(range(n_nodes))}
        
        # Start recursive clustering
        clusters_to_process = [0]
        next_cluster_id = 1
        self.iteration = 0
        
        while clusters_to_process:
            cluster_id = clusters_to_process.pop(0)
            cluster_nodes = self.current_partition[cluster_id]
            self.iteration += 1
            
            # Skip if cluster is already at minimum size
            # Changed from <= to < to allow splitting of minimum-sized clusters
            if len(cluster_nodes) < self.min_cluster_size * 2:
                # Can't split into two clusters of at least min_size/2 each
                if self.verbose and self.iteration <= 20:  # Limit early skips reporting
                    print(f"  → Skipping cluster {cluster_id} (size {len(cluster_nodes)} < {self.min_cluster_size * 2})")
                continue
            
            if self.verbose:
                print(f"\nIteration {self.iteration}: Processing cluster {cluster_id} (size: {len(cluster_nodes):,})")
                print(f"  Queue: {len(clusters_to_process)} clusters remaining")
                print(f"  Current total: {len(self.current_partition)} clusters")
            
            # Try to split this cluster
            split_result = self._try_split_cluster(cluster_id, next_cluster_id)
            
            if split_result is not None:
                # Split was successful
                new_cluster_ids = split_result
                clusters_to_process.extend(new_cluster_ids)
                next_cluster_id = max(new_cluster_ids) + 1
                
                if self.verbose:
                    new_sizes = [len(self.current_partition[cid]) for cid in new_cluster_ids]
                    print(f"  ✓ Split successful: {len(new_cluster_ids)} new clusters")
                    print(f"    New cluster sizes: {new_sizes}")
            else:
                if self.verbose:
                    print(f"  ✗ Split not beneficial (no modularity improvement)")
        
        # Final summary
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Clustering Complete!")
            stats = self.get_cluster_statistics()
            print(f"Final clusters: {stats['n_clusters']}")
            print(f"Cluster sizes: min={stats['min_size']}, max={stats['max_size']}, "
                  f"mean={stats['mean_size']:.1f}, median={stats['median_size']:.1f}")
            print(f"Total iterations: {self.iteration}")
            print(f"{'='*60}\n")
        
        # Create final mapping
        final_mapping = {}
        for cluster_id, nodes in self.current_partition.items():
            for node in nodes:
                final_mapping[node] = cluster_id
                
        return final_mapping
    
    def _try_split_cluster(self, cluster_id: int, next_id: int) -> Optional[List[int]]:
        """
        Try to split a cluster if it improves overall modularity.
        Handles small clusters by merging them with their most connected neighbors.
        
        Args:
            cluster_id: ID of cluster to split
            next_id: Next available cluster ID
            
        Returns:
            List of new cluster IDs if split, None otherwise
        """
        cluster_nodes = self.current_partition[cluster_id]
        
        # Calculate current modularity of the entire partition
        current_modularity = self._calculate_partition_modularity()
        
        # Create subgraph and find partition
        subgraph = self.original_graph.subgraph(cluster_nodes)
        
        # Find partition of the subgraph
        sub_partition = leidenalg.find_partition(
            subgraph, 
            leidenalg.ModularityVertexPartition
        )
        
        # If only one community found, no split possible
        if len(sub_partition) <= 1:
            return None
        
        # Map communities back to original node indices
        communities = []
        for i in range(len(sub_partition)):
            community_nodes = [cluster_nodes[j] for j in sub_partition[i]]
            communities.append(community_nodes)
        
        # Check for small clusters before merging
        initial_sizes = [len(c) for c in communities]
        small_count = sum(1 for s in initial_sizes if s < self.min_cluster_size)
        
        if self.verbose and small_count > 0:
            print(f"    Found {small_count} small clusters in initial split: {initial_sizes}")
        
        # Handle small clusters by merging them
        communities = self._merge_small_clusters(communities)
        
        # Report merging results
        if self.verbose and small_count > 0:
            final_sizes = [len(c) for c in communities]
            print(f"    After merging: {len(communities)} clusters with sizes: {final_sizes}")
        
        # If after merging we're back to a single cluster, no split
        if len(communities) <= 1:
            return None
        
        # Create new partition with the split
        new_partition = self.current_partition.copy()
        del new_partition[cluster_id]
        
        # Add new subclusters
        new_cluster_ids = []
        for i, community in enumerate(communities):
            new_id = next_id + i
            new_partition[new_id] = community
            new_cluster_ids.append(new_id)
        
        # Calculate new modularity
        new_modularity = self._calculate_partition_modularity(new_partition)
        
        # Report modularity change
        if self.verbose:
            modularity_change = new_modularity - current_modularity
            print(f"    Modularity: {current_modularity:.6f} → {new_modularity:.6f} "
                  f"(Δ = {modularity_change:+.6f})")
        
        # Only split if modularity improves
        if new_modularity > current_modularity:
            self.current_partition = new_partition
            return new_cluster_ids
        else:
            return None
    
    def _merge_small_clusters(self, communities: List[List[int]]) -> List[List[int]]:
        """
        Merge clusters smaller than min_cluster_size with their most connected neighbors.
        
        Args:
            communities: List of node lists representing communities
            
        Returns:
            List of communities after merging small ones
        """
        # Identify small and large clusters
        small_clusters = []
        large_clusters = []
        
        for i, community in enumerate(communities):
            if len(community) < self.min_cluster_size:
                small_clusters.append(i)
            else:
                large_clusters.append(i)
        
        # If no small clusters, return as is
        if not small_clusters:
            return communities
        
        # If all clusters are small, merge them all into one
        # (this prevents infinite loops and handles edge cases)
        if not large_clusters:
            merged = []
            for community in communities:
                merged.extend(community)
            if self.verbose:
                print(f"      All {len(communities)} clusters are small - merging into one")
            return [merged]
        
        # Calculate inter-cluster edge weights
        cluster_connections = self._calculate_cluster_connections(communities)
        
        # Create a mapping for merging
        merge_mapping = {}
        merge_details = []  # For verbose output
        
        for small_idx in small_clusters:
            # Find the large cluster with the strongest connection
            best_large = None
            best_weight = -1
            
            for large_idx in large_clusters:
                # Get connection weight between small and large cluster
                weight = cluster_connections.get((min(small_idx, large_idx), 
                                                 max(small_idx, large_idx)), 0)
                if weight > best_weight:
                    best_weight = weight
                    best_large = large_idx
            
            # If no connections found, merge with the largest cluster
            if best_large is None or best_weight == 0:
                best_large = max(large_clusters, key=lambda idx: len(communities[idx]))
                merge_details.append(f"cluster {small_idx} (size {len(communities[small_idx])}) → "
                                   f"cluster {best_large} (no connections, largest)")
            else:
                merge_details.append(f"cluster {small_idx} (size {len(communities[small_idx])}) → "
                                   f"cluster {best_large} ({best_weight:.0f} edges)")
            
            merge_mapping[small_idx] = best_large
        
        # Report merging details if verbose
        if self.verbose and merge_details:
            print(f"      Merging {len(small_clusters)} small clusters:")
            for detail in merge_details[:3]:  # Show first 3 merges
                print(f"        - {detail}")
            if len(merge_details) > 3:
                print(f"        ... and {len(merge_details) - 3} more")
        
        # Perform the merging
        merged_communities = {}
        
        # Start with large clusters
        for large_idx in large_clusters:
            merged_communities[large_idx] = communities[large_idx].copy()
        
        # Add small clusters to their designated large clusters
        for small_idx, large_idx in merge_mapping.items():
            merged_communities[large_idx].extend(communities[small_idx])
        
        # Return as list
        return list(merged_communities.values())
    
    def _calculate_cluster_connections(self, communities: List[List[int]]) -> Dict[Tuple[int, int], float]:
        """
        Calculate the total edge weight between each pair of clusters.
        
        Args:
            communities: List of node lists representing communities
            
        Returns:
            Dictionary mapping (cluster_i, cluster_j) tuples to edge weights
            where i < j
        """
        connections = {}
        
        # Create a node-to-cluster mapping
        node_to_cluster = {}
        for cluster_idx, community in enumerate(communities):
            for node in community:
                node_to_cluster[node] = cluster_idx
        
        # Iterate through all edges in the original graph
        for edge in self.original_graph.es:
            source, target = edge.source, edge.target
            
            # Check if both nodes are in our communities
            if source in node_to_cluster and target in node_to_cluster:
                source_cluster = node_to_cluster[source]
                target_cluster = node_to_cluster[target]
                
                # Only count inter-cluster edges
                if source_cluster != target_cluster:
                    # Use canonical ordering (smaller index first)
                    key = (min(source_cluster, target_cluster), 
                          max(source_cluster, target_cluster))
                    
                    # Add edge weight (1 if unweighted)
                    weight = edge['weight'] if 'weight' in edge.attributes() else 1.0
                    connections[key] = connections.get(key, 0) + weight
        
        return connections
    
    def _calculate_partition_modularity(self, partition: Optional[Dict[int, List[int]]] = None) -> float:
        """
        Calculate modularity of a partition with respect to the original graph.
        
        Args:
            partition: Dictionary mapping cluster IDs to node lists.
                      If None, uses current_partition
            
        Returns:
            Modularity score
        """
        if partition is None:
            partition = self.current_partition
            
        # Create membership array
        membership = [0] * self.original_graph.vcount()
        
        # Map cluster IDs to consecutive integers for igraph
        cluster_mapping = {}
        for idx, (cluster_id, nodes) in enumerate(partition.items()):
            cluster_mapping[cluster_id] = idx
            for node in nodes:
                membership[node] = idx
        
        # Create VertexClustering and calculate modularity
        clustering = ig.VertexClustering(self.original_graph, membership)
        return clustering.modularity
    
    def get_cluster_sizes(self) -> List[int]:
        """Get the sizes of all final clusters."""
        return [len(nodes) for nodes in self.current_partition.values()]
    
    def get_cluster_statistics(self) -> Dict:
        """Get statistics about the clustering."""
        sizes = self.get_cluster_sizes()
        return {
            'n_clusters': len(self.current_partition),
            'mean_size': np.mean(sizes),
            'median_size': np.median(sizes),
            'min_size': np.min(sizes),
            'max_size': np.max(sizes),
            'std_size': np.std(sizes),
            'total_nodes': sum(sizes)
        }


def cluster_leiden_paper(relationships, data_df_Inum_id, source_col_label, target_col_label, directed, **kwargs):
    num_communities = kwargs['num_communities']
    g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed=False, use_vids=True)
    min_cluster_size = 2000 if 'min_cluster_size' not in kwargs else kwargs['min_cluster_size']
    partitioner = RecursiveModularityClustering(min_cluster_size=min_cluster_size)
    part_dict = partitioner.fit(g)
    assert(len(part_dict) == g.vcount())
    part = [part_dict[i] for i in range(len(part_dict))]
    return np.array(part)

def cluster_metis(relationships, data_df_Inum_id, source_col_label, target_col_label, directed, **kwargs):
    os.environ['METIS_DLL'] = os.environ['HOME']+'/.local/lib/libmetis.so'
    import metis
    num_communities = kwargs['num_communities']
    g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed=False, use_vids=True)
    csr = g.get_adjacency_sparse()
    n = data_df_Inum_id.shape[0]
    nvtxs = metis.idx_t(n)
    ncon = metis.idx_t(1)
    xadj = (metis.idx_t*(n+1))()
    for i, x in enumerate(csr.indptr):
        xadj[i] = x

    adjncy = (metis.idx_t*(2*xadj[n]))()
    for i, x in enumerate(csr.indices):
        adjncy[i] = x
    vwgt=None
    vsize=None
    adjwgt=None
    g_metis = metis.METIS_Graph(nvtxs, ncon, xadj, adjncy, vwgt, vsize, adjwgt)
    _, parts = metis.part_graph(g_metis , nparts=num_communities, recursive=True) 
    return np.array(parts)
def cluster_igraph(relationships, data_df_Inum_id, source_col_label, target_col_label, directed, **kwargs):
    g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]])
    num_communities = kwargs['num_communities']
    part = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition)
    print(np.unique(part.membership).shape[0], 'clusters')
    return part.membership
def single_cluster(relationships, data_df_Inum_id, source_col_label, target_col_label, directed, **kwargs):
    return [0]*data_df_Inum_id.shape[0]

def interm_mock(data_df_Inum_id, co_clf, y_revealed_Itrain_id, X_train_idx_Itrain_id, sub_features, **kwargs):
    y_true_Inum_id = kwargs['labels_df_Inum_id']
    # make these predictions a probabilistic function of the true labels
    error_prob = kwargs['mock_error_prob']
    error_indicator = (np.random.uniform(size=y_true_Inum_id.shape[0]) < error_prob).astype(int)
    return np.square(y_true_Inum_id-error_indicator)
def interm_label(data_df_Inum_id, co_clf, y_revealed_Itrain_id, X_train_idx_Itrain_id, sub_features, **kwargs):
    # all nodes (train and test) get a missing label initially
    y_interm_Inum_id = np.array([MISSING_LABEL for i in range(data_df_Inum_id.shape[0])] )
    for train_id, num_id in enumerate(X_train_idx_Itrain_id):
        y_interm_Inum_id[num_id] = y_revealed_Itrain_id[train_id]
    num_id_missing_labels = np.argwhere(np.isnan(y_interm_Inum_id))
    predictions = co_clf.predict(data_df_Inum_id.loc[num_id_missing_labels.flatten(), sub_features])
    y_interm_Inum_id[num_id_missing_labels.flatten()] = predictions
    return y_interm_Inum_id
def interm_prob(data_df_Inum_id, co_clf, y_revealed_Itrain_id, X_train_idx_Itrain_id, sub_features, **kwargs):
    # all nodes (train and test) get a missing label initially
    y_interm_Inum_id = np.array([MISSING_LABEL for i in range(data_df_Inum_id.shape[0])] )
    for train_id, num_id in enumerate(X_train_idx_Itrain_id):
        y_interm_Inum_id[num_id] = y_revealed_Itrain_id[train_id]
    num_id_missing_labels  = np.argwhere(np.isnan(y_interm_Inum_id)).flatten()
    predictions = co_clf.predict_proba(data_df_Inum_id.loc[num_id_missing_labels, sub_features])
    y_interm_Inum_id[num_id_missing_labels] = predictions[:, 1]
    return y_interm_Inum_id
#feature_map = None
#csr = None
#def interm_label_scaled(data_df_Inum_id, co_clf, y_revealed_Itrain_id, X_train_idx_Itrain_id, sub_features, **kwargs):
#    global feature_map
#    global csr
#    feat = kwargs['scaling_feature']
#    if feature_map is None:
#        feature_map = {num_id: value for num_id, value in enumerate(data_df_Inum_id[feat])}
#
#        g = igraph.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed=False, use_vids=True)
#        csr = g.get_adjacency_sparse()
#
#    source_col_label = kwargs['source_col_label']
#    target_col_label = kwargs['target_col_label']
#    # all nodes (train and test) get a missing label initially
#    y_interm_Inum_id = np.array([MISSING_LABEL for i in range(data_df_Inum_id.shape[0])] )
#    for train_id, num_id in enumerate(X_train_idx_Itrain_id):
#        y_interm_Inum_id[num_id] = y_revealed_Itrain_id[train_id]
#    num_id_missing_labels  = np.argwhere(np.isnan(y_interm_Inum_id)).flatten()
#    predictions = co_clf.predict_proba(data_df_Inum_id.loc[num_id_missing_labels, sub_features])
#
#    y_interm_Inum_id[num_id_missing_labels] = predictions[:, 1]
#    return y_interm_Inum_id
random_walk_for_this_func = None
def aggregate_count_nhop_neighbors_prob(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
    global random_walk_for_this_func 
    num_nodes = data_df_I.shape[0]
    proportions = {u: 0.0 for u in range(num_nodes) }
    if 'force_directed' in kwargs.keys() and 'force_undirected' in kwargs.keys():
        raise ValueError("Either force directed or undirected")
    forced_directionality = True if ('force_directed' in kwargs.keys() or 'force_undirected' in kwargs.keys()) else False
    directed = directed if not forced_directionality else 'force_directed' in kwargs.keys()
    hops = kwargs['hops']
    if random_walk_for_this_func is None:
        print(f"Aggregation function: Directed={directed}, Hops={hops}")
        g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed=directed, use_vids=True)
        csr = g.get_adjacency_sparse()
        nhop = csr.copy()
        total_neighbors = csr.copy()
        for i in range(kwargs['hops']-1):
            nhop = nhop  @ csr
            total_neighbors+=nhop
        random_walk_for_this_func = total_neighbors
    indptr = random_walk_for_this_func .indptr
    indices = random_walk_for_this_func .indices
    y_indices = y_interm_Inum_id[indices]
    for i in range(data_df_I.shape[0]):
        if indptr[i+1]!=indptr[i]:
            total = indptr[i+1]-indptr[i]
            total_probs = y_indices[indptr[i]:indptr[i+1]].sum()
            proportions[i] = total_probs/total
    new_columns = ['agg_prb']
    agg_df = pd.DataFrame.from_dict(proportions, orient='index', columns = new_columns)
    data_df_agg_I = pd.concat([data_df_I, agg_df], axis=1)
    return data_df_agg_I, new_columns
scale_array_Inum_id = None
def aggregate_count_nhop_neighbors_scaled(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
    global random_walk_for_this_func 
    global scale_array_Inum_id 
    feat = kwargs['scaling_feature']
    num_nodes = data_df_I.shape[0]
    proportions = {u: 0.0 for u in range(num_nodes) }
    if 'force_directed' in kwargs.keys() and 'force_undirected' in kwargs.keys():
        raise ValueError("Either force directed or undirected")
    forced_directionality = True if ('force_directed' in kwargs.keys() or 'force_undirected' in kwargs.keys()) else False
    directed = directed if not forced_directionality else 'force_directed' in kwargs.keys()
    hops = kwargs['hops']
    if random_walk_for_this_func is None:
        print(f"Aggregation function: Directed={directed}, Hops={hops}")
        scale_array_Inum_id  = data_df_I[feat].to_numpy()
        g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed=directed, use_vids=True)
        csr = g.get_adjacency_sparse()
        nhop = csr.copy()
        total_neighbors = csr.copy()
        for i in range(kwargs['hops']-1):
            nhop = nhop  @ csr
            total_neighbors+=nhop
        random_walk_for_this_func = total_neighbors
    indptr = random_walk_for_this_func .indptr
    indices = random_walk_for_this_func .indices
    y_indices = y_interm_Inum_id[indices]
    feat_indices = scale_array_Inum_id[indices] # for each node, its degree
    feat_times_y_indices = y_indices * feat_indices
    for i in range(data_df_I.shape[0]):
        if indptr[i+1]!=indptr[i]:
            total_feat = feat_indices[indptr[i]:indptr[i+1]].sum()
            total_feat_times_y = feat_times_y_indices[indptr[i]:indptr[i+1]].sum()
            proportions[i] = [(total_feat-total_feat_times_y)/total_feat, total_feat_times_y/total_feat]
    new_columns = ['agg_0', 'agg_1']
    agg_df = pd.DataFrame.from_dict(proportions, orient='index', columns = new_columns)
    data_df_agg_I = pd.concat([data_df_I, agg_df], axis=1)
    return data_df_agg_I, new_columns
nhops = None
def aggregate_count_nhop_neighbors_seperate(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
    global nhops 
    num_nodes = data_df_I.shape[0]
    if 'force_directed' in kwargs.keys() and 'force_undirected' in kwargs.keys():
        raise ValueError("Either force directed or undirected")
    forced_directionality = True if ('force_directed' in kwargs.keys() or 'force_undirected' in kwargs.keys()) else False
    directed = directed if not forced_directionality else 'force_directed' in kwargs.keys()
    hops = kwargs['hops']
    counts = {u: {h: {l:0 for l in range(num_classes)}for h in range(1,hops+1)} for u in range(num_nodes) }
    if nhops is None:
        print(f"Aggregation function: Directed={directed}, Hops={hops}")
        g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed=directed, use_vids=True)
        csr = g.get_adjacency_sparse()
        nhops = {}
        nhops[1] = csr.copy()
        for i in range(2,kwargs['hops']+1):
            nhops[i] = nhops[i-1]  @ csr
    nhop_props = []
    new_columns = []
    for hop, hop_csr in nhops.items(): 
        indptr = hop_csr .indptr
        indices = hop_csr .indices
        y_indices = y_interm_Inum_id[indices]
    # TODO: optimize by iterating only once and summing twice
        proportions = {u: [0,0] for u in range(num_nodes) }
        for i in range(data_df_I.shape[0]):
            if indptr[i+1]!=indptr[i]:
                total = indptr[i+1]-indptr[i]
                ones = y_indices[indptr[i]:indptr[i+1]].sum()
                proportions[i] = [(total-ones)/total, ones/total]
        cols = [f"hop_{hop}_0", f"hop_{hop}_1"]
        new_columns.extend(cols)
        nhop_props.append(pd.DataFrame.from_dict(proportions, orient='index', columns = cols))
    data_df_agg_I = pd.concat([data_df_I]+nhop_props, axis=1)
    return data_df_agg_I, new_columns
def aggregate_count_nhop_neighbors(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
    global random_walk_for_this_func 
    num_nodes = data_df_I.shape[0]
    if 'force_directed' in kwargs.keys() and 'force_undirected' in kwargs.keys():
        raise ValueError("Either force directed or undirected")
    forced_directionality = True if ('force_directed' in kwargs.keys() or 'force_undirected' in kwargs.keys()) else False
    directed = directed if not forced_directionality else 'force_directed' in kwargs.keys()
    proportions = {u: None for u in range(num_nodes) }
    hops = kwargs['hops']
    if random_walk_for_this_func is None:
        print(f"Aggregation function: Directed={directed}, Hops={hops}")
        g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed=directed, use_vids=True)
        csr = g.get_adjacency_sparse()
        nhop = csr.copy()
        total_neighbors = csr.copy()
        for i in range(1,kwargs['hops']):
            nhop = nhop  @ csr
            total_neighbors+=nhop
        random_walk_for_this_func = total_neighbors
    indptr = random_walk_for_this_func .indptr
    indices = random_walk_for_this_func .indices
    # TODO: optimize by iterating only once and summing twice
    y_indices = y_interm_Inum_id[indices]
    for i in range(data_df_I.shape[0]):
        if indptr[i+1]==indptr[i]:
            proportions[i] = [0,0]
        else:
            total = indptr[i+1]-indptr[i]
            ones = y_indices[indptr[i]:indptr[i+1]].sum()
            proportions[i] = [(total-ones)/total, ones/total]
    #proportions = {u: [(0 if sum(list(class_counts.values())) == 0 else class_counts[i]/sum(list(class_counts.values()))) for i in range(num_classes)] for u, class_counts in counts.items()}
    new_columns = [f'agg_{i}' for i in range(num_classes)]
    agg_df = pd.DataFrame.from_dict(proportions, orient='index', columns = new_columns)
    data_df_agg_I = pd.concat([data_df_I, agg_df], axis=1)
    return data_df_agg_I, new_columns
#def aggregate_count_nhop_neighbors(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
#    global random_walk_for_this_func 
#    num_nodes = data_df_I.shape[0]
#    if 'force_directed' in kwargs.keys() and 'force_undirected' in kwargs.keys():
#        raise ValueError("Either force directed or undirected")
#    forced_directionality = True if ('force_directed' in kwargs.keys() or 'force_undirected' in kwargs.keys()) else False
#    directed = directed if not forced_directionality else 'force_directed' in kwargs.keys()
#    counts = {u: {l:0 for l in range(num_classes)} for u in range(num_nodes) }
#    hops = kwargs['hops']
#    if random_walk_for_this_func is None:
#        print(f"Aggregation function: Directed={directed}, Hops={hops}")
#        g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed=directed, use_vids=True)
#        csr = g.get_adjacency_sparse()
#        nhop = csr.copy()
#        total_neighbors = csr.copy()
#        for i in range(1,kwargs['hops']):
#            nhop = nhop  @ csr
#            total_neighbors+=nhop
#        random_walk_for_this_func = total_neighbors
#    indptr = random_walk_for_this_func .indptr
#    indices = random_walk_for_this_func .indices
#    # TODO: optimize by iterating only once and summing twice
#    for i in range(data_df_I.shape[0]):
#        for j in range(indptr[i], indptr[i+1]):
#            counts[i][y_interm_Inum_id[indices[j]]]+=1
#    proportions = {u: [(0 if sum(list(class_counts.values())) == 0 else class_counts[i]/sum(list(class_counts.values()))) for i in range(num_classes)] for u, class_counts in counts.items()}
#    new_columns = [f'agg_{i}' for i in range(num_classes)]
#    agg_df = pd.DataFrame.from_dict(proportions, orient='index', columns = new_columns)
#    data_df_agg_I = pd.concat([data_df_I, agg_df], axis=1)
#    return data_df_agg_I, new_columns
#def aggregate_count_nhop_neighbors_ud(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
#    num_nodes = data_df_I.shape[0]
#    counts = {u: {l:0 for l in range(num_classes)} for u in range(num_nodes) }
#    g = nx.from_pandas_edgelist(relationships, source=source_col_label, target=target_col_label, create_using=nx.Graph())
#    csr = nx.to_scipy_sparse_array(g, format='csr')
#    nhop = csr.copy()
#    total_neighbors = csr.copy()
#    for i in range(kwargs['hops']-1):
#        nhop = nhop  @ csr
#        total_neighbors+=nhop
#    indptr = total_neighbors.indptr
#    indices = total_neighbors.indices
#    # TODO: optimize by iterating only once and summing twice
#    for i in range(data_df_I.shape[0]):
#        for j in range(indptr[i], indptr[i+1]):
#            counts[i][y_interm_Inum_id[indices[j]]]+=1
#    proportions = {u: [(0 if sum(list(class_counts.values())) == 0 else class_counts[i]/sum(list(class_counts.values()))) for i in range(num_classes)] for u, class_counts in counts.items()}
#    new_columns = [f'agg_{i}' for i in range(num_classes)]
#    agg_df = pd.DataFrame.from_dict(proportions, orient='index', columns = new_columns)
#    data_df_agg_I = pd.concat([data_df_I, agg_df], axis=1)
#    return data_df_agg_I, new_columns
#def aggregate_count_nhop_neighbors_d(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
#    num_nodes = data_df_I.shape[0]
#    counts = {u: {l:0 for l in range(num_classes)} for u in range(num_nodes) }
#    g = nx.from_pandas_edgelist(relationships, source=source_col_label, target=target_col_label, create_using=nx.DiGraph())
#    csr = nx.to_scipy_sparse_array(g, format='csr')
#    nhop = csr.copy()
#    total_neighbors = csr.copy()
#    for i in range(kwargs['hops']-1):
#        nhop = nhop  @ csr
#        total_neighbors+=nhop
#    indptr = total_neighbors.indptr
#    indices = total_neighbors.indices
#    # TODO: optimize by iterating only once and summing twice
#    for i in range(data_df_I.shape[0]):
#        for j in range(indptr[i], indptr[i+1]):
#            counts[i][y_interm_Inum_id[indices[j]]]+=1
#    proportions = {u: [(0 if sum(list(class_counts.values())) == 0 else class_counts[i]/sum(list(class_counts.values()))) for i in range(num_classes)] for u, class_counts in counts.items()}
#    new_columns = [f'agg_{i}' for i in range(num_classes)]
#    agg_df = pd.DataFrame.from_dict(proportions, orient='index', columns = new_columns)
#    data_df_agg_I = pd.concat([data_df_I, agg_df], axis=1)
#    return data_df_agg_I, new_columns
def aggregate_count_neighbors_ud(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
    num_nodes = data_df_I.shape[0]
    counts = {u: {l:0 for l in range(num_classes)} for u in range(num_nodes) }
    g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], False, use_vids=True)
    adj_csr = g.get_adjacency_sparse()
    indptr = adj_csr.indptr
    indices = adj_csr.indices
    # TODO: optimize by iterating only once and summing twice
    for i in range(data_df_I.shape[0]):
        for j in range(indptr[i], indptr[i+1]):
            counts[i][y_interm_Inum_id[indices[j]]]+=1
    proportions = {u: [(0 if sum(list(class_counts.values())) == 0 else class_counts[i]/sum(list(class_counts.values()))) for i in range(num_classes)] for u, class_counts in counts.items()}
    new_columns = [f'agg_{i}' for i in range(num_classes)]
    agg_df = pd.DataFrame.from_dict(proportions, orient='index', columns = new_columns)
    data_df_agg_I = pd.concat([data_df_I, agg_df], axis=1)
    return data_df_agg_I, new_columns
def aggregate_count_neighbors(relationships, source_col_label, target_col_label, directed, data_df_I, y_interm_Inum_id, num_classes, **kwargs):
    num_nodes = data_df_I.shape[0]
    counts = {u: {l:0 for l in range(num_classes)} for u in range(num_nodes) }
    g = ig.Graph.DataFrame(relationships[[source_col_label, target_col_label]], directed)
    adj_csr = g.get_adjacency_sparse()
    indptr = adj_csr.indptr
    indices = adj_csr.indices
    # TODO: optimize by iterating only once and summing twice
    for i in range(data_df_I.shape[0]):
        for j in range(indptr[i], indptr[i+1]):
            counts[i][y_interm_Inum_id[indices[j]]]+=1
    proportions = {u: [(0 if sum(list(class_counts.values())) == 0 else class_counts[i]/sum(list(class_counts.values()))) for i in range(num_classes)] for u, class_counts in counts.items()}
    new_columns = [f'agg_{i}' for i in range(num_classes)]
    agg_df = pd.DataFrame.from_dict(proportions, orient='index', columns = new_columns)
    data_df_agg_I = pd.concat([data_df_I, agg_df], axis=1)
    return data_df_agg_I, new_columns

def active_learning_full_information(y_true_train_Itrain_id, **kwargs):
    return y_true_train_Itrain_id
def active_learning_easy_start(y_true_train_Itrain_id, **kwargs):
    random_state : np.random.RandomState
    random_state = kwargs['random_state']
    count_per_label = kwargs['count_per_label']
    revealed_train_ids = []
    for label, count in count_per_label.items():
        label = int(label)
        label_revealed_train_ids = np.argwhere(y_true_train_Itrain_id == label).flatten()
        selected_revealed_train_id = random_state.choice(label_revealed_train_ids, replace=False, size=count)
        revealed_train_ids.extend(selected_revealed_train_id.tolist())
    # MinMax normalize the anomaly scores
    y_revealed_Itrain_id = np.full(shape=y_true_train_Itrain_id.shape, fill_value=MISSING_LABEL)
    y_revealed_Itrain_id[revealed_train_ids] = y_true_train_Itrain_id[revealed_train_ids]
    return y_revealed_Itrain_id
def active_learning_full_missing_value(y_true, **kwargs):
    # MinMax normalize the anomaly scores
    y = np.full(shape=y_true.shape, fill_value=MISSING_LABEL)
    return y
def active_learning_full_missing_value(y_true, **kwargs):
    # MinMax normalize the anomaly scores
    y = np.full(shape=y_true.shape, fill_value=MISSING_LABEL)
    return y
class USCC:
    def __init__(self, random_state):
        self.random_state = random_state
        if not isinstance(self.random_state, np.random.RandomState):
            self.random_state = np.random.RandomState(self.random_state)
        self.us = UncertaintySampling(method='entropy', random_state=self.random_state)
        self.first_iteration = True

    def query(self, X, y, batch_size, candidate_train_id_list_Icand_id, **kwargs):
        if self.first_iteration:
            self.first_iteration=False
            query_train_id_Iquery_id = self.random_state.choice(candidate_train_id_list_Icand_id, size=batch_size, replace=False)
        else:
            query_train_id_Iquery_id =self.us.query(X=kwargs['X_cc_train'], y=y, clf=kwargs['cc_clf'], batch_size=batch_size, candidates=candidate_train_id_list_Icand_id, fit_clf=kwargs['fit_clf'], utility_weight=kwargs['utility_weight'])
        return query_train_id_Iquery_id 

active_learning_cc_aggregate_functions = {
        '1d_neighborhood': aggregate_count_neighbors,
        '1d_neighborhood_ud': aggregate_count_neighbors_ud,
        #'nhop_neighborhood_d':aggregate_count_nhop_neighbors_d,
        #'nhop_neighborhood_ud':aggregate_count_nhop_neighbors_ud,
        'nhop_neighborhood_prob' :aggregate_count_nhop_neighbors_prob,
        'nhop_neighborhood_scaled':aggregate_count_nhop_neighbors_scaled,
        'nhop_neighborhood':aggregate_count_nhop_neighbors,
        'nhop_neighborhood_sep':aggregate_count_nhop_neighbors_seperate
        }
active_learning_interm_functions = {
        'interm_label': interm_label,
        'interm_mock': interm_mock,
        'interm_prob': interm_prob
        }
if __name__ == '__main__':
    print("sss")
    rows  = 100
    X_train_Itrain_id = np.random.randint(0,10, size=(rows, 3))
    X_train_Itrain_id = pd.DataFrame(X_train, columns=['one', 'two', 'three'], index=range(100,100+rows))
    node_id_col_label='index'
    X_train_Itrain_id.loc[100, 'one'] = 1
    X_train_Itrain_id.loc[100, 'two'] = 0
    X_train_Itrain_id.loc[100, 'three'] = 1
    X_train_Itrain_id = X_train.reset_index()
    y_train = np.random.randint(0, 2, size=rows)
    perturb_count=10
    feature='two'
    rrandom_state = np.random.RandomState(10)
    G = nx.generators.random_graphs.fast_gnp_random_graph(rows, 0.3,directed=True)
    source_col_label = 'source'
    target_col_label = 'dest'
    relationships = nx.to_pandas_edgelist(G, source=source_col_label, target=target_col_label)
    query_train_id_Iquery_id = np.array([0,2,4,6,8])
    node_id_to_num_id_map = {vertex: id for vertex, id in zip(range(100, 100+rows), range(rows))}
    active_learning_oracle_error_prob_map = {0: 0.2, 1: 0.3}
    y_revealed = np.array([0]*rows)
    #y_changed, _, _, _, _, _, _ = active_learning_oracle_bias(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_feature  =None, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, node_id_to_num_id_map=node_id_to_num_id_map, node_id_col_label='index', active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_depth=1,active_learning_oracle_error_prob_alpha=0.1)
    #y_revealed[query_train_id_Iquery_id] = y_changed
    #query_train_id_Iquery_id = np.array(range(10, 15))
    #y_changed, _, _, _, _, _, _ = active_learning_oracle_bias(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_feature  =None, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, node_id_to_num_id_map=node_id_to_num_id_map, node_id_col_label='index', active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_depth=1,active_learning_oracle_error_prob_alpha=0.1)
    #y_revealed[query_train_id_Iquery_id] = y_changed
    #query_train_id_Iquery_id = np.array(range(20, 25))
    #y_changed, _, _, _, _, _, _ = active_learning_oracle_bias(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_feature  =None, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, node_id_to_num_id_map=node_id_to_num_id_map, node_id_col_label='index', active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_depth=1,active_learning_oracle_error_prob_alpha=0.1)
    #y_revealed[query_train_id_Iquery_id] = y_changed
    #query_train_id_Iquery_id = np.array(range(30, 35))
    #y_changed, _, _, _, _, _, _ = active_learning_oracle_bias(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_feature  =None, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, node_id_to_num_id_map=node_id_to_num_id_map, node_id_col_label='index', active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_depth=1,active_learning_oracle_error_prob_alpha=0.1)
    #y_revealed[query_train_id_Iquery_id] = y_changed
    rows = 7
    relationships = pd.DataFrame([[0, 1],
                                  [1,0],
                                  [0,2],
                                  [1,3],
                                  [3,5],
                                  [4,2],
                                  [5,4],
                                  [6,5]
                                  ], columns=[source_col_label, target_col_label])
    membership = cluster_igraph(relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, data_df_Inum_id=X_train_Itrain_id, num_communities=2, directed=True)
    qs = AlfNet(10)
    query_train_id_Iquery_id = qs.query(X=X_train_Itrain_id, y=y_revealed, clf=None, batch_size=2, candidate_train_id_list_Icand_id=[i for i in range(7)], relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, cluster_membership_Inum_id=membership)
    X_train_Itrain_id = np.random.randint(0,10, size=(rows, 3))
    X_train_Itrain_id = pd.DataFrame(X_train, columns=['one', 'two', 'three'], index=range(100,100+rows))
    X_train_Itrain_id = X_train.reset_index()
    query_train_id_Iquery_id = np.array([0])
    y_train = np.random.randint(0, 2, size=rows)
    y_revealed = np.array([0]*rows)
    node_id_to_num_id_map = {vertex: id for vertex, id in zip(range(100, 100+rows), range(rows))}
    active_learning_oracle_error_prob_map = {0: 0.2, 1: 0.3}
    y_changed, _, _,_,_, _, _, _, _ = active_learning_oracle_bias(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_feature  =None, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, node_id_to_num_id_map=node_id_to_num_id_map, node_id_col_label='index', active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_depth=1,active_learning_oracle_error_prob_alpha=0.1, active_learning_oracle_error_prob_func_count_conditional=None)
    y_revealed[query_train_id_Iquery_id] = y_changed
    query_train_id_Iquery_id = np.array([1])
    y_changed, _, _, _,_,_, _, _, _ = active_learning_oracle_bias(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_feature  =None, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, node_id_to_num_id_map=node_id_to_num_id_map, node_id_col_label='index', active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_depth=1,active_learning_oracle_error_prob_alpha=0.1, active_learning_oracle_error_prob_func_count_conditional=None)
    y_revealed[query_train_id_Iquery_id] = y_changed
    query_train_id_Iquery_id = np.array([2, 3])
    y_changed, _, _, _, _,_,_, _, _ = active_learning_oracle_bias(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_feature  =None, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, node_id_to_num_id_map=node_id_to_num_id_map, node_id_col_label='index', active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_depth=1,active_learning_oracle_error_prob_alpha=0.1, active_learning_oracle_error_prob_func_count_conditional=None)
    y_revealed[query_train_id_Iquery_id] = y_changed
    def skip_even_nodes(node_id):
        if node_id%2 == 0:
            return False
        else:
            return True
    y_changed, _, _, _, _, _,_,_, _ = active_learning_oracle_bias(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_feature  =None, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0, relationships=relationships, source_col_label=source_col_label, target_col_label=target_col_label, node_id_to_num_id_map=node_id_to_num_id_map, node_id_col_label='index', active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_depth=1,active_learning_oracle_error_prob_alpha=0.1, active_learning_oracle_error_prob_func_count_conditional=skip_even_nodes)
    y_revealed[query_train_id_Iquery_id] = y_changed
    #feature_perturb_flip(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True)
    #feature_perturb_set_correctly(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True)
    #features=['one', 'two']
    #multi_feature_perturb_flip(X_train_Itrain_id, y_train, perturb_count, random_state, features, pos_to_neg=True, ascending=True)
    #active_learning_oracle_error_prob_map = {'min':0.4, 5: 0.1, 7: 0.0}
    #active_learning_oracle_error_feature = 'two'
    #print(active_learning_oracle_nonuniform_feature_bins(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_feature  =active_learning_oracle_error_feature, full_features=X_train_Itrain_id))
    #active_learning_oracle_error_prob_map = {'min':0.4, 5: 0.1, 7: 0.0}
    #active_learning_oracle_error_feature = 'two'
    #print(active_learning_oracle_nonuniform_feature_functional(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_feature  =active_learning_oracle_error_feature, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0))
    #query_train_id_Iquery_id = np.array([0,2,4,6,8])
    #print(active_learning_oracle_nonuniform_feature_functional(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_feature  =active_learning_oracle_error_feature, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0))
    #query_train_id_Iquery_id = np.array([0,3,1,6,8])
    #print(active_learning_oracle_nonuniform_feature_functional(y_train, query_train_id_Iquery_id, active_learning_oracle_error_prob_map=active_learning_oracle_error_prob_map, active_learning_oracle_error_prob_feature  =active_learning_oracle_error_feature, full_features=X_train_Itrain_id, active_learning_oracle_error_prob_func_scaler=10, active_learning_oracle_error_prob_func_constant=1, active_learning_oracle_error_prob_func='logarithmic_shifted', active_learning_oracle_error_prob_func_max=0.75, active_learning_oracle_error_prob_func_min=0))
    #perturb_set_correctly_with_error(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True, perturb_error_prob=0.3)
    #random_perturb_set(X_train_Itrain_id, y_train, perturb_count, random_state, feature, pos_to_neg=True, ascending=True)
    #total_ones = np.sum(y)
    #for i in list(np.random.randint(low=5, high=70 + 1, size=10))+[0]:
    #    new_x, new_y = dumb_perturb_flip(x, y, i, random_state)
    #    unuequal = np.where(y != new_y)[0]
    #    assert(unuequal.shape[0] == min(i, total_ones))
    #    assert(all([new_y[j] ==0 for j in unuequal]))
