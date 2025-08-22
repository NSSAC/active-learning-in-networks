# %%
from functools import partial
import numpy as np
import pandas as pd
from datetime import datetime
import os
import scipy as sc
import sys
# %%
folder = sys.argv[1]
edges_file = 'edges.csv'
edges_features = 'edges_features.csv'
nodes_file = 'nodes.csv'

# %%
edges = pd.read_csv(os.path.join(folder, edges_file)).merge(pd.read_csv(os.path.join(folder, edges_features)), on='edge_id')
nodes = pd.read_csv(os.path.join(folder, nodes_file))

numeric_columns = []
count_columns = []
histogram_columns = []
density_columns = []

# %%
nodes = nodes.merge(edges.groupby(['target_id']).size().reset_index().rename(columns={0:'num_incoming_transactions'}), how='left', left_on='node_id', right_on='target_id').fillna(0).drop(columns=['target_id'])
numeric_columns.append('num_incoming_transactions')
# %%
nodes = nodes.merge(edges.groupby(['source_id']).size().reset_index().rename(columns={0:'num_outgoing_transactions'}), how='left', left_on='node_id', right_on='source_id').fillna(0).drop(columns=['source_id'])
numeric_columns.append('num_outgoing_transactions')


# %%
nodes['num_transactions'] = nodes['num_incoming_transactions']+nodes['num_outgoing_transactions']
numeric_columns.append('num_transactions')

# %%
# time first transaction sent
nodes = nodes.merge(edges.groupby(['source_id'])['time'].min().reset_index().rename(columns={'time':'time_first_transactions_sent'}), how='left', left_on='node_id', right_on='source_id').drop(columns=['source_id']).fillna(np.inf)
numeric_columns.append('time_first_transactions_sent')
# time last transaction sent
nodes = nodes.merge(edges.groupby(['source_id'])['time'].max().reset_index().rename(columns={'time':'time_last_transactions_sent'}), how='left', left_on='node_id', right_on='source_id').drop(columns=['source_id']).fillna(-1)
numeric_columns.append('time_last_transactions_sent')
# time first transaction sent
nodes = nodes.merge(edges.groupby(['target_id'])['time'].min().reset_index().rename(columns={'time':'time_first_transactions_recv'}), how='left', left_on='node_id', right_on='target_id').drop(columns=['target_id']).fillna(np.inf)
numeric_columns.append('time_first_transactions_recv')
# time last transaction sent
nodes = nodes.merge(edges.groupby(['target_id'])['time'].max().reset_index().rename(columns={'time':'time_last_transactions_recv'}), how='left', left_on='node_id', right_on='target_id').drop(columns=['target_id']).fillna(-1)
numeric_columns.append('time_last_transactions_recv')
# tiem span of account
nodes['time_span'] = np.maximum(nodes['time_last_transactions_sent'], nodes['time_last_transactions_recv']) - np.minimum(nodes['time_first_transactions_sent'], nodes['time_first_transactions_recv'])
nodes['time_first_transaction'] = np.maximum(nodes['time_last_transactions_sent'], nodes['time_last_transactions_recv']) 
nodes['time_last_transaction'] = np.minimum(nodes['time_first_transactions_sent'], nodes['time_first_transactions_recv'])
nodes.replace([np.inf, -1], np.nan, inplace=True)
numeric_columns.append('time_span')
numeric_columns.append('time_first_transaction')
numeric_columns.append('time_last_transaction')

# %%
nodes = nodes.merge(edges.groupby(['source_id']).agg({'target_id': lambda x: list(x)}).reset_index().rename(columns={'target_id':'accounts_sent_tx_to', 'source_id': 'node_id'}), on='node_id', how='left')
nodes = nodes.merge(edges.groupby(['target_id']).agg({'source_id': lambda x: list(x)}).reset_index().rename(columns={'source_id':'accounts_got_tx_from', 'target_id': 'node_id'}), on='node_id', how='left')
nodes['accounts_sent_tx_to'] = nodes['accounts_sent_tx_to'].apply(lambda x: x if isinstance(x, list) else [])
nodes['accounts_got_tx_from'] = nodes['accounts_got_tx_from'].apply(lambda x: x if isinstance(x, list) else [])
nodes['accounts_interacted_with'] = nodes.apply(lambda x: x['accounts_sent_tx_to']+x['accounts_got_tx_from'], axis=1)
count_columns.append('accounts_sent_tx_to')
count_columns.append('accounts_got_tx_from')
count_columns.append('accounts_interacted_with')

for name in ['accounts_sent_tx_to', 'accounts_got_tx_from', 'accounts_interacted_with']:
    nodes['unique_'+name] = nodes[name].apply(lambda x: list(set(x)))
    count_columns.append('unique_'+name)

for feature in ['accounts_sent_tx_to', 'accounts_got_tx_from', 'accounts_interacted_with']:
    nodes[feature+'_count_per_account'] = nodes[feature].apply(lambda x: np.unique(np.array(x), return_counts=True)[1])
    histogram_columns.append(feature+'_count_per_account')
    for pref in ['unique_']:
        col_name = pref+feature
        # Number of accounts that node sent transactions to, recieved transactions from, and interacted with
        nodes[col_name+'_num'] = nodes[col_name].apply(lambda x: len(x))
        numeric_columns.append(col_name+'_num')

nodes['unique_to_nonunique_account_sent_ratio'] = nodes['unique_accounts_sent_tx_to_num']/nodes['num_outgoing_transactions']
numeric_columns.append('unique_to_nonunique_account_sent_ratio')
nodes['unique_to_nonunique_account_recv_ratio'] = nodes['unique_accounts_got_tx_from_num']/nodes['num_incoming_transactions']
numeric_columns.append('unique_to_nonunique_account_recv_ratio')
nodes['unique_to_nonunique_account_interacted_ratio'] = nodes['unique_accounts_interacted_with_num']/nodes['num_transactions']
numeric_columns.append('unique_to_nonunique_account_interacted_ratio')
# %%
def difference(l):
    l = sorted(l)
    l = [l[i+1]-l[i] for i in range(len(l)-1)]
    return l
# Times that node sent transactions, receieved transactions, and interacted
nodes = nodes.merge(edges.groupby(['source_id']).agg({'time': lambda x: list(x)}).reset_index().rename(columns={'time':'time_tx_sent', 'source_id': 'node_id'}), on='node_id', how='left')
nodes = nodes.merge(edges.groupby(['target_id']).agg({'time': lambda x: list(x)}).reset_index().rename(columns={'time':'time_tx_recv', 'target_id': 'node_id'}), on='node_id', how='left')
nodes['time_tx_sent'] = nodes['time_tx_sent'].apply(lambda x: x if isinstance(x, list) else [])
nodes['time_tx_recv'] = nodes['time_tx_recv'].apply(lambda x: x if isinstance(x, list) else [])
nodes['time_tx_all'] = nodes.apply(lambda x: x['time_tx_sent']+x['time_tx_recv'], axis=1)
histogram_columns.append('time_tx_sent')
histogram_columns.append('time_tx_recv')
histogram_columns.append('time_tx_all')

nodes['time_bwn_tx_sent'] = nodes['time_tx_sent'].apply(lambda x: difference(x))
nodes['time_bwn_tx_recv'] = nodes['time_tx_recv'].apply(lambda x: difference(x))
nodes['time_bwn_tx_all'] = nodes.apply(lambda x: difference(x['time_tx_sent']+x['time_tx_recv']), axis=1)
histogram_columns.append('time_bwn_tx_sent')
histogram_columns.append('time_bwn_tx_recv')
histogram_columns.append('time_bwn_tx_all')

# Time of day and day of week densities
nodes = nodes.merge(edges.groupby(['source_id']).agg({'hour_of_day': lambda x: list(x)}).reset_index().rename(columns={'hour_of_day':'hour_sent', 'source_id': 'node_id'}), on='node_id', how='left')
nodes = nodes.merge(edges.groupby(['target_id']).agg({'hour_of_day': lambda x: list(x)}).reset_index().rename(columns={'hour_of_day':'hour_recv', 'target_id': 'node_id'}), on='node_id', how='left')
nodes['hour_sent'] = nodes['hour_sent'].apply(lambda x: x if isinstance(x, list) else [])
nodes['hour_recv'] = nodes['hour_recv'].apply(lambda x: x if isinstance(x, list) else [])
nodes['hour_all'] = nodes.apply(lambda x: x['hour_sent']+x['hour_recv'], axis=1)
density_columns.extend(['hour_sent', 'hour_recv', 'hour_all'])
nodes = nodes.merge(edges.groupby(['source_id']).agg({'day_of_week': lambda x: list(x)}).reset_index().rename(columns={'day_of_week':'day_sent', 'source_id': 'node_id'}), on='node_id', how='left')
nodes = nodes.merge(edges.groupby(['target_id']).agg({'day_of_week': lambda x: list(x)}).reset_index().rename(columns={'day_of_week':'day_recv', 'target_id': 'node_id'}), on='node_id', how='left')
nodes['day_sent'] = nodes['day_sent'].apply(lambda x: x if isinstance(x, list) else [])
nodes['day_recv'] = nodes['day_recv'].apply(lambda x: x if isinstance(x, list) else [])
nodes['day_all'] = nodes.apply(lambda x: x['day_sent']+x['day_recv'], axis=1)
density_columns.extend(['day_sent', 'day_recv', 'day_all'])

# %%
# money sent
nodes = nodes.merge(edges.groupby(['source_id'])['amt_dollar'].agg(lambda x: list(x)).reset_index().rename(columns={'source_id': 'node_id'}), on='node_id', how='left').rename(columns={'amt_dollar':'amt_dollar_paid'}, errors='raise')
nodes['amt_dollar_paid'] = nodes['amt_dollar_paid'].apply(lambda x: x if isinstance(x, list) else [])
histogram_columns.append('amt_dollar_paid')
# money recv
nodes = nodes.merge(edges.groupby(['target_id'])['amt_dollar'].agg(lambda x: list(x)).reset_index().rename(columns={'target_id': 'node_id'}), on='node_id', how='left').rename(columns={'amt_dollar':'amt_dollar_recv'}, errors='raise')
nodes['amt_dollar_recv'] = nodes['amt_dollar_recv'].apply(lambda x: x if isinstance(x, list) else [])
histogram_columns.append('amt_dollar_recv')
# traded money
nodes['amt_dollar_traded'] = nodes.apply(lambda x: x['amt_dollar_paid']+x['amt_dollar_recv'], axis=1)
histogram_columns.append('amt_dollar_traded')

# Step 2: Create density columns
from collections import Counter
def get_densities(lst, all_values):
    """Calculate density (proportion) of each value in the list"""
    counts = Counter(lst)
    total = len(lst)
    return {val: ((counts.get(val, 0)) / (total) if total>0 else 0.0) for val in all_values}

dens_columns = []
for feature in density_columns:
    all_values = sorted(set([element for l in nodes[feature].tolist() for element in l]))
    print(f"Range of {feature}: {all_values}") 
    densities = nodes[feature].apply(partial(get_densities, all_values=all_values))
    density_df = pd.DataFrame(list(densities))
    density_df.columns = [f'{feature}_{val}' for val in density_df.columns]
    nodes = pd.concat([nodes, density_df], axis=1)
    dens_columns.extend(density_df.columns)

# %%
# min/max/avg/total/median 
# money sent
# money recv
# traded money
# time between outgoing transactions
# time between incoming transactions
# time between transactions
# sent transactions to distinct addresses
# recv transactions to distinct addresses
# interactions with distinct addresses
#for feature in ['paid_amount', 'recv_amount', 'traded_money', 'time_tx_sent', 'time_tx_recv', 'time_tx_all', 'time_bwn_tx_sent','time_bwn_tx_recv','time_bwn_tx_all']+[f+'_count_per_account' for f in ['accounts_sent_tx_to', 'accounts_got_tx_from', 'accounts_interacted_with']]:
agg_columns = []
for feature in histogram_columns:
    for f, suffix in [(np.max, '_max'), (np.min, '_min'), (np.mean, '_mean'), (np.median, '_median'), (np.sum, '_sum'), (np.var, '_var'), (partial(sc.stats.skew, bias=True), '_skew'), (partial(sc.stats.kurtosis, fisher=False, bias=True), '_kurtosis')]:
        nodes[feature+suffix] = nodes[feature].apply(lambda x: f(x) if len(x)>0 else np.nan)
        agg_columns.append(feature+suffix)


# %%
#feat_df = nodes[[col for col in nodes if col not in ['paid_amount', 'recv_amount', 'traded_money', 'time_tx_sent', 'time_tx_recv', 'time_tx_all']+[f+'_count_per_account' for f in ['accounts_sent_tx_to', 'accounts_got_tx_from', 'accounts_interacted_with']]+['accounts_sent_tx_to', 'accounts_got_tx_from', 'accounts_interacted_with']]]
feat_df = nodes[['node_id']+numeric_columns+agg_columns+dens_columns]
count_df = nodes[['node_id']+count_columns+histogram_columns+density_columns]
feat_df.to_csv(os.path.join(folder,'nodes_features.csv'), index=False)
count_df.to_csv(os.path.join(folder,'nodes_features_counts.csv'), index=False)

# %%
x=feat_df.isna().any()
print("NaN features")
print(x[x==True].index)
print("Non-NaN features")
print(x[x!=True].index)


