import numpy as np
import pandas as pd
import pdb
import regex as re
from utils import read_offshore

import argparse

parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--nodes_file', help='Path to the edge list', required=True)
parser.add_argument('--output', help='Path to output file', required=True)
parser.add_argument('--node_id_col_label', help='column name of the node ID in the produced table', required=False, default='node_id')
parser.add_argument('--match_using_same', action='store_true')

args = parser.parse_args()

nodes_names = args.nodes_file
node_id_col= args.node_id_col_label
output = args.output
match_using_same = args.match_using_same

ranked_names = []
failed = []
with open('/home/nmm2uy/icij/bcentralities/vertexRanks-vertexRanks', 'r') as fin:
    for rank, name in enumerate(fin.readlines()):
        name = name.strip()
        ranked_names.append(name)
ranked_names_df = pd.DataFrame(ranked_names, columns=['name']).drop_duplicates(ignore_index=True).reset_index().rename(columns={'index':'rank'})
ranked_names_dict = dict(zip(ranked_names_df['name'], ranked_names_df['rank'])) 


steph_nodes_df = pd.read_csv('bcentralities/ICIJ-nodes-selected.csv').drop_duplicates(subset=node_id_col, ignore_index=True)


print("Ranked nodes:", len(ranked_names))
steph_nodes_df['rank'] = steph_nodes_df['name'].apply(lambda x: ranked_names_dict.get(x, ranked_names_df.shape[0])+1)
max_val = ranked_names_df['rank'].max()
min_val = ranked_names_df['rank'].min()

nodes_df = pd.read_csv(nodes_names)
assert nodes_df[node_id_col].duplicated().sum() == 0

# 1. Match based on ID
nodes_df = nodes_df.merge(steph_nodes_df[[node_id_col, 'rank']], on=node_id_col, how='left')
matched_by_id = nodes_df[~nodes_df['rank'].isna()].shape[0]
print(f"Matched {matched_by_id}/{nodes_df.shape[0]} by ID")

# 2. Match using name
def normalize_name(name_col):
    def clean_text(text):
        # Use Unicode property for letters (\p{L}) and numbers (\p{N})
        return re.sub(r'[^\p{L}\p{N}\p{M}]', '', text, flags=re.UNICODE).strip()
    new_col = name_col.copy()
    new_col  = new_col.str.lower()
    new_col = new_col.apply(clean_text)
    new_col  = new_col[new_col.str.strip() != '']
    return new_col

# Normalize rank names
steph_nodes_df['normalized_name'] = normalize_name(steph_nodes_df['name'])
# Remove duplicated normalized names and keep the first one to occur (highest rank)
steph_nodes_df = steph_nodes_df.sort_values(by='rank', ascending=True)
steph_nodes_df = steph_nodes_df.drop_duplicates(subset=['normalized_name'], keep='first')
# Normalize names of subject
nodes_df['normalized_name'] = normalize_name(nodes_df['name'])
# Assign a ranking based on normalized name
nodes_df = nodes_df.merge(steph_nodes_df[['normalized_name', 'rank']], on='normalized_name', how='left')
# Assign the rank to be the node_id rank initially
nodes_df['rank'] = nodes_df.apply(lambda row: row['rank_x'] if not pd.isna(row['rank_x']) else row['rank_y'], axis=1)
# If a node has multiple rankings, assume the issue is a name issue and assign the node_id ranking
two_ranking =~(nodes_df['rank_x'].isna()) & ~(nodes_df['rank_y'].isna()) &(nodes_df['rank_x'] != nodes_df['rank_y']) 
# The following assertion might fail since we don't override ID matches with name matches
#assert all(nodes_df.loc[two_ranking,'rank_x'] >= nodes_df.loc[two_ranking,'rank_y'])
nodes_df.loc[two_ranking, 'rank'] = nodes_df.loc[two_ranking, 'rank_x'] 
nodes_df =nodes_df.drop(columns=['rank_x', 'rank_y'])
matched_by_name = nodes_df[~nodes_df['rank'].isna()].shape[0]-matched_by_id
print(f"Matched {matched_by_name}/{nodes_df.shape[0]} by name")
if match_using_same:
    # 3. Assign the ranking based on 'same' edges
    _ , edges_df = read_offshore('.cache')
    edges_df = edges_df [(edges_df['node_id_start'].isin(nodes_df['node_id'])) & (edges_df['node_id_end'].isin(nodes_df['node_id']))]
    same_edge_mask = edges_df['rel_type'].str.contains('same')
    #print(f"'same' edges: {same_edge_mask.sum()}/{edges_df.shape[0]}")
    edges_df = edges_df.loc[same_edge_mask]
    import networkx as nx
    same_as_graph = nx.from_pandas_edgelist(edges_df, source='node_id_start', target='node_id_end', create_using=nx.Graph())
    ranked_nodes = set(nodes_df[~nodes_df['rank'].isna()][node_id_col].to_numpy().tolist())
    nodes_df['rank_z'] = np.nan
    while len(ranked_nodes) > 0:
        ranked_node = list(ranked_nodes)[0]
        if int(ranked_node) in same_as_graph.nodes():
            same_nodes = nx.node_connected_component(same_as_graph, int(ranked_node))
            ranked_nodes = ranked_nodes.difference(same_nodes)
            highest_rank = nodes_df[nodes_df['node_id'].isin(same_nodes)]['rank'].min()
            mask = nodes_df[node_id_col].isin(same_nodes)
            nodes_df.loc[mask, 'rank_z'] = highest_rank
        else:
            ranked_nodes.discard(ranked_node)
    nodes_updated = nodes_df[~(nodes_df['rank_z'].isna()) & (nodes_df['rank'] != nodes_df['rank_z'])]
    print(f"Nodes whose ranking updated due to 'same' relationship {nodes_updated.shape[0]}")
    # There shouldn't be nodes that have a rank without the 'same' rank but that also have a different ranking according to Stephen's definition. However, seems like not all 'same' relations were resolved. The assertion below fails
    #assert nodes_df[~(nodes_df['rank_z'].isna()) & ~(nodes_df['rank'].isna()) & (nodes_df['rank'] > nodes_df['rank_z'])].shape[0] == 0
    # Nodes that didn't have a rank without 'same' matching get the new rank
    nodes_df['rank'] = nodes_df.apply(lambda row: row['rank_z'] if ~pd.isna(row['rank_z']) else row['rank'], axis=1)
    del nodes_df['rank_z']
    # If a node has multiple rankings, assume the issue is a name issue and assign the node_id ranking
    #two_ranking =~(nodes_df['rank'].isna()) & ~(nodes_df['rank_z'].isna()) &(nodes_df['rank'] != nodes_df['rank_z']) 

ranks = pd.DataFrame(nodes_df['rank'].unique(), columns=['rank']).sort_values(by='rank', ignore_index=True, ascending=True).reset_index().rename(columns={'index':'real_rank'})
ranks_map = dict(zip(ranks['rank'], ranks['real_rank']+1))
#ranks_map[np.nan] = ranks['real_rank'].max()
nodes_df['rank'] = nodes_df['rank'].map(ranks_map)
assert nodes_df['rank'].isna().sum() == 0
max_val = nodes_df['rank'].max()
min_val = nodes_df['rank'].min()
nodes_df['rel_centrality'] = 1-(((max_val)-(nodes_df['rank']))/(max_val-1))
assert nodes_df.sort_values(by=['rel_centrality', 'node_id'])['node_id'].equals(nodes_df.sort_values(by=['rank', 'node_id'])['node_id'])
nodes_df[['node_id', 'rel_centrality', 'rank']].rename(columns={'rank':'rel_rank'}).to_csv(output, index=False)

# Print out the centralities
#nodes_df['rel_centrality'] = 1-((max_val-(nodes_df['rank']-1))/max_val)
#nodes_df[[node_id_col, 'rel_centrality', 'rank']].rename(columns={'rank':'rel_rank'}).to_csv('~/icij-data/icij_stephv1_dedup/rel_cen_steph.csv', index = False)
                                                                                                
