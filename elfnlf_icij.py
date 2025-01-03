import os
import pandas as pd


from utils import read_offshore, SOURCES_PREFIX

import argparse

parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--source', help='The leak source in ICIJ', required=True)
parser.add_argument('--output', help='results output json', required=True)
args = parser.parse_args()

source = args.source
if source not in SOURCES_PREFIX:
    raise ValueError("Pass one of the sources:", SOURCES_PREFIX)
output = args.output
if not os.path.isdir(output):
    os.mkdir(output)
node_tables, relationships = read_offshore('.cache', 
                               drop_duplicates=True, 
                               duplicate_removal_key=['node_id_start', 'node_id_end'],
                               fill_na_sourceID=False, 
                               sub_same_as=False)

# filter out non panama papers
source_relationships = relationships[~(relationships['sourceID'].isna())]
source_relationships = source_relationships[source_relationships['sourceID'].str.startswith(source)].copy()

# print edges
edges = source_relationships.rename(columns={'node_id_start':'source_id', 'node_id_end':'target_id'})[['source_id', 'target_id', 'rel_type']]
edges = edges.sort_values(by=list(edges.columns), axis=0).reset_index().rename(columns={'index': 'edge_id'})
edges[['source_id', 'target_id', 'edge_id']].to_csv(os.path.join(output, 'edges.csv'), index=False)
# Deduplicated ELFNLF doesn't make sense to have a relationship type since duplicate edges are removed
#edges[['rel_type', 'edge_id']].to_csv(os.path.join(output, 'edges_rel_type.csv'), index=False)

# print nodes
nodes = pd.concat(list(node_tables.values()), axis=0).drop_duplicates(subset=['node_id']).sort_values(by='node_id', axis=0)
nodes['name'] = nodes['name'].replace({
    '': 'no name',
    'nan': 'no name',
    None: 'no name'
}).fillna('no name')
nodes= nodes[(nodes['node_id'].isin(edges['source_id'])) | (nodes['node_id'].isin(edges['target_id']))]
nodes[['node_id']].to_csv(os.path.join(output, 'nodes.csv'), index=False)
nodes[['node_id', 'name']].to_csv(os.path.join(output, 'nodes_name.csv'), index=False)
# For node type, we keep duplicated node_ids to check for multiple types
#nodes[['node_id', 'node_type']].to_csv(os.path.join(output, 'nodes_type.csv'), index=False)
nodes_with_dups = pd.concat(list(node_tables.values()), axis=0)
source_nodes = nodes[nodes['node_id'].isin(nodes['node_id'])]
# Group by node_id and get unique combinations of node_type
node_type_df = source_nodes.groupby('node_id')['node_type'].agg(lambda x: str(set(x))).reset_index()

assert node_type_df['node_id'].duplicated().sum() == 0
for node_type in source_nodes['node_type'].unique():
    node_type_df[node_type] = node_type_df['node_type'].str.contains(node_type).astype(int)
node_type_df = node_type_df[[col for col in node_type_df.columns if col !='node_type']]
nodes_type_file = os.path.join(output, 'nodes_type.csv')
nodes[['node_id']].merge(node_type_df, on='node_id').to_csv(nodes_type_file, index=False)

with open(os.path.join(output, 'notes.txt'), 'w') as fout:
    fout.write("* in nodes_name.csv, nodes without a name will have the name 'no name'")
