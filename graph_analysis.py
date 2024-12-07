from utils import read_offshore
import pandas as pd
import cugraph

# Read the offshore dataset
node_files, relationships = read_offshore('.cache')

# Analyze unique data sources
source_counts = relationships['sourceID'].value_counts(dropna=False)
total_relationships = 0
for source, count in source_counts.items():
    source_label = source if pd.notna(source) else 'Unknown'
    print(f"Source: {source_label} - Count: {count}")
    total_relationships += count

print(f"Total Relationships (Edges) in the Dataset: {total_relationships}")

# Calculate total unique nodes in the entire dataset
all_nodes = pd.concat([relationships['node_id_start'], relationships['node_id_end']]).unique()
print(f"Total Unique Nodes in the Dataset: {len(all_nodes)}")

# Filter for Panama Papers relationships
panama_relationships = relationships[relationships['sourceID'] == 'Panama Papers']


# Build the graph
G = cugraph.Graph(directed=True)
G.from_pandas_edgelist(panama_relationships, source='node_id_start', destination='node_id_end')

# Number of vertices (nodes)
print(f"Number of Nodes: {G.number_of_nodes()}")

# Number of edges
print(f"Number of Edges: {G.number_of_edges()}")

# Average number of edges per vertex
print(f"Average Edges per Node: {G.number_of_edges() / G.number_of_nodes()}")

# Average degree (in-degree and out-degree for directed graphs)
degrees = G.degree()
print(f"Average Degree: {degrees['degree'].mean()}")

# Max and min degree
print(f"Max Degree: {degrees['degree'].max()}")
print(f"Min Degree: {degrees['degree'].min()}")
