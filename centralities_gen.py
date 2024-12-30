import networkx as nx
import pandas as pd
import cugraph
import argparse
parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--edges_file', help='Path to the edge list', required=True)
parser.add_argument('--output', help='Path to output file', required=True)
parser.add_argument('--source_col_label', help='column name of the source node of an edge', required=False, default='source_id')
parser.add_argument('--target_col_label', help='column name of the source node of an edge', required=False, default='target_id')
parser.add_argument('--undirected', action='store_false', dest='directed',
                   help='If specified, treat the graph as undirected (default: directed)')
parser.add_argument('--node_id_col_label', help='column name of the node ID in the produced table', required=False, default='node_id')

args = parser.parse_args()
edges_file = args.edges_file
source_col_label = args.source_col_label
target_col_label = args.target_col_label
node_id_col_label = args.node_id_col_label 
directed = args.directed
output=args.output

# Access the arguments

# Read the offshore dataset
edges = pd.read_csv(edges_file)
assert source_col_label in edges.columns, f"Edges CSV missing source column: {source_col_label}"
assert target_col_label in edges.columns, f"Edges CSV missing target column: {target_col_label}"
assert edges.duplicated(subset=[source_col_label, target_col_label]).sum() == 0, f"The edge list contains {edges.duplicated(subset=[source_col_label, target_col_label]).sum()} duplicates -- please resolve before using this script"


# Convert the graph into cuGraph format which allows us to use the GPU
# to calculate their centralities
G = cugraph.Graph(directed=directed)
G.from_pandas_edgelist(edges, source=source_col_label, destination=target_col_label)
nxG = nx.from_pandas_edgelist(edges, source=source_col_label, target=target_col_label, create_using=nx.Graph if not directed else nx.DiGraph)
print(f"#Nodes: {G.number_of_nodes()}, #Edges: {G.number_of_edges()}")
assert G.number_of_edges() == edges.shape[0]
assert G.number_of_edges() == nxG.number_of_edges()
assert G.number_of_nodes() == nxG.number_of_nodes()


# Centrality calculations

def get_betweenness(cugraph_G):
    bc = cugraph.betweenness_centrality(cugraph_G)
    return bc
def get_eigen(cugraph_G):
    c = cugraph.eigenvector_centrality(cugraph_G)
    return c
def get_degree(cugraph_G):
    c = cugraph.degree_centrality(cugraph_G)
    return c
def get_pagerank(cugraph_G):
    c, converged = cugraph.pagerank(cugraph_G, fail_on_nonconvergence=False)
    if not converged :
        print("PageRank did not converge")
    return c

centralities = []
# We calculate the centralities
centralities.append(get_betweenness(G).to_pandas().set_index('vertex'))
centralities.append(get_eigen(G).to_pandas().set_index('vertex'))
centralities.append(get_degree(G).to_pandas().set_index('vertex'))
centralities.append(get_pagerank(G).to_pandas().set_index('vertex'))


# Combine the centralities into a single dataframe
centrality_df = pd.concat(centralities, axis=1, sort=False).reset_index().rename(columns={'vertex': node_id_col_label})

# Save the centralities to a file
# The first column 'vertex' contains the vertex ID, and the
# rest of the columns are centralities
centrality_df.to_csv(output, index=False)



# %% 
