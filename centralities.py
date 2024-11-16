from utils import read_offshore
import pandas as pd
import numpy as np
import networkx as nx
import cugraph
import time

# Read the offshore dataset
node_files, relationships = read_offshore('.cache')
# The relationships table contains the edges (relationships) 
# in the network The columns `node_start_id` and `node_start_end` 
# contain the source and destination of each relationship

# Each one of these files contains a table of information about a type
# of nodes.
addresses = node_files['addresses']
entities = node_files['entities']
intermediaries = node_files['intermediaries']
officers = node_files['officers']
others = node_files['others']


# We select the relationships of the panama papers graph
panama_relationships = relationships[relationships['sourceID'] == 'Panama Papers']
# We select the nodes of the panama papers graph
panama_nodes = pd.concat([panama_relationships['node_id_start'], panama_relationships['node_id_end']]).unique()


#graph = panama_relationships.head(n=1000)
graph = panama_relationships

# Convert the graph into cuGraph format which allows us to use the GPU
# to calculate their centralities
G = cugraph.Graph(directed=True)
G.from_pandas_edgelist(graph, source='node_id_start', destination='node_id_end')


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
centrality_df = pd.concat(centralities, axis=1, sort=False).reset_index()

# Save the centralities to a file
# The first column 'vertex' contains the vertex ID, and the
# rest of the columns are centralities
centrality_df.to_csv('centralities.csv')



# %% 
