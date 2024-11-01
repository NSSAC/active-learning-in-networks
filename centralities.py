# %%
import pandas as pd
import numpy as np
import networkx as nx
import cugraph
import time

# %%
addresses = pd.read_csv('nodes-addresses.csv')
entities = pd.read_csv('nodes-entities.csv', low_memory=False)
intermediaries = pd.read_csv('nodes-intermediaries.csv', low_memory=False)
officers = pd.read_csv('nodes-officers.csv', low_memory=False)
others = pd.read_csv('nodes-others.csv', low_memory=False)
relationships = pd.read_csv('relationships.csv')

# %%
panama_relationships = relationships[relationships['sourceID'] == 'Panama Papers']
panama_nodes = pd.concat([panama_relationships['node_id_start'], panama_relationships['node_id_end']]).unique()
panama_addresses = addresses['node_id'].isin(panama_nodes)
panama_entities = entities['node_id'].isin(panama_nodes)
panama_intermediaries = intermediaries['node_id'].isin(panama_nodes)
panama_officers = officers['node_id'].isin(panama_nodes)
panama_others = others['node_id'].isin(panama_nodes)

# %%
#graph = panama_relationships.head(n=10000)
graph = panama_relationships

# %%
gpu= True

# %%
G = cugraph.Graph(directed=True)
G.from_pandas_edgelist(graph, source='node_id_start', destination='node_id_end')


# %% [markdown]
# # Centrality calculations

# %%
# Create a store for centrality values
centralities = {}

# %% [markdown]
# ## Betweenness

# %%
def get_betweenness(cugraph_G):
    bc = cugraph.betweenness_centrality(cugraph_G)
    bc_vertex, bc_values = bc['vertex'], bc['betweenness_centrality']
    return bc_vertex, bc_values
def get_eigen(cugraph_G):
    c = cugraph.eigenvector_centrality(cugraph_G)
    c_vertex, c_values = c['vertex'], c['eigenvector_centrality']
    return c_vertex, c_values
def get_degree(cugraph_G):
    c = cugraph.degree_centrality(cugraph_G)
    c_vertex, c_values = c['vertex'], c['degree_centrality']
    return c_vertex, c_values
def get_pagerank(cugraph_G):
    c, converged = cugraph.pagerank(cugraph_G, fail_on_nonconvergence=False)
    c_vertex, c_values = c['vertex'], c['pagerank']
    if not converged :
        print("PageRank did not converge")
    return c_vertex, c_values

# %%
centralities['betweenness'] = get_betweenness(G)
centralities['eigenvector'] = get_eigen(G)
centralities['degree_centrality'] = get_degree(G)
centralities['pagerank'] = get_pagerank(G)

# %% [markdown]
# # Compile the centralities

# %%
centrality_dicts = {}
# Too much effort
for centrality_label, (vertex, values) in centralities.items():
    vertex_inv = vertex.to_pandas().reset_index().set_index('vertex')
    values = values.to_pandas()
    if 'vertex' not in centrality_dicts.keys():
        centrality_dicts['vertex'] = vertex_inv.index.values
        centrality_dicts[centrality_label] = values.to_numpy().tolist()
    else:
        centrality_dicts[centrality_label] = values.loc[vertex_inv.loc[centrality_dicts['vertex']]['index']].to_numpy().tolist()
centrality_df = pd.DataFrame(centrality_dicts) 
centrality_df.to_csv('centralities.csv')



# %% 