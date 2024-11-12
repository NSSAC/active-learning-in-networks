'''
This file uses a dataset from "opensanctions" to find nodes that
are "blacklisted" i.e. anomolous nodes
'''
# %%
import pandas as pd
import urllib.request
import numpy as np
import networkx as nx
import time
import os

# Read the node information tables
addresses = pd.read_csv('nodes-addresses.csv')
entities = pd.read_csv('nodes-entities.csv', low_memory=False)
entities['name'] = entities['name'].apply(lambda x: str(x).strip())
intermediaries = pd.read_csv('nodes-intermediaries.csv', low_memory=False)
intermediaries['name'] = intermediaries['name'].apply(lambda x: str(x).strip())
officers = pd.read_csv('nodes-officers.csv', low_memory=False)
officers['name'] = officers['name'].apply(lambda x: str(x).strip())
others = pd.read_csv('nodes-others.csv', low_memory=False)
others['name'] = others['name'].apply(lambda x: str(x).strip())
# Read the edge information table
relationships = pd.read_csv('relationships.csv')

# Download the opensanctions database
sources = [
    ('https://data.opensanctions.org/datasets/20241106/sanctions/names.txt?v=20241106194704-hjk', 'consol.txt'),
]
out_folder='blacklist_files'
if os.path.isdir(out_folder) == False:
    os.mkdir(out_folder)
for i, (link, name) in enumerate(sources):
    path = os.path.join(out_folder, name)
    if not os.path.isfile(path):
        urllib.request.urlretrieve(link, path)
    sources[i] = (link, name, path)

# Read the names in the blacklist
blacklist = []
for _, _, blacklist_file in sources:
    with open(blacklist_file) as fin:
        for line in fin.readlines():
            blacklist.append(line.strip())
# For each table of nodes in offshore, find the names that occur in the 
# opensanctions database
blacklist_df = pd.DataFrame(blacklist, columns=['name'])        
blacklisted_entities = entities.merge(blacklist_df, on='name')
blacklisted_intermediaries = intermediaries.merge(blacklist_df, on='name')
blacklisted_officers = officers.merge(blacklist_df, on='name')
blacklisted_others = others.merge(blacklist_df, on='name')

blacklist_in_offshore = pd.concat(
    [df[['name','node_id']] for df in [blacklisted_entities, blacklisted_intermediaries, blacklisted_officers, blacklisted_others]], ignore_index=True).drop_duplicates(subset=['node_id'])

# Save the blacklist table
print(f"Total blacklisted: {blacklist_in_offshore.shape[0]}")
pd.DataFrame(blacklist_in_offshore).to_csv('blacklist.csv', index=False)