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

def read_offshore(cache_path):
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
    # This table contains the edges (relationships) in the network
    # The columns `node_start_id` and `node_start_end` contain the 
    # source and destination of each relationship
    relationships = pd.read_csv(files['relationships'], low_memory=False)
    return {'addresses': addresses, 'entities': entities, 'intermediaries': intermediaries, 'officers': officers, 'others': others}, relationships

# Read the offshore dataset
node_files, relationships = read_offshore('.cache')
# The relationships table contains the edges (relationships) 

# Each one of these files contains a table of information about a type
# of nodes.
addresses = node_files['addresses']
entities = node_files['entities']
intermediaries = node_files['intermediaries']
officers = node_files['officers']
others = node_files['others']
# Formatting
entities['name'] = entities['name'].apply(lambda x: str(x).strip())
intermediaries['name'] = intermediaries['name'].apply(lambda x: str(x).strip())
officers['name'] = officers['name'].apply(lambda x: str(x).strip())
others['name'] = others['name'].apply(lambda x: str(x).strip())
addresses['name'] = addresses['name'].apply(lambda x: str(x).strip())

# Sanction database txt files
sources_txt = [
    ## Consolidated dataset
    ('https://data.opensanctions.org/datasets/20241118/sanctions/names.txt?v=20241118194703-hzh', 'consolidated.txt'),
    ## Datasets from Joersti et al.
    ('https://data.opensanctions.org/datasets/20241106/un_sc_sanctions/names.txt?v=20241106200104-fzg', 'UN'),
    ('https://data.opensanctions.org/datasets/20241106/ua_sfms_blacklist/names.txt?v=20241106212603-cjr','Ukraine'),
    ('https://data.opensanctions.org/datasets/20241106/ch_seco_sanctions/names.txt?v=20241106220902-gkv','swiss'),
    ('https://data.opensanctions.org/datasets/20241106/us_ofac_cons/names.txt?v=20241106223502-dsx','US'),
    ('https://data.opensanctions.org/datasets/20241106/us_bis_denied/names.txt?v=20241106165714-hdt','denied'),
    ('https://data.opensanctions.org/datasets/20241106/gb_hmt_sanctions/names.txt?v=20241106221402-dws', 'uk'),
    ('https://data.opensanctions.org/datasets/20241106/kg_fiu_national/names.txt?v=20241106095704-clv', 'kyrgzu'),
    ('https://data.opensanctions.org/datasets/20241106/eu_fsf/names.txt?v=20241106225702-fia', 'eu1'),
    ('https://data.opensanctions.org/datasets/20241119/eu_travel_bans/names.txt?v=20241119003704-kff','eu2'),
    ('https://data.opensanctions.org/datasets/20241118/eu_edes/names.txt?v=20241118210903-ftl', 'eu3'),
    ('https://data.opensanctions.org/datasets/20241118/eu_esma_sanctions/names.txt?v=20241118092106-hpb', 'eu4'),
    ('https://data.opensanctions.org/datasets/20241118/eu_esma_saris/names.txt?v=20241118190703-bqz', 'eu5'),
    ('https://data.opensanctions.org/datasets/20241119/eu_sanctions_map/names.txt?v=20241119004805-hzk', 'eu6')
]
# Sanction database csv files
sources_csv = [
    ## Consolidated dataset
    ('https://data.opensanctions.org/datasets/20241112/sanctions/targets.simple.csv?v=20241112134709-bjn', 'consol.csv'),
    ## Datasets from Joersti et al.
    ('https://data.opensanctions.org/datasets/20241106/un_sc_sanctions/targets.simple.csv?v=20241106200104-fzg', 'un.csv'),
    ('https://data.opensanctions.org/datasets/20241106/ua_sfms_blacklist/targets.simple.csv?v=20241106212603-cjr', 'ikrain.csv'),
    ('https://data.opensanctions.org/datasets/20241106/ch_seco_sanctions/targets.simple.csv?v=20241106220902-gkv', 'swiss.csv'),
    ('https://data.opensanctions.org/datasets/20241106/us_ofac_cons/targets.simple.csv?v=20241106223502-dsx', 'us.csv'),
    ('https://data.opensanctions.org/datasets/20241106/us_bis_denied/targets.simple.csv?v=20241106165714-hdt', 'denied.csv'),
    ('https://data.opensanctions.org/datasets/20241106/gb_hmt_sanctions/targets.simple.csv?v=20241106221402-dws','uk.csv'),
    ('https://data.opensanctions.org/datasets/20241106/kg_fiu_national/targets.simple.csv?v=20241106095704-clv','k.csv'),
    ('https://data.opensanctions.org/datasets/20241106/eu_fsf/targets.simple.csv?v=20241106225702-fia','eu1'),
    ('https://data.opensanctions.org/datasets/20241119/eu_travel_bans/targets.simple.csv?v=20241119003704-kff','eu2'),
    ('https://data.opensanctions.org/datasets/20241119/eu_travel_bans/targets.simple.csv?v=20241119003704-kff','eu2'),
    ('https://data.opensanctions.org/datasets/20241118/eu_edes/targets.simple.csv?v=20241118210903-ftl','eu3'),
    ('https://data.opensanctions.org/datasets/20241118/eu_esma_sanctions/targets.simple.csv?v=20241118092106-hpb','eu3'),
    ('https://data.opensanctions.org/datasets/20241118/eu_esma_saris/targets.simple.csv?v=20241118190703-bqz','eu4'),
    ('https://data.opensanctions.org/datasets/20241119/eu_sanctions_map/targets.simple.csv?v=20241119004805-hzk','eu5'),
]
# Donwload and read txt file names
def read_txt_names(sources, out_folder='blacklist_txt'):
    # Download the files
    if os.path.isdir(out_folder) == False:
        os.mkdir(out_folder)
    for i, (link, name) in enumerate(sources):
        path = os.path.join(out_folder, name)
        if not os.path.isfile(path):
            urllib.request.urlretrieve(link, path)
        sources[i] = (link, name, path)

    # Read the names in the blacklist files into a single list
    blacklist = []
    for _, _, blacklist_file in sources:
        with open(blacklist_file) as fin:
            for line in fin.readlines():
                blacklist.append(line.strip())
    # put all the names into a single dataframe and remove duplicates
    blacklist_names = pd.DataFrame(blacklist, columns=['name']).drop_duplicates()
    return blacklist_names

# Download and read the names in csvs
def read_csv(sources, out_folder='blacklist_csv'):
    if os.path.isdir(out_folder) == False:
        os.mkdir(out_folder)
    for i, (link, name) in enumerate(sources):
        path = os.path.join(out_folder, name)
        if not os.path.isfile(path):
            urllib.request.urlretrieve(link, path)
        sources[i] = (link, name, path)

    blacklist = []
    for _, _, blacklist_file in sources:
        blacklist.append(pd.read_csv(blacklist_file))
    blacklist_df = pd.concat(blacklist).drop_duplicates()
    # Aliases are alternative names of nodes
    aliases = blacklist_df['aliases'].unique()
    alias_list = []
    for a in aliases:
        if isinstance(a, str):
            if '"' in a:
                try:
                    # Process it like a bash list of quote sorrounded
                    # strings
                    alias_list+=shlex.split(a)
                    continue
                except:
                    pass
            if ';' in a:
                alias_list+=a.split(';')
            else:
                alias_list.append(a)
    # Add the names and aliase to a single Series
    blacklist_names = pd.concat([blacklist_df['name'], pd.DataFrame(alias_list, columns=['name'])], axis=0).drop_duplicates()
    return blacklist_names
USE_TXT = True
USE_CSV = True
if USE_CSV:
    print(f"Using {len(sources_csv)} CSV sources")
    blacklist_names_csv = read_csv(sources_csv)
else:
    blacklist_names_csv = pd.DataFrame([], columns=['name'])
if USE_TXT:
    print(f"Using {len(sources_txt)} txt sources")
    blacklist_names_txt = read_txt_names(sources_txt)
else:
    blacklist_names_txt = pd.DataFrame([], columns=['name'])

blacklist_names = pd.concat([blacklist_names_csv, blacklist_names_txt]).drop_duplicates()

# For each table of nodes in offshore, find the names that occur in the 
# opensanctions databases
print("Total blacklisted:", blacklist_names.shape[0])
blacklisted_entities = entities.merge(blacklist_names, on='name', how='inner')
print(f"Blacklisted nodes in entities: {blacklisted_entities.shape[0]}")
blacklisted_intermediaries = intermediaries.merge(blacklist_names, on='name', how='inner')
print(f"Blacklisted nodes in intermedieaties: {blacklisted_intermediaries.shape[0]}")
blacklisted_officers = officers.merge(blacklist_names, on='name', how='inner')
print(f"Blacklisted nodes in officers: {blacklisted_officers.shape[0]}")
blacklisted_others = others.merge(blacklist_names, on='name', how='inner')
print(f"Blacklisted nodes in others: {blacklisted_others.shape[0]}")
blacklisted_addresses = addresses.merge(blacklist_names, on='name', how='inner')
print(f"Blacklisted nodes in addresses: {blacklisted_addresses.shape[0]}")

blacklist_in_offshore = pd.concat(
    [df[['name','node_id']] for df in [blacklisted_entities, blacklisted_intermediaries, blacklisted_officers, blacklisted_others, blacklisted_addresses]], ignore_index=True).drop_duplicates(subset=['node_id'])

# Save the blacklist table
print(f"Total blacklisted in offshore: {blacklist_in_offshore.shape[0]}")
# We select the relationships of the panama papers graph
panama_relationships = relationships[relationships['sourceID'] == 'Panama Papers']
# We select the nodes of the panama papers graph
panama_nodes = pd.DataFrame(pd.concat([panama_relationships['node_id_start'], panama_relationships['node_id_end']]).unique(), columns=['node_id'])
print(f"Total blacklisted in Panama Papers: {blacklist_in_offshore.merge(panama_nodes, on='node_id', how='inner').shape[0]}")
pd.DataFrame(blacklist_in_offshore).to_csv('blacklist.csv', index=False)
