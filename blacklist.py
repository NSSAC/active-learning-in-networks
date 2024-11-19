'''
This file uses a dataset from "opensanctions" to find nodes that
are "blacklisted" i.e. anomolous nodes
'''
# %%
import json
from datetime import datetime
import pandas as pd
import urllib.request
import numpy as np
import networkx as nx
import time
import os
import sys

if len(sys.argv) >= 2:
    output_file_prefix = sys.argv[1]
else:
    output_file_prefix = datetime.now().strftime("%Y%m%d")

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
opensanctions_URL = 'https://data.opensanctions.org/datasets'
# Sanction database txt files
sources_raw = [
    ## Consolidated dataset
    ('sanctions', '20210901'),
    ## Datasets from Joersti et al.
    ('un_sc_sanctions', '20210901'),
    ('ua_sfms_blacklist','20210901'),
    ('ch_seco_sanctions','20210901'),
    ('us_ofac_cons','20210901'),
    ('us_bis_denied','20210901'),
    ('gb_hmt_sanctions', '20210901'),
    ('kg_fiu_national', '20210901'),
    ('eu_fsf', '20210901'),
    ## Additional EU
    #('eu_travel_bans','20210901'),
    #('eu_edes', '20210901'),
    #('eu_esma_sanctions', '20210901'),
    #('eu_esma_saris', '20210901'),
    #('eu_sanctions_map', '20210901')
]
def download_files(sources, file_type, out_folder='.cache'):
    # Download the files
    files = []
    links = []
    if os.path.isdir(out_folder) == False:
        os.mkdir(out_folder)
    for i, (name, date) in enumerate(sources):
        path = os.path.join(out_folder, name,date,file_type)
        url = f"{opensanctions_URL}/{date}/{name}/{file_type}"
        links.append(url)
        if not os.path.isfile(path):
            print(f"Downloading {name} from {url}")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(url, path)
        else:
            print(f"Found {name}")
        files.append(path)
    return files, links
# Donwload and read txt file names
def read_txt_names(sources, out_folder='.cache'):
    # Read the names in the blacklist files into a single list
    files, links = download_files(sources, 'names.txt', out_folder)
    blacklist = []
    for blacklist_file in files:
        with open(blacklist_file) as fin:
            for line in fin.readlines():
                blacklist.append(line.strip())
    # put all the names into a single dataframe and remove duplicates
    blacklist_names = pd.DataFrame(blacklist, columns=['name']).drop_duplicates()
    return blacklist_names, links

# Download and read the names in csvs
def read_csv(sources, out_folder='.cache'):
    files, links = download_files(sources, 'targets.simple.csv', out_folder)
    blacklist = []
    for blacklist_file in files:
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
    return blacklist_names, links
USE_TODAY = True
USE_TXT = True
USE_CSV = True
links_used = []
if USE_TODAY:
    today = datetime.now().strftime("%Y%m%d")
    for i in range(len(sources_raw)):
        sources_raw[i] = (sources_raw[i][0], today)
print(today)
if USE_CSV:
    print(f"Using {len(sources_raw)} CSV sources")
    blacklist_names_csv, links = read_csv(sources_raw)
    links_used+=links
else:
    blacklist_names_csv = pd.DataFrame([], columns=['name'])
if USE_TXT:
    print(f"Using {len(sources_raw)} txt sources")
    blacklist_names_txt, links = read_txt_names(sources_raw)
    links_used += links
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
csv_filename = f'{output_file_prefix}_blacklist.csv'
metadata_filename = f'{output_file_prefix}_metadata.json'
print(f"CSV file: {csv_filename}, metadata: {metadata_filename}")
pd.DataFrame(blacklist_in_offshore).to_csv(csv_filename, index=False)
metadata = {'date': datetime.now().strftime("%Y%m%d"), 'inks': links_used}
with open(metadata_filename, 'w') as fout:
    fout.write(json.dumps(metadata, indent=2))

