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
import regex as re


opensanctions_URL = 'https://data.opensanctions.org/datasets'
# Sanction database txt files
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
            print(f"Found {path}")
        files.append(path)
    return files, links
def extract_subtext(text, left_side, right_side):
    query = fr'{left_side}(.*?){right_side}'
    # Use regex to extract all quoted substrings
    quoted_parts = re.findall(query, text)
    # Replace quoted substrings in the original text with placeholders
    remaining_text = re.sub(query, '', text)
    # Strip excess whitespace from remaining text
    remaining_text = remaining_text.strip()
    return quoted_parts, remaining_text
# Donwload and read txt file names
def read_txt_names(sources, out_folder='.cache'):
    # Read the names in the blacklist files into a single list
    files, links = download_files(sources, 'names.txt', out_folder)
    blacklist = []
    for blacklist_file in files:
        with open(blacklist_file) as fin:
            for line in fin.readlines():
                for sep in [';']:
                    for word in line.strip().split(sep):
                        blacklist.append(word)
                        #for left, right in [('"', '"'), ('\(', '\)'), ("'", "'"), ('{', '}'), ('[', ']')]:
                        #    quoted, remaining = extract_subtext(word, left, right)
                        #    blacklist+=quoted
                        #    blacklist+=remaining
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
def generate_blacklist_from_opensanctions(sources_and_dates, use_today, use_txt, use_csv):
    for sd in sources_and_dates:
        if len(sd) ==1 and not use_today:
            raise ValueError(f"Souce {sd} doesn't have a time but use_today is false. Set to true and try again")
    if use_today:
        print("Using today")
        today = datetime.now().strftime("%Y%m%d")
        for i in range(len(sources_and_dates)):
            sources_and_dates[i] = (sources_and_dates[i][0], today)
    print(f"Using {len(sources_and_dates)} sources")
    links_used = []
    if use_csv:
        blacklist_names_csv, links = read_csv(sources_and_dates)
        links_used+=links
    else:
        blacklist_names_csv = pd.DataFrame([], columns=['name'])
    if use_txt:
        blacklist_names_txt, links = read_txt_names(sources_and_dates)
        links_used += links
    else:
        blacklist_names_txt = pd.DataFrame([], columns=['name'])

    blacklist_names = pd.concat([blacklist_names_csv, blacklist_names_txt]).drop_duplicates()
    return blacklist_names, links_used

def clean_text(text):
    # Use Unicode property for letters (\p{L}) and numbers (\p{N})
    return re.sub(r'[^\p{L}\p{N}\p{M}]', '', text, flags=re.UNICODE).strip()
def apply_blacklist_to_nodes(blacklist_names, node_sets, uniform_case, remove_specials):
    blacklisted_nodes = []
    if uniform_case or remove_specials:
        for i in range(len(node_sets)):
            node_sets[i] = node_sets[i].copy()
            node_sets[i]['orig_name'] = node_sets[i]['name']
            if uniform_case:
                node_sets[i]['name'] = node_sets[i]['name'].str.lower()
            if remove_specials:
                node_sets[i]['name'] = node_sets[i]['name'].apply(clean_text)
            node_sets[i] = node_sets[i][node_sets[i]['name'].str.strip() != '']
        blacklist_names = blacklist_names.copy()
        blacklist_names['orig_name'] = blacklist_names['name']
        if uniform_case:
            blacklist_names['name'] = blacklist_names['name'].str.lower()
        if remove_specials:
            blacklist_names['name'] = blacklist_names['name'].apply(clean_text)
        blacklist_names = blacklist_names[blacklist_names['name'].str.strip() != '']
    for node_set in node_sets:
        blacklisted_nodes.append(node_set.merge(blacklist_names, on='name', how='inner', suffixes=('_bl', '_ns')))
    # For each table of nodes in offshore, find the names that occur in the 
    # opensanctions databases
    if uniform_case or remove_specials:
        for bn in blacklisted_nodes:
            bn['matched_string'] = bn['name']
            bn['name'] = bn['orig_name_ns']
            bn['name_bl'] = bn['orig_name_bl']
    blacklist_total = pd.concat(
        [df[['name', 'name_bl','node_id', 'matched_string']] for df in blacklisted_nodes], ignore_index=True).drop_duplicates(subset=['node_id'])
    return blacklist_total
def generate_blacklist_from_config(file_path, nodes, format='json', return_links=False):
    if format == 'json':
        with open(file_path, 'r', encoding='utf-8') as fin:
            config = json.loads(fin.read())
    else:
        raise ValueError(f"generate_blacklist_from_opensanctions does not support {format}")
    datasets = config['datasets']
    uniform_case = config['uniform_case']
    use_txt = config['use_txt']
    use_csv = config['use_csv']
    use_today = config['use_today']
    uniform_case = config['uniform_case']
    remove_specials = config['remove_specials']
    blacklist_names, links_used = generate_blacklist_from_opensanctions(datasets, use_csv=use_csv, use_txt=use_txt, use_today=use_today)
    #nodes, relationships = read_offshore('.cache')
    blacklist = apply_blacklist_to_nodes(blacklist_names,list(nodes.values()), uniform_case=uniform_case, remove_specials=remove_specials) 
    print(f"Using {blacklist.shape[0]} blacklisted nodes", flush=True)
    if return_links: 
        output = (blacklist, links_used)
    else:
        output = blacklist
    return output

if __name__=='__main__':
    import argparse
    from utils import read_offshore

    LABEL_COL='label'
    parser = argparse.ArgumentParser(description='Generate a blacklist file')
    parser.add_argument('--blacklist_config', help='config for blacklist', required=True)
    parser.add_argument('--output', help='Where to print blacklist file', required=True)
    args = parser.parse_args()
    blacklist_config = args.blacklist_config
    output = args.output
    # Read the offshore dataset
    node_files, relationships = read_offshore('.cache', 
    drop_duplicates=True, 
    duplicate_removal_key=['node_id_start', 'node_id_end'],
    fill_na_sourceID=False, 
    sub_same_as=False)
    blacklist, links_used = generate_blacklist_from_config(blacklist_config, nodes=node_files, format='json', return_links=True)
    blacklist: pd.DataFrame
    blacklist.to_csv(output, index=False) 
    metadata = {'date': datetime.now().strftime("%Y%m%d"), 'links': links_used}
    metadata_filename = output+'_metadata.json'
    with open(metadata_filename, 'w') as fout:
        fout.write(json.dumps(metadata, indent=2))
    # The relationships table contains the edges (relationships) 
    #sources_raw = [
    #    ## Consolidated dataset
    #    ('sanctions', '20241121'),
    #    ## Datasets from Joersti et al.
    #    #('un_sc_sanctions', '20210901'),
    #    #('ua_sfms_blacklist','20210901'),
    #    #('ch_seco_sanctions','20210901'),
    #    #('us_ofac_cons','20210901'),
    #    #('us_bis_denied','20210901'),
    #    #('gb_hmt_sanctions', '20210901'),
    #    #('kg_fiu_national', '20210901'),
    #    #('eu_fsf', '20210901'),
    #    ## Additional EU
    #    #('eu_travel_bans','20210901'),
    #    #('eu_edes', '20210901'),
    #    #('eu_esma_sanctions', '20210901'),
    #    #('eu_esma_saris', '20210901'),
    #    #('eu_sanctions_map', '20210901')
    #]
    ## Each one of these files contains a table of information about a type
    ## of nodes.
    #addresses = node_files['addresses']
    #entities = node_files['entities']
    #intermediaries = node_files['intermediaries']
    #officers = node_files['officers']
    #others = node_files['others']

    #if len(sys.argv) >= 2:
    #    output_file_prefix = sys.argv[1]
    #else:
    #    output_file_prefix = datetime.now().strftime("%Y%m%d")
    #use_today = False
    #use_txt = True
    #use_csv = False
    #uniform_case=True
    #remove_specials=True
    #blacklist_names, links_used = generate_blacklist_from_opensanctions(sources_raw, use_csv=use_csv, use_txt=use_txt, use_today=use_today)
    #blacklisted_nodes = apply_blacklist_to_nodes(blacklist_names, [addresses, entities, intermediaries, officers, others], uniform_case=True, remove_specials=True) 
    #print(f"Total blacklisted nodes: {blacklisted_nodes.shape[0]}")
    ## Save the blacklist table
    #panama_relationships = relationships[relationships['sourceID'] == 'Panama Papers']
    #panama_nodes = pd.DataFrame(pd.concat([panama_relationships['node_id_start'], panama_relationships['node_id_end']]).unique(), columns=['node_id'])
    #print(f"Total blacklisted nodes in PP: {panama_nodes.merge(blacklisted_nodes, on='node_id').shape[0]}")
    #csv_filename = f'{output_file_prefix}_blacklist.csv'
    #metadata_filename = f'{output_file_prefix}_metadata.json'
    #print(f"CSV file: {csv_filename}, metadata: {metadata_filename}")
    #pd.DataFrame(blacklisted_nodes).to_csv(csv_filename, index=False)
    #metadata = {'date': datetime.now().strftime("%Y%m%d"), 'inks': links_used}
    #with open(metadata_filename, 'w') as fout:
    #    fout.write(json.dumps(metadata, indent=2))

