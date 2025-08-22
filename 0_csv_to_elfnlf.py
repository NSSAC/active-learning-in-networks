"""
Generate ELFNLF representations of the transactions (no node features)
"""
# %%
import numpy as np
import pandas as pd
import sys
import os
import json
from datetime import datetime

csv_file = sys.argv[1]
currency_conversion_map = sys.argv[2]
maps_path = sys.argv[3]
output_path = sys.argv[4]

print("csv", csv_file)
print("output_path", output_path)
# Load the CSV with renamed columns
df = pd.read_csv(csv_file, names=[
    'time', 'source_bank', 'source_id',
    'target_bank', 'target_id',
    'recv_amount', 'recv_curr',
    'paid_amount', 'paid_curr',
    'format', 'laundering'
], header=0)
name = os.path.split(csv_file)[1].replace('.csv', '')
# Do the logic for time stamps
df['time'] = df['time'].apply(lambda x: int((datetime.strptime(x, "%Y/%m/%d %H:%M")).timestamp()))

folder_name = os.path.join(output_path, name)
os.makedirs(folder_name,exist_ok=True)

# Use only account ID for nodes
df['source_id'] = df['source_id'].astype(str)
df['target_id'] = df['target_id'].astype(str)

# Add amount in dollars
with open(currency_conversion_map) as fin:
    conversion_map = json.loads(fin.read())
conversion_map['US Dollar'] = 1.0
df['amt_dollar'] = df.apply(lambda row: row['recv_amount']*conversion_map[row['recv_curr']], axis=1)
df['log_amt_dollar'] = np.log10(df['amt_dollar'])

# Add time features: hour, day of week
# Convert Unix timestamps back to datetime objects and extract day of week and hour
df['day_of_week'] = df['time'].apply(lambda x: datetime.fromtimestamp(x).weekday())  # 0=Monday, 6=Sunday
df['hour_of_day'] = df['time'].apply(lambda x: datetime.fromtimestamp(x).hour)

# If you want day names instead of numbers
df['day_name'] = df['time'].apply(lambda x: datetime.fromtimestamp(x).strftime('%A'))  # 'Monday', 'Tuesday', etc.
# Logic to map string values to numbers
mapped_columns = {'format':['format'], 'curr':['recv_curr', 'paid_curr']}
maps = {}
def map_file_name(key):
    return key+'.json'
if not os.path.isdir(maps_path):
    os.makedirs(maps_path, exist_ok=True)
for key in mapped_columns.keys():
    if os.path.isfile(os.path.join(maps_path,map_file_name(key))):
        maps[key] = json.loads(open(os.path.join(maps_path, map_file_name(key)), 'r').read())
    else:
        maps[key] = {}
for key, cols in mapped_columns.items():
    vals = set()
    for col in cols:
        vals |= set(df[col])
    for val in vals:
        if val not in maps[key].keys():
            maps[key][val] = len(maps[key])
    with open(os.path.join(maps_path, map_file_name(key)), 'w') as fout:
        fout.write(json.dumps(maps[key], indent=2))
for key, cols in mapped_columns.items():
    for col in cols:
        df[col] = df[col].map(maps[key])
# Add edge features (bank ID, amount, currency, etc.)
edge_features = df.reset_index(drop=True)
with_loops_folder = os.path.join(folder_name,'loops')
os.makedirs(with_loops_folder,exist_ok=True)

edge_features[['source_id', 'target_id']].to_csv(os.path.join(with_loops_folder,'edges.csv'), index=True, index_label='edge_id')
edge_features[[col for col in edge_features.columns if col not in ['source_id', 'target_id']]].to_csv(os.path.join(with_loops_folder, 'edges_features.csv'), index=True, index_label='edge_id')
print(os.path.join(with_loops_folder,'edges.csv'))
print(os.path.join(with_loops_folder, 'edges_features.csv'))

for edge_list, ef_folder in [(edge_features, with_loops_folder)]:
    # Identify illicit nodes (from laundering transactions)
    laundering_df = edge_list[edge_list['laundering'] == 1]
    illicit_nodes = set(laundering_df['source_id']) | set(laundering_df['target_id'])

    # All nodes
    all_nodes = set(edge_list['source_id']) | set(edge_list['target_id'])

    # Create node_labels.csv (NLF)
    node_labels = pd.DataFrame({
        'node_id': list(all_nodes),
        'label': [1 if node in illicit_nodes else 0 for node in all_nodes]
    })
    node_labels.to_csv(os.path.join(ef_folder,'node_labels.csv'), index=False)
    node_labels['node_id'].to_csv(os.path.join(ef_folder, 'nodes.csv'), index=False)
    print(os.path.join(ef_folder,'node_labels.csv'))
    print(os.path.join(ef_folder, 'nodes.csv'))
