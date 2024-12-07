# topk_analysis.py

from utils import read_offshore
import pandas as pd
import sys
import numpy as np

node_files, relationships = read_offshore('.cache')

# The relationships table contains the edges (relationships) in the network.
# Each one of these files contains a table of information about a type of node.
addresses = node_files.get('addresses', pd.DataFrame())
entities = node_files.get('entities', pd.DataFrame())
intermediaries = node_files.get('intermediaries', pd.DataFrame())
officers = node_files.get('officers', pd.DataFrame())
others = node_files.get('others', pd.DataFrame())

topk_file_path = 'topk.csv'
try:
    topk_data = pd.read_csv(topk_file_path)
    print(f"Top-K data loaded successfully from '{topk_file_path}'.")
    print("\nTop 10 Elements in Top-K Data:")
    print(topk_data.head(10))
except FileNotFoundError:
    print(f"Error: The file '{topk_file_path}' was not found.")
    sys.exit(1)
except pd.errors.EmptyDataError:
    print(f"Error: The file '{topk_file_path}' is empty.")
    sys.exit(1)
except Exception as e:
    print(f"An unexpected error occurred while loading '{topk_file_path}': {e}")
    sys.exit(1)

vertices = topk_data['vertex'].astype(str).str.strip().tolist()

matched_nodes = []

for node_type, df in node_files.items():
    if df.empty:
        print(f"No data found for node type '{node_type}'. Skipping.")
        continue
    
    # Ensure 'node_id' is of type string and stripped of whitespace
    if 'node_id' in df.columns:
        df['node_id'] = df['node_id'].astype(str).str.strip()
        # Find rows where 'node_id' matches any of the top-K 'vertex' values
        matched = df[df['node_id'].isin(vertices)]
        if not matched.empty:
            matched_nodes.append(matched)
            print(f"Found {matched.shape[0]} matching node(s) in '{node_type}'.")
        else:
            print(f"No matching nodes found in '{node_type}'.")
    else:
        print(f"'node_id' not found in '{node_type}', skipping this node type.")

if matched_nodes:
    merged_data = pd.concat(matched_nodes, ignore_index=True)
    print(f"\nTotal matched nodes: {merged_data.shape[0]}")
else:
    print("\nNo matching nodes found in any node type files.")
    merged_data = pd.DataFrame()

missing_nodes = topk_data[~topk_data['vertex'].astype(str).str.strip().isin(merged_data['node_id'].astype(str).str.strip())] if not merged_data.empty else topk_data

if not missing_nodes.empty:
    print(f"\nWarning: {missing_nodes.shape[0]} node(s) in top-K have no corresponding node data.")
    print("List of Missing Nodes:")
    print(missing_nodes[['vertex']])
    
    # Add these missing nodes as unknown
    unknown_data = missing_nodes.copy()
    unknown_data = unknown_data.rename(columns={'vertex': 'node_id'})
    unknown_data['node_type'] = 'unknown'
    # Add any other necessary columns with NaN or default values
    merged_data = pd.concat([merged_data, unknown_data], ignore_index=True)
else:
    print("\nAll top-K nodes have corresponding node data.")

output_file = 'topk_full_data.csv'
try:
    merged_data.to_csv(output_file, index=False)
    print(f"\nMerged data successfully saved to '{output_file}'.")
except Exception as e:
    print(f"Error saving merged data to '{output_file}': {e}")
    sys.exit(1)


if 'incorporation_date' in merged_data.columns:
    # Parse the incorporation_date
    # Format from snippet: 25-APR-2005
    # We assume DD-MMM-YYYY format
    merged_data['incorporation_date'] = pd.to_datetime(
        merged_data['incorporation_date'], 
        format='%d-%b-%Y', 
        errors='coerce'
    )
    
    # Create a year column (if incorporation_date parsed successfully)
    merged_data['year'] = merged_data['incorporation_date'].dt.year
    
    # Some rows might be NaT (not a time), we drop them or they won't have a year
    # Create a decade column: decade = floor(year/10)*10
    merged_data['decade'] = (merged_data['year'] // 10) * 10
    
    # Filter topk nodes again for convenience
    topk_nodes = topk_data['vertex'].astype(str).str.strip().tolist()
    
    # Identify available decades
    available_decades = merged_data['decade'].dropna().unique()
    available_decades = np.sort(available_decades[~np.isnan(available_decades)])
    
    if len(available_decades) == 0:
        print("\nNo valid incorporation_date data available for decade-based slicing.")
    else:
        print("\nTop-K Nodes by Decade:")
        for dec in available_decades:
            # Filter merged_data for this decade
            subset = merged_data[merged_data['decade'] == dec]
            topk_in_decade = subset[subset['node_id'].isin(topk_nodes)]
            print(f"Decade {int(dec)}s:")
            if topk_in_decade.empty:
                print("  No top-K nodes found in this decade.")
            else:
                print(f"  {topk_in_decade['node_id'].unique()}")
else:
    print("\nNo 'incorporation_date' column found. Cannot slice by decade.")
