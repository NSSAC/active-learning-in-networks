# topk_analysis.py

from utils import read_offshore
import pandas as pd
import sys
import numpy as np
import matplotlib.pyplot as plt

# Read data
node_files, relationships = read_offshore('.cache')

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
    
    if 'node_id' in df.columns:
        df['node_id'] = df['node_id'].astype(str).str.strip()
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

# Handle missing nodes
missing_nodes = topk_data[~topk_data['vertex'].astype(str).str.strip().isin(
    merged_data['node_id'].astype(str).str.strip())] if not merged_data.empty else topk_data

if not missing_nodes.empty:
    print(f"\nWarning: {missing_nodes.shape[0]} node(s) in top-K have no corresponding node data.")
    print("List of Missing Nodes:")
    print(missing_nodes[['vertex']])
    
    unknown_data = missing_nodes.copy()
    unknown_data = unknown_data.rename(columns={'vertex': 'node_id'})
    unknown_data['node_type'] = 'unknown'
    merged_data = pd.concat([merged_data, unknown_data], ignore_index=True)
else:
    print("\nAll top-K nodes have corresponding node data.")

topk_data = topk_data.rename(columns={'vertex': 'node_id'})
merged_data['node_id'] = merged_data['node_id'].astype(str)
topk_data['node_id'] = topk_data['node_id'].astype(str)

output_file = 'topk_full_data.csv'

try:
    merged_data = merged_data.merge(topk_data[['node_id', 'score']], on='node_id', how='left')
    merged_data.to_csv(output_file, index=False)
    print(f"\nMerged data successfully saved to '{output_file}'.")
except Exception as e:
    print(f"Error merging or saving data: {e}")
    sys.exit(1)

# Year-based analysis
if 'incorporation_date' in merged_data.columns:
    merged_data['incorporation_date'] = pd.to_datetime(
        merged_data['incorporation_date'], format='%d-%b-%Y', errors='coerce'
    )
    merged_data['year'] = merged_data['incorporation_date'].dt.year
    merged_data = merged_data.dropna(subset=['year'])
    
    yearly_topk = {}
    unique_years = sorted(merged_data['year'].dropna().unique())
    K = 100
    
    if len(unique_years) == 0:
        print("\nNo valid year data available for year-based slicing.")
        sys.exit(0)
    
    for year in unique_years:
        yearly_data = merged_data[merged_data['year'] == year]
        yearly_data_sorted = yearly_data.sort_values(by='score', ascending=False)
        topk_year = yearly_data_sorted['node_id'].head(K).tolist()
        yearly_topk[year] = topk_year
        print(f"Year {year}: {len(topk_year)} top-K nodes identified.")
    
    yearly_output_file = "yearly_topk_nodes.csv"
    yearly_topk_df = pd.DataFrame.from_dict(yearly_topk, orient='index').transpose()
    yearly_topk_df.to_csv(yearly_output_file, index=False)
    print(f"\nYearly top-K nodes saved to '{yearly_output_file}'.")

    jaccard_values = []
    jaccard_years = []
    
    if len(unique_years) > 1:
        for i in range(len(unique_years)-1):
            y1 = unique_years[i]
            y2 = unique_years[i+1]
            set_y1 = set(yearly_topk[y1])
            set_y2 = set(yearly_topk[y2])
            intersection = set_y1.intersection(set_y2)
            union = set_y1.union(set_y2)
            jaccard = len(intersection) / len(union) if len(union) > 0 else 0.0
            jaccard_values.append(jaccard)
            jaccard_years.append((y1, y2))
            print(f"Jaccard similarity between {y1} and {y2}: {jaccard:.4f}")
        
        x_labels = [f"{pair[0]}-{pair[1]}" for pair in jaccard_years]
        plt.figure(figsize=(8, 4))
        plt.plot(x_labels, jaccard_values, marker='o')
        plt.title("Jaccard Similarity of Top-K Nodes Between Consecutive Years")
        plt.xlabel("Year Pair")
        plt.ylabel("Jaccard Similarity")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("yearly_jaccard_plot.png")
        print("\nJaccard similarity plot saved to 'yearly_jaccard_plot.png'.")
    else:
        print("\nOnly one year of data available, cannot compute Jaccard similarity across years.")
else:
    print("\nNo 'incorporation_date' column found. Cannot perform year-based analysis.")
