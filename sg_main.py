import pandas as pd
from utils import SOURCES_PREFIX, read_offshore
import argparse
from functools import partial
from subgraph_matching import get_sub_match_embedding, extract_ego_network, print_memory_usage
import tracemalloc
import signal
import numpy as np

parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--source', help='Source', required=True)
parser.add_argument('--output_file', help='results output json', required=True)
parser.add_argument('--start_node', help='start node', default=0, type=int)
parser.add_argument('--end_node', help='end node', default=-1, type=int)
parser.add_argument('--worker_num', help='worker num for output', default=-1)
parser.add_argument('--sample_size', help='ego network sample size', default=32)
args = parser.parse_args()

tracemalloc.start()

# Register the signal handler for common crash signals
signal.signal(signal.SIGABRT, print_memory_usage)
signal.signal(signal.SIGSEGV, print_memory_usage)
signal.signal(signal.SIGTERM, print_memory_usage)

output_file=args.output_file
source = args.source
if source not in SOURCES_PREFIX:
    raise ValueError("Pass one of the sources:", SOURCES_PREFIX)
start_node = args.start_node
end_node = args.end_node
worker_num = args.worker_num
sample_size = args.sample_size
node_files, relationships = read_offshore('.cache', 
    drop_duplicates=True, 
    duplicate_removal_key=['node_id_start', 'node_id_end'],
    fill_na_sourceID=False, 
    sub_same_as=False)
# filter out NaN sources
source_relationships = relationships[~(relationships['sourceID'].isna())]
source_relationships = source_relationships[source_relationships['sourceID'].str.startswith(source.strip())]
all_nodes = pd.concat([source_relationships['node_id_start'], source_relationships['node_id_end']], axis=0).unique()
nodes_df = pd.DataFrame([[n, 0] for n in all_nodes], columns=['node_id', 'label'])
output_path = output_file+f"_{worker_num}.csv"
print(f"Starting worker {worker_num} for nodes {start_node}-{end_node}. Output path: {output_path}")
df = get_sub_match_embedding(
        edges=source_relationships, 
        source_col='node_id_start', 
        target_col='node_id_end', 
        nodes_df=nodes_df, 
        node_id_col='node_id', 
        node_label_col='label', 
        query_graphs_folder='query_graphs', 
        num_workers=1, 
        d=2, 
        sampling_method=partial(extract_ego_network, 
                                sample_size=sample_size), 
        averaging_method=lambda x : int(np.mean(x)), 
        num_samples=1,
        start_node=start_node,
        end_node=end_node,
        worker_num=worker_num,
        output_path=output_file,
        )
#tracker.stop_display()
df.to_csv(output_path)
