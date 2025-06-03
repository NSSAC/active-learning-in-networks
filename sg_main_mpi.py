import pandas as pd
import argparse
from functools import partial
from subgraph_matching import extract_ego_network 
from subgraph_matching_mpi import sub_match_embedding_worker_load_balancing, sub_match_embedding_master_load_balancing
import numpy as np
from mpi4py import MPI
import os

parser = argparse.ArgumentParser(description='Description of your program')
parser.add_argument('--edges_file', help='Path to the edge list', required=True)
parser.add_argument('--nodes_file', help='Path to the edge list', required=True)
parser.add_argument('--output', help='Two output files will be produced -- `<output>.json` and `<output>.csv` where the former contains values calculated so far, and the latter will contain all the values in CSV format', required=True)
parser.add_argument('--source_col_label', help='column name of the source node of an edge', required=False, default='source_id')
parser.add_argument('--target_col_label', help='column name of the source node of an edge', required=False, default='target_id')
parser.add_argument('--node_id_col_label', help='column name of the node ID in the produced table', required=False, default='node_id')
parser.add_argument('--sample_size', help='ego network sample size', default=32, type=int)
parser.add_argument('--depth', help='Depth of ego network search', default=2, type=int)
parser.add_argument('--query_graphs_folder', help='Folder containing query graphs', required=False)

args = parser.parse_args()

output=args.output
sample_size = args.sample_size
depth = args.depth
edges_file = args.edges_file
nodes_file = args.nodes_file
node_id_col_label = args.node_id_col_label
source_col_label = args.source_col_label
target_col_label = args.target_col_label
query_graphs_folder = args.query_graphs_folder
cpus_per_task = os.environ.get('SLURM_CPUS_PER_TASK', 1)
edges = pd.read_csv(edges_file)[[source_col_label, target_col_label]]
nodes = pd.read_csv(nodes_file)
nodes_df = pd.DataFrame([[n, 0] for n in nodes[node_id_col_label]], columns=[node_id_col_label, 'label'])
output_intermediate = output+'.json'
m2w_comm = MPI.COMM_WORLD
w2m_comm = m2w_comm.Dup()
rank = m2w_comm.Get_rank()
if rank == 0:
    results = sub_match_embedding_master_load_balancing(
        edges=edges, 
        source_col=source_col_label, 
        target_col=target_col_label, 
        nodes_df=nodes_df, 
        node_id_col=node_id_col_label, 
        node_label_col='label', 
        output_path=output_intermediate,
        m2w_comm=m2w_comm,
        w2m_comm=w2m_comm,
        )

    df = pd.DataFrame.from_dict(results, orient='index').reset_index().rename(columns={'index': 'node_id'})
    df = df.rename(columns={col: f"{col}_d{depth}_s{sample_size}" for col in [c for c in df.columns if c != 'node_id']})
    df.to_csv(output+'.csv', index=False)
else:
    sub_match_embedding_worker_load_balancing(
        edges=edges, 
        source_col=source_col_label, 
        target_col=target_col_label, 
        nodes_df=nodes_df, 
        node_id_col=node_id_col_label, 
        node_label_col='label', 
        query_graphs_folder=query_graphs_folder, 
        d=depth, 
        sampling_method=partial(extract_ego_network, 
                                sample_size=sample_size), 
        averaging_method=lambda x : int(np.mean(x)), 
        num_samples=1,
        m2w_comm=m2w_comm,
        w2m_comm=w2m_comm,
        rank=rank,
        num_cpus_per_worker=cpus_per_task
        )
