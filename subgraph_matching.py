import gc
import json
from collections import defaultdict
from functools import partial
import tempfile
import numpy as np
import subprocess
import pdb
import os
import networkx as nx
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

class SerialFakePool:
    def submit(self, fn, *args, **kwargs):
        # Execute immediately and return a fake future
        result = fn(*args, **kwargs)
        return FakeFuture(result)
    
class FakeFuture:
    def __init__(self, result):
        self._result = result
    
    def result(self):
        return self._result
def verify_graphs(query_graphs_folder):
  for fi in os.listdir(query_graphs_folder):
    path = os.path.join(query_graphs_folder, fi)
    with open(path, 'r') as fin:
        _, n, m = fin.readline().strip().split(' ')
        n, m = int(n), int(m)
        df = pd.read_csv(fin, sep=' ', header=None, index_col=None)
        vertices = df[df[0] == 'v'].copy().rename(columns={1: 'vid', 2:'label', 3: 'degree'}).drop(columns=[0])
        edges = df[df[0] == 'e'].copy().rename(columns={1: 'source', 2:'target'}).drop(columns=[0,3])
        del df
        G = nx.from_pandas_edgelist(edges, create_using=nx.Graph)
        label_dict = dict(zip(vertices['vid'], vertices['label']))
        nx.set_node_attributes(G, label_dict, name='label')
        assert(G.number_of_nodes() == n)
        assert(G.number_of_edges() == m)
        for v, data in G.nodes(data=True):
            assert(data['label'] == vertices[vertices['vid'] == v].iloc[0]['label'])
        for u, v in G.edges():
            mask = (edges['source'] == u) & (edges['target'] == v)
            if not G.is_directed():
                mask = ((edges['source'] == u) & (edges['target'] == v)) | ((edges['source'] == v) & (edges['target'] == u))
            assert edges[mask].shape[0] == 1, f"{u}, {v}\n"+str(edges)
  return True
            
def extract_ego_network(edges, source_col, target_col, node, d, directed, sample_size):
    """
    Extract a sampled d-hop ego network of a given node from an edge list.

    At each hop:
    1. First samples edges between current frontier and their new neighbors, up to sample_size
    2. If sample_size not reached, samples additional edges between the new neighbors themselves

    For d=-1, returns the full graph. Process stops when either maximum depth d is reached
    or sample_size edges have been collected.

    Parameters
    ----------
    edges : pd.DataFrame
       Edge list with source and target columns
    source_col : str
       Name of source node column 
    target_col : str
       Name of target node column
    node : hashable
       Seed node to extract ego network around
    d : int
       Number of hops (depth) of ego network. If -1, returns full graph
    directed : bool 
       If True, treat as directed graph. If False, treat edges as undirected
    sample_size : int
       Maximum number of edges to sample. If -1, includes all edges

    Returns
    -------
    pd.DataFrame
       Edge list of the sampled d-hop ego network containing at most sample_size edges

    """
    if d == -1:
        return edges
    samples_left = edges.shape[0] if sample_size == -1 else sample_size
    curr = set([node])
    indices = pd.Index([], dtype=edges.index.dtype)
    not_ego_network = edges.copy()
    depth = 0
    while depth < d and (len(indices) < samples_left):
                       #for _ in range(d):
        # find all the edges leaving or entering current nodes in the ego network -- sample from that set
        new_edges = not_ego_network[not_ego_network[source_col].isin(curr)].index
        new_edges = new_edges.union(not_ego_network[not_ego_network[target_col].isin(curr)].index)
        new_edges = pd.Series(index=new_edges).sample(n=min(samples_left, new_edges.shape[0])).index
        # find the newly added nodes to the ego network
        new_neighbors = set(not_ego_network.loc[new_edges, target_col]).union(set(not_ego_network.loc[new_edges, source_col])).difference(curr)
        #new_edges = new_edges.sample(n=samples_left)
        # Add the new edges to the ego network
        indices  = indices.union(new_edges)
        samples_left -= new_edges.shape[0]
        # If there is still space, find the edges between the newly added neighbors and add them after sampling
        if samples_left > 0:
            # Find the edges between the new neighbors
            inter_new_neighbor_edges = not_ego_network[(not_ego_network[source_col].isin(new_neighbors)) & (not_ego_network[target_col].isin(new_neighbors))].index
            inter_new_neighbor_edges  = pd.Series(index=inter_new_neighbor_edges).sample(n=min(samples_left, inter_new_neighbor_edges.shape[0])).index
            indices = indices.union(inter_new_neighbor_edges)
            samples_left -= inter_new_neighbor_edges.shape[0]
        not_ego_network = not_ego_network[~not_ego_network.index.isin(indices)]
        curr = curr.union(new_neighbors)
        depth+=1
    #ego_network = edges[(edges[source_col].isin(curr)) & (edges[source_col].isin(curr))]
    #ego_network = edges.loc[indices]
    del not_ego_network
    return edges[edges.index.isin(indices)].copy()

def extract_ego_network_no_sample(edges, source_col, target_col, node, d, directed):
    """
    Extract the d-hop ego network of a given node from an edge list.

    An ego network consists of all edges connecting vertices reachable from the seed node 
    within d hops. For d=-1, returns the full graph. For directed graphs, considers both 
    incoming and outgoing edges at each hop. For undirected graphs, treats all edges as 
    bidirectional.

    Parameters
    ----------
    edges : pd.DataFrame
       Edge list with source and target columns
    source_col : str
       Name of source node column 
    target_col : str
       Name of target node column
    node : hashable
       Seed node to extract ego network around
    d : int
       Number of hops (depth) of ego network. If -1, returns full graph
    directed : bool
       If True, treat as directed graph. If False, treat edges as undirected

    Returns
    -------
    pd.DataFrame
       Edge list of the d-hop ego network
    """
    if d == -1:
        return edges
    curr = set([node])
    indices = pd.Index([], dtype=edges.index.dtype)
    not_ego_network = edges
    for _ in range(d):
        new_edges = not_ego_network[not_ego_network[source_col].isin(curr)].index
        new_neighbors = set(not_ego_network.loc[new_edges, target_col])
        if not directed:
            new_edges = new_edges.union(not_ego_network[not_ego_network[target_col].isin(curr)].index)
            new_neighbors |= set(not_ego_network.loc[new_edges, source_col])
        curr = curr.union(new_neighbors )
        indices  = indices.union(new_edges)
        not_ego_network = not_ego_network[~not_ego_network.index.isin(indices)]
    ego_network = edges[(edges[source_col].isin(curr)) & (edges[source_col].isin(curr))]
    #ego_network = edges.loc[indices]
    return ego_network

def get_degree(edges, source_col, target_col, node):
   # Get edges where node appears in either column
   mask = (edges[source_col] == node) | (edges[target_col] == node)
   return mask.sum()
def canonicalize_edges(edges, source_col, target_col, remove_selfloops=False):
    # Make source be the smaller node ID 
    swapped = edges[edges[source_col] > edges[target_col]]
    swapped = swapped.rename(columns={
        source_col: target_col,
        target_col: source_col
    })
    if remove_selfloops:   
        not_swapped = edges[edges[source_col] < edges[target_col]]
    else:
        not_swapped = edges[edges[source_col] <= edges[target_col]]
    
    return pd.concat([not_swapped, swapped]).drop_duplicates()
def write_evoke_graph(nodes, node_id_col, node_label_col, edges, source_col, target_col, file_path):
    edges = canonicalize_edges(edges, source_col, target_col, remove_selfloops=True)
    with open(file_path, 'w') as fout:
        fout.write(f'{nodes.shape[0]} {edges.shape[0]}\n')
        name_map = {}
        for i, (label, nid) in enumerate(zip(nodes[node_label_col], nodes[node_id_col])):
            name_map[nid] = i
        for u, v in zip(edges[source_col], edges[target_col]):
            fout.write(f'{name_map[u]} {name_map[v]}\n')
def write_SubgraphMatching_graph(nodes, node_id_col, node_label_col, edges, source_col, target_col, file_path):
    edges = canonicalize_edges(edges, source_col, target_col)
    with open(file_path, 'w') as fout:
        fout.write(f't {nodes.shape[0]} {edges.shape[0]}\n')
        name_map = {}
        for i, (label, nid) in enumerate(zip(nodes[node_label_col], nodes[node_id_col])):
            fout.write(f'v {i} {label} {get_degree(edges, source_col=source_col, target_col=target_col, node=nid)}\n')
            name_map[nid] = i
        for u, v in zip(edges[source_col], edges[target_col]):
            fout.write(f'e {name_map[u]} {name_map[v]}\n')
def get_nodes(edges, source_col, target_col):
    return pd.concat([edges[source_col], edges[target_col]], axis=0).unique()
def get_subgraph_matching_count_evoke(node, graph_path, query_graph_path, num_workers=1):
    executable = '/home/nmm2uy/orbit-counting/exe/count_five'
    m =  {
  "3": {
    "Wedge": 4,
    "Triangle": 5
  },
  "4": {
    "3-star": 11,
    "3-path": 12,
    "Tailed-triangle": 13,
    "4-cycle": 14,
    "Diamond": 15,
    "4-clique": 16
  },
  "5": {
    "4-star": 30,
    "Prong": 31,
    "4-path": 32,
    "Forktailed-tri": 33,
    "Lontailed-tri": 34,
    "Doubletailed-tri": 35,
    "Tailed-4-cycle": 36,
    "5-cycle": 37,
    "Hourglass": 38,
    "Cobra": 39,
    "Stingray": 40,
    "Hatted-4-cycle": 41,
    "3-wedge-col": 42,
    "3-tri-collision": 43,
    "Tailed-4-clique": 44,
    "Triangle-strip": 45,
    "Diamond-wed-col": 46,
    "4-wheel": 47,
    "Hatted-4-clique": 48,
    "Almost-5-clique": 49,
    "5-clique": 50
  }
}
    output_file = graph_path+'.out'
    command = [executable, graph_path, output_file]
    _ = subprocess.run(
        command,
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    results = {}
    with open(output_file, 'r') as fin:
        lines = list(fin.readlines())
        for d in m.values():
            for name, idx in d.items():
                results[name] = float(lines[idx])
    os.remove(output_file)
    return results




def get_subgraph_matching_count(node, graph_path, query_graph_path, num_workers=1):
    executable = '/home/nmm2uy/SubgraphMatching/build/matching/SubgraphMatching.out'
    #process = subprocess.Popen(
    #    [executable, '-d', graph_path, '-q', query_graph_path] + "-filter GQL -order GQL -engine LFTJ -num MAX".split(' '),
    #    stdin=subprocess.PIPE,
    #    stdout=subprocess.PIPE,
    #    stderr=subprocess.PIPE,
    #    text=True,  # Use text mode instead of bytes
    #    bufsize=1   # Line buffered
    #)
    ## Read output line by line as it comes
    #matches = -1
    #record_ego_properties = None
    #while True:
    #    output = process.stdout.readline()
    #    if output.strip().startswith('#Embeddings'):
    #        matches = int(output.strip().split(' ')[1]) 
    #    if record_ego_properties is not None:
    #        if record_ego_properties == 0:
    #            record_ego_properties = None
    #            #print(output.strip(), end='')
    #    if record_ego_properties == 2:
    #        record_ego_properties = 1
    #    if output.strip().startswith('Query Graph Meta'):

    #        record_ego_properties = 4
    #    # Check if process has finished
    #    if process.poll() is not None:
    #        break
    command = ' '.join([executable, '-d', graph_path, '-q', query_graph_path, '-n', str(num_workers)] + " -filter GQL -order GQL -engine LFTJ -num MAX".split(' '))
    print(f"counts for {node} graph {query_graph_path} with command {command}", flush=True)
    s = time()
    result = subprocess.run(
        [executable, '-d', graph_path, '-q', query_graph_path, '-n', str(num_workers)] + " -filter GQL -order GQL -engine LFTJ -num MAX".split(' '),
        capture_output=True,
        text=True  # This gets string output instead of bytes
    )
    lines = [l for l in result.stdout.split('\n') if l.startswith('#Embeddings')]
    print(f"Finished {node} of {query_graph_path} in {time()-s:.2f}")
    if len(lines) !=1:
        #print(f"Error while matching {graph_path} with query {query_graph_path}:\n{result}")
        matches = -1
    else:
        matches = int(lines[0].strip().split(' ')[1])
    return matches

timers = defaultdict(float)
from time import time, sleep

def process_node_evoke(nodes, node_id_col, node_label_col, edges, source_col, target_col, node, d, directed, query_graphs_folder, tmp_folder, sampling_method, num_samples, averaging_method, write_egonetwork_method=write_evoke_graph, num_workers=1):
    for sample in range(num_samples):
        s = time()
        ego_network = sampling_method(edges=edges, source_col=source_col, target_col=target_col, node=node, d=d, directed=directed)
        #ego_network = sampling_method(ego_network, node)
        ego_network_nodes = get_nodes(ego_network, source_col, target_col)
        ego_network_nodes_df = nodes[nodes[node_id_col].isin(ego_network_nodes)]
        timers['ego_network_generation'] = time()-s
        #string = f"Node {i+1}/{nodes.shape[0]}: "+f"|V|: {ego_network_nodes_df.shape[0]}, |E|: {ego_network.shape[0]}"
        #print(string, end='\r')
        graph_path = os.path.join(tmp_folder, f'node{node}_{d}')
        s = time()
        write_egonetwork_method(ego_network_nodes_df, node_id_col=node_id_col, node_label_col=node_label_col, edges=ego_network, source_col=source_col, target_col=target_col, file_path=graph_path)
        timers['disk_write'] = time()-s
        #num_queries = len(list(os.listdir(query_graphs_folder)))
        results = get_subgraph_matching_count_evoke(node, graph_path, query_graphs_folder, num_workers=num_workers)
        s = time()
        timers['queries'] = time()-s
        timers['samples'] +=1
    results = {key: averaging_method(values) for key, values in results.items()}
    # ATTENTION -- SAMPLES OVERWRITE EACH OTHER -- CHECK THIS IF PARALLELIZING
    os.remove(graph_path)
    del ego_network
    del ego_network_nodes
    del ego_network_nodes_df
    return results
def process_node(nodes, node_id_col, node_label_col, edges, source_col, target_col, node, d, directed, query_graphs_folder, tmp_folder, sampling_method, num_samples, averaging_method, write_egonetwork_method=write_SubgraphMatching_graph, num_workers=1, get_subgraph_count=get_subgraph_matching_count):
    results = defaultdict(list)
    for sample in range(num_samples):
        s = time()
        ego_network = sampling_method(edges=edges, source_col=source_col, target_col=target_col, node=node, d=d, directed=directed)
        #ego_network = sampling_method(ego_network, node)
        ego_network_nodes = get_nodes(ego_network, source_col, target_col)
        ego_network_nodes_df = nodes[nodes[node_id_col].isin(ego_network_nodes)]
        timers['ego_network_generation'] = time()-s
        #string = f"Node {i+1}/{nodes.shape[0]}: "+f"|V|: {ego_network_nodes_df.shape[0]}, |E|: {ego_network.shape[0]}"
        #print(string, end='\r')
        graph_path = os.path.join(tmp_folder, f'node{node}_{d}')
        s = time()
        write_egonetwork_method(ego_network_nodes_df, node_id_col=node_id_col, node_label_col=node_label_col, edges=ego_network, source_col=source_col, target_col=target_col, file_path=graph_path)
        timers['disk_write'] = time()-s
        #num_queries = len(list(os.listdir(query_graphs_folder)))
        s = time()
        for qi, query_file in enumerate(os.listdir(query_graphs_folder)):
            query_file_path = os.path.join(query_graphs_folder, query_file)
            results[query_file].append(get_subgraph_count(node, graph_path, query_file_path, num_workers=num_workers))
            #print(string+f": {qi+1}/{num_queries} - {query_file_path}", end='\r')
        timers['queries'] = time()-s
        timers['samples'] +=1
    results = {key: averaging_method(values) for key, values in results.items()}
    # ATTENTION -- SAMPLES OVERWRITE EACH OTHER -- CHECK THIS IF PARALLELIZING
    os.remove(graph_path)
    del ego_network
    del ego_network_nodes
    del ego_network_nodes_df
    return results
#/home/nmm2uy/SubgraphMatching/build/matching/SubgraphMatching.out -d tmp/node1_2 -q query_graphs/5_15.graph -filter GQL -order GQL -engine LFTJ -num MAX


def get_memory_usage():
    """
    Get current process memory usage using ps command.
    Returns memory usage in human readable format.
    """
    pid = os.getpid()
    try:
        # Run ps command for current process, get RSS memory
        cmd = f"ps -p {pid} -o rss="
        output = subprocess.check_output(cmd, shell=True)
        memory_kb = int(output.strip())
        
        # Convert to human readable format
        if memory_kb > 1024*1024:
            return f"{memory_kb/(1024*1024):.2f} GB"
        elif memory_kb > 1024:
            return f"{memory_kb/1024:.2f} MB"
        else:
            return f"{memory_kb} KB"
            
    except subprocess.CalledProcessError:
        return "Unable to get memory usage"
import psutil
def log_actual_memory_usage(checkpoint_name):
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    output=f"\n=== Memory Usage at {checkpoint_name} ===\n"
    output+=f"RSS (Resident Set Size): {memory_info.rss / 1024 / 1024:.2f} MB\n"
    output+=f"VMS (Virtual Memory Size): {memory_info.vms / 1024 / 1024:.2f} MB\n"
    
    # For more detailed info:
    memory_full = process.memory_full_info()
    output+=f"USS (Unique Set Size): {memory_full.uss / 1024 / 1024:.2f} MB\n"  # Memory unique to this process
    output+=f"PSS (Proportional Set Size): {memory_full.pss / 1024 / 1024:.2f} MB\n"  # RSS divided by sharing
    return output

def log_memory_at_checkpoint(checkpoint_name):
    caller_frame = sys._getframe(1)
    output = f"\n=== Memory Usage at {checkpoint_name} ===\n"
    output += f"Total memory used: {get_memory_usage()}\n"
    for name, obj in caller_frame.f_locals.items():
        try:
            if isinstance(obj, pd.DataFrame):
                # Get DataFrame memory usage in MB
                memory_usage = obj.memory_usage(deep=True).sum() / 1024 / 1024
                if round(memory_usage,2) > 0:
                    output+=f"{name} (DataFrame): {memory_usage:.2f} MB\n"
                    # Optionally print per-column memory usage
                    output+="Column memory usage (MB):\n"
                    for col, col_memory in obj.memory_usage(deep=True).items():
                        output+=f"  - {col}: {col_memory/1024/1024:.2f} MB\n"
            else:
                size = sys.getsizeof(obj)/1024/1024
                if round(size,2) > 0:
                    output+=f"{name}: {size:.2f} MB\n"
        except:
            output+=f"{name}: size calculation failed\n"
    output+=log_actual_memory_usage(checkpoint_name)
    return output


freq=10
def get_sub_match_embedding(edges, source_col, target_col, nodes_df, node_id_col, node_label_col, query_graphs_folder, num_workers, d, sampling_method, num_samples, averaging_method, start_node, end_node, worker_num, output_path):
    print(log_memory_at_checkpoint(f"{worker_num}, starting"))
    assert verify_graphs(query_graphs_folder), f"Query graphs in {query_graphs_folder} invalid"
    if start_node is None:
        start_node = 0
    if end_node is None:
        end_node = nodes_df.shape[0]
    nodes = nodes_df[node_id_col].to_list()[start_node: end_node]
    output_path = output_path+f'_worker_{worker_num}_{start_node}_{end_node}.out'
    results ={}
    if os.path.isfile(output_path):
        with open(output_path, 'r') as fin:
            for line in fin.readlines():
                res = json.loads(line)
                results[res['node']] = {k: v for k, v in res.items() if k!='node'}
    # To automatically clean up when done, use context manager:
    with tempfile.TemporaryDirectory(dir="/tmp") as temp_dir:
        start_time = time()
        processed = 0
        for i, node in enumerate(nodes):
            if node in results.keys():
                #print("Skipping", node)
                continue
            results[node] = process_node(nodes=nodes_df, node_id_col=node_id_col, node_label_col=node_label_col, edges=edges, source_col=source_col, target_col=target_col, node=node, d=d, directed=False, query_graphs_folder=query_graphs_folder, tmp_folder=temp_dir, sampling_method=sampling_method, num_samples=num_samples, averaging_method=averaging_method)
            with open(output_path, 'a') as fout:
                fout.write(json.dumps({'node':node} | results[node])+'\n')
            if i% freq==0 and i != 0:
                total = time()-start_time
                per_sample = total/(processed+1)
                times_strings = ' ,'.join([key+':'+f"{value/(i+1)*1000:.0f}ms" for key, value in timers.items() if key!='samples'])
                string = f"{i+1}/{len(nodes)}: {times_strings}, ETA:{(len(nodes)-i-1)*per_sample:.1f}s\n"
                string+=log_memory_at_checkpoint(f"{worker_num}, node {i}")
                print(string, flush=True)
                gc.collect()
            processed+=1

        #results = {node: f.result() for node, f in features.items()}
        results_df = pd.DataFrame.from_dict(results, orient='index')
        results_df = results_df.reset_index().rename(columns={'index':'vertex'})
        return results_df
import sys
import tracemalloc
def print_memory_usage(signum, frame):
    output = ''
    # Print memory usage of all variables in the current scope
    output+="\n=== Memory Usage Before Crash ==="
    for name, size in sorted(((name, sys.getsizeof(value)) 
                            for name, value in frame.f_locals.items()),
                           key=lambda x: -x[1]):
        output+=f"{name}: {size/1024/1024:.2f} MB"
    
    # Print detailed memory allocation info
    output+="\n=== Detailed Memory Trace ==="
    snapshot = tracemalloc.take_snapshot()
    top_stats = snapshot.statistics('lineno')
    for stat in top_stats[:10]:  # Print top 10 memory allocations
        output+=stat
    print(output)

if __name__=='__main__':
    source_col, target_col = 'source_id', 'target_id'
    node_id_col, node_label_col = 'node_id', 'label'
    #edges = pd.DataFrame([[1,2], [2,3], [1,4], [4, 5], [4,2], [5,7], [3,7], [3, 8], [2,9], [9,1], [4,9], [3,5]], columns=[source_col,target_col])
    #nodes_df = pd.DataFrame([[u, 0] for u in pd.concat([edges[source_col], edges[target_col]], axis=0).unique()], columns=[node_id_col, node_label_col])
    #g = extract_ego_network(edges, source_col, target_col, 1, 2, False, sample_size=2)
    #g = extract_ego_network(edges, source_col, target_col, 1, 2, False, sample_size=3)
    #g = extract_ego_network(edges, source_col, target_col, 1, 2, False, sample_size=4)
    #g = extract_ego_network(edges, source_col, target_col, 1, 3, False, sample_size=4)
    #g = extract_ego_network(edges, source_col, target_col, 1, 3, False, sample_size=7)
    #g = extract_ego_network(edges, source_col, target_col, 1, 3, False, sample_size=8)
    #g = extract_ego_network(edges, source_col, target_col, 1, 3, False, sample_size=-1)
    #ego_network_nodes_df = pd.DataFrame([[u, 0] for u in get_nodes(g, source_col, target_col)], columns=[node_id_col, node_label_col])
    #path='test'
    #write_SubgraphMatching_graph(ego_network_nodes_df, node_id_col=node_id_col, node_label_col=node_label_col, edges=g, source_col=source_col, target_col=target_col, file_path=path)
    #write_evoke_graph(ego_network_nodes_df, node_id_col=node_id_col, node_label_col=node_label_col, edges=g, source_col=source_col, target_col=target_col, file_path=path)
    ##matches = get_subgraph_matching_count(3, path, 'query_graphs/3_1.graph')
    #matches = get_subgraph_matching_count(3, path, 'query_graphs/3_1.graph')
    #get_subgraph_matching_count_evoke(3, path, 'query_graphs/3_1.graph')
    #results = process_node(nodes_df, node_id_col, node_label_col, g, source_col, target_col, 1, 2, False, 'query_graphs', 'tmp', num_samples=1, sampling_method=partial(extract_ego_network, sample_size=3), averaging_method=lambda x : int(np.mean(x)))
    #results_evoke = process_node_evoke(nodes_df, node_id_col, node_label_col, edges, source_col, target_col, 1, 2, False, 'query_graphs', 'tmp', num_samples=1, sampling_method=partial(extract_ego_network, sample_size=-1), averaging_method=lambda x : int(np.mean(x)))
    #print(results)
    ##global GLOBAL_POOL
    ##GLOBAL_POOL = SerialFakePool()
    ##source_col, target_col = 'source', 'target'
    ##node_id_col, node_label_col = 'id', 'label'
    ##edges = pd.DataFrame([[1,2], [2,3], [1,4], [4, 5], [4,2], [5,7], [3,7], [3, 8], [2,9], [9,1]], columns=[source_col,target_col])
    ##nodes_df = pd.DataFrame([[u, 0] for u in get_nodes(edges, source_col, target_col)], columns=[node_id_col, node_label_col])
    ##df = get_sub_match_embedding(edges, source_col, target_col, nodes_df, node_id_col, node_label_col, 'query_graphs', 1, d=2, sampling_method=partial(extract_ego_network, sample_size=3), averaging_method=lambda x : int(np.mean(x)), num_samples=1)
    edges = pd.read_csv('~/ell-data/addraddr_dedup/edges.csv')[[source_col, target_col]]
    nodes = pd.read_csv('~/ell-data/addraddr_dedup/nodes.csv')
    nodes_df = pd.DataFrame([[n, 0] for n in nodes[node_id_col]], columns=[node_id_col, 'label'])
    results_evoke = process_node_evoke(nodes_df, node_id_col, node_label_col, edges, source_col, target_col, '17dpfbnkKEx9ege3e9tCwBNNtAi6z1seRs', 2, False, 'query_graphs', 'tmp', num_samples=1, sampling_method=partial(extract_ego_network, sample_size=-1), averaging_method=lambda x : int(np.mean(x)))

# Read the offshore dataset
