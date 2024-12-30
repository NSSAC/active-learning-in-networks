from time import sleep, time
import json
import tempfile
import numpy as np
import os
from mpi4py import MPI
from subgraph_matching import verify_graphs, process_node


def sub_match_embedding_worker(edges, source_col, target_col, nodes_df, node_id_col, node_label_col, query_graphs_folder, d, sampling_method, num_samples, averaging_method, rank, comm, freq=200):
    assert verify_graphs(query_graphs_folder), f"Query graphs in {query_graphs_folder} invalid"
    print(f"Starting worker {rank}", flush=True)
    with tempfile.TemporaryDirectory(dir="/tmp") as temp_dir:
        print(f"Waiting for chunk at {rank} ...", flush=True)
        nodes = comm.recv(source=0, tag=1)
        print(f"Worker {rank} recieved {len(nodes)} nodes", flush=True)
        results = {}
        #    start_time = time()
        for i, node in enumerate(nodes):
            results[node] = process_node(nodes=nodes_df, node_id_col=node_id_col, node_label_col=node_label_col, edges=edges, source_col=source_col, target_col=target_col, node=node, d=d, directed=False, query_graphs_folder=query_graphs_folder, tmp_folder=temp_dir, sampling_method=sampling_method, num_samples=num_samples, averaging_method=averaging_method)
            if i % freq == 0 and i!=0:
                print(f"Sending a batch of {len(results)} results")
                comm.send(results, dest=0, tag=0)
                results = {}
        if len(results) > 0:
            comm.send(results, dest=0, tag=0)
    print(f"Worker {rank} done", flush=True)

def sub_match_embedding_master(edges, source_col, target_col, nodes_df, node_id_col, node_label_col, output_path, comm):
    print("Starting rank", comm.Get_rank(), flush=True)
    results = {}
    if os.path.isfile(output_path):
        with open(output_path, 'r') as fin:
            for line in fin.readlines():
                res = json.loads(line)
                results[res['node']] = {k: v for k, v in res.items() if k!='node'}
    num_workers = comm.Get_size()
    nodes_left = set(nodes_df[node_id_col].to_list()).difference(set(results.keys()))
    print(f"Starting with {nodes_df.shape[0]-len(nodes_left)}/{nodes_df.shape[0]} already calculated", flush=True)
    chunks = np.array_split(sorted(list(nodes_left)), num_workers-1)
    start = time()
    print(f"Sending {len(chunks)} chunks", flush=True)
    for worker, chunk in enumerate(chunks):
        chunk = chunk.tolist()
        print(f"Sending chunk of type {type(chunk)} of length {len(chunk)} to worker {worker+1} at tag 1 from rank {comm.Get_rank()}", flush=True)
        comm.send(chunk, dest=worker+1, tag=1)
        print("Sent chunk", worker+1, flush=True)
    print(f"Sent chunks in {time()-start}", flush=True)
    while len(nodes_left) > 0:
        message = comm.recv(source=MPI.ANY_SOURCE, tag=0)
        print(f"Received {len(message)} new results")
        with open(output_path, 'a') as fout:
            for key, value in message.items():
                fout.write(json.dumps(value | {'node':key})+'\n')
        results = results | message
        nodes_left = nodes_left.difference(set(message.keys()))
        print(f"nodes left {len(nodes_left)}", flush=True)
        #if comm.Iprobe(source=MPI.ANY_SOURCE, tag=0):
        #    # Get the status object to find out who sent it
        #    status = MPI.Status()
        #    message = comm.recv(source=MPI.ANY_SOURCE, tag=0, status=status)
        #    with open(output_path, 'a') as fout:
        #        for key, value in message.items():
        #            fout.write(json.dumps(value | {'node':key})+'\n')
        #    results = results | message
        #    nodes_left = nodes_left.union(set(message.keys()))
        #    print(f"nodes left {len(nodes_left)}", flush=True)
        #else:
        #    sleep(0.1)
    return results
