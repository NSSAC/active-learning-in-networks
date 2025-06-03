from time import sleep, time
import json
import tempfile
import numpy as np
import os
from mpi4py import MPI
from subgraph_matching import verify_graphs, process_node, process_node_evoke


def sub_match_embedding_worker(edges, source_col, target_col, nodes_df, node_id_col, node_label_col, query_graphs_folder, d, sampling_method, num_samples, averaging_method, rank, comm, freq=200):
    assert verify_graphs(query_graphs_folder), f"Query graphs in {query_graphs_folder} invalid"
    print(f"Starting worker {rank}", flush=True)
    with tempfile.TemporaryDirectory(dir="/tmp") as temp_dir:
        nodes = comm.recv(source=0, tag=1)
        results = {}
        #    start_time = time()
        for i, node in enumerate(nodes):
            results[node] = process_node(nodes=nodes_df, node_id_col=node_id_col, node_label_col=node_label_col, edges=edges, source_col=source_col, target_col=target_col, node=node, d=d, directed=False, query_graphs_folder=query_graphs_folder, tmp_folder=temp_dir, sampling_method=sampling_method, num_samples=num_samples, averaging_method=averaging_method)
            if i % freq == 0 and i!=0:
                comm.send(results, dest=0, tag=0)
                results = {}
        if len(results) > 0:
            comm.send(results, dest=0, tag=0)
    print(f"Worker {rank} done", flush=True)


def sub_match_embedding_worker_load_balancing(edges, source_col, target_col, nodes_df, node_id_col, node_label_col, query_graphs_folder, d, sampling_method, num_samples, averaging_method, rank, w2m_comm, m2w_comm, num_cpus_per_worker):
    start = time()
    total_wait_time = total_process_time = total_send_time = 0
    #assert verify_graphs(query_graphs_folder), f"Query graphs in {query_graphs_folder} invalid"
    print(f"Starting worker {rank}", flush=True)
    with tempfile.TemporaryDirectory(dir="/tmp") as temp_dir:
        nodes = m2w_comm.recv(source=0, tag=M2W_TAG)
        #print(f"{rank}: recieved {len(nodes)} samples", flush=True)
        send_time = wait_time = process_time = 0
        while len(nodes) > 0:
            process_start = time()
            results = {}
            #    start_time = time()
            for i, node in enumerate(nodes):
                #print(f"{rank}: node {node} ({i}/{len(nodes)})", flush=True)
                results[node] = process_node_evoke(nodes=nodes_df, node_id_col=node_id_col, node_label_col=node_label_col, edges=edges, source_col=source_col, target_col=target_col, node=node, d=d, directed=False, query_graphs_folder=query_graphs_folder, tmp_folder=temp_dir, sampling_method=sampling_method, num_samples=num_samples, averaging_method=averaging_method, num_workers=num_cpus_per_worker)
                #print(f"{rank}: node {node} ({i}/{len(nodes)}) done", flush=True)

            send_start = time()
            process_time=send_start - process_start
            total_process_time += process_time
            #print(f"{rank}: sending ...", flush=True)
            w2m_comm.send((wait_time, process_time, send_time, results), dest=0, tag=W2M_TAG)
            #print(f"{rank}: sent", flush=True)
            wait_start = time()
            send_time=wait_start-send_start
            total_send_time+=send_time
            #print(f"{rank}: sent {len(results)} samples", flush=True)
            nodes = m2w_comm.recv(source=0, tag=M2W_TAG)
            wait_time=time()-wait_start
            total_wait_time += wait_time
            #print(f"{rank}: recieved {len(nodes)} samples at", flush=True)
            #util = f"Idle: recv {wait_time:.3f} send {send_time:.3f} Proc: {process_time:.3f}. Util {process_time/(process_time+wait_time+send_time)}"
            #print(util, flush=True)
    #w2m_comm.send({}, dest=0, tag=W2M_TAG)
    print(f"Worker {rank} done", flush=True)
from queue import Queue
from typing import Dict, List

M2W_TAG=1
W2M_TAG=2
def work_sender(total_workers: int, available_workers: Queue, nodes_left: List, max_batch_size, m2w_comm):
    while len(nodes_left) > 0:
        num_extracted = max(min(max_batch_size, len(nodes_left)//total_workers), 1)
        num_extracted = min(num_extracted, len(nodes_left))
        batch = nodes_left[:num_extracted]
        nodes_left = nodes_left[num_extracted:]
        worker = available_workers.get(block=True, timeout=None)
        #print(f"NL: {len(nodes_left)}. Extracting {num_extracted}. Sending to {worker}", flush=True)
        m2w_comm.send(batch, dest=worker, tag=M2W_TAG)
    print("Finished sending nodes ... terminating workers", flush=True)
    for _ in range(total_workers):
        worker = available_workers.get(block=True, timeout=None)
        m2w_comm.send([], dest=worker, tag=M2W_TAG)

    print("Sender finished", flush=True)


def work_reciever(available_workers: Queue, completed_results: Dict, total_results: int, w2m_comm, output_path):
    #print(f"len completed_results {len(completed_results)} total_results {total_results}", flush=True)
    counter = 0
    log_count = 0
    start = time()
    freq=1000
    total_wait_time = total_process_time = total_send_time = 0
    while len(completed_results) < total_results:
        #print(len(completed_results), flush=True)
        #print(total_results, flush=True)
        status = MPI.Status()
        #print("RCV waiting ...", flush=True)
        wait_time, process_time, send_time, recieved_results = w2m_comm.recv(source=MPI.ANY_SOURCE, tag=W2M_TAG, status=status)
        total_wait_time += wait_time
        total_process_time += process_time
        total_send_time += send_time
        sender_rank = status.Get_source()
        #print(f"Recieved {len(recieved_results)} samples from {sender_rank}", flush=True)
        available_workers.put(sender_rank)
        completed_results.update(recieved_results)
        counter+=len(recieved_results)
        if (counter//freq)>log_count:
            log_count+=1
            util = f"Idle: recv {total_wait_time:.3f} send {total_send_time:.3f} Proc: {total_process_time:.3f}. Util {total_process_time/(total_process_time+total_wait_time+total_send_time)}"
            print(f"RCV: {len(completed_results)}/{total_results}. ETA: {(total_results-len(completed_results))*((time()-start)/counter):.3f}", flush=True)
            print(f"RCV: {util}")
        with open(output_path, 'a') as fout:
            for key, value in recieved_results.items():
                fout.write(json.dumps(value | {'node':key})+'\n')
        #print(f"len completed_results {len(completed_results)} total_results {total_results}", flush=True)
    print("Reciever finished", flush=True)

from threading import Thread

def sub_match_embedding_master_load_balancing(edges, source_col, target_col, nodes_df, node_id_col, node_label_col, output_path, m2w_comm, w2m_comm):
    results = {}
    # Get the cached results
    if os.path.isfile(output_path):
        with open(output_path, 'r') as fin:
            for line in fin.readlines():
                res = json.loads(line)
                results[res['node']] = {k: v for k, v in res.items() if k!='node'}
    # Create the set of nodes to calculate
    nodes_left = list(set(nodes_df[node_id_col].to_list()).difference(set(results.keys())))
    print(f"Starting with {nodes_df.shape[0] - len(nodes_left)}/{nodes_df.shape[0]} nodes calculated", flush=True)
    num_workers = m2w_comm.Get_size()
    available_workers = Queue()
    for w in range(1, num_workers):
        available_workers.put(w)
    sender_thread = Thread(target=work_sender, args=((num_workers-1), available_workers, nodes_left, 10, m2w_comm))
    reciever_thread = Thread(target=work_reciever, args=(available_workers, results, nodes_df.shape[0], w2m_comm, output_path))
    sender_thread.start()
    reciever_thread.start()
    sender_thread.join()
    reciever_thread.join()
    print("Master worker done")
    return results
        

def sub_match_embedding_master(edges, source_col, target_col, nodes_df, node_id_col, node_label_col, output_path, comm):
    results = {}
    if os.path.isfile(output_path):
        with open(output_path, 'r') as fin:
            for line in fin.readlines():
                res = json.loads(line)
                results[res['node']] = {k: v for k, v in res.items() if k!='node'}
    num_workers = comm.Get_size()
    nodes_left = set(nodes_df[node_id_col].to_list()).difference(set(results.keys()))
    print(f"Starting with {nodes_df.shape[0] - len(nodes_left)}/{nodes_df.shape[0]} nodes calculated", flush=True)
    chunks = np.array_split(sorted(list(nodes_left)), num_workers-1)
    start = time()
    for worker, chunk in enumerate(chunks):
        chunk = chunk.tolist()
        comm.send(chunk, dest=worker+1, tag=1)
    print(f"Sent chunks in {time()-start}", flush=True)
    while len(nodes_left) > 0:
        message = comm.recv(source=MPI.ANY_SOURCE, tag=0)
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
