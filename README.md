# Anomaly detection on Offshore network
Provided codes are for carrying out anomaly detection on an offshore network graph; Panama papers. It can be easily generalized to another network from the offshore dataset. It can also be generalized to other networks, but the data reading part will need to be modified.

## Code

### `centralities_gen.py`
Reads an ELFNLF dataset and calculates four centralities for each vertex:
1. Betweenness
2. Eigenvector
3. Degree
4. PageRank
Stores the output in a CSV with a column for the node ID and columns for each centrality measure. Column names correspond to the centrality.
#### Requirements
Python 3.9, `cugraph`, `pandas`.

### `blacklist_opensanctions.py'
Downloads a blacklist list from opensanctions and finds the sancitoned nodes that occur in an ELFNLF dataset. The datasets from opensanctions that are used and other parameters are configured in a config file passed to the python script.

Saves the blacklisted nodes' names and IDs in a CSV.
#### Requirements
Python 3.9, `pandas`.

### `anomaly_detection_gen.py`
Reads tables containing the features of vertices and does anomaly detection on them. Needs the blacklisted nodes IDs to be saved in a table as well.
#### Requirments
Python 3.9, `pandas`, `scikit-learn`.

### `pyg_o_d_gen.py`
Reads an ELFNLF dataset and does anomaly detection on it using a GNN method. 
#### Requirments
Python 3.9, `pandas`, `scikit-learn`.

### `sg_main_mpi.py`
Calculates subgraph counts of an ELFNLF dataset using query graphs stored in a directory.
To execute this on SLURM, you can use the sg_mpi.sbatch script and pass it whatever parameters you'd pass sg_main_mpi.py.
#### Requirments
Python 3.9, openmpi, `pandas`, `scikit-learn`, `mpi4py`.

## Installing requirements
Tested on Python 3.9.

Install the required libraries by executing the script `requirements.sh`.

```bash
bash requirements.sh
```

Note that the `pygod` requirement is only for using GNNs (`pyg_o_d_gen.py`) and the `cugraph` requirement is for calculating centralities.
