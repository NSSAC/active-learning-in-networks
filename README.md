# Usage
2. Create a new folder in this directory and call it `raw`.
1. Point your shell session to the location of the classifier library (must be >= v0.35): `export CLASS_DIR=/path/to/classifier-v0.35/`
1. Download raw transaction (*_Trans.csv) files from: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml and place them in `/raw`
3. Run command `python find_conversions.py raw/`
5. For each raw transaction file in `raw/`, run the following commands (where `<FILE>` is the raw transaction file, e.g. `HI-Small_Trans.csv`):
  1. `python 0_csv_to_elfnlf.py raw/<FILE> conversion_rates.json maps/ .` 
  2. `python 1_aggregate_features.py <FILE>/loops/`
  3. `python centralities.py --input <FILE>/loops/edges.csv --output <FILE>/loops/nodes_cen.csv`
  4. `mpirun -n 2 python ${CLASS_DIR}/sg_main_mpi.py --edges_file edges.csv --nodes_file nodes.csv --output nodes_sg_d2_s64.csv --sample_size 64 --depth 2`
# Transactions ELFNLF
0_csv_to_elfnlf.py: generates the ELFNLF representation of transaction files + nodes file + a labeling in which a node that is incident on at least one laundering transaction is labeled as bad
1_edge_split_temporal.py: generates a temporal mask where edges at the beginning temporaly at training and rest are test
2_generate_gfp_masked.py: generates GFP features based on a mask. IF a mask has all the same value for mask it's like there is no mask
 pf

# Node-wise ELFNLF
0_csv_to_elfnlf.py: generates the ELFNLF representation of transaction files + nodes file + a labeling in which a node that is incident on at least one laundering transaction is labeled as bad
1_aggregate_features.py: aggregates node features to produce nodes_features.csv, a file with features for each node from the transactions, and nodes_features_counts.csv, a file with count (histogram) information for each node. Note that nodes_features.csv contains columns with NaN.

