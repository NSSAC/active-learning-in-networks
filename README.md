# Anomaly detection on Offshore network
Provided codes are for carrying out anomaly detection on an offshore network graph; Panama papers. It can be easily generalized to another network from the offshore dataset. It can also be generalized to other networks, but the data reading part will need to be modified.

## Code

### `centralities.py`
Reads the offshore network data, selects the panama networks graph from the dataset, and calculates four centralities for each vertex:
1. Betweenness
2. Eigenvector
3. Degree
4. PageRank
Stores the output in a dataframe with the index (vertex) as the vertex ID, and each column is a centrality measure. Column names correspond to the centrality.

### `blacklist.py'
Downloads a blacklist list from opensanctions and finds the sancitoned nodes that occur in the offshore network. We use the following dataset:
https://www.opensanctions.org/datasets/sanctions/

Saves the blacklisted nodes' names in a CSV `blacklist.csv`.

### `anomaly_detection.py`
Reads a table containing the features of each vertex and does anomaly detection on them. Needs the features of vertices to be saved in a table, and the blacklisted nodes' names to be saved in a table as well.