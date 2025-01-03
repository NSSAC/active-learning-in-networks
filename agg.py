import pdb
import pandas as pd
import json 
import sys

if len(sys.argv) < 3:
    print("Usage: python agg.py <output_csv_path> <result_file1> [<result_file2> ...]")
    exit(1)

files = sys.argv[2:]
output_file = sys.argv[1]

tups = []
for file in files:
    with open(file) as fin:
        for line in fin.readlines():
            tups.append(json.loads(line))
new_tups = []
DIR_SET=set([c for c in 'directed'])
UNDIR_SET=set([c for c in 'undirected'])
for tup in tups:
    new_tups.append(tup)
    if 'features_used' in tup.keys():
        new_tups[-1]['features'] = tup['features_used']
    #pdb.set_trace()
    if DIR_SET.intersection(set(new_tups[-1]['features'])) == DIR_SET:
        new_tups[-1]['features'] = [f for f in new_tups[-1]['features'] if f not in 'directed']
        new_tups[-1]['features'].append('directed')
    elif UNDIR_SET.intersection(set(new_tups[-1]['features'])) == UNDIR_SET:
        new_tups[-1]['features'] = [f for f in new_tups[-1]['features'] if f not in 'undirected']
        #new_tups[-1]['features'].append('undirected')
    #else:
        #new_tups[-1]['features'].append('undirected')
features = list(set([f for t in tups for f in t['features']]))
print(features)
for t in tups:
    for feat in features:
        t['feat_'+feat] = feat in t['features']
    del t['features']

results = pd.DataFrame(tups)
results.to_csv(output_file, index=False)
#from tabulate import tabulate
#results['feat_ohe'] = (results['feat_entities'] == True) | (results['feat_officers'] == True) | (results['feat_intermediaries'] == True) | (results['feat_addresses'] == True)
#results['feat_cen'] = (results['feat_betweenness_centrality'] == True) |  (results['feat_eigenvector_centrality'] == True) |  (results['feat_pagerank'] == True) | (results['feat_degree_centrality'] == True) |  (results['feat_ohe'] == True) |  (results['feat_directed'] == True)  
#results['feat_sg32'] = (results['feat_5_17.graph_32'] == True) 
#results['feat_sg64'] = (results['feat_5_17.graph_32'] == True) 
##best_results = results.loc[results.groupby('method')['aucroc'].idxmax()].rename(columns={'feat_betweenness_centrality':'B', 'feat_eigenvector_centrality':'E', 'feat_pagerank':'PR','feat_degree_centrality':'D', 'feat_ohe':'OHE', 'feat_directed': 'Directed'})
#best_results = results.loc[results.groupby('method')['aucroc'].idxmax()].rename(columns={'feat_betweenness_centrality':'B', 'feat_eigenvector_centrality':'E', 'feat_pagerank':'PR','feat_degree_centrality':'D', 'feat_ohe':'OHE', 'feat_directed': 'Directed'})
##print(tabulate(best_results[['method', 'Directed', 'B', 'E', 'PR', 'D', 'OHE', 'aucroc', 'top_0_location']], headers='keys', tablefmt='psql'))
#