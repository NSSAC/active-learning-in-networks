import pandas as pd
import pdb

nodes_df = pd.read_csv('bcentralities/ICIJ-nodes-selected.csv').drop_duplicates(subset='node_id', ignore_index=True)
print("icij_steph size:", nodes_df.shape[0])


ranked_names = []
failed = []
with open('/home/nmm2uy/icij/bcentralities/vertexRanks-vertexRanks', 'r') as fin:
    for rank, name in enumerate(fin.readlines()):
        name = name.strip()
        ranked_names.append(name)
ranked_names_df = pd.DataFrame(ranked_names, columns=['name']).drop_duplicates(ignore_index=True).reset_index().rename(columns={'index':'rank'})
ranked_names_dict = dict(zip(ranked_names_df['name'], ranked_names_df['rank'])) 

print("Ranked nodes:", len(ranked_names))
nodes_df['rank'] = nodes_df['name'].apply(lambda x: ranked_names_dict.get(x, ranked_names_df.shape[0])+1)
max_val = nodes_df['rank'].max()
min_val = nodes_df['rank'].min()
nodes_df['rel_centrality'] = 1-(((max_val)-(nodes_df['rank']))/(max_val-1))
assert nodes_df.sort_values(by=['rel_centrality', 'node_id'])['node_id'].equals(nodes_df.sort_values(by=['rank', 'node_id'])['node_id'])
nodes_df[['node_id', 'rel_centrality', 'rank']].rename(columns={'rank':'rel_rank'}).to_csv('~/icij-data/icij_stephv1_dedup/rel_cen_steph.csv', index = False)
                                                                                                
