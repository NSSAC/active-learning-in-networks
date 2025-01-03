import pandas as pd
import pdb

nodes_df = pd.read_csv('bcentralities/ICIJ-nodes-selected.csv').drop_duplicates(subset='node_id', ignore_index=True)
nodes_df[['node_id', 'type', 'country_codes']].rename(columns={'node_id': 'vertex', 'type':'node_type'}).to_csv('bcentralities/type_country_steph.csv', index = True)
                                                                                                
