# coding: utf-8
import pandas as pd
import os
import sys
dfs = []
raw_transaction_filder = sys.argv[1]
for f in [f for f in os.listdir(raw_transaction_filder) if 'Trans' in f]: 
    csv = pd.read_csv(os.path.join(raw_transaction_filder,f))
    csv = csv[csv['Receiving Currency'] != csv['Payment Currency']]
    dfs.append(csv)
    
df = pd.concat(dfs, axis=0)
histograms = {}
currencies = list(set(df['Payment Currency'].unique()).union(set(df['Receiving Currency'])))
currencies = ['US Dollar'] + [c for c in currencies if c != 'US Dollar']
histograms = {}
for i in range(len(currencies)):
    ci = currencies[i]
    for j in range(i+1, len(currencies)):
        cj = currencies[j]
        # Filtering for very small transactions (< 1)
        j_to_i = df[
                (df['Receiving Currency'] == ci) & (df['Payment Currency'] == cj)
                &~((df['Amount Paid'] < 1) | (df['Amount Paid'] < 1))
                ]
        i_to_j = df[
                (df['Receiving Currency'] == cj) & (df['Payment Currency'] == ci)
                &~((df['Amount Paid'] < 1) | (df['Amount Paid'] < 1))
                ]
        txs = pd.concat([i_to_j[['Amount Paid', 'Amount Received']].rename(columns={'Amount Paid':'i', 'Amount Received':'j'}, errors='raise'), j_to_i[['Amount Paid', 'Amount Received']].rename(columns={'Amount Paid':'j', 'Amount Received':'i'}, errors='raise')], axis=0)
        histograms[(ci, cj)] = txs
            
with open('conversions1.txt', 'w') as fout:
    for key, value in histograms.items():
        fout.write(str(key) + '\n')
        fout.write(str(pd.DataFrame(value['i']/value['j']).describe())+'\n')
            
conversion_rates = {c: (histograms[('US Dollar', c)]['i']/histograms[('US Dollar', c)]['j']).mean()
                    for c in currencies if c!= 'US Dollar'}
conversion_rates['US Dollar'] = 1.0
import json
with open('conversion_rates.json', 'w') as fout:
    fout.write(json.dumps(conversion_rates, indent=4))
