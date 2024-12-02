#!/bin/bash
requirements=(
	pandas
	scikit-learn
	torch
	torch_geometric
	git+https://github.com/pyg-team/pyg-lib.git
	pygod
	cugraph-cu11\ --extra-index-url=https://pypi.nvidia.com
	regex
	)

for ((i = 0; i < ${#requirements[@]}; i++))
do
	pip install ${requirements[$i]}
done

