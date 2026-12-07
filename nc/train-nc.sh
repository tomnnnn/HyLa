#!/bin/bash
#PBS -N hyla
#PBS -l select=1:ncpus=1:mem=16gb:ngpus=1:gpu_mem=16gb -l walltime=12:00:00
#PBS -o logs/
#PBS -j oe

manifold=lorentz
suff=$manifold
n=10

datasets=("citeseer" "cora" "disease_nc" "pubmed")

mv "results_$suff.txt" "results_$suff.txt.bak" 2>/dev/null

for ds in "${datasets[@]}"; do
	echo "Running for dataset $ds..."
	echo "$ds" >> results_$suff.txt
	for ((i = 1; i <= $n; i++)); do
		python3 -u HyLa.py \
			   -manifold $manifold \
			   -model hyla \
			   -use_feats \
			   -he_dim 16 \
			   -quiet \
			   -dataset $ds \
			   -seed $i \
			   -tuned >> results_$suff.txt
	done
done

ds="airport"
echo "Running for dataset $ds..."
echo "$ds" >> results_$suff.txt
for ((i = 1; i <= $n; i++)); do
	python3 -u HyLa.py \
		   -manifold $manifold \
		   -model hyla \
		   -he_dim 16 \
		   -quiet \
		   -dataset $ds \
		   -seed $i \
		   -tuned >> results_$suff.txt
done

ds="reddit"
echo "Running for dataset $ds..."
echo "$ds" >> results_$suff.txt
for ((i = 1; i <= $n; i++)); do
	python3 -u HyLa.py \
		   -manifold $manifold \
		   -model hyla \
		   -he_dim 50 \
		   -quiet \
		   -dataset $ds \
		   -inductive \
		   -use_feats \
		   -seed $i \
		   -tuned >> results_$suff.txt
done



# 
# remove -use_feats option for airport, add -inductive option for inductive training on reddit
# reddit uses the paper's 50-dimensional embedding; all other datasets use 16
