#!/bin/bash
#PBS -N hyla
#PBS -l select=1:ncpus=1:mem=16gb:ngpus=1:gpu_mem=16gb -l walltime=12:00:00
#PBS -o logs/
#PBS -j oe

export HOME=/auto/brno2/brno2/tomn
cd $HOME/hyla/nc
conda activate hyla
export CUDA_VISIBLE_DEVICES=0

datasets=("citeseer" "cora" "disease_nc" "pubmed")

for ds in "${datasets[@]}"; do
	echo "Running for dataset $ds..."
	echo "$ds" >> results.txt
	python3 HyLa.py \
	       -manifold poincare \
	       -model hyla \
	       -use_feats \
	       -he_dim 16 \
	       -quiet \
	       -dataset $ds \
	       -tuned >> results.txt
done

ds="airport"
echo "Running for dataset $ds..."
echo "$ds" >> results.txt
python3 HyLa.py \
       -manifold poincare \
       -model hyla \
       -he_dim 16 \
       -quiet \
       -dataset $ds \
       -tuned >> results.txt

ds="reddit"
echo "Running for dataset $ds..."
echo "$ds" >> results.txt
python3 HyLa.py \
       -manifold poincare \
       -model hyla \
       -he_dim 16 \
       -quiet \
       -dataset $ds \
       -inductive \
       -use_feats \
       -tuned >> results.txt



# 
# remove -use_feats option for airport, add -inductive option for inductive training on reddit
