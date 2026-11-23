#!/bin/bash
#SBATCH -J hyla_text
#SBATCH -o hyla_text.o%j
#SBATCH -e hyla_text.o%j
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=5000
#SBATCH -t 12:00:00
#SBATCH --partition=gpu  --gres=gpu:1

export HOME=/auto/brno2/brno2/tomn
cd $HOME/hyla/text
conda activate hyla
export CUDA_VISIBLE_DEVICES=0
datasets=("R8" "R52" "ohsumed" "mr")

mv results_inductive.txt results_inductive.txt.bak
mv results_transductive.txt results_transductive.txt.bak
       
for ds in ${datasets[@]}; do
python3 remove_words.py --dataset $ds
python3 build_graph.py --dataset $ds

echo "$ds" >> results_inductive.txt
echo "$ds" >> results_transductive.txt
echo "==== $ds ===="

python3 TextHyLa.py \
       -manifold poincare \
       -model hyla \
       -dataset $ds \
       -quiet \
       -inductive >> results_inductive.txt

python3 TextHyLa.py \
       -manifold poincare \
       -model hyla \
       -dataset $ds \
       -quiet \
       >> results_transductive.txt
done
