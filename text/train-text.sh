#!/bin/bash
#SBATCH -J hyla_text
#SBATCH -o hyla_text.o%j
#SBATCH -e hyla_text.o%j
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=5000
#SBATCH -t 12:00:00
#SBATCH --partition=gpu  --gres=gpu:1

# all paths below are relative to the text/ directory
cd "$(dirname "$0")" || exit 1

manifold=lorentz
suff=$manifold
n=10
preproc_seed=42

datasets=("R8" "R52" "ohsumed" "mr")

for ds in "${datasets[@]}"; do
	echo "Running for dataset $ds..."

	# preprocessing is seeded (preproc_seed), so the generated splits are
	# reproducible; skip it when the graph is already built
	if [ ! -f datasets/processed_data/ind.$ds.BCD.adj ]; then
		python3 -u remove_words.py --dataset $ds
		python3 -u build_graph.py --dataset $ds --seed $preproc_seed
	fi

	echo "$ds" >> results_transductive_$suff.txt
	for ((i = 1; i <= $n; i++)); do
		echo "seed=$i" >> results_transductive_$suff.txt
		python3 -u TextHyLa.py \
			   -manifold $manifold \
			   -model hyla \
			   -dataset $ds \
			   -quiet \
			   -seed $i >> results_transductive_$suff.txt
	done

	echo "$ds" >> results_inductive_$suff.txt
	for ((i = 1; i <= $n; i++)); do
		echo "seed=$i" >> results_inductive_$suff.txt
		python3 -u TextHyLa.py \
			   -manifold $manifold \
			   -model hyla \
			   -dataset $ds \
			   -quiet \
			   -seed $i \
			   -inductive >> results_inductive_$suff.txt
	done
done
