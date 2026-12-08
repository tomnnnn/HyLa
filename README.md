## Laplacian Features for Learning with Hyperbolic Space

#### Authors:
* [Tao Yu](http://www.cs.cornell.edu/~tyu/)
* [Christopher De Sa](http://www.cs.cornell.edu/~cdesa/)

## Introduction
This repo contains official implementation for HyLa (HYperbolic LAplacian features), described in the paper [Laplacian Features for Learning with Hyperbolic Space](https://arxiv.org/abs/2202.06854).

Our HyLa feature, when used together with a simple linear graph model, i.e., SGC, can already achieves impressive performance. For example, on the node classification tasks over standard benchmarks with 16 dimensional hypebolic embeddings (baseline results taken from corresponding papers):

Dataset (Hyperbolicity) | HyLa-SGC | [HGCN](https://arxiv.org/abs/1910.12933) | [SGC](https://arxiv.org/abs/1902.07153) 
:----------------------:|:--------:|:----:|:---:|
Disease (0.0) | 91.3 % | 74.5 % | 69.5%
Airport (1.0) | 95.8% | 90.6 % | 80.6%
Pubmed (3.5) | 81.1 % | 80.3 % | 78.9%
Citeseer (5.0) | 72 % | 64.0 % | 71.9%
Cora (11.0)| 82.6 % | 79.9 % | 81.0%

### Dependencies and Setup
PyTorch>=1.0.0 is required to run the implementation, other dependences are provided in `requirements.txt`, before training, set up environments by simply running 
```
$ conda env create -f environment.yml
$ conda activate hyla
```

### Task and Data
This repo contains implementation for both node classification (`./nc`) and text classification (`./text`) task. For the node classification task, The `./nc/datasets/` folder includes both standard benchmarks (Cora, Citeseer, and Pubmed), social network (Reddit) and hyperbolid datasets (Airport, and Disease). Due to space limit, please download reddit dataset from [FastGCN](https://github.com/matenure/FastGCN/issues/9) and put `reddit_adj.npz`, `reddit.npz` under `./nc/datasets/reddit/`.

Implementation for text classification following ([Graph Convolutional Networks for Text Classification](https://arxiv.org/abs/1809.05679) and [Simplifying Graph Convolutional Networks](https://arxiv.org/abs/1902.07153)).
Code modified from repo Text-GCN(https://github.com/yao8839836/text_gcn) and SGC(https://github.com/Tiiiger/SGC). Both transductive and inductive settings are considered, where HyLa-SGC outperforms Text-GCN and Text-SGC especially in the inductive setting. We get the text data (R8, R52, Ohsumed, and MR) from [Text-GCN repo](https://github.com/yao8839836/text_gcn) and process with `remove_words.py`, `build_graph.py` following [SGC repo](https://github.com/Tiiiger/SGC) with some slight changes to the code. If you want to redo the processing, see options with `python build_graph.py --help` and `python remove_words.py --help`. Please put processed data into `./text/datasets/processed_data/`.

## Usage
### Node Classification
We tune the hyperparameters with grid search for all datasets at both 16 (`./nc/hyper_parameters_16d.json`) and 50 dimension (`./nc/hyper_parameters_50d.json`). Simply specify the dataset and dimension in `train-nc.sh` and run 
```
$ bash train-nc.sh
```
to get results in the paper. Following the paper, `reddit` uses the 50-dimensional embedding while every other node-classification dataset uses 16. Particularly, please remove `-use_feats` option for `airport` dataset and include `-inductive` option for inductive training on `reddit`. For a detailed look of the code, see more options with `python ./nc/HyLa.py --help` and add hyperparameters you want to change in `train-nc.sh`.

#### Hyperparameter tuning

`-tuned` loads `nc/hyper_parameters_{dim}d.json`, which maps each dataset to a set of hyperparameters. These files are **manifold-agnostic**: the values were grid-searched with the default Poincaré model and are reused verbatim for Lorentz (and Euclidean). Because the manifolds use different Riemannian optimizers (`rgrad`/`expm`) and embedding initialisation, the same `lr_e` is generally not optimal for all of them. Tune a manifold separately with `nc/tune-nc.py`, which runs a grid or random search, ranks configurations by mean validation accuracy over several seeds, and writes a manifold-specific file (e.g. `nc/hyper_parameters_16d_lorentz.json`) that `-tuned` prefers automatically:

```bash
# 30 random configurations, each averaged over 3 seeds, 8 runs in parallel
python nc/tune-nc.py -dataset cora -manifold lorentz \
    -seeds 1 2 3 -n-trials 30 -jobs 8

# full grid over the built-in search space
python nc/tune-nc.py -datasets citeseer cora disease_nc pubmed airport \
    -manifold lorentz -grid -seeds 1 2 3 -jobs 8

# custom search space (JSON file or inline JSON)
python nc/tune-nc.py -dataset pubmed -manifold lorentz \
    -search-space my_space.json -n-trials 40
```

The tuner searches `hyla_dim`, `order`, `lambda_scale`, `lr_e`, `lr_c` and `epochs`, selects by `last_val_acc` (the metric matching the final-model test evaluation), and writes both the tuned JSON and a `*_trials_<dataset>.json` leaderboard. `he_dim` defaults to the paper protocol: `reddit` is tuned at 50 dimensions and every other dataset at 16; pass `-he_dim` to force one value. Datasets with different dimensions are written to their matching `hyper_parameters_{dim}d...` files. A tqdm progress bar shows the elapsed time, per-run rate and remaining-time estimate; pass `-no-progress` for plain log files, or `-verbose` to also print a line per completed run. Use `-h` to see all options.

To make tuning faster, combine parallelism with a cheap screening stage:

```bash
# Screen 100 configs for 20 epochs on one seed, then re-run only the best 5
# for the full 100 epochs x 3 seeds, spread over 4 GPUs.
python nc/tune-nc.py -datasets cora disease_nc -manifold lorentz -he_dim 16 \
    -n-trials 100 -screen-epochs 20 -screen-seeds 1 -top-k 5 \
    -seeds 1 2 3 -jobs 16 -gpus 0 1 2 3
```

- `-screen-epochs`/`-screen-seeds`/`-top-k` implement a successive-halving-style search: the short screening run is only used to rank configurations, and only survivors are trained at full fidelity. Screening ranking is heuristic, so keep enough survivors.
- `-jobs` sets the number of parallel runs; `-gpus` distributes them round-robin over several devices (without it every run uses `-gpu`).
- `-threads-per-job` caps BLAS/OMP threads per run (defaults to 1 when `-jobs > 1`) to avoid CPU oversubscription.
- Prefer random search (the default) plus a narrow search space over a full grid; run `-grid` only for small spaces.

#### Full pipeline: tune, then benchmark

`nc/run-nc.py` chains both stages: it tunes each dataset with `tune-nc.py`, then trains the tuned configuration with `HyLa.py -tuned` over N seeds per dataset and reports the final validation and test accuracy as mean ± standard deviation. It also writes a LaTeX table in the paper's format (one column per dataset, one row each for val and test accuracy):

```bash
python nc/run-nc.py -manifold lorentz \
    -n-trials 30 -screen-epochs 20 -top-k 5 -tune-seeds 1 2 3 \
    -runs 10 -jobs 16 -gpus 0 1 2 3
```

It writes `nc/results_{manifold}.txt` (same format as `train-nc.sh`, readable by `parse_results.py`), `nc/summary_{manifold}.json` (train/val/test mean, variance, std, min/max and per-seed values), `nc/paper_{manifold}.tex` (booktabs table with val and test `mean ± std`), and `nc/benchmark_{manifold}.json` (resumable checkpoint). Use `-skip-tuning` to benchmark existing tuned values, `-resume` to continue an interrupted benchmark, or `-datasets ...`/`-runs ...` to restrict the run. Dataset-specific `-use_feats`/`-inductive` flags and `he_dim` values (`reddit`=50, others=16) are applied automatically, and the same `-jobs`/`-gpus`/screening options as the tuner are available.

### Text Classification
We tune the hyperparameters with grid search for all datasets at both transductive (`./text/hyper_parameters_transductive.json`) and inductive (`./text/hyper_parameters_inductive.json`) setting. The hyperbolic embedding dimension follows the paper: 50 for every dataset except transductive MR, which uses 30 (inductive MR uses 50). Please specify training options (e.g. datasets) in `train-text.sh` and run
```
$ bash train-text.sh
```
to get results in the paper. See more options with `python ./text/TextHyLa.py --help` and add extra hyperparameters in `train-text.sh` to play with it. 

#### Hyperparameter tuning and full pipeline

The shipped text hyperparameters are shared across manifolds (transductive) or keyed by manifold (inductive), and were tuned for Poincaré. As in node classification, Lorentz generally needs its own learning rates. `text/tune-text.py` searches `hyla_dim`, `lambda_scale`, `lr_e`, `lr_c` and `epochs` (plus `order` for transductive), keeps `he_dim` at the paper's per-dataset values (transductive `mr`=30, all others 50; inductive all 50) unless you add it to the search space, and writes a manifold-specific file that `TextHyLa.py` prefers automatically:

- transductive: `text/hyper_parameters_transductive_{manifold}.json`
- inductive: `text/hyper_parameters_inductive_{manifold}.json`

`text/run-text.py` chains tuning and benchmarking: it tunes each dataset, then trains the tuned configuration with `TextHyLa.py` over N seeds per dataset and reports the final validation and test accuracy as mean ± standard deviation. It also writes a LaTeX table in the paper's format (one column per dataset, one row each for val and test accuracy).

```bash
# Tune + benchmark Lorentz, transductive, 10 runs per dataset
python text/run-text.py -manifold lorentz \
    -n-trials 20 -screen-epochs 40 -top-k 5 -tune-seeds 1 2 3 \
    -runs 10 -jobs 8

# Same for the inductive setting
python text/run-text.py -manifold lorentz -inductive \
    -n-trials 20 -screen-epochs 40 -top-k 5 -runs 10 -jobs 8

# Both settings in one command (mirrors train-text.sh)
python text/run-text.py -manifold lorentz -both-modes \
    -n-trials 20 -screen-epochs 40 -top-k 5 -runs 10 -jobs 8

# Benchmark existing tuned values without searching
python text/run-text.py -manifold lorentz -skip-tuning -runs 10
```

Preprocessing (`remove_words.py` and `build_graph.py --seed 42`) runs automatically when a dataset's processed graph is missing; pass `-skip-preprocess` to disable it. The pipeline writes `text/results_{mode}_{manifold}.txt` (same format as `train-text.sh`, readable by `nc/parse_results.py`), `text/summary_{mode}_{manifold}.json` (train/val/test mean, variance, std, min/max and per-seed values), `text/paper_{mode}_{manifold}.tex` (booktabs table with val and test `mean ± std`), and `text/benchmark_{mode}_{manifold}.json` (resumable checkpoint). Use `-resume`, `-datasets ...`, `-runs ...`, `-seeds ...`, `-tag ...` or the same `-jobs`/`-gpus`/screening options as the NC tuner. `TextHyLa.py` gained a `-no_hyperparams` flag (used by the tuner) so CLI values override the JSON, and it keeps loading the shipped files when no tuned file exists.

### Some notes
Early stopping is provided in the code, i.e., resume back to the model with best val accuracy, though it's not used when reporting results. Some of the code was also adapted from [poincare-embeddings](https://github.com/facebookresearch/poincare-embeddings) and [hgcn](https://github.com/HazyResearch/hgcn/blob/master/README.md) to set up e.g., baselines,  hyperbolic models and optimizers. 


### Citation
If you find this repo useful, please cite:
```
@article{yu2022hyla,
  title={Laplacian Features for Learning with Hyperbolic Space},
  author={Yu, Tao and De Sa, Christopher},
  journal={arXiv preprint arXiv:2202.06854},
  year={2022}
}
```
