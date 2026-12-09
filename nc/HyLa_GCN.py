#!/usr/bin/env python3
import os
import sys
import inspect
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
import numpy as np
import torch
import logging
import argparse
import json
from hype.checkpoint import LocalCheckpoint
from hype.rsgd import RiemannianSGD
from hype import MANIFOLDS, MODELS, build_model
from hype.models import GCN
from hype.hyla_utils import sgc_precompute, acc_f1, load_data
import torch.nn.functional as F
import timeit
import gc

def generate_ckpt(opt, model, path):
    checkpoint = LocalCheckpoint(
            path,
            include_in_all={'conf' : vars(opt)},
            start_fresh=opt.fresh
        )
    state = checkpoint.initialize({'epoch': 0, 'model': model.state_dict()})
    model.load_state_dict(state['model'])
    opt.epoch_start = state['epoch']
    return checkpoint

def get_features(model_f, features, device):
    if model_f is None:
        return features.to(device)
    HyLa_features = model_f()
    return torch.mm(features.to(HyLa_features.device), HyLa_features)

def test_regression(model_f, model_c, features, adj, test_labels, test_index, metric='acc'):
    with torch.no_grad():
        if model_f is not None:
            model_f.eval()
        model_c.eval()
        HyLa_features = get_features(model_f, features, adj.device)
        predictions = model_c(HyLa_features, adj)[test_index]
        del HyLa_features
        acc, f1 = acc_f1(predictions, test_labels)
    if metric == 'f1':
        return f1
    return acc

def train(model_f,
          model_c,
          optimizer_f,
          optimizer_c,
          data,
          opt,
          log,
          progress=False,
          ckps=None,
):
    adj = data['adj_train'].to(opt.device)
    val_acc_best = 0.0
    train_acc_best = 0.0
    for epoch in range(opt.epoch_start, opt.epochs):
        t_start = timeit.default_timer()
        if model_f is not None:
            model_f.train()
            optimizer_f.zero_grad()
        model_c.train()
        optimizer_c.zero_grad()
        HyLa_features = get_features(model_f, data['features'], opt.device)
        predictions = model_c(HyLa_features, adj)[data['idx_train']]
        del HyLa_features
        loss = F.cross_entropy(predictions, data['labels'][data['idx_train']].to(opt.device))
        loss.backward()
        if model_f is not None:
            optimizer_f.step()
        optimizer_c.step()
        train_acc = test_regression(
            model_f, model_c, data['features'], adj, data['labels'][data['idx_train']].to(opt.device),
            data['idx_train'], metric = opt.metric)
        val_acc = test_regression(model_f, model_c, data['features'], adj,
                                  data['labels'][data['idx_val']].to(opt.device), data['idx_val'], metric = opt.metric)
        if val_acc>val_acc_best:
            val_acc_best = val_acc
            if ckps is not None:
                ckps[0].save({
                'model': model_f.state_dict(),
                'epoch': epoch,
                'val_acc_best': val_acc_best,
                })
                ckps[1].save({
                'model': model_c.state_dict(),
                'epoch': epoch,
                'val_acc_best': val_acc_best,
                })
        if train_acc>train_acc_best:
            train_acc_best = train_acc
        if progress:
            log.info(
                'running stats: {'
                f'"epoch": {epoch}, '
                f'"elapsed": {timeit.default_timer()-t_start:.2f}, '
                f'"train_acc": {train_acc*100.0:.2f}%, '
                f'"val_acc": {val_acc*100.0:.2f}%, '
                f'"loss_c": {loss.cpu().item():.4f}, '
                '}'
            )
        gc.collect()
        torch.cuda.empty_cache()
    return train_acc, train_acc_best, val_acc, val_acc_best

def main():
    parser = argparse.ArgumentParser(description='Train HyLa-GCN for node classification tasks')
    parser.add_argument('-checkpoint', action='store_true', default=False)
    parser.add_argument('-task', type=str, default='nc', help='learning task')
    parser.add_argument('-dataset', type=str, required=True,
                        help='Dataset identifier [cora|disease_nc|pubmed|citeseer|airport]')
    parser.add_argument('-he_dim', type=int, default=2,
                        help='Hyperbolic Embedding dimension')
    parser.add_argument('-hyla_dim', type=int, default=100,
                        help='HyLa feature dimension')
    parser.add_argument('-order', type=int, default=2,
                        help='total number of propagations, same as HyLa.py (2 means the standard two-layer GCN)')
    parser.add_argument('-manifold', type=str, default='poincare',
                        choices=MANIFOLDS.keys(), help='model of hyperbolic space')
    parser.add_argument('-lorentz_retraction', type=str,
                        choices=['poincare_equiv', 'exp'],
                        default='poincare_equiv',
                        help='retraction for the Lorentz model (ignored for other manifolds)')
    parser.add_argument('-lorentz_step_cap', type=float, default=None,
                        help='optional tangent-norm cap for the native Lorentz exp map (default: off)')
    parser.add_argument('-model', type=str, default='hyla',
                        choices=MODELS.keys(), help='feature model class, hyla|rff')
    parser.add_argument('-lr_e', type=float, default=0.1,
                        help='Learning rate for hyperbolic embedding')
    parser.add_argument('-lr_c', type=float, default=0.1,
                        help='Learning rate for the classifier GCN')
    parser.add_argument('-epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('-hidden', type=int, default=16,
                        help='Hidden dimension of the GCN')
    parser.add_argument('-dropout', type=float, default=0.0,
                        help='Dropout rate of the GCN, 0.0 means no dropout (as SGC)')
    parser.add_argument('-weight_decay', type=float, default=0.0,
                        help='Weight decay of the classifier GCN, 0.0 means no weight decay (as SGC)')
    parser.add_argument('-layer_norm', action='store_true', default=False,
                        help='Normalize the input HyLa features of each node before the GCN')
    parser.add_argument('-row_norm', action='store_true', default=False,
                        help='Row-normalize (L1) the input HyLa features of each node before the GCN')
    parser.add_argument('-init_scale', type=float, default=None,
                        help='re-initialize the embeddings uniformly in [-init_scale, init_scale] (default: 1e-4 as HyLa.py)')
    parser.add_argument('-raw_feats', action='store_true', default=False,
                        help='sanity check: standard GCN on the row-normalized original features, without HyLa')
    parser.add_argument('-fresh', action='store_true', default=False,
                        help='Override checkpoint')
    parser.add_argument('-debug', action='store_true', default=False,
                        help='Print debuggin output')
    parser.add_argument('-gpu', default=0, type=int,
                        help='Which GPU to run on (-1 for no gpu)')
    parser.add_argument('-seed', default=43, type=int, help='random seed')
    parser.add_argument('-sparse', default=True, action='store_true',
                        help='Use sparse gradients for embedding table')
    parser.add_argument('-quiet', action='store_true', default=False)
    parser.add_argument('-lre_type', choices=['scale', 'constant'], default='constant')
    parser.add_argument('-optim_type', choices=['adam', 'sgd'], default='adam', help='optimizer used for the classification GCN model')
    parser.add_argument('-metric', choices=['acc', 'f1'], default='acc', help='what metrics to report')
    parser.add_argument('-lambda_scale', type=float, default=0.07, help='scale of lambdas when generating HyLa features')
    parser.add_argument('-use_feats', action='store_true', default=False, help='whether embed in the feature level, otherwise node level')
    parser.add_argument('-tuned', action='store_true', default=False, help='whether use tuned hyper-parameters (tuned for HyLa-SGC)')
    opt = parser.parse_args()

    if opt.tuned:
        hyper_parameters = None
        candidates = [
            f'{currentdir}/hyper_parameters_{opt.he_dim}d_{opt.manifold}.json',
            f'{currentdir}/hyper_parameters_{opt.he_dim}d.json',
        ]
        for tuned_path in candidates:
            if not os.path.exists(tuned_path):
                continue
            with open(tuned_path,) as f:
                tuned_for_path = json.load(f)
            if opt.dataset in tuned_for_path:
                hyper_parameters = tuned_for_path[opt.dataset]
                break
        if hyper_parameters is None:
            raise KeyError(f'no tuned hyper-parameters for dataset {opt.dataset!r}')
        explicit = {a.lstrip('-') for a in sys.argv[1:] if a.startswith('-')}
        for key in ['he_dim', 'hyla_dim', 'order', 'lambda_scale', 'lr_e', 'lr_c', 'epochs']:
            if key not in explicit:
                setattr(opt, key, hyper_parameters[key])

    opt.metric = 'acc'
    opt.epoch_start = 0
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)

    opt.split_seed = opt.seed
    opt.progress = not opt.quiet

    log_level = logging.DEBUG if opt.debug else logging.INFO
    log = logging.getLogger('HyLa')
    logging.basicConfig(level=log_level, format='%(message)s', stream=sys.stdout)

    torch.set_default_dtype(torch.float64)
    opt.device = torch.device(f'cuda:{opt.gpu}' if opt.gpu >= 0 and torch.cuda.is_available() else 'cpu')

    data_path = f'{currentdir}/datasets/' + opt.dataset + '/'
    if opt.dataset in ['cora', 'disease_nc', 'pubmed', 'citeseer', 'airport']:
        data = load_data(opt, data_path)
    else:
        raise NotImplementedError(f'dataset {opt.dataset} is not supported by HyLa-GCN')

    if opt.use_feats:
        if opt.progress:
            log.info(f'hyperbolic Laplacian features used in the feature level ...')
        feature_dim = data['features'].size(1)
    else:
        if opt.progress:
            log.info(f'hyperbolic Laplacian features used in the node level ...')
        feature_dim = data['adj_train'].size(1)
    if opt.progress:
        log.info(f'info about the data, training set size :{len(data["idx_train"])}, val size:{len(data["idx_val"])}, test size: {len(data["idx_test"])}')
        log.info(f'size of original feature matrix: {data["features"].size()}, number of classes {data["labels"].max().item()+1}')
        log.info('precomputing features')

    assert opt.order >= 2, 'HyLa-GCN needs order >= 2 (two layers)'
    if not opt.use_feats:
        features = data['adj_train'].to_dense()
        data['features'], nonzero_perc = sgc_precompute(data['adj_train'], features, opt.order-2)
    else:
        features = data['features'].to_dense()
        if opt.raw_feats:
            features = features / features.sum(1, keepdim=True).clamp(min=1e-12)
        data['features'], nonzero_perc = sgc_precompute(data['adj_train'], features, opt.order-1)
    if opt.progress:
        log.info(f'nonzero_perc during adjacency matrix precomputations: {nonzero_perc}%')

    if opt.raw_feats:
        assert opt.use_feats, '-raw_feats needs -use_feats'
        model_f, optimizer_f = None, None
        classifier_in_dim = feature_dim
    else:
        model_f = build_model(opt, feature_dim).to(opt.device)
        if opt.init_scale is not None:
            model_f.lt.weight.data.uniform_(-opt.init_scale, opt.init_scale)
        classifier_in_dim = opt.hyla_dim
        if opt.lre_type == 'scale':
            opt.lr_e = opt.lr_e * len(data['idx_train'])
        if opt.manifold == 'euclidean':
            optimizer_f = torch.optim.SGD(model_f.parameters(), lr=opt.lr_e)
        elif opt.manifold in ('poincare', 'lorentz'):
            optimizer_f = RiemannianSGD(model_f.optim_params(), lr=opt.lr_e)

    model_c = GCN(classifier_in_dim, opt.hidden, data['labels'].max().item()+1, 
                  dropout=opt.dropout, layer_norm=opt.layer_norm, row_norm=opt.row_norm).to(opt.device)
    if opt.optim_type == 'sgd':
        optimizer_c = torch.optim.SGD(model_c.parameters(), lr=opt.lr_c, weight_decay=opt.weight_decay)
    elif opt.optim_type == 'adam':
        optimizer_c = torch.optim.Adam(model_c.parameters(), lr=opt.lr_c, weight_decay=opt.weight_decay)
    else:
        raise NotImplementedError


    ckps = None
    if opt.checkpoint and not opt.raw_feats:
        ckp_fm = generate_ckpt(opt, model_f, f'{currentdir}/datasets/' + opt.dataset + '/fm_gcn.pt')
        ckp_cm = generate_ckpt(opt, model_c, f'{currentdir}/datasets/' + opt.dataset + '/cm_gcn.pt')
        ckps = (ckp_fm, ckp_cm)
    t_start_all = timeit.default_timer()
    train_acc, train_acc_best, val_acc, val_acc_best = train(
        model_f, model_c, optimizer_f, optimizer_c,
        data, opt, log, progress=opt.progress, ckps=ckps)
    if opt.progress:
        log.info(f'TOTAL ELAPSED: {timeit.default_timer()-t_start_all:.2f}')
    if opt.checkpoint and ckps is not None:
        state_fm = ckps[0].load()
        state_cm = ckps[1].load()
        model_f.load_state_dict(state_fm['model'])
        model_c.load_state_dict(state_cm['model'])
        if opt.progress:
            log.info(f'early stopping, loading from epoch: {state_fm["epoch"]} with val_acc_best: {state_fm["val_acc_best"]}')
    test_acc = test_regression(
        model_f, model_c, data['features'], data['adj_train'].to(opt.device),
        data['labels'][data['idx_test']].to(opt.device), data['idx_test'], metric = opt.metric)
    log.info(
            f'"|| last train_acc": {train_acc*100.0:.2f}%, '
            f'"|| best train_acc": {train_acc_best*100.0:.2f}%, '
            f'"|| last val_acc": {val_acc*100.0:.2f}%, '
            f'"|| best val_acc": {val_acc_best*100.0:.2f}%, '
            f'"|| test_acc": {test_acc*100.0:.2f}%.'
        )

if __name__ == '__main__':
    main()
