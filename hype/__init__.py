#!/usr/bin/env python3
# Copyright (c) 2018-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from . import manifolds
import argparse
from . import models

MANIFOLDS = {
    'lorentz': manifolds.LorentzManifold,
    'poincare': manifolds.PoincareManifold,
    'euclidean': manifolds.EuclideanManifold,
}

MODELS = {
    'hyla': models.HyLa,
    'rff': models.RFF,
}

def build_model(opt, N):
    if isinstance(opt, argparse.Namespace):
        opt = vars(opt)
    manifold_name = opt['manifold']
    manifold_kwargs = {'K': None}
    if manifold_name == 'lorentz':
        manifold_kwargs['retraction'] = opt.get(
            'lorentz_retraction', 'poincare_equiv')
        manifold_kwargs['step_cap'] = opt.get('lorentz_step_cap', None)
    manifold = MANIFOLDS[manifold_name](**manifold_kwargs)
    return MODELS[opt['model']](
        manifold,
        dim=opt['he_dim'],
        size=N,
        HyLa_fdim=opt['hyla_dim'],
        scale=opt['lambda_scale'],
        sparse=opt['sparse'],
    )

def get_model(model_opt, nfeat, nclass, adj=None, dropout=0.0):
    if model_opt == "SGC":
        model = models.SGC(nfeat=nfeat,
                    nclass=nclass)
    else:
        raise NotImplementedError('model:{} is not implemented!'.format(model_opt))
    return model
