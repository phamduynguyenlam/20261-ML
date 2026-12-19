import argparse
import gc
import json
import math
import os
from pathlib import Path
import pickle
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder

from acquisition_policy import AcquisitionPolicy
from batch_diversity import batch_diversity_metrics
from dataset import get_dataset, get_handler
from models import MLP, LinearModel
from pool_state import PoolState
import resnet
import vgg
from experiment import (seed_everything, validate_query, data_fingerprint,
                        restore_rng, save_round, validate_resume, acquisition_rng)
from query_strategies import (RandomSampling, BadgeSampling, BaselineSampling,
    LeastConfidence, MarginSampling, EntropySampling, CoreSet,
    ActiveLearningByLearning, BaitSampling, BALDDropout)
from query_strategies.neural_acquisition import NeuralAcquisitionStrategy
from query_strategies.conditional_improvement import ConditionalImprovementStrategy
from query_strategies.decal_no_classifier import DecalNoClassifierStrategy
from query_strategies.prior_advantage import PriorAdvantageStrategy
from query_strategies.lookahead_prior import LookaheadPriorStrategy


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--alg', help='acquisition algorithm', default='rand',
                        choices=['rand', 'entropy', 'coreset', 'badge', 'bald',
                                 'conf', 'marg', 'bait', 'baseline', 'albl', 'acquisition',
                                 'decal', 'decal-no-classifier', 'decal-advantage',
                                 'lookahead-prior'])
    parser.add_argument('--did', help='openML dataset index, if any', type=int, default=0)
    parser.add_argument('--lr', help='learning rate', type=float, default=1e-4)
    parser.add_argument('--model', choices=['mlp', 'resnet', 'vgg', 'lin'], default='mlp')
    parser.add_argument('--path', help='data path', type=str, default='data')
    parser.add_argument('--data', help='dataset (non-openML)', type=str, default='MNIST')
    parser.add_argument('--nQuery', help='labels opened each round (MNIST: 100, CIFAR10: 500)', type=int, default=None)
    parser.add_argument('--nStart', help='initial labels (MNIST: 100, CIFAR10: 500)', type=int, default=None)
    parser.add_argument('--nEnd', help='total label budget, including validation labels when enabled', type=int, default=None)
    parser.add_argument('--nEmb', help='number of embedding dims (mlp)', type=int, default=128)
    parser.add_argument('--rounds', help='acquisition rounds after initial training (0 uses nEnd budget)', type=int, default=0)
    parser.add_argument('--trunc', help='dataset truncation (-1 disables truncation)', type=int, default=10000)
    parser.add_argument('--aug', help='do augmentation (for cifar)', type=int, default=0)
    parser.add_argument('--dummy', help='dummy input for indexing replicates', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--max-epochs', type=int, default=None,
                        help='hard epoch limit per training round (defaults to dataset n_epoch)')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--resume', type=Path, default=None, help='trusted checkpoint.pt to resume')
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--n-drop', type=int, default=20)
    parser.add_argument('--val-per-round', type=int, default=None,
                        help='validation labels per round, included in budget (acquisition: 2, others: 0)')
    parser.add_argument('--initial-val', type=int, default=0,
                        help='initial disjoint validation labels, included in budget')
    parser.add_argument('--acq-hidden', type=int, default=32)
    parser.add_argument('--acq-lr', type=float, default=0.0003)
    parser.add_argument('--acq-temperature', type=float, default=1.0)
    parser.add_argument('--acq-baseline-decay', type=float, default=0.9)
    parser.add_argument('--acq-ppo-epochs', type=int, default=5)
    parser.add_argument('--acq-clip-eps', type=float, default=0.1)
    parser.add_argument('--acq-target-kl', type=float, default=0.01)
    parser.add_argument('--ocil-hidden', type=int, default=32)
    parser.add_argument('--ocil-lr', type=float, default=0.001)
    parser.add_argument('--ocil-epochs', type=int, default=10)
    parser.add_argument('--ocil-replay-size', type=int, default=2048)
    parser.add_argument('--ocil-minibatch', type=int, default=64)
    parser.add_argument('--ocil-warmup-rounds', type=int, default=3)
    parser.add_argument('--ocil-objective', choices=['classification', 'regression'],
                        default='classification',
                        help='acquisition learner objective (default: classification)')
    parser.add_argument('--ocil-prior',
                        choices=['badge', 'entropy', 'entropy-topk', 'uniform'],
                        default=None, help='acquisition prior (default: entropy)')
    parser.add_argument('--ocil-top-k', type=int, default=None,
                        help='candidate count for the entropy-topk prior (default: 100)')
    parser.add_argument('--ocil-guidance-power', type=float, default=None,
                        help='power applied to classifier guidance (default: 1.0)')
    parser.add_argument('--ocil-virtual-lr', type=float, default=None,
                        help='virtual last-layer SGD learning rate (default: 0.01)')
    parser.add_argument('--ocil-target', choices=['median', 'sign'], default=None,
                        help='binary target rule (default: sign)')
    parser.add_argument('--ocil-floor', type=float, default=0.2)
    parser.add_argument('--ocil-exploration', type=float, default=0.1)
    parser.add_argument('--ocil-selection', choices=['badge'], default='badge')
    parser.add_argument('--ocil-use-labeled-distance', type=int, choices=[0, 1], default=1)
    parser.add_argument('--ocil-utility', choices=['full-batch-loo', 'sequential-prefix',
                                                  'single-step-validation'],
                        default=None)
    parser.add_argument('--adv-target-kl', type=float, default=0.05)
    parser.add_argument('--adv-scorer', choices=['mlp', 'ridge'], default=None)
    parser.add_argument('--adv-diversity-gamma', type=float, default=None)
    parser.add_argument('--lookahead-reference', type=int, default=256)
    parser.add_argument('--lookahead-top-k', type=int, default=0)
    parser.add_argument('--ocil-batch-context', choices=['none', 'gradient-summary'],
                        default=None)
    opts = parser.parse_args(argv)
    if opts.alg == 'decal-no-classifier' and opts.ocil_objective != 'classification':
        parser.error('DECAL w/o Classifier has no acquisition objective')
    saved_checkpoint = None
    saved_config = {}
    if opts.resume:
        saved_checkpoint = torch.load(opts.resume, map_location='cpu', weights_only=False)
        saved_config = saved_checkpoint.get('config', {})
    if opts.alg == 'decal-no-classifier':
        if opts.ocil_prior not in (None, 'entropy', 'entropy-topk'):
            parser.error(
                'DECAL w/o Classifier requires --ocil-prior entropy or entropy-topk'
            )
        if opts.ocil_guidance_power not in (None, 0, 0.0):
            parser.error('DECAL w/o Classifier requires --ocil-guidance-power 0')
        opts.ocil_prior = opts.ocil_prior or 'entropy'
        opts.ocil_guidance_power = 0.0
    else:
        opts.ocil_prior = opts.ocil_prior or saved_config.get('ocil_prior', 'entropy')
        opts.ocil_guidance_power = (
            opts.ocil_guidance_power if opts.ocil_guidance_power is not None
            else saved_config.get('ocil_guidance_power', 1.0)
        )
    opts.ocil_top_k = (
        opts.ocil_top_k if opts.ocil_top_k is not None
        else saved_config.get('ocil_top_k', 100)
    )
    saved_utility = saved_config.get('ocil_utility', 'full-batch-loo')
    if saved_utility not in ('full-batch-loo', 'sequential-prefix',
                             'single-step-validation'):
        saved_utility = 'full-batch-loo'
    opts.ocil_utility = opts.ocil_utility or saved_utility
    opts.adv_scorer = opts.adv_scorer or saved_config.get('adv_scorer', 'mlp')
    opts.adv_diversity_gamma = (
        opts.adv_diversity_gamma if opts.adv_diversity_gamma is not None
        else saved_config.get('adv_diversity_gamma', 0.0)
    )
    if opts.alg == 'decal-advantage':
        if opts.ocil_prior != 'entropy' or opts.ocil_utility not in (
                'full-batch-loo', 'single-step-validation'):
            parser.error('decal-advantage requires entropy prior and single-step utility')
        opts.ocil_objective = 'regression'
        opts.ocil_utility = 'single-step-validation'
    opts.ocil_batch_context = (opts.ocil_batch_context or
                               saved_config.get('ocil_batch_context',
                                                'gradient-summary' if opts.ocil_utility == 'sequential-prefix'
                                                else 'none'))
    opts.ocil_acquisition_version = (
        ('prior-advantage-diverse-v1' if opts.adv_diversity_gamma > 0
         else 'prior-advantage-ridge-v1' if opts.adv_scorer == 'ridge'
         else 'prior-advantage-v1') if opts.alg == 'decal-advantage'
        else 'sequential-gradient-summary-v1' if opts.ocil_utility == 'sequential-prefix'
        else 'entropy-topk-two-stage-v1' if opts.ocil_prior == 'entropy-topk'
        else 'standard-prior-v1'
    )
    opts.ocil_virtual_lr = (
        opts.ocil_virtual_lr if opts.ocil_virtual_lr is not None
        else saved_config.get('ocil_virtual_lr', 0.01)
    )
    if opts.ocil_target is None:
        opts.ocil_target = saved_config.get(
            'ocil_target',
            'median' if opts.alg not in ('decal', 'decal-no-classifier') else 'sign',
        )
    defaults = (500, 500, 5000) if opts.did == 0 and opts.data == 'CIFAR10' else (100, 100, 1000)
    if opts.alg == 'acquisition' and opts.did == 0 and opts.data == 'MNIST':
        defaults = (100, 20, 1000)
    if opts.val_per_round is None:
        opts.val_per_round = 2 if opts.alg == 'acquisition' else 0
    for key, value in zip(('nStart', 'nQuery', 'nEnd'), defaults):
        if getattr(opts, key) is None:
            setattr(opts, key, value)
    if opts.nStart < 1 or opts.nQuery < 1 or opts.nEnd < opts.nStart + opts.initial_val:
        parser.error('Require nStart >= 1, nQuery >= 1 and nEnd >= nStart + initial_val')
    if opts.rounds < 0 or opts.workers < 0 or (opts.max_epochs is not None and opts.max_epochs < 1):
        parser.error('rounds/workers must be nonnegative and max-epochs positive')
    if opts.initial_val < 0 or opts.val_per_round < 0 or opts.val_per_round >= opts.nQuery:
        parser.error('val-per-round must be nonnegative and less than nQuery')
    if opts.trunc != -1 and opts.trunc < 1:
        parser.error('trunc must be -1 or positive')
    if opts.did < 0 or opts.nEmb < 1 or opts.lr <= 0 or opts.seed < 0:
        parser.error('Require did/seed >= 0, nEmb >= 1 and lr > 0')
    if not 0 <= opts.dropout < 1:
        parser.error('dropout must be in [0, 1)')
    if opts.n_drop < 2:
        parser.error('Require n-drop >= 2')
    if opts.alg == 'bald' and opts.dropout <= 0:
        parser.error('BALD requires --dropout > 0')
    if opts.alg == 'acquisition':
        if opts.val_per_round < 1 or opts.dropout <= 0:
            parser.error('acquisition requires --val-per-round > 0 and --dropout > 0')
    if opts.alg == 'decal' and opts.val_per_round != 0:
        parser.error('DECAL requires --val-per-round 0')
    if opts.alg == 'decal-no-classifier' and opts.val_per_round != 0:
        parser.error('DECAL w/o Classifier requires --val-per-round 0')
    if opts.alg == 'decal-advantage' and (opts.initial_val < 1 or opts.val_per_round != 0):
        parser.error('decal-advantage needs --initial-val > 0 and --val-per-round 0')
    if opts.alg == 'lookahead-prior' and opts.val_per_round != 0:
        parser.error('lookahead-prior needs --val-per-round 0')
    if opts.lookahead_reference < 1 or opts.lookahead_top_k < 0:
        parser.error('Invalid lookahead reference or top-k size')
    if ((opts.ocil_utility, opts.ocil_batch_context) not in
            (('full-batch-loo', 'none'), ('single-step-validation', 'none'),
             ('sequential-prefix', 'gradient-summary'))):
        parser.error('Invalid --ocil-utility/--ocil-batch-context combination')
    if (opts.alg == 'decal' and opts.ocil_utility == 'sequential-prefix'
            and (opts.ocil_objective != 'classification' or opts.ocil_target != 'sign')):
        parser.error('Sequential DECAL requires classification and sign targets')
    if (opts.acq_hidden < 1 or not math.isfinite(opts.acq_lr) or opts.acq_lr <= 0
            or not math.isfinite(opts.acq_temperature) or opts.acq_temperature <= 0
            or not 0 <= opts.acq_baseline_decay < 1
            or opts.acq_ppo_epochs < 1
            or not math.isfinite(opts.acq_clip_eps) or not 0 < opts.acq_clip_eps < 1
            or not math.isfinite(opts.acq_target_kl) or opts.acq_target_kl <= 0):
        parser.error('Invalid acquisition/PPO hyperparameters')
    if (opts.ocil_hidden < 1 or opts.ocil_epochs < 1 or opts.ocil_replay_size < 1
            or opts.ocil_minibatch < 1 or opts.ocil_warmup_rounds < 0
            or opts.ocil_top_k < 1
            or not math.isfinite(opts.ocil_lr) or opts.ocil_lr <= 0
            or not math.isfinite(opts.ocil_floor) or not 0 <= opts.ocil_floor <= 1
            or not math.isfinite(opts.ocil_exploration)
            or not 0 <= opts.ocil_exploration <= 1
            or not math.isfinite(opts.ocil_guidance_power)
            or opts.ocil_guidance_power < 0
            or not math.isfinite(opts.ocil_virtual_lr)
            or opts.ocil_virtual_lr <= 0
            or not math.isfinite(opts.adv_target_kl) or opts.adv_target_kl < 0
            or not math.isfinite(opts.adv_diversity_gamma)
            or opts.adv_diversity_gamma < 0):
        parser.error('Invalid DECAL hyperparameters')
    if (opts.alg in ('decal', 'decal-no-classifier')
            and opts.ocil_prior == 'entropy-topk'
            and opts.ocil_top_k < math.floor((1.0 - opts.ocil_exploration) * opts.nQuery)):
        parser.error('--ocil-top-k must cover the entropy-topk exploitation quota')
    if opts.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu or auto')
    seed_everything(opts.seed)
    print(opts, flush=True)

    # parameters
    NUM_INIT_LB = opts.nStart
    NUM_QUERY = opts.nQuery
    DATA_NAME = opts.data

    # regularization settings for bait
    opts.lamb = 1
    if 'CIFAR' in opts.data: opts.lamb = 1e-2

    # non-openml data defaults
    args_pool = {'MNIST':
                    {'n_epoch': 10, 'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
                     'loader_tr_args':{'batch_size': 64, 'num_workers': 1},
                     'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                     'optimizer_args':{'lr': 0.01, 'momentum': 0.5}},
                'FashionMNIST':
                    {'n_epoch': 10, 'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]),
                     'loader_tr_args':{'batch_size': 64, 'num_workers': 1},
                     'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                     'optimizer_args':{'lr': 0.01, 'momentum': 0.5}},
                'SVHN':
                    {'n_epoch': 20, 'transform': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))]),
                     'loader_tr_args':{'batch_size': 64, 'num_workers': 1},
                     'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                     'optimizer_args':{'lr': 0.01, 'momentum': 0.5}},
                'CIFAR10':
                    {'n_epoch': 3, 'transform': transforms.Compose([
                         transforms.RandomCrop(32, padding=4),
                         transforms.RandomHorizontalFlip(),
                         transforms.ToTensor(),
                         transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
                     ]),
                     'loader_tr_args':{'batch_size': 128, 'num_workers': 1},
                     'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                     'optimizer_args':{'lr': 0.05, 'momentum': 0.3},
                     'transformTest': transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])}
                    }
    opts.nClasses = 10
    if opts.aug == 0:
        args_pool['CIFAR10']['transform'] =  args_pool['CIFAR10']['transformTest'] # remove data augmentation
    args_pool['MNIST']['transformTest'] = args_pool['MNIST']['transform']
    args_pool['FashionMNIST']['transformTest'] = args_pool['FashionMNIST']['transform']
    args_pool['SVHN']['transformTest'] = args_pool['SVHN']['transform']

    if opts.did == 0:
        if DATA_NAME not in args_pool:
            parser.error('Unknown dataset: ' + DATA_NAME)
        args = args_pool[DATA_NAME]
    if not os.path.exists(opts.path):
        os.makedirs(opts.path)

    pool_original_indices = None
    # load openml dataset if did is supplied
    if opts.did > 0:
        data = pickle.load(open('oml/data_' + str(opts.did) + '.pk', 'rb'))['data']
        X = np.asarray(data[0])
        y = np.asarray(data[1])
        y = LabelEncoder().fit(y).transform(y)
        opts.nClasses = int(max(y) + 1)
        nSamps, opts.dim = np.shape(X)
        testSplit = .1
        original_order = np.random.permutation(nSamps)
        X = X[original_order]
        y = y[original_order]


        split =int((1. - testSplit) * nSamps)
        while True:
            train_subset = np.random.permutation(split)
            if len(train_subset) > 50000: train_subset = train_subset[:50000]
            X_tr = X[:split]
            X_tr = X_tr[train_subset]
            X_tr = torch.Tensor(X_tr)
            pool_original_indices = original_order[:split][train_subset]

            y_tr = y[:split]
            y_tr = y_tr[train_subset]
            Y_tr = torch.Tensor(y_tr).long()

            X_te = torch.Tensor(X[split:])
            Y_te = torch.Tensor(y[split:]).long()

            if len(np.unique(Y_tr)) == opts.nClasses: break


        args = {'transform':transforms.Compose([transforms.ToTensor()]),
                'n_epoch':10,
                'loader_tr_args':{'batch_size': 128, 'num_workers': 1},
                'loader_te_args':{'batch_size': 1000, 'num_workers': 1},
                'optimizer_args':{'lr': 0.01, 'momentum': 0},
                'transformTest':transforms.Compose([transforms.ToTensor()])}
        handler = get_handler('other')

    # load non-openml dataset
    else:
        X_tr, Y_tr, X_te, Y_te = get_dataset(DATA_NAME, opts.path)
        opts.dim = np.shape(X_tr)[1:]
        handler = get_handler(opts.data)


    if pool_original_indices is None:
        pool_original_indices = np.arange(len(X_tr), dtype=np.int64)
    if opts.trunc != -1:
       inds = np.random.permutation(len(X_tr))[:opts.trunc]
       pool_original_indices = pool_original_indices[inds]
       X_tr = X_tr[inds]
       Y_tr = Y_tr[inds]
    args['lr'] = opts.lr
    args['modelType'] = opts.model
    args['lamb'] = opts.lamb
    args['device'] = opts.device
    args['n_classes'] = opts.nClasses
    args['n_drop'] = opts.n_drop
    args['ocil_target'] = opts.ocil_target
    args['ocil_warmup_rounds'] = opts.ocil_warmup_rounds
    args['ocil_use_labeled_distance'] = opts.ocil_use_labeled_distance
    args['ocil_floor'] = opts.ocil_floor
    args['ocil_exploration'] = opts.ocil_exploration
    args['ocil_epochs'] = opts.ocil_epochs
    args['ocil_minibatch'] = opts.ocil_minibatch
    args['ocil_lr'] = opts.ocil_lr
    args['ocil_hidden'] = opts.ocil_hidden
    args['ocil_replay_size'] = opts.ocil_replay_size
    args['ocil_prior'] = opts.ocil_prior
    args['ocil_objective'] = opts.ocil_objective
    args['ocil_top_k'] = opts.ocil_top_k
    args['ocil_utility'] = opts.ocil_utility
    args['ocil_batch_context'] = opts.ocil_batch_context
    args['ocil_guidance_power'] = opts.ocil_guidance_power
    args['ocil_virtual_lr'] = opts.ocil_virtual_lr
    args['adv_target_kl'] = opts.adv_target_kl
    args['adv_scorer'] = opts.adv_scorer
    args['adv_diversity_gamma'] = opts.adv_diversity_gamma
    args['lookahead_reference'] = opts.lookahead_reference
    args['lookahead_top_k'] = opts.lookahead_top_k
    if opts.max_epochs is not None:
        args['max_epochs'] = opts.max_epochs
    args['loader_tr_args']['num_workers'] = opts.workers
    args['loader_te_args']['num_workers'] = opts.workers
    if opts.model in ('resnet', 'vgg') and (opts.did > 0 or opts.data not in ('CIFAR10', 'SVHN')):
        parser.error('ResNet/VGG require 3-channel 32x32 inputs (CIFAR10 or SVHN)')

    # start experiment
    n_pool = len(Y_tr)
    n_test = len(Y_te)
    if opts.nStart > n_pool:
        parser.error('nStart exceeds pool size')
    budget = min(opts.nEnd, n_pool)
    args['nEnd'] = budget
    NUM_ROUND = math.ceil((budget - NUM_INIT_LB - opts.initial_val) / NUM_QUERY)
    if opts.rounds:
        NUM_ROUND = min(NUM_ROUND, opts.rounds)
    pool_state = None
    if opts.val_per_round or opts.initial_val:
        pool_state = PoolState(
            n_pool, opts.seed, opts.nStart, original_indices=pool_original_indices
        )
        if opts.initial_val > pool_state.validation_remaining:
            parser.error('--initial-val exceeds validation partition')
        pool_state.reveal_next_validation(opts.initial_val)
        if opts.nStart > len(pool_state.train_positions):
            parser.error('nStart exceeds the training candidate pool')
        print('number of train candidates: {}'.format(len(pool_state.train_positions)), flush=True)
        print('number of validation candidates: {}'.format(len(pool_state.validation_positions)), flush=True)
        X_pool = X_tr[pool_state.train_positions]
        Y_pool = torch.as_tensor(Y_tr)[pool_state.train_positions]
        idxs_lb = pool_state.train_mask
        if opts.alg == 'decal-advantage':
            positions = pool_state.positions_for_original(
                pool_state.validation_original_indices)
            validation_x = X_tr[positions]
            args['adv_validation_x'] = (validation_x.numpy()
                                        if isinstance(validation_x, torch.Tensor)
                                        else validation_x)
            args['adv_validation_y'] = torch.as_tensor(Y_tr)[positions]
    else:
        X_pool, Y_pool = X_tr, Y_tr
        idxs_lb = np.zeros(n_pool, dtype=bool)
        idxs_tmp = np.arange(n_pool)
        np.random.default_rng(opts.seed).shuffle(idxs_tmp)
        idxs_lb[idxs_tmp[:NUM_INIT_LB]] = True
    print('number of labeled train pool: {}'.format(int(idxs_lb.sum())), flush=True)
    print('number of unlabeled train pool: {}'.format(len(idxs_lb) - int(idxs_lb.sum())), flush=True)
    print('number of testing pool: {}'.format(n_test), flush=True)

    # load specified network
    if opts.model == 'mlp':
        net = MLP(opts.dim, emb_size=opts.nEmb, num_classes=opts.nClasses, dropout=opts.dropout)
    elif opts.model == 'resnet':
        net = resnet.ResNet(resnet.BasicBlock, [2, 2, 2, 2], num_classes=opts.nClasses, dropout=opts.dropout)
    elif opts.model == 'vgg':
        net = vgg.VGG('VGG16', num_classes=opts.nClasses, dropout=opts.dropout)
    elif opts.model == 'lin':
        dim = np.prod(list(X_tr.shape[1:]))
        net = LinearModel(dim, num_classes=opts.nClasses, dropout=opts.dropout)
    else:
        print('choose a valid model - mlp, resnet, or vgg', flush=True)
        raise ValueError

    if opts.did > 0 and opts.model != 'mlp':
        print('openML datasets only work with mlp', flush=True)
        raise ValueError

    if type(X_pool[0]) is not np.ndarray:
        X_pool = X_pool.numpy()
    if type(X_tr[0]) is not np.ndarray:
        X_tr = X_tr.numpy()

    # set up the specified sampler
    if opts.alg == 'rand': # random sampling
        strategy = RandomSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'bald':
        strategy = BALDDropout(X_pool, Y_pool, idxs_lb, net, handler, args, n_drop=opts.n_drop)
    elif opts.alg == 'bait': # bait sampling
        strategy = BaitSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'conf': # confidence-based sampling
        strategy = LeastConfidence(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'marg': # margin-based sampling
        strategy = MarginSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'badge': # batch active learning by diverse gradient embeddings
        strategy = BadgeSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'coreset': # coreset sampling
        strategy = CoreSet(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'entropy': # entropy-based sampling
        strategy = EntropySampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'baseline': # badge but with k-DPP sampling instead of k-means++
        strategy = BaselineSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'albl': # active learning by learning
        albl_list = [LeastConfidence(X_pool, Y_pool, idxs_lb, net, handler, args),
            CoreSet(X_pool, Y_pool, idxs_lb, net, handler, args)]
        strategy = ActiveLearningByLearning(X_pool, Y_pool, idxs_lb, net, handler, args, strategy_list=albl_list, delta=0.1)
    elif opts.alg == 'acquisition':
        strategy = NeuralAcquisitionStrategy(X_pool, Y_pool, idxs_lb, net, handler, args)
    elif opts.alg == 'decal':
        with acquisition_rng(opts.seed, 0x0C11):
            strategy = ConditionalImprovementStrategy(
                X_pool, Y_pool, idxs_lb, net, handler, args
            )
    elif opts.alg == 'decal-advantage':
        with acquisition_rng(opts.seed, 0x0C11):
            strategy = PriorAdvantageStrategy(
                X_pool, Y_pool, idxs_lb, net, handler, args
            )
    elif opts.alg == 'lookahead-prior':
        strategy = LookaheadPriorStrategy(
            X_pool, Y_pool, idxs_lb, net, handler, args
        )
    elif opts.alg == 'decal-no-classifier':
        with acquisition_rng(opts.seed, 0x0C11):
            strategy = DecalNoClassifierStrategy(
                X_pool, Y_pool, idxs_lb, net, handler, args
            )
    else:
        print('choose a valid acquisition function', flush=True)
        raise ValueError

    # print info
    if opts.did > 0: DATA_NAME='OML' + str(opts.did)
    print(DATA_NAME, flush=True)
    print(type(strategy).__name__, flush=True)

    if type(X_te) == torch.Tensor: X_te = X_te.numpy()

    # Checkpoints contain completed rounds only, without feature caches or graphs.
    opts.rng_protocol = 'isolated-acquisition-v1'
    if opts.alg == 'acquisition':
        opts.acquisition_version = AcquisitionPolicy.VERSION
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(opts).items()}
    output = opts.output or (opts.resume.parent if opts.resume else
        Path('results') / f'{DATA_NAME}_{opts.model}_{opts.alg}_seed{opts.seed}')
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = data_fingerprint(X_tr, Y_tr, X_te, Y_te)
    history = []
    selections = ([np.flatnonzero(idxs_lb).tolist()] if pool_state is None else
                  [pool_state.initial_train_original_indices.tolist()])
    start_round = 0
    latest_val_ce = None
    policy = None
    acquisition_history = None
    improvement_state = strategy if opts.alg in ('decal', 'decal-advantage') else None
    strategy_state = (strategy if opts.alg in ('decal-no-classifier', 'lookahead-prior')
                      else None)
    if opts.alg == 'acquisition':
        with acquisition_rng(opts.seed, 0xAC01):
            policy = AcquisitionPolicy(strategy.point_feature_dim, strategy.device,
                                       hidden=opts.acq_hidden, learning_rate=opts.acq_lr,
                                       temperature=opts.acq_temperature,
                                       baseline_decay=opts.acq_baseline_decay,
                                       ppo_epochs=opts.acq_ppo_epochs,
                                       clip_eps=opts.acq_clip_eps,
                                       target_kl=opts.acq_target_kl)
        acquisition_history = []
    elif opts.alg in ('decal', 'decal-advantage'):
        acquisition_history = []
    elif opts.alg in ('decal-no-classifier', 'lookahead-prior'):
        acquisition_history = []
    if opts.resume:
        saved = saved_checkpoint
        validate_resume(saved, config, fingerprint)
        if pool_state is not None:
            if saved.get('pool_state') is None:
                raise ValueError('Resume checkpoint is missing pool state')
            pool_state.load_state_dict(saved['pool_state'])
            if not np.array_equal(saved['labeled'], pool_state.train_mask):
                raise ValueError('Checkpoint training mask differs from pool state')
        idxs_lb = saved['labeled'] if pool_state is None else pool_state.train_mask
        strategy.update(idxs_lb)
        strategy.clf = deepcopy(net).to(strategy.device)
        strategy.clf.load_state_dict(saved['model'])
        history, selections = saved['history'], saved['selections']
        start_round = history[-1]['round'] + 1
        labels_total = pool_state.labels_total if pool_state is not None else int(idxs_lb.sum())
        if budget < labels_total or NUM_ROUND < history[-1]['round']:
            parser.error('Resume budget/round limit is below the completed experiment')
        if policy is not None:
            if saved.get('acquisition') is None:
                raise ValueError('Resume checkpoint is missing acquisition policy state')
            policy.load_state_dict(saved['acquisition'])
            acquisition_history = saved.get('acquisition_history') or []
        if improvement_state is not None:
            if saved.get('improvement_state') is None:
                raise ValueError('Resume checkpoint is missing DECAL state')
            improvement_state.load_state_dict(saved['improvement_state'])
            acquisition_history = saved.get('acquisition_history') or []
        if strategy_state is not None:
            if saved.get('strategy_state') is None:
                raise ValueError('Resume checkpoint is missing DECAL w/o Classifier state')
            strategy_state.load_state_dict(saved['strategy_state'])
            acquisition_history = saved.get('acquisition_history') or []
        latest_val_ce = history[-1].get('val_ce_after')
        restore_rng(saved['rng'])
        save_round(output, strategy, config, fingerprint, history, selections,
                   pool_state, policy, acquisition_history,
                   improvement_state=improvement_state,
                   strategy_state=strategy_state)
    elif (output / 'checkpoint.pt').exists():
        parser.error('Output already has a checkpoint: use --resume or a new --output')
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    np.savez(output / 'initial_pool.npz', initial_indices=np.asarray(selections[0]),
             fingerprint=fingerprint, seed=opts.seed)

    def sync_device():
        if strategy.device.type == 'cuda':
            torch.cuda.synchronize(strategy.device)

    def validation_cross_entropy(original_indices):
        if len(original_indices) == 0:
            return None
        positions = pool_state.positions_for_original(original_indices)
        targets = torch.as_tensor(Y_tr)[positions].long()
        dummy_targets = torch.zeros(len(positions), dtype=torch.long)
        logits = strategy.predict_prob(X_tr[positions], dummy_targets, exp=False)
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite validation cross-entropy')
        return float(loss.detach().cpu())

    for rd in range(start_round, NUM_ROUND + 1):
        acquisition_seconds = feature_seconds = sampling_seconds = policy_update_seconds = 0.0
        diversity_metrics = batch_diversity_metrics(torch.empty(0, 1))
        improvement_update_seconds = 0.0
        val_ce_before = val_ce_after = reward = None
        snapshot = trajectory = update_metrics = None
        acquisition_details = None
        selected_original_indices = np.empty(0, dtype=np.int64)
        if rd > 0:
            sync_device()
            started = time.perf_counter()
            if pool_state is None:
                n = min(NUM_QUERY, budget - int(idxs_lb.sum()), int((~idxs_lb).sum()))
                if n <= 0:
                    break
                with acquisition_rng(opts.seed, rd):
                    q_idxs = validate_query(strategy.query(n), n, idxs_lb)
                idxs_lb[q_idxs] = True
                selected_original_indices = q_idxs.copy()
                if improvement_state is not None:
                    update_started = time.perf_counter()
                    with acquisition_rng(opts.seed, rd * 16 + 11):
                        acquisition_details = strategy.observe(
                            q_idxs, torch.as_tensor(Y_pool)[q_idxs], round_index=rd
                        )
                    improvement_update_seconds = time.perf_counter() - update_started
                elif strategy_state is not None:
                    acquisition_details = strategy.last_query_details
                selections.append(q_idxs.tolist())
                strategy.update(idxs_lb)
            else:
                round_total = min(NUM_QUERY, budget - pool_state.labels_total,
                                  pool_state.train_remaining + pool_state.validation_remaining)
                if round_total <= 0:
                    break
                train_quota = NUM_QUERY - opts.val_per_round
                n_train = min(train_quota, round_total, pool_state.train_remaining)
                n_val = min(opts.val_per_round, round_total - n_train, pool_state.validation_remaining)
                remainder = round_total - n_train - n_val
                extra_train = min(remainder, pool_state.train_remaining - n_train)
                n_train += extra_train
                remainder -= extra_train
                n_val += min(remainder, pool_state.validation_remaining - n_val)
                if n_train:
                    with acquisition_rng(opts.seed, rd):
                        if policy is not None:
                            feature_started = time.perf_counter()
                            snapshot = strategy.build_detached_features(
                                budget, pool_state.labels_train, pool_state.labels_val, latest_val_ce)
                            sync_device()
                            feature_seconds = time.perf_counter() - feature_started
                            sampling_started = time.perf_counter()
                            trajectory = policy.sample(snapshot, n_train)
                            sync_device()
                            sampling_seconds = time.perf_counter() - sampling_started
                            q_idxs = validate_query(trajectory.indices, n_train, idxs_lb)
                        else:
                            q_idxs = validate_query(strategy.query(n_train), n_train, idxs_lb)
                else:
                    q_idxs = np.empty(0, dtype=np.int64)
                # Same cumulative validation V is used before and after training.
                pool_state.reveal_next_validation(n_val)
                val_ce_before = validation_cross_entropy(pool_state.validation_original_indices)
                selected_original_indices = pool_state.reveal_training(q_idxs)
                idxs_lb = pool_state.train_mask
                selections.append(selected_original_indices.tolist())
                if improvement_state is not None and len(q_idxs):
                    update_started = time.perf_counter()
                    with acquisition_rng(opts.seed, rd * 16 + 11):
                        acquisition_details = strategy.observe(
                            q_idxs, torch.as_tensor(Y_pool)[q_idxs], round_index=rd
                        )
                    improvement_update_seconds = time.perf_counter() - update_started
                elif opts.alg == 'lookahead-prior' and n_train:
                    acquisition_details = strategy.last_query_details
                strategy.update(idxs_lb)
            sync_device()
            acquisition_seconds = time.perf_counter() - started

            # Diagnose within-batch redundancy using the pre-training classifier.
            # Dummy targets keep unlabeled pool labels out of acquisition diagnostics.
            if len(q_idxs) > 1:
                sync_device()
                with acquisition_rng(opts.seed, rd * 16 + 12):
                    selected_embeddings = strategy.get_embedding(
                        X_pool[q_idxs], torch.zeros(len(q_idxs), dtype=torch.long)
                    )
                    diversity_metrics = batch_diversity_metrics(selected_embeddings)
                sync_device()

        sync_device()
        started = time.perf_counter()
        strategy.train(reset=True, verbose=False)
        sync_device()
        train_seconds = time.perf_counter() - started
        if pool_state is not None and rd > 0:
            val_ce_after = validation_cross_entropy(pool_state.validation_original_indices)
            if val_ce_before is not None and val_ce_after is not None:
                reward = val_ce_before - val_ce_after
                if not math.isfinite(reward):
                    raise FloatingPointError('Non-finite validation reward')
                latest_val_ce = val_ce_after
                if policy is not None and trajectory is not None:
                    sync_device()
                    update_started = time.perf_counter()
                    with acquisition_rng(opts.seed, rd * 16 + 11):
                        update_metrics = policy.update(snapshot, trajectory, reward)
                    sync_device()
                    policy_update_seconds = time.perf_counter() - update_started
        started = time.perf_counter()
        predictions = strategy.predict(X_te, Y_te)
        sync_device()
        evaluate_seconds = time.perf_counter() - started
        accuracy = (Y_te == predictions).float().mean().item()
        labels_train = pool_state.labels_train if pool_state is not None else int(idxs_lb.sum())
        labels_val = pool_state.labels_val if pool_state is not None else 0
        labels_total = labels_train + labels_val
        history.append(dict(round=rd, labeled=labels_train, labels_train=labels_train,
                            labels_val=labels_val, labels_total=labels_total, accuracy=accuracy,
                            acquisition_seconds=acquisition_seconds, train_seconds=train_seconds,
                            evaluate_seconds=evaluate_seconds, epochs=strategy.epochs_trained,
                            seed=opts.seed, alg=opts.alg, val_ce_before=val_ce_before,
                            val_ce_after=val_ce_after, reward=reward, feature_seconds=feature_seconds,
                            sampling_seconds=sampling_seconds, policy_update_seconds=policy_update_seconds,
                            **diversity_metrics))
        if update_metrics is not None:
            for key in ('ppo_epochs_completed', 'ppo_loss', 'ratio_mean', 'ratio_min',
                        'ratio_max', 'clip_fraction', 'conditional_kl',
                        'policy_entropy_normalized', 'gradient_norm', 'advantage'):
                history[-1][key] = update_metrics[key]
        if acquisition_details is not None:
            if improvement_state is not None:
                history[-1]['improvement_update_seconds'] = improvement_update_seconds
            for key in (
                    'candidate_pool_size', 'exploitation_count', 'exploration_count',
                    'selected_entropy_mean', 'utility_mean', 'utility_std',
                    'raw_utility_mean', 'raw_utility_std',
                    'exploitation_utility_mean', 'exploration_utility_mean',
                    'positive_utility_fraction', 'pre_update_auroc',
                    'classifier_score_mean', 'classifier_score_std',
                    'guidance_score_mean', 'guidance_score_std',
                    'predicted_utility_mean', 'predicted_utility_std',
                    'pre_update_spearman', 'pre_update_pearson',
                    'pre_update_mae', 'pre_update_mse',
                    'regression_training_loss', 'regression_update_skipped',
                    'regression_skipped_update_fraction', 'contribution_seconds',
                    'scoring_seconds', 'position_pre_update_auroc_mean',
                    'prior_kl', 'prior_tv', 'tilt_scale'):
                history[-1][f'ocil_{key}'] = acquisition_details.get(key)
        if policy is not None and rd > 0:
            metrics = dict(reward=reward, baseline_before=policy.baseline, baseline_after=policy.baseline,
                           advantage=None, trajectory_log_probability=(float(trajectory.log_probs.sum())
                               if trajectory is not None else None), policy_loss=None, gradient_norm=None)
            if update_metrics is not None:
                metrics.update(update_metrics)
            acquisition_history.append(dict(round=rd, selected_indices=selected_original_indices.tolist(),
                                            **metrics, feature_seconds=feature_seconds,
                                            sampling_seconds=sampling_seconds,
                                            policy_update_seconds=policy_update_seconds,
                                            **diversity_metrics))
        if acquisition_details is not None:
            entry = dict(acquisition_details)
            entry.update(diversity_metrics)
            if improvement_state is not None:
                entry['improvement_update_seconds'] = improvement_update_seconds
            acquisition_history.append(entry)
        # Release snapshots/graphs; checkpoints contain no pool feature tensors.
        snapshot = trajectory = None
        save_round(output, strategy, config, fingerprint, history, selections,
                   pool_state, policy, acquisition_history,
                   improvement_state=improvement_state,
                   strategy_state=strategy_state)
        print(f'{labels_total}\ttrain={labels_train} val={labels_val}'
              f'\ttesting accuracy {accuracy:.6f}', flush=True)
        gc.collect()
    print(f'Results: {output / "metrics.csv"}', flush=True)


if __name__ == '__main__':
    main()
