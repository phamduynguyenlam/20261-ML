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
from torch import nn
import torch.nn.functional as F
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder

from dataset import get_dataset, get_handler
import resnet
import vgg
from experiment import (seed_everything, validate_query, data_fingerprint,
                        restore_rng, save_round, validate_resume)
from query_strategies import (RandomSampling, BadgeSampling, BaselineSampling,
    LeastConfidence, MarginSampling, EntropySampling, CoreSet,
    ActiveLearningByLearning, BaitSampling, BALDDropout)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--alg', help='acquisition algorithm', default='rand',
                        choices=['rand', 'entropy', 'coreset', 'badge', 'bald',
                                 'conf', 'marg', 'bait', 'baseline', 'albl'])
    parser.add_argument('--did', help='openML dataset index, if any', type=int, default=0)
    parser.add_argument('--lr', help='learning rate', type=float, default=1e-4)
    parser.add_argument('--model', choices=['mlp', 'resnet', 'vgg', 'lin'], default='mlp')
    parser.add_argument('--path', help='data path', type=str, default='data')
    parser.add_argument('--data', help='dataset (non-openML)', type=str, default='MNIST')
    parser.add_argument('--nQuery', help='query batch size (MNIST: 100, CIFAR10: 500)', type=int, default=None)
    parser.add_argument('--nStart', help='initial labels (MNIST: 100, CIFAR10: 500)', type=int, default=None)
    parser.add_argument('--nEnd', help='total label budget (MNIST: 1000, CIFAR10: 5000)', type=int, default=None)
    parser.add_argument('--nEmb', help='number of embedding dims (mlp)', type=int, default=128)
    parser.add_argument('--rounds', help='acquisition rounds after initial training (0 uses nEnd budget)', type=int, default=0)
    parser.add_argument('--trunc', help='dataset truncation (-1 is no truncation)', type=int, default=-1)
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
    parser.add_argument('--n-drop', type=int, default=10)
    opts = parser.parse_args(argv)
    defaults = (500, 500, 5000) if opts.did == 0 and opts.data == 'CIFAR10' else (100, 100, 1000)
    for key, value in zip(('nStart', 'nQuery', 'nEnd'), defaults):
        if getattr(opts, key) is None:
            setattr(opts, key, value)
    if opts.nStart < 1 or opts.nQuery < 1 or opts.nEnd < opts.nStart:
        parser.error('Require nStart >= 1, nQuery >= 1 and nEnd >= nStart')
    if opts.rounds < 0 or opts.workers < 0 or (opts.max_epochs is not None and opts.max_epochs < 1):
        parser.error('rounds/workers must be nonnegative and max-epochs positive')
    if opts.trunc != -1 and opts.trunc < 1:
        parser.error('trunc must be -1 or positive')
    if opts.did < 0 or opts.nEmb < 1 or opts.lr <= 0 or opts.seed < 0:
        parser.error('Require did/seed >= 0, nEmb >= 1 and lr > 0')
    if not 0 <= opts.dropout < 1:
        parser.error('dropout must be in [0, 1)')
    if opts.alg == 'bald' and (opts.dropout <= 0 or opts.n_drop < 2):
        parser.error('BALD requires --dropout > 0 and --n-drop >= 2')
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


    # load openml dataset if did is supplied
    if opts.did > 0:
        data = pickle.load(open('oml/data_' + str(opts.did) + '.pk', 'rb'))['data']
        X = np.asarray(data[0])
        y = np.asarray(data[1])
        y = LabelEncoder().fit(y).transform(y)
        opts.nClasses = int(max(y) + 1)
        nSamps, opts.dim = np.shape(X)
        testSplit = .1
        inds = np.random.permutation(nSamps)
        X = X[inds]
        y = y[inds]


        split =int((1. - testSplit) * nSamps)
        while True:
            inds = np.random.permutation(split)
            if len(inds) > 50000: inds = inds[:50000]
            X_tr = X[:split]
            X_tr = X_tr[inds]
            X_tr = torch.Tensor(X_tr)

            y_tr = y[:split]
            y_tr = y_tr[inds]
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


    if opts.trunc != -1:
       inds = np.random.permutation(len(X_tr))[:opts.trunc]
       X_tr = X_tr[inds]
       Y_tr = Y_tr[inds]
    args['lr'] = opts.lr
    args['modelType'] = opts.model
    args['lamb'] = opts.lamb
    args['device'] = opts.device
    args['n_classes'] = opts.nClasses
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
    NUM_ROUND = math.ceil((budget - NUM_INIT_LB) / NUM_QUERY)
    if opts.rounds:
        NUM_ROUND = min(NUM_ROUND, opts.rounds)
    print('number of labeled pool: {}'.format(NUM_INIT_LB), flush=True)
    print('number of unlabeled pool: {}'.format(n_pool - NUM_INIT_LB), flush=True)
    print('number of testing pool: {}'.format(n_test), flush=True)

    # generate initial labeled pool
    idxs_lb = np.zeros(n_pool, dtype=bool)
    idxs_tmp = np.arange(n_pool)
    np.random.default_rng(opts.seed).shuffle(idxs_tmp)
    idxs_lb[idxs_tmp[:NUM_INIT_LB]] = True

    # linear model class
    class linMod(nn.Module):
        def __init__(self, dim=28):
            super(linMod, self).__init__()
            self.dim = dim
            self.lm = nn.Linear(dim, opts.nClasses)
            self.dropout = nn.Dropout(opts.dropout)
        def forward(self, x):
            x = x.view(-1, self.dim)
            out = self.lm(self.dropout(x))
            return out, x
        def get_embedding_dim(self):
            return self.dim

    # mlp model class
    class mlpMod(nn.Module):
        def __init__(self, dim, embSize=128, useNonLin=True):
            super(mlpMod, self).__init__()
            self.embSize = embSize
            self.dim = int(np.prod(dim))
            self.lm1 = nn.Linear(self.dim, embSize)
            self.linear = nn.Linear(embSize, opts.nClasses, bias=False)
            self.useNonLin = useNonLin
            self.dropout = nn.Dropout(opts.dropout)
        def forward(self, x):
            x = x.view(-1, self.dim)
            if self.useNonLin: emb = F.relu(self.lm1(x))
            else: emb = self.lm1(x)
            out = self.linear(self.dropout(emb))
            return out, emb
        def get_embedding_dim(self):
            return self.embSize

    # load specified network
    if opts.model == 'mlp':
        net = mlpMod(opts.dim, embSize=opts.nEmb)
    elif opts.model == 'resnet':
        net = resnet.ResNet(resnet.BasicBlock, [2, 2, 2, 2], num_classes=opts.nClasses, dropout=opts.dropout)
    elif opts.model == 'vgg':
        net = vgg.VGG('VGG16', num_classes=opts.nClasses, dropout=opts.dropout)
    elif opts.model == 'lin':
        dim = np.prod(list(X_tr.shape[1:]))
        net = linMod(dim=dim)
    else:
        print('choose a valid model - mlp, resnet, or vgg', flush=True)
        raise ValueError

    if opts.did > 0 and opts.model != 'mlp':
        print('openML datasets only work with mlp', flush=True)
        raise ValueError

    if type(X_tr[0]) is not np.ndarray:
        X_tr = X_tr.numpy()

    # set up the specified sampler
    if opts.alg == 'rand': # random sampling
        strategy = RandomSampling(X_tr, Y_tr, idxs_lb, net, handler, args)
    elif opts.alg == 'bald':
        strategy = BALDDropout(X_tr, Y_tr, idxs_lb, net, handler, args, n_drop=opts.n_drop)
    elif opts.alg == 'bait': # bait sampling
        strategy = BaitSampling(X_tr, Y_tr, idxs_lb, net, handler, args)
    elif opts.alg == 'conf': # confidence-based sampling
        strategy = LeastConfidence(X_tr, Y_tr, idxs_lb, net, handler, args)
    elif opts.alg == 'marg': # margin-based sampling
        strategy = MarginSampling(X_tr, Y_tr, idxs_lb, net, handler, args)
    elif opts.alg == 'badge': # batch active learning by diverse gradient embeddings
        strategy = BadgeSampling(X_tr, Y_tr, idxs_lb, net, handler, args)
    elif opts.alg == 'coreset': # coreset sampling
        strategy = CoreSet(X_tr, Y_tr, idxs_lb, net, handler, args)
    elif opts.alg == 'entropy': # entropy-based sampling
        strategy = EntropySampling(X_tr, Y_tr, idxs_lb, net, handler, args)
    elif opts.alg == 'baseline': # badge but with k-DPP sampling instead of k-means++
        strategy = BaselineSampling(X_tr, Y_tr, idxs_lb, net, handler, args)
    elif opts.alg == 'albl': # active learning by learning
        albl_list = [LeastConfidence(X_tr, Y_tr, idxs_lb, net, handler, args),
            CoreSet(X_tr, Y_tr, idxs_lb, net, handler, args)]
        strategy = ActiveLearningByLearning(X_tr, Y_tr, idxs_lb, net, handler, args, strategy_list=albl_list, delta=0.1)
    else:
        print('choose a valid acquisition function', flush=True)
        raise ValueError

    # print info
    if opts.did > 0: DATA_NAME='OML' + str(opts.did)
    print(DATA_NAME, flush=True)
    print(type(strategy).__name__, flush=True)

    if type(X_te) == torch.Tensor: X_te = X_te.numpy()

    # Every checkpoint represents a completed train/evaluate round. Interruptions
    # inside a round restart that round from the preceding checkpoint.
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(opts).items()}
    output = opts.output or (opts.resume.parent if opts.resume else
        Path('results') / f'{DATA_NAME}_{opts.model}_{opts.alg}_seed{opts.seed}')
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = data_fingerprint(X_tr, Y_tr, X_te, Y_te)
    history, selections = [], [np.flatnonzero(idxs_lb).tolist()]
    start_round = 0
    if opts.resume:
        # Only load a checkpoint produced by this program from a trusted source.
        saved = torch.load(opts.resume, map_location='cpu', weights_only=False)
        validate_resume(saved, config, fingerprint)
        idxs_lb = saved['labeled']
        strategy.update(idxs_lb)
        strategy.clf = deepcopy(net).to(strategy.device)
        strategy.clf.load_state_dict(saved['model'])
        history, selections = saved['history'], saved['selections']
        start_round = history[-1]['round'] + 1
        if budget < int(idxs_lb.sum()) or NUM_ROUND < history[-1]['round']:
            parser.error('Resume budget/round limit is below the completed experiment')
        restore_rng(saved['rng'])
        save_round(output, strategy, config, fingerprint, history, selections)
    elif (output / 'checkpoint.pt').exists():
        parser.error('Output already has a checkpoint: use --resume or a new --output')
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    np.savez(output / 'initial_pool.npz', initial_indices=np.asarray(selections[0]),
             fingerprint=fingerprint, seed=opts.seed)

    def sync_device():
        if strategy.device.type == 'cuda':
            torch.cuda.synchronize(strategy.device)

    for rd in range(start_round, NUM_ROUND + 1):
        acquisition_seconds = 0.0
        if rd > 0:
            n = min(NUM_QUERY, budget - int(idxs_lb.sum()), int((~idxs_lb).sum()))
            if n <= 0:
                break
            sync_device()
            started = time.perf_counter()
            q_idxs = validate_query(strategy.query(n), n, idxs_lb)
            sync_device()
            acquisition_seconds = time.perf_counter() - started
            idxs_lb[q_idxs] = True
            selections.append(q_idxs.tolist())
            strategy.update(idxs_lb)
        sync_device()
        started = time.perf_counter()
        strategy.train(verbose=False)
        sync_device()
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predictions = strategy.predict(X_te, Y_te)
        sync_device()
        evaluate_seconds = time.perf_counter() - started
        accuracy = (Y_te == predictions).float().mean().item()
        history.append(dict(round=rd, labeled=int(idxs_lb.sum()), accuracy=accuracy,
                            acquisition_seconds=acquisition_seconds,
                            train_seconds=train_seconds, evaluate_seconds=evaluate_seconds,
                            epochs=strategy.epochs_trained, seed=opts.seed, alg=opts.alg))
        save_round(output, strategy, config, fingerprint, history, selections)
        print(f'{int(idxs_lb.sum())}\ttesting accuracy {accuracy:.6f}', flush=True)
        gc.collect()
    print(f'Results: {output / "metrics.csv"}', flush=True)


if __name__ == '__main__':
    main()
