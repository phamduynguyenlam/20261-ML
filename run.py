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

from bandit import RewardBandit
from dataset import get_dataset, get_handler
from models import MLP, LinearModel
from pool_state import PoolState
import resnet
import vgg
from experiment import (seed_everything, validate_query, data_fingerprint,
                        restore_rng, save_round, validate_resume, acquisition_rng)
from query_strategies import (RandomSampling, BadgeSampling, BaselineSampling,
    LeastConfidence, MarginSampling, EntropySampling, CoreSet,
    ActiveLearningByLearning, BaitSampling, BALDDropout, BatchBALDSampling)
from query_strategies.contextual_bandit import ContextualBanditStrategy


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--alg', help='acquisition algorithm', default='rand',
                        choices=['rand', 'entropy', 'coreset', 'badge', 'bald', 'batchbald',
                                 'conf', 'marg', 'bait', 'baseline', 'albl', 'bandit'])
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
    parser.add_argument('--n-drop', type=int, default=20)
    parser.add_argument('--joint-samples', type=int, default=1000)
    parser.add_argument('--val-per-round', type=int, default=0,
                        help='validation labels opened each round; included in nQuery/nEnd')
    parser.add_argument('--bandit-hidden', type=int, default=32)
    parser.add_argument('--bandit-lr', type=float, default=0.001)
    parser.add_argument('--bandit-epsilon', type=float, default=0.2)
    parser.add_argument('--bandit-warmup', type=int, default=5)
    parser.add_argument('--bandit-updates', type=int, default=10)
    opts = parser.parse_args(argv)
    defaults = (500, 500, 5000) if opts.did == 0 and opts.data == 'CIFAR10' else (100, 100, 1000)
    for key, value in zip(('nStart', 'nQuery', 'nEnd'), defaults):
        if getattr(opts, key) is None:
            setattr(opts, key, value)
    if opts.nStart < 1 or opts.nQuery < 1 or opts.nEnd < opts.nStart:
        parser.error('Require nStart >= 1, nQuery >= 1 and nEnd >= nStart')
    if opts.rounds < 0 or opts.workers < 0 or (opts.max_epochs is not None and opts.max_epochs < 1):
        parser.error('rounds/workers must be nonnegative and max-epochs positive')
    if opts.val_per_round < 0 or opts.val_per_round >= opts.nQuery:
        parser.error('val-per-round must be nonnegative and less than nQuery')
    if opts.trunc != -1 and opts.trunc < 1:
        parser.error('trunc must be -1 or positive')
    if opts.did < 0 or opts.nEmb < 1 or opts.lr <= 0 or opts.seed < 0:
        parser.error('Require did/seed >= 0, nEmb >= 1 and lr > 0')
    if not 0 <= opts.dropout < 1:
        parser.error('dropout must be in [0, 1)')
    if opts.n_drop < 2 or opts.joint_samples < opts.n_drop or opts.joint_samples % opts.n_drop:
        parser.error('Require n-drop >= 2, joint-samples >= n-drop and divisible by n-drop')
    if opts.alg in ('bald', 'batchbald') and opts.dropout <= 0:
        parser.error('BALD/BatchBALD require --dropout > 0')
    if opts.alg == 'bandit':
        if opts.val_per_round < 1:
            parser.error('bandit requires --val-per-round > 0')
        if opts.dropout <= 0:
            parser.error('bandit requires --dropout > 0 for BALD proposals')
        if (opts.bandit_hidden < 1 or opts.bandit_lr <= 0
                or not 0 <= opts.bandit_epsilon <= 1
                or opts.bandit_warmup < 0 or opts.bandit_updates < 1):
            parser.error('Invalid bandit hidden/lr/epsilon/warmup/update settings')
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
    args['joint_samples'] = opts.joint_samples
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
    pool_state = None
    if opts.val_per_round:
        pool_state = PoolState(
            n_pool, opts.seed, opts.nStart, original_indices=pool_original_indices
        )
        if opts.nStart > len(pool_state.train_positions):
            parser.error('nStart exceeds the training candidate pool')
        print('number of train candidates: {}'.format(len(pool_state.train_positions)), flush=True)
        print('number of validation candidates: {}'.format(len(pool_state.validation_positions)), flush=True)
        X_pool = X_tr[pool_state.train_positions]
        Y_pool = torch.as_tensor(Y_tr)[pool_state.train_positions]
        idxs_lb = pool_state.train_mask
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
    elif opts.alg == 'batchbald':
        strategy = BatchBALDSampling(X_pool, Y_pool, idxs_lb, net, handler, args)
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
    elif opts.alg == 'bandit':
        strategy = ContextualBanditStrategy(X_pool, Y_pool, idxs_lb, net, handler, args)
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
    opts.rng_protocol = 'isolated-acquisition-v1'
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(opts).items()}
    output = opts.output or (opts.resume.parent if opts.resume else
        Path('results') / f'{DATA_NAME}_{opts.model}_{opts.alg}_seed{opts.seed}')
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = data_fingerprint(X_tr, Y_tr, X_te, Y_te)
    history = []
    if pool_state is None:
        selections = [np.flatnonzero(idxs_lb).tolist()]
    else:
        selections = [pool_state.initial_train_original_indices.tolist()]
    start_round = 0
    latest_val_ce = None
    bandit = None
    bandit_history = None
    if opts.alg == 'bandit':
        with acquisition_rng(opts.seed, 0xBADA):
            bandit = RewardBandit(
                ContextualBanditStrategy.FEATURE_DIM, strategy.device,
                hidden=opts.bandit_hidden, learning_rate=opts.bandit_lr,
                epsilon=opts.bandit_epsilon, updates=opts.bandit_updates,
            )
        bandit_history = []
    if opts.resume:
        # Only load a checkpoint produced by this program from a trusted source.
        saved = torch.load(opts.resume, map_location='cpu', weights_only=False)
        validate_resume(saved, config, fingerprint)
        if pool_state is not None:
            if saved.get('pool_state') is None:
                raise ValueError('Resume checkpoint is missing pool state')
            pool_state.load_state_dict(saved['pool_state'])
            if not np.array_equal(saved['labeled'], pool_state.train_mask):
                raise ValueError('Checkpoint training mask differs from pool state')
            idxs_lb = pool_state.train_mask
        idxs_lb = saved['labeled'] if pool_state is None else pool_state.train_mask
        strategy.update(idxs_lb)
        strategy.clf = deepcopy(net).to(strategy.device)
        strategy.clf.load_state_dict(saved['model'])
        history, selections = saved['history'], saved['selections']
        for row in history:
            row.setdefault('labels_train', row['labeled'])
            row.setdefault('labels_val', 0)
            row.setdefault('labels_total', row['labeled'])
            row.setdefault('val_ce_before', None)
            row.setdefault('val_ce_after', None)
            row.setdefault('reward', None)
            row.setdefault('selected_arm', None)
            row.setdefault('predicted_reward', None)
            row.setdefault('exploration', None)
            row.setdefault('proposal_seconds', 0.0)
            row.setdefault('bandit_update_seconds', 0.0)
        start_round = history[-1]['round'] + 1
        labels_total = pool_state.labels_total if pool_state is not None else int(idxs_lb.sum())
        if budget < labels_total or NUM_ROUND < history[-1]['round']:
            parser.error('Resume budget/round limit is below the completed experiment')
        if bandit is not None:
            if saved.get('bandit') is None:
                raise ValueError('Resume checkpoint is missing bandit state')
            bandit.load_state_dict(saved['bandit'])
            bandit_history = saved.get('bandit_history') or []
        latest_val_ce = history[-1].get('val_ce_after')
        restore_rng(saved['rng'])
        save_round(output, strategy, config, fingerprint, history, selections,
                   pool_state, bandit, bandit_history)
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
        acquisition_seconds = 0.0
        proposal_seconds = 0.0
        bandit_update_seconds = 0.0
        val_ce_before = None
        val_ce_after = None
        reward = None
        selected_arm = None
        predicted_reward = None
        exploration = None
        selected_features = None
        candidate_details = None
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
                selections.append(q_idxs.tolist())
                strategy.update(idxs_lb)
            else:
                remaining_budget = budget - pool_state.labels_total
                round_total = min(
                    NUM_QUERY, remaining_budget,
                    pool_state.train_remaining + pool_state.validation_remaining,
                )
                if round_total <= 0:
                    break
                train_quota = NUM_QUERY - opts.val_per_round
                n_train = min(train_quota, round_total, pool_state.train_remaining)
                n_val = min(opts.val_per_round, round_total - n_train,
                            pool_state.validation_remaining)
                remainder = round_total - n_train - n_val
                extra_train = min(remainder, pool_state.train_remaining - n_train)
                n_train += extra_train
                remainder -= extra_train
                n_val += min(remainder, pool_state.validation_remaining - n_val)
                if opts.alg == 'bandit' and (n_train == 0 or n_val == 0):
                    break

                if n_train:
                    if opts.alg == 'bandit':
                        proposal_started = time.perf_counter()
                        candidates, candidate_features, candidate_details = strategy.propose(
                            n_train, opts.seed, rd, budget,
                            pool_state.labels_train, pool_state.labels_val, latest_val_ce,
                        )
                        proposal_seconds = time.perf_counter() - proposal_started
                        decision = bandit.select(
                            candidate_features, rd, opts.seed, opts.bandit_warmup
                        )
                        action = decision['action']
                        selected_arm = strategy.ARM_NAMES[action]
                        predicted_reward = decision['predicted_reward']
                        exploration = decision['exploration']
                        selected_features = candidate_features[action].copy()
                        q_idxs = validate_query(candidates[selected_arm], n_train, idxs_lb)
                    else:
                        with acquisition_rng(opts.seed, rd):
                            q_idxs = validate_query(strategy.query(n_train), n_train, idxs_lb)
                else:
                    q_idxs = np.empty(0, dtype=np.int64)

                pool_state.reveal_next_validation(n_val)
                val_ce_before = validation_cross_entropy(
                    pool_state.validation_original_indices
                )
                selected_original_indices = pool_state.reveal_training(q_idxs)
                idxs_lb = pool_state.train_mask
                selections.append(selected_original_indices.tolist())
                strategy.update(idxs_lb)

            sync_device()
            acquisition_seconds = time.perf_counter() - started

        sync_device()
        started = time.perf_counter()
        strategy.train(verbose=False)
        sync_device()
        train_seconds = time.perf_counter() - started

        if pool_state is not None and rd > 0:
            val_ce_after = validation_cross_entropy(pool_state.validation_original_indices)
            if val_ce_before is not None and val_ce_after is not None:
                reward = val_ce_before - val_ce_after
                if not math.isfinite(reward):
                    raise FloatingPointError('Non-finite observed validation reward')
                latest_val_ce = val_ce_after
                if bandit is not None:
                    bandit.observe(selected_features, reward)
                    bandit_update_seconds, _ = bandit.update_if_ready(
                        rd, opts.bandit_warmup, opts.seed
                    )

        started = time.perf_counter()
        predictions = strategy.predict(X_te, Y_te)
        sync_device()
        evaluate_seconds = time.perf_counter() - started
        accuracy = (Y_te == predictions).float().mean().item()
        labels_train = pool_state.labels_train if pool_state is not None else int(idxs_lb.sum())
        labels_val = pool_state.labels_val if pool_state is not None else 0
        labels_total = labels_train + labels_val
        history.append(dict(
            round=rd, labeled=labels_train, labels_train=labels_train,
            labels_val=labels_val, labels_total=labels_total, accuracy=accuracy,
            acquisition_seconds=acquisition_seconds, train_seconds=train_seconds,
            evaluate_seconds=evaluate_seconds, epochs=strategy.epochs_trained,
            seed=opts.seed, alg=opts.alg, val_ce_before=val_ce_before,
            val_ce_after=val_ce_after, reward=reward, selected_arm=selected_arm,
            predicted_reward=predicted_reward, exploration=exploration,
            proposal_seconds=proposal_seconds,
            bandit_update_seconds=bandit_update_seconds,
        ))
        if bandit is not None and rd > 0:
            bandit_history.append({
                'round': rd,
                'selected_arm': selected_arm,
                'selected_indices': selected_original_indices.tolist(),
                'predicted_reward': predicted_reward,
                'candidate_scores': {
                    name: float(score)
                    for name, score in zip(strategy.ARM_NAMES, decision['scores'])
                },
                'candidate_features': {
                    name: candidate_features[index].astype(float).tolist()
                    for index, name in enumerate(strategy.ARM_NAMES)
                },
                'candidate_feature_components': candidate_details,
                'candidate_indices': {
                    name: pool_state.train_original_indices[candidates[name]].tolist()
                    for name in strategy.ARM_NAMES
                },
                'validation_indices': pool_state.validation_original_indices.tolist(),
                'exploration': exploration,
                'warmup': decision['warmup'],
                'tie_break': decision['tie_break'],
                'val_ce_before': val_ce_before,
                'val_ce_after': val_ce_after,
                'reward': reward,
            })
        save_round(output, strategy, config, fingerprint, history, selections,
                   pool_state, bandit, bandit_history)
        print(f'{labels_total}\ttrain={labels_train} val={labels_val}'
              f'\ttesting accuracy {accuracy:.6f}', flush=True)
        gc.collect()
    print(f'Results: {output / "metrics.csv"}', flush=True)


if __name__ == '__main__':
    main()
