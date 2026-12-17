"""Offline diagnostic for two-at-once swaps in an entropy batch.

This deliberately uses labels for *offline* targets only. It is not a deployable
unlabeled-pool acquisition rule or a full active-learning accuracy benchmark.
The task backbones and checkpoints come from this repository; each counterfactual
refits a deterministic ridge head on frozen embeddings.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import MLP
from resnet import BasicBlock, ResNet


def make_model(dataset, config):
    if dataset == 'MNIST':
        return MLP((28, 28), emb_size=config.get('nEmb', 128),
                   num_classes=10, dropout=config.get('dropout', 0.0))
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=10,
                  dropout=config.get('dropout', 0.0))


def load_data(dataset, root):
    if dataset == 'MNIST':
        data = datasets.MNIST(str(root / 'MNIST'), train=True, download=False)
        transform = transforms.Compose([transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
    else:
        data = datasets.CIFAR10(str(root / 'CIFAR10'), train=True, download=False)
        transform = transforms.Compose([transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616))])
    data.transform = transform
    return data


def load_test_data(dataset, root):
    if dataset == 'MNIST':
        data = datasets.MNIST(str(root / 'MNIST'), train=False, download=False)
        data.transform = transforms.Compose([transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])
    else:
        data = datasets.CIFAR10(str(root / 'CIFAR10'), train=False, download=False)
        data.transform = transforms.Compose([transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616))])
    return data


@torch.no_grad()
def embed(model, data, indices, batch_size, device):
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, indices),
                                         batch_size=batch_size, shuffle=False)
    embeddings, probs, labels = [], [], []
    model.eval()
    for x, y in loader:
        logits, features = model(x.to(device))
        embeddings.append(features.cpu().numpy())
        probs.append(logits.softmax(-1).cpu().numpy())
        labels.append(y.numpy())
    return (np.concatenate(embeddings).astype(np.float64),
            np.concatenate(probs).astype(np.float64),
            np.concatenate(labels).astype(np.int64))


def loss_for_pair(base_gram, base_rhs, pair, x, y, xv, yv, ridge):
    xp = x[list(pair)]
    yp = np.eye(10)[y[list(pair)]]
    gram = base_gram + xp.T @ xp
    rhs = base_rhs + xp.T @ yp
    # Do not regularize the intercept (last column).
    gram.flat[::len(gram) + 1] += ridge
    gram[-1, -1] -= ridge
    weights = np.linalg.solve(gram, rhs)
    logits = xv @ weights
    logits -= logits.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(logits).sum(axis=1))
    return float(np.mean(logsumexp - logits[np.arange(len(yv)), yv]))


def pair_features(probs, emb, base, candidates):
    entropy = -(probs * np.log(np.maximum(probs, 1e-12))).sum(axis=1)
    norm = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    keep = norm[base[:-2]]
    features = []
    for i, j in itertools.combinations(candidates, 2):
        a, b = probs[[i, j]]
        ea, eb = entropy[[i, j]]
        sim = norm[i] @ norm[j]
        keep_sim = max(np.max(keep @ norm[i]), np.max(keep @ norm[j]))
        features.append(np.r_[a + b, np.abs(a - b), a * b,
                              ea + eb, abs(ea - eb), sim, keep_sim])
    return np.asarray(features)


def swap_gain_and_interaction(base_loss, single_a_loss, single_b_loss, pair_loss):
    gain = base_loss - pair_loss
    interaction = gain - (base_loss - single_a_loss) - (base_loss - single_b_loss)
    return gain, interaction


def original_labeled_indices(state, dataset_size):
    config = state['config']
    trunc = config.get('trunc', -1)
    if trunc == -1:
        order = np.arange(dataset_size)
    else:
        order = np.random.RandomState(int(config['seed'])).permutation(dataset_size)[:trunc]
    if len(order) != len(state['labeled']):
        raise ValueError('Checkpoint pool length does not match its truncation config')
    return order[np.asarray(state['labeled'], dtype=bool)]


def state_report(path, data, validation, candidate_universe, args, device):
    state = torch.load(path, map_location='cpu', weights_only=False)
    config = state['config']
    if config['data'] != args.dataset:
        raise ValueError(f'{path}: dataset mismatch')
    model = make_model(args.dataset, config)
    model.load_state_dict(state['model'])
    model.to(device)
    labeled_all = original_labeled_indices(state, len(data))
    labeled = labeled_all
    rng = np.random.default_rng(args.seed + int(config['seed']))
    if len(labeled) > args.max_labeled:
        labeled = np.sort(rng.choice(labeled, args.max_labeled, replace=False))
    available = np.setdiff1d(candidate_universe, labeled_all, assume_unique=False)
    pool = np.sort(rng.choice(available, min(args.pool, len(available)), replace=False))
    all_indices = np.r_[labeled, pool, validation]
    emb, prob, label = embed(model, data, all_indices, args.batch_size, device)
    nl, npool = len(labeled), len(pool)
    xl, yl = emb[:nl], label[:nl]
    xc, yc = emb[nl:nl + npool], label[nl:nl + npool]
    xv, yv = emb[nl + npool:], label[nl + npool:]
    pc = prob[nl:nl + npool]
    entropy = -(pc * np.log(np.maximum(pc, 1e-12))).sum(axis=1)
    rank = np.argsort(-entropy, kind='stable')
    base = rank[:args.batch]
    candidates = rank[args.batch:args.batch + args.candidates]
    if len(candidates) < 2:
        raise ValueError('Candidate pool is too small')
    # Standardize using labeled data only; then add an unpenalized intercept.
    scaler = StandardScaler().fit(xl)
    xl = scaler.transform(xl)
    xc = scaler.transform(xc)
    xv = scaler.transform(xv)
    xl = np.c_[xl, np.ones(nl)]
    xc = np.c_[xc, np.ones(npool)]
    xv = np.c_[xv, np.ones(len(xv))]
    retained = base[:-2]
    xfixed = np.r_[xl, xc[retained]]
    yfixed = np.r_[yl, yc[retained]]
    gram = xfixed.T @ xfixed
    rhs = xfixed.T @ np.eye(10)[yfixed]
    xy = xc
    loss = lambda pair: loss_for_pair(gram, rhs, pair, xy, yc, xv, yv, args.ridge)
    a, b = map(int, base[-2:])
    base_loss = loss((a, b))
    single_a = {int(i): base_loss - loss((int(i), b)) for i in candidates}
    single_b = {int(i): base_loss - loss((a, int(i))) for i in candidates}
    pairs = list(itertools.combinations(map(int, candidates), 2))
    pair_losses = np.array([loss(pair) for pair in pairs])
    gains = base_loss - pair_losses
    interactions = np.array([
        swap_gain_and_interaction(base_loss, base_loss - single_a[i],
                                  base_loss - single_b[j], pair_loss)[1]
        for (i, j), pair_loss in zip(pairs, pair_losses)
    ])
    features = pair_features(pc, emb[nl:nl + npool], base, candidates)
    synergy = (gains > 0) & np.array([single_a[i] <= 0 and single_b[j] <= 0
                                      for i, j in pairs])
    additive_oracle_scores = np.array([single_a[i] + single_b[j] for i, j in pairs])
    additive_oracle_index = int(np.argmax(additive_oracle_scores))
    return {'checkpoint': str(path), 'seed': int(config['seed']),
            'checkpoint_labeled_count': int(len(labeled_all)),
            'labeled_count_used': nl, 'candidate_pool_count': npool,
            'validation_count': len(validation), 'base_loss': base_loss,
            'candidate_labels_used_for_targets': int(args.batch + len(candidates)),
            'base_original_indices': pool[base].tolist(),
            'candidate_original_indices': pool[candidates].tolist(),
            'validation_original_indices': validation.tolist(),
            'oracle_best_gain': float(gains.max()),
            'oracle_positive_pairs': int((gains > 0).sum()),
            'positive_interaction_pairs': int((interactions > 0).sum()),
            'strict_synergy_pairs': int(synergy.sum()),
            'single_gain_additive_oracle_realized': float(gains[additive_oracle_index]),
            'pairs': [[int(pool[i]), int(pool[j])] for i, j in pairs],
            'gains': gains.tolist(), 'interactions': interactions.tolist(),
            'single_gain_a': single_a, 'single_gain_b': single_b,
            'features': features.tolist()}


def evaluate_predictions(states):
    if len(states) < 3:
        return None
    return [evaluate_fold([s for j, s in enumerate(states) if j != i], state)
            for i, state in enumerate(states)]


def evaluate_fold(train, test):
    xtrain = np.concatenate([s['features'] for s in train])
    ytrain = np.concatenate([s['gains'] for s in train])
    xval = np.asarray(test['features'])
    gains = np.asarray(test['gains'])
    scaler = StandardScaler().fit(xtrain)
    model = Ridge(alpha=10.0).fit(scaler.transform(xtrain), ytrain)
    predicted = model.predict(scaler.transform(xval))
    index = int(np.argmax(predicted))
    # Fit a restricted additive model on the same data by omitting interaction
    # features. This controls for the larger pair search space.
    additive_columns = list(range(10)) + [30]
    additive = Ridge(alpha=10.0).fit(
        scaler.transform(xtrain)[:, additive_columns], ytrain)
    additive_pred = additive.predict(scaler.transform(xval)[:, additive_columns])
    additive_index = int(np.argmax(additive_pred))
    return {'train_seeds': [s['seed'] for s in train], 'test_seed': test['seed'],
            'pair_predicted_gain': float(predicted[index]),
            'pair_realized_gain': float(gains[index]) if predicted[index] > 0 else 0.0,
            'pair_selected': bool(predicted[index] > 0),
            'pair_selection': test['pairs'][index] if predicted[index] > 0 else None,
            'additive_predicted_gain': float(additive_pred[additive_index]),
            'additive_realized_gain': float(gains[additive_index])
                if additive_pred[additive_index] > 0 else 0.0,
            'additive_selected': bool(additive_pred[additive_index] > 0),
            'additive_selection': test['pairs'][additive_index]
                if additive_pred[additive_index] > 0 else None,
            'oracle_gain': float(gains.max()),
            'entropy_gain': 0.0,
            'heldout_pair_mae': float(np.mean(np.abs(predicted - gains)))}


def one_round_test_accuracy(path, report, fold, train_data, test_data, args):
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = make_model(args.dataset, state['config'])
    model.load_state_dict(state['model'])
    model.to(args.device)
    labeled = original_labeled_indices(state, len(train_data))
    rng = np.random.default_rng(args.seed + int(state['config']['seed']))
    if len(labeled) > args.max_labeled:
        labeled = np.sort(rng.choice(labeled, args.max_labeled, replace=False))
    base = report['base_original_indices']
    choices = {'entropy': base,
               'pair': base[:-2] + (fold['pair_selection'] or base[-2:]),
               'additive': base[:-2] + (
                   fold['additive_selection'] or base[-2:])}
    selected = sorted(set().union(*map(set, choices.values())))
    needed = np.r_[labeled, selected]
    embeddings, _, labels = embed(model, train_data, needed,
                                 args.batch_size, args.device)
    test_embeddings, _, test_labels = embed(
        model, test_data, np.arange(len(test_data)), args.batch_size, args.device)
    nl = len(labeled)
    scaler = StandardScaler().fit(embeddings[:nl])
    all_x = np.c_[scaler.transform(embeddings), np.ones(len(embeddings))]
    test_x = np.c_[scaler.transform(test_embeddings), np.ones(len(test_embeddings))]
    position = {int(index): nl + offset for offset, index in enumerate(selected)}
    result = {}
    for method, batch in choices.items():
        rows = np.r_[np.arange(nl), [position[int(index)] for index in batch]]
        x = all_x[rows]
        y = labels[rows]
        gram = x.T @ x
        gram.flat[::len(gram) + 1] += args.ridge
        gram[-1, -1] -= args.ridge
        weights = np.linalg.solve(gram, x.T @ np.eye(10)[y])
        logits = test_x @ weights
        accuracy = float((logits.argmax(axis=1) == test_labels).mean())
        logits -= logits.max(axis=1, keepdims=True)
        cross_entropy = float(np.mean(
            np.log(np.exp(logits).sum(axis=1))
            - logits[np.arange(len(test_labels)), test_labels]))
        result[method] = {'accuracy': accuracy, 'cross_entropy': cross_entropy}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['MNIST', 'CIFAR10'])
    parser.add_argument('--checkpoints', nargs='+', required=True, type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--candidates', type=int, default=10)
    parser.add_argument('--pool', type=int, default=512)
    parser.add_argument('--validation', type=int, default=300)
    parser.add_argument('--max-labeled', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--ridge', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--test-eval', action='store_true',
                        help='evaluate one queried batch per method on the untouched test set')
    args = parser.parse_args()
    if args.batch < 2 or args.candidates < 2 or args.pool < args.batch + args.candidates:
        parser.error('Need batch >= 2, candidates >= 2 and pool >= batch + candidates')
    if args.validation < 1 or args.max_labeled < 1 or args.ridge <= 0:
        parser.error('validation/max-labeled/ridge must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    started = time.perf_counter()
    data = load_data(args.dataset, args.data_root)
    checkpoints = [torch.load(p, map_location='cpu', weights_only=False)
                   for p in args.checkpoints]
    common_unlabeled = np.ones(len(data), dtype=bool)
    for state in checkpoints:
        common_unlabeled[original_labeled_indices(state, len(data))] = False
    # Disjoint validation sets, candidate universes and learned-score trajectories.
    indices = np.flatnonzero(common_unlabeled)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(indices)
    nstates = len(args.checkpoints)
    required = args.validation * nstates
    if len(indices) < required + args.pool * nstates:
        parser.error('Insufficient common unlabeled images for disjoint splits')
    validations = [np.sort(indices[i * args.validation:(i + 1) * args.validation])
                   for i in range(nstates)]
    universes = np.array_split(indices[required:], nstates)
    states = []
    for path, val, universe in zip(args.checkpoints, validations, universes):
        result = state_report(path, data, val, universe, args, args.device)
        states.append(result)
        print(f"seed {result['seed']}: best G={result['oracle_best_gain']:.5f}, "
              f"strict synergy={result['strict_synergy_pairs']}", flush=True)
    prediction = evaluate_predictions(states)
    if args.test_eval:
        if prediction is None:
            parser.error('--test-eval requires at least three checkpoints')
        test_data = load_test_data(args.dataset, args.data_root)
        for path, state, fold in zip(args.checkpoints, states, prediction):
            fold['one_round_test'] = one_round_test_accuracy(
                path, state, fold, data, test_data, args)
    report = {'dataset': args.dataset, 'backbone': 'MLP' if args.dataset == 'MNIST' else 'ResNet18',
              'proxy': 'frozen embedding + deterministic ridge head',
              'evaluation': 'offline held-out state and validation split; one-round frozen-head test when enabled',
              'batch_size': args.batch, 'candidate_count': args.candidates,
              'pool_sample_size': args.pool, 'ridge': args.ridge,
              'states': states, 'heldout_prediction': prediction,
              'elapsed_seconds': time.perf_counter() - started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'heldout_prediction': prediction,
                      'elapsed_seconds': report['elapsed_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
