"""Offline utility diagnostic on p0-drawn, formerly unlabeled examples.

This is an oracle diagnostic only. Candidate labels are read after sampling and
are never fed back into an acquisition run or a saved checkpoint.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from torchvision import transforms

from dataset import get_dataset, get_handler
from improvement_classifier import compute_single_step_validation_utilities
from models import MLP
from query_strategies.prior_advantage import PriorAdvantageStrategy
from resnet import BasicBlock, ResNet


def evaluation_transform(dataset):
    if dataset == 'MNIST':
        return transforms.Compose([
            transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))
        ])
    if dataset == 'CIFAR10':
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616))])
    raise ValueError(dataset)


def images_to_tensor(images, transform):
    return torch.stack([transform(Image.fromarray(np.asarray(image)))
                        for image in images])


def virtual_loss(model, params, buffers, x, y, val_x, val_y, scale,
                 selected_names, steps):
    current = {name: value.detach().clone().requires_grad_()
               for name, value in params.items()}
    for _ in range(steps):
        logits, _ = functional_call(model, (current, buffers), (x,))
        loss = F.cross_entropy(logits, y)
        gradients = torch.autograd.grad(loss, tuple(current.values()))
        current = {
            name: (value - scale * grad if name in selected_names else value)
            .detach().requires_grad_()
            for (name, value), grad in zip(current.items(), gradients)
        }
    with torch.no_grad():
        logits, _ = functional_call(model, (current, buffers), (val_x,))
        return float(F.cross_entropy(logits, val_y))


def correlation(x, y):
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    value = float(spearmanr(x, y).statistic)
    return value if np.isfinite(value) else None


def run(checkpoint_path, probe_count, steps, scale, output, probe_stream=0,
        fresh_reference=0):
    torch.set_num_threads(1)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    dataset_name = config['data']
    transform = evaluation_transform(dataset_name)
    x_train, y_train, _, _ = get_dataset(dataset_name, config['path'])
    y_train = torch.as_tensor(y_train).long()
    state = checkpoint['pool_state']
    original = state['original_indices']
    train_original = original[state['train_positions']]
    validation_original = original[state['validation_positions'][:state['validation_cursor']]]
    remaining_validation = original[
        state['validation_positions'][state['validation_cursor']:]]
    mask = checkpoint['labeled']
    if len(mask) != len(train_original) or len(validation_original) != config['initial_val']:
        raise ValueError('Checkpoint/pool validation mismatch')
    x_pool = np.asarray(x_train[train_original])
    y_pool = y_train[train_original]
    x_validation = np.asarray(x_train[validation_original])
    y_validation = y_train[validation_original]
    if fresh_reference > len(remaining_validation):
        raise ValueError('Fresh reference exceeds unused validation partition')
    fresh_original = remaining_validation[:fresh_reference]
    if config['model'] == 'mlp':
        model = MLP(config['dim'], emb_size=config['nEmb'],
                    num_classes=config['nClasses'], dropout=config['dropout'])
    elif config['model'] == 'resnet':
        model = ResNet(BasicBlock, [2, 2, 2, 2],
                       num_classes=config['nClasses'], dropout=config['dropout'])
    else:
        raise ValueError('This diagnostic supports MLP and ResNet only')
    model.load_state_dict(checkpoint['model'])
    model.eval()
    args = dict(config)
    args.update(transform=transform, transformTest=transform,
                loader_te_args={'batch_size': 256, 'num_workers': 0},
                n_classes=config['nClasses'], device='cpu')
    args['adv_validation_x'] = x_validation
    args['adv_validation_y'] = y_validation
    strategy = PriorAdvantageStrategy(
        x_pool, y_pool, mask, model, get_handler(dataset_name), args)
    strategy.clf = model
    strategy.load_state_dict(checkpoint['improvement_state'])
    strategy.improvement_classifier.eval()
    indices, features, embeddings, probabilities, _, _, _ = strategy.build_features(
        config['nEnd'])
    with torch.no_grad():
        scores = strategy.improvement_classifier(features).numpy()
    replay_entries = checkpoint['improvement_state']['replay']['entries']
    replay_features = np.stack([entry['features'].numpy() for entry in replay_entries])
    replay_targets = np.asarray([float(entry['target']) for entry in replay_entries])
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(replay_features, replay_targets)
    ridge_scores = ridge.predict(features.numpy())
    entropy = -torch.special.xlogy(probabilities, probabilities).sum(1).numpy()
    p0 = np.maximum(entropy, 0.0) + 1e-6
    p0 /= p0.sum()
    chosen_offsets = np.random.default_rng([config['seed'], 0xA7D17, probe_stream]).choice(
        len(indices), size=min(probe_count, len(indices)), replace=False, p=p0)
    chosen = indices[chosen_offsets]
    probe_x = images_to_tensor(x_pool[chosen], transform)
    probe_y = y_pool[chosen]
    val_x = images_to_tensor(x_validation, transform)
    val_y = y_validation
    actual_val_x = (images_to_tensor(x_train[fresh_original], transform)
                    if fresh_reference else val_x)
    actual_val_y = y_train[fresh_original] if fresh_reference else val_y
    with torch.no_grad():
        baseline_logits, _ = model(val_x)
        baseline_loss = float(F.cross_entropy(baseline_logits, val_y))
        actual_baseline_logits, _ = model(actual_val_x)
        actual_baseline_loss = float(F.cross_entropy(
            actual_baseline_logits, actual_val_y))
        reference_probs = baseline_logits.softmax(-1)
        reference_embeddings = model(val_x)[1]
        head = compute_single_step_validation_utilities(
            embeddings[chosen_offsets], probabilities[chosen_offsets], probe_y,
            reference_embeddings, reference_probs, val_y,
            learning_rate=scale * len(chosen),
            head_has_bias=model.linear.bias is not None).numpy()
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    all_names = set(params)
    tail_names = {name for name in params if name.startswith('linear.') or
                  name.startswith('layer4.') or name.startswith('lm1.')}
    rows = []
    for j, local_index in enumerate(chosen):
        x = probe_x[j:j + 1]
        y = probe_y[j:j + 1]
        tail_loss = virtual_loss(model, params, buffers, x, y, val_x, val_y,
                                 scale, tail_names, 1)
        full_loss = virtual_loss(
            model, params, buffers, x, y, actual_val_x, actual_val_y,
            scale, all_names, steps)
        row = {
            'dataset': dataset_name, 'seed': config['seed'],
            'local_index': int(local_index),
            'original_index': int(train_original[local_index]),
            'p0': float(p0[chosen_offsets[j]]),
            'entropy': float(entropy[chosen_offsets[j]]),
            'score': float(scores[chosen_offsets[j]]),
            'ridge_score': float(ridge_scores[chosen_offsets[j]]),
            'head_utility': float(head[j]),
            'tail_utility': baseline_loss - tail_loss,
            'full_utility': actual_baseline_loss - full_loss,
        }
        rows.append(row)
        print(f"{dataset_name} seed={config['seed']} probe={j + 1}/{len(chosen)}", flush=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    actual = np.array([row['full_utility'] for row in rows])
    summary = {
        'dataset': dataset_name, 'seed': config['seed'], 'checkpoint': str(checkpoint_path),
        'probe_count': len(chosen), 'steps': steps, 'step_scale': scale,
        'probe_stream': probe_stream,
        'fresh_reference': fresh_reference,
        'baseline_validation_ce': baseline_loss,
        'actual_reference_ce': actual_baseline_loss,
        'full_utility_mean': float(actual.mean()),
        'full_utility_std': float(actual.std()),
        'spearman_score_full': correlation([r['score'] for r in rows], actual),
        'spearman_ridge_full': correlation([r['ridge_score'] for r in rows], actual),
        'spearman_head_full': correlation([r['head_utility'] for r in rows], actual),
        'spearman_tail_full': correlation([r['tail_utility'] for r in rows], actual),
        'spearman_entropy_full': correlation([r['entropy'] for r in rows], actual),
    }
    output.with_suffix('.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--probes', type=int, default=24)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--scale', type=float, default=0.001)
    parser.add_argument('--probe-stream', type=int, default=0)
    parser.add_argument('--fresh-reference', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    if (options.probes < 3 or options.steps < 1 or options.scale <= 0
            or options.fresh_reference < 0):
        parser.error('probes >= 3, steps >= 1, scale > 0, fresh-reference >= 0 required')
    run(options.checkpoint, options.probes, options.steps,
        options.scale, options.output, options.probe_stream,
        options.fresh_reference)
