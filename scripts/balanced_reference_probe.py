"""Offline check whether class-balancing the labeled reference improves utility ranking."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from dataset import get_dataset, get_handler
from models import MLP
from query_strategies.prior_advantage import PriorAdvantageStrategy
from resnet import BasicBlock, ResNet
from scripts.probe_prior_utility import evaluation_transform


def run(checkpoint_path, probes):
    torch.set_num_threads(1)
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    cfg = saved['config']
    images, labels, _, _ = get_dataset(cfg['data'], cfg['path'])
    labels = torch.as_tensor(labels).long()
    state = saved['pool_state']
    original = state['original_indices']
    pool_original = original[state['train_positions']]
    val_original = original[state['validation_positions'][:state['validation_cursor']]]
    x_pool = np.asarray(images[pool_original])
    y_pool = labels[pool_original]
    x_val = np.asarray(images[val_original])
    y_val = labels[val_original]
    if cfg['model'] == 'mlp':
        net = MLP(cfg['dim'], emb_size=cfg['nEmb'],
                  num_classes=cfg['nClasses'], dropout=cfg['dropout'])
    else:
        net = ResNet(BasicBlock, [2, 2, 2, 2],
                     num_classes=cfg['nClasses'], dropout=cfg['dropout'])
    net.load_state_dict(saved['model'])
    net.eval()
    transform = evaluation_transform(cfg['data'])
    args = dict(cfg)
    args.update(transform=transform, transformTest=transform,
                loader_te_args={'batch_size': 256, 'num_workers': 0},
                n_classes=cfg['nClasses'], device='cpu',
                adv_validation_x=x_val, adv_validation_y=y_val)
    strategy = PriorAdvantageStrategy(
        x_pool, y_pool, saved['labeled'], net, get_handler(cfg['data']), args)
    strategy.clf = net
    strategy.load_state_dict(saved['improvement_state'])
    _, _, emb, prob, val_emb, val_prob, val_labels = strategy.build_features(cfg['nEnd'])
    candidate_original = pool_original[np.flatnonzero(~saved['labeled'])]
    by_original = {int(index): j for j, index in enumerate(candidate_original)}
    rows = list(csv.DictReader(open(probes, encoding='utf-8', newline='')))
    locations = [by_original[int(row['original_index'])] for row in rows]
    emb = emb[locations].double()
    prob = prob[locations].double()
    true_labels = labels[[int(row['original_index']) for row in rows]]
    val_emb = val_emb.double()
    val_prob = val_prob.double()
    baseline = -val_prob.clamp_min(1e-300).log().gather(
        1, val_labels[:, None]).squeeze(1)
    residual = prob - F.one_hot(true_labels, cfg['nClasses']).double()
    similarity = emb @ val_emb.T
    if net.linear.bias is not None:
        similarity += 1
    updated = val_prob.clamp_min(1e-300).log()[None, :, :] - (
        cfg['ocil_virtual_lr'] / cfg['nQuery']) * similarity[:, :, None] * residual[:, None, :]
    losses = F.cross_entropy(
        updated.reshape(-1, cfg['nClasses']),
        val_labels.repeat(len(rows)), reduction='none').reshape(len(rows), -1)
    per_reference = baseline[None, :] - losses
    counts = torch.bincount(val_labels, minlength=cfg['nClasses']).double()
    if (counts == 0).any():
        raise ValueError('Every class needs a validation example for this diagnostic')
    weights = 1 / counts[val_labels]
    weights /= weights.sum()
    plain = per_reference.mean(1).numpy()
    balanced = (per_reference * weights[None, :]).sum(1).numpy()
    actual = np.asarray([float(row['full_utility']) for row in rows])
    return {
        'checkpoint': str(checkpoint_path), 'probes': str(probes),
        'plain_spearman': float(spearmanr(plain, actual).statistic),
        'balanced_spearman': float(spearmanr(balanced, actual).statistic),
        'class_counts': counts.int().tolist(),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--probes', type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(run(options.checkpoint, options.probes), indent=2))
