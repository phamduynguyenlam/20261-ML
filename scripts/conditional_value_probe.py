"""Offline check of label-conditional validation-gradient acquisition scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from dataset import get_dataset, get_handler
from models import MLP
from query_strategies.prior_advantage import PriorAdvantageStrategy
from resnet import BasicBlock, ResNet
from scripts.probe_prior_utility import evaluation_transform


def scores_for_checkpoint(checkpoint_path, mc_samples=0):
    torch.set_num_threads(1)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    x_train, y_train, _, _ = get_dataset(config['data'], config['path'])
    y_train = torch.as_tensor(y_train).long()
    state = checkpoint['pool_state']
    original = state['original_indices']
    train_original = original[state['train_positions']]
    val_original = original[state['validation_positions'][:state['validation_cursor']]]
    x_pool = np.asarray(x_train[train_original])
    y_pool = y_train[train_original]
    x_val = np.asarray(x_train[val_original])
    y_val = y_train[val_original]
    if config['model'] == 'mlp':
        model = MLP(config['dim'], emb_size=config['nEmb'],
                    num_classes=config['nClasses'], dropout=config['dropout'])
    else:
        model = ResNet(BasicBlock, [2, 2, 2, 2],
                       num_classes=config['nClasses'], dropout=config['dropout'])
    model.load_state_dict(checkpoint['model'])
    model.eval()
    transform = evaluation_transform(config['data'])
    args = dict(config)
    args.update(transform=transform, transformTest=transform,
                loader_te_args={'batch_size': 256, 'num_workers': 0},
                n_classes=config['nClasses'], device='cpu',
                adv_validation_x=x_val, adv_validation_y=y_val)
    strategy = PriorAdvantageStrategy(
        x_pool, y_pool, checkpoint['labeled'], model,
        get_handler(config['data']), args)
    strategy.clf = model
    strategy.load_state_dict(checkpoint['improvement_state'])
    _, _, embeddings, probabilities, val_embeddings, val_probabilities, labels = (
        strategy.build_features(config['nEnd']))
    residual = val_probabilities - torch.nn.functional.one_hot(
        labels, num_classes=probabilities.shape[1])
    gradient = residual.T @ val_embeddings / len(labels)
    bias_gradient = residual.mean(0) if model.linear.bias is not None else 0
    directional = embeddings @ gradient.T + bias_gradient
    predicted_mean = (probabilities * directional).sum(1, keepdim=True)
    conditional = predicted_mean - directional
    positive = (probabilities * conditional.clamp_min(0)).sum(1)
    variance = (probabilities * conditional.square()).sum(1).sqrt()
    indices = np.flatnonzero(~checkpoint['labeled'])
    extras = {}
    if mc_samples >= 2:
        with torch.no_grad():
            draws = strategy._predict_mc_log_probs(
                x_pool[indices], mc_samples).exp()
            teacher = draws.mean(1).float()
            extras['mc_expected'] = ((probabilities - teacher) * directional).sum(1).numpy()
            teacher_entropy = -torch.special.xlogy(teacher, teacher).sum(1)
            draw_entropy = -torch.special.xlogy(draws, draws).sum(2).mean(1)
            extras['bald'] = (teacher_entropy - draw_entropy).numpy()
    return train_original[indices], positive.numpy(), variance.numpy(), extras


def evaluate(probes, scored):
    original, positive, variance, extras = scored
    by_original = {int(index): j for j, index in enumerate(original)}
    rows = list(csv.DictReader(open(probes, encoding='utf-8', newline='')))
    locations = [by_original[int(row['original_index'])] for row in rows]
    actual = np.array([float(row['full_utility']) for row in rows])
    result = {
        'probes': str(probes),
        'n': len(rows),
        'positive_spearman': float(spearmanr(positive[locations], actual).statistic),
        'variance_spearman': float(spearmanr(variance[locations], actual).statistic),
        'positive_pearson': float(np.corrcoef(positive[locations], actual)[0, 1]),
        'variance_pearson': float(np.corrcoef(variance[locations], actual)[0, 1]),
    }
    for name, values in extras.items():
        result[name + '_spearman'] = float(spearmanr(values[locations], actual).statistic)
        result[name + '_pearson'] = float(np.corrcoef(values[locations], actual)[0, 1])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--probes', type=Path, nargs='+', required=True)
    parser.add_argument('--mc-samples', type=int, default=0)
    options = parser.parse_args()
    scored = scores_for_checkpoint(options.checkpoint, options.mc_samples)
    for probe in options.probes:
        print(json.dumps(evaluate(probe, scored), indent=2), flush=True)
