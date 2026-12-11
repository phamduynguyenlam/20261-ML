"""Online Conditional Improvement Learning with classifier-guided priors."""
import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from improvement_classifier import (
    ImprovementClassifier,
    ImprovementReplayBuffer,
    compute_full_batch_loo_utilities,
    improvement_targets_from_utilities,
    standardize_regression_utilities,
)
from .badge_sampling import distance
from .strategy import Strategy


class ConditionalImprovementStrategy(Strategy):
    VERSION = 'decal-full-batch-loo-v1'

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.prior = args.get('ocil_prior', 'entropy')
        self.top_k = args.get('ocil_top_k', 100)
        self.objective = args.get('ocil_objective', 'classification')
        if self.objective not in ('classification', 'regression'):
            raise ValueError(f'Unsupported DECAL objective: {self.objective}')
        self.utility_mode = 'full-batch-loo'
        self.target_mode = args.get('ocil_target', 'sign')
        self.warmup_rounds = args['ocil_warmup_rounds']
        self.use_labeled_distance = bool(args['ocil_use_labeled_distance'])
        self.floor = args['ocil_floor']
        self.exploration = args['ocil_exploration']
        self.guidance_power = args.get('ocil_guidance_power', 1.0)
        self.virtual_learning_rate = args.get('ocil_virtual_lr', 0.01)
        self.epochs = args['ocil_epochs']
        self.minibatch = args['ocil_minibatch']
        self.learning_rate = args['ocil_lr']
        self.input_dim = 2 * self.n_classes + (9 if self.use_labeled_distance else 8)
        self.improvement_classifier = ImprovementClassifier(
            self.input_dim, hidden=args['ocil_hidden']
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.improvement_classifier.parameters(), lr=self.learning_rate
        )
        self.replay = ImprovementReplayBuffer(args['ocil_replay_size'])
        self.completed_rounds = 0
        self.update_count = 0
        self.regression_round_count = 0
        self.regression_skipped_rounds = 0
        self.pending_snapshot = None

    @torch.no_grad()
    def _minimum_cosine_distances(self, embeddings, candidates, labeled_indices):
        minimum = torch.ones(len(candidates), dtype=torch.float32)
        if not len(labeled_indices):
            return minimum
        labeled = F.normalize(embeddings[labeled_indices].float(), p=2, dim=1)
        for start in range(0, len(candidates), 256):
            chunk = F.normalize(candidates[start:start + 256].float(), p=2, dim=1)
            closest = torch.full((len(chunk),), -1.0, dtype=torch.float32)
            for offset in range(0, len(labeled), 1024):
                similarities = chunk @ labeled[offset:offset + 1024].T
                closest = torch.maximum(closest, similarities.max(dim=1).values)
            minimum[start:start + len(chunk)] = (1.0 - closest.clamp(-1.0, 1.0)).clamp(0.0, 2.0)
        return minimum

    @torch.no_grad()
    def build_features(self, total_budget):
        indices = np.flatnonzero(~self.idxs_lb)
        if len(indices) == 0:
            raise ValueError('No unlabeled training candidates')

        dummy_targets = torch.zeros(self.n_pool, dtype=torch.long)
        embeddings, probabilities = self.get_embedding(
            self.X, dummy_targets, return_probs=True
        )
        embeddings = embeddings.detach().float()
        probabilities = probabilities.detach().float()
        if (not torch.isfinite(embeddings).all()
                or not torch.isfinite(probabilities).all()):
            raise FloatingPointError('Non-finite classifier features for DECAL')

        candidate_indices = torch.as_tensor(indices, dtype=torch.long)
        candidate_embeddings = embeddings[candidate_indices]
        candidate_probabilities = probabilities[candidate_indices]
        entropy = -torch.special.xlogy(candidate_probabilities, candidate_probabilities).sum(1)
        normalized_entropy = entropy / math.log(self.n_classes)
        top_two = candidate_probabilities.topk(2, dim=1).values
        confidence = top_two[:, 0]
        margin = top_two[:, 0] - top_two[:, 1]
        predicted = candidate_probabilities.argmax(dim=1)
        pseudo_residual = candidate_probabilities.clone()
        pseudo_residual[torch.arange(len(predicted)), predicted] -= 1.0
        embedding_norm = candidate_embeddings.norm(dim=1)
        pseudo_gradient_norm = pseudo_residual.norm(dim=1) * embedding_norm

        point_features = [
            candidate_probabilities,
            normalized_entropy[:, None],
            confidence[:, None],
            margin[:, None],
            pseudo_gradient_norm[:, None],
            embedding_norm[:, None],
        ]
        if self.use_labeled_distance:
            labeled_indices = np.flatnonzero(self.idxs_lb)
            point_features.append(self._minimum_cosine_distances(
                embeddings, candidate_embeddings, labeled_indices
            )[:, None])
        point_features = torch.cat(point_features, dim=1)

        labeled_indices = np.flatnonzero(self.idxs_lb)
        labeled_targets = torch.as_tensor(self.Y)[labeled_indices].long()
        if len(labeled_targets) == 0:
            raise ValueError('DECAL requires at least one labeled training sample')
        class_counts = torch.bincount(labeled_targets, minlength=self.n_classes).float()
        class_distribution = class_counts / class_counts.sum()
        labeled_probabilities = probabilities[torch.as_tensor(labeled_indices, dtype=torch.long)]
        labeled_ce = F.nll_loss(
            labeled_probabilities.clamp_min(torch.finfo(labeled_probabilities.dtype).tiny).log(),
            labeled_targets,
        )
        state = torch.cat((
            torch.tensor([len(labeled_indices) / max(int(total_budget), 1)],
                         dtype=torch.float32),
            normalized_entropy.mean().reshape(1),
            class_distribution,
            labeled_ce.reshape(1),
        ))
        state = state.expand(len(indices), -1)
        features = torch.cat((point_features, state), dim=1)
        if features.shape[1] != self.input_dim or not torch.isfinite(features).all():
            raise FloatingPointError('Invalid DECAL feature snapshot')
        reference_indices = torch.as_tensor(labeled_indices, dtype=torch.long)
        return (
            indices, features, candidate_embeddings, candidate_probabilities,
            embeddings[reference_indices], probabilities[reference_indices],
            labeled_targets,
        )

    def _select_with_prior(self, probabilities, embeddings, entropy, scores, n, guided):
        def draw(available, prior_weights):
            weights = np.asarray(prior_weights, dtype=np.float64).copy()
            if not np.isfinite(weights).all() or not np.isfinite(weights.sum()):
                raise FloatingPointError('Invalid DECAL acquisition-prior weights')
            if weights.sum() <= 0:
                sampling_probabilities = np.full(len(available), 1.0 / len(available))
            else:
                if guided:
                    guidance = self.floor + (1.0 - self.floor) * scores[available]
                    weights *= np.power(guidance, self.guidance_power)
                total = weights.sum()
                if not np.isfinite(weights).all() or not np.isfinite(total):
                    raise FloatingPointError('Invalid DECAL guided sampling weights')
                sampling_probabilities = (
                    np.full(len(available), 1.0 / len(available))
                    if total <= 0 else weights / total
                )
            if guided:
                sampling_probabilities = (
                    (1.0 - self.exploration) * sampling_probabilities
                    + self.exploration / len(available)
                )
            return int(np.random.choice(available, p=sampling_probabilities))

        if self.prior == 'entropy-topk':
            if not guided:
                selected = []
                available_mask = np.ones(len(probabilities), dtype=bool)
                for _ in range(n):
                    available = np.flatnonzero(available_mask)
                    chosen = draw(available, entropy[available])
                    selected.append(chosen)
                    available_mask[chosen] = False
                roles = np.full(n, 'exploration', dtype='<U12')
                return np.asarray(selected, dtype=np.int64), {
                    'candidate_pool_size': len(probabilities),
                    'selection_roles': roles,
                }

            pool_size = min(self.top_k, len(entropy))
            exploitation_count = math.floor((1.0 - self.exploration) * n)
            if exploitation_count > pool_size:
                raise ValueError(
                    'DECAL entropy-topk candidate pool is smaller than the exploitation quota'
                )
            candidates = np.argsort(-entropy, kind='stable')[:pool_size]
            exploitation = candidates[
                np.argsort(-scores[candidates], kind='stable')[:exploitation_count]
            ]
            selected = exploitation.tolist()
            roles = ['exploitation'] * exploitation_count
            available_mask = np.ones(len(entropy), dtype=bool)
            available_mask[exploitation] = False
            exploration_count = n - exploitation_count
            for _ in range(exploration_count):
                available = np.flatnonzero(available_mask)
                weights = entropy[available]
                if not np.isfinite(weights).all() or np.any(weights < 0):
                    raise FloatingPointError('Invalid DECAL entropy exploration weights')
                total = float(weights.sum())
                if not np.isfinite(total):
                    raise FloatingPointError('Invalid DECAL entropy exploration weight total')
                sampling_probabilities = (
                    np.full(len(available), 1.0 / len(available))
                    if total <= 0 else weights / total
                )
                chosen = int(np.random.choice(available, p=sampling_probabilities))
                selected.append(chosen)
                roles.append('exploration')
                available_mask[chosen] = False
            return np.asarray(selected, dtype=np.int64), {
                'candidate_pool_size': pool_size,
                'selection_roles': np.asarray(roles, dtype='<U12'),
            }

        if self.prior == 'entropy':
            selected = []
            available_mask = np.ones(len(probabilities), dtype=bool)
            for _ in range(n):
                available = np.flatnonzero(available_mask)
                chosen = draw(available, entropy[available])
                selected.append(chosen)
                available_mask[chosen] = False
            return np.asarray(selected, dtype=np.int64), {
                'candidate_pool_size': len(probabilities),
                'selection_roles': None,
            }

        if self.prior == 'uniform':
            selected = []
            available_mask = np.ones(len(probabilities), dtype=bool)
            for _ in range(n):
                available = np.flatnonzero(available_mask)
                chosen = draw(available, np.ones(len(available), dtype=np.float64))
                selected.append(chosen)
                available_mask[chosen] = False
            return np.asarray(selected, dtype=np.int64), {
                'candidate_pool_size': len(probabilities),
                'selection_roles': None,
            }

        residual = probabilities.copy()
        predicted = residual.argmax(axis=1)
        residual[np.arange(len(residual)), predicted] -= 1.0
        residual_norm = np.sum(residual ** 2, axis=1)
        embedding_norm = np.sum(embeddings ** 2, axis=1)
        first = int(np.argmax(residual_norm * embedding_norm))
        factors = (
            (residual, residual_norm),
            (embeddings, embedding_norm),
        )
        centers = [((residual[first], residual_norm[first]),
                    (embeddings[first], embedding_norm[first]))]
        selected = [first]
        distances = distance(factors[0], factors[1], centers[0]).ravel().astype(float)
        distances[first] = 0.0

        while len(selected) < n:
            new_distances = distance(factors[0], factors[1], centers[-1]).ravel()
            distances = np.minimum(distances, new_distances)
            distances[selected] = 0.0
            available_mask = np.ones(len(distances), dtype=bool)
            available_mask[selected] = False
            available = np.flatnonzero(available_mask)
            if len(available) == 0:
                raise RuntimeError('BADGE selection exhausted candidates unexpectedly')
            chosen = draw(available, distances[available] ** 2)
            selected.append(chosen)
            centers.append(((residual[chosen], residual_norm[chosen]),
                            (embeddings[chosen], embedding_norm[chosen])))
        return np.asarray(selected, dtype=np.int64), {
            'candidate_pool_size': len(probabilities),
            'selection_roles': None,
        }

    def _scores_from_outputs(self, outputs):
        guidance_scores = outputs.sigmoid()
        selection_scores = (
            outputs
            if self.objective == 'regression' and self.prior == 'entropy-topk'
            else guidance_scores
        )
        return selection_scores, guidance_scores

    @staticmethod
    def _correlation(function, predictions, observations):
        if (len(predictions) < 2 or np.std(predictions) == 0
                or np.std(observations) == 0):
            return None
        value = function(predictions, observations).statistic
        return float(value) if np.isfinite(value) else None

    @torch.no_grad()
    def query(self, n):
        if n < 0 or n > int((~self.idxs_lb).sum()):
            raise ValueError('Invalid query size')
        if n == 0:
            return np.array([], dtype=int)
        (indices, features, embeddings, probabilities, reference_embeddings,
         reference_probabilities, reference_labels) = self.build_features(
             self.args['nEnd']
         )
        guided = (self.completed_rounds >= self.warmup_rounds
                  and self.update_count > 0)
        predicted_outputs = self.improvement_classifier(
            features.to(self.device)
        ).detach()
        if not torch.isfinite(predicted_outputs).all():
            raise FloatingPointError('Non-finite DECAL acquisition outputs')
        selection_scores, guidance_scores = self._scores_from_outputs(predicted_outputs)
        selection_scores = selection_scores.cpu().numpy().astype(np.float64)
        guidance_scores = guidance_scores.cpu().numpy().astype(np.float64)
        scores = selection_scores if guided else np.zeros(len(indices), dtype=np.float64)
        entropy = -torch.special.xlogy(probabilities, probabilities).sum(1)

        selected_offsets, selection_details = self._select_with_prior(
            probabilities.numpy(), embeddings.numpy(),
            entropy.detach().cpu().numpy().astype(np.float64),
            scores, n, guided,
        )
        selected_indices = indices[selected_offsets]
        self.pending_snapshot = {
            'indices': selected_indices.copy(),
            'embeddings': embeddings[selected_offsets].detach().clone(),
            'probabilities': probabilities[selected_offsets].detach().clone(),
            'features': features[selected_offsets].detach().clone(),
            'classifier_scores': torch.as_tensor(
                guidance_scores[selected_offsets], dtype=torch.float32
            ),
            'guidance_scores': torch.as_tensor(
                guidance_scores[selected_offsets], dtype=torch.float32
            ),
            'predicted_utilities': (
                predicted_outputs[selected_offsets].detach().clone()
                if self.objective == 'regression' else None
            ),
            'selected_entropy_mean': float(
                entropy[selected_offsets].mean().detach().cpu()
            ),
            **selection_details,
            'reference_embeddings': reference_embeddings.detach().clone(),
            'reference_probabilities': reference_probabilities.detach().clone(),
            'reference_labels': reference_labels.detach().clone(),
        }
        return selected_indices

    def update_improvement_classifier(self):
        features, targets = self.replay.tensors()
        features = features.to(self.device)
        targets = targets.to(self.device)
        losses = []
        self.improvement_classifier.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(features), device=self.device)
            for start in range(0, len(order), self.minibatch):
                batch_indices = order[start:start + self.minibatch]
                logits = self.improvement_classifier(features[batch_indices])
                if self.objective == 'regression':
                    loss = F.huber_loss(
                        logits, targets[batch_indices], delta=1.0
                    )
                else:
                    loss = F.binary_cross_entropy_with_logits(
                        logits, targets[batch_indices]
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite DECAL classifier loss')
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
        self.improvement_classifier.eval()
        self.update_count += 1
        return float(np.mean(losses))

    def observe(self, queried_indices, true_labels, round_index=None):
        if self.pending_snapshot is None:
            raise RuntimeError('DECAL observe called without a pending query snapshot')
        queried_indices = np.asarray(queried_indices)
        if not np.array_equal(queried_indices, self.pending_snapshot['indices']):
            raise ValueError('Observed indices do not match the pending DECAL query')
        labels = torch.as_tensor(true_labels, dtype=torch.long).reshape(-1)
        if len(labels) != len(queried_indices):
            raise ValueError('Observed labels do not match the queried batch size')
        contribution_started = time.perf_counter()
        utilities = compute_full_batch_loo_utilities(
            self.pending_snapshot['embeddings'],
            self.pending_snapshot['probabilities'],
            labels,
            self.pending_snapshot['reference_embeddings'],
            self.pending_snapshot['reference_probabilities'],
            self.pending_snapshot['reference_labels'],
            learning_rate=self.virtual_learning_rate,
        )
        standardized_utilities = None
        utility_standard_deviation = utilities.std(unbiased=False)
        if self.objective == 'regression':
            standardized_utilities, utility_standard_deviation = (
                standardize_regression_utilities(utilities)
            )
            targets = standardized_utilities
        else:
            targets = improvement_targets_from_utilities(
                utilities, mode=self.target_mode
            )
        contribution_seconds = time.perf_counter() - contribution_started
        classifier_scores = self.pending_snapshot['classifier_scores']
        details = {
            'round': self.completed_rounds + 1 if round_index is None else int(round_index),
            'selected_indices': queried_indices.tolist(),
            'prior': self.prior,
            'utility_mode': self.utility_mode,
            'target_mode': self.target_mode,
            'reference_size': len(self.pending_snapshot['reference_labels']),
            'candidate_pool_size': self.pending_snapshot['candidate_pool_size'],
            'exploitation_count': (
                int(np.count_nonzero(
                    self.pending_snapshot['selection_roles'] == 'exploitation'
                )) if self.pending_snapshot['selection_roles'] is not None else None
            ),
            'exploration_count': (
                int(np.count_nonzero(
                    self.pending_snapshot['selection_roles'] == 'exploration'
                )) if self.pending_snapshot['selection_roles'] is not None else None
            ),
            'selected_entropy_mean': self.pending_snapshot['selected_entropy_mean'],
            'utility_mean': None,
            'utility_std': None,
            'raw_utility_mean': None,
            'raw_utility_std': None,
            'predicted_utility_mean': None,
            'predicted_utility_std': None,
            'guidance_score_mean': float(
                self.pending_snapshot['guidance_scores'].mean()
            ),
            'guidance_score_std': float(
                self.pending_snapshot['guidance_scores'].std(unbiased=False)
            ),
            'exploitation_utility_mean': None,
            'exploration_utility_mean': None,
            'pre_update_spearman': None,
            'pre_update_pearson': None,
            'pre_update_mae': None,
            'pre_update_mse': None,
            'regression_training_loss': None,
            'regression_update_skipped': None,
            'regression_skipped_update_fraction': None,
            'positive_utility_fraction': None,
            'positive_fraction': None,
            'pre_update_auroc': None,
            'classifier_score_mean': float(classifier_scores.mean()),
            'classifier_score_std': float(classifier_scores.std(unbiased=False)),
            'contribution_seconds': contribution_seconds,
            'classifier_loss': None,
            'training_skipped': True,
        }
        if utilities is not None:
            details['utility_mean'] = float(utilities.mean())
            details['utility_std'] = float(utility_standard_deviation)
            details['raw_utility_mean'] = float(utilities.mean())
            details['raw_utility_std'] = float(utility_standard_deviation)
            selection_roles = self.pending_snapshot['selection_roles']
            if selection_roles is not None:
                for role, key in (
                        ('exploitation', 'exploitation_utility_mean'),
                        ('exploration', 'exploration_utility_mean')):
                    role_mask = torch.as_tensor(
                        selection_roles == role, dtype=torch.bool,
                        device=utilities.device,
                    )
                    if role_mask.any():
                        details[key] = float(utilities[role_mask].mean())
            details['positive_utility_fraction'] = float((utilities > 0).float().mean())
            details['positive_fraction'] = (
                float((utilities > 0).float().mean())
                if self.objective == 'regression' else float(targets.mean())
            )
            if self.objective == 'regression':
                self.regression_round_count += 1
                predictions = self.pending_snapshot['predicted_utilities'].detach().cpu().numpy()
                observations = utilities.detach().cpu().numpy()
                standardized = standardized_utilities.detach().cpu().numpy()
                sign_targets = (observations > 0).astype(np.int64)
                details['predicted_utility_mean'] = float(predictions.mean())
                details['predicted_utility_std'] = float(predictions.std())
                details['pre_update_spearman'] = self._correlation(
                    spearmanr, predictions, observations
                )
                details['pre_update_pearson'] = self._correlation(
                    pearsonr, predictions, observations
                )
                details['pre_update_mae'] = float(
                    np.mean(np.abs(predictions - standardized))
                )
                details['pre_update_mse'] = float(
                    np.mean(np.square(predictions - standardized))
                )
                if np.unique(sign_targets).size == 2:
                    details['pre_update_auroc'] = float(roc_auc_score(
                        sign_targets, predictions
                    ))
                degenerate = float(utility_standard_deviation) < 1e-8
                details['regression_update_skipped'] = degenerate
                if degenerate:
                    self.regression_skipped_rounds += 1
                details['regression_skipped_update_fraction'] = (
                    self.regression_skipped_rounds / self.regression_round_count
                )
            elif torch.unique(targets).numel() == 2:
                pre_update_scores = self.improvement_classifier.predict(
                    self.pending_snapshot['features'].to(self.device)
                ).detach().cpu().numpy()
                details['pre_update_auroc'] = float(roc_auc_score(
                    targets.detach().cpu().numpy(), pre_update_scores
                ))
            should_train = (
                not (self.objective == 'regression'
                     and float(utility_standard_deviation) < 1e-8)
                and (self.objective == 'regression'
                     or not torch.equal(utilities, utilities[0].expand_as(utilities)))
            )
            if should_train:
                self.replay.add(
                    self.pending_snapshot['features'], targets, utilities,
                    details['round'],
                )
                details['classifier_loss'] = self.update_improvement_classifier()
                if self.objective == 'regression':
                    details['regression_training_loss'] = details['classifier_loss']
                details['training_skipped'] = False
        self.pending_snapshot = None
        self.completed_rounds += 1
        return details

    def state_dict(self):
        return {
            'version': self.VERSION,
            'classifier': {
                key: value.detach().cpu().clone()
                for key, value in self.improvement_classifier.state_dict().items()
            },
            'optimizer': self.optimizer.state_dict(),
            'replay': self.replay.state_dict(),
            'completed_rounds': self.completed_rounds,
            'update_count': self.update_count,
            'regression_round_count': self.regression_round_count,
            'regression_skipped_rounds': self.regression_skipped_rounds,
        }

    def load_state_dict(self, state):
        if state.get('version') != self.VERSION:
            raise ValueError('Incompatible DECAL checkpoint version')
        self.improvement_classifier.load_state_dict(state['classifier'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.replay.load_state_dict(state['replay'])
        self.completed_rounds = int(state['completed_rounds'])
        self.update_count = int(state['update_count'])
        self.regression_round_count = int(state.get('regression_round_count', 0))
        self.regression_skipped_rounds = int(state.get('regression_skipped_rounds', 0))
        if (self.completed_rounds < 0 or self.update_count < 0
                or self.regression_round_count < 0
                or self.regression_skipped_rounds < 0
                or self.regression_skipped_rounds > self.regression_round_count):
            raise ValueError('Invalid DECAL checkpoint counters')
        self.pending_snapshot = None
