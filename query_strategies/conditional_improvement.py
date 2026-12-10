"""Online Conditional Improvement Learning with BADGE-guided sampling."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from improvement_classifier import (
    ImprovementClassifier,
    ImprovementReplayBuffer,
    compute_improvement_targets,
)
from .badge_sampling import distance
from .strategy import Strategy


class ConditionalImprovementStrategy(Strategy):
    VERSION = 'ocil-v1'

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.target_mode = args['ocil_target']
        self.warmup_rounds = args['ocil_warmup_rounds']
        self.use_labeled_distance = bool(args['ocil_use_labeled_distance'])
        self.floor = args['ocil_floor']
        self.exploration = args['ocil_exploration']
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
            raise FloatingPointError('Non-finite classifier features for OCIL')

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
            raise ValueError('OCIL requires at least one labeled training sample')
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
            raise FloatingPointError('Invalid OCIL feature snapshot')
        return indices, features, candidate_embeddings, candidate_probabilities

    def _badge_select(self, probabilities, embeddings, scores, n, guided):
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
            weights = distances[available] ** 2
            if guided:
                weights *= self.floor + (1.0 - self.floor) * scores[available]
            if not np.isfinite(weights).all() or not np.isfinite(weights.sum()):
                raise FloatingPointError('Invalid OCIL BADGE sampling weights')
            if weights.sum() <= 0:
                probabilities_for_sampling = np.full(len(available), 1.0 / len(available))
            else:
                probabilities_for_sampling = weights / weights.sum()
            if guided:
                probabilities_for_sampling = (
                    (1.0 - self.exploration) * probabilities_for_sampling
                    + self.exploration / len(available)
                )
            chosen = int(np.random.choice(available, p=probabilities_for_sampling))
            selected.append(chosen)
            centers.append(((residual[chosen], residual_norm[chosen]),
                            (embeddings[chosen], embedding_norm[chosen])))
        return np.asarray(selected, dtype=np.int64)

    @torch.no_grad()
    def query(self, n):
        if n < 0 or n > int((~self.idxs_lb).sum()):
            raise ValueError('Invalid query size')
        if n == 0:
            return np.array([], dtype=int)
        indices, features, embeddings, probabilities = self.build_features(
            self.args['nEnd']
        )
        guided = (self.completed_rounds >= self.warmup_rounds
                  and self.update_count > 0)
        scores = np.zeros(len(indices), dtype=np.float64)
        if guided:
            predicted_scores = self.improvement_classifier.predict(
                features.to(self.device)
            )
            scores = predicted_scores.detach().cpu().numpy().astype(np.float64)
            if not np.isfinite(scores).all():
                raise FloatingPointError('Non-finite OCIL improvement probabilities')

        selected_offsets = self._badge_select(
            probabilities.numpy(), embeddings.numpy(), scores, n, guided
        )
        selected_indices = indices[selected_offsets]
        self.pending_snapshot = {
            'indices': selected_indices.copy(),
            'embeddings': embeddings[selected_offsets].detach().clone(),
            'probabilities': probabilities[selected_offsets].detach().clone(),
            'features': features[selected_offsets].detach().clone(),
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
                loss = F.binary_cross_entropy_with_logits(
                    logits, targets[batch_indices]
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite OCIL classifier loss')
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
        self.improvement_classifier.eval()
        self.update_count += 1
        return float(np.mean(losses))

    def observe(self, queried_indices, true_labels, round_index=None):
        if self.pending_snapshot is None:
            raise RuntimeError('OCIL observe called without a pending query snapshot')
        queried_indices = np.asarray(queried_indices)
        if not np.array_equal(queried_indices, self.pending_snapshot['indices']):
            raise ValueError('Observed indices do not match the pending OCIL query')
        labels = torch.as_tensor(true_labels, dtype=torch.long).reshape(-1)
        if len(labels) != len(queried_indices):
            raise ValueError('Observed labels do not match the queried batch size')
        utilities, targets = compute_improvement_targets(
            self.pending_snapshot['embeddings'],
            self.pending_snapshot['probabilities'],
            labels,
            mode=self.target_mode,
        )
        details = {
            'round': self.completed_rounds + 1 if round_index is None else int(round_index),
            'selected_indices': queried_indices.tolist(),
            'target_mode': self.target_mode,
            'utility_mean': None,
            'positive_fraction': None,
            'classifier_loss': None,
            'training_skipped': True,
        }
        if utilities is not None:
            details['utility_mean'] = float(utilities.mean())
            if not torch.equal(utilities, utilities[0].expand_as(utilities)):
                self.replay.add(
                    self.pending_snapshot['features'], targets, utilities,
                    details['round'],
                )
                details['positive_fraction'] = float(targets.mean())
                details['classifier_loss'] = self.update_improvement_classifier()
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
        }

    def load_state_dict(self, state):
        if state.get('version') != self.VERSION:
            raise ValueError('Incompatible OCIL checkpoint version')
        self.improvement_classifier.load_state_dict(state['classifier'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.replay.load_state_dict(state['replay'])
        self.completed_rounds = int(state['completed_rounds'])
        self.update_count = int(state['update_count'])
        if self.completed_rounds < 0 or self.update_count < 0:
            raise ValueError('Invalid OCIL checkpoint counters')
        self.pending_snapshot = None
