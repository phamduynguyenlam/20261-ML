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
    compute_sequential_prefix_utilities,
    improvement_targets_from_utilities,
    standardize_regression_utilities,
)
from .badge_sampling import distance
from .strategy import Strategy


class ConditionalImprovementStrategy(Strategy):
    VERSION = 'decal-full-batch-loo-v1'
    SEQUENTIAL_VERSION = 'decal-sequential-prefix-gradient-summary-v1'

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.prior = args.get('ocil_prior', 'entropy')
        self.top_k = args.get('ocil_top_k', 100)
        self.objective = args.get('ocil_objective', 'classification')
        if self.objective not in ('classification', 'regression'):
            raise ValueError(f'Unsupported DECAL objective: {self.objective}')
        self.utility_mode = args.get('ocil_utility', 'full-batch-loo')
        self.batch_context = args.get('ocil_batch_context', 'none')
        self.reference_mode = args.get('ocil_reference', 'archive')
        self.observe_per_query = args.get('ocil_observe_per_query', False)
        if self.observe_per_query and (self.reference_mode != 'archive' or
                                       self.utility_mode != 'sequential-prefix'):
            raise ValueError('Per-query oracle requires sequential-prefix archive')
        self.future_rounds = int(args.get('ocil_future_rounds', 3))
        self.history_states = int(args.get('ocil_history_states', 3))
        if self.reference_mode not in ('archive', 'future', 'historical-cross') or self.future_rounds < 1 or self.history_states < 1:
            raise ValueError('Invalid DECAL reference configuration')
        if self.reference_mode != 'archive' and self.utility_mode != 'sequential-prefix':
            raise ValueError('Alternative reference requires sequential-prefix utility')
        if ((self.utility_mode, self.batch_context) not in
                (('full-batch-loo', 'none'),
                 ('sequential-prefix', 'gradient-summary'))):
            raise ValueError('Invalid DECAL utility/batch-context combination')
        if (self.utility_mode == 'sequential-prefix'
                and (self.objective != 'classification'
                     or args.get('ocil_target', 'sign') != 'sign')):
            raise ValueError('Sequential DECAL requires classification and sign targets')
        self.version = (self.SEQUENTIAL_VERSION if self.utility_mode == 'sequential-prefix'
                        else self.VERSION)
        if self.reference_mode == 'future':
            self.version = 'decal-sequential-future-v1'
        elif self.reference_mode == 'historical-cross':
            self.version = 'decal-sequential-historical-cross-v1'
        if self.observe_per_query:
            self.version = 'decal-sequential-per-query-oracle-v1'
        self.target_mode = args.get('ocil_target', 'sign')
        self.warmup_rounds = args['ocil_warmup_rounds']
        self.use_labeled_distance = bool(args['ocil_use_labeled_distance'])
        self.floor = args['ocil_floor']
        self.exploration = args['ocil_exploration']
        self.guidance_power = args.get('ocil_guidance_power', 1.0)
        self.virtual_learning_rate = args.get('ocil_virtual_lr', 0.01)
        self.virtual_steps = int(args.get('ocil_virtual_steps', 1))
        if self.virtual_steps < 1 or (self.virtual_steps > 1 and self.utility_mode != 'sequential-prefix'):
            raise ValueError('Multiple virtual steps require sequential-prefix utility')
        self.epochs = args['ocil_epochs']
        self.minibatch = args['ocil_minibatch']
        self.learning_rate = args['ocil_lr']
        self.static_dim = 2 * self.n_classes + (9 if self.use_labeled_distance else 8)
        self.input_dim = self.static_dim + (4 if self.batch_context == 'gradient-summary' else 0)
        self.improvement_classifier = ImprovementClassifier(
            self.input_dim, hidden=args['ocil_hidden']
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.improvement_classifier.parameters(), lr=self.learning_rate
        )
        self.replay = ImprovementReplayBuffer(
            args['ocil_replay_size'],
            version=('ocil-replay-per-query-oracle-v1' if self.observe_per_query
                     else 'ocil-replay-historical-cross-v1' if self.reference_mode == 'historical-cross'
                     else 'ocil-replay-sequential-future-v1' if self.reference_mode == 'future'
                     else 'ocil-replay-sequential-prefix-v1'
                     if self.utility_mode == 'sequential-prefix' else None),
        )
        self.completed_rounds = 0
        self.update_count = 0
        self.regression_round_count = 0
        self.regression_skipped_rounds = 0
        self.pending_snapshot = None
        self.pending_targets = []
        self.historical_snapshots = []
        self.revealed_batches = []
        self._latest_full_outputs = None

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
        if self.reference_mode == 'historical-cross':
            self._latest_full_outputs = (embeddings.clone(), probabilities.clone())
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
        if features.shape[1] != self.static_dim or not torch.isfinite(features).all():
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

    def _sequential_context(self, static_features, residual, embeddings, selected, batch_size):
        count = len(static_features)
        context = static_features.new_zeros((count, 4))
        context[:, 0] = len(selected) / batch_size
        if selected:
            residual_unit = F.normalize(residual, p=2, dim=1)
            embedding_unit = F.normalize(embeddings, p=2, dim=1)
            cosine = ((residual_unit @ residual_unit[selected].T)
                      * (embedding_unit @ embedding_unit[selected].T)).clamp(-1, 1)
            context[:, 1] = 1.0  # has_selected
            context[:, 2] = (2 - 2 * cosine.max(dim=1).values).clamp_min(0).sqrt()
            context[:, 3] = cosine.mean(dim=1)
        return torch.cat((static_features, context), dim=1)

    @torch.no_grad()
    def _select_sequential(self, static_features, embeddings, probabilities, n, guided,
                           oracle=None, pool_indices=None):
        count = len(static_features)
        entropy = -torch.special.xlogy(probabilities, probabilities).sum(1).numpy()
        pseudo_labels = probabilities.argmax(dim=1)
        residual = probabilities.clone()
        residual[torch.arange(count), pseudo_labels] -= 1
        gradient_norm_squared = (residual.square().sum(1)
                                 * embeddings.square().sum(1)).numpy().astype(np.float64)
        residual_unit = F.normalize(residual, p=2, dim=1)
        embedding_unit = F.normalize(embeddings, p=2, dim=1)
        max_cosine = torch.full((count,), -torch.inf, dtype=embeddings.dtype)
        sum_cosine = torch.zeros(count, dtype=embeddings.dtype)
        badge_min_squared = np.full(count, np.inf)
        selected, selected_features, selected_scores, selected_outputs = [], [], [], []
        roles = []
        observed_labels = []
        scoring_seconds = 0.0
        candidate_pool_size = (min(self.top_k, count)
                               if self.prior == 'entropy-topk' and guided else count)
        exploitation_quota = (math.floor((1 - self.exploration) * n)
                              if self.prior == 'entropy-topk' and guided else 0)
        top_candidates = (np.argsort(-entropy, kind='stable')[:candidate_pool_size]
                          if self.prior == 'entropy-topk' and guided else None)
        self.improvement_classifier.eval()
        for _ in range(n):
            scored_at = time.perf_counter()
            batch_context = static_features.new_zeros((count, 4))
            batch_context[:, 0] = len(selected) / n
            if selected:
                batch_context[:, 1] = 1
                batch_context[:, 2] = (2 - 2 * max_cosine).clamp_min(0).sqrt()
                batch_context[:, 3] = sum_cosine / len(selected)
            context = torch.cat((static_features, batch_context), dim=1)
            outputs = self.improvement_classifier(context.to(self.device)).detach()
            if not torch.isfinite(outputs).all():
                raise FloatingPointError('Non-finite sequential DECAL scores')
            selection_scores, guidance_scores = self._scores_from_outputs(outputs)
            scoring_seconds += time.perf_counter() - scored_at
            scores = selection_scores.cpu().numpy().astype(np.float64)
            guidance = guidance_scores.cpu().numpy().astype(np.float64)
            available_mask = np.ones(count, dtype=bool)
            available_mask[selected] = False
            available = np.flatnonzero(available_mask)
            if self.prior == 'entropy-topk' and guided and len(selected) < exploitation_quota:
                candidates = top_candidates[available_mask[top_candidates]]
                chosen = int(candidates[np.argmax(scores[candidates])])
                role = 'exploitation'
            else:
                if self.prior == 'uniform':
                    weights = np.ones(len(available), dtype=np.float64)
                elif self.prior in ('entropy', 'entropy-topk'):
                    weights = entropy[available].astype(np.float64)
                else:  # BADGE: gradient norm squared at the first step, then D_i(S)^2.
                    if selected:
                        weights = badge_min_squared[available].copy()
                    else:
                        weights = gradient_norm_squared[available].copy()
                if guided:
                    weights *= np.power(
                        self.floor + (1 - self.floor) * guidance[available],
                        self.guidance_power,
                    )
                if not np.isfinite(weights).all() or (weights < 0).any():
                    raise FloatingPointError('Invalid sequential DECAL prior weights')
                total = weights.sum()
                probabilities_draw = (weights / total if total > 0
                                      else np.full(len(available), 1 / len(available)))
                if guided:
                    probabilities_draw = ((1 - self.exploration) * probabilities_draw
                                          + self.exploration / len(available))
                chosen = int(np.random.choice(available, p=probabilities_draw))
                role = 'exploration' if self.prior == 'entropy-topk' else None
            selected_features.append(context[chosen].detach().cpu().clone())
            selected_scores.append(float(guidance[chosen]))
            selected_outputs.append(float(outputs[chosen].cpu()))
            selected.append(chosen)
            roles.append(role)
            selected_residual = residual[chosen]
            if oracle is not None:
                label = int(oracle(int(pool_indices[chosen])))
                if not 0 <= label < probabilities.shape[1]:
                    raise ValueError('Oracle label outside class range')
                observed_labels.append(label)
                selected_residual = probabilities[chosen].clone()
                selected_residual[label] -= 1
            selected_unit = F.normalize(selected_residual, dim=0)
            cosine = ((residual_unit @ selected_unit) *
                      (embedding_unit @ embedding_unit[chosen])).clamp(-1, 1)
            max_cosine = torch.maximum(max_cosine, cosine)
            sum_cosine += cosine
            if self.prior == 'badge':
                dot = ((residual @ selected_residual) *
                       (embeddings @ embeddings[chosen])).numpy()
                selected_norm = float(selected_residual.square().sum() * embeddings[chosen].square().sum())
                squared = gradient_norm_squared + selected_norm - 2 * dot
                badge_min_squared = np.minimum(badge_min_squared, np.maximum(squared, 0))
        return np.asarray(selected, dtype=np.int64), {
            'features': torch.stack(selected_features),
            'guidance_scores': torch.tensor(selected_scores, dtype=torch.float32),
            'predicted_outputs': torch.tensor(selected_outputs, dtype=torch.float32),
            'candidate_pool_size': candidate_pool_size,
            'selection_roles': (np.asarray(roles, dtype='<U12')
                                if self.prior == 'entropy-topk' else None),
            'scoring_seconds': scoring_seconds,
            'observed_labels': observed_labels,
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
    def query(self, n, oracle=None):
        if self.observe_per_query != (oracle is not None):
            raise ValueError('Oracle callback must match observe-per-query mode')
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
        entropy = -torch.special.xlogy(probabilities, probabilities).sum(1)
        if self.utility_mode == 'sequential-prefix':
            selected_offsets, selection_details = self._select_sequential(
                features, embeddings, probabilities, n, guided,
                oracle=oracle, pool_indices=indices,
            )
            selected_features = selection_details.pop('features')
            selected_scores = selection_details.pop('guidance_scores')
            selected_outputs = selection_details.pop('predicted_outputs')
        else:
            predicted_outputs = self.improvement_classifier(
                features.to(self.device)
            ).detach()
            if not torch.isfinite(predicted_outputs).all():
                raise FloatingPointError('Non-finite DECAL acquisition outputs')
            selection_scores, guidance_scores = self._scores_from_outputs(predicted_outputs)
            selection_scores = selection_scores.cpu().numpy().astype(np.float64)
            guidance_scores = guidance_scores.cpu().numpy().astype(np.float64)
            scores = selection_scores if guided else np.zeros(len(indices), dtype=np.float64)
            selected_offsets, selection_details = self._select_with_prior(
                probabilities.numpy(), embeddings.numpy(),
                entropy.detach().cpu().numpy().astype(np.float64),
                scores, n, guided,
            )
            selected_features = features[selected_offsets].detach().clone()
            selected_scores = torch.as_tensor(
                guidance_scores[selected_offsets], dtype=torch.float32
            )
            selected_outputs = predicted_outputs[selected_offsets].detach().cpu()
        selected_indices = indices[selected_offsets]
        self.pending_snapshot = {
            'indices': selected_indices.copy(),
            'embeddings': embeddings[selected_offsets].detach().clone(),
            'probabilities': probabilities[selected_offsets].detach().clone(),
            'features': selected_features,
            'classifier_scores': selected_scores,
            'guidance_scores': selected_scores,
            'predicted_utilities': (
                selected_outputs.detach().clone()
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
        if self.reference_mode == 'future':
            self.pending_snapshot.update(pool_indices=indices.copy(),
                pool_embeddings=embeddings.detach().cpu().clone(),
                pool_probabilities=probabilities.detach().cpu().clone())
        elif self.reference_mode == 'historical-cross':
            full_embeddings, full_probabilities = self._latest_full_outputs
            self.pending_snapshot.update(pool_indices=indices.copy(),
                pool_static_features=features.detach().cpu().clone(),
                pool_embeddings=embeddings.detach().cpu().clone(),
                pool_probabilities=probabilities.detach().cpu().clone(),
                labeled_indices=np.flatnonzero(self.idxs_lb).copy())
            self.pending_snapshot['acquisition_classifier'] = {
                key: value.detach().cpu().clone()
                for key, value in self.improvement_classifier.state_dict().items()}
            self._latest_full_outputs = None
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
        if getattr(self, 'observe_per_query', False) and labels.tolist() != self.pending_snapshot['observed_labels']:
            raise ValueError('End-of-round labels differ from per-query oracle')
        if getattr(self, 'reference_mode', 'archive') == 'future':
            return self._observe_future(queried_indices, labels, round_index)
        if getattr(self, 'reference_mode', 'archive') == 'historical-cross':
            return self._observe_historical_cross(queried_indices, labels, round_index)
        contribution_started = time.perf_counter()
        utility_args = (
            self.pending_snapshot['embeddings'],
            self.pending_snapshot['probabilities'], labels,
            self.pending_snapshot['reference_embeddings'],
            self.pending_snapshot['reference_probabilities'],
            self.pending_snapshot['reference_labels'],
        )
        if self.utility_mode == 'sequential-prefix':
            head = (getattr(self.clf, 'linear', None)
                    or getattr(self.clf, 'classifier', None)
                    or getattr(self.clf, 'lm', None))
            if head is None or not isinstance(head, torch.nn.Linear):
                raise ValueError('Sequential DECAL needs a linear classifier head')
            utilities = compute_sequential_prefix_utilities(
                *utility_args, learning_rate=self.virtual_learning_rate,
                head_has_bias=head.bias is not None, steps=self.virtual_steps,
            )
        else:
            utilities = compute_full_batch_loo_utilities(
                *utility_args, learning_rate=self.virtual_learning_rate,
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
            'virtual_steps': getattr(self, 'virtual_steps', 1),
            'batch_context': getattr(self, 'batch_context', 'none'),
            'observe_per_query': getattr(self, 'observe_per_query', False),
            'scoring_seconds': self.pending_snapshot.get('scoring_seconds'),
            'position_pre_update_auroc': None,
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
            if self.utility_mode == 'sequential-prefix':
                position_aurocs = []
                for position in range(len(targets)):
                    past_scores = []
                    past_targets = []
                    for entry in self.replay.entries:
                        if entry.get('position') == position:
                            past_scores.append(float(entry['score']))
                            past_targets.append(int(entry['target']))
                    past_scores.append(float(classifier_scores[position]))
                    past_targets.append(int(utilities[position] > 0))
                    position_aurocs.append(
                        float(roc_auc_score(past_targets, past_scores))
                        if len(set(past_targets)) == 2 else None
                    )
                details['position_pre_update_auroc'] = position_aurocs
                defined = [value for value in position_aurocs if value is not None]
                details['position_pre_update_auroc_mean'] = (
                    float(np.mean(defined)) if defined else None
                )
            should_train = (self.utility_mode == 'sequential-prefix' or (
                not (self.objective == 'regression'
                     and float(utility_standard_deviation) < 1e-8)
                and (self.objective == 'regression'
                     or not torch.equal(utilities, utilities[0].expand_as(utilities)))))
            if should_train:
                self.replay.add(
                    self.pending_snapshot['features'], targets, utilities,
                    details['round'],
                    scores=(classifier_scores if self.utility_mode == 'sequential-prefix'
                            else None),
                )
                details['classifier_loss'] = self.update_improvement_classifier()
                if self.objective == 'regression':
                    details['regression_training_loss'] = details['classifier_loss']
                details['training_skipped'] = False
        self.pending_snapshot = None
        self.completed_rounds += 1
        return details

    def _observe_future(self, queried_indices, labels, round_index):
        current_round = self.completed_rounds + 1 if round_index is None else int(round_index)
        completed = []
        remaining = []
        for record in self.pending_targets:
            offsets = np.searchsorted(record['pool_indices'], queried_indices)
            if (np.any(offsets >= len(record['pool_indices'])) or
                    not np.array_equal(record['pool_indices'][offsets], queried_indices) or
                    np.intersect1d(record['indices'], queried_indices).size):
                raise ValueError('Future reference must be in the origin pool and disjoint from origin batch')
            record['future_indices'].append(queried_indices.copy())
            record['future_labels'].append(labels.detach().cpu().clone())
            if len(record['future_indices']) < self.future_rounds:
                remaining.append(record)
                continue
            future_indices = np.concatenate(record['future_indices'])
            future_labels = torch.cat(record['future_labels'])
            if len(np.unique(future_indices)) != len(future_indices):
                raise ValueError('Duplicate future reference indices')
            offsets = np.searchsorted(record['pool_indices'], future_indices)
            started = time.perf_counter()
            utilities = compute_sequential_prefix_utilities(
                record['embeddings'], record['probabilities'], record['labels'],
                record['pool_embeddings'][offsets], record['pool_probabilities'][offsets],
                future_labels, learning_rate=self.virtual_learning_rate,
                head_has_bias=record['head_has_bias'], steps=self.virtual_steps)
            targets = (utilities > 0).float()
            scores = record['classifier_scores'].numpy()
            auroc = (float(roc_auc_score(targets.numpy(), scores))
                     if torch.unique(targets).numel() == 2 else None)
            self.replay.add(record['features'], targets, utilities, record['origin_round'],
                            scores=record['classifier_scores'])
            loss = self.update_improvement_classifier()
            completed.append(dict(origin_round=record['origin_round'], target_round=current_round,
                future_reference_size=len(future_labels), positive_fraction=float(targets.mean()),
                pre_update_auroc=auroc, utility_mean=float(utilities.mean()),
                utility_std=float(utilities.std(unbiased=False)), classifier_loss=loss,
                contribution_seconds=time.perf_counter() - started,
                utilities=utilities.tolist(), targets=targets.tolist(),
                reference_indices=future_indices.tolist()))
        snapshot = self.pending_snapshot
        head = (getattr(self.clf, 'linear', None) or getattr(self.clf, 'classifier', None)
                or getattr(self.clf, 'lm', None))
        if not isinstance(head, torch.nn.Linear):
            raise ValueError('Future DECAL requires a linear classifier head')
        snapshot.update(origin_round=current_round, labels=labels.detach().cpu().clone(),
                        head_has_bias=head.bias is not None, future_indices=[], future_labels=[])
        remaining.append(snapshot)
        self.pending_targets = remaining
        self.pending_snapshot = None
        self.completed_rounds += 1
        latest = completed[-1] if completed else {}
        return dict(round=current_round, selected_indices=queried_indices.tolist(),
                    prior=self.prior, utility_mode=self.utility_mode,
                    batch_context=self.batch_context, reference_mode='future',
                    scoring_seconds=snapshot.get('scoring_seconds'),
                    pending_target_count=len(remaining), completed_targets=completed,
                    origin_round=latest.get('origin_round'), target_round=latest.get('target_round'),
                    future_reference_size=latest.get('future_reference_size'),
                    positive_fraction=latest.get('positive_fraction'),
                    positive_utility_fraction=latest.get('positive_fraction'),
                    pre_update_auroc=latest.get('pre_update_auroc'),
                    utility_mean=latest.get('utility_mean'), utility_std=latest.get('utility_std'),
                    classifier_loss=latest.get('classifier_loss'),
                    training_skipped=not completed)

    def _observe_historical_cross(self, queried_indices, labels, round_index):
        current_round = self.completed_rounds + 1 if round_index is None else int(round_index)
        completed = []
        for snapshot in reversed(self.historical_snapshots):
            state_round = snapshot['state_round']
            if state_round > current_round - 2:
                continue
            if len(completed) >= self.history_states:
                break
            started = time.perf_counter()
            pool_indices = snapshot['pool_indices']
            offsets = np.searchsorted(pool_indices, queried_indices)
            if (np.any(offsets >= len(pool_indices)) or
                    not np.array_equal(pool_indices[offsets], queried_indices) or
                    np.intersect1d(snapshot['labeled_indices'], queried_indices).size):
                raise ValueError('Historical query was labeled or absent at the old state')
            batches = [batch for batch in self.revealed_batches
                       if state_round < batch['round'] < current_round]
            if len(batches) != current_round - state_round - 1:
                raise ValueError('Missing historical reference batch')
            reference_indices = np.concatenate([batch['indices'] for batch in batches])
            reference_labels = torch.cat([batch['labels'] for batch in batches])
            if (np.intersect1d(reference_indices, queried_indices).size or
                    np.intersect1d(reference_indices, snapshot['labeled_indices']).size or
                    len(np.unique(reference_indices)) != len(reference_indices)):
                raise ValueError('Historical reference overlaps labeled/query examples')
            reference_offsets = np.searchsorted(pool_indices, reference_indices)
            if (np.any(reference_offsets >= len(pool_indices)) or
                    not np.array_equal(pool_indices[reference_offsets], reference_indices)):
                raise ValueError('Historical reference absent from old unlabeled pool')
            embeddings = snapshot['pool_embeddings'][offsets]
            probabilities = snapshot['pool_probabilities'][offsets]
            residual = probabilities.clone()
            residual[torch.arange(len(labels)), probabilities.argmax(1)] -= 1
            features = torch.stack([
                self._sequential_context(snapshot['pool_static_features'][offsets],
                                         residual, embeddings, list(range(position)),
                                         len(labels))[position]
                for position in range(len(labels))])
            utilities = compute_sequential_prefix_utilities(
                embeddings, probabilities, labels,
                snapshot['pool_embeddings'][reference_offsets],
                snapshot['pool_probabilities'][reference_offsets], reference_labels,
                learning_rate=self.virtual_learning_rate,
                head_has_bias=snapshot['head_has_bias'], steps=self.virtual_steps)
            targets = (utilities > 0).float()
            with torch.no_grad():
                old_logits = torch.func.functional_call(
                    self.improvement_classifier,
                    {key: value.to(self.device) for key, value in
                     snapshot['acquisition_classifier'].items()},
                    (features.to(self.device),))
                scores = old_logits.sigmoid().cpu()
            auc = (float(roc_auc_score(targets.numpy(), scores.numpy()))
                   if torch.unique(targets).numel() == 2 else None)
            self.replay.add(features, targets, utilities, current_round, scores=scores)
            completed.append(dict(state_round=state_round, query_round=current_round,
                reference_size=len(reference_labels), target_positive_rate=float(targets.mean()),
                utility_mean=float(utilities.mean()),
                utility_std=float(utilities.std(unbiased=False)), pre_update_auroc=auc,
                target_seconds=time.perf_counter() - started,
                reference_indices=reference_indices.tolist(),
                queried_indices=queried_indices.tolist(), utilities=utilities.tolist(),
                targets=targets.tolist()))
        classifier_loss = self.update_improvement_classifier() if completed else None
        snapshot = self.pending_snapshot
        head = (getattr(self.clf, 'linear', None) or getattr(self.clf, 'classifier', None)
                or getattr(self.clf, 'lm', None))
        if not isinstance(head, torch.nn.Linear):
            raise ValueError('Historical DECAL requires a linear classifier head')
        snapshot.update(state_round=current_round, head_has_bias=head.bias is not None)
        self.historical_snapshots.append(snapshot)
        self.historical_snapshots = self.historical_snapshots[-(self.history_states + 1):]
        self.revealed_batches.append(dict(round=current_round, indices=queried_indices.copy(),
                                          labels=labels.detach().cpu().clone()))
        self.pending_snapshot = None
        self.completed_rounds += 1
        return dict(round=current_round, selected_indices=queried_indices.tolist(),
                    utility_mode=self.utility_mode, reference_mode='historical-cross',
                    scoring_seconds=snapshot.get('scoring_seconds'),
                    completed_targets=completed, historical_state_count=len(self.historical_snapshots),
                    state_round=completed[0]['state_round'] if completed else None,
                    query_round=current_round, reference_size=completed[0]['reference_size'] if completed else None,
                    target_positive_rate=(float(np.mean([x['target_positive_rate'] for x in completed]))
                                          if completed else None),
                    pre_update_auroc=(float(np.mean([x['pre_update_auroc'] for x in completed
                                                    if x['pre_update_auroc'] is not None]))
                                      if any(x['pre_update_auroc'] is not None for x in completed) else None),
                    classifier_loss=classifier_loss, training_skipped=not completed)

    def state_dict(self):
        state = {
            'version': self.version,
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
        if self.reference_mode == 'future':
            state['pending_targets'] = self.pending_targets
            state['future_rounds'] = self.future_rounds
        elif self.reference_mode == 'historical-cross':
            state['historical_snapshots'] = self.historical_snapshots
            state['revealed_batches'] = self.revealed_batches
            state['history_states'] = self.history_states
        return state

    def load_state_dict(self, state):
        if state.get('version') != self.version:
            raise ValueError('Incompatible DECAL checkpoint version')
        if self.reference_mode == 'future':
            if 'pending_targets' not in state or state.get('future_rounds') != self.future_rounds:
                raise ValueError('Incompatible future DECAL target queue')
            self.pending_targets = state['pending_targets']
        elif self.reference_mode == 'historical-cross':
            if (state.get('history_states') != self.history_states or
                    'historical_snapshots' not in state or 'revealed_batches' not in state):
                raise ValueError('Incompatible historical DECAL checkpoint')
            self.historical_snapshots = state['historical_snapshots']
            self.revealed_batches = state['revealed_batches']
            if len(self.historical_snapshots) > self.history_states + 1:
                raise ValueError('Too many historical snapshots')
            for snapshot in self.historical_snapshots:
                pool = np.asarray(snapshot['pool_indices'])
                labeled = np.asarray(snapshot['labeled_indices'])
                if ('labels' in snapshot or np.intersect1d(pool, labeled).size or
                        np.any(np.diff(pool) <= 0) or
                        len(snapshot['pool_static_features']) != len(pool) or
                        len(snapshot['pool_embeddings']) != len(pool) or
                        len(snapshot['pool_probabilities']) != len(pool)):
                    raise ValueError('Historical snapshot contains labels or inconsistent pool')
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
