"""Batch proposals and detached contextual features for the reward bandit."""

import numpy as np
import torch
import torch.nn.functional as F

from experiment import acquisition_rng, validate_query
from .badge_sampling import BadgeSampling
from .bayesian_active_learning_disagreement_dropout import BALDDropout
from .core_set import CoreSet
from .random_sampling import RandomSampling
from .strategy import Strategy


class ContextualBanditStrategy(Strategy):
    ARM_NAMES = ('rand', 'bald', 'badge', 'coreset')
    ARM_RNG_STREAMS = {'rand': 1, 'bald': 2, 'badge': 3, 'coreset': 4}
    STATE_FEATURES = 7
    BATCH_FEATURES = 9
    FEATURE_DIM = STATE_FEATURES + BATCH_FEATURES
    RNG_STREAMS_PER_ROUND = 16

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super().__init__(X, Y, idxs_lb, net, handler, args)
        dummy_labels = torch.zeros(self.n_pool, dtype=torch.long)
        self.proposers = {
            'rand': RandomSampling(X, dummy_labels, idxs_lb.copy(), net, handler, args),
            'bald': BALDDropout(X, dummy_labels, idxs_lb.copy(), net, handler, args,
                                n_drop=args['n_drop']),
            'badge': BadgeSampling(X, dummy_labels, idxs_lb.copy(), net, handler, args),
            'coreset': CoreSet(X, dummy_labels, idxs_lb.copy(), net, handler, args),
        }

    def propose(self, n, seed, round_number, total_budget, labels_train,
                labels_val, latest_val_ce):
        if n < 1 or n > self.trainable_unlabeled_count:
            raise ValueError('Invalid contextual-bandit proposal size')
        indices = np.flatnonzero(~self.idxs_lb)
        candidates = {}
        for name in self.ARM_NAMES:
            proposer = self.proposers[name]
            proposer.update(self.idxs_lb.copy())
            proposer.clf = self.clf
            stream = (round_number * self.RNG_STREAMS_PER_ROUND
                      + self.ARM_RNG_STREAMS[name])
            with acquisition_rng(seed, stream):
                candidates[name] = validate_query(proposer.query(n), n, self.idxs_lb)

        dummy = torch.zeros(len(indices), dtype=torch.long)
        with torch.no_grad():
            embeddings = self.get_embedding(
                self.X[indices], dummy, return_probs=False
            ).detach().to(dtype=torch.float32)
        with acquisition_rng(
                seed,
                round_number * self.RNG_STREAMS_PER_ROUND + 6):
            mc_log_probs = self.predict_mc_log_probs(indices, self.args['n_drop'])
        mc_probs = mc_log_probs.detach().exp().to(dtype=torch.float32)
        mean_probs = mc_probs.mean(dim=1)

        log_classes = float(np.log(max(self.n_classes, 2)))
        predictive_entropy = self._entropy(mean_probs) / log_classes
        conditional_entropy = self._entropy(mc_probs).mean(dim=1) / log_classes
        bald_scores = predictive_entropy - conditional_entropy
        top_two = mean_probs.topk(k=2, dim=1).values
        margins = top_two[:, 0] - top_two[:, 1]

        normalized_embeddings = F.normalize(embeddings, p=2, dim=1)
        labeled_embeddings = self._labeled_embeddings(normalized_embeddings)
        labels = torch.as_tensor(self.Y, dtype=torch.long)[self.idxs_lb]
        class_counts = torch.bincount(labels, minlength=self.n_classes).to(torch.float32)
        class_probs = class_counts / class_counts.sum()
        class_entropy = float((self._entropy(class_probs.unsqueeze(0))[0] / log_classes).item())
        mean_pool_entropy = float(predictive_entropy.mean().item())
        if latest_val_ce is None:
            val_ce = 0.0
        else:
            val_ce = float(latest_val_ce)
            if not np.isfinite(val_ce):
                raise FloatingPointError('Non-finite previous validation cross-entropy')
        denom = max(int(total_budget), 1)
        state = np.asarray([
            min((labels_train + labels_val) / denom, 1.0),
            min(labels_train / denom, 1.0),
            min(labels_val / denom, 1.0),
            class_entropy,
            mean_pool_entropy,
            val_ce,
            float(labels_val > 0),
        ], dtype=np.float32)

        position_by_index = np.full(self.n_pool, -1, dtype=np.int64)
        position_by_index[indices] = np.arange(len(indices))
        feature_rows = []
        components = {}
        for name in self.ARM_NAMES:
            batch_positions = position_by_index[candidates[name]]
            batch_embeddings = normalized_embeddings[batch_positions]
            if len(labeled_embeddings):
                distance_to_labeled = torch.cdist(
                    batch_embeddings, labeled_embeddings
                ).min(dim=1).values.mean()
            else:
                distance_to_labeled = batch_embeddings.new_zeros(())
            if len(batch_embeddings) > 1:
                within_batch_distance = torch.pdist(batch_embeddings).mean()
            else:
                within_batch_distance = batch_embeddings.new_zeros(())
            batch_values = torch.stack([
                predictive_entropy[batch_positions].mean(),
                bald_scores[batch_positions].mean(),
                margins[batch_positions].mean(),
                distance_to_labeled,
                within_batch_distance,
            ]).detach().cpu().numpy().astype(np.float32)
            one_hot = np.zeros(len(self.ARM_NAMES), dtype=np.float32)
            one_hot[self.ARM_NAMES.index(name)] = 1.0
            feature_rows.append(np.concatenate((state, batch_values, one_hot)))
            components[name] = {
                'predictive_entropy': float(batch_values[0]),
                'bald_score': float(batch_values[1]),
                'prediction_margin': float(batch_values[2]),
                'distance_to_labeled': float(batch_values[3]),
                'within_batch_distance': float(batch_values[4]),
            }

        features = np.stack(feature_rows).astype(np.float32, copy=False)
        if not np.isfinite(features).all():
            raise FloatingPointError('Non-finite contextual-bandit features')
        return candidates, features, components

    @property
    def trainable_unlabeled_count(self):
        return int((~self.idxs_lb).sum())

    def _labeled_embeddings(self, normalized_embeddings):
        labeled = np.flatnonzero(self.idxs_lb)
        if len(labeled) == 0:
            return normalized_embeddings.new_empty((0, normalized_embeddings.shape[1]))
        # The embeddings passed here are for the unlabeled candidates only.
        labeled_dummy = torch.zeros(len(labeled), dtype=torch.long)
        return F.normalize(
            self.get_embedding(self.X[labeled], labeled_dummy).detach().to(torch.float32),
            p=2, dim=1,
        )

    @staticmethod
    def _entropy(probabilities):
        return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
