"""Detached classifier feature snapshots for direct neural batch acquisition."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from acquisition_policy import FeatureSnapshot
from .strategy import Strategy


class NeuralAcquisitionStrategy(Strategy):
    @property
    def point_feature_dim(self):
        return self.net.get_embedding_dim() + self.n_classes + 4

    @torch.no_grad()
    def build_detached_features(self, total_budget, labels_train, labels_val, latest_val_ce):
        indices = np.flatnonzero(~self.idxs_lb)
        if len(indices) == 0:
            raise ValueError('No unlabeled training candidates')
        # Dummy targets for the entire embedding pass, including unlabeled data.
        embeddings = self.get_embedding(self.X, torch.zeros(self.n_pool, dtype=torch.long))
        embeddings = F.normalize(embeddings.detach().float(), p=2, dim=1)
        candidates = embeddings[indices]
        log_probs = self.predict_mc_log_probs(indices, self.args['n_drop']).detach()
        probs = log_probs.exp()
        mean_probs = probs.mean(1)
        entropy = -torch.special.xlogy(mean_probs, mean_probs).sum(-1) / math.log(self.n_classes)
        conditional = -torch.special.xlogy(probs, probs).sum(-1).mean(1) / math.log(self.n_classes)
        bald = entropy - conditional
        top_two = mean_probs.topk(2, dim=1).values
        margin = top_two[:, 0] - top_two[:, 1]
        labeled = embeddings[self.idxs_lb]
        min_distance = torch.zeros(len(indices))
        if len(labeled):
            for start in range(0, len(indices), 256):
                chunk = candidates[start:start + 256]
                closest = torch.full((len(chunk),), torch.inf)
                for offset in range(0, len(labeled), 1024):
                    closest = torch.minimum(closest, torch.cdist(chunk, labeled[offset:offset + 1024]).min(1).values)
                min_distance[start:start + len(chunk)] = closest / 2
        features = torch.cat((candidates, mean_probs.float(), entropy.float()[:, None],
                              bald.float()[:, None], margin.float()[:, None], min_distance[:, None]), dim=1)
        # Only already-opened training labels enter the class distribution state.
        counts = torch.bincount(torch.as_tensor(self.Y)[self.idxs_lb].long(), minlength=self.n_classes).double()
        class_probs = counts / counts.sum()
        class_entropy = -torch.special.xlogy(class_probs, class_probs).sum() / math.log(self.n_classes)
        ce = 0.0 if latest_val_ce is None else float(latest_val_ce)
        if not math.isfinite(ce) or ce < 0:
            raise ValueError('Validation CE must be nonnegative and finite')
        denom = max(total_budget, 1)
        state = torch.tensor([(labels_train + labels_val) / denom, labels_train / denom,
                              labels_val / denom, float(class_entropy), float(entropy.mean()),
                              ce / (1 + ce), float(labels_val > 0)], dtype=torch.float32)
        if features.shape[1] != self.point_feature_dim or not torch.isfinite(features).all() or not torch.isfinite(state).all():
            raise FloatingPointError('Invalid acquisition feature snapshot')
        return FeatureSnapshot(indices.copy(), features.detach().clone(),
                               candidates.detach().clone(), state.detach().clone())
