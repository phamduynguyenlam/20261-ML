"""Small DECAL pilot: continuous validation utility and KL-limited p0*c."""
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .conditional_improvement import ConditionalImprovementStrategy


class RidgeScoreNet(torch.nn.Module):
    """Inference wrapper for a ridge regressor fitted to replay features."""

    def __init__(self, input_dim):
        super().__init__()
        self.register_buffer('mean', torch.zeros(input_dim))
        self.register_buffer('scale', torch.ones(input_dim))
        self.register_buffer('coef', torch.zeros(input_dim))
        self.register_buffer('intercept', torch.zeros(()))

    def forward(self, features):
        return ((features - self.mean) / self.scale) @ self.coef + self.intercept


def kl_limited_tilt(prior, scores, target_kl, exploration=0.0):
    """Return q proportional to p0*exp(scale*score), with a KL cap.

    The final exploration mixture is with p0, so the candidate support stays
    unchanged and the policy remains a positive reweighting of p0.
    """
    p0 = np.asarray(prior, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if (p0.ndim != 1 or values.shape != p0.shape or len(p0) == 0
            or not np.isfinite(p0).all() or not np.isfinite(values).all()
            or (p0 <= 0).any() or target_kl < 0
            or not 0 <= exploration <= 1):
        raise ValueError('Invalid KL tilt inputs')
    p0 = p0 / p0.sum()
    if target_kl == 0 or np.std(values) < 1e-10:
        return p0.copy(), 0.0, 0.0, 0.0
    centered = (values - np.dot(p0, values)) / np.std(values)
    log_prior = np.log(p0)

    def tilted(scale):
        logits = log_prior + scale * centered
        weights = np.exp(logits - logits.max())
        q = weights / weights.sum()
        kl = float(np.dot(q, np.log(np.maximum(q, 1e-300)) - log_prior))
        return q, kl

    low, high = 0.0, 1.0
    for _ in range(16):
        _, kl = tilted(high)
        if kl >= target_kl:
            break
        high *= 2
    for _ in range(40):
        mid = (low + high) / 2
        _, kl = tilted(mid)
        if kl < target_kl:
            low = mid
        else:
            high = mid
    scale = (low + high) / 2
    q_tilt, _ = tilted(scale)
    q = (1 - exploration) * q_tilt + exploration * p0
    kl = float(np.dot(q, np.log(np.maximum(q, 1e-300)) - log_prior))
    tv = float(np.abs(q - p0).sum() / 2)
    return q, kl, tv, scale


class PriorAdvantageStrategy(ConditionalImprovementStrategy):
    VERSION = 'decal-prior-advantage-v1'
    RIDGE_VERSION = 'decal-prior-advantage-ridge-v1'
    DIVERSE_VERSION = 'decal-prior-advantage-diverse-v1'

    def __init__(self, X, Y, idxs_lb, net, handler, args):
        if (args.get('ocil_objective') != 'regression'
                or args.get('ocil_utility') != 'single-step-validation'
                or args.get('ocil_prior') != 'entropy'):
            raise ValueError('Prior advantage needs regression, single-step-validation, entropy')
        if len(args.get('adv_validation_y', [])) == 0:
            raise ValueError('Prior advantage needs a disjoint labeled validation set')
        super().__init__(X, Y, idxs_lb, net, handler, args)
        self.scorer = args.get('adv_scorer', 'mlp')
        if self.scorer not in ('mlp', 'ridge'):
            raise ValueError('Prior advantage scorer must be mlp or ridge')
        self.diversity_gamma = float(args.get('adv_diversity_gamma', 0.0))
        if not np.isfinite(self.diversity_gamma) or self.diversity_gamma < 0:
            raise ValueError('Diversity gamma must be finite and nonnegative')
        self.version = (self.DIVERSE_VERSION if self.diversity_gamma > 0
                        else self.RIDGE_VERSION if self.scorer == 'ridge'
                        else self.VERSION)
        if self.scorer == 'ridge':
            self.improvement_classifier = RidgeScoreNet(self.input_dim).to(self.device)
        self.validation_x = args['adv_validation_x']
        self.validation_y = torch.as_tensor(args['adv_validation_y']).long()
        self.target_kl = float(args['adv_target_kl'])

    def update_improvement_classifier(self):
        if self.scorer != 'ridge':
            return super().update_improvement_classifier()
        features, targets = self.replay.tensors()
        x = features.detach().cpu().numpy()
        y = targets.detach().cpu().numpy()
        scaler = StandardScaler().fit(x)
        design = scaler.transform(x)
        ridge = Ridge(alpha=10.0).fit(design, y)
        with torch.no_grad():
            self.improvement_classifier.mean.copy_(
                torch.as_tensor(scaler.mean_, device=self.device))
            self.improvement_classifier.scale.copy_(
                torch.as_tensor(scaler.scale_, device=self.device))
            self.improvement_classifier.coef.copy_(
                torch.as_tensor(ridge.coef_, device=self.device))
            self.improvement_classifier.intercept.copy_(
                torch.as_tensor(ridge.intercept_, device=self.device))
        self.update_count += 1
        return float(np.mean((ridge.predict(design) - y) ** 2))

    def build_features(self, total_budget):
        result = list(super().build_features(total_budget))
        dummy = torch.zeros(len(self.validation_y), dtype=torch.long)
        embeddings, probabilities = self.get_embedding(
            self.validation_x, dummy, return_probs=True)
        result[-3:] = [embeddings.float(), probabilities.float(),
                       self.validation_y]
        return tuple(result)

    def _scores_from_outputs(self, outputs):
        return outputs, outputs.sigmoid()

    def _select_with_prior(self, probabilities, embeddings, entropy, scores, n, guided):
        del probabilities
        prior = np.maximum(np.asarray(entropy, dtype=np.float64), 0) + 1e-6
        prior /= prior.sum()
        if guided and self.diversity_gamma > 0:
            embeddings = np.asarray(embeddings, dtype=np.float64)
            unit = embeddings / np.maximum(
                np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
            base_scores = np.asarray(scores, dtype=np.float64)
            score_std = base_scores.std()
            base_scores = ((base_scores - np.dot(prior, base_scores)) / score_std
                           if score_std > 1e-10 else np.zeros_like(base_scores))
            available = np.arange(len(prior))
            selected = []
            closest = None
            divergences = []
            distances = []
            scales = []
            for _ in range(n):
                if closest is None or np.std(closest[available]) < 1e-10:
                    combined = base_scores
                else:
                    diversity = (closest - np.dot(prior, closest)) / np.std(closest)
                    combined = base_scores - self.diversity_gamma * diversity
                q, kl, tv, scale = kl_limited_tilt(
                    prior, combined, self.target_kl, self.exploration)
                weights = q[available]
                chosen = int(np.random.choice(available, p=weights / weights.sum()))
                selected.append(chosen)
                available = available[available != chosen]
                similarity = unit @ unit[chosen]
                closest = (similarity if closest is None
                           else np.maximum(closest, similarity))
                divergences.append(kl)
                distances.append(tv)
                scales.append(scale)
            return np.asarray(selected, dtype=np.int64), {
                'candidate_pool_size': len(prior),
                'selection_roles': None,
                'prior_kl': float(np.mean(divergences)),
                'prior_tv': float(np.mean(distances)),
                'tilt_scale': float(np.mean(scales)),
            }
        if guided:
            q, kl, tv, scale = kl_limited_tilt(
                prior, scores, self.target_kl, self.exploration)
        else:
            q, kl, tv, scale = prior, 0.0, 0.0, 0.0
        available = np.arange(len(prior))
        selected = []
        for _ in range(n):
            weights = q[available]
            chosen = int(np.random.choice(available, p=weights / weights.sum()))
            selected.append(chosen)
            available = available[available != chosen]
        return np.asarray(selected, dtype=np.int64), {
            'candidate_pool_size': len(prior),
            'selection_roles': None,
            'prior_kl': kl,
            'prior_tv': tv,
            'tilt_scale': scale,
        }

    def observe(self, *args, **kwargs):
        snapshot = self.pending_snapshot
        details = super().observe(*args, **kwargs)
        for key in ('prior_kl', 'prior_tv', 'tilt_scale'):
            details[key] = snapshot[key]
        return details
