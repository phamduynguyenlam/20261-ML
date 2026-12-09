"""Online neural acquisition with stepwise PPO-Clip and an EMA baseline."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass(frozen=True)
class FeatureSnapshot:
    indices: np.ndarray  # Strategy-local indices in the unlabeled train pool.
    features: torch.Tensor
    embeddings: torch.Tensor
    state: torch.Tensor


@dataclass(frozen=True)
class Trajectory:
    positions: tuple
    indices: np.ndarray
    log_probs: torch.Tensor
    policy_version: int


class AcquisitionPolicy:
    VERSION = 'neural-acquisition-ppo-clip-v2'
    STATE_DIM = 7

    def __init__(self, point_feature_dim, device='cpu', hidden=32,
                 learning_rate=0.0003, temperature=1.0, baseline_decay=0.9,
                 ppo_epochs=5, clip_eps=0.1, target_kl=0.01):
        if point_feature_dim < 1 or hidden < 1:
            raise ValueError('Feature and hidden dimensions must be positive')
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('Acquisition learning rate must be positive and finite')
        if not math.isfinite(temperature) or temperature <= 0 or not 0 <= baseline_decay < 1:
            raise ValueError('Invalid acquisition temperature/baseline decay')
        if (not isinstance(ppo_epochs, int) or ppo_epochs < 1 or not 0 < clip_eps < 1
                or not math.isfinite(target_kl) or target_kl <= 0):
            raise ValueError('Invalid PPO epochs/clip/target KL')
        self.device = torch.device(device)
        self.config = dict(point_feature_dim=point_feature_dim, hidden=hidden,
                           learning_rate=learning_rate, temperature=temperature,
                           baseline_decay=baseline_decay, ppo_epochs=ppo_epochs,
                           clip_eps=clip_eps, target_kl=target_kl)
        self.point_encoder = nn.Sequential(nn.Linear(point_feature_dim, hidden), nn.ReLU()).to(self.device)
        self.score_head = nn.Sequential(nn.Linear(hidden * 2 + self.STATE_DIM + 2, hidden),
                                        nn.ReLU(), nn.Linear(hidden, 1)).to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        self.baseline = 0.0
        self.update_count = 0
        self.optimizer_step_count = 0

    def parameters(self):
        return list(self.point_encoder.parameters()) + list(self.score_head.parameters())

    def _rollout(self, snapshot, n, forced=None, distribution_visitor=None):
        count = len(snapshot.indices)
        if n < 1 or n > count:
            raise ValueError('Invalid acquisition batch size')
        features = snapshot.features.detach().to(self.device)
        embeddings = snapshot.embeddings.detach().to(self.device)
        state = snapshot.state.detach().to(self.device)
        if (features.shape != (count, self.config['point_feature_dim'])
                or embeddings.ndim != 2 or len(embeddings) != count
                or state.shape != (self.STATE_DIM,)):
            raise ValueError('Invalid acquisition snapshot shapes')
        if not all(torch.isfinite(value).all() for value in (features, embeddings, state)):
            raise FloatingPointError('Non-finite acquisition features')
        encoded = self.point_encoder(features)
        selected = []
        log_probs = []
        mask = torch.zeros(count, dtype=torch.bool, device=self.device)
        min_distance = torch.zeros(count, device=self.device)
        for step in range(n):
            mean_selected = encoded[selected].mean(0) if selected else torch.zeros_like(encoded[0])
            head_input = torch.cat((encoded, state.expand(count, -1),
                                    mean_selected.expand(count, -1),
                                    min_distance[:, None],
                                    encoded.new_full((count, 1), step / n)), dim=1)
            scores = self.score_head(head_input).squeeze(-1) / self.config['temperature']
            if not torch.isfinite(scores).all():
                raise FloatingPointError('Non-finite acquisition policy score')
            distribution = Categorical(logits=scores.masked_fill(mask, -torch.inf))
            if distribution_visitor is not None:
                # Exclude masked entries: avoids undefined (-inf)-(-inf) in KL.
                available_log_probs = scores[~mask].double().log_softmax(0)
                distribution_visitor(step, available_log_probs)
            if forced is None:
                position = distribution.sample()
                index = int(position.item())
            else:
                index = int(forced[step])
                if index < 0 or index >= count or mask[index]:
                    raise ValueError('Invalid/duplicate teacher-forced trajectory')
                position = torch.tensor(index, device=self.device)
            log_probs.append(distribution.log_prob(position))
            selected.append(index)
            # Allocate a fresh mask: backward retains earlier masks.
            mask = mask.clone()
            mask[index] = True
            distance = torch.linalg.vector_norm(embeddings - embeddings[index], dim=1) / 2
            min_distance = distance if step == 0 else torch.minimum(min_distance, distance)
        return tuple(selected), torch.stack(log_probs)

    def sample(self, snapshot, n):
        with torch.no_grad():
            positions, log_probs = self._rollout(snapshot, n)
        return Trajectory(positions, snapshot.indices[list(positions)].copy(),
                          log_probs.detach().cpu().clone(), self.update_count)

    def recompute_log_probs(self, snapshot, trajectory):
        if trajectory.policy_version != self.update_count:
            raise ValueError('Stale trajectory: policy already updated; replay is forbidden')
        if not np.array_equal(snapshot.indices[list(trajectory.positions)], trajectory.indices):
            raise ValueError('Trajectory does not match its feature snapshot')
        return self._rollout(snapshot, len(trajectory.positions), trajectory.positions)[1]

    @staticmethod
    def ppo_objective(log_probs, old_log_probs, advantage, clip_eps):
        # A ratio per selected action, never a ratio for the entire trajectory.
        ratio = (log_probs - old_log_probs).exp()
        if not torch.isfinite(ratio).all():
            raise FloatingPointError('Non-finite PPO probability ratio')
        surrogate = ratio * advantage
        clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage
        return -torch.minimum(surrogate, clipped).mean(), ratio

    @torch.no_grad()
    def _conditional_statistics(self, snapshot, trajectory, old_distributions):
        kls, entropies = [], []

        def visit(step, current_log_probs):
            old_log_probs = old_distributions[step]
            kls.append((old_log_probs.exp() * (old_log_probs - current_log_probs)).sum())
            entropy = -(current_log_probs.exp() * current_log_probs).sum()
            entropies.append(entropy / math.log(len(current_log_probs))
                             if len(current_log_probs) > 1 else entropy * 0)

        _, log_probs = self._rollout(snapshot, len(trajectory.positions),
                                    trajectory.positions, visit)
        kl = torch.stack(kls).mean().clamp_min(0)
        entropy = torch.stack(entropies).mean()
        if not torch.isfinite(kl) or not torch.isfinite(entropy):
            raise FloatingPointError('Non-finite PPO conditional KL/entropy')
        return log_probs, float(kl.cpu()), float(entropy.cpu())

    def update(self, snapshot, trajectory, reward):
        reward = float(reward)
        if not math.isfinite(reward):
            raise FloatingPointError('Non-finite acquisition reward')
        # Version advances once at round completion, allowing recompute throughout
        # this update while rejecting trajectories from earlier completed rounds.
        initial_log_probs = self.recompute_log_probs(snapshot, trajectory)
        old_log_probs = trajectory.log_probs.detach().clone().to(self.device)
        if not torch.allclose(initial_log_probs.detach(), old_log_probs, rtol=1e-5, atol=1e-5):
            raise RuntimeError('Recomputed log probabilities differ from sampling')
        del initial_log_probs
        old_distributions = []
        with torch.no_grad():
            self._rollout(snapshot, len(trajectory.positions), trajectory.positions,
                          lambda _, logs: old_distributions.append(logs.detach().clone()))
        # Frozen complete conditional distributions are mathematically equivalent
        # to evaluating a frozen old policy on these fixed snapshots/prefixes.
        baseline_before = self.baseline
        advantage = reward - baseline_before  # gamma=1, terminal reward; no centering.
        epoch_metrics = []
        for epoch in range(self.config['ppo_epochs']):
            log_probs = self.recompute_log_probs(snapshot, trajectory)
            loss, _ = self.ppo_objective(log_probs, old_log_probs, advantage, self.config['clip_eps'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite PPO loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            self.optimizer_step_count += 1
            current_logs, kl, entropy = self._conditional_statistics(snapshot, trajectory, old_distributions)
            final_loss, ratio = self.ppo_objective(current_logs, old_log_probs, advantage, self.config['clip_eps'])
            epoch_metrics.append(dict(epoch=epoch + 1, ppo_loss=float(final_loss.cpu()),
                ratio_mean=float(ratio.mean().cpu()), ratio_min=float(ratio.min().cpu()),
                ratio_max=float(ratio.max().cpu()),
                clip_fraction=float(((ratio - 1).abs() > self.config['clip_eps']).float().mean().cpu()),
                conditional_kl=kl, policy_entropy_normalized=entropy,
                gradient_norm=float(gradient_norm.detach().cpu())))
            if kl > self.config['target_kl']:
                break
        self.update_count += 1
        decay = self.config['baseline_decay']
        self.baseline = decay * baseline_before + (1 - decay) * reward
        last = epoch_metrics[-1]
        return dict(reward=reward, baseline_before=baseline_before, baseline_after=self.baseline,
                    advantage=advantage, trajectory_log_probability=float(old_log_probs.sum().cpu()),
                    policy_loss=last['ppo_loss'], ppo_epochs_completed=len(epoch_metrics),
                    ppo_early_stopped=last['conditional_kl'] > self.config['target_kl'],
                    ppo_epoch_metrics=epoch_metrics,
                    **{key: value for key, value in last.items() if key != 'epoch'})

    def state_dict(self):
        return dict(version=self.VERSION, config=self.config.copy(),
                    point_encoder={k: v.detach().cpu().clone() for k, v in self.point_encoder.state_dict().items()},
                    score_head={k: v.detach().cpu().clone() for k, v in self.score_head.state_dict().items()},
                    optimizer=self.optimizer.state_dict(), baseline=self.baseline, update_count=self.update_count,
                    optimizer_step_count=self.optimizer_step_count)

    def load_state_dict(self, state):
        if state.get('version') != self.VERSION or state.get('config') != self.config:
            raise ValueError('Incompatible acquisition policy version/configuration')
        self.point_encoder.load_state_dict(state['point_encoder'])
        self.score_head.load_state_dict(state['score_head'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.baseline = float(state['baseline'])
        self.update_count = int(state['update_count'])
        self.optimizer_step_count = int(state['optimizer_step_count'])
