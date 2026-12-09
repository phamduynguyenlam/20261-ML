"""Online neural acquisition with on-policy REINFORCE and an EMA baseline."""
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
    VERSION = 'neural-acquisition-reinforce-v1'
    STATE_DIM = 7

    def __init__(self, point_feature_dim, device='cpu', hidden=32,
                 learning_rate=0.001, temperature=1.0, baseline_decay=0.9):
        if point_feature_dim < 1 or hidden < 1:
            raise ValueError('Feature and hidden dimensions must be positive')
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('Acquisition learning rate must be positive and finite')
        if not math.isfinite(temperature) or temperature <= 0 or not 0 <= baseline_decay < 1:
            raise ValueError('Invalid acquisition temperature/baseline decay')
        self.device = torch.device(device)
        self.config = dict(point_feature_dim=point_feature_dim, hidden=hidden,
                           learning_rate=learning_rate, temperature=temperature,
                           baseline_decay=baseline_decay)
        self.point_encoder = nn.Sequential(nn.Linear(point_feature_dim, hidden), nn.ReLU()).to(self.device)
        self.score_head = nn.Sequential(nn.Linear(hidden * 2 + self.STATE_DIM + 2, hidden),
                                        nn.ReLU(), nn.Linear(hidden, 1)).to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        self.baseline = 0.0
        self.update_count = 0

    def parameters(self):
        return list(self.point_encoder.parameters()) + list(self.score_head.parameters())

    def _rollout(self, snapshot, n, forced=None):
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

    def update(self, snapshot, trajectory, reward):
        reward = float(reward)
        if not math.isfinite(reward):
            raise FloatingPointError('Non-finite acquisition reward')
        log_probs = self.recompute_log_probs(snapshot, trajectory)
        if not torch.allclose(log_probs.detach().cpu(), trajectory.log_probs, rtol=1e-5, atol=1e-5):
            raise RuntimeError('Recomputed log probabilities differ from sampling')
        baseline_before = self.baseline
        advantage = reward - baseline_before
        loss = -advantage * log_probs.sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite REINFORCE loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()  # Exactly one step per fresh reward/trajectory.
        self.update_count += 1
        decay = self.config['baseline_decay']
        self.baseline = decay * baseline_before + (1 - decay) * reward
        return dict(reward=reward, baseline_before=baseline_before, baseline_after=self.baseline,
                    advantage=advantage, trajectory_log_probability=float(log_probs.detach().sum().cpu()),
                    policy_loss=float(loss.detach().cpu()), gradient_norm=float(gradient_norm.detach().cpu()))

    def state_dict(self):
        return dict(version=self.VERSION, config=self.config.copy(),
                    point_encoder={k: v.detach().cpu().clone() for k, v in self.point_encoder.state_dict().items()},
                    score_head={k: v.detach().cpu().clone() for k, v in self.score_head.state_dict().items()},
                    optimizer=self.optimizer.state_dict(), baseline=self.baseline, update_count=self.update_count)

    def load_state_dict(self, state):
        if state.get('version') != self.VERSION or state.get('config') != self.config:
            raise ValueError('Incompatible acquisition policy version/configuration')
        self.point_encoder.load_state_dict(state['point_encoder'])
        self.score_head.load_state_dict(state['score_head'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.baseline = float(state['baseline'])
        self.update_count = int(state['update_count'])
