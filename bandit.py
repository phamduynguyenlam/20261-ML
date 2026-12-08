"""Immediate-reward regression bandit for batch acquisition selection."""

from collections import deque
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

from experiment import acquisition_rng


class RewardBandit:
    def __init__(self, feature_dim, device, hidden=32, learning_rate=0.001,
                 epsilon=0.2, updates=10, replay_capacity=256):
        if feature_dim < 1 or hidden < 1 or learning_rate <= 0:
            raise ValueError('Bandit feature_dim/hidden/lr must be positive')
        if not 0 <= epsilon <= 1 or updates < 1 or replay_capacity < 1:
            raise ValueError('Invalid bandit exploration/update/replay settings')
        self.device = torch.device(device)
        self.feature_dim = feature_dim
        self.hidden = hidden
        self.epsilon = epsilon
        self.updates = updates
        self.replay_capacity = replay_capacity
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.replay = deque(maxlen=replay_capacity)
        self.update_count = 0

    def predict(self, features):
        features = self._feature_tensor(features)
        self.network.eval()
        with torch.no_grad():
            scores = self.network(features).squeeze(-1)
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Non-finite bandit reward prediction')
        return scores.detach().cpu().numpy()

    def select(self, features, round_number, seed, warmup_rounds):
        scores = self.predict(features)
        if scores.ndim != 1 or len(scores) == 0:
            raise ValueError('Bandit needs at least one candidate action')

        if round_number <= warmup_rounds:
            action = (round_number - 1) % len(scores)
            warmup = True
            exploration = False
            tie_break = False
        else:
            warmup = False
            with acquisition_rng(seed, round_number * 16 + 8):
                explore = np.random.random() < self.epsilon
            if explore:
                with acquisition_rng(seed, round_number * 16 + 9):
                    action = int(np.random.randint(len(scores)))
                exploration = True
                tie_break = False
            else:
                best = np.flatnonzero(scores == scores.max())
                tie_break = len(best) > 1
                if tie_break:
                    with acquisition_rng(seed, round_number * 16 + 10):
                        action = int(np.random.choice(best))
                else:
                    action = int(best[0])
                exploration = False

        return {
            'action': action,
            'scores': scores.copy(),
            'predicted_reward': float(scores[action]),
            'exploration': exploration,
            'warmup': warmup,
            'tie_break': tie_break,
        }

    def observe(self, features, reward):
        features = self._feature_tensor(features).squeeze(0).detach().cpu()
        reward = float(reward)
        if features.ndim != 1 or features.numel() != self.feature_dim:
            raise ValueError('Observation feature shape differs from bandit input')
        if not torch.isfinite(features).all() or not math.isfinite(reward):
            raise FloatingPointError('Bandit observation contains NaN or Inf')
        self.replay.append((features.clone(), reward))

    def update_if_ready(self, round_number, warmup_rounds, seed):
        if round_number <= warmup_rounds or not self.replay:
            return 0.0, None

        started = time.perf_counter()
        features = torch.stack([item[0] for item in self.replay]).to(self.device)
        rewards = torch.tensor([item[1] for item in self.replay],
                               dtype=features.dtype, device=self.device)
        with acquisition_rng(seed, round_number * 16 + 11):
            self.network.train()
            for _ in range(self.updates):
                self.optimizer.zero_grad(set_to_none=True)
                predictions = self.network(features).squeeze(-1)
                loss = torch.nn.functional.mse_loss(predictions, rewards)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite bandit regression loss')
                loss.backward()
                clip_grad_norm_(self.network.parameters(), 1.0)
                self.optimizer.step()
                self.update_count += 1
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite bandit regression loss')
        self.network.eval()
        return time.perf_counter() - started, float(loss.detach().cpu())

    def state_dict(self):
        return {
            'feature_dim': self.feature_dim,
            'hidden': self.hidden,
            'epsilon': self.epsilon,
            'updates': self.updates,
            'replay_capacity': self.replay_capacity,
            'network': {key: value.detach().cpu().clone()
                        for key, value in self.network.state_dict().items()},
            'optimizer': self.optimizer.state_dict(),
            'replay': [(features.clone(), reward) for features, reward in self.replay],
            'update_count': self.update_count,
        }

    def load_state_dict(self, state):
        expected = (self.feature_dim, self.hidden, self.epsilon, self.updates,
                    self.replay_capacity)
        actual = (state['feature_dim'], state['hidden'], state['epsilon'],
                  state['updates'], state['replay_capacity'])
        if actual != expected:
            raise ValueError('Checkpoint bandit configuration differs')
        self.network.load_state_dict(state['network'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.replay.clear()
        for features, reward in state['replay']:
            self.observe(features, reward)
        self.update_count = int(state['update_count'])

    def _feature_tensor(self, features):
        tensor = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 2 or tensor.shape[1] != self.feature_dim:
            raise ValueError('Invalid bandit feature shape')
        return tensor.detach()
