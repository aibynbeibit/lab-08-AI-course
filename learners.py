from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """Return expected one-step reward plus discounted value for every legal action."""
    p_next = np.asarray(p_next, dtype=float)
    reward = np.asarray(reward, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    v = np.asarray(v, dtype=float)
    if p_next.ndim != 3 or reward.shape != mask.shape or p_next.shape[:2] != mask.shape:
        raise ValueError("transition arrays have incompatible shapes")
    if p_next.shape[2] != v.shape[0]:
        raise ValueError("value vector has the wrong size")
    q = reward + gamma * np.einsum("sak,k->sa", p_next, v)
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """Choose a legal action epsilon-greedily, randomly breaking greedy ties."""
    legal = np.flatnonzero(mask[state])
    if legal.size == 0:
        raise ValueError("state has no legal actions")
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    values = q[state, legal]
    best = legal[values == np.max(values)]
    return int(rng.choice(best))


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Apply one in-place Q-learning update, bootstrapping from the next legal actions."""
    next_actions = np.flatnonzero(mask[next_state])
    if next_actions.size == 0 or not mask[state, action]:
        raise ValueError("state-action pair is not legal")
    target = reward + gamma * np.max(q[next_state, next_actions])
    q[state, action] += alpha * (target - q[state, action])
