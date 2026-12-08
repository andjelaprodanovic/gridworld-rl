"""Tabular Q-learning with epsilon-greedy exploration."""

from __future__ import annotations

import numpy as np

from .mdp import GridWorld


def q_learning(env: GridWorld, n_episodes: int, alpha, epsilon, seed: int = 0, max_steps: int = 200,
               per_visit_alpha=None, Q_star: np.ndarray | None = None, log_every: int = 10):
    """Q(s,a) <- Q(s,a) + alpha [r + gamma max_a' Q(s',a') - Q(s,a)].

    Episodes start in a uniformly random non-terminal state, so every state keeps
    being visited. `alpha` and `epsilon` are schedules f(episode, n_episodes);
    if `per_visit_alpha` is given it overrides `alpha` with f(n(s,a)).

    Returns Q and a log with the error max_{s,a} |Q - Q*| every `log_every`
    episodes (if Q_star is given).
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    visits = np.zeros_like(Q)
    starts = env.nonterminal_states
    errors, episodes = [], []
    for ep in range(n_episodes):
        eps, a_t = epsilon(ep, n_episodes), alpha(ep, n_episodes)
        s = int(rng.choice(starts))
        for _ in range(max_steps):
            if rng.random() < eps:
                a = int(rng.integers(env.n_actions))
            else:
                best = np.flatnonzero(Q[s] == Q[s].max())
                a = int(rng.choice(best))
            s2, r, done = env.step(s, a, rng)
            target = r if done else r + env.gamma * Q[s2].max()
            visits[s, a] += 1
            lr = per_visit_alpha(visits[s, a]) if per_visit_alpha else a_t
            Q[s, a] += lr * (target - Q[s, a])
            s = s2
            if done:
                break
        if Q_star is not None and (ep % log_every == 0 or ep == n_episodes - 1):
            errors.append(np.max(np.abs(Q - Q_star)))
            episodes.append(ep + 1)
    return Q, {"episode": np.array(episodes), "max_error": np.array(errors)}
