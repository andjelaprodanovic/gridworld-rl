"""Tabular softmax REINFORCE (Monte-Carlo policy gradient)."""

from __future__ import annotations

import numpy as np

from .dp import policy_value
from .mdp import GridWorld


def softmax(theta: np.ndarray) -> np.ndarray:
    z = np.exp(theta - theta.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def manhattan(env: GridWorld, targets) -> np.ndarray:
    """Manhattan distance from every cell to the nearest of `targets`."""
    return np.array([min(abs(env.cell(s)[0] - t[0]) + abs(env.cell(s)[1] - t[1]) for t in targets)
                     for s in range(env.n_states)], dtype=float)


def shaping_bonus(env: GridWorld, kind: str, k: float):
    """Extra reward F(s, s') added on every transition.

    "none":      F = 0
    "course":    F = -k * d_T(s), d_T = distance from the current state to the
                 nearest terminal (any terminal, including the -1 ones). This is
                 the shaping used in the original course project. It is not
                 potential-based, so it can change which policy is optimal.
    "potential": F = gamma * Phi(s') - Phi(s), Phi = -k * d_goal, with d_goal the
                 distance to the +1 terminal (Ng, Harada & Russell 1999).
                 Terminal states get Phi = 0. Optimal policies are preserved.
    """
    d_any = manhattan(env, list(env.terminals))
    d_goal = manhattan(env, [c for c, r in env.terminals.items() if r > 0])
    phi = -k * d_goal
    phi[env.terminal_mask] = 0.0
    if kind == "none":
        return lambda s, s2: 0.0
    if kind == "course":
        return lambda s, s2: -k * d_any[s]
    if kind == "potential":
        return lambda s, s2: env.gamma * phi[s2] - phi[s]
    raise ValueError(kind)


def shaped_reward_matrix(env: GridWorld, kind: str, k: float) -> np.ndarray:
    """Expected shaped reward R'(s,a), to solve the shaped MDP exactly."""
    F = shaping_bonus(env, kind, k)
    bonus = np.array([[F(s, s2) for s2 in range(env.n_states)] for s in range(env.n_states)])
    R = env.R + np.einsum("sat,st->sa", env.P, bonus)
    R[env.terminal_mask] = 0.0
    return R


def reinforce(env: GridWorld, n_episodes: int, alpha, seed: int = 0, shaping: str = "course", k: float = 0.01,
              baseline: bool = False, baseline_lr: float = 0.1, max_steps: int = 200, log_every: int = 10):
    """theta(s_t,a_t) += alpha * G_t * grad log pi(a_t|s_t),  grad = 1[a=a_t] - pi(a|s_t).

    G_t is the discounted shaped return from step t. With baseline=True a
    tabular state-value estimate b(s) is learned alongside and G_t - b(s_t) is
    used instead (lower-variance gradient, same expectation).

    The log tracks the exact value of the current policy under the *true*
    (unshaped) reward, averaged over the uniform start distribution.
    """
    rng = np.random.default_rng(seed)
    theta = np.zeros((env.n_states, env.n_actions))
    b = np.zeros(env.n_states)
    F = shaping_bonus(env, shaping, k)
    starts = env.nonterminal_states
    log = {"episode": [], "policy_value": [], "return": [], "grad_norm": []}
    for ep in range(n_episodes):
        lr = alpha(ep, n_episodes)
        s = int(rng.choice(starts))
        traj, raw_return, disc = [], 0.0, 1.0
        for _ in range(max_steps):
            a = int(rng.choice(env.n_actions, p=softmax(theta[s])))
            s2, r, done = env.step(s, a, rng)
            traj.append((s, a, r + F(s, s2)))
            raw_return += disc * r
            disc *= env.gamma
            s = s2
            if done:
                break
        G, grad = 0.0, np.zeros_like(theta)
        for s, a, r in reversed(traj):
            G = r + env.gamma * G
            adv = G - b[s] if baseline else G
            if baseline:
                b[s] += baseline_lr * (G - b[s])
            g = -softmax(theta[s])
            g[a] += 1.0
            grad[s] += adv * g
        theta += lr * grad
        log["return"].append(raw_return)
        log["grad_norm"].append(np.linalg.norm(grad))
        if ep % log_every == 0 or ep == n_episodes - 1:
            V = policy_value(env, softmax(theta))
            log["episode"].append(ep + 1)
            log["policy_value"].append(V[starts].mean())
    return theta, {k_: np.array(v) for k_, v in log.items()}
