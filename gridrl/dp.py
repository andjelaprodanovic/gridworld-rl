"""Dynamic programming and exact policy evaluation (the model is known)."""

from __future__ import annotations

import numpy as np

from .mdp import GridWorld


def q_from_v(env: GridWorld, V: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
    R = env.R if R is None else R
    return R + env.gamma * env.P @ V


def value_iteration(env: GridWorld, tol: float = 1e-15, max_iter: int = 100_000, R: np.ndarray | None = None):
    """Q_{k+1}(s,a) = sum_s' P(s'|s,a) [R(s,a,s') + gamma max_a' Q_k(s',a')].

    Returns (V*, greedy policy, number of iterations). Pass R to solve a
    reward-shaped variant of the same dynamics.
    """
    V = np.zeros(env.n_states)
    for it in range(1, max_iter + 1):
        Q = q_from_v(env, V, R)
        V_new = Q.max(axis=1)
        V_new[env.terminal_mask] = 0.0
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    policy = q_from_v(env, V, R).argmax(axis=1)
    return V, policy, it


def policy_value(env: GridWorld, pi: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
    """Exact V^pi by solving (I - gamma P_pi) V = r_pi.

    pi is either a deterministic policy (shape S, action indices) or a
    stochastic one (shape S x A, rows summing to one).
    """
    R = env.R if R is None else R
    pi = np.asarray(pi)
    if pi.ndim == 1:
        pi = np.eye(env.n_actions)[pi]
    P_pi = np.einsum("sa,sat->st", pi, env.P)
    r_pi = np.einsum("sa,sa->s", pi, R)
    live = ~env.terminal_mask
    V = np.zeros(env.n_states)
    A = np.eye(live.sum()) - env.gamma * P_pi[np.ix_(live, live)]
    V[live] = np.linalg.solve(A, r_pi[live])
    return V
