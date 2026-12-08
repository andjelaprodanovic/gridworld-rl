import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gridrl import GridWorld, default_world, policy_value, q_from_v, q_learning, reinforce, value_iteration  # noqa: E402
from gridrl.reinforce import shaped_reward_matrix, softmax  # noqa: E402
from gridrl.schedules import constant, linear, log_decay  # noqa: E402


def test_transitions_are_distributions():
    env = default_world()
    assert np.allclose(env.P.sum(axis=2), 1.0)
    s = env.index((0, 0))
    # 'up' from the corner: 0.6 into the wall + 0.1 left into the wall + 0.1 stay = 0.8 stay
    assert env.P[s, 0, s] == pytest.approx(0.8)
    assert env.P[s, 0, env.index((0, 1))] == pytest.approx(0.1)


def test_value_iteration_reproduces_course_project():
    env = default_world()
    V, pi, it = value_iteration(env, tol=1e-15)
    assert it == 66
    expected = [0.2651, 0.6102, 0.8461, 0.6102, 0.2651, 0.0, 0.6621, 0.0, 0.6621, 0.0]
    assert np.allclose(V, expected, atol=5e-5)
    assert env.render_policy(pi) == " →  →  ↓  ←  ←\n-1  → +1  ← -1"


def test_bellman_optimality_and_exact_evaluation():
    env = default_world()
    V, pi, _ = value_iteration(env)
    Q = q_from_v(env, V)
    live = ~env.terminal_mask
    assert np.allclose(Q.max(axis=1)[live], V[live], atol=1e-12)
    assert np.allclose(policy_value(env, pi), V, atol=1e-12)
    uniform = np.full((env.n_states, env.n_actions), 0.25)
    assert (policy_value(env, uniform)[live] <= V[live] + 1e-12).all()


def test_deterministic_world_values():
    env = GridWorld(p_success=1.0, step_cost=0.0, gamma=0.5)
    V, _, _ = value_iteration(env)
    assert V[env.index((0, 2))] == pytest.approx(1.0)   # one step down into +1
    assert V[env.index((0, 1))] == pytest.approx(0.5)   # two steps


def test_potential_shaping_preserves_policy_course_shaping_does_not():
    env = default_world()
    _, pi, _ = value_iteration(env)
    live = env.nonterminal_states
    for k in [0.01, 0.5, 2.0]:
        _, pi_pot, _ = value_iteration(env, R=shaped_reward_matrix(env, "potential", k))
        assert (pi_pot[live] == pi[live]).all()
    _, pi_course, _ = value_iteration(env, R=shaped_reward_matrix(env, "course", 0.01))
    assert (pi_course[live] == pi[live]).all()
    _, pi_course, _ = value_iteration(env, R=shaped_reward_matrix(env, "course", 1.0))
    assert (pi_course[live] != pi[live]).any()


def test_schedules():
    assert constant(0.3)(5, 10) == 0.3
    lin = linear(1.0, 0.05)
    assert lin(0, 100) == 1.0 and lin(99, 100) == pytest.approx(0.05)
    assert log_decay()(0, 10) == 0.0


def test_q_learning_converges():
    env = default_world()
    V, pi, _ = value_iteration(env)
    Q_star = q_from_v(env, V)
    Q_star[env.terminal_mask] = 0
    Q, log = q_learning(env, 3000, linear(0.1, 0.01), linear(1.0, 0.05), seed=0, Q_star=Q_star)
    assert log["max_error"][-1] < log["max_error"][0] / 3
    live = env.nonterminal_states
    assert (Q.argmax(axis=1)[live] == pi[live]).all()


def test_reinforce_improves_and_policy_is_softmax():
    env = default_world()
    theta, log = reinforce(env, 800, constant(0.25), seed=0)
    assert log["policy_value"][-1] > log["policy_value"][0] + 0.5
    assert np.allclose(softmax(theta).sum(axis=1), 1.0)


def test_baseline_reduces_gradient_norm():
    env = default_world()
    _, a = reinforce(env, 400, constant(0.1), seed=1, shaping="none")
    _, b = reinforce(env, 400, constant(0.1), seed=1, shaping="none", baseline=True)
    assert b["grad_norm"].mean() < a["grad_norm"].mean()
