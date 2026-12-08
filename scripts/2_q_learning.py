"""Q-learning: effect of the exploration schedule and of the step size.
10 seeds x 2000 episodes per configuration; error = max_{s,a} |Q(s,a) - Q*(s,a)|, as in the course project."""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gridrl import default_world, policy_value, q_learning, value_iteration  # noqa: E402
from gridrl.paths import RESULTS_DIR  # noqa: E402
from gridrl.dp import q_from_v  # noqa: E402
from gridrl.schedules import constant, exponential, inverse_sqrt, linear, log_decay, visit_power  # noqa: E402

SEEDS = range(10)
N = 2000

EXPLORATION = {
    "ε = 0.1 (constant)": constant(0.1),
    "ε = 0.3 (constant)": constant(0.3),
    "ε: 1 → 0.05 (linear)": linear(1.0, 0.05),
    "ε: 1 → 0.05 (exponential)": exponential(1.0, 0.05),
    "ε = max(0.05, 1/√t)": inverse_sqrt(0.05),
}
STEP_SIZES = {
    "α = 0.75": (constant(0.75), None),
    "α = 0.5": (constant(0.5), None),
    "α = 0.25": (constant(0.25), None),
    "α = 0.1": (constant(0.1), None),
    "α = 0.01": (constant(0.01), None),
    "α = 0.001": (constant(0.001), None),
    "α: 0.1 → 0.01 (linear)": (linear(0.1, 0.01), None),
    "α = log(t)/t": (log_decay(), None),
    "α = 1/n(s,a)^0.6": (constant(0.0), visit_power(0.6)),
}


def run(env, Q_star, alpha, eps, per_visit=None):
    curves, finals, greedy_values = [], [], []
    for seed in SEEDS:
        Q, log = q_learning(env, N, alpha, eps, seed=seed, per_visit_alpha=per_visit, Q_star=Q_star)
        curves.append(log["max_error"])
        finals.append(log["max_error"][-1])
        greedy_values.append(policy_value(env, Q.argmax(axis=1))[env.nonterminal_states].mean())
    return {"episode": log["episode"], "curves": np.array(curves), "final": np.array(finals),
            "greedy_value": np.array(greedy_values)}


def main():
    env = default_world()
    V_star, _, _ = value_iteration(env)
    Q_star = q_from_v(env, V_star)
    Q_star[env.terminal_mask] = 0.0
    res = {"exploration": {}, "step_size": {}}
    for name, eps in EXPLORATION.items():
        res["exploration"][name] = r = run(env, Q_star, log_decay(), eps)
        print(f"{name:28s} final error {r['final'].mean():.3f} ± {r['final'].std():.3f}")
    for name, (alpha, per_visit) in STEP_SIZES.items():
        res["step_size"][name] = r = run(env, Q_star, alpha, linear(1.0, 0.05), per_visit)
        print(f"{name:28s} final error {r['final'].mean():.3f} ± {r['final'].std():.3f}  "
              f"greedy policy value {r['greedy_value'].mean():.4f}")
    res["optimal_value"] = float(V_star[env.nonterminal_states].mean())
    with open(RESULTS_DIR / "q_learning.pkl", "wb") as f:
        pickle.dump(res, f)


if __name__ == "__main__":
    main()
