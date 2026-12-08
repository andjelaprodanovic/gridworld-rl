"""Optimal values and policy by value iteration (the course-project baseline)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gridrl import default_world, policy_value, value_iteration  # noqa: E402
from gridrl.mdp import ACTIONS  # noqa: E402
from gridrl.paths import RESULTS_DIR  # noqa: E402


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    env = default_world()
    V, pi, it = value_iteration(env, tol=1e-15)
    print(f"value iteration converged in {it} iterations (tol 1e-15)")
    print(V.reshape(env.rows, env.cols).round(4))
    print(env.render_policy(pi))
    assert abs(policy_value(env, pi) - V).max() < 1e-12
    out = {"iterations": it, "V": {env.name(s): round(float(V[s]), 6) for s in range(env.n_states)},
           "policy": {env.name(s): ACTIONS[pi[s]] for s in env.nonterminal_states},
           "mean_start_value": float(V[env.nonterminal_states].mean())}
    (RESULTS_DIR / "value_iteration.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
