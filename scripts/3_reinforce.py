"""REINFORCE: step size, reward shaping (course-project shaping vs potential-based) and a
learned baseline. Also solves the shaped MDPs exactly to show when the
course-project shaping changes the optimal policy."""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gridrl import default_world, policy_value, reinforce, value_iteration  # noqa: E402
from gridrl.paths import RESULTS_DIR  # noqa: E402
from gridrl.reinforce import shaped_reward_matrix  # noqa: E402
from gridrl.schedules import constant, linear  # noqa: E402

SEEDS = range(10)
N = 2000


def run(env, **kw):
    out = {"curves": [], "returns": [], "grad_norm": [], "final": []}
    for seed in SEEDS:
        _, log = reinforce(env, N, seed=seed, **kw)
        out["curves"].append(log["policy_value"])
        out["returns"].append(log["return"])
        out["grad_norm"].append(log["grad_norm"])
        out["final"].append(log["policy_value"][-1])
        out["episode"] = log["episode"]
    return {k: np.array(v) for k, v in out.items()}


def shaping_sweep(env, V_star, pi_star):
    ns = env.nonterminal_states
    ks = np.round(np.linspace(0, 1.0, 101), 3)
    rows = []
    for kind in ["course", "potential"]:
        for k in ks:
            _, pi, _ = value_iteration(env, R=shaped_reward_matrix(env, kind, k))
            rows.append({"kind": kind, "k": k, "states_changed": int((pi[ns] != pi_star[ns]).sum()),
                         "true_value": float(policy_value(env, pi)[ns].mean())})
    # threshold for the course-project shaping, by bisection
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        _, pi, _ = value_iteration(env, R=shaped_reward_matrix(env, "course", mid))
        lo, hi = (lo, mid) if (pi[ns] != pi_star[ns]).any() else (mid, hi)
    _, pi_bad, _ = value_iteration(env, R=shaped_reward_matrix(env, "course", min(1.0, 1.5 * hi)))
    return {"rows": rows, "threshold": hi, "k_shown": min(1.0, 1.5 * hi), "policy_after": env.render_policy(pi_bad)}


def main():
    env = default_world()
    V_star, pi_star, _ = value_iteration(env)
    res = {"optimal_value": float(V_star[env.nonterminal_states].mean()), "step_size": {}, "variants": {}}
    for name, alpha in {"α = 0.5": constant(0.5), "α = 0.25": constant(0.25), "α = 0.1": constant(0.1),
                        "α = 0.05": constant(0.05), "α: 0.05 → 0.005 (linear)": linear(0.05, 0.005), "α = 0.01": constant(0.01),
                        "α = 0.001": constant(0.001)}.items():
        res["step_size"][name] = r = run(env, alpha=alpha, shaping="course", k=0.01)
        print(f"{name:26s} final policy value {r['final'].mean():.4f} ± {r['final'].std():.4f}")
    variants = {
        "no shaping": dict(shaping="none"),
        "course shaping, k=0.01": dict(shaping="course", k=0.01),
        "potential shaping, k=0.01": dict(shaping="potential", k=0.01),
        "no shaping + baseline": dict(shaping="none", baseline=True),
        "course shaping, k=0.5": dict(shaping="course", k=0.5),
        "potential shaping, k=0.5": dict(shaping="potential", k=0.5),
    }
    for name, kw in variants.items():
        res["variants"][name] = r = run(env, alpha=constant(0.1), **kw)
        print(f"{name:28s} final {r['final'].mean():.4f} ± {r['final'].std():.4f}  "
              f"mean |grad| {r['grad_norm'].mean():.3f}")
    res["shaping_sweep"] = sw = shaping_sweep(env, V_star, pi_star)
    print(f"course shaping changes the optimal policy for k > {sw['threshold']:.4f}:\n{sw['policy_after']}")
    with open(RESULTS_DIR / "reinforce.pkl", "wb") as f:
        pickle.dump(res, f)


if __name__ == "__main__":
    main()
