"""Figures and results/summary.md."""

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gridrl import default_world, value_iteration  # noqa: E402
from gridrl.paths import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from gridrl.reinforce import shaped_reward_matrix  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
DX = {0: (0, -0.28), 1: (0, 0.28), 2: (-0.28, 0), 3: (0.28, 0)}


def draw_grid(ax, env, V, pi, title):
    for s in range(env.n_states):
        r, c = env.cell(s)
        if env.terminal_mask[s]:
            val = env.terminals[(r, c)]
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="#2a9d8f" if val > 0 else "#e76f51", alpha=.8))
            ax.text(c, r, f"{val:+.0f}", ha="center", va="center", color="white", fontsize=14, weight="bold")
        else:
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fill=False, ec="#adb5bd"))
            dx, dy = DX[int(pi[s])]
            ax.annotate("", xy=(c + dx, r + dy + .12), xytext=(c, r + .12),
                        arrowprops=dict(arrowstyle="-|>", color="#264653", lw=2))
            if V is not None:
                ax.text(c, r - .3, f"{V[s]:.3f}", ha="center", va="center", fontsize=9)
        ax.text(c - .45, r + .42, env.name(s), fontsize=7, color="#6c757d")
    ax.set_xlim(-.5, env.cols - .5)
    ax.set_ylim(env.rows - .5, -.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)


def fig_world(env, V, pi):
    _, pi_bad, _ = value_iteration(env, R=shaped_reward_matrix(env, "course", 0.5))
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.9))
    draw_grid(axes[0], env, V, pi, "Optimal values V* and policy (value iteration)")
    draw_grid(axes[1], env, None, pi_bad, "Optimal policy for the course-project shaping with k = 0.5")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_gridworld.png", dpi=150)
    plt.close(fig)


def band(ax, x, Y, label, color=None, ls="-"):
    m, s = Y.mean(0), Y.std(0)
    line, = ax.plot(x, m, label=label, color=color, ls=ls, lw=1.6)
    ax.fill_between(x, m - s, m + s, color=line.get_color(), alpha=.15, lw=0)


def fig_q(q):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for name, r in q["exploration"].items():
        band(axes[0], r["episode"], r["curves"], name)
    axes[0].set_title("Exploration schedule (step size log(t)/t)")
    cmap = plt.get_cmap("viridis")
    names = list(q["step_size"])
    for i, name in enumerate(names):
        r = q["step_size"][name]
        decaying = "→" in name or "/" in name
        band(axes[1], r["episode"], r["curves"], name, color="#d1495b" if "log" in name else
             ("#edae49" if "n(s,a)" in name else ("#00798c" if decaying else cmap(i / len(names)))),
             ls="-" if decaying else "--")
    axes[1].set_title("Step size (ε: 1 → 0.05)")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("episode")
        ax.legend(fontsize=7.5, ncol=1 if ax is axes[0] else 2)
    axes[0].set_ylabel("max over s,a of |Q − Q*|  (mean ± std, 10 seeds)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_q_learning.png", dpi=150)
    plt.close(fig)


def fig_reinforce(rf):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, r in rf["step_size"].items():
        band(axes[0], r["episode"], r["curves"], name)
    axes[0].axhline(rf["optimal_value"], color="black", ls=":", lw=1, label="optimal")
    axes[0].set_title("REINFORCE step size (course-project shaping, k = 0.01)")
    axes[0].set_ylabel("exact value of current policy\n(mean over start states; mean ± std, 10 seeds)")
    for name in ["no shaping", "no shaping + baseline", "course shaping, k=0.5", "potential shaping, k=0.5"]:
        r = rf["variants"][name]
        band(axes[1], r["episode"], r["curves"], name)
    axes[1].axhline(rf["optimal_value"], color="black", ls=":", lw=1, label="optimal")
    axes[1].set_title("Shaping and baseline (α = 0.1)")
    for ax in axes:
        ax.set_xlabel("episode")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_reinforce.png", dpi=150)
    plt.close(fig)


def fig_shaping(rf):
    df = pd.DataFrame(rf["shaping_sweep"]["rows"])
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for kind, color, label in [("course", "#e76f51", "course-project shaping  F = −k·d_T(s)"),
                               ("potential", "#2a9d8f", "potential shaping  F = γΦ(s′) − Φ(s)")]:
        d = df[df.kind == kind]
        ax.plot(d.k, d.true_value, color=color, lw=2, label=label)
    ax.axvline(rf["shaping_sweep"]["threshold"], color="grey", ls=":", lw=1)
    ax.set_xlabel("shaping weight k")
    ax.set_ylabel("true value of the policy that is\noptimal for the shaped reward")
    ax.set_title("Which shaping keeps the optimal policy?")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_shaping.png", dpi=150)
    plt.close(fig)


def summary(vi, q, rf):
    L = ["# Results summary", "", "Generated by `scripts/4_figures.py`. 10 seeds × 2000 episodes per row.", "",
         f"Value iteration: {vi['iterations']} iterations; mean optimal value over start states "
         f"{vi['mean_start_value']:.4f}.", "", "## Q-learning", "",
         "| configuration | final max-error (mean ± std) | value of greedy policy |", "|---|---|---|"]
    for group in ["exploration", "step_size"]:
        for name, r in q[group].items():
            L.append(f"| {name} | {r['final'].mean():.3f} ± {r['final'].std():.3f} | {r['greedy_value'].mean():.4f} |")
    L += ["", "## REINFORCE", "", "| configuration | final policy value (mean ± std) | mean gradient norm |", "|---|---|---|"]
    for group in ["step_size", "variants"]:
        for name, r in rf[group].items():
            L.append(f"| {name} | {r['final'].mean():.4f} ± {r['final'].std():.4f} | {r['grad_norm'].mean():.3f} |")
    L += ["", f"The course-project shaping changes the optimal policy for k > {rf['shaping_sweep']['threshold']:.4f}. "
          "Potential-based shaping never does (checked for k up to 1).", ""]
    (RESULTS_DIR / "summary.md").write_text("\n".join(L))


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    env = default_world()
    V, pi, _ = value_iteration(env)
    vi = json.loads((RESULTS_DIR / "value_iteration.json").read_text())
    q = pickle.load(open(RESULTS_DIR / "q_learning.pkl", "rb"))
    rf = pickle.load(open(RESULTS_DIR / "reinforce.pkl", "rb"))
    fig_world(env, V, pi)
    fig_q(q)
    fig_reinforce(rf)
    fig_shaping(rf)
    summary(vi, q, rf)


if __name__ == "__main__":
    main()
