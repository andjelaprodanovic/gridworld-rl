# Reinforcement learning from scratch on a stochastic gridworld

Value iteration, Q-learning and REINFORCE, implemented in plain NumPy on a small gridworld where
the exact answer is known. Because the model is known, every learning curve can be measured against
the **exact** optimum, and every policy is scored by solving its Bellman equation exactly rather than
by noisy rollouts.

This started as an Artificial Intelligence course project (School of Electrical Engineering,
University of Belgrade). I rewrote it as a small package, reproduced the original results, and
added two questions the course project did not ask. Does the reward shaping used there change
which policy is optimal? Does a learned baseline make REINFORCE better?

![Gridworld](figures/fig1_gridworld.png)

## The environment

A 2 × 5 grid. B1 and B5 are pits (reward −1) and B3 is the goal (+1). All three end the
episode. Every other move costs 0.04, and γ = 0.9. Moves are unreliable: the intended move happens
with probability 0.6. With probability 0.1 each, the agent instead moves in one of the other three
directions or stays put. Moving into a wall leaves the agent in place. Episodes start in a uniformly
random non-terminal cell.

The safe route is to walk along the top row to A3 and step down. From B2 and B4 the agent steps
sideways into the goal and accepts a 10 % chance of slipping into the pit next to it.

## Methods ([`gridrl/`](gridrl))

- **Value iteration** on Q:
  `Q_{k+1}(s,a) = Σ_s' P(s'|s,a)[R + γ max_a' Q_k(s',a')]`. It converges in 66 iterations
  (tolerance 10⁻¹⁵) and gives the values in the figure.
- **Exact policy evaluation.** Solve `(I − γ P_π) V = r_π` on the non-terminal states. This works
  for deterministic policies and for REINFORCE's stochastic softmax policies.
- **Q-learning** with ε-greedy exploration and several step-size and exploration schedules,
  including a per-state-action step size `1/n(s,a)^0.6`.
- **REINFORCE** with a tabular softmax policy, `θ(s_t,a_t) += α G_t (1[a=a_t] − π(a|s_t))`. It can
  use reward shaping and an optional learned state-value baseline.

## Results

10 seeds × 2000 episodes per configuration. All numbers are in [`results/summary.md`](results/summary.md).

### Q-learning: exploration and step size

![Q-learning](figures/fig2_q_learning.png)

The error is `max over s,a of |Q − Q*|`.

- **Exploration.** A linear decay of ε from 1 to 0.05 gives the lowest final error (0.24), against
  0.57 for a constant ε = 0.1. A constant ε keeps acting randomly 10 % of the time to the end,
  so rarely visited state-action pairs (such as stepping toward a pit) are likely to stay poorly estimated.
- **Step size.** A linear decay of α from 0.1 to 0.01 gives the lowest error (0.15). Large
  constant step sizes (0.5, 0.75) never settle: each noisy transition overwrites most of the
  estimate. α = 0.001 is too slow to propagate the +1 reward in 2000 episodes.
- Q-values can be far from Q* while the **greedy policy is already optimal**. α = 0.01 and
  α = 0.1 have the same final error (0.34), but only α = 0.01 recovers the optimal policy in every
  seed. The error is dominated by actions the agent has learned to avoid.

### REINFORCE: step size

![REINFORCE](figures/fig3_reinforce.png)

The curves track the exact value of the current stochastic policy (optimum: 0.560). Unlike
Q-learning, REINFORCE wants a large step: α = 0.25 reaches 0.543 and α = 0.5 gets there fastest
but is noisier. With α ≤ 0.01 the softmax policy is still close to uniform after 2000 episodes.
These numbers match the original course project.

### Does the reward shaping change the task?

The course project added `F = −0.01 · d_T(s)` to every reward, where `d_T` is the Manhattan
distance to the nearest terminal cell, to speed up learning. This is **not potential-based
shaping**, and that kind of shaping can change which policy is optimal (Ng, Harada & Russell,
1999). Because the model is known, the shaped MDP can be solved exactly for every weight `k`:

![Shaping](figures/fig4_shaping.png)

- For **k > 0.36** the optimal policy of the shaped problem **jumps into the pits**. The top row
  walks straight down, because ending the episode at −1 is cheaper than paying the distance penalty
  on the way to the goal (right panel of the first figure). The true value of that policy drops
  from 0.56 to 0.17.
- Potential-based shaping, `F = γΦ(s′) − Φ(s)` with `Φ = −k · (distance to the goal)`, keeps the
  optimal policy for every k I tried (0 to 1 in steps of 0.01, and k = 2).
- REINFORCE behaves the same way in practice: with k = 0.5 the course-project shaping converges to
  0.20, and potential shaping to 0.52 (right panel above). At the k = 0.01 used in the project,
  the shaping is harmless, but it does not speed up learning either.

### A learned baseline

Subtracting a learned state-value baseline `b(s)` from the return leaves the gradient unbiased.
It lowers the mean gradient norm by 32 % (0.54 to 0.36) and reduces the spread between seeds
(final value 0.531 ± 0.009 vs 0.527 ± 0.011). In a problem this small and this short-horizon, it
barely changes the final policy.

## Repository layout

```
gridrl/
  mdp.py          gridworld as explicit P[s,a,s'] and R[s,a]; sampling a step
  dp.py           value iteration, exact policy evaluation
  qlearning.py    tabular Q-learning
  reinforce.py    tabular softmax REINFORCE, reward shaping (course / potential), baseline
  schedules.py    constant, linear, exponential, log(t)/t, 1/sqrt(t), 1/n(s,a)^p
scripts/
  1_value_iteration.py   -> results/value_iteration.json
  2_q_learning.py        exploration and step-size studies -> results/q_learning.pkl
  3_reinforce.py         step size, shaping, baseline; exact shaped-MDP sweep -> results/reinforce.pkl
  4_figures.py           figures/ and results/summary.md
tests/            transition matrix, course-project values, Bellman optimality, shaping invariance,
                  convergence of both learners
```

## Running it

```bash
git clone https://github.com/andjelaprodanovic/gridworld-rl.git
cd gridworld-rl
pip install -e ".[test]"
make all        # tests, all experiments (about a minute on a laptop) and figures
```

## References

- R. S. Sutton, A. G. Barto (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.
- C. J. C. H. Watkins, P. Dayan (1992). Q-learning. *Machine Learning* 8.
- R. J. Williams (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning* 8.
- A. Y. Ng, D. Harada, S. Russell (1999). Policy invariance under reward transformations: theory and application to reward shaping. *ICML.*

## License

MIT, see [LICENSE](LICENSE).
