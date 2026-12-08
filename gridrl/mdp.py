"""The gridworld MDP as explicit transition and reward tensors.

Default layout (2 rows x 5 columns):

    A1  A2  A3  A4  A5
    B1  B2  B3  B4  B5         B1, B5: terminal, reward -1;  B3: terminal, reward +1

Every move costs `step_cost` unless it enters a terminal state, which pays that
terminal's reward instead. An action succeeds with probability `p_success`;
otherwise the agent slips, uniformly, into one of the three other directions or
stays put. Moves into a wall leave the agent where it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ACTIONS = ["up", "down", "left", "right"]
_DELTA = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
ARROWS = {0: "↑", 1: "↓", 2: "←", 3: "→"}


@dataclass
class GridWorld:
    rows: int = 2
    cols: int = 5
    terminals: dict = field(default_factory=lambda: {(1, 0): -1.0, (1, 2): 1.0, (1, 4): -1.0})
    p_success: float = 0.6
    step_cost: float = -0.04
    gamma: float = 0.9

    def __post_init__(self):
        self.n_states = self.rows * self.cols
        self.n_actions = len(ACTIONS)
        self.terminal_mask = np.zeros(self.n_states, bool)
        for cell in self.terminals:
            self.terminal_mask[self.index(cell)] = True
        self.P, self.R = self._build()

    def index(self, cell) -> int:
        return cell[0] * self.cols + cell[1]

    def cell(self, s: int) -> tuple[int, int]:
        return divmod(s, self.cols)

    def _move(self, s: int, a: int) -> int:
        r, c = self.cell(s)
        dr, dc = _DELTA[a]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols:
            return self.index((nr, nc))
        return s

    def outcome_probs(self, a: int) -> list[tuple[int | None, float]]:
        """(direction or None for 'stay', probability) for intended action a."""
        p_slip = (1 - self.p_success) / 4
        return [(a, self.p_success)] + [(b, p_slip) for b in range(4) if b != a] + [(None, p_slip)]

    def reward(self, s_next: int) -> float:
        if self.terminal_mask[s_next]:
            return self.terminals[self.cell(s_next)]
        return self.step_cost

    def _build(self):
        """P[s, a, s'] and expected immediate reward R[s, a]. Terminal states absorb with zero reward."""
        S, A = self.n_states, self.n_actions
        P = np.zeros((S, A, S))
        R = np.zeros((S, A))
        for s in range(S):
            if self.terminal_mask[s]:
                P[s, :, s] = 1.0
                continue
            for a in range(A):
                for d, p in self.outcome_probs(a):
                    s2 = s if d is None else self._move(s, d)
                    P[s, a, s2] += p
                    R[s, a] += p * self.reward(s2)
        return P, R

    @property
    def nonterminal_states(self) -> np.ndarray:
        return np.flatnonzero(~self.terminal_mask)

    def step(self, s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
        s2 = int(rng.choice(self.n_states, p=self.P[s, a]))
        return s2, self.reward(s2), bool(self.terminal_mask[s2])

    def name(self, s: int) -> str:
        r, c = self.cell(s)
        return f"{'AB'[r] if self.rows == 2 else r}{c + 1}"

    def render_policy(self, policy: np.ndarray) -> str:
        lines = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                s = self.index((r, c))
                row.append(f"{self.terminals[(r, c)]:+.0f}" if self.terminal_mask[s] else f" {ARROWS[int(policy[s])]}")
            lines.append(" ".join(row))
        return "\n".join(lines)


def default_world(**kwargs) -> GridWorld:
    return GridWorld(**kwargs)
