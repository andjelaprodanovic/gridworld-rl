"""Step-size and exploration schedules. Each is f(episode, n_episodes) -> value,
except visit-count schedules, which take the visit count instead."""

from __future__ import annotations

import math


def constant(value):
    return lambda t, n: value


def linear(start, end):
    return lambda t, n: start + (end - start) * min(t / max(n - 1, 1), 1.0)


def log_decay():
    """alpha_t = log(1 + t) / (1 + t), as in the course project (alpha_0 = 0)."""
    return lambda t, n: math.log1p(t) / (1 + t)


def exponential(start, end):
    """Geometric decay from start to end over the run."""
    return lambda t, n: start * (end / start) ** (min(t, n - 1) / max(n - 1, 1))


def inverse_sqrt(floor=0.05):
    return lambda t, n: max(floor, 1.0 / math.sqrt(t + 1))


def visit_power(power=0.6):
    """Per state-action step size 1 / n(s,a)^power, n = visits so far."""
    return lambda n_visits: 1.0 / n_visits**power
