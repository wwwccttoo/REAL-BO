"""Composite BO objective: weighted sum of Terms, signed by goal."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

from .solution import Solution
from .terms import TermFn, dissipation, make_gap_penalty


@dataclass
class Term:
    fn:     TermFn
    weight: float = 1.0
    name:   str   = ""


@dataclass
class Objective:
    """Weighted sum of Terms; BO always maximises the returned scalar."""
    terms:  Optional[Sequence[Term]] = None
    goal:   str   = "max"
    d_star: float = 0.4    # used only when `terms` is None (default composition)
    alpha:  float = 250.0

    def __post_init__(self):
        if self.goal not in ("max", "min"):
            raise ValueError(f"goal must be 'max' or 'min', got {self.goal!r}")
        if self.terms is None:
            self.terms = (
                Term(fn=dissipation,                                weight=+1.0, name="D"),
                Term(fn=make_gap_penalty(self.d_star, self.alpha),  weight=-1.0, name="penalty"),
            )

    def __call__(self, sol: Solution) -> float:
        value = sum(t.weight * t.fn(sol) for t in self.terms)
        return value if self.goal == "max" else -value

    def components(self, sol: Solution) -> Dict[str, float]:
        """Per-term contribution (weight * fn(sol)), keyed by Term.name."""
        return {
            (t.name or f"term{i}"): t.weight * t.fn(sol)
            for i, t in enumerate(self.terms)
        }
