"""ValueSpec: per-parameter tunable/fixed declaration. Used by CavityOracle.from_dict."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class ValueSpec:
    """A single design parameter: either fixed at `value` or tunable on `bounds`."""
    tunable: bool
    value:   float = 0.0
    bounds:  Optional[Tuple[float, float]] = None

    def __post_init__(self):
        if self.tunable and self.bounds is None:
            raise ValueError("tunable spec requires `bounds`")
        if self.tunable and (len(self.bounds) != 2 or self.bounds[0] >= self.bounds[1]):
            raise ValueError(f"bounds must be (low < high); got {self.bounds}")

    @classmethod
    def from_dict(cls, d) -> "ValueSpec":
        """Parse a {tunable, value/bounds} dict; numbers also accepted as fixed."""
        if isinstance(d, (int, float)):
            return cls(tunable=False, value=float(d))
        if "tunable" not in d:
            raise ValueError(f"spec must have 'tunable' key, got {d!r}")
        if d["tunable"]:
            return cls(tunable=True, bounds=tuple(map(float, d["bounds"])))
        return cls(tunable=False, value=float(d["value"]))

    def sample_default(self) -> float:
        """Midpoint of bounds (if tunable) or the fixed value."""
        return 0.5 * (self.bounds[0] + self.bounds[1]) if self.tunable else self.value
