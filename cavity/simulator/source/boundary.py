"""Cavity boundary subdomains; consumed by the solver to attach Dirichlet BCs."""
from __future__ import annotations

from dolfin import SubDomain, near


# **** Moving lids ****

class Top(SubDomain):
    """Top lid at y = y_max, corners excluded so _Sides owns them (no-slip)."""
    def __init__(self, y_max: float = 1.0):
        super().__init__()
        self.y_max = float(y_max)

    def inside(self, x, on_boundary):
        return (
            on_boundary
            and near(x[1], self.y_max, 1e-9)
            and 1e-10 < x[0] < 1.0 - 1e-10
        )


class Bottom(SubDomain):
    def inside(self, x, on_boundary):
        return (
            on_boundary
            and near(x[1], 0.0, 1e-10)
            and 1e-10 < x[0] < 1.0 - 1e-10
        )


# **** Stationary walls + pressure pin ****

class Sides(SubDomain):
    """Everything on the boundary that isn't a moving-lid interior (i.e. side walls and corners)."""
    def __init__(self, y_max: float = 1.0):
        super().__init__()
        self.y_max = float(y_max)

    def inside(self, x, on_boundary):
        top    = near(x[1], self.y_max, 1e-9) and 1e-10 < x[0] < 1.0 - 1e-10
        bottom = near(x[1], 0.0,        1e-10) and 1e-10 < x[0] < 1.0 - 1e-10
        return on_boundary and not (top or bottom)


class BottomLeftCorner(SubDomain):
    """Single-point subdomain for pressure pinning."""
    def inside(self, x, on_boundary):
        return near(x[0], 0.0, 1e-10) and near(x[1], 0.0, 1e-10)
