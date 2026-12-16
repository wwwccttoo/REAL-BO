"""Cavity wall parameterisation, mesh construction, and geometric penalties."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np
from dolfin import UnitSquareMesh


# **** Wall parameterisation ****

@dataclass(frozen=True)
class CavityParams:
    """Free polynomial coefficients per wall; highest-order coef pinned by x(1)=0."""
    a1L: float
    a2L: float
    a1R: float
    a2R: float
    a_L_extra: Tuple[float, ...] = field(default=())
    a_R_extra: Tuple[float, ...] = field(default=())

    @classmethod
    def from_coefs(cls, a_L: Sequence[float], a_R: Sequence[float]) -> "CavityParams":
        a_L = tuple(float(c) for c in a_L)
        a_R = tuple(float(c) for c in a_R)
        if len(a_L) < 2 or len(a_R) < 2:
            raise ValueError("each wall needs >= 2 free coefficients (cubic minimum)")
        if len(a_L) != len(a_R):
            raise ValueError(
                f"both walls must have the same degree; got {len(a_L)} free coefs "
                f"on the left and {len(a_R)} on the right"
            )
        return cls(
            a1L=a_L[0], a2L=a_L[1], a1R=a_R[0], a2R=a_R[1],
            a_L_extra=a_L[2:], a_R_extra=a_R[2:],
        )

    @property
    def coefs_L(self) -> list[float]:
        c = [self.a1L, self.a2L, *self.a_L_extra]
        c.append(-sum(c))  # pin highest-order coef so x_L(1) = 0
        return c

    @property
    def coefs_R(self) -> list[float]:
        c = [self.a1R, self.a2R, *self.a_R_extra]
        c.append(-sum(c))
        return c

    @property
    def degree(self) -> int:
        return len(self.coefs_L)

    def x_left(self, eta):
        return sum(c * eta ** (k + 1) for k, c in enumerate(self.coefs_L))

    def x_right(self, eta):
        return 1.0 + sum(c * eta ** (k + 1) for k, c in enumerate(self.coefs_R))

    def integrated_gap(self) -> float:
        """Analytic int_0^1 (x_R - x_L) d(eta) — gives h = 1/I for unit area."""
        cL, cR = self.coefs_L, self.coefs_R
        return 1.0 + sum((rR - lL) / (k + 2) for k, (lL, rR) in enumerate(zip(cL, cR)))

    def height_for_unit_area(self) -> float:
        return 1.0 / self.integrated_gap()

    def _gap_polynomial(self):
        """Return the polynomial g(eta) = x_R(eta) - x_L(eta) and its critical etas in [0,1]."""
        from numpy.polynomial import Polynomial as _P
        diff = [cR - cL for cL, cR in zip(self.coefs_L, self.coefs_R)]
        gap = _P([1.0] + list(diff))
        candidates = [0.0, 1.0]
        for r in np.atleast_1d(gap.deriv().roots()):
            if abs(np.imag(r)) < 1e-10 and 0.0 < np.real(r) < 1.0:
                candidates.append(float(np.real(r)))
        return gap, candidates

    def min_gap(self) -> float:
        """Min wall-to-wall distance over eta in [0,1]; analytic polynomial min."""
        gap, candidates = self._gap_polynomial()
        return float(np.min(gap(np.array(candidates, dtype=float))))

    def pinch_eta(self) -> float:
        """eta in [0,1] that minimises the wall-to-wall distance (the pinch point)."""
        gap, candidates = self._gap_polynomial()
        values = gap(np.array(candidates, dtype=float))
        return float(candidates[int(np.argmin(values))])

    def pinch_point(self, h: float = 1.0) -> Tuple[float, float]:
        """Cartesian (x, y) of the pinch-point centre for cavity height h."""
        eta = self.pinch_eta()
        x_c = 0.5 * (self.x_left(eta) + self.x_right(eta))
        y_c = h * eta
        return float(x_c), float(y_c)

    def midline_point(self, h: float = 1.0, eta: float = 0.5) -> Tuple[float, float]:
        """Cartesian (x, y) of the cavity midline at `eta` — default 0.5 anchors at the centre."""
        x_c = 0.5 * (self.x_left(eta) + self.x_right(eta))
        y_c = h * eta
        return float(x_c), float(y_c)

    def _wall_poly(self, side: str):
        """numpy Polynomial for x_L(eta) or x_R(eta)."""
        from numpy.polynomial import Polynomial as _P
        coefs = self.coefs_L if side == "L" else self.coefs_R
        base  = 1.0 if side == "R" else 0.0
        return _P([base] + list(coefs))

    def min_distance_to_walls(self, x_c: float, y_c: float, h: float = 1.0) -> float:
        """Min Euclidean distance from (x_c, y_c) to either wall curve (x(eta), h*eta)."""
        from numpy.polynomial import Polynomial as _P
        y_part = _P([-y_c, h])
        best = np.inf
        for side in ("L", "R"):
            x_part = self._wall_poly(side) - _P([x_c])
            f = x_part * x_part + y_part * y_part
            candidates = [0.0, 1.0]
            for r in np.atleast_1d(f.deriv().roots()):
                if abs(np.imag(r)) < 1e-10 and 0.0 <= np.real(r) <= 1.0:
                    candidates.append(float(np.real(r)))
            best = min(best, float(np.min(f(np.array(candidates)))))
        return float(np.sqrt(max(best, 0.0)))

    def obstacle_clearance(
        self, r: float, h: float = 1.0, centre: "Tuple[float, float] | None" = None,
        *, include_lids: bool = True,
    ) -> float:
        """Signed clearance between a disc and the cavity boundary.

        With `include_lids=True` (default) measures distance to all four sides
        (left/right walls + top/bottom lids). With `include_lids=False` measures
        only side-wall distance — useful when the discs sit intentionally next
        to the lids and you want BO to keep them off the curved walls.
        Positive = disc fits, negative = disc penetrates a boundary."""
        x_c, y_c = centre if centre is not None else self.midline_point(h=h)
        d_walls  = self.min_distance_to_walls(x_c, y_c, h=h)
        if not include_lids:
            return d_walls - r
        d_lids   = min(y_c, h - y_c)  # floor and ceiling
        return min(d_walls, d_lids) - r

    def gap_penalty(self, d_star: float = 0.4, alpha: float = 250.0) -> float:
        """Hinge-quadratic: alpha * max(0, d_star - min_gap)^2."""
        shortfall = max(0.0, d_star - self.min_gap())
        return alpha * shortfall * shortfall

    def obstacle_wall_penalty(
        self, r: float, d_safe: float = 0.0, alpha: float = 250.0,
        h: float = 1.0, centre: "Tuple[float, float] | None" = None,
        *, include_lids: bool = True,
    ) -> float:
        """Hinge-quadratic: alpha * max(0, d_safe - clearance)^2. Zero when r <= 0.

        `include_lids` threads through to `obstacle_clearance` — pass False to
        penalise only side-wall proximity (ignoring top/bottom lids)."""
        if r <= 0.0:
            return 0.0
        shortfall = max(
            0.0, d_safe - self.obstacle_clearance(r, h=h, centre=centre, include_lids=include_lids),
        )
        return alpha * shortfall * shortfall


# **** Obstacle placement helpers ****

def vertical_disc_stack(
    params: "CavityParams",
    y_fracs: Sequence[float],
    r: float,
    *,
    eta_x: float = 0.5,
    lid_margin: float = 0.0,
    h: "float | None" = None,
    constant_volume: bool = True,
) -> "list[Tuple[float, float, float]]":
    """Build (x, y, r) triples for a stack of discs on one vertical line.

    Each y is clamped to [r + lid_margin, h - r - lid_margin] so every disc
    fits strictly between the lids — the requested `y_frac * h` is honoured
    when the cavity is tall enough, and pushed inward only when it isn't.
    """
    if h is None:
        h = params.height_for_unit_area() if constant_volume else 1.0
    x_c, _ = params.midline_point(h=h, eta=eta_x)
    y_lo, y_hi = r + lid_margin, h - r - lid_margin
    if y_lo > y_hi:
        raise ValueError(
            f"disc (r={r}) cannot fit in cavity (h={h:.4f}) with "
            f"lid_margin={lid_margin}: usable band [{y_lo:.4f}, {y_hi:.4f}] is empty"
        )
    return [
        (float(x_c), float(min(max(float(yf) * h, y_lo), y_hi)), float(r))
        for yf in y_fracs
    ]


# **** Mesh construction ****

def build_cavity_mesh(params: CavityParams, n: int = 100,
                      constant_volume: bool = True):
    """Deform a crossed UnitSquareMesh by TFI; optionally rescale for unit area."""
    mesh = UnitSquareMesh(n, n, "crossed")
    coords = mesh.coordinates()
    xi, eta = coords[:, 0].copy(), coords[:, 1].copy()
    coords[:, 0] = (1.0 - xi) * params.x_left(eta) + xi * params.x_right(eta)
    if constant_volume:
        coords[:, 1] *= params.height_for_unit_area()
    mesh.bounding_box_tree().build(mesh)  # needed for later point queries
    return mesh
