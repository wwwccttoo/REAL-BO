"""Pre-solve previews + Plotter class to render flow fields from a Solution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from dolfin import (
    FiniteElement, FunctionSpace, Point, grad, inner, project, sqrt, sym,
)

from .fluid import Fluid
from .geometry import CavityParams, build_cavity_mesh
from .solution import Solution
from .solver import reconstruct


@dataclass
class PlotStyle:
    """Per-axes font/tick/spine knobs. Pass to Plotter or the preview_* helpers."""
    title_size:    float = 14
    label_size:    float = 12
    tick_size:     float = 11
    spine_width:   float = 1.5
    outline_width: float = 2.0
    figsize:       Tuple[float, float] = (7.0, 6.0)


_DEFAULT_STYLE = PlotStyle()


def _new_ax(style: PlotStyle = _DEFAULT_STYLE):
    import matplotlib.pyplot as plt
    _, ax = plt.subplots(figsize=style.figsize)
    return ax


def _apply_style(ax, style: PlotStyle):
    for spine in ax.spines.values():
        spine.set_linewidth(style.spine_width)
    ax.tick_params(labelsize=style.tick_size, width=style.spine_width)
    ax.xaxis.label.set_size(style.label_size)
    ax.yaxis.label.set_size(style.label_size)
    ax.title.set_size(style.title_size)


def _outline(ax, params: CavityParams, h: float, width: float):
    eta = np.linspace(0.0, 1.0, 300)
    xL, xR = params.x_left(eta), params.x_right(eta)
    y = eta * h
    ax.plot(xL, y, "k-", linewidth=width)
    ax.plot(xR, y, "k-", linewidth=width)
    ax.plot([xL[0],  xR[0]],  [0.0, 0.0], "k-", linewidth=width)
    ax.plot([xL[-1], xR[-1]], [h, h],     "k-", linewidth=width)


# **** Pre-solve previews ****

def preview_shape(params: CavityParams, ax=None, constant_volume: bool = True,
                  style: PlotStyle = _DEFAULT_STYLE):
    """Outline + fill only; no mesh, no solve."""
    ax = ax or _new_ax(style)
    h = params.height_for_unit_area() if constant_volume else 1.0
    eta = np.linspace(0.0, 1.0, 300)
    xL, xR = params.x_left(eta), params.x_right(eta)
    y = eta * h
    ax.fill(np.concatenate([xL, xR[::-1]]),
            np.concatenate([y,  y[::-1]]),
            color="lightsteelblue", alpha=0.5)
    _outline(ax, params, h, style.outline_width)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    _apply_style(ax, style)
    return ax


def preview_mesh(params: CavityParams, n: int = 40, ax=None,
                 constant_volume: bool = True, style: PlotStyle = _DEFAULT_STYLE):
    """Triangulated mesh + outline."""
    import matplotlib.tri as mtri

    ax = ax or _new_ax(style)
    mesh = build_cavity_mesh(params, n=n, constant_volume=constant_volume)
    coords = mesh.coordinates()
    triang = mtri.Triangulation(coords[:, 0], coords[:, 1], mesh.cells())
    ax.triplot(triang, color="0.35", linewidth=0.4)
    h = params.height_for_unit_area() if constant_volume else 1.0
    _outline(ax, params, h, style.outline_width)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    _apply_style(ax, style)
    return ax


# **** Post-solve renderer ****

class Plotter:
    """Reconstruct FEniCS fields from a Solution and render them."""

    def __init__(self, sol: Solution, fluid: "Fluid | None" = None,
                 ng: int = 200, style: "PlotStyle | None" = None):
        self.sol, self.fluid, self.ng = sol, fluid, ng
        self.style = style or PlotStyle()
        self.u, self.p, self.mesh = reconstruct(sol)
        self._CG1 = FunctionSpace(self.mesh, FiniteElement("CG", self.mesh.ufl_cell(), 1))
        self._h = float(self.mesh.coordinates()[:, 1].max())

    # ---- scalar-field helpers ----

    def _tricontourf(self, ax, expr, label, cmap, percentile_clip=None, signed=False):
        """Project UFL expression to P1 vertex values and tricontourf, with optional percentile clip.

        `percentile_clip` (e.g. 97) clips the top 100-p% of |values| so corner
        singularities don't dominate the colorbar.
        """
        import matplotlib.tri as mtri
        f = project(expr, self._CG1)
        vals = f.compute_vertex_values(self.mesh)
        coords = self.mesh.coordinates()
        triang = mtri.Triangulation(coords[:, 0], coords[:, 1], self.mesh.cells())

        if percentile_clip is None:
            vmin, vmax, extend = vals.min(), vals.max(), "neither"
        elif signed:
            m = float(np.percentile(np.abs(vals), percentile_clip))
            vmin, vmax, extend = -m, m, "both"
        else:
            vmin, vmax = vals.min(), float(np.percentile(vals, percentile_clip))
            extend = "max"

        levels = np.linspace(vmin, vmax, 30)
        cs = ax.tricontourf(triang, vals, levels=levels, cmap=cmap, extend=extend)
        cbar = ax.figure.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(label, fontsize=self.style.label_size)
        cbar.ax.tick_params(labelsize=self.style.tick_size)
        _outline(ax, self.sol.params, self._h, self.style.outline_width)
        ax.set_aspect("equal")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        _apply_style(ax, self.style)
        return ax

    # ---- public plot methods ----

    def velocity_magnitude(self, ax=None):
        return self._tricontourf(
            ax or _new_ax(self.style),
            sqrt(inner(self.u, self.u)), "|u|", cmap="viridis",
        )

    def pressure(self, ax=None, percentile_clip=99):
        return self._tricontourf(
            ax or _new_ax(self.style),
            self.p, "p", cmap="RdBu_r",
            percentile_clip=percentile_clip, signed=True,
        )

    def vorticity(self, ax=None, percentile_clip=99):
        omega = self.u[1].dx(0) - self.u[0].dx(1)
        return self._tricontourf(
            ax or _new_ax(self.style),
            omega, r"$\omega$", cmap="RdBu_r",
            percentile_clip=percentile_clip, signed=True,
        )

    def strain_rate(self, ax=None, percentile_clip=97):
        gd = sqrt(2.0 * inner(sym(grad(self.u)), sym(grad(self.u))))
        return self._tricontourf(
            ax or _new_ax(self.style),
            gd, r"$\dot\gamma$", cmap="viridis",
            percentile_clip=percentile_clip,
        )

    def viscosity(self, ax=None, percentile_clip=97):
        if self.fluid is None:
            raise ValueError("viscosity() requires Plotter(..., fluid=...)")
        return self._tricontourf(
            ax or _new_ax(self.style),
            self.fluid.viscosity(self.u), r"$\eta$", cmap="viridis",
            percentile_clip=percentile_clip,
        )

    def streamlines(self, ax=None):
        ax = ax or _new_ax(self.style)
        X, Y, U, V = self._sample_grid()
        speed = np.sqrt(np.nan_to_num(U) ** 2 + np.nan_to_num(V) ** 2)
        strm = ax.streamplot(X, Y, U, V, color=speed, cmap="viridis",
                             density=2.0, linewidth=1.0)
        cbar = ax.figure.colorbar(strm.lines, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("|u|", fontsize=self.style.label_size)
        cbar.ax.tick_params(labelsize=self.style.tick_size)
        _outline(ax, self.sol.params, self._h, self.style.outline_width)
        ax.set_aspect("equal")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        _apply_style(ax, self.style)
        return ax

    def lid_arrows(self, ax, scale: float = 0.20, n_arrows: int = 3,
                   top_color: str = "firebrick", bottom_color: str = "navy"):
        """Overlay arrows on top and bottom lids; arrow length ∝ lid speed.

        Adds a small legend box in the upper-left axes corner showing both
        lid velocities. Skips bottom arrows when Lambda = 0.
        """
        Lambda = float(self.sol.Lambda)
        h = self._h
        xs = np.linspace(0.18, 0.82, n_arrows)
        arrow_kw = dict(arrowstyle="-|>", lw=2.5, mutation_scale=24)

        for x in xs:
            ax.annotate("", xy=(x + scale, h), xytext=(x, h),
                        arrowprops=dict(color=top_color, **arrow_kw))
        if abs(Lambda) > 1e-9:
            L = scale * abs(Lambda)
            sign = float(np.sign(Lambda))
            for x in xs:
                ax.annotate("", xy=(x + sign * L, 0), xytext=(x, 0),
                            arrowprops=dict(color=bottom_color, **arrow_kw))

        legend = (rf"$U_{{\mathrm{{top}}}} = +1.00$" + "\n"
                  rf"$U_{{\mathrm{{bot}}}} = {Lambda:+.2f}$")
        ax.text(0.02, 0.98, legend, transform=ax.transAxes,
                ha="left", va="top", fontsize=self.style.label_size,
                color="black",
                bbox=dict(boxstyle="round,pad=0.35",
                          facecolor="white", edgecolor="0.5", alpha=0.92))
        return ax

    def mesh_overlay(self, ax=None):
        import matplotlib.tri as mtri
        ax = ax or _new_ax(self.style)
        coords = self.mesh.coordinates()
        triang = mtri.Triangulation(coords[:, 0], coords[:, 1], self.mesh.cells())
        ax.triplot(triang, color="0.35", linewidth=0.3)
        _outline(ax, self.sol.params, self._h, self.style.outline_width)
        ax.set_aspect("equal")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        _apply_style(ax, self.style)
        return ax

    # ---- streamline sampling ----

    def _sample_grid(self):
        coords = self.mesh.coordinates()
        gx = np.linspace(coords[:, 0].min() - 0.02, coords[:, 0].max() + 0.02, self.ng)
        gy = np.linspace(coords[:, 1].min() - 0.02, coords[:, 1].max() + 0.02, self.ng)
        X, Y = np.meshgrid(gx, gy)
        U = np.full_like(X, np.nan)
        V = np.full_like(X, np.nan)
        tree = self.mesh.bounding_box_tree()
        n_cells = self.mesh.num_cells()
        for j in range(self.ng):
            for i in range(self.ng):
                pt = Point(float(gx[i]), float(gy[j]))
                if tree.compute_first_entity_collision(pt) < n_cells:
                    uv = self.u(pt)
                    U[j, i] = uv[0]
                    V[j, i] = uv[1]
        # NaN-mask points inside any obstacle disc so streamplot stops at the
        # disc boundary instead of tracing noise through the ~zero-velocity core.
        for x_c, y_c, r_c in getattr(self.sol, "obstacles", ()):
            inside = (X - x_c) ** 2 + (Y - y_c) ** 2 < r_c ** 2
            U[inside] = np.nan
            V[inside] = np.nan
        return X, Y, U, V
