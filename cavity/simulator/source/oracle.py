"""BO-facing oracle: design vector q -> scalar to maximise, with warm-start pool."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .config import ValueSpec
from .fluid import Fluid, Newtonian
from .geometry import CavityParams
from .interpolator import Interpolator
from .objective import Objective
from .solution import Solution
from .solver import solve_cavity


_DEFAULT_WALL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "a1": (-0.7, 0.7),
    "a2": (-0.5, 0.5),
    "a3": (-0.9, 0.9),
    "a4": (-0.6, 0.6),
}


def _value_spec_or_default(v, fallback_bounds=None) -> ValueSpec:
    """Coerce constructor arg (scalar / 2-tuple / ValueSpec) into a ValueSpec."""
    if isinstance(v, ValueSpec):
        return v
    if isinstance(v, tuple) and len(v) == 2 and not isinstance(v[0], (str, dict)):
        return ValueSpec(tunable=True, bounds=tuple(map(float, v)))
    return ValueSpec(tunable=False, value=float(v))


class CavityOracle:
    """Wraps the solver + interpolator + objective behind a single `evaluate(q)` call.

    Design vector layout: tunable LEFT-wall coefs (a_k for k where wall_specs[k]
    is tunable), then tunable RIGHT-wall coefs in the same order, then Re (only
    if tunable), then Lambda (only if tunable), then obstacle_radius (only if
    tunable). Fixed coefficients/scalars are filled in from the spec at solve time.
    """

    def __init__(
        self,
        *,
        wall_degree: int = 5,
        n_mesh: int = 80,
        Re: Union[float, Tuple[float, float], ValueSpec] = 10.0,
        Lambda: Union[float, Tuple[float, float], ValueSpec] = -1.0,
        obstacle_radius: Union[float, Tuple[float, float], ValueSpec] = 0.0,
        obstacle_sigma: float = 1000.0,
        fluid: "Fluid | None" = None,
        wall_bounds: "Dict[str, Tuple[float, float]] | None" = None,
        wall_specs: "Sequence[ValueSpec] | None" = None,
        constant_volume: bool = True,
        objective: "Objective | None" = None,
        interpolator: "Interpolator | None" = None,
        failure_score: float = -1e6,
    ):
        if wall_degree < 3:
            raise ValueError("wall_degree must be >= 3 (cubic minimum)")

        self._Re_spec       = _value_spec_or_default(Re)
        self._Lambda_spec   = _value_spec_or_default(Lambda)
        self._obstacle_spec = _value_spec_or_default(obstacle_radius)
        self.obstacle_sigma = float(obstacle_sigma)
        if fluid is not None and self._Re_spec.tunable:
            raise ValueError("cannot vary Re in q when a fluid is explicitly provided")

        self.wall_degree     = wall_degree
        self.n_mesh          = n_mesh
        self.constant_volume = constant_volume
        self._fluid          = fluid
        self.wall_bounds     = wall_bounds or _DEFAULT_WALL_BOUNDS
        self.objective       = objective or Objective()
        self.failure_score   = float(failure_score)

        # Per-coef wall spec: explicit list takes priority; otherwise build from wall_bounds (all tunable).
        if wall_specs is not None:
            if len(wall_specs) != wall_degree - 1:
                raise ValueError(
                    f"wall_specs has length {len(wall_specs)}, "
                    f"expected wall_degree-1 = {wall_degree - 1}"
                )
            self.wall_specs: Tuple[ValueSpec, ...] = tuple(wall_specs)
        else:
            self.wall_specs = tuple(
                ValueSpec(tunable=True, bounds=self.wall_bounds[f"a{k+1}"])
                for k in range(wall_degree - 1)
            )

        self.interpolator = interpolator or Interpolator(bounds=self.bounds)

    # **** Shape / bounds / names ****

    @property
    def n_tun_walls_per_side(self) -> int:
        return sum(s.tunable for s in self.wall_specs)

    @property
    def dim(self) -> int:
        return (
            2 * self.n_tun_walls_per_side
            + int(self._Re_spec.tunable)
            + int(self._Lambda_spec.tunable)
            + int(self._obstacle_spec.tunable)
        )

    @property
    def bounds(self) -> np.ndarray:
        out = []
        for side in ("L", "R"):
            for s in self.wall_specs:
                if s.tunable:
                    out.append(s.bounds)
        if self._Re_spec.tunable:
            out.append(self._Re_spec.bounds)
        if self._Lambda_spec.tunable:
            out.append(self._Lambda_spec.bounds)
        if self._obstacle_spec.tunable:
            out.append(self._obstacle_spec.bounds)
        return np.asarray(out, dtype=float) if out else np.zeros((0, 2))

    @property
    def param_names(self) -> List[str]:
        names: List[str] = []
        for side in ("L", "R"):
            for k, s in enumerate(self.wall_specs):
                if s.tunable:
                    names.append(f"a{k+1}{side}")
        if self._Re_spec.tunable:
            names.append("Re")
        if self._Lambda_spec.tunable:
            names.append("Lambda")
        if self._obstacle_spec.tunable:
            names.append("obstacle_radius")
        return names

    # **** q unpacking ****

    def _unpack(self, q: np.ndarray) -> Tuple[CavityParams, float, float, float]:
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.size != self.dim:
            raise ValueError(f"q has size {q.size}, expected {self.dim}")

        n_tun = self.n_tun_walls_per_side
        a_L: List[float] = []
        a_R: List[float] = []
        iL, iR = 0, n_tun
        for s in self.wall_specs:
            if s.tunable:
                a_L.append(float(q[iL])); iL += 1
                a_R.append(float(q[iR])); iR += 1
            else:
                a_L.append(s.value)
                a_R.append(s.value)
        params = CavityParams.from_coefs(a_L=tuple(a_L), a_R=tuple(a_R))

        idx = 2 * n_tun
        if self._Re_spec.tunable:
            Re = float(q[idx]); idx += 1
        else:
            Re = self._Re_spec.value
        if self._Lambda_spec.tunable:
            Lambda = float(q[idx]); idx += 1
        else:
            Lambda = self._Lambda_spec.value
        if self._obstacle_spec.tunable:
            obstacle_radius = float(q[idx])
        else:
            obstacle_radius = self._obstacle_spec.value
        return params, Re, Lambda, obstacle_radius

    # **** Named-dict interface ****

    def dict_to_q(self, params: Dict[str, float]) -> np.ndarray:
        names = self.param_names
        missing = [n for n in names if n not in params]
        if missing:
            raise ValueError(f"missing values for: {missing}")
        unknown = [k for k in params if k not in names]
        if unknown:
            raise ValueError(f"unknown parameters: {unknown}")
        return np.asarray([float(params[n]) for n in names], dtype=float)

    def q_to_dict(self, q: np.ndarray) -> Dict[str, float]:
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.size != self.dim:
            raise ValueError(f"q has size {q.size}, expected {self.dim}")
        return dict(zip(self.param_names, q.tolist()))

    def solve_dict(self, params: Dict[str, float]) -> Solution:
        return self.solve(self.dict_to_q(params))

    def evaluate_dict(self, params: Dict[str, float]) -> float:
        return self.evaluate(self.dict_to_q(params))

    # **** Solve + evaluate (numpy q) ****

    def solve(self, q: np.ndarray) -> Solution:
        params, Re, Lambda, obstacle_radius = self._unpack(q)
        fluid = self._fluid if self._fluid is not None else Newtonian(Re=Re)
        sol = solve_cavity(
            params, Re=Re, n=self.n_mesh, Lambda=Lambda,
            fluid=fluid, w_init=self.interpolator.lookup(q),
            constant_volume=self.constant_volume,
            obstacle_radius=obstacle_radius,
            obstacle_sigma=self.obstacle_sigma,
        )
        self.interpolator.add(
            q, sol.dof_vector,
            Re=Re, Lambda=Lambda, D=sol.dissipation, area=sol.area,
        )
        return sol

    def evaluate(self, q: np.ndarray) -> float:
        try:
            return self.objective(self.solve(q))
        except RuntimeError:
            return self.failure_score

    def __call__(self, q: np.ndarray) -> float:
        return self.evaluate(q)

    # **** Factories: dict / YAML ****

    @classmethod
    def from_dict(cls, config: Dict) -> "CavityOracle":
        """Build from a structured dict; see configs/*.yaml for examples."""
        cfg = dict(config)
        wall_block   = cfg.pop("wall", {})
        solver_block = cfg.pop("solver", {})
        obj_block    = cfg.pop("objective", None)

        wall_degree = int(wall_block.get("degree", 5))
        coefs = wall_block.get("coefs", {})
        wall_specs: List[ValueSpec] = []
        for k in range(wall_degree - 1):
            key = f"a{k+1}"
            if key not in coefs:
                raise ValueError(f"wall.coefs missing entry for {key!r}")
            wall_specs.append(ValueSpec.from_dict(coefs[key]))

        kwargs: Dict = {
            "wall_degree":     wall_degree,
            "wall_specs":      wall_specs,
            "n_mesh":          int(solver_block.get("n_mesh", 80)),
            "constant_volume": bool(solver_block.get("constant_volume", True)),
        }
        if "Re" in cfg:              kwargs["Re"]              = ValueSpec.from_dict(cfg.pop("Re"))
        if "Lambda" in cfg:          kwargs["Lambda"]          = ValueSpec.from_dict(cfg.pop("Lambda"))
        if "obstacle_radius" in cfg: kwargs["obstacle_radius"] = ValueSpec.from_dict(cfg.pop("obstacle_radius"))
        if "obstacle_sigma" in cfg:  kwargs["obstacle_sigma"]  = float(cfg.pop("obstacle_sigma"))
        if "failure_score" in cfg:
            kwargs["failure_score"] = float(cfg.pop("failure_score"))
        if obj_block is not None:
            kwargs["objective"] = Objective(**obj_block)

        leftover = set(cfg) - {"wall", "solver", "objective"}
        if leftover:
            raise ValueError(f"unknown top-level config keys: {leftover}")
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "CavityOracle":
        import yaml
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))
