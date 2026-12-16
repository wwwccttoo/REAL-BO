"""Generalised-Newtonian fluids: constant viscosity and power-law."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from dolfin import Constant, grad, inner, sqrt, sym


# **** Base ****

class Fluid(ABC):
    """Maps a velocity Function to a UFL viscosity expression."""
    @abstractmethod
    def viscosity(self, u): ...


# **** Newtonian ****

@dataclass(frozen=True)
class Newtonian(Fluid):
    Re: float

    def viscosity(self, u):
        return Constant(1.0 / self.Re)


# **** Power-law ****

@dataclass(frozen=True)
class PowerLaw(Fluid):
    """eta = K * (gd + eps)^(n-1). n=1 recovers Newtonian."""
    K: float
    n: float
    eps: float = 1e-6

    @classmethod
    def from_Re(cls, Re: float, n: float) -> "PowerLaw":
        return cls(K=1.0 / Re, n=n)

    def viscosity(self, u):
        D = sym(grad(u))
        gd = sqrt(2.0 * inner(D, D) + Constant(1e-14))  # avoid NaN derivative at gd=0
        return Constant(self.K) * (gd + Constant(self.eps)) ** Constant(self.n - 1.0)
