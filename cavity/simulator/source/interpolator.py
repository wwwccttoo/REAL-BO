"""Warm-start pool: (design vector, dof vector) pairs with NN lookup + npz persistence."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np


class Interpolator:
    """Stores (q, dof_vector) pairs; lookup returns nearest dof_vector in standardised q-space."""

    def __init__(self, bounds: "np.ndarray | None" = None):
        self._Q: list[np.ndarray] = []
        self._W: list[np.ndarray] = []
        self._meta: dict[str, list] = {}
        self._bounds = None if bounds is None else np.asarray(bounds, dtype=float)

    def __len__(self) -> int:
        return len(self._Q)

    # **** Population ****

    def add(self, q: np.ndarray, dof_vector: np.ndarray, **meta) -> None:
        q = np.asarray(q, dtype=float)
        w = np.asarray(dof_vector, dtype=float)
        if self._Q and q.shape != self._Q[0].shape:
            raise ValueError(f"q shape {q.shape} != pool shape {self._Q[0].shape}")
        if self._Q and w.shape != self._W[0].shape:
            raise ValueError(f"dof shape {w.shape} != pool shape {self._W[0].shape}")
        self._Q.append(q.copy())
        self._W.append(w.copy())
        for k, v in meta.items():
            self._meta.setdefault(k, []).append(v)

    # **** Lookup ****

    def lookup(self, q: np.ndarray) -> "np.ndarray | None":
        if not self._Q:
            return None
        q = np.asarray(q, dtype=float)
        Q = np.stack(self._Q)
        d = np.linalg.norm((Q - q) / self._scale(), axis=1)
        return self._W[int(np.argmin(d))].copy()

    def _scale(self) -> np.ndarray:
        if self._bounds is not None:
            return np.maximum(self._bounds[:, 1] - self._bounds[:, 0], 1e-12)
        # Fall back to std of observations; guard against zero-std dims
        s = np.stack(self._Q).std(axis=0)
        s[s < 1e-12] = 1.0
        return s

    # **** Persistence (npz) ****

    def save(self, path: Union[str, Path]) -> None:
        if not self._Q:
            raise ValueError("empty Interpolator; nothing to save")
        payload = {"Q": np.stack(self._Q), "W": np.stack(self._W)}
        if self._bounds is not None:
            payload["bounds"] = self._bounds
        for k, vs in self._meta.items():
            payload[f"meta_{k}"] = np.asarray(vs)
        np.savez_compressed(Path(path), **payload)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Interpolator":
        data = np.load(Path(path))
        bounds = data["bounds"] if "bounds" in data.files else None
        obj = cls(bounds=bounds)
        obj._Q = [row for row in data["Q"]]
        obj._W = [row for row in data["W"]]
        for k in data.files:
            if k.startswith("meta_"):
                obj._meta[k[5:]] = list(data[k])
        return obj
