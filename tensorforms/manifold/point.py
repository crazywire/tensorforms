"""Point: a point of a manifold, given by a value for each of its coordinates.

A point is not a tensor: its coordinates are not a vector (they change to other coordinates
non-linearly), so it has no ∇, @, + or raising. Its values may depend on coordinates (of its own
manifold, or of a submanifold whose map it is); d of it, how each coordinate changes, is a tensor.
"""

import numpy as np
import sympy as sp

from ..errors import InvalidCoordinateError
from ..tensor.index import Index
from ..tensor.labels import _new_label
from ..tensor.tensor import Tensor


class Point:
    """A point of `manifold`: {coordinate: value}, every coordinate given. The values may depend
    on the coordinates of `moves_with` (default: the manifold itself)."""

    def __init__(self, manifold, values, moves_with=None):
        if not isinstance(values, dict):
            raise TypeError(f"point: must be a dictionary {{coordinate: value}}; got {type(values).__name__}")
        M, W = manifold, moves_with or manifold
        if set(values) != set(M.coords):
            raise InvalidCoordinateError(f"point: must give every coordinate {tuple(M.coords)}; got {tuple(values)}")
        data = {x: sp.sympify(values[x]) for x in M.coords}
        stray = {s for e in data.values() for s in e.free_symbols} & (set(M.coords) - set(W.coords))
        if stray:
            raise InvalidCoordinateError(f"point: uses {sorted(stray, key=str)}, coordinates that aren't among {tuple(W.coords)}")
        self.manifold, self._moves_with, self._values = M, W, data

    @property
    def values(self):
        """{coordinate: value}, in the manifold's coordinate order."""
        return dict(self._values)

    def d(self):
        """dX (a↑ μ): how each coordinate a of the manifold changes along each coordinate μ it
        moves with. A tensor on what the point moves with; for a submanifold's map it is E."""
        M, W = self.manifold, self._moves_with
        data = np.array([[sp.diff(e, u) for u in W.coords] for e in self._values.values()], dtype=object)
        a = Index(_new_label(M.tangent, W, []), M.tangent)
        mu = Index(_new_label(W.tangent, W, [a.label]), W.tangent).form
        return Tensor(W, data, [a.up, mu], copy=False)

    def __repr__(self):
        return repr(self._values)
