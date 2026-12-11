"""Map: the translation from one manifold's coordinates to another's.

A submanifold C's map writes each of its ambient's coordinates in C's: {x: cos(u), y: sin(u)}.
It is not a tensor: coordinates are not a vector (they change to other coordinates non-linearly),
so it has no ∇, @, + or raising. d of it, the translation of arrows, is a tensor: E.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import sympy as sp

from ..errors import InvalidCoordinateError
from ..tensor.index import Index
from ..tensor.labels import _new_label
from ..tensor.tensor import Tensor


@dataclass(frozen=True, eq=False, repr=False)
class Map:
    """From `source` to `target`: {target coordinate: expression in source's coordinates}, every
    target coordinate given. Made once, never changed: frozen, and its rule is read-only."""
    source: object
    target: object
    rule: object

    def __post_init__(self):
        rule, source, target = self.rule, self.source, self.target
        if not isinstance(rule, dict):
            raise TypeError(f"map: must be a dictionary {{ambient coordinate: expression}}; got {type(rule).__name__}")
        if set(rule) != set(target.coords):
            raise InvalidCoordinateError(f"map: must give every ambient coordinate {tuple(target.coords)}; got {tuple(rule)}")
        data = {x: sp.sympify(rule[x]) for x in target.coords}       # in the target's coordinate order
        stray = {s for e in data.values() for s in e.free_symbols} & (set(target.coords) - set(source.coords))
        if stray:
            raise InvalidCoordinateError(f"map: uses {sorted(stray, key=str)}, ambient coordinates that aren't among {tuple(source.coords)}")
        object.__setattr__(self, "rule", MappingProxyType(data))      # read-only

    def d(self):
        """E (a↑ μ): the translation of arrows, E(∂_μ) = the source's ∂_μ in the target's components.
        A tensor on the source; a in the target's tangent space."""
        S, T = self.source, self.target
        data = np.array([[sp.diff(e, u) for u in S.coords] for e in self.rule.values()], dtype=object)
        a = Index(_new_label(T.tangent, S, []), T.tangent)
        mu = Index(_new_label(S.tangent, S, [a.label]), S.tangent).form
        return Tensor(S, data, [a.up, mu], copy=False)

    def __repr__(self):
        return repr(dict(self.rule))
