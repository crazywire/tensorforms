"""Map: the translation from one manifold's coordinates to another's.

A submanifold C's map writes each of its ambient's coordinates in C's: {x: cos(u), y: sin(u)}.
It is not a tensor: coordinates are not a vector (they change to other coordinates non-linearly),
so it has no ∇, @, + or raising. d of it, the translation of arrows, is a tensor: E.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import sympy as sp

from ..errors import IndexMismatchError, InvalidCoordinateError, ManifoldMismatchError
from ..tensor.index import Index
from ..tensor.labels import _new_label
from ..tensor.products import _assert_tensor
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
        """E = dX (a↑ μ): the translation of arrows, E(∂_μ) = the source's ∂_μ in the target's components.
        A tensor on the source; a in the target's tangent space."""
        S, T = self.source, self.target
        data = np.array([[sp.diff(e, u) for u in S.coords] for e in self.rule.values()], dtype=object)
        a = Index(_new_label(T.tangent, S, []), T.tangent)
        mu = Index(_new_label(S.tangent, S, [a.label]), S.tangent).form
        return Tensor(S, data, [a.up, mu], copy=False)

    def tension(self):
        """τ = tr(h⁻¹ ∇E) = ∇·(h⁻¹ Eᵀ) (a↑): the tension field (Eells and Sampson), E = self.d(). Eᵀ
        puts E's source slot first, h⁻¹ raises it, and the divergence pairs it with ∇'s slot (∇h⁻¹ = 0, so
        raising before ∇ is the same). ∇ corrects each slot with its own manifold's Γ. A plain trace
        (not divided by the dimension, unlike the mean curvature vector: τ = n H). τ = 0: a geodesic
        for a worldline, Nambu–Goto for a string; any labels. Needs the source's metric, so a null
        submanifold (a light ray) is refused."""
        return self.d().as_value().T.raise_(0).dot_nabla()

    def along(self, X):
        """X, a tensor on the target (or a manifold further up), read at the source's points: the rule
        substituted into its components. Every index keeps its label, arrow, type and space, e.g.
        L.map.along(B.g) is B's metric along L, still taking B's vectors. A pullback of no index."""
        return self._pullback(X, ())

    def pullback(self, X, *indices):
        """X, a tensor on the target (or a manifold further up), carried onto the source: the rule
        substituted into its components, then each down or form index multiplied by E = self.d().
        Up indices only when source and target have the same dimension (a change of coordinates):
        each is multiplied by E⁻¹. Otherwise an up index may point off the source, so it is refused.
        With indices named (by label or Index), only those are carried; the others stay in their
        space, e.g. C.map.pullback(Γ, "μ"): Γ along C, its values still in the ambient's.
        Each index keeps its label, arrow and type."""
        return self._pullback(X, indices or None)

    def _pullback(self, X, indices):
        """pullback carrying the named indices: None for all of them, () for none (along). From
        further up, one map at a time."""
        _assert_tensor(X)
        _assert_on_target(self, X)
        S, P = self.source, self.target
        if X.manifold is not P:
            X = P.map._pullback(X, indices)                    # first onto the target, then here
        carried = range(len(X.indices)) if indices is None else sorted({X.position(i) for i in indices})
        for i in carried:
            s = X.indices[i]
            if s.is_up and S.dim != P.dim:
                raise IndexMismatchError(f"pullback: {s.label} is an up index; only down and form indices carry over "
                                         f"(up indices only when the dimensions match: a change of coordinates)")
            if s.space is not P.tangent:
                raise NotImplementedError(f"pullback: index {s.label} is not in {P.tangent.label}")
        at = self.rule
        data = np.vectorize(lambda e: sp.sympify(e).subs(at, simultaneous=True), otypes=[object])(X.data)
        Y = Tensor(S, data, X.indices, copy=False)             # X along the source: still the target's indices
        if not carried:
            return Y
        E = self.d().as_value()                                # (a↑ μ↓): E^a_μ = ∂x^a/∂u^μ
        if any(X.indices[i].is_up for i in carried):
            Einv = E.inverse()                                 # (μ↑ a↓): ∂u^μ/∂x^a; E has full rank (checked at creation)
        for i in carried:                                      # each index in place: E on down and form, E⁻¹ on up
            Y = Y.apply(Einv, i, 1) if X.indices[i].is_up else Y.apply(E, i, 0)
        return Y.relabel_indices({i: s.label for i, s in enumerate(X.indices)})   # each keeps its label

    def __repr__(self):
        return repr(dict(self.rule))


def _assert_on_target(F, X):
    """X must be on F's target, or a manifold further up."""
    from .manifold import _iter_ambients
    if X.manifold is not F.target and X.manifold not in _iter_ambients(F.target):
        raise ManifoldMismatchError("the tensor must be on an ambient manifold")
