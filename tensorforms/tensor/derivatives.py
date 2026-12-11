"""The derivatives, each written with the formula we proved (no torsion). Plus X.lie(v), the Lie
derivative along a vector field (needs no metric). They are tensor methods: Tensor inherits Derivatives.

                 every index              wedged (form indices antisymmetrized)
    plain        d                       wedge_d          = d∧
    once         nabla     = d + Γ       wedge_nabla      = d∧ + Γ∧  (value indices)
                 dot_nabla = ∇·: X's row paired with ∇'s slot (the divergence)
    twice        curvature = R           wedge_curvature  = R∧       (value indices)

Γ and R come from the metric (no torsion), of the manifold each index belongs to: the tensor's own,
or one it sits in (then pulled back along the map).
Γ and R act on each index: + from the left on up indices, − from the right on down indices.
nabla and curvature act on every index. The wedged ones act only on value indices:
the form-index terms cancel (Γ is S-symmetric; R by the first Bianchi identity).
New form indices always go first among the form indices.
Γ and R come from the metric, so ∇, ∇∧ and both curvatures need one (d, d∧ and lie don't).
Results have no label (their indices carry the information); name one with X.label = ….
"""
import math

import numpy as np
import sympy as sp

from .index import Index
from .labels import _new_label
from ..errors import IndexMismatchError
from .products import _assert_same_manifold, _assert_tensor


# ---------------------------------------------------------------- the derivatives
class Derivatives:
    """The derivatives, as tensor methods (Tensor inherits them): X.d(), X.nabla(), X.lie(v), …"""

    def d(self):
        """Plain d: one new form index, first among the form indices. Needs only the coordinates."""
        nv = len(self._value_positions())                 # d's index goes first among the forms
        indices = (*self.indices[:nv], *_fresh_form_indices(self, 1), *self.indices[nv:])
        return type(self)(self.manifold, _d(self, nv), indices, None, copy=False)

    def wedge_d(self):
        """Wedge d: d∧X. Antisymmetrize X's form indices, take d, then (p+1)·Alt. No Γ."""
        p = len(self._form_positions())
        return _wedge_new(self.alt().d(), p, 1)._new(label=None)

    def nabla(self):
        """Covariant derivative: ∇X = dX + Γ on each index."""
        return self.d() + _on_each_index(self, lambda m: m.levi_civita())

    def wedge_nabla(self):
        """Wedge derivative: ∇∧X = d∧X + Γ on each value index."""
        p = len(self._form_positions())
        Xa = self.alt()                                   # wedge factors are antisymmetric first
        Y = Xa.d() + _on_each_index(Xa, lambda m: m.levi_civita(), values_only=True)
        return _wedge_new(Y, p, 1)._new(label=None)

    def dot_nabla(self):
        """Divergence: ∇·X = X's row (its first index, up) paired with ∇'s slot. A vector gives a
        scalar; T (μ↑ ν↓) gives (ν↓)."""
        s = self.indices[0] if self.indices else None
        if s is None or s.is_form or not s.is_up or s.space is not self.manifold.tangent:
            raise IndexMismatchError("dot_nabla: the first index must be an up value index in the tangent space")
        return self.nabla().tr(0, len(self._value_positions()))   # ∇'s slot: first among the forms

    def curvature(self):
        """Curvature operator: ∇∧∇X = R on each index. X is never differentiated."""
        return _on_each_index(self, lambda m: m.riemann())

    def wedge_curvature(self):
        """Wedge curvature: ∇∧∇∧X = R on each value index. X is never differentiated."""
        p = len(self._form_positions())
        Xa = self.alt()
        return _wedge_new(_on_each_index(Xa, lambda m: m.riemann(), values_only=True), p, 2)._new(label=None)

    def lie(self, v):
        """Lie derivative of X along the vector field v. The result has X's indices; no metric needed.
            L_v X = dX(v) − J on each up index + J on each down or form index,  J = (dv).as_value()
        dX(v) evaluates d's new form index (first among the form indices) on v."""
        _assert_tensor(v)
        _assert_same_manifold(self, v)
        if len(v.indices) != 1 or not v.indices[0].is_up or v.indices[0].is_form:
            raise IndexMismatchError(f"lie: v must be a vector, not {v.declaration()}")
        _assert_tangent_space(v)
        _assert_tangent_space(self)
        J = v.d().as_value()                                        # J^a_c = ∂_c v^a
        return self.d()(v) - _on_each_index(self, lambda m: J)                  # − on up, + on down and form


# ---------------------------------------------------------------- helpers

def _on_each_index(X, of, values_only=False):
    """of(m) acting on each of X's indices, added up, where m is the manifold the index's space
    belongs to: X's own, or one it sits in (then pulled back along the map: A's form indices become
    X's directions, its value indices stay in m's space). +A on an up index (A's ↓ summed, as in
    Av), −A on a down or form index (A's ↑ summed, as in wA). A = of(m) has value indices ↑ then ↓
    in m's space and may have form indices. The sum starts from zero, so with no index to act on
    it is the zero of the right shape."""
    from ..manifold.manifold import _iter_ambients
    M = X.manifold
    spaces = []
    for s in X.indices:
        if not (values_only and s.is_form) and s.space not in spaces:
            spaces.append(s.space)
    Y = None
    for space in spaces or [M.tangent]:
        m = next((m for m in (M, *_iter_ambients(M)) if m.tangent is space), None)
        if m is None:
            raise NotImplementedError("the indices must be in the tangent space of this manifold or one it sits in")
        A = of(m)
        if m is not M:
            A = M.map.pullback(A, *(A.indices[i].label for i in A._form_positions()))
        if (len(A._value_positions()) != 2 or not (A.indices[0].is_up and A.indices[1].is_down)
                or A.indices[0].space is not space or A.indices[1].space is not space):
            raise IndexMismatchError(f"A's value indices must be ↑ then ↓ in the index's space, not {A.declaration()}")
        if Y is None:
            nv = len(X._value_positions())           # A's form indices go first among X's forms
            Y = M.zeros(*X.indices[:nv], *_fresh_form_indices(X, len(A._form_positions())), *X.indices[nv:])
        for i, s in enumerate(X.indices):
            if (values_only and s.is_form) or s.space is not space:
                continue
            if s.is_up:
                Y = Y + X.apply(A, i, 1)
            else:
                Y = Y - X.apply(A, i, 0)
    return Y


def _assert_tangent_space(X):
    """The derivatives correct tangent-space indices only (Γ and R act there)."""
    if any(s.space is not X.manifold.tangent for s in X.indices):
        raise NotImplementedError("the indices must be in the tangent space")


def _fresh_form_indices(X, count):
    """`count` new form indices in the tangent space, with labels X doesn't use."""
    M, used = X.manifold, X._index_labels()
    fresh = []
    for _ in range(count):
        label = _new_label(M.tangent, M, used)
        used.append(label)
        fresh.append(Index(label, M.tangent, "down", "form"))
    return fresh


def _d(X, pos):
    """Plain d: one copy per coordinate, stacked as a new axis at pos."""
    D = np.stack([np.vectorize(lambda e, xi=xi: sp.diff(e, xi), otypes=[object])(X.data)
                  for xi in X.manifold.coords], axis=-1)
    return np.moveaxis(D, -1, pos)


def _wedge_new(Y, p, new):
    """Wedge `new` new form indices with X's p form indices: C(p+new; new, p) · Alt."""
    if p == 0:
        return Y
    return Y.alt() * sp.Rational(math.factorial(p + new), math.factorial(new) * math.factorial(p))
