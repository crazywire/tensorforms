"""The derivatives, each written with the formula we proved (no torsion). Plus X.lie(v), the Lie
derivative along a vector field (needs no metric). They are tensor methods: Tensor inherits Derivatives.

                 every index              wedged (form indices antisymmetrized)
    plain        d                       wedge_d          = d∧
    once         nabla     = d + Γ       wedge_nabla      = d∧ + Γ∧  (value indices)
    twice        curvature = R           wedge_curvature  = R∧       (value indices)

Γ and R always come from the manifold (no torsion: Γ is built from the metric).
Corrections: + from the left on up indices, − from the right on down indices.
nabla and curvature correct every index. The wedged ones correct only value indices:
the form-index corrections cancel because Γ is S-symmetric.
New form indices always go first among the form indices.
On a manifold with no metric: nabla is d, wedge_nabla is d∧, and both curvatures are zero.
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
        """Covariant derivative: ∇X = dX + Γ's corrections."""
        M = self.manifold
        if not M.has_metric():
            return self.d()
        _assert_tangent_space(self)
        return self.d() + _corrections(self, M.levi_civita())

    def wedge_nabla(self):
        """Wedge derivative: ∇∧X = d∧X + Γ's corrections on value indices."""
        p = len(self._form_positions())
        Xa = self.alt()                                   # wedge factors are antisymmetric first
        Y = Xa.d()
        M = self.manifold
        if M.has_metric():
            _assert_tangent_space(self)
            Y = Y + _corrections(Xa, M.levi_civita(), values_only=True)
        return _wedge_new(Y, p, 1)._new(label=None)

    def curvature(self):
        """Curvature operator: ∇∧∇X = R's corrections. X is never differentiated."""
        _assert_tangent_space(self)
        return _corrections(self, _riemann(self.manifold))

    def wedge_curvature(self):
        """Wedge curvature: ∇∧∇∧X = R's corrections on value indices. X is never differentiated."""
        p = len(self._form_positions())
        Xa = self.alt()
        _assert_tangent_space(self)
        return _wedge_new(_corrections(Xa, _riemann(self.manifold), values_only=True), p, 2)._new(label=None)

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
        return self.d()(v) - _corrections(self, J)                  # − on up, + on down and form


# ---------------------------------------------------------------- helpers

def _corrections(X, A, values_only=False):
    """The sum of A's correction on each of X's indices: +A on an up index (A's ↓ summed, as in Av),
    −A on a down or form index (A's ↑ summed, as in wA). A is a matrix, ↑ then ↓, with any form
    indices. The sum starts from zero, so with nothing to correct it is the zero of the right shape."""
    if len(A._value_positions()) != 2 or not (A.indices[0].is_up and A.indices[1].is_down):
        raise IndexMismatchError(f"A's value indices must be ↑ then ↓, not {A.declaration()}")
    nv = len(X._value_positions())                   # A's form indices go first among X's forms
    Y = X.manifold.zeros(*X.indices[:nv], *_fresh_form_indices(X, len(A._form_positions())), *X.indices[nv:])
    for i, s in enumerate(X.indices):
        if values_only and s.is_form:
            continue
        if s.is_up:
            Y = Y + X.apply(A, i, 1)
        else:
            Y = Y - X.apply(A, i, 0)
    return Y


def _riemann(M):
    """R, or zero in R's shape when the manifold has no metric (no connection, so no curvature)."""
    if M.has_metric():
        return M.riemann()
    r, s, m, n = M.indices(4)
    return M.zeros(r.up, s.down, m.form, n.form)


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
