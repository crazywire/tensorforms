# Derivatives

| derivative | call | description |
|---|---|---|
| d | `X.d()` | partial derivative |
| d∧ | `X.wedge_d()` | exterior derivative |
| ∇ = d + Γ | `X.nabla()` | covariant derivative |
| ∇∧ = d∧ + Γ∧ | `X.wedge_nabla()` | exterior covariant derivative |
| ∇· | `X.dot_nabla()` | divergence: X's row (first index, up) paired with ∇'s slot |
| ∇∧∇ = R | `X.curvature()` | commutator of covariant derivatives |
| ∇∧∇∧ = R∧ | `X.wedge_curvature()` | exterior covariant derivative squared |
| L_v | `X.lie(v)` | Lie derivative along a vector field v |


Each returns a new tensor with no label. Conventions:

* New form indices go first among the form indices.
* Γ and R come from the manifold's metric (Levi-Civita, no torsion), so ∇, ∇∧ and the two
  curvature derivatives need a metric; d, d∧ and the Lie derivative don't.
* ∇ corrects up indices with +Γ (Γ's ↓ summed, as in Γv) and down indices with −Γ (Γ's ↑
  summed, as in wΓ), each term `X.apply(Γ, a, b)`. ∇∧ corrects value indices only.
* d∧ multiplies by p + 1 after antisymmetrizing, and ∇∧∇∧ by C(p+2; 2, p), where p is the number
  of form indices of X.
* The curvature derivatives act with R on each index; they don't differentiate X.
* On a submanifold, an index in an ambient's space (Latin, e.g. from `C.map.d()`) is corrected with
  that ambient's Γ or R, pulled back along the map: its value indices stay the ambient's, its form
  indices become the submanifold's directions. The Lie derivative refuses such an index.

### The Lie derivative

`X.lie(v)`: v is a vector field, X any tensor on the same manifold. The result has X's indices.
No metric is needed.

L_v X = dX(v) − J on each up index + J on each down or form index,  with J = (dv).as_value()

dX(v) evaluates d's new form index on v.

For example, checking whether a vector field is a symmetry of the metric (L_v g = 0):

```python
import tensorforms as tf

S = tf.Manifold.sphere()
print(S.g.lie(S.vector([0, 1])).is_zero())         # ∂_φ: a symmetry
print(S.g.lie(S.vector([1, 0])).simplify().data)   # ∂_θ: not one
```

```text
True
[[0 0]
 [0 r**2*sin(2*theta)]]
```

### Example: d and ∇ of e_θ on the unit sphere

```python
import sympy as sp
from tensorforms import Manifold
th, ph = sp.symbols("theta phi", real=True)
S = Manifold([th, ph], label="S2", metric=[[1, 0], [0, sp.sin(th)**2]])

e_theta = S.vector([1, 0])
print(e_theta.d().data)
print(e_theta.nabla().simplify().data)
```

```text
[[0 0]
 [0 0]]
[[0 0]
 [0 1/tan(theta)]]
```

### Example: geodesics

A curve with unknown functions; u = E(∂_τ) is its velocity, a vector in the ambient's space.
∇u(∂_τ) = 0 is the geodesic equation when τ is an affine label: one along which a geodesic gets no
push along u from the labelling. For a massive particle that is proper time, up to τ → aτ + b;
light has no proper time, and its affine labels are fixed, up to the same aτ + b, by this equation
itself. Nothing uses the curve's own metric, so it works for light rays too.

```python
tau = sp.Symbol("tau", real=True)
Th, Ph = sp.Function("Theta")(tau), sp.Function("Phi")(tau)
C = Manifold([tau], ambient=S, map={th: Th, ph: Ph})
d_tau = C.vector([1])
u = C.map.d()(d_tau)
print(u.nabla()(d_tau).simplify().data)
```

```text
[-sin(2*Theta(tau))*Derivative(Phi(tau), tau)**2/2 + Derivative(Theta(tau), (tau, 2))
 Derivative(Phi(tau), (tau, 2)) + 2*Derivative(Phi(tau), tau)*Derivative(Theta(tau), tau)/tan(Theta(tau))]
```

With a label that is not affine, a geodesic gives ∇u(∂_λ) along u instead of zero. The equator run
with φ = λ² is still a great circle; `C.map.tension()` (τ = tr(h⁻¹ ∇E), see
[Manifold](manifold.md#submanifolds)) is zero for any label, but needs the curve's metric, so not
for light:

```python
lam = sp.Symbol("lambda", real=True)
C = Manifold([lam], ambient=S, map={th: sp.pi/2, ph: lam**2})
d_lam = C.vector([1])
u = C.map.d()(d_lam)
print(u.data, u.nabla()(d_lam).simplify().data)   # ∇u(∂_λ) = u/λ: along u
print(C.map.tension().simplify().data)
```

```text
[0 2*lambda] [0 2]
[0 0]
```

### Example: light orbiting a black hole

The same in Schwarzschild spacetime (units G = c = 1, so r = 3m means 3GM/c²). On a circle of radius
r₀ with angular speed ω = dΦ/dT, the r-component of ∇u(∂_λ) gives ω² = m/r₀³ (Kepler's third law),
and light also has guu = 0 (C.g, the curve's induced metric):

```python
import tensorforms as tf
B = tf.Manifold.schwarzschild()
t, r, th, ph = B.coords
lam = sp.Symbol("lambda", real=True)
T, R, P = (sp.Function(n)(lam) for n in ("T", "R", "Phi"))
C = Manifold([lam], ambient=B, map={t: T, r: R, th: sp.pi/2, ph: P})   # in the equatorial plane
d_lam = C.vector([1])
a = C.map.d()(d_lam).nabla()(d_lam)                                    # ∇u(∂_λ)

r0, w = sp.symbols("r_0 omega", positive=True)
circle = {R.diff(lam, 2): 0, R.diff(lam): 0, P.diff(lam): w*T.diff(lam)}
radial = (a.data[1].subs(circle).subs(R, r0) / T.diff(lam)**2).simplify()
null = (C.g.data[0, 0].subs(circle).subs(R, r0) / T.diff(lam)**2).simplify()
print(radial)
print(sp.solve([radial, null], [r0, w], dict=True))
```

```text
(-m + omega**2*r_0**3)*(2*m - r_0)/r_0**3
[{omega: sqrt(3)/(9*m), r_0: 3*m}]
```

The photon sphere, r₀ = 3m: the edge of a black hole's shadow.

### Example: tides

Neighbouring free paths drift apart or together: D²ξ/dτ² = R(u, ξ)u. Take a sheet with λ along
(a particle at rest at r₀) and κ across (the gap ξ to its neighbour); `u.curvature()` fed ∂_λ and ∂_κ
is R(u, ξ)u. Divided by guu, u is per unit proper time:

```python
m, r0 = sp.symbols("m r_0", positive=True)
B = tf.Manifold.schwarzschild(m)
t, r, th, ph = B.coords
lam, kap = sp.symbols("lambda kappa", real=True)
S = Manifold([lam, kap], ambient=B, map={t: lam, r: r0 + kap, th: sp.pi/2, ph: 0})   # a radial gap
d_lam, d_kap = S.vector([1, 0]), S.vector([0, 1])
u, xi = S.map.d()(d_lam), S.map.d()(d_kap)
A = u.curvature()(d_lam)(d_kap)                                         # R(u, ξ)u
guu = (S.map.along(B.g) @ u) @ u
print(sp.simplify((A.data[1] / xi.data[1] / -guu.value).subs(kap, 0)))
```

```text
2*m/r_0**3
```

Stretched along the radius by 2m/r₀³ per unit gap; a sideways gap (`ph: kap`) is squeezed by
−m/r₀³, and so is one out of the plane. The three add to zero: Ric u u = 0, empty space.

### Example: d∧ of a 1-form in the plane

```python
import tensorforms as tf
P = tf.Manifold.euclidean(2)
x, y = P.coords

alpha = P.one_form([-y, x])
print(alpha.wedge_d().data)
```

```text
[[0 2]
 [-2 0]]
```
