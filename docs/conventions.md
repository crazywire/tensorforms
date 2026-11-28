# Conventions

The choices the package makes, and why. Each is followed everywhere, so a formula reads the
same whichever operation it uses.

## Indices

**Every tensor is value indices, then form indices.** A tensor is a matrix of forms: the value
indices are the matrix, the form indices are the arguments it takes. A form index before a
value index is refused, and so is a swap that would make one; `as_value()` turns form indices
into values first. Because no tensor ever has a mixed order, no operation needs to rearrange
indices behind your back.

**Position decides; labels are names.** Everything is computed by position. A label is for
printing and for pointing at an index (`R.tr("ρ", "μ")` is `R.tr(0, 2)`); it never decides
what gets summed. Raising, lowering and `apply` keep an index's label (`apply` gives a new one
when the index moves to another space); a new index gets the first free letter: Greek in a
manifold's own tangent space, Latin in any other.

**Form indices are always down.** Value indices are up (↑) or down (↓). Two indices **pair**
(can be summed) when they are in the same space and one is up, the other down; a form index
counts as down. They **match** (can be added) when they have the same space, arrow and type.

**Swaps only reorder.** T, S, U, V, `swap` and `reorder` move indices; they never change an
arrow. Turning ↑ into ↓ is `lower()`, which uses the metric, so it never happens implicitly.

**`indices` and `data` are read-only.** A tensor is checked when it is made; `X[i, j] = v`
changes a component (copy on write), nothing changes the indices.

## Products

**A product puts value indices first, then A's form indices, then B's.** A's indices come
before B's, as the factors are written; values before forms, as in every tensor.

**`A @ B` pairs A's last value index (↓) with B's first value index (↑), and nothing else.**
It composes: A's input takes B's output. Every other pairing is refused rather than guessed;
name it with `contract`. ↑ meeting ↓ (`v @ w`) is the outer product, `otimes`, not a sum.

**`contract` and `apply` take both indices.** `A.contract(B, a, b)` and `X.apply(A, a, b)`:
a is the index of the tensor you call it on, b the index of the other. Nothing is chosen for
you.

**`X(u, w, …)` fills form indices with vectors, in order.** Only vectors, only form indices;
value indices are paired with `@` or `contract`.

**The wedge uses the determinant convention:** A∧B = k!/(p! q!) · Alt(AB), so dx∧dy has
component 1 (as in Lee, *Introduction to Smooth Manifolds*). d∧ multiplies by p + 1 after
antisymmetrizing, and ∇∧∇∧ by C(p + 2; 2, p).

**`lower()` and `raise_()` need the index named, unless the tensor has only one.** The metric
acts on that index in place: same position, same label, new arrow.

## Derivatives

**d puts its new form index first among the form indices.** So does every derivative, and
`apply` puts Γ's and R's form indices there too, so the terms of ∇ and the curvatures line up
and textbook signs come out as printed.

**∇ adds Γ on each index:** +Γ on an up index (Γ's ↓ summed, as in Γv), −Γ on a down or form
index (Γ's ↑ summed, as in wΓ). The curvature derivatives do the same with R and never
differentiate X. The Lie derivative uses the same rule with J = dv, subtracted:
L_v X = dX(v) − (J on each index), so its signs are the opposite of ∇'s.

**Γ and R come from the metric** (Levi-Civita, no torsion). So ∇, ∇∧ and the two curvature
derivatives need a metric and refuse without one; d, d∧ and the Lie derivative don't.

## Integration

**Only forms with one form index per coordinate, antisymmetric, are integrated.** The
orientation is the coordinate order: listing the coordinates the other way flips the sign.
Anything else is first made into such a form (`star`, `pullback`).

## Manifolds

**Each manifold is its own.** Tensors from two manifolds never mix, even when the manifolds
look the same: every operation on two tensors refuses them.

## Exactness

**Nothing is sampled.** Components are exact sympy expressions; `X / 2` is ½X. `is_zero` and
`equals` give sympy's answer: True, False, or None when sympy can't tell.

## Names and errors

**A computed result has no label;** reordering, relabelling indices, raising or lowering,
`as_form`/`as_value` and `simplify` keep the tensor's label, because it is still the same
tensor.

**A refusal raises a specific error** (all are `TensorformsError`): `IndexMismatchError`,
`ManifoldMismatchError`, `MissingMetricError`, `InvalidMetricError`, `InvalidCoordinateError`,
`NonInvertibleError`. The message says what must be true.
