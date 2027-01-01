# A linearization interface for nonlinear least squares

**Design proposal.** The first change is an internal refactor of
[`minimize`](../include/smooth/optim.hpp). Existing callers keep their code.
The block API below is a sketch for a second implementation, subject to
benchmarks. No new API is available yet.

## Why introduce a boundary here?

Today the trust-region loop knows that a linearization contains a residual
vector and a Jacobian. It reads their dimensions, builds normal equations
and computes a predicted reduction using `J * dx`. This works well for a
single function. A caller that already has local derivatives must first
assemble a global Jacobian, even if the only consumer will immediately
multiply it by its transpose.

In one instrumented Release replay with 3,842 residuals, 138 tangent
coordinates, 21 linearizations and 36 trials, the time split was roughly

| Work | Share |
| --- | ---: |
| Evaluate residuals and Jacobian, including caller assembly | 67% |
| Evaluate trial residuals | 24% |
| Form the normal matrix | 7% |
| Factor and solve | 0.6% |

The profile does not separate local differentiation from global assembly.
Measure those independently before attributing the 67% to either one.
[An experiment speeding up the sparse product](https://github.com/pettni/smooth/pull/90)
roughly halved assembly time on captured matrices, with small and noisy
whole-solve gains. Keep Eigen for dense kernels and factorizations. The
opportunity here is to let callers skip work earlier in the pipeline.

## One loop, two ways to build the model

Keep trust-region policy, tangent updates, callbacks, logging and termination
in one function. Pass it a concrete, solve-local object selected at compile
time. Start with just the operations the loop needs.

| Operation (proposed) | Contract |
| --- | --- |
| `model.update(x)` | Linearize at the accepted state. Record the residual norm, dimensions and undamped diagonal. |
| `model.solve(d, lambda)` | Return an owning tangent step for the current damping. May reuse factorization storage. |
| `model.predicted_reduction(dx)` | Return the relative decrease in the **undamped** squared residual model. |
| `model.trial_norm(xp)` | Evaluate the objective at a candidate without derivatives or invalidating the current model. |
| `model.release()` | Drop borrowed data before updating the state. Retain reusable storage. |

The loop computes the scaling vector from the diagonal as today. It needs
neither a public Hessian type nor access to individual Jacobian entries.
Keep the object's lifetime separate from the validity of its current model.

```text
initial callback on x
    |
    v
update(x) ---> solve(d, lambda) <------------+
    ^              |                         |
    |         predict decrease               |
    |              |                         |
    |         trial_norm(x plus dx)          |
    |              |                         |
    |         strategy decision --- reject --+
    |              |
    |            accept
    |              |
    +---- release, commit x, callback, test convergence
```

The diagram omits early exits. Preserve the existing zero-residual exit,
the guard against nonpositive predictions **before** evaluating a trial,
the iteration budget (including retries), and callback order. A rejection
changes damping only. An accepted step invalidates the model even if the
callback subsequently changes the state. Never retain references to a
temporary `wrt(...)` tuple beyond the call.

### First implementation — adapt the current Jacobian path

Move the local `Linearization` and
[`detail::NormalEquations`](../include/smooth/optim/tr_solver.hpp) behind this
interface. Keep the exact return type of `diff::dr<1, D>` so an analytic
objective can lend a sparse Jacobian without a copy. Its storage must stay
valid across value-only calls until release. A caller that overwrites the
same buffer on a trial must return owned data or use separate scratch.

Keep the existing `stableNorm()` computations, including the prediction
from `r + J * dx`. Preserve fixed-size types, the scalar solve, and sparse
symbolic reuse with full pattern comparison. Keep the standalone
`solve_linear_ldlt` entry point independent. This refactor should change
neither arithmetic nor call counts.

### Second implementation — consume residual blocks

For a residual block $r_i$, let $A_i$ be its right Jacobian with respect to
only the participating tangent coordinates. Let $P_i$ gather those
coordinates from the global step, in the same order as the columns of $A_i$.
The local model is $r_i + A_i P_i s$. Accumulate

$$
H = \sum_i P_i^T A_i^T A_i P_i, \qquad
g = \sum_i P_i^T A_i^T r_i, \qquad
R = \lVert r \rVert_2.
$$

Here $H$ is the Gauss–Newton approximation for the half-squared objective.
Preserve the current scaling and solve

$$
d_j = \operatorname{clamp}(\sqrt{H_{jj}}, 10^{-6}, 10^{32}), \qquad
(H + \lambda \operatorname{diag}(d^2))s = -g.
$$

Keep the original diagonal so a retry can replace the damping exactly.
For this implementation the relative prediction can be computed without
reconstructing $J$.

$$
p = -\frac{2g^T s + s^T H s}{R^2}, \qquad
a = 1 - (R_{\mathrm{trial}} / R)^2, \qquad
\rho = a / p.
$$

Use the undamped symmetric matrix in the quadratic form, including both
halves if only one triangle is stored. Accumulate $R$ with scaled sums of
squares and normalize intermediate terms to avoid unnecessarily squaring
large norms. Compare predictions near stationary points against the explicit
residual calculation. The algebra agrees in exact arithmetic, but rounding
can change acceptance. Keep the existing trust-region guards.

## Migrating an objective

### Ordinary functions and analytic derivatives

Leave calls like the following unchanged.

```cpp
smooth::minimize(f, smooth::wrt(a, b), opts);
auto [r, J] = smooth::diff::dr<1>(f, smooth::wrt(a, b));
```

An analytic objective still supplies `operator()` for values and
`value_and_jacobian` for joint evaluation. Keep the current differentiation
selection and second-order API. Callers needing $J$ directly, including
filtering and collocation in `smooth_feedback`, continue to use
[`diff::dr`](../include/smooth/diff.hpp).

### Splitting an existing residual

Take [`MultipleArgsStatic`](../tests/test_nls.cpp). Its stacked residual
has two SO(3) priors and one relative measurement. The proposed opt-in
adapter would describe that same objective as follows.

```cpp
// Proposed API. Indices refer to arguments of wrt(a, b).
auto prior = [](const smooth::SO3d & g) { return g.log(); };
auto relative = [](const smooth::SO3d & x, const smooth::SO3d & y)
    -> Eigen::Vector3d { return (x - y) - Eigen::Vector3d::Ones(); };

auto blocks = smooth::residual_blocks(
    smooth::on<0>(prior),
    smooth::on<1>(prior),
    smooth::on<0, 1>(relative));

smooth::minimize<smooth::diff::Type::Numerical>(blocks, smooth::wrt(a, b), opts);
```

The adapter owns the functors and selects arguments from the state supplied
on each call. Capturing the original variables by reference would silently
evaluate trials at the wrong point. For a linearization, call
`diff::dr<1, D>` on each selected tuple. For a trial, call each value
function only. The example uses numerical differentiation explicitly so
the functors can take doubles. Scalar-generic and analytic functors follow
the same rules as today.

The prior on $a$ contributes only to $H_{aa}$ and $g_a$. For the relative
measurement, split its local $3 \times 6$ Jacobian into $A$ and $B$.
Add $A^T A$, $B^T B$ and $B^T A$ to the two diagonal blocks and the lower
off-diagonal block. Add $A^T r$ and $B^T r$ to the gradient. No global
$9 \times 6$ matrix is needed.

With forward differences this example takes $4 + 4 + 7 = 15$ individual
block evaluations instead of $7 \times 3 = 21$, assuming each call evaluates
all its rows independently. Splitting a function with expensive shared
intermediates can lose that advantage. Keep such rows together.

### Migrating an existing expression graph

A runtime set of variables, such as `smooth_calib::Problem::VarVector`,
is one argument to `wrt`. Tuple indices alone cannot represent dependencies
inside it. Test the following lower-level path before committing to a public
block builder.

1. Keep `operator()`, `value_and_jacobian` and the existing graph traversal
   as a reference. Measure traversal and sparse insertion separately.
2. After the shared traversal, pass each complete residual row group to an
   accumulator with its local derivative blocks and active tangent offsets.
   Reuse existing variable ordering and fixed-coordinate projection. Consume
   borrowed blocks synchronously. Do not reevaluate shared spline expressions.
3. Sum contributions to the same variable within a row group **before**
   forming products. Include cross terms between all variables sharing rows,
   including partially overlapping sparse rows. Apply the same weighting
   and robust loss convention as the existing objective exactly once.
4. Compare the accumulated model and trial norms against the original path
   on identical states. Switch only the minimization call once validated.
   Keep explicit Jacobians available for other consumers.

The common operation can be as small as the following sketch. Each call
accounts for the residual norm once, regardless of how many variables
participate. Offsets count active tangent coordinates, not stored scalar
coefficients.

```cpp
// Proposed accumulator interface for one complete row group.
out.add(r, block(offset_a, A), block(offset_b, B));
// A runtime producer passes a range of (offset, matrix view) pairs instead.
out.add_range(r, derivatives);
```

The producer owns the views until the call returns. No global graph,
variable registry or persistent references are required. Start with a dense
lower triangle for modest state sizes. Keep large sparse problems on the
current path until a sparse block representation earns its complexity.
Do not choose dense storage solely from the number of residuals.

## Rollout and acceptance criteria

Each step can be reviewed and stopped independently.

1. **Extract the current model.** Run the existing optimizer, regression,
   spline-fit and downstream suites. Add a counting objective with a borrowed
   Jacobian and forced rejections. Check callback order, trial counts, zero
   residuals and identical accepted iterates. Require no new allocations in
   the loop and no material regression in small dense solves.
2. **Prototype local blocks.** Use the SO(3) example and a chain of poses.
   Compare $R$, $g$, $H$, scaled steps and predictions with an explicitly
   stacked Jacobian. Cover fixed and dynamic sizes, constrained coordinates,
   repeated dependencies, empty columns, large damping changes and nearly
   singular systems. Include a shared-computation case where splitting loses.
3. **Validate one real caller.** Time paired Release solves on the same
   inputs, alternating execution order. Report median and spread, allocation
   count, cumulative bytes and peak memory separately. Compare final costs,
   state errors, accepted steps and retries. Publish an opt-in interface only
   if the end-to-end benefit justifies maintaining it.
4. **Consider preparation across solves only after measurement.** Cache
   offsets, workspace and symbolic analysis separately from numerical values.
   Rebuild on changes to ordering, active dimensions, row support or sparsity,
   even when dimensions and nonzero counts match. Reset trial state and
   damping policy for independent solves. Keep mutable workspaces per solve.

Defer a general graph framework, custom LDLT, explicit SIMD and parallel
scheduling. Each can be evaluated independently once the dominant cost is
known. If the existing Jacobian path wins, callers can stay on it.
