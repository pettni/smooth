# Performance benchmarks

From the repository root, use a separate Release build with Eigen 3.4 available to CMake.

```sh
cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release -DSMOOTH_BUILD_BENCHMARKS=ON
cmake --build build/bench --target smooth_benchmarks -j1
exe=build/bench/smooth_benchmarks
"$exe" --list
"$exe"
"$exe" optim_sparse
```

Set `-DEigen3_DIR=/path/to/directory/containing/Eigen3Config.cmake` if needed.
With a multi-config generator, build with `--config Release` and use the executable in `build/bench/Release`.
The target is off by default and needs only the library's normal dependencies.
Listing names runs no cases. A name selects just that case, including its checks.

## What a sample measures

Each case checks its results in Release, warms up for one batch, then reports
the median of seven batches in wall-clock ns/op using `steady_clock`.
The timed loop includes input selection and a checksum reduction over the outputs.
A failed check or non-finite checksum exits with an error.
Compare repeated runs on the same idle machine with the same compiler, flags and Eigen version.
There are no timing thresholds.

| Case | One operation and its correctness check |
| --- | --- |
| `se3_exp`, `se3_log` | One map on precomputed inputs cycling through 64 twists or poses. Check all round trips. |
| `diff_numerical`, `diff_analytic` | First-order `diff::dr` of an SE(3) point transform. Compare values and 3×6 right Jacobians on the same 64 poses. |
| `spline_value`, `spline_value_jacobian` | Evaluate a cubic cumulative SE(3) B-spline at one of 64 parameters with four fixed knots. Check midpoint weights and, when requested, all 24 knot Jacobian columns by finite differences. |
| `optim_dense`, `optim_sparse`, `optim_block` | Reset 32 variables to a ramp from 0.5 to 1.5 and run a complete `minimize` with fresh solver state. Each adjacent pair contributes `(x[i]^2 - 1, x[i+1] - x[i])`. Check convergence to all ones. |

The optimizers include analytic Jacobian assembly, or direct accumulation of
2×2 local blocks into dense normal equations. Results describe this small chain
and do not predict scaling on larger problems.

## Optional heap call counts

On systems with glibc `memusage`, Bash and awk, run separately from timing.

```sh
benchmarks/allocations.sh "$exe"               # all cases
benchmarks/allocations.sh "$exe" optim_sparse
```

The helper runs each case in two processes. A positive count after the name
runs the normal checks followed by exactly that many operations without timing
or warmup. To inspect the raw totals, run

```sh
memusage --no-timer "$exe" optim_sparse 64
memusage --no-timer "$exe" optim_sparse 128
```

Sum the call counts for `malloc`, `calloc` and `realloc` in each run.
The helper computes `(total128 - total64) / 64` to cancel fixed process startup,
setup, checks and reporting. This estimates calls per operation visible to
`memusage`, including Eigen and solver temporaries. A realloc counts even if
it stays in place. Stack storage, direct mappings and allocation paths that
bypass these functions are invisible. Zero means no additional observed
calls. Different allocators, builds and data can change the counts.
