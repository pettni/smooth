# Performance benchmarks

From the repository root, use a separate Release build with Eigen 3.4 available to CMake.

```sh
cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKS=ON
cmake --build build/bench --target smooth_benchmarks -j1
exe=build/bench/smooth_benchmarks
"$exe" --list
"$exe"
"$exe" optim_sparse
```

Omit the case name to run all benchmarks. Each case checks its results, warms up
once and reports the median of seven batches in ns/op. Compare runs on the same
machine with the same compiler, flags and Eigen version.

## Optional heap call counts

On systems with glibc `memusage`, Bash and awk, run separately from timing.

```sh
benchmarks/allocations.sh "$exe"               # all cases
benchmarks/allocations.sh "$exe" optim_sparse
```

The script compares 64 and 128 operations to exclude setup costs. It counts
calls to `malloc`, `calloc` and `realloc` visible to `memusage`.
