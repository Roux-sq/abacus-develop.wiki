# [HSolver] PPCG Solver (CPU/CUDA), Parallel Optimization, and Diagonalization Refactor

## Overview

This PR introduces a systematic extension and refactor of the ABACUS Hamiltonian eigenvalue solver module. The main changes include:

1. **New PPCG solver**: implements the Projected Preconditioned Conjugate Gradient method with band-locking, Rayleigh-Ritz acceleration, extra buffer bands, and CPU/CUDA Device-path support.
2. **OpenMP parallel optimization**: adds band-level OpenMP parallel regions to iterative solvers such as BPCG, Davidson, and DavSubspace.
3. **Shared orthogonalization refactor**: adds `DiagOrthogonalizer` to unify duplicated orthogonalization logic across multiple solvers.
4. **DiagoTrace convergence diagnostics**: provides optional CSV tracing to help analyze the iteration process of different solvers.
5. **DiagoAutoSelector solver recommendation**: provides explainable solver recommendations based on problem size and runtime environment, without changing default behavior.
6. **Test and benchmark support**: adds PPCG tests, OpenMP consistency tests, DiagoTrace validation paths, and related benchmark targets.

By default, these changes preserve the original solve flow. The new diagnostics and recommendation features are enabled explicitly through environment variables.

The main changes are concentrated in `source/source_hsolver/`, including the new solver, shared orthogonalization utilities, diagnostic tools, and related tests/benchmarks.

---

## Main Changes

### PPCG Eigenvalue Solver

This PR adds the `DiagoPPCG` class, implementing the Projected Preconditioned Conjugate Gradient method. The implementation follows the existing ABACUS `T, Device` template and device abstraction system, supports the CPU path, and provides corresponding CUDA GPU support and benchmark targets.

Key features:

- **Band-locking**: converged bands are locked to reduce drift and avoid repeated work in later iterations.
- **Rayleigh-Ritz acceleration**: periodically performs subspace diagonalization to improve convergence.
- **Extra buffer bands**: uses an additional 10% of bands as a convergence buffer to reduce the risk of stagnation.
- **MPI band-group distribution**: adapts to the existing MPI band-group distribution; locked and unlocked bands are handled through their corresponding paths.
- **CPU/CUDA device paths**: adapts CPU and CUDA GPU execution through the ABACUS device abstraction layer.
- **Subspace dimension strategy**: uses a 2D subspace in the first iteration and a 3D subspace in later iterations.

The PPCG path can be selected through the INPUT solver setting.

---

### OpenMP Parallel Optimization

Band-level OpenMP parallelism is added to multiple iterative solvers to improve efficiency in multi-band cases.

| Solver | Parallelized regions |
|--------|----------------------|
| **BPCG** | `line_minimize_with_block_op`, `calc_grad_with_block_op`, `normalize_op` |
| **Davidson** | convergence check in `diag_once`, gradient calculation, preconditioning, refresh |
| **DavSubspace** | convergence check in `diag_once`, generalized eigenproblem assembly, refresh |

The OpenMP regions use `schedule(static)` and are guarded by `if(nband > threshold)` conditions to avoid thread overhead on small problems.

---

### Shared Orthogonalization Refactor

This PR adds `DiagOrthogonalizer<T, Device>` at:

```text
source/source_hsolver/module_diag/diag_orthogonalizer.h
```

The class provides shared orthogonalization operations that repeatedly appear in different solvers:

- **Cholesky-based orthonormalization**: `cholesky_orth_parallel`
- **Projection-based orthogonalization**: `project_out_parallel`, `overlap_with_metric`, `project_out_with_coeff`
- **Schmidt orthogonalization with S metric**: `schmidt_orthogonalize_s_metric`
- **Plain Gram-Schmidt orthogonalization and orthogonality checks**

This refactor replaces part of the scattered hand-written orthogonalization logic in BPCG, CG, Davidson, and PPCG, reducing duplicated implementations and providing a more centralized maintenance point.

Davidson requires extra care: its orthogonalization logic is not an isolated step, but is coupled with dynamic subspace expansion, `nbase/notconv` state updates, new-direction generation in `cal_grad`, and the `refresh` restart process. Therefore, the Davidson path is refactored conservatively: only the safely reusable low-level orthogonalization operations are extracted, while the solver-specific iteration flow remains intact.

---

### DiagoTrace Convergence Diagnostics

This PR adds a lightweight header-only CSV tracer:

```text
source/source_hsolver/module_diag/diago_trace.h
```

It records convergence data for each iteration, helping with performance analysis and debugging.

Environment variables:

```bash
ABACUS_DIAGO_TRACE=1              # Enable tracing; rank 0 only by default
ABACUS_DIAGO_TRACE_FILE=<path>    # Custom output path
ABACUS_DIAGO_TRACE_ALL_RANKS=1    # Output one file per MPI rank
```

Output columns:

```text
solver, rank, iter, nband, max_residual, avg_residual, n_converged, orth_error, note
```

Currently integrated into:

- PPCG
- BPCG
- CG
- Davidson

By default, DiagoTrace is fully disabled: it does not create files and does not change the solve flow. In MPI runs, only rank 0 writes CSV by default. When `ABACUS_DIAGO_TRACE_ALL_RANKS=1` is enabled, each rank writes a separate file to avoid multiple processes writing to the same CSV file.

---

### DiagoAutoSelector Solver Recommendation

This PR adds a header-only solver recommendation utility:

```text
source/source_hsolver/module_diag/diago_auto_selector.h
```

It gives explainable solver recommendations based on problem features, including:

- current method;
- calculation type;
- matrix/basis size;
- number of bands;
- number of MPI pool processes;
- SCF iteration index;
- device type.

Environment variables:

```bash
ABACUS_DIAGO_AUTO_REPORT=1    # Report recommendation only; do not change the actual solver
ABACUS_DIAGO_AUTO_SELECT=1    # Use the recommended solver to override the current method
```

The recommendation rules are roughly prioritized as follows:

1. **GPU device** -> `bpcg`: PPCG has CUDA-path support, but before sufficient benchmark data is available, AutoSelector conservatively recommends the more regular block-CG path for GPU cases.
2. **NSCF calculation** -> `dav`, prioritizing the more robust full-convergence path.
3. **MPI + many bands** -> `bpcg`, as block operations can better benefit from parallel execution.
4. **Many bands** -> `ppcg`, where projected/block updates may be beneficial.
5. **Large PW subspace + non-initial SCF step** -> `dav_subspace`.
6. **Default case** -> `cg`, as the conservative fallback.

AutoSelector is a heuristic recommendation system. It does not claim to provide the optimal solver for every system. Its main purpose is to provide explainable selection hints for benchmarks and future rule calibration.

Safety mechanisms:

- `ABACUS_DIAGO_AUTO_REPORT=1` reports recommendations only and does not change the solver.
- Actual switching happens only when `ABACUS_DIAGO_AUTO_SELECT=1` is set.
- After the preconditioner has been set up, AutoSelector does not switch across the `dav_subspace` boundary, avoiding inconsistent preconditioner usage.

---

## Benchmark and Test Infrastructure

This PR adds or extends the following test/benchmark targets:

| Target | Description |
|--------|-------------|
| `MODULE_HSOLVER_ppcg` | PPCG unit tests, including random Hermitian matrices and fixed-size matrices |
| `MODULE_HSOLVER_ppcg_bench` | PPCG performance benchmark |
| `MODULE_HSOLVER_bpcg_bench` | BPCG performance benchmark |
| `MODULE_HSOLVER_david_bench` | Davidson performance benchmark |
| `MODULE_HSOLVER_ppcg_bench_cuda` | PPCG benchmark target for CUDA environments |
| `MODULE_HSOLVER_openmp_consistency` | OpenMP consistency test covering BPCG and Davidson with different `OMP_NUM_THREADS` settings |

Example test commands:

```bash
# PPCG unit test
ctest --test-dir build -V -R MODULE_HSOLVER_ppcg

# OpenMP consistency test
ctest --test-dir build -V -R MODULE_HSOLVER_openmp_consistency
```

DiagoTrace can be checked with:

```bash
export ABACUS_DIAGO_TRACE=1
export ABACUS_DIAGO_TRACE_FILE=diago_trace.csv
```

After running the relevant hsolver tests, check that `diago_trace.csv` is generated and contains the header:

```text
solver,rank,iter,nband,max_residual,avg_residual,n_converged,orth_error,note
```

DiagoAutoSelector can first be validated in report-only mode:

```bash
export ABACUS_DIAGO_AUTO_REPORT=1
unset ABACUS_DIAGO_AUTO_SELECT
```

This mode reports the recommendation and reason only, without changing the actual solver. It is suitable as an observation tool before benchmarking.

---

## Compatibility and Behavior Changes

By default, this PR does not change existing user behavior:

- Existing solvers are still selected according to input parameters.
- OpenMP regions are guarded by `_OPENMP` and band-count thresholds.
- DiagoTrace is disabled by default.
- DiagoAutoSelector is disabled by default.
- `ABACUS_DIAGO_AUTO_REPORT=1` reports recommendations only and does not change the solver.
- The recommended solver is used only when `ABACUS_DIAGO_AUTO_SELECT=1` is explicitly set.

Therefore, the new capabilities are added incrementally. PW solver selection may change only when auto-selection mode is explicitly enabled.

---

## Breaking Changes

No default breaking changes.

Notes:

- `ABACUS_DIAGO_AUTO_SELECT=1` is explicit opt-in behavior and may change the selected PW solver.
- DiagoTrace generates CSV files when enabled; it produces no extra output by default.
- AutoSelector is currently a heuristic rule system and can be further calibrated with more benchmark data.

---

## Follow-Up Work

Potential follow-up work includes:

- Calibrating AutoSelector rules with more real-system benchmark data.
- Recovering performance for Davidson paths affected by the orthogonalization refactor.
- Extending DiagoTrace statistics, for example by outputting globally reduced residuals.
- Running systematic benchmarks for PPCG, BPCG, and Davidson across different band counts and parallel scales.