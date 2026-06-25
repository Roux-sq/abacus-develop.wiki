# [HSolver] PPCG solver (CPU/GPU) + OpenMP + orthogonalization + diagnostics

## Summary

This PR implements five major enhancements to ABACUS's Hamiltonian eigensolver module:

1. **PPCG Solver** — Projected Preconditioned Conjugate Gradient with CUDA parallelism supported
2. **OpenMP Parallelization** — Band-level OpenMP parallelism across BPCG, Davidson, and DavSubspace
3. **Shared Orthogonalizer** — Reusable `DiagOrthogonalizer` class, eliminating duplicated orthogonalization code
4. **DiagoTrace** — CSV convergence diagnostic tracer for performance analysis
5. **DiagoAutoSelector** — Automatic solver recommendation based on problem characteristics

**Files changed**: 10 new + 21 modified in `source/source_hsolver/` (~5,000 lines added, 271 lines removed).

---

## New Features

### PPCG Eigenvalue Solver

A new `DiagoPPCG` class implementing the Projected Preconditioned Conjugate Gradient method. Supports both CPU and CUDA GPU execution via ABACUS's device abstraction layer:

- **Band-locking**: Converged bands are frozen to prevent drift and reduce computational cost
- **Rayleigh-Ritz acceleration**: Periodic subspace diagonalization (every 20 iterations) accelerates convergence
- **Extra buffer bands**: 10% additional bands act as a convergence buffer, preventing stagnation
- **MPI + CUDA hybrid**: Band-group distribution across MPI ranks with GPU-accelerated linear algebra kernels
- **Subspace dimension schedule**: 2D subspace on first iteration, 3D thereafter

The solver is selected via `calculation_method = "ppcg"` in the INPUT file.

### OpenMP Parallelization

Band-level OpenMP parallelism has been added across all iterative solvers:

| Solver | Parallelized sections |
|--------|----------------------|
| **BPCG** | `line_minimize_with_block_op`, `calc_grad_with_block_op`, `normalize_op` |
| **Davidson** | `diag_once` convergence check, gradient computation, preconditioning, refresh |
| **DavSubspace** | `diag_once` convergence check, generalized eigenproblem assembly, refresh |

All OpenMP regions use `schedule(static)` with an adaptive `if(nband > threshold)` guard to avoid thread-spawning overhead for small problems.

### Shared Orthogonalizer Refactoring

The new `DiagOrthogonalizer<T, Device>` class (`module_diag/diag_orthogonalizer.h`) consolidates:

- **Cholesky-based orthonormalization** (`cholesky_orth_parallel`) — Replaces ad-hoc Cholesky in BPCG and Davidson
- **Projection-based orthogonalization** (`project_out_parallel`, `overlap_with_metric`, `project_out_with_coeff`) — Replaces manual GEMV-based projection in CG and BPCG
- **Schmidt orthogonalization with S-metric** (`schmidt_orthogonalize_s_metric`) — Replaces manual Schmidt in CG

This eliminates ~100 lines of duplicated orthogonalization code and provides a single, tested implementation.

### DiagoTrace — Convergence Diagnostic Tracer

A lightweight header-only CSV tracer (`module_diag/diago_trace.h`) that records per-iteration convergence data for performance analysis and debugging. Controlled by environment variables:

- `ABACUS_DIAGO_TRACE=1` — Enable tracing (rank 0 only by default)
- `ABACUS_DIAGO_TRACE_FILE=<path>` — Custom output file path
- `ABACUS_DIAGO_TRACE_ALL_RANKS=1` — Enable tracing on all MPI ranks

Output columns: `solver, rank, iter, nband, max_residual, avg_residual, n_converged, orth_error, note`.

Integrated into all iterative solvers: PPCG, BPCG, CG, and Davidson.

### DiagoAutoSelector — Automatic Solver Recommendation

A header-only solver recommender (`module_diag/diago_auto_selector.h`) that selects the optimal eigensolver based on problem characteristics. Controlled by environment variables:

- `ABACUS_DIAGO_AUTO_REPORT=1` — Log recommendations without changing behavior
- `ABACUS_DIAGO_AUTO_SELECT=1` — Actively switch to the recommended solver

Recommendation rules (in priority order):
1. **GPU device** → `bpcg` (block CG is the GPU-optimized path)
2. **NSCF calculation** → `dav` (robust full convergence)
3. **MPI + many bands** → `bpcg` (block operations benefit from MPI)
4. **Large band count** → `ppcg` (projected/block updates)
5. **Large PW subspace + later SCF** → `dav_subspace`
6. **Default** → `cg` (conservative choice)

Safety: never switches across the `dav_subspace` boundary after preconditioner setup.

### Benchmark & Test Infrastructure

New test/benchmark targets:

| Target | Description |
|--------|-------------|
| `MODULE_HSOLVER_ppcg` | PPCG unit tests (random Hermitian matrices, fixed-size matrices) |
| `MODULE_HSOLVER_ppcg_bench` | PPCG performance benchmark |
| `MODULE_HSOLVER_bpcg_bench` | BPCG performance benchmark |
| `MODULE_HSOLVER_david_bench` | Davidson performance benchmark |
| `MODULE_HSOLVER_ppcg_bench_cuda` | GPU PPCG benchmark (CUDA only) |
| `MODULE_HSOLVER_openmp_consistency` | OpenMP consistency test (BPCG + Davidson, varying OMP_NUM_THREADS) |

---

## Testing

All existing hsolver unit tests continue to pass. New tests added:

```bash
# Unit tests
ctest --test-dir build -V -R MODULE_HSOLVER_ppcg

# OpenMP consistency
ctest --test-dir build -V -R MODULE_HSOLVER_openmp_consistency
```

---

## Breaking Changes

None. All changes are additive:
- Existing solver behavior is unchanged
- New `DiagOrthogonalizer` is a drop-in replacement for the extracted code paths
- OpenMP regions are guarded by `#ifdef _OPENMP` and `if(threshold)` conditions
- DiagoTrace and DiagoAutoSelector are opt-in via environment variables
