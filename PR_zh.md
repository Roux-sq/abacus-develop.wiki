# [HSolver] PPCG 求解器（CPU/GPU）+ OpenMP + 正交化 + 诊断工具

## 概述

本 PR 实现了五项对 ABACUS 哈密顿量特征值求解器模块的重大增强：

1. **PPCG 求解器** — Projected Preconditioned Conjugate Gradient，可进行 CUDA 并行
2. **OpenMP 并行化** — BPCG、Davidson、DavSubspace 的 band 级 OpenMP 并行
3. **共享正交化器** — 可复用的 `DiagOrthogonalizer` 类，消除重复正交化代码
4. **DiagoTrace** — CSV 收敛诊断追踪器，用于性能分析
5. **DiagoAutoSelector** — 基于问题特征的自动求解器推荐

**文件变更**：`source/source_hsolver/` 中 10 个新增 + 21 个修改（约 5000 行新增，271 行删除）

---

## 新功能

### PPCG 特征值求解器

新增 `DiagoPPCG` 类，实现 Projected Preconditioned Conjugate Gradient 方法。通过 ABACUS 设备抽象层同时支持 CPU 和 CUDA GPU 执行：

- **Band-locking**：已收敛的 band 被冻结，防止漂移并降低计算量
- **Rayleigh-Ritz 加速**：周期性子空间对角化（每 20 次迭代），加速收敛
- **额外缓冲 band**：额外 10% 的 band 作为收敛缓冲区，防止收敛停滞
- **MPI + CUDA 混合并行**：band-group 按 MPI rank 分布，线性代数核心由 GPU 加速
- **子空间维度策略**：首次迭代使用 2D 子空间，之后使用 3D

通过 INPUT 文件中设置 `calculation_method = "ppcg"` 选择此求解器。

### OpenMP 并行化

在所有迭代求解器中添加 band 级 OpenMP 并行：

| 求解器 | 并行化区域 |
|--------|-----------|
| **BPCG** | `line_minimize_with_block_op`、`calc_grad_with_block_op`、`normalize_op` |
| **Davidson** | `diag_once` 收敛检查、梯度计算、预处理、refresh |
| **DavSubspace** | `diag_once` 收敛检查、广义特征问题组装、refresh |

所有 OpenMP 区域使用 `schedule(static)`，并以 `if(nband > threshold)` 条件保护，避免小问题上的线程开销。

### 共享正交化重构

新增 `DiagOrthogonalizer<T, Device>` 类（`module_diag/diag_orthogonalizer.h`），统一提供：

- **基于 Cholesky 的正交归一化**（`cholesky_orth_parallel`）— 替代 BPCG 和 Davidson 中的临时 Cholesky 实现
- **基于投影的正交化**（`project_out_parallel`、`overlap_with_metric`、`project_out_with_coeff`）— 替代 CG 和 BPCG 中的手动 GEMV 投影
- **带 S 度规的 Schmidt 正交化**（`schmidt_orthogonalize_s_metric`）— 替代 CG 中的手动 Schmidt 实现

此重构消除了约 100 行重复正交化代码，并提供单一、经过测试的实现。

### DiagoTrace — 收敛诊断追踪器

轻量级 header-only CSV 追踪器（`module_diag/diago_trace.h`），记录每次迭代的收敛数据，用于性能分析和调试。由环境变量控制：

- `ABACUS_DIAGO_TRACE=1` — 启用追踪（默认仅 rank 0）
- `ABACUS_DIAGO_TRACE_FILE=<path>` — 自定义输出路径
- `ABACUS_DIAGO_TRACE_ALL_RANKS=1` — 所有 MPI rank 均输出

输出列：`solver, rank, iter, nband, max_residual, avg_residual, n_converged, orth_error, note`。

已接入所有迭代求解器：PPCG、BPCG、CG、Davidson。

### DiagoAutoSelector — 自动求解器推荐

Header-only 求解器推荐器（`module_diag/diago_auto_selector.h`），根据问题特征（矩阵大小、能带数、MPI 进程、SCF 迭代、GPU 可用性）自动选择最优求解器。由环境变量控制：

- `ABACUS_DIAGO_AUTO_REPORT=1` — 仅报告推荐结果，不改变行为
- `ABACUS_DIAGO_AUTO_SELECT=1` — 主动切换至推荐求解器

推荐规则（按优先级）：
1. **GPU 设备** → `bpcg`（block CG 为 GPU 优化路径）
2. **NSCF 计算** → `dav`（稳健的完全收敛）
3. **MPI + 大量能带** → `bpcg`（block 操作受益于 MPI）
4. **大量能带** → `ppcg`（投影/block 更新有优势）
5. **大 PW 子空间 + 非首轮 SCF** → `dav_subspace`
6. **默认** → `cg`（保守选择）

安全机制：预条件器设置后不会跨 `dav_subspace` 边界切换。

### Benchmark 与测试基础设施

新增测试/benchmark 目标：

| 目标 | 描述 |
|------|------|
| `MODULE_HSOLVER_ppcg` | PPCG 单元测试（随机 Hermite 矩阵、固定大小矩阵） |
| `MODULE_HSOLVER_ppcg_bench` | PPCG 性能 benchmark |
| `MODULE_HSOLVER_bpcg_bench` | BPCG 性能 benchmark |
| `MODULE_HSOLVER_david_bench` | Davidson 性能 benchmark |
| `MODULE_HSOLVER_ppcg_bench_cuda` | GPU PPCG benchmark（仅 CUDA） |
| `MODULE_HSOLVER_openmp_consistency` | OpenMP 一致性测试（BPCG + Davidson，不同 OMP_NUM_THREADS） |

---

## 测试

所有现有 hsolver 单元测试继续通过。新增测试：

```bash
# 单元测试
ctest --test-dir build -V -R MODULE_HSOLVER_ppcg

# OpenMP 一致性
ctest --test-dir build -V -R MODULE_HSOLVER_openmp_consistency
```

---

## 破坏性变更

无。所有改动为增量修改：
- 原有求解器行为不变
- 新的 `DiagOrthogonalizer` 是对提取代码路径的直接替换
- OpenMP 区域由 `#ifdef _OPENMP` 和 `if(threshold)` 条件保护
- DiagoTrace 和 DiagoAutoSelector 均为环境变量主动启用
