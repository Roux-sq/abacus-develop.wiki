# [HSolver] PPCG 求解器（CPU/CUDA）、并行优化与对角化模块重构

## 概述

本 PR 围绕 ABACUS 哈密顿量特征值求解器模块进行了系统性扩展和重构，主要包括以下工作：

1. **新增 PPCG 求解器**：实现 Projected Preconditioned Conjugate Gradient 方法，支持 band-locking、Rayleigh-Ritz 加速、额外缓冲 band，并适配 CPU/CUDA Device 路径。
2. **OpenMP 并行优化**：在 BPCG、Davidson、DavSubspace 等迭代求解器中加入 band 级并行。
3. **共享正交化器重构**：新增 `DiagOrthogonalizer`，统一多个 solver 中重复的正交化逻辑。
4. **DiagoTrace 收敛诊断**：提供可选 CSV 追踪能力，帮助分析不同求解器的迭代过程。
5. **DiagoAutoSelector 求解器推荐**：根据问题规模和运行环境给出可解释的 solver 推荐，默认不改变原行为。
6. **测试与 benchmark 支持**：补充 PPCG、OpenMP 一致性、DiagoTrace 验证和相关 benchmark 目标。

这些改动默认保持原有求解流程不变。新增诊断和推荐功能均通过环境变量显式启用。

主要改动集中在 `source/source_hsolver/`，包括新增 solver、共享正交化工具、诊断工具和相关测试/benchmark。

---

## 主要改动

### PPCG 特征值求解器

新增 `DiagoPPCG` 类，实现 Projected Preconditioned Conjugate Gradient 方法。该实现沿用 ABACUS 的 `T, Device` 模板和设备抽象体系，支持 CPU 路径，并为 CUDA GPU 路径提供对应实现和 benchmark 目标。

主要特性：

- **Band-locking**：已收敛的 band 被锁定，减少漂移并降低后续迭代中的重复计算。
- **Rayleigh-Ritz 加速**：周期性执行子空间对角化，改善收敛表现。
- **额外缓冲 band**：使用额外 10% 的 band 作为收敛缓冲区，降低收敛停滞风险。
- **MPI band-group 分布**：适配已有 MPI band-group 分布方式；locked band 和 unlocked band 按设计路径分别处理。
- **CPU/CUDA 设备路径**：基于 ABACUS 设备抽象层适配 CPU 与 CUDA GPU 执行。
- **子空间维度策略**：首次迭代使用 2D 子空间，后续迭代使用 3D 子空间。

可通过 INPUT 中的求解器设置选择 PPCG 路径。

---

### OpenMP 并行优化

在多个迭代求解器中加入 band 级 OpenMP 并行，以提升多 band 场景下的计算效率。

| 求解器 | 并行化区域 |
|--------|------------|
| **BPCG** | `line_minimize_with_block_op`、`calc_grad_with_block_op`、`normalize_op` |
| **Davidson** | `diag_once` 收敛检查、梯度计算、预处理、refresh |
| **DavSubspace** | `diag_once` 收敛检查、广义特征问题组装、refresh |

OpenMP 区域使用 `schedule(static)`，并通过 `if(nband > threshold)` 条件控制是否启用，避免小规模问题中线程开销超过收益。

---

### 共享正交化重构

新增 `DiagOrthogonalizer<T, Device>` 类，位于：

```text
source/source_hsolver/module_diag/diag_orthogonalizer.h
```

该类统一提供多个 solver 中反复出现的正交化操作：

- **基于 Cholesky 的正交归一化**：`cholesky_orth_parallel`
- **基于投影的正交化**：`project_out_parallel`、`overlap_with_metric`、`project_out_with_coeff`
- **带 S 度规的 Schmidt 正交化**：`schmidt_orthogonalize_s_metric`
- **普通 Gram-Schmidt 正交化和正交性检查**

该重构替代了 BPCG、CG、Davidson、PPCG 中部分分散的手写正交化逻辑，减少重复实现，并提供更集中的维护入口。

需要说明的是，Davidson 的子空间扩展、refresh 和正交化过程耦合较深，因此这部分采用较保守的重构方式：只抽取可以安全共享的底层正交化操作，不强行合并 Davidson 自身的迭代流程。

---

### DiagoTrace 收敛诊断

新增轻量级 header-only CSV 追踪器：

```text
source/source_hsolver/module_diag/diago_trace.h
```

用于记录每次迭代的收敛数据，辅助性能分析和调试。

通过环境变量控制：

```bash
ABACUS_DIAGO_TRACE=1              # 启用追踪，默认仅 rank 0 输出
ABACUS_DIAGO_TRACE_FILE=<path>    # 自定义输出路径
ABACUS_DIAGO_TRACE_ALL_RANKS=1    # 所有 MPI rank 分别输出
```

输出列：

```text
solver, rank, iter, nband, max_residual, avg_residual, n_converged, orth_error, note
```

已接入以下迭代求解器：

- PPCG
- BPCG
- CG
- Davidson

默认情况下 DiagoTrace 完全关闭，不产生文件，也不改变求解流程。MPI 情况下默认只让 rank 0 写 CSV；如果启用 `ABACUS_DIAGO_TRACE_ALL_RANKS=1`，每个 rank 会输出独立文件，避免多个进程写同一个 CSV。

---

### DiagoAutoSelector 求解器推荐

新增 header-only 求解器推荐器：

```text
source/source_hsolver/module_diag/diago_auto_selector.h
```

它根据问题特征给出可解释的求解器推荐，包括：

- 当前 method；
- 计算类型；
- 矩阵/基组规模；
- band 数；
- MPI pool 进程数；
- SCF 迭代轮次；
- device 类型。

通过环境变量控制：

```bash
ABACUS_DIAGO_AUTO_REPORT=1    # 仅报告推荐结果，不改变实际 solver
ABACUS_DIAGO_AUTO_SELECT=1    # 使用推荐 solver 覆盖当前 method
```

推荐规则按优先级大致如下：

1. **GPU 设备** -> `bpcg`，PPCG 已适配 CUDA 路径，但在缺少充分 benchmark 前，AutoSelector 优先推荐计算形态更规整的 block CG 路径。
2. **NSCF 计算** -> `dav`，优先选择更稳健的完全收敛路径。
3. **MPI + 大量能带** -> `bpcg`，block 操作更容易受益于并行。
4. **大量能带** -> `ppcg`，projected/block 更新更有潜在收益。
5. **大 PW 子空间 + 非首轮 SCF** -> `dav_subspace`。
6. **默认情况** -> `cg`，作为保守选择。

AutoSelector 是启发式推荐机制，不声称在所有体系上都给出最优 solver。它的主要目标是提供可解释的选择依据，便于 benchmark 和后续规则校准。

安全机制：

- `ABACUS_DIAGO_AUTO_REPORT=1` 只输出推荐，不改变求解器。
- 只有设置 `ABACUS_DIAGO_AUTO_SELECT=1` 时才会实际切换。
- 预条件器设置后不会跨 `dav_subspace` 边界切换，避免使用不一致的 preconditioner。

---

## Benchmark 与测试基础设施

新增或补充以下测试/benchmark 目标：

| 目标 | 描述 |
|------|------|
| `MODULE_HSOLVER_ppcg` | PPCG 单元测试，包括随机 Hermite 矩阵和固定大小矩阵 |
| `MODULE_HSOLVER_ppcg_bench` | PPCG 性能 benchmark |
| `MODULE_HSOLVER_bpcg_bench` | BPCG 性能 benchmark |
| `MODULE_HSOLVER_david_bench` | Davidson 性能 benchmark |
| `MODULE_HSOLVER_ppcg_bench_cuda` | CUDA 环境下的 PPCG benchmark 目标 |
| `MODULE_HSOLVER_openmp_consistency` | OpenMP 一致性测试，覆盖 BPCG 和 Davidson 的不同 `OMP_NUM_THREADS` 配置 |

基础测试命令示例：

```bash
# PPCG 单元测试
ctest --test-dir build -V -R MODULE_HSOLVER_ppcg

# OpenMP 一致性测试
ctest --test-dir build -V -R MODULE_HSOLVER_openmp_consistency
```

DiagoTrace 可通过以下方式验证：

```bash
export ABACUS_DIAGO_TRACE=1
export ABACUS_DIAGO_TRACE_FILE=diago_trace.csv
```

运行相关 hsolver 测试后，检查 `diago_trace.csv` 是否生成并包含如下表头：

```text
solver,rank,iter,nband,max_residual,avg_residual,n_converged,orth_error,note
```

DiagoAutoSelector 可先使用报告模式验证：

```bash
export ABACUS_DIAGO_AUTO_REPORT=1
unset ABACUS_DIAGO_AUTO_SELECT
```

该模式只输出推荐和原因，不改变实际 solver，适合作为 benchmark 前的观察工具。

---

## 兼容性与行为变化

默认情况下，本 PR 不改变原有用户行为：

- 原有 solver 仍按输入参数选择。
- OpenMP 并行区域由 `_OPENMP` 和 band 数阈值保护。
- DiagoTrace 默认关闭。
- DiagoAutoSelector 默认关闭。
- `ABACUS_DIAGO_AUTO_REPORT=1` 只输出推荐，不改变 solver。
- 只有显式设置 `ABACUS_DIAGO_AUTO_SELECT=1` 时，才会使用推荐 solver 覆盖当前 method。

因此，本 PR 中的新功能均为增量式接入；主动开启自动选择模式后，PW 求解器选择才可能发生变化。

---

## 破坏性变更

无默认破坏性变更。

需要注意的是：

- `ABACUS_DIAGO_AUTO_SELECT=1` 是显式 opt-in 行为，会改变 PW 求解器选择。
- DiagoTrace 在启用后会产生 CSV 文件；默认关闭时没有额外输出。
- AutoSelector 当前为启发式规则系统，后续可结合更多 benchmark 数据继续校准。

---

## 后续工作

后续可以继续推进以下方向：

- 基于更多真实体系 benchmark 校准 AutoSelector 推荐规则。
- 对 Davidson 重构后的性能波动做针对性回补。
- 扩展 DiagoTrace 的统计能力，例如输出全局 residual reduce 结果。
- 对 PPCG、BPCG、Davidson 在不同 band 数和并行规模下做系统 benchmark。
