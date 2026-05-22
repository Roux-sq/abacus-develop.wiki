# PPCG 测试使用指南

## 编译

在 `abacus-develop/` 目录下：

```bash
# 配置（仅首次，或依赖变化时）
CC=/opt/intel/oneapi/mpi/2021.13/bin/mpicc \
CXX=/opt/intel/oneapi/mpi/2021.13/bin/mpicxx \
cmake -B build -DBUILD_TESTING=ON -DENABLE_MPI=ON -DENABLE_LCAO=ON

# 编译 PPCG 测试目标
cmake --build build -j$(nproc) --target MODULE_HSOLVER_ppcg
```

## 运行

```bash
# 方式一：单进程直接运行
mpirun -np 1 ./build/source/source_hsolver/test/MODULE_HSOLVER_ppcg

# 方式二：多进程（在其他机器上）
mpirun -np 4 ./build/source/source_hsolver/test/MODULE_HSOLVER_ppcg

# 方式三：通过 ctest（单进程）
ctest --test-dir build -V -R MODULE_HSOLVER_ppcg
```

## 测试用例

| 测试名称 | 矩阵大小 | 波段数 | 稀疏度 | 容差 |
|----------|----------|--------|--------|------|
| Fixed4x4Matrix | 4×4 固定矩阵 | 2 | 0% | 1e-2 |
| SmallDense | 40×40 随机 | 4 | 0% | 1e-2 |
| MediumDense | 100×100 随机 | 10 | 0% | 5e-2 |
| MediumSparse | 100×100 随机 | 10 | 60% | 5e-2 |
| LargeSparse | 200×200 随机 | 20 | 80% | 5e-2 |

每个随机矩阵测试使用 `HPsi` 生成随机厄密特阵，初始 psi 由 LAPACK 特征向量加随机扰动构造，验证 PPCG 求解的特征值与 LAPACK `zheev` 精确对角化结果一致。

## 预期输出

```
[==========] Running 5 tests from 1 test suite.
[----------] 5 tests from DiagoPPCGTest
[ RUN      ] DiagoPPCGTest.Fixed4x4Matrix
[       OK ] DiagoPPCGTest.Fixed4x4Matrix (45 ms)
[ RUN      ] DiagoPPCGTest.SmallDense
[       OK ] DiagoPPCGTest.SmallDense (60 ms)
[ RUN      ] DiagoPPCGTest.MediumDense
[       OK ] DiagoPPCGTest.MediumDense (200 ms)
[ RUN      ] DiagoPPCGTest.MediumSparse
[       OK ] DiagoPPCGTest.MediumSparse (180 ms)
[ RUN      ] DiagoPPCGTest.LargeSparse
[       OK ] DiagoPPCGTest.LargeSparse (500 ms)
[----------] 5 tests from DiagoPPCGTest (985 ms total)
[==========] 5 tests from 1 test suite ran. (985 ms total)
[  PASSED  ] 5 tests.
```

## 相关文件

| 文件 | 说明 |
|------|------|
| `source/source_hsolver/test/diago_ppcg_test.cpp` | 测试源码 |
| `source/source_hsolver/test/diago_mock.h` | HPsi 随机矩阵生成器 |
| `source/source_hsolver/diago_ppcg.cpp` | PPCG 实现（被测目标） |
| `source/source_hsolver/diago_ppcg.h` | PPCG 接口 |

## Benchmark 效率测试

Benchmark 脚本位于 `benchmark/` 目录（与 `abacus-develop/` 平级），编译仍在 `abacus-develop/build/` 中进行。

支持三种算法：**PPCG**、**BPCG**、**Davidson**。

### 编译 benchmark 目标

在 `abacus-develop/` 目录下：

```bash
# 配置（仅首次）
CC=/opt/intel/oneapi/mpi/2021.13/bin/mpicc \
CXX=/opt/intel/oneapi/mpi/2021.13/bin/mpicxx \
cmake -B build -DBUILD_TESTING=ON -DENABLE_MPI=ON -DENABLE_LCAO=ON

# 编译 PPCG benchmark
cmake --build build -j$(nproc) --target MODULE_HSOLVER_ppcg_bench

# 编译 BPCG benchmark
cmake --build build -j$(nproc) --target MODULE_HSOLVER_bpcg_bench

# 编译 Davidson benchmark
cmake --build build -j$(nproc) --target MODULE_HSOLVER_david_bench
```

### 直接运行

```bash
# PPCG（支持 n_extra 和 block_size 参数）
mpirun -np 1 ./build/source/source_hsolver/test/MODULE_HSOLVER_ppcg_bench 500 50 6 1e-7 [n_extra] [block_size]
# 输出 CSV: npw,nband,sparsity,mpi_procs,omp_threads,iterations,time_ms,max_error

# BPCG
mpirun -np 1 ./build/source/source_hsolver/test/MODULE_HSOLVER_bpcg_bench 500 50 6 1e-7
# 输出 CSV: npw,nband,sparsity,mpi_procs,omp_threads,time_ms,max_error  （无迭代次数）

# Davidson
mpirun -np 1 ./build/source/source_hsolver/test/MODULE_HSOLVER_david_bench 500 50 6 1e-7
# 输出 CSV: npw,nband,sparsity,mpi_procs,omp_threads,iterations,time_ms,max_error
```

### 使用脚本批量测试

在 `benchmark/` 目录下：

```bash
# 默认测试 PPCG（向后兼容）
bash bench_ppcg.sh --quick

# 指定算法
bash bench_ppcg.sh --quick --algo bpcg
bash bench_ppcg.sh --quick --algo david

# 完整模式（4 种矩阵配置 × 3 种线程数）
bash bench_ppcg.sh --algo david

# 输出到指定文件（默认 <algo>_bench_results.csv）
bash bench_ppcg.sh --quick --algo bpcg my_bpcg.csv
```

脚本会在 stderr 显示进度，结果写入指定的 CSV 文件。

### 跨分支对比

```bash
cd benchmark

# 默认对比 feat/sq_ppcg（基线）vs 当前分支，依次测试 PPCG / BPCG / Davidson
bash compare_branches.sh

# 指定两个分支 + 快速模式
bash compare_branches.sh feat/sq_ppcg feat/sq_ppcg_v2 --quick
```

`compare_branches.sh` 会对每种算法：
- 自动将 benchmark 源码和 CMake target 注入到没有对应 target 的分支
- 检测分支是否支持 PPCG v2 特性（`set_block_sizes` 等），自动添加 `PPCG_V2` 编译宏
- 编译、运行后自动清理注入的文件，再切到下一分支
- 对比完成后恢复到原始分支

输出文件保存在 `benchmark/` 下：`ppcg_before.csv`、`ppcg_after.csv`、`bpcg_before.csv`、`bpcg_after.csv`、`david_before.csv`、`david_after.csv`。

### Benchmark 配置

| 参数 | 快速模式 | 完整模式 |
|------|----------|----------|
| 矩阵配置数 | 2 | 4 |
| OpenMP 线程数 | 1, 2, 4 | 1, 2, 4 |
| MPI 进程数 | 1 | 1 |
| 重复次数 | 1 | 1 |

### Benchmark 文件说明

| 文件 | 说明 |
|------|------|
| `benchmark/bench_ppcg.sh` | 单分支批量效率测试脚本（`--algo` 切换算法，每个测试 120s 超时） |
| `benchmark/compare_branches.sh` | 跨分支对比测试脚本（依次测试 3 种算法） |
| `benchmark/ppcg_bench.cpp` | PPCG benchmark 源码。支持可选参数 `n_extra` 和 `block_size` |
| `benchmark/bpcg_bench.cpp` | BPCG benchmark 源码 |
| `benchmark/david_bench.cpp` | Davidson benchmark 源码 |

## 修复记录

### 已修复 Bug

1. **`update_vectors_blocked` catch 块 band_offset 提前递增**（diago_ppcg.cpp）
   - 问题：eigenproblem 求解失败时 fallback 路径先推进 band_offset 再复制向量，导致复制了错误的 band
   - 修复：先复制当前 block 的向量，再推进 band_offset

2. **HPsi mock 预优器改进**（diago_mock.h）
   - 原：随机值 `K_i = 1.0 + random/9999.0`（范围 [1.0, 2.0]，与矩阵无关）
   - 新：Jacobi 预优器 `K_i = |H_ii| + 1.0`（范围 [1.0, 2.0]，与矩阵对角元相关）

### 收敛诊断日志

PPCG 的 `diag()` 每 10 个迭代向 stderr 输出残差范数和锁定状态，格式：
```
[PPCG] iter=10 err[0]=0.354 err[end]=0.466 ethr=1e-07 locked=0/10 blocked=no
```

### Blocked variant 启用方式

blocked variant（3ki×3ki 子空间）和 extra bands 通过 CLI 参数启用（不传则默认 per-band 模式）：

```bash
# 启用 blocked variant: block_size=5, n_extra=5
mpirun -np 1 ./build/source/source_hsolver/test/MODULE_HSOLVER_ppcg_bench 100 10 0 1e-7 5 5
# 参数: npw nband sparsity ethr n_extra block_size
```

### 当前基准结果（单分支，Jacobi 预优器）

快速模式（--quick）：100×100 dense + 200×200 sparse，OMP=1/2/4

| 算法 | 100×100/10/dense (ms) | 200×200/20/sparse (ms) | 迭代 | 最大误差 |
|------|----------------------|------------------------|------|---------|
| PPCG | 141.6 | 834.0 | 200(满) | 1.2e-11 |
| BPCG | 2.8 | 13.0 | N/A | 2.4e-2 |
| Davidson | 12.1 | 46.3 | 31 | 1.7e-7 |

**注意**：
- PPCG 仍跑满 200 迭代 —— 对随机非对角占优矩阵，残差范数在 200 迭代内未能降至 1e-7 以下，但特征值精度已达 1e-11
- BPCG 速度快但精度差（误差 0.02，远未收敛到 1e-7）
- Davidson 在速度和精度之间平衡最好
