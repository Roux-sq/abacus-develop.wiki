# ABACUS 特征值求解器并行化分析报告

> 分析日期：2026-05-04
> 分析范围：`abacus-develop/source/source_hsolver/` 目录及其子目录

---

## 一、现有求解器总览

代码库中实现了 **5 个迭代求解器** + **6 个直接求解器**：

### 1.1 迭代求解器

| 求解器 | 文件 | 算法 | 特点 |
|--------|------|------|------|
| **DiagoDavid** | `diago_david.h/cpp` (~500行) | Block Davidson | 主力迭代法，构建子空间后在 rank 0 对角化 |
| **Diago_DavSubspace** | `diago_dav_subspace.h/cpp` | 增强 Davidson | 支持 LAPACK/ELPA/ScaLAPACK 三种子空间后端 |
| **DiagoCG** | `diago_cg.h/cpp` | 共轭梯度法 | 逐带求解，内存占用小 |
| **DiagoBPCG** | `diago_bpcg.h/cpp` (~400行) | 块预条件 CG | 全部带同时处理，唯一有 GPU 核的迭代法 |
| **Diago_DavSubspace** | `diago_dav_subspace.h/cpp` | Davidson + 可选子空间求解器 | 支持 `diag_subspace=0`(LAPACK), `1`(ELPA), `2`(ScaLAPACK) |

### 1.2 直接求解器

| 求解器 | 依赖 | 说明 |
|--------|------|------|
| DiagoElpa | ELPA 库 | 分布式特征值求解 |
| DiagoScalapack | ScaLAPACK | `*sygvx/*hegvx` 包装 |
| DiagoLapack | LAPACK | 串行求解 |
| DiagoCusolver | cuSOLVER | 单 GPU `cusolverDn*sygvd` |
| DiagoCusolverMP | cuSOLVER-MP | 多 GPU 分布式求解 |
| DiagoPexsi | PEXSI 库 | 极点展开方法 |

### 1.3 关键文件结构

```
source/source_hsolver/
├── hsolver.h/cpp              # 求解器基类工具
├── hsolver_pw.h/cpp           # 平面波基组求解器（主调度器）
├── hsolver_lcao.h/cpp         # LCAO 基组求解器
├── diago_david.h/cpp          # Block Davidson 求解器
├── diago_dav_subspace.h/cpp   # 增强 Davidson（可选子空间后端）
├── diago_cg.h/cpp             # 共轭梯度求解器
├── diago_bpcg.h/cpp           # 块预条件 CG 求解器
├── diago_elpa.h/cpp           # ELPA 包装
├── diago_scalapack.h/cpp      # ScaLAPACK 包装
├── diago_lapack.h/cpp         # LAPACK 包装
├── diago_cusolver.h/cpp       # cuSOLVER GPU 包装
├── diago_cusolvermp.h/cpp     # cuSOLVER-MP 多 GPU 包装
├── diag_comm_info.h           # MPI 通信信息结构体
├── diag_hs_para.h/cpp         # 并行广义特征值求解（ELPA/ScaLAPACK 分发）
├── para_linear_transform.h/cpp# 并行线性变换（波函数旋转）
├── diago_iter_assist.h/cpp    # 迭代辅助工具
├── diago_params.h/cpp         # 参数管理
├── parallel_k2d.h/cpp         # 2D 并行 k 点分布
├── kernels/
│   ├── hegvd_op.h/cpp         # Hermitian 广义特征值操作包装
│   ├── bpcg_kernel_op.h/cpp   # BPCG 内核操作（CPU）
│   ├── cuda/
│   │   ├── bpcg_kernel_op.cu  # BPCG GPU 内核
│   │   ├── diag_cusolver.cu   # cuSOLVER GVD 实现
│   │   ├── diag_cusolvermp.cu # cuSOLVER-MP 多 GPU
│   │   └── hegvd_op.cu        # GPU HEGVD 内核
│   └── rocm/                  # AMD ROCm 等效实现
└── module_genelpa/            # ELPA 求解器接口
```

---

## 二、当前并行化现状

### 2.1 MPI 并行 — 已有但不充分

#### 2.1.1 已有的 MPI 并行

**（1）基组分布**

平面波基组按 MPI 进程分块，通过 `diag_comm_info` 结构体管理：

```cpp
// diag_comm_info.h
struct diag_comm_info {
    int rank;       // 当前进程秩
    int nproc;      // 总进程数
    MPI_Comm comm;  // 对角化通信域
};
```

每个进程持有部分基矢，`hpsi_func`（矩阵-向量乘积）在各进程上并行执行各自的局部部分。

**（2）子空间矩阵归约** — `diago_david.cpp:611-638`

```cpp
#ifdef __MPI
    if (diag_comm.nproc > 1) {
        // 转置矩阵以适合归约
        ModuleBase::matrixTranspose_op<T, Device>()(nbase_x, nbase_x, hcc, hcc);

        auto* swap = new T[notconv * nbase_x];
        syncmem_complex_op()(swap, hcc + nbase * nbase_x, notconv * nbase_x);

        // 只归约新添加的部分（notconv * nbase_x）
        if (std::is_same<T, double>::value) {
            Parallel_Reduce::reduce_pool(hcc + nbase * nbase_x, notconv * nbase_x);
        } else {
            MPI_Reduce(swap, hcc + nbase * nbase_x, notconv * nbase_x,
                       MPI_DOUBLE_COMPLEX, MPI_SUM, 0, diag_comm.comm);
        }
        // ...
    }
#endif
```

各进程各自计算 `basis^T * hpsi` 的局部贡献，然后 `MPI_Reduce` 到 rank 0。

**（3）子空间结果广播** — `diago_david.cpp:696-698`

```cpp
MPI_Bcast(vcc, nbase_x * nbase_x, MPI_DOUBLE_COMPLEX, 0, diag_comm.comm);
MPI_Bcast(eigenvalue, nbase_x, MPI_DOUBLE, 0, diag_comm.comm);
```

rank 0 解完子空间问题后，将特征向量 `vcc` 和特征值广播给所有进程。

**（4）收敛检查** — `diago_bpcg.cpp:89`

```cpp
MPI_Allreduce(MPI_IN_PLACE, &not_conv, 1, MPI_C_BOOL, MPI_LOR, BP_WORLD);
```

在所有进程间 OR-归约收敛标志。

**（5）波函数旋转** — `para_linear_transform.h/cpp`

使用 `MPI_Isend`/`MPI_Irecv` 做列通信，实现分布式 U 矩阵乘法。

#### 2.1.2 MPI 并行瓶颈

| 瓶颈 | 位置 | 具体问题 |
|------|------|----------|
| **rank 0 瓶颈** | `diag_zhegvx` | 子空间对角化只在 rank 0 做（LAPACK 模式），大子空间时成为瓶颈，`O(nbase^3)` |
| **All-to-one 归约** | `cal_elem` → `MPI_Reduce` | 子空间矩阵归约是汇聚型通信，只优化了 `notconv * nbase_x` 部分，但仍然不可扩展 |
| **全特征向量广播** | `MPI_Bcast(vcc)` | 子空间大时 `nbase_x * nbase_x` 的广播量很大 |
| **阻塞通信** | `MPI_Reduce` | 同步阻塞，无法与计算重叠 |
| **BLACS 网格重建** | `diag_hs_para.cpp:88-117, 158-159` | ELPA/ScaLAPACK 每次调用都创建/销毁 BLACS 网格（`Cblacs_gridexit`），开销显著 |
| **无跨 k 点并行** | `HSolverPW::solve()` | k 点并行在外层，但诊断通信域内不跨 k 点 |

### 2.2 OpenMP 并行 — 几乎完全缺失

整个 `source_hsolver` 目录中**仅有 1 处** OpenMP pragma：

```cpp
// kernels/bpcg_kernel_op.cpp:198-199
#ifdef _OPENMP
#pragma omp parallel for collapse(1) schedule(static)
#endif
    for (int i = 0; i < n; i++) {
        hcc[i * ldh + i] = eigenvalue[i];
        scc[i * ldh + i] = one;
        vcc[i * ldh + i] = one;
    }
```

**大量高价值可并行循环完全没有 OpenMP**：

| 位置 | 文件 | 行号范围 | 循环内容 | 并行潜力 |
|------|------|----------|----------|----------|
| `line_minimize` | `bpcg_kernel_op.cpp` | 21-50 | `for band_idx < n_band` 逐带线搜索 | **高**：各带独立 |
| `calc_grad_with_block` | `bpcg_kernel_op.cpp` | 69-106 | `for band_idx < n_band` 梯度计算 | **高**：各带独立 |
| `normalize_op` | `bpcg_kernel_op.cpp` | 162-183 | `for m < notconv` 归一化 | **高**：各带独立 |
| `apply_eigenvalues_op` | `bpcg_kernel_op.cpp` | 116-123 | `for m < notconv` 特征值应用 | **高** |
| `precondition_op` | `bpcg_kernel_op.cpp` | 137-149 | `for m < notconv` 预条件 | **高** |
| Davidson `cal_grad` | `diago_david.cpp` | 343-488 | `for m < notconv` 梯度展开 | **高** |
| Davidson 收敛检查 | `diago_david.cpp` | 223-232 | `for m < nband` 收敛判断 | **中** |
| `SchmidtOrth` | `diago_david.cpp` | 逐带调用 | 正交化 | **中**：需处理依赖 |
| 特征值拷贝循环 | `diago_david.cpp` | 191-194 | `for m < nband` | **低**：循环太小 |

### 2.3 GPU/CUDA 支持 — 部分存在但不完整

| 组件 | GPU 状态 | 文件 |
|------|----------|------|
| BPCG line_minimize | **已有 CUDA 核** | `kernels/cuda/bpcg_kernel_op.cu` |
| BPCG calc_grad | **已有 CUDA 核** | `kernels/cuda/bpcg_kernel_op.cu` |
| cuSOLVER 子空间求解 | **已有**（单 GPU） | `kernels/cuda/diag_cusolver.cu` |
| cuSOLVER-MP | **已有**（多 GPU） | `kernels/cuda/diag_cusolvermp.cu` |
| HEGVD 操作 | **已有** | `kernels/cuda/hegvd_op.cu` |
| Davidson 迭代核 | **缺失** | 只有数据在 GPU 上的框架 |
| CG 迭代核 | **缺失** | 同上 |
| 预条件器核 | **部分缺失** | 声明有 GPU 版本，实现不完整 |
| normalize GPU | **部分缺失** | 同上 |
| ROCm 支持 | 有等效实现 | `kernels/rocm/` |

**内存管理**：使用设备无关抽象（`resize_memory_op<T, Device>`），支持 CPU/GPU 统一接口。

---

## 三、按题目分类的详细建议

### 题目 1：PPCG 方法实现

**难度**：⭐⭐⭐

**现状**：已有 BPCG（`DiagoBPCG`），PPCG（Projected Preconditioned Conjugate Gradient）是不同算法。PPCG 的关键特征：
- 在每次迭代中进行投影操作，确保搜索方向在约束空间内
- 预条件共轭梯度 + 投影算子

**具体可做**：
1. 参考 `diago_bpcg.h/cpp` 的类结构，新建 `diago_ppcg.h/cpp`
2. 核心差异：PPCG 在搜索方向更新后需施加投影算子 `P = I - S|psi><psi|`
3. 可复用 `bpcg_kernel_op.h` 中的 kernel 接口（`calc_grad_with_block`、`line_minimize`）
4. 预条件器设计可复用现有的对角预条件逻辑
5. 接口遵循 `DiagoBPCG` 的设计：`diag(hpsi_func, psi_in, eigenvalue_in, ethr_band)`

**推荐切入点**：
- 基于 `DiagoBPCG` 的 ATen Tensor 内存管理方式
- 复用 `calc_grad_with_block`、`line_minimize` 等已实现的 kernel
- 新增 `project_search_direction()` 方法实现投影

### 题目 2：混合精度求解器

**难度**：⭐⭐⭐

**现状**：代码已模板化了 `float`/`double`（通过 `template<typename T>`），但没有混合精度切换逻辑。

**具体可做**：

| 计算步骤 | 推荐精度 | 理由 |
|----------|----------|------|
| 子空间矩阵构建（GEMM） | `float` | 中间量，量大 |
| 梯度计算 | `float` | 迭代中间量 |
| 预条件操作 | `float` | 近似操作 |
| 特征值存储 | `double` | 最终结果 |
| 收敛判断 | `double` | 精度敏感 |
| 波函数更新 | `double` | 累加敏感 |

**关键代码路径**：
1. `calc_grad_with_block`（`bpcg_kernel_op.cpp:55-108`）：GEMM + 梯度
2. `cal_elem`（`diago_david.cpp:577-643`）：子空间 GEMM
3. `line_minimize`（`bpcg_kernel_op.cpp:96-?`）：线搜索

**实现策略**：
- 在 kernel 层新增 `float` 版本的计算，在入口处做 `float→double` 的精度恢复
- 可参考 `diago_cusolvermp.cpp` 中已有的精度处理模式
- 确保混合精度结果与双精度一致（误差 < 1e-6）

### 题目 3：MPI 并行优化

**难度**：⭐⭐⭐

#### 3.3.1 子空间对角化并行化（最高优先级）

**问题**：`DiagoDavid::diag_zhegvx` 只在 rank 0 执行 LAPACK 对角化。

**已有基础设施**：
- `diag_hs_para.h/cpp` 已实现了基于 ELPA/ScaLAPACK 的并行对角化
- `Diago_DavSubspace` 已支持 `diag_subspace=1`(ELPA), `2`(ScaLAPACK)
- 但 `DiagoDavid` 没有利用这个功能

**改动方案**：
1. 给 `DiagoDavid` 添加 `diag_subspace` 参数
2. 将 `diag_zhegvx` 中 LAPACK-only 逻辑改为根据参数分发：
   - `0` → 现有 LAPACK（rank 0）
   - `1` → 调用 `hsolver::diago_hs_para()` 使用 ELPA
   - `2` → 调用 `hsolver::diago_hs_para()` 使用 ScaLAPACK

#### 3.3.2 非阻塞通信

**问题**：`diago_david.cpp:620/625` 使用同步 `MPI_Reduce`。

**改动方案**：
- 将 `MPI_Reduce` 改为 `MPI_Ireduce`
- 在归约等待期间可执行其他不依赖归约结果的操作（如预条件器准备）
- 使用 `MPI_Wait` 在真正需要结果前同步

#### 3.3.3 BLACS 网格缓存

**问题**：`diag_hs_para.cpp` 每次调用都创建/销毁 BLACS 网格。

**改动方案**：
- 在 `HSolverPW` 或 `DiagoDavid` 的构造/析构中管理 BLACS 网格生命周期
- 避免反复 `Cblacs_gridinit` / `Cblacs_gridexit`

### 题目 4：OpenMP 多线程加速

**难度**：⭐⭐ **（最大低垂果实）**

#### 4.1 最高优先级：BPCG 带循环

这些循环中每个 band 完全独立，是**最简单的 OpenMP 并行候选**：

**（1）`line_minimize` — `bpcg_kernel_op.cpp:21-50`**

```cpp
// 当前代码：
for (int band_idx = 0; band_idx < n_band; band_idx++) {
    // 计算 epsilo_0, epsilo_1, epsilo_2
    Parallel_Reduce::reduce_pool(epsilo_0);  // ← 需要修改
    // 更新 psi, hpsi
}

// 修改为：
#pragma omp parallel for schedule(static)
for (int band_idx = 0; band_idx < n_band; band_idx++) {
    // 注意：Parallel_Reduce::reduce_pool 需改为线程局部变量
    // 或使用 #pragma omp critical / atomic
}
```

**注意**：此循环中有 `Parallel_Reduce::reduce_pool()` 调用（MPI 通信），在线程内需要改为：
- 线程内先局部求和 → `#pragma omp reduction(+:var)` 归约 → 最后再做一次 MPI reduce

**（2）`calc_grad_with_block` — `bpcg_kernel_op.cpp:69-106`**

同样的模式：外层 `for band_idx` 循环，每个带独立计算梯度、误差、beta 系数。内部的 `Parallel_Reduce::reduce_pool` 需要改为 OpenMP reduction + 单次 MPI。

**（3）`normalize_op` — `bpcg_kernel_op.cpp:162-183`**

```cpp
// 可直接并行化，无 MPI 通信依赖
#pragma omp parallel for schedule(static)
for (int m = 0; m < notconv; m++) {
    // 归一化第 m 个向量
}
```

**（4）`apply_eigenvalues_op` — `bpcg_kernel_op.cpp:116-123`**

```cpp
#pragma omp parallel for schedule(static)
for (int m = 0; m < notconv; m++) {
    for (int idx = 0; idx < nbase; idx++) {
        result[m * nbase_x + idx] = eigenvalues[m] * vectors[m * nbase_x + idx];
    }
}
```

**（5）`precondition_op` — `bpcg_kernel_op.cpp:137-149`**

```cpp
#pragma omp parallel for schedule(static)
for (int m = 0; m < notconv; m++) {
    // 预条件操作，内部调用 vector_div_vector_op
}
```

#### 4.2 中优先级：Davidson 循环

**（1）Davidson `cal_grad` 中的循环 — `diago_david.cpp:343-488`**

```cpp
// vc_ev_vector 拷贝（343-348行）
#pragma omp parallel for schedule(static)
for (int m = 0; m < notconv; m++) {
    syncmem_complex_op()(vc_ev_vector + m * nbase,
                         vcc + unconv[m] * nbase_x, nbase);
}

// 特征值缩放循环（399-423行）
#pragma omp parallel for schedule(static)
for (int m = 0; m < notconv; m++) {
    // 各带独立的 vector_mul_vector 操作
}

// 预条件循环（469-494行）
#pragma omp parallel for schedule(static)
for (int m = 0; m < notconv; m++) {
    // 各带独立的 vector_div_vector 操作
}
```

**（2）收敛检查 — `diago_david.cpp:223-232`**

```cpp
this->notconv = 0;
// 可用 OpenMP 并行但需注意 notconv 的归约
int local_notconv = 0;
#pragma omp parallel for reduction(+:local_notconv) schedule(static)
for (int m = 0; m < nband; m++) {
    convflag[m] = (std::abs(this->eigenvalue[m] - eigenvalue_in[m]) < ethr_band[m]);
    if (!convflag[m]) local_notconv++;
    eigenvalue_in[m] = this->eigenvalue[m];
}
this->notconv = local_notconv;
```

#### 4.3 预期加速比

| 线程数 | 预期加速比（BPCG kernel） | 预期加速比（Davidson） |
|--------|--------------------------|----------------------|
| 2 | ~1.7x | ~1.5x |
| 4 | ~3.0x | ~2.5x |
| 8 | ~5.0x | ~3.5x |

### 题目 5：GPU 异构加速

**难度**：⭐⭐⭐⭐

**现状分析**：
- BPCG 已有 CUDA 核（`kernels/cuda/bpcg_kernel_op.cu`）
- Davidson 和 CG 只有数据在 GPU 上的框架，**没有 GPU 核函数**
- 子空间求解可用 cuSOLVER（已有）

**可做**：

| 组件 | 当前状态 | 建议 |
|------|----------|------|
| Davidson `cal_grad` 核 | 缺失 | 为 `vc_ev_vector` 拷贝、GEMM 后处理、预条件写 CUDA 核 |
| Davidson `cal_elem` 核 | GEMM 已走 GPU BLAS | 归约部分可优化 |
| CG `calc_grad` 核 | 缺失 | 实现 GPU 版梯度计算 |
| `normalize_op` GPU | 声明存在，实现不完整 | 补全 CUDA 核 |
| `precondition_op` GPU | 声明存在，实现不完整 | 补全 CUDA 核 |
| `apply_eigenvalues_op` GPU | 声明存在，实现不完整 | 补全 CUDA 核 |

### 题目 6：代码重构与模块化

**难度**：⭐⭐⭐

**现状问题**：
- `diago_david.cpp` ~500 行，`diago_bpcg.cpp` ~400 行，逻辑混杂
- Davidson/CG/BPCG 有重复的正交化逻辑（`SchmidtOrth` / `schmit_orth`）
- - *计算方法课上说施密特正交化会带来误差问题，或许可以进行修改？*
- 预条件器逻辑散落在各处

**可做**：
1. 提取共享正交化模块（`module_orthogonal/`）
2. 预条件器抽象为策略类（`Preconditioner` 接口）
3. 统一 kernel 操作接口（已有部分，但不完整）
4. 通信策略抽象（MPI/不开通信的抽象层）

### 题目 7：单元测试框架

**难度**：⭐⭐

**现状**：有 `test/` 子目录，但需评估覆盖率。

**建议**：
1. 为各 kernel 操作写单元测试（`normalize_op`, `precondition_op` 等）
2. 为各求解器写集成测试（对比 LAPACK 精确解）
3. 添加并行正确性测试（不同 MPI rank 数下结果一致性）

### 题目 8：效率提升与算法优化

**难度**：⭐⭐⭐

**可做**：
1. Davidson 子空间刷新策略优化（当前固定 `david_ndim=4`）
2. 预条件器改进（当前是对角预条件 `T = diag(H)^{-1}`，可尝试 Teter 或 Kresse 预条件）
3. 收敛阈值自适应（根据 SCF 阶段动态调整 `ethr_band`）
4. 初始猜测优化（利用 `use_k_continuity`，相邻 k 点波函数延续）

---

## 四、优先级建议

如果以**获得最大性能提升 / 工作量比**为目标，推荐按以下顺序推进：

| 优先级 | 题目 | 理由 | 预期收益 |
|--------|------|------|----------|
| **1** | 题目 4（OpenMP） | 代码改动最少，几乎所有 band 循环都可并行 | 4 线程 3-5x |
| **2** | 题目 3（MPI） | 子空间对角化并行化解决 rank 0 瓶颈 | 大体系显著受益 |
| **3** | 题目 2（混合精度） | kernel 层改动，GEMM/梯度用 float | 1.5-2x |
| **4** | 题目 1（PPCG） | 基于 BPCG 框架新增算法 | 算法创新分 |
| **5** | 题目 8（算法优化） | 预条件器改进可直接提升收敛速度 | 减少迭代次数 |
| **6** | 题目 5（GPU） | 需要 CUDA 编程经验，工作量大 | 10x（需 GPU） |
| **7** | 题目 6（重构） | 加分项，不直接影响性能 | 代码质量 |
| **8** | 题目 7（测试） | 基础设施工作 | 保障质量 |

**最推荐组合**：题目 4（OpenMP）+ 题目 3（MPI 子空间并行）。这两个改动互补且覆盖面广，OpenMP 在单节点内利用多核，MPI 优化跨节点通信，能同时提升小体系和大规模并行性能。

---

## 五、关键代码路径索引

### Davidson 迭代核心流程（`diago_david.cpp`）

```
diag_once() [line 117]
├── SchmidtOrth() [line 163]        ← 初始正交化（串行，可优化）
├── hpsi_func() [line 185]          ← H*psi（已有 MPI 并行）
├── cal_elem() [line 187]           ← 构建子空间矩阵
│   └── gemm_op + MPI_Reduce [611]  ← ← MPI 瓶颈
├── diag_zhegvx() [line 189]        ← 子空间对角化
│   └── 仅 rank 0                   ← ← 最大瓶颈
├── 迭代循环 [line 199]
│   ├── cal_grad() [line 203]       ← 预条件梯度
│   │   ├── gemm/gemv_op            ← GEMM 已有
│   │   ├── vector_div_vector [469] ← ← 可 OpenMP
│   │   └── SchmidtOrth [547]       ← ← 可 OpenMP
│   ├── cal_elem() [line 215]       ← 子空间矩阵
│   ├── diag_zhegvx() [line 217]    ← 子空间对角化
│   └── 收敛检查 [line 223]         ← ← 可 OpenMP
└── gemm_op 更新波函数 [line 244]   ← GEMM 已有
```

### BPCG 迭代核心流程（`diago_bpcg.cpp`）

```
diag()
├── calc_hpsi_with_block()          ← H*psi
├── diag_hsub()                     ← 子空间对角化
│   └── gemm + hegvd_op             ← GPU 可用
├── 迭代循环
│   ├── calc_grad_with_block() [kernel]  ← ← 最大 OpenMP 收益
│   │   └── line_minimize_with_block_op  ← ← 最大 OpenMP 收益
│   ├── orth_projection()           ← 正交投影
│   ├── orth_cholesky()             ← Cholesky 正交化
│   └── test_error() [line 70]      ← MPI_Allreduce
└── rotate_wf()                     ← 波函数旋转
    └── PLinearTransform::act()     ← MPI_Isend/IRecv
```

---

*报告结束*
