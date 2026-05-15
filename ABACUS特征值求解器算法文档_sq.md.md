# ABACUS 特征值求解器算法文档(sq)

> 分析范围：`source/source_hsolver/` 目录及其子目录
> 代码版本：ABACUS `src/abacus-develop`
> 撰写日期：2026-05-12

---

## 1. 背景与数学基础

### 1.1 DFT 中的广义特征值问题

ABACUS 基于密度泛函理论（DFT），在自洽场（SCF）迭代中，每一轮需要根据当前的电荷密度构造 Kohn-Sham 哈密顿量，并求解对应的广义特征值问题：

$$H\psi = \lambda S\psi$$

其中 $H \in \mathbb{C}^{n \times n}$ 为哈密顿矩阵，$S \in \mathbb{C}^{n \times n}$ 为重叠矩阵（度量基组内积），$\psi \in \mathbb{C}^{n}$ 为单电子波函数（特征向量），$\lambda \in \mathbb{R}$ 为能级（特征值）。实际计算中通常只需求解最低的 $k$ 个特征对（$k$ 略大于占据态数目），而非全谱对角化。

在不同基组下，问题的具体形式有所不同：

- **平面波（PW）基组**下，平面波天然正交归一，$S = I$，问题退化为标准厄米特征值问题 $H\psi = \lambda\psi$。此时 `hpsi_func` 直接计算 $H|\psi\rangle$，`spsi_func` 退化为单位变换。
- **LCAO（原子轨道线性组合）基组**下，原子轨道之间非正交，$S$ 为非平凡的正定厄米矩阵，需保持广义特征值问题的形式。此时迭代求解器（如 DavSubspace）需额外处理 $S$ 的作用，或通过 Cholesky 分解 $S = LL^H$ 将其变换为标准问题求解。直接求解器（LAPACK/ELPA/ScaLAPACK）则直接接受 $H$ 和 $S$ 两个矩阵。

### 1.2 预条件器构造

在平面波基组下，动能算符 $-\frac{1}{2}\nabla^2$ 是对角矩阵，其对角元正比于 $|\mathbf{G}+\mathbf{k}|^2$（$\mathbf{G}$ 为倒格矢）。由于高能平面波分量对低能本征态的贡献较小，可以用动能对角元来近似哈密顿量的逆，作为预条件器加速收敛。

ABACUS 在 `hsolver_pw.cpp:update_precondition()` 中硬编码为 type 2，提供两种预条件器。两者均基于 `g2kin = |G+k|² × tpiba2`（其中 `tpiba2 = (2π/a)²` 为倒空间到能量单位的转换因子），作用于残差向量时执行逐元素除法：

- **Type 1**：$T_{ii} = \max(1, \mathrm{g2kin}_i)$，简单截断，保证预条件矩阵正定。
- **Type 2**（默认）：$T_{ii} = 1 + \mathrm{g2kin}_i + \sqrt{1 + (\mathrm{g2kin}_i - 1)^2}$，是 $\max(1, \mathrm{g2kin}_i)$ 的一个平滑逼近。注意该公式并非文献中标准的 Teter 有理预条件器（Teter, Payne & Allan, 1989），后者具有不同的大 $x$ 渐近行为。此平滑形式在 $x \gg 1$ 时趋近 $2x$，实践中与标准 Teter 公式效果相近但实现更简洁。

两种 type 均通过 `precondition_type` 局部变量选择（当前固定为 2，未暴露为输入参数）。

### 1.3 收敛判据

ABACUS 中不同求解器使用了不同的收敛判据，这一点在跨求解器对比时需特别注意：

**特征值差分判据**（CG、Davidson、DavSubspace）：

$$|\lambda_m^{(k)} - \lambda_m^{(k-1)}| < \varepsilon_m$$

即相邻两次迭代的特征值估计之差小于 per-band 阈值 `ethr_band[m]`。该判据实现简单、无额外计算开销，但存在数值风险：当能级接近简并或收敛较慢时，特征值可能"假收敛"（特征值已稳定但特征向量尚未收敛），也可能因振荡而延迟收敛。

**残差范数判据**（BPCG）：

$$\|H\psi_m - \varepsilon_m \psi_m\| < \varepsilon_m$$

BPCG 使用 `calc_grad_with_block` 中计算的残差 L2 范数作为收敛度量。残差范数是更严格的判据——残差收敛意味着特征向量也已收敛，避免了"假收敛"问题。代价是需要额外维护残差向量。

**阈值设置**：$\varepsilon_m$ 的初值由 `diag_thr` 参数统一设定，经 `cal_smooth_ethr()` 根据轨道占据数平滑调整，未占据轨道的阈值上界为 $10^{-5}$。

**外层重试逻辑**：CG 和 Davidson 在 SCF 迭代中允许部分能带未收敛即退出（`notconv ≤ 5`），在 NSCF 计算中则要求全部收敛。这一设计的理由是 SCF 迭代早期哈密顿量本身不精确，逐轮过度收敛意义不大。

---

## 2. 求解器架构

### 2.1 三层架构

```
HSolverPW<T, Device> / HSolverLCAO<T, Device>   ← 入口调度层
    │
    ├── DiagoCG / DiagoDavid / DiagoBPCG / Diago_DavSubspace  ← 迭代求解器层
    │
    └── kernels (hegvd_op, bpcg_kernel_op)      ← 计算内核层
```

- **入口层**（`hsolver_pw.cpp` / `hsolver_lcao.cpp`）：根据输入参数中的 `diago_method` 选择求解器，构造 `hpsi_func`/`spsi_func` 的 lambda 闭包（将哈密顿量/重叠矩阵的基组特定操作封装为类型擦除的函数对象），按 k 点循环调用求解器的 `diag()` 方法。入口层还负责 `ethr_band` 阈值的平滑初始化（`cal_smooth_ethr`）。
- **求解器层**：实现具体的迭代算法，通过模板参数 `T` 和 `Device` 实现类型与设备的双重多态。每个求解器以 `diag()` 为统一入口，接受函数对象作为 H/S 算子抽象，在编译期通过设备 tag 分发到底层 kernel。
- **内核层**：提供设备无关（CPU/GPU）的计算原语——矩阵乘法（`gemm_op`/`gemv_op`）、特征值求解（`hegvd_op`）、以及 BPCG 专用的梯度/线搜索 operator（`bpcg_kernel_op`）。CPU 和 GPU 版本以同名 struct 模板特化实现，上层代码无需 `ifdef`。

这种"策略-模板-内核"三层分离的设计使得添加新求解器只需在求解器层实现 `diag()` 方法，无需修改入口层调度逻辑或底层 kernel。

### 2.2 函数对象接口

所有迭代求解器通过 `std::function` 接受算子：

```cpp
using HPsiFunc = std::function<void(T*, T*, int, int)>;  // H|ψ⟩
using SPsiFunc = std::function<void(T*, T*, int, int)>;  // S|ψ⟩
```

调用约定：`func(input_ptr, output_ptr, dim, nvec)`，实现哈密顿量与具体基组的解耦。

### 2.3 模板设计

求解器模板参数：

| 参数 | 取值 | 含义 |
|------|------|------|
| `T` | `float`, `double`, `std::complex<float>`, `std::complex<double>` | 数据类型 |
| `Device` | `base_device::DEVICE_CPU`, `base_device::DEVICE_GPU` | 计算设备 |

使用 `GetTypeReal<T>::type` 获取对应的实数类型。所有操作通过设备感知的 kernel 函数分发（`gemm_op<T, Device>`, `dot_real_op<T, Device>` 等）。

### 2.4 内存管理

使用 ABACUS 的 ATen Tensor 抽象：

- **分配**：`ct::Tensor(dtype, device, shape)` / `resmem_*_op()`
- **拷贝**：`syncmem_*_op()`（host↔device, device↔device）
- **映射**：`ct::TensorMap(external_ptr, ...)` 包装外部指针
- **命名记录**：`resmem_complex_op()(ptr, size, "DAV::basis")` 用于 profiling

### 2.5 求解器选择

**PW 基组**（`hsolver_pw.cpp`）：

| `diago_method` | 求解器 |
|---|---|
| `"cg"` | DiagoCG |
| `"bpcg"` | DiagoBPCG |
| `"dav_subspace"` | Diago_DavSubspace |
| `"dav"` | DiagoDavid |

**LCAO 基组**（`hsolver_lcao.cpp`）：`"lapack"`, `"genelpa"`, `"scalapack_gvx"`, `"cusolver"`, `"cusolvermp"`, `"pexsi"`

---

## 3. 迭代求解器详细分析

### 3.1 DiagoCG — 共轭梯度法

**文件**：`diago_cg.h/cpp`（~700 行）
**算法类型**：逐带求解（band-by-band），最小内存占用，无 GPU 路径

CG 的设计哲学是"用时间换空间"——每次只优化一条能带，所需辅助向量与基组大小 $N_{pw}$ 同阶，内存友好但无法利用能带间并行。外层重试循环配合子空间对角化（`subspace_func`）部分弥补了逐带求解收敛慢的缺点。

#### 3.1.1 算法流程

```
输入：hpsi_func(HX), spsi_func(SX), psi[nband×dim], ethr_band[nband], prec[dim]
输出：eigenvalue[nband], 更新后的 psi

for m = 0 to nband-1:                    // 逐带处理
    φ_m = psi[m]
    sφ = S·φ_m
    schmit_orth(m, psi, sφ, φ_m)         // 对 psi[0..m-1] 的 S-正交化
    sφ = S·φ_m                           // 重新计算 S|φ_m⟩（正交化后 φ_m 已变）
    hφ = H·φ_m
    λ_m = ⟨φ_m|hφ⟩

    初始化：cg_norm=0, theta=0, iter=0
    do:
        // 1. 预条件梯度
        pphi = sφ / prec                  // P·|sφ⟩
        grad = hφ / prec                  // P·|hφ⟩
        λ = ⟨sφ|grad⟩ / ⟨sφ|pphi⟩        // 预条件 Rayleigh 商
        grad = grad - λ·pphi              // grad = P·hφ - λ·P·sφ

        // 2. 梯度对已收敛的带正交化
        scg = S·grad
        for j < m: grad -= ⟨ψ_j|scg⟩ ψ_j

        // 3. 共轭方向更新（Polak-Ribière 变体）
        g0 = P·scg                         // 预条件 S-梯度
        gg_now = ⟨grad|g0⟩
        if iter == 0:
            cg = grad                      // 初始共轭方向 = 梯度
            gg_last = gg_now
        else:
            gg_inter = ⟨grad|g0_old⟩       // 跨迭代内积
            γ = (gg_now - gg_inter) / gg_last
            cg = γ·cg + grad               // 共轭方向更新
            cg -= (γ·cg_norm·sinθ)·φ_m    // 对 φ_m 正交化（θ 来自上轮）
            gg_last = gg_now
        g0_old = g0                        // 保存供下轮 gg_inter

        // 4. 线搜索
        cg_norm = √⟨cg|scg⟩
        a₀ = 2⟨φ_m|pphi⟩ / cg_norm
        b₀ = ⟨cg|pphi⟩ / cg_norm²
        θ = ½·arctan(a₀/(λ - b₀))        // 新的旋转角（供下轮使用）
        λ_new = min(e1, e2)               // 解析极小化 2D Rayleigh 商
        φ_m = φ_m·cosθ + (sinθ/cg_norm)·cg
        sφ, hφ 同步更新
    while |λ_new - λ_old| ≥ ethr[m] 且 iter < nmax

    psi[m] = φ_m, eigenvalue[m] = λ_new

// 检查特征值是否递增，若非则交换能带顺序（内联在循环中，无独立 reorder 函数）
```

几点说明：(1) `calc_grad` 中重新计算了 λ（预条件 Rayleigh 商 `⟨sφ|P·hφ⟩/⟨sφ|P·sφ⟩`），而非直接使用上一轮的 `⟨φ|H|φ⟩`——这是因为预条件改变了内积度量。(2) 共轭方向更新中的 `(γ·cg_norm·sinθ)` 项（源码中的 `norma`）使用了上一轮线搜索得到的 θ，首次迭代时 θ=0，该项消失。(3) 上文所谓 "Polak-Ribière 变体"，严格说是 FR（Fletcher-Reeves，`γ=gg_now/gg_last`）与 PR（Polak-Ribière，`γ=(gg_now-gg_inter)/gg_last`）之间的形式，代码实际采用了后者。

#### 3.1.2 关键子程序

| 子程序 | 行号 | 功能 |
|--------|------|------|
| `schmit_orth` | 476-565 | 改进 Gram-Schmidt，S-内积，MPI reduce Lagrange 系数 |
| `calc_grad` | 216-258 | 预条件梯度：`grad = P·hφ`, `λ = ⟨sφ|grad⟩/⟨sφ|P·sφ⟩`, `grad -= λ·P·sφ` |
| `orth_grad` | 260-308 | 梯度正交化：`scg = S·grad`, `lagrange = ψ†·scg`, `grad -= ψ·lagrange` |
| `calc_gamma_cg` | 310-390 | CG 方向更新：Polak-Ribière 公式 + 对 φ_m 正交化 |
| `update_psi` | 392-474 | 线搜索：解析求解 2D Rayleigh 商极小化 |

#### 3.1.3 外层重试逻辑

```
diag() 主入口:
    ntry = 0
    do:
        if ntry > 0: subspace_func(psi)   // 子空间对角化改进初猜
        diag_once()                         // 逐带 CG
        ntry++
    while test_exit_cond(ntry, notconv)
```

退出条件：`ntry > 5` 或 (`!scf` 且全部收敛) 或 (`scf` 且 `notconv ≤ 5`)。

#### 3.1.4 复杂度与特点

- **内存**：$O(N_{pw})$（仅单带临时向量）
- **每步计算**：$O(N_{pw})$（逐带，无法利用能带间并行）
- **无 GPU 内核**：全部计算通过 CPU kernel 完成
- **适用**：超大体系、内存受限场景

---

### 3.2 DiagoDavid — Block Davidson 方法

**文件**：`diago_david.h/cpp`（~1090 行）
**算法类型**：块迭代（所有带同时处理），子空间逐步展开

Davidson 方法的核心思想是：在每次迭代中，向子空间添加由残差向量生成的新的基函数，然后在不断扩大的子空间中重新对角化哈密顿量。子空间对角化调用 `lapack_heevx`（标准厄米对角化，非广义问题——缩减矩阵已隐式包含 S 的作用）。子空间维度（`nbase`）从 `nband` 逐步增加到 `nband * david_ndim`，其中 `david_ndim` 默认取 4。当子空间过大而仍未收敛时，通过 `refresh()` 将基组重置为当前特征向量估计并缩减维度。

#### 3.2.1 算法流程

```
输入：hpsi_func(HX), spsi_func(SX), psi[nband×dim], ethr_band[nband], prec[dim]
输出：eigenvalue[nband], 更新后的 psi

// === 初始化 ===
for m = 0 to nband-1:
    basis[m] = psi[m]
    spsi[m] = S·basis[m]
    SchmidtOrth(dim, nband, m, spsi)      // 对 basis[0..m-1] 正交化
    spsi[m] = S·basis[m]                  // 重新计算（正交化后 basis[m] 已变）
hpsi[0:nband] = H·basis[0:nband]
cal_elem(nband) → hcc                     // hcc = basis†·hpsi，MPI reduce
diag_zhegvx(hcc) → eigenvalue, vcc        // lapack_heevx 标准厄米对角化（非广义）

// === Davidson 迭代 ===
nbase = nband, dav_iter = 0
do:
    dav_iter++
    notconv = 统计 |eigenvalue[m] - eigenvalue_old[m]| ≥ ethr[m] 的能带数

    // 扩展子空间：对未收敛带添加预条件残差向量
    for 每条未收敛带 m:
        从 vcc 提取该带对应的特征向量系数 vc_ev（nbase 维列向量）
        basis_new = hpsi · vc_ev           // 矩阵-向量乘
        spsi_new  = spsi · vc_ev
        ψ_res = basis_new - λ_m·spsi_new   // 残差 = (H - λS)ψ
        basis[nbase] = T · ψ_res           // 逐元素预条件
        SchmidtOrth(新基向量对已有基正交)
        hpsi[nbase] = H·basis[nbase]
        spsi[nbase] = S·basis[nbase]

    cal_elem(nbase, nband) → 扩展后的 hcc
    diag_zhegvx(hcc) → eigenvalue, vcc

    // 收敛检查
    convflag[m] = |eigenvalue[m] - eigenvalue_old[m]| < ethr[m]

    if notconv == 0 或 dav_iter == david_maxiter:
        psi = basis · vcc                  // 更新波函数，退出
        break
    else if nbase + notconv > nbase_x:     // 子空间过大但尚未收敛
        refresh()                          // 基重置为当前特征向量估计
        nbase = nband                      // **继续迭代，不退出**
while true
```

注意：子空间过大时 `refresh()` 将前 nband 个基替换为当前特征向量估计，缩减 nbase 后**继续** Davidson 迭代而非退出。只有当全部收敛或达到最大迭代次数时才真正退出循环。

#### 3.2.2 关键子程序

| 子程序 | 行号 | 功能 |
|--------|------|------|
| `SchmidtOrth` | 829-955 | 分块 GEMM/GEMV 优化的 Schmidt 正交化 |
| `planSchmidtOrth` | 958-1019 | 正交化调度：将 M 次 GEMV 合并为分块 GEMM |
| `cal_grad` | 293-574 | 残差计算：`(H-λS)ψ` → 预条件 → 正交化 → H 作用 |
| `cal_elem` | 577-643 | 构建缩减哈密顿量：`hcc = basis†·hpsi`，MPI reduce |
| `diag_zhegvx` | 656-704 | rank 0 调用 LAPACK **heevx**（标准厄米对角化，非广义），broadcast 结果。函数名含 "gvx" 源自历史版本曾使用 zhegvx |
| `refresh` | 707-826 | 子空间重置：`basis = psi`, `hcc` 对角线 = 特征值 |

#### 3.2.3 Schmidt 正交化优化

`planSchmidtOrth` 通过分治策略将逐向量的 GEMV 操作合并为块级 GEMM：

```
nband=10 时的调度示例：
  m=5:  GEMM(5×5) 计算 lagrange[0..4, 5]    ← 5×5 块矩阵乘法
  m=7:  GEMM(2×2) + GEMV(2)                 ← 分块
  m=9:  GEMV(9)                             ← 纯向量
```

通过 `pre_matrix_mm_m`（GEMM 块大小）和 `pre_matrix_mv_m`（GEMV 步数）两个数组控制。

#### 3.2.4 复杂度与特点

- **内存**：$O(N_{pw} \cdot n_{band} \cdot d)$，其中 $d$ 为 `david_ndim`（子空间扩展倍数）
- **子空间对角化**：$O((n_{band} \cdot d)^3)$，在 rank 0 串行执行，**为主要瓶颈**
- **MPI 通信**：每轮 `cal_elem` 需 reduce $O(n_{base} \cdot n_{band})$ 矩阵元
- **无 GPU 内核**：核心循环均为 CPU
- **适用**：中等规模 PW 体系，收敛速度通常快于 CG

---

### 3.3 DiagoBPCG — 块预条件共轭梯度法

**文件**：`diago_bpcg.h/cpp`（~344 行）
**算法类型**：全块迭代（所有能带同时处理），固定子空间大小，无子空间展开

BPCG 可以看作 LOBPCG（Knyazev, 2001）的一个简化变体，核心思路是用 Cholesky 同步正交化替代逐带 Schmidt 正交化，从而获得更好的 GPU 并行度。同时 BPCG 是当前唯一使用残差范数（$\|H\psi - \varepsilon\psi\|$）作为收敛判据的求解器，收敛检测更为可靠。

#### 3.3.1 算法流程

```
输入：hpsi_func(HX), psi[nband×dim], ethr_band[nband], prec[dim]
输出：eigenvalue[nband], 更新后的 psi

// === 初始子空间对角化 ===
hpsi = H·psi
hsub = psi†·hpsi
heevd(hsub) → eigenvalue, vcc
psi = psi·vcc, hpsi = hpsi·vcc
grad_old = 0

// === 主迭代循环 ===
max_iter = (scf_iter > 1) ? nline : nline × 6
ntry = 0
do:
    ntry++

    // 1. 梯度计算（kernel）
    grad, err, beta = calc_grad_with_block(prec, psi, hpsi, grad_old)
        │─ 归一化：ψ ← ψ/‖ψ‖, Hψ ← Hψ/‖ψ‖
        │─ 残差：g₁ = Hψ - ε·ψ, ε = ⟨Hψ|ψ⟩
        │─ 预条件混合：grad = -g₁/prec + (β/β_old)·grad_old

    // 2. 正交投影
    hsub = psi†·grad
    grad = grad - psi·hsub                   // 投影到 psi 的正交补空间

    grad_old = grad
    hgrad = H·grad                           // 作用于搜索方向

    // 3. 线搜索（kernel）
    line_minimize(grad, hgrad, psi, hpsi)
        │─ 归一化 grad
        │─ ε₀ = ⟨Hψ|ψ⟩, ε₁ = ⟨g|Hψ⟩, ε₂ = ⟨g|Hg⟩
        │─ θ = ½|arctan(2ε₁/(ε₀-ε₂))|
        │─ ψ = ψ·cosθ + g·sinθ
        │─ Hψ = Hψ·cosθ + Hg·sinθ

    // 4. Cholesky 重正交化
    hsub = psi†·psi
    potrf('U', hsub) → L                     // Cholesky 分解
    trtri('U', L) → L⁻¹                      // 求逆
    psi = psi·L⁻¹, hpsi = hpsi·L⁻¹           // 同时正交化所有带

    // 5. 周期性子空间对角化（仅首个 SCF 步）
    if scf_iter == 1 且 ntry % nline == 0:
        重新做子空间对角化

while ntry < max_iter 且 test_error(err, ethr_band)

// === 退出：最终子空间对角化 ===
calc_hsub_with_block_exit(psi, hpsi, hsub, eigenvalue)
```

#### 3.3.2 关键子程序

| 子程序 | 行号 | 功能 |
|--------|------|------|
| `calc_hsub_with_block` | 218-241 | 初始子空间对角化 + 波函数旋转 |
| `calc_grad_with_block` | 136-156 | 残差 + 预条件 + 共轭方向混合（kernel 调用） |
| `orth_projection` | 164-177 | 子空间投影：`grad ← grad - ψ(ψ†·grad)` |
| `line_minimize` | 95-109 | 二维 Rayleigh 商极小化（kernel 调用） |
| `orth_cholesky` | 113-134 | Cholesky 分解同步正交化：`potrf → trtri → 旋转` |
| `test_error` | 69-92 | 收敛检查：MPI_Allreduce across BP_WORLD |

#### 3.3.3 与 Davidson 的核心差异

| 维度 | Davidson | BPCG |
|------|----------|------|
| 子空间 | 逐轮扩展（nbase 增长） | 固定大小（nband） |
| 正交化 | Schmidt（逐向量） | Cholesky（全块同步） |
| 对角化 | 每轮 LAPACK heevx | 仅初始+退出+周期性 |
| 内存 | $O(N_{pw} \cdot nb \cdot d)$ | $O(N_{pw} \cdot nb)$ |
| GPU | 无 | 完整 CUDA 内核 |

#### 3.3.4 复杂度与特点

- **内存**：$O(N_{pw} \cdot n_{band})$，固定大小无子空间扩展
- **每步计算**：$O(N_{pw} \cdot n_{band} + n_{band}^3)$，其中 $n_{band}^3$ 项来自 Cholesky 分解
- **GPU 支持**：完整的 CUDA 内核（共享内存归约、warp-level 优化），见第 5.2 节
- **并行矩阵操作**：BPCG 是唯一使用 `PGemmCN`（MPI 并行 GEMM）和 `PLinearTransform`（分布式线性变换）的迭代求解器，CG 和 Davidson 均只使用单进程 `gemm_op` 配合 MPI_Allreduce
- **适用**：中大规模 PW 体系，GPU 加速首选

---

### 3.4 Diago_DavSubspace — 增强 Davidson

**文件**：`diago_dav_subspace.h/cpp`

与 DiagoDavid 算法框架相同，核心差异在子空间对角化后端：

| `diag_subspace` | 后端 | 通信模式 |
|---|---|---|
| 0 | LAPACK hegvd（广义） | rank 0 串行 |
| 1 | ELPA | 2D block-cyclic MPI 并行 |
| 2 | ScaLAPACK p*xgvx | 2D block-cyclic MPI 并行 |

包含重叠矩阵 $S_{sub}$ 的构建，求解广义问题 $H_{sub} v = \lambda S_{sub} v$。

### 3.5 求解器对比总结

| 维度 | DiagoCG | DiagoDavid | DiagoBPCG | DavSubspace |
|------|---------|------------|-----------|-------------|
| 求解策略 | 逐带 | 块 + 子空间展开 | 全块 | 块 + 并行子空间 |
| 内存复杂度 | $O(N_{pw})$ | $O(N_{pw}\cdot nb\cdot d)$ | $O(N_{pw}\cdot nb)$ | $O(N_{pw}\cdot nb\cdot d)$ |
| 正交化 | Schmidt | Schmidt（分块优化） | Cholesky | Schmidt |
| GPU 支持 | 无 | 无 | 完整 | 部分（后端） |
| 收敛速度 | 慢（逐带） | 中 | 快 | 中-快 |
| 适用场景 | 超大体系/内存受限 | 中等 PW 体系 | GPU 加速中大规模 | 大规模 LCAO |

---

## 4. 正交化方法

### 4.1 Schmidt 正交化（CG / Davidson）

改进 Gram-Schmidt 的 S-内积形式：

```
ψ_m = ψ_m - Σ_{i<m} ⟨ψ_i|S|ψ_m⟩ ψ_i
ψ_m = ψ_m / ‖ψ_m‖_S
```

其中内积 $\langle \psi_i | S | \psi_m \rangle$ 通过 `gemv` 计算 Lagrange 系数，再通过 `axpy` 投影。正交性范数为 S-范数 $\|\psi\|_S = \sqrt{\langle \psi|S|\psi \rangle}$。

实现细节：
- **CG**（`schmit_orth`, 476-565）：逐带 GEMV + MPI reduce，复杂度 $O(m \cdot N_{pw})$
- **Davidson**（`SchmidtOrth`, 829-955）：分块 GEMM 优化 + `planSchmidtOrth` 调度，减少 GEMV 调用次数

**数值稳定性**：当向量接近线性相关时，经典 Gram-Schmidt（CGS）的正交性误差可达 $O(\varepsilon \cdot \kappa^2)$，其中 $\kappa$ 为向量组条件数。改进 Gram-Schmidt（MGS）将误差降至 $O(\varepsilon \cdot \kappa)$，代价是失去了 BLAS-3 级别的并行度 [Golub & Van Loan, Matrix Computations, §5.2]。CG 和 Davidson 均采用 MGS 变体，但在子空间扩展多轮后（Davidson 的 nbase 增长到 nband 的数倍），条件数可能恶化，需通过 `refresh()` 重置基组。

### 4.2 Cholesky 正交化（BPCG）

BPCG 采用的 Cholesky 正交化避免了逐带串行依赖：

```
M = ψ†ψ          // GEMM: n_band × n_band
M = L·L†         // potrf: Cholesky 分解（上三角）
L⁻¹ = trtri(M)   // 三角求逆（原地）
ψ ← ψ·L⁻¹        // 同时正交化所有带
```

优势：
- 单次 GEMM + 小矩阵分解（$n_{band} \times n_{band}$），GPU 友好
- 同步处理所有带，无串行依赖
- 数值上等价于 QR 分解（取 Q），正交性误差与 MGS 同阶 $O(\varepsilon \cdot \kappa)$ [Golub & Van Loan, §5.2]

约束：要求 $M$ 正定（波函数向量组线性无关），否则 `potrf` 因出现零或负对角元而失败。在实际 SCF 迭代中，由于波函数从上一轮收敛结果继承，$M$ 通常充分正定。

### 4.3 代码重复问题

| 位置 | 函数 | 调用者 | 实现特点 |
|------|------|--------|----------|
| `diago_cg.cpp:476` | `schmit_orth` | DiagoCG | 逐向量 GEMV + MPI_Allreduce Lagrange 系数 |
| `diago_david.cpp:829` | `SchmidtOrth` | DiagoDavid | 分块 GEMM + GEMV + MPI_Allreduce |
| `diago_david.cpp:958` | `planSchmidtOrth` | DiagoDavid | 调度器：根据 m 的值决定 GEMM vs GEMV |

两处正交化逻辑的核心相同（S-内积 Lagrange 系数 → MPI reduce → axpy 投影 → S-范数归一化），但以不同风格独立实现。CG 版本简单直接，Davidson 版本通过 `planSchmidtOrth` 的静态调度策略将多次小规模 GEMV 合并为连续 GEMM 块，在 MPI 场景下减少了通信启动次数。此外，两处都没有支持 Cholesky 或其他替代正交化方法。

**重构方向**：提取统一正交化模块，接口设计为 `orthogonalize(method, psi, spsi, ...)`，其中 `method` 支持 `Schmidt` / `Cholesky` / `QR` 等策略。在保持 Davidson 的调度优化前提下，使 CG 也能受益于分块 GEMM 加速，同时为 PPCG 等新求解器提供正交化能力。

---

## 5. 计算内核

### 5.1 hegvd_op — 广义特征值求解封装

**文件**：`kernels/hegvd_op.h/cpp`, `kernels/cuda/hegvd_op.cu`

统一封装 LAPACK 和 cuSOLVER 的 Hermitian 广义特征值求解：

| 操作 | CPU | GPU |
|------|-----|-----|
| 标准问题 $Ax = \lambda x$ | `lapack_heevx/heevd` | `cusolverDn*Xsyevd` |
| 广义问题 $Ax = \lambda Bx$ | `lapack_hegvx/hegvd` | `cusolverDn*Xsygvd` |

GPU 端使用 `cusolverDnHandle_t` 单例管理，遵循 bufferSize → cudaMalloc → solve → cudaFree 模式。

### 5.2 bpcg_kernel_op — BPCG 专用内核

**文件**：`kernels/bpcg_kernel_op.h/cpp`, `kernels/cuda/bpcg_kernel_op.cu`

| Kernel | CPU 实现 | GPU 实现 |
|--------|----------|----------|
| `line_minimize_with_block` | 逐带标量循环 | 每带 1 block，共享内存归约，warp-level 优化 |
| `calc_grad_with_block` | 逐带向量运算 | 同上模式 |
| `precondition_op` | Teter 预条件公式 | 逐元素运算 |
| `normalize_op` | dot + scale | 共享内存 dot 归约 |
| `apply_eigenvalues_op` | 标量乘法 | 逐元素运算 |
| `refresh_hcc_scc_vcc_op` | `#pragma omp parallel for` | — |

**GPU 设计模式**：

```
gridDim.x = n_band_l (每条带一个 block)
blockDim.x = 256 (每个 block 256 线程)
```

共享内存归约模式：
```
__shared__ Real data[256 * N];
// 线程级累加到 shared memory
__syncthreads();
// 树形归约 + warp-level 展开
for (int ii = 128; ii > 32; ii >>= 1) { ... }
// warp-level 归约：__shfl_down_sync
```

### 5.3 设备无关分发

所有 kernel 通过模板参数 `Device` 分发：

```cpp
line_minimize_with_block_op<T, Device>()(...)
// Device = DEVICE_CPU → 调用 bpcg_kernel_op.cpp 的 CPU 版本
// Device = DEVICE_GPU  → 调用 bpcg_kernel_op.cu 的 CUDA 版本
```

---

## 6. 并行策略

### 6.1 MPI 并行

**基组分布**：平面波基组按 MPI pool 分块，每条带的波函数数据分布在不同进程上。

**Reduction 模式**：

| 位置 | 被 reduce 的数据 | 通信量 |
|------|---|---|
| CG `schmit_orth` | Lagrange 系数 ($m+1$ 个复数) | 小 |
| CG `orth_grad` | Lagrange 系数 ($m$ 个复数) | 小 |
| Davidson `cal_elem` | hcc 矩阵元 ($n_{base} \times n_{band}$) | 中等 |
| BPCG `test_error` | 收敛标志（1 个 bool） | 极小 |

**Broadcast 模式**：Davidson `diag_zhegvx` 中 rank 0 广播特征值/特征向量到所有进程。

### 6.2 OpenMP 并行

**现状**：仅在 `kernels/bpcg_kernel_op.cpp` 的 `refresh_hcc_scc_vcc_op` 中使用：

```cpp
#ifdef _OPENMP
#pragma omp parallel for collapse(1) schedule(static)
#endif
```

该函数仅初始化缩减矩阵的对角元（$hcc_{ii} = \lambda_i$, $scc_{ii} = vcc_{ii} = 1$），并非计算热点。

**未利用的并行机会**：
- **CG 逐带循环**（`for m = 0 to nband`）：各能带的 CG 迭代完全独立、无数据依赖，仅最终需一次 barrier 同步检查特征值递增。适合 `#pragma omp parallel for`
- **Davidson 残差计算**：未收敛带的残差向量生成相互独立，计算量集中在 `cal_grad` 的 `hpsi_func` 调用（每个残差向量约 $O(N_{pw})$）
- **BPCG kernel CPU 版本**：`calc_grad_with_block` 和 `line_minimize_with_block` 中的逐带循环可线程并行

**为什么 BLAS 线程不足以替代**：MKL 等库虽在 `gemm_op`/`gemv_op` 内部提供多线程，但 CG/Davidson 的多数计算热点并非大矩阵乘法——它们是逐带的小规模向量运算（`axpy`、`dot`、向量除法），MKL 对这些 Level-1 BLAS 操作通常不启动多线程。在求解器层加入 OpenMP 可以覆盖 BLAS 无法并行的部分。

### 6.3 GPU 并行

**完整度**：仅 BPCG 有完整的 GPU 计算路径（kernels/cuda/ 下全部实现）。

**CPU 独有**：
- CG：全部计算在 CPU
- Davidson：全部计算在 CPU

**GPU 瓶颈**：Davidson 的子空间对角化在 rank 0 串行执行，无法利用 GPU。

### 6.4 并行效率瓶颈

1. **hcc reduction**：Davidson 每轮迭代需 reduce 整个缩减哈密顿量，通信量随子空间扩大而增长
2. **Schmidt 正交化同步**：逐带正交化需要 MPI reduce，串行化程度高
3. **rank 0 瓶颈**：Davidson 子空间对角化集中在 rank 0，其他进程空闲
4. **CG 逐带串行**：能带间无并行，无法利用多核

---

## 7. 测试框架

### 7.1 单元测试架构

**位置**：`source/source_hsolver/test/`

使用 Google Test 框架，每个求解器有独立的测试文件：

| 测试文件 | 测试内容 |
|----------|----------|
| `diago_cg_test.cpp` | CG 复数双精度 |
| `diago_cg_float_test.cpp` | CG 复数单精度 |
| `diago_david_test.cpp` | Davidson 复数双精度 |
| `diago_david_float_test.cpp` | Davidson 复数单精度 |
| `diago_bpcg_test.cpp` | BPCG 复数双精度 |
| `diago_lcao_test.cpp` | LCAO + cuSOLVER |

### 7.2 Mock Hamiltonian

**文件**：`test/diago_mock.h`

提供 `HPsi<T>` 类：
- 生成随机 Hermitian 矩阵（可配置稀疏度）
- 生成随机初始波函数
- 生成对角预条件器
- `OperatorMock<T>`：分布式矩阵-向量乘法 mock

### 7.3 正确性验证

- 求解器结果与 LAPACK 直接对角化参考解对比（`dsyevx`/`zheevx`），验证特征值在给定容差内一致
- 多进程结果一致性测试：MPI 并行求解器因归约顺序的不同，浮点舍入误差会导致不同进程数给出微调不同的结果——测试需设定合理的容差（通常 $10^{-8} \sim 10^{-6}$ 量级）来处理这种非确定性
- 参考数据：`GammaOnly-Si2-Solution.dat`, `KPoints-Si64-Solution.dat`
- 残差验证：$\|H\psi - \lambda\psi\|$ 应小于给定阈值，对 PW 基组通常要求 $< 10^{-6}$

### 7.4 测试覆盖的局限

当前单元测试主要覆盖单进程场景，缺少以下测试用例：
- 多 MPI 进程的不一致测试（进程数 = 1, 2, 4）
- 接近简并的特征值（间隔 $<10^{-3}$ Hartree）场景
- GPU 路径的正确性对比（GPU vs CPU 逐位一致性不现实，需放宽阈值）
- 极端条件数下的正交化稳定性测试

---

## 8. 优化方向

### 8.1 各求解器适用场景

以下为基于算法特征的建议（实际选择需结合具体体系通过 benchmark 验证）：

| 体系特征 | 推荐求解器 | 理由 |
|----------|-----------|------|
| 小体系（窄哈密顿量，内存充裕） | Davidson | 子空间展开收敛最快，$O(nb^3)$ 对角化可承受 |
| 中大规模 PW（GPU 可用） | BPCG + GPU | 块并行 + Cholesky 同步正交化 + CUDA 内核 |
| 超大体系 / 内存受限 | CG | $O(N_{pw})$ 内存，逐带处理无子空间开销 |
| 大规模 LCAO（$nb > 1000$） | DavSubspace + ELPA/ScaLAPACK | 并行子空间对角化，避免 rank 0 瓶颈 |

### 8.2 已知性能瓶颈

1. **子空间对角化**（Davidson）：rank 0 串行 `lapack_heevx`，复杂度 $O((nb \cdot d)^3)$。当 $nb \cdot d$ 超过 $\sim 5000$ 时成为显著瓶颈
2. **正交化的 MPI 同步**（CG/Davidson）：每次正交化需要 MPI_Allreduce Lagrange 系数，Davidson 的 `planSchmidtOrth` 调度通过合并通信缓解了部分开销，但仍有优化空间
3. **OpenMP 未充分利用**：除 `refresh_hcc_scc_vcc_op` 外，CG 逐带循环、Davidson/BPCG 能带级循环、残差/梯度计算等关键路径均未使用 OpenMP
4. **GPU 覆盖不完整**：仅 BPCG 有 GPU 路径，CG 和 Davidson 无法利用 GPU 加速

### 8.3 PPCG 引入动机

传统 Davidson 和 BPCG 的共同瓶颈在于子空间对角化：Davidson 的 `heevx` 随子空间维度立方增长，BPCG 虽仅做周期性子空间对角化，但 Cholesky 分解本质上也在求解一个 $n_{band} \times n_{band}$ 的矩阵问题。

PPCG（Vecharynski et al., 2015）的核心创新在于通过**投影步骤** $(I - XX^H)$ 将子空间解耦为 $k$ 个独立的三维问题：

- 将单个 $3k \times 3k$ 对角化问题分解为 $k$ 个互不依赖的 $3 \times 3$ 广义特征值问题
- 子空间计算量从 $O(k^3)$ 降至 $O(k)$
- 各能带完全独立，天然适合 OpenMP `parallel for` 或 CUDA 并行
- 额外引入 locking 机制和周期 Rayleigh-Ritz 步骤，加速收敛

### 8.4 优化路线图

| 阶段 | 内容 | 预期效果 |
|------|------|----------|
| **Phase 1** | 实现 PPCG 求解器 | 消除子空间对角化 $O(k^3)$ 瓶颈，实现能带级并行 |
| **Phase 2** | 正交化模块化重构 | 消除 CG/Davidson 间代码重复，统一数值稳定性处理 |
| **Phase 3** | OpenMP 多线程 | CG 逐带 + Davidson/BPCG 能带循环并行化，预计 2-4x 加速 |
| **Phase 4** | CUDA 异构加速 | 为 CG/Davidson 核心操作补充 GPU 路径 |
| **Phase 5** | 单元测试 + 性能评估 | 正确性验证与加速比量化，覆盖多 MPI 进程和边界场景 |

---

## 参考文献

1. Vecharynski E, Yang C, Pask J E. A projected preconditioned conjugate gradient algorithm for computing many extreme eigenpairs of a Hermitian matrix[J]. Journal of Computational Physics, 2015, 290: 73-89.
2. Knyazev A V. Toward the optimal preconditioned eigensolver: Locally optimal block preconditioned conjugate gradient method[J]. SIAM Journal on Scientific Computing, 2001, 23(2): 517-541.
3. Davidson E R. The iterative calculation of a few of the lowest eigenvalues and corresponding eigenvectors of large real-symmetric matrices[J]. Journal of Computational Physics, 1975, 17(1): 87-94.
4. Teter M P, Payne M C, Allan D C. Solution of Schrödinger's equation for large systems[J]. Physical Review B, 1989, 40(18): 12255.
5. Payne M C, Teter M P, Allan D C, et al. Iterative minimization techniques for ab initio total-energy calculations: molecular dynamics and conjugate gradients[J]. Reviews of Modern Physics, 1992, 64(4): 1045.
6. Golub G H, Van Loan C F. Matrix Computations (4th ed.)[M]. Johns Hopkins University Press, 2013.
7. Saad Y. Iterative Methods for Sparse Linear Systems (2nd ed.)[M]. SIAM, 2003.
8. ABACUS 源代码 (https://github.com/deepmodeling/abacus-develop)
