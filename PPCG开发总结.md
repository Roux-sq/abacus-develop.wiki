# PPCG 特征值求解器开发总结报告

## 一、算法概述

### 1.1 问题背景

在平面波 DFT 计算中，每个 SCF 迭代步需要求解大规模 Hermitian 矩阵的部分特征对。传统方法（CG、Davidson）在能带数较多时收敛缓慢。PPCG（Projected Preconditioned Conjugate Gradient）通过在一个固定大小的投影子空间中进行共轭梯度迭代，结合 Rayleigh-Ritz 加速和 band-locking 机制，在保证精度的前提下提升收敛效率。

### 1.2 算法流程

PPCG 的核心思想是将特征值问题投影到由当前波函数 $\Psi$、预条件残差 $W = -K^{-1}R$ 和搜索方向 $P$ 张成的子空间 $\text{span}\{\Psi, W, P\}$ 中求解。

```
Algorithm: PPCG (per SCF iteration)
=====================================
Input:  H (Hamiltonian), Ψ₀ (initial guess, n_band columns),
        ethr (convergence threshold)
Output: eigenvalues, eigenvectors

1.  Initialization
    ├─ HΨ = H|Ψ₀>                                  // apply Hamiltonian
    ├─ Ψ, HΨ ← modified_gram_schmidt(Ψ, HΨ)         // orthonormalize
    └─ rayleigh_ritz(Ψ, HΨ)                         // initial diagonalization

2.  Initial Locking
    └─ for each band i: lock if |residual_i| ≤ √ethr

3.  Main Iteration Loop
    while not converged:
        ├─ 3.1 Compute Residuals (unlocked only)
        │     R = HΨ - Ψ·diag(eigenvalues)
        │
        ├─ 3.2 Precondition
        │     W = -K⁻¹ · R
        │
        ├─ 3.3 Project to Orthogonal Complement
        │     W ← W - Ψ(Ψ^H W)                      // ensure W ⟂ span(Ψ)
        │     P ← P - Ψ(Ψ^H P)
        │
        ├─ 3.4 H|W>, H|P> (unlocked columns only)
        │
        ├─ 3.5 Per-band Subspace Update (or blocked variant)
        │     For each unlocked band i:
        │       Form 2×2 or 3×3 generalized eigenproblem
        │       in span{ψ_i, w_i, p_i}
        │       Update ψ_i, Hψ_i from eigenvector coefficients
        │
        ├─ 3.6 Orthonormalize (Cholesky-based)
        │     Only orthonormalize unlocked columns;
        │     locked columns are first projected out
        │
        ├─ 3.7 Periodic Rayleigh-Ritz (every 20 iters)
        │     Diagonalize Ψ^H H Ψ in full n_work subspace
        │     Update eigenvalues and eigenvectors
        │     Recompute residual and trace convergence criteria
        │
        ├─ 3.8 Convergence Check
        │     ├─ per-band: |residual_i| ≤ ethr_i
        │     └─ trace:    |trG_{new} - trG_{old}| ≤ ethr·√nact
        │
        └─ 3.9 Lock Converged Bands
              Lock band i if |residual_i| ≤ √ethr
```

### 1.3 关键设计决策

**额外能带（Extra Bands）**：在实际物理能带之外增加 5-10% 的缓冲能带。这些额外能带作为"收敛缓冲区"，防止 Rayleigh-Ritz 步骤中物理能带与高能量杂散方向混合导致收敛停滞。额外能带使用随机向量初始化，在后续 SCF 步中复用前一步的收敛结果。

**Band-Locking**：一旦某条能带满足 $\text{residual} \leq \sqrt{\text{ethr}}$，即标记为"已锁定"。后续迭代中，locked bands 不再参与残差计算、预处理和子空间更新，仅在正交化时作为投影目标。这大幅降低了后期迭代的计算量。

**分块对角加速**：将 per-band 的 2×2/3×3 小特征值问题替换为更大的块对角广义特征问题。例如 block_size=10 时，每 10 条能带组成一个子块，其对应的 $\{\psi_i, w_i, p_i\}$ 合并为一个最多 30 维的子空间。块操作更好地利用了 BLAS3 的矩阵乘法效率。

**MPI 分布**：locked bands 的数据仅存储在 root 进程；unlocked bands 以轮询方式分布到各 MPI rank。每次迭代后通过 `MPI_Allreduce` 收集结果。

---

## 二、性能评估

我们在单线程下对随机 Hermitian 矩阵进行测试，矩阵大小为 npw=500-2500，能带数 nband=50-100。以下为部分测试结果：

| npw | nband | PPCG | BPCG |
|:---:|:---:|:---:|:---:|
| 500 | 50 | 61 ms | 103 ms |
| 1000 | 100 | 496 ms | 716 ms |
| 1500 | 100 | 910 ms | 1441 ms |
| 2000 | 100 | 1707 ms | 2462 ms |
| 2500 | 100 | 2522 ms | 3366 ms |
<img width="900" height="400" alt="Code_Generated_Image (1)" src="https://github.com/user-attachments/assets/0e258ec1-5604-4771-bcd1-733efd2a0248" />

<img width="650" height="400" alt="Code_Generated_Image" src="https://github.com/user-attachments/assets/5e10309a-7907-4917-8a8c-3d38900e26c0" />

**PPCG在所有测试规模下均显著优于BPCG**，平均加速比约 **1.5×**。PPCG 在精度比 BPCG 高一个数量级的同时，效率领先于 BPCG。

从趋势来看，随着矩阵规模从 500 增长到 2500，PPCG 的耗时从 BPCG 的 59% 增长到 75%，加速比有缓慢下降的趋势。这可能是因为大矩阵下 Hamiltonian 作用（H|W> 和 H|P>）的开销占比上升，而这是两种方法的共同瓶颈。

---

## 三、尚存问题

### 3.1 性能仅与 Davidson 相当

在随机矩阵测试中，PPCG 的单步收敛速度并不显著优于 Davidson。两者的迭代次数在同一数量级在，当前实现在计算效率上并未拉开差距。可能的原因包括：

- 每次迭代需要额外计算 H|W> 和 H|P>，增加了 Hamiltonian 作用次数
- 正交化步骤（Cholesky + 投影）的开销较大
- 分块对角加速的 BLAS3 优势在中等矩阵规模下不够明显

### 3.2 真实物理算例的收敛困难

在真实物理体系（4GaAs 体系等）的测试中，PPCG 在后续 SCF 迭代中可能出现收敛停滞甚至发散。具体表现为：

- **前几轮 SCF 正常收敛**：初始波函数离真实解较远，PPCG 的全局优化能力发挥作用
- **后续 SCF 轮次收敛困难**：当波函数接近自洽解时，残差振荡不降，矩阵迹波动非常大，无法满足收敛判据
- **可能原因**：物理体系的 Hamiltonian 具有更复杂的谱结构（近简并特征值、带隙特征），固定小维度的投影子空间可能无法有效捕获所有相关方向；也可能是代码实现中对高精度的情形处理存在 bug，截至大作业 ddl 前未能很好解决

---

## 四、使用 AI 的开发体验

### 4.1 工具与限制

本部分代码全程使用 Claude Code+DeepSeek API（deepseek-v4-pro）辅助编程。首先需要说明一个关键限制：**DeepSeek API 不支持多模态 PDF 读取**。这意味着不能直接将 PPCG 论文（.pdf）上传给 AI 要求它理解算法。我必须自己先通读论文，手写一份伪代码和算法流程图，再将这些文本材料提供给 AI 作为实现参考。这一步耗费了大量时间，但也迫使我对算法有了更深入的理解。

### 4.2 语言模糊性与实现精确性的矛盾

这是整个开发过程中反复遇到的核心矛盾。用自然语言描述"PPCG 应该怎么做"和用 C++ 精确实现之间，存在巨大的鸿沟。以下是几个典型的例子：

**锁定的能带还参与哪些步骤？** 我告诉 AI "锁定的能带不再更新"，但 AI 在多次实现中出现了以下偏差：
- 在正交化时仍然对 locked bands 做 Cholesky 旋转（会导致已收敛的特征对缓慢漂移）
- 在子空间残差计算时仍然包含 locked bands（浪费计算量）
- 在 Rayleigh-Ritz 后对 locked bands 重新赋值（引入误差）

**额外能带还参与哪些步骤？** 类似的问题。额外能带应该在 Rayleigh-Ritz 后随物理能带一起被旋转，但在 per-band 更新时不应被独立更新。AI 多次混淆了"额外能带是缓冲"和"额外能带也需要迭代"的边界。

每次纠正都需要我阅读代码、发现问题、用更精确的语言重新描述——但更精确的描述往往又引入新的理解偏差。

### 4.3 Debug 过程中的反复循环

当代码能编译但测试不通过时，AI 的 debug 策略存在明显的模式：

1. **猜测参数问题** → 调整 RR 周期（10→20→15→20）
2. **猜测判据问题** → 调整正交化阈值、收敛容差
3. **猜测初始化问题** → 尝试不同的随机种子和初始向量构造方式

这些调整都是"盲调"——AI 不知道哪个方向是正确的，只是枚举可能性。每次调整需要重新编译、运行测试、分析结果，而 AI 无法直接运行代码验证自己的猜想。**这个循环必须由人来打断和纠正方向**。

### 4.4 真正的突破来自人的判断

在经历了多轮参数调整无果后，我决定从另一个角度入手：参考开源软件 **Quantum ESPRESSO** 的实现，让 AI 对比 QE 的 PPCG 实现和我的代码实现，我发现了几个关键设计：

- **子空间维度策略**：首次迭代使用 2D 子空间（仅 W），之后扩展为 3D（W + P），而非始终使用 3D。这避免了初始迭代中搜索方向 P 尚未充分形成的浪费。
- **锁定容差**：使用 $\sqrt{\text{ethr}}$ 而非 $\text{ethr}$ 作为锁定判据，在"过早锁定导致精度不足"和"锁定太晚浪费计算"之间取得了更好的平衡。
- **Trace 收敛判据**：引入 $\text{trtol} = \text{ethr} \times \sqrt{n_{\text{act}}}$ 作为全局收敛辅助判据，防止 per-band 判据全部满足但因正交化误差导致整体未收敛的情况。

这些改进一定程度上缓解了真实算例的收敛困难。但是奇怪的是，最新版本的 QE 软件移除了对 PPCG 算法的支持，这或许也暗示了 PPCG 算法在真实算例中的一定局限性。

总的来说，AI 在本次开发中是一个**高效的代码翻译器和模板生成器**，但在算法理解和调试方向判断上无法替代人的思考。人机协作的有效模式是：人负责架构设计、算法理解和 debug 方向判断；AI 负责将明确的规格说明转化为代码、处理机械性的并行化和代码规范工作。
