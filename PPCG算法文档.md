# PPCG 算法文档

按照原论文，分为一个基础版本和在此基础上的若干改进，可以先实现基础版本，再逐步实现改进版本和并行版本.

## 基础版本

1. 算法输入：厄密特矩阵 $A\in\mathbb{C}^{n\times n}$，一个预条件器 $T$ 是对 $A^{-1}$ 的近似，想求的最小特征值个数 $k$.

2. 算法初始化：生成 $X\in\mathbb{C}^{n\times k}$ 作为特征向量的初始近似，其中 $X$ 还满足正交性 ${X}^{H}X=I$.[1]

3. 算法迭代：在未收敛的情况下，不断迭代：
    1. 计算 $W=T(AX-X(X^HAX))$
    2. 计算 $W=(I-XX^H)W$
    3. 计算 $P=(I-XX^H)W$
    4. 对 $j\in\{1, \ldots ,k\}$，计算：
        1. $S=[x_j,w_j,p_j]$
        2. 通过求解 $3\times 3$ 的特征值问题，得到 $\alpha_j,\beta_j,\gamma_j$. [2]
        3. $p_j=\beta_jw_j+\gamma_jp_j$
        4. $\bar{x}_j=\alpha_jx_j+p_j$
    5. 对 $\bar{X}$ 进行正交化，得到新的估计值 $X$. [3]

### 算法细节
[1] 这里的正交性如何保证？先生成随机的，再用正交化算法？直接用前 $k$ 个标准正交基可以吗？
[2] 这里具体是怎么求解？
- $\alpha_j,\beta_j,\gamma_j=\arg\min\limits_{||\bar{x}_j||=1}\bar{x}_j^H A \bar{x}_j$
令 $c=(\alpha_j,\beta_j,\gamma_j)^T$，则 $\bar{x}_j=Sc$，根据 Lagrange 乘子法，考虑 $f(c,\lambda)=c^HS^HASc-\lambda c^HS^HSc$，则 $\dfrac{\mathrm{d} f}{\mathrm{d} c}=2(S^HASc-\lambda S^HSc)$. 相当于求解广义的特征值问题 $S^HASc=\lambda S^HSc$，由于 $S$ 的列数为 3，所以是一个 $3\times 3$ 的特征值问题。调用 LAPACK 的函数进行求解.

[3] 这里使用对 $\bar{X}$ 进行 QR 分解，分解得到的 $Q$ 作为新的 $X$.

## 改进版本
### 改进一：使用分块对角阵加速 3. iv. 步
具体地，设分块对角阵 $C_X=\operatorname{diag}\{C_{X_1}, \ldots ,C_{X_s}\}$，$C_W=\operatorname{diag}\{C_{W_1}, \ldots ,C_{W_s}\}$，$C_P=\operatorname{diag}\{C_{P_1}, \ldots ,C_{P_s}\}$，设第 $i$ 个块大小为 $k_i$，用同样的块大小划分 $X,W,P$，3. iv. 步骤改为：
- 对 $j\in\{1, \ldots ,s\}$，计算：
    a. 令 $S=[X_j,W_j,P_j]$，$C=\begin{pmatrix}C_{X_j}\\C_{W_j}\\C_{P_j}\end{pmatrix}$
    b. 求前 $k_i$ 个广义特征值 $S^HASC=\Lambda S^HSC$
    c. 令 $P_j=W_jC_{W_j}+P_jC_{P_j}$
    d. 令 $X_j=X_jC_{X_j}+P_j$

大体上转化为求解 $s$ 个 $3k_i\times 3k_i$ 的前 $k_i$ 个广义特征值问题。**最需要讨论的点：如何优化 $k_i$ 的选取？** 单就一轮而言，肯定是 $k_i=1$ 达到最好的效果，回到了基础版本的情况。但是精心选取的 $k_i$ 可以减少迭代次数，从而提高效率。

### 改进二：引入额外特征向量
具体地，如果 $k^{\text{th}}$ 特征值和 $(k+1)^{\text{th}}$ 特征值之间的间隔较小，算法收敛会比较慢，因此可以考虑求解 $k'=k+l$ 个特征值，但是只关注前 $k$ 个特征值的收敛情况。一般取 $\frac{l}{k}=1\%\sim 5\%$.

### 改进三：正交化的再考虑

在 $\bar{X}$ 的正交性较差时，直接使用基于 Cholesky 分解的 QR 算法即可：求单位上三角阵 $R$ 使得 $\bar{X}^H\bar{X}=R^HR$，再迭代 $\bar{X}\leftarrow \bar{X}R^{-1}$

如果 $\bar{X}$ 的正交性已经较好，可以考虑基于 Taylor 展开的正交化算法：令 $\bar{X}=X(X^HX)^{-0.5}$，其中 $X^HX=I+Y$，$Y$ 的范数较小，根据 Taylor 展开就有
$$
\bar{X}\leftarrow \bar{X}(I-\frac{Y}{2}+\frac{3Y^2}{8}-\frac{5Y^3}{16}+\cdots),Y=\bar{X}^H\bar{X}-I
$$

文章还发现，其实每次跑到 3.v. 时 $\bar{X}$ 的正交性已经比较好，因此可以采取周期性正交化的方法，每 $l$ 次才执行一次正交化算法，其余时候直接用 $\bar{X}$ 来代替 $X$.

**额外的改进方法：开发一套快速判断 $\bar{X}$ 正交性的方法，如果判断出来正交性还不错，就不做正交化了**

### 改进四：引入周期性 Rayleigh-Ritz 步骤
定期对整个矩阵做 RR 步骤，来加速收敛。

### 改进五：锁定已收敛的特征向量
当某个特征向量已经收敛时，可以将其锁定。同时在迭代空间中去掉这个特征向量对应的子空间（通过投影算子 $I-X_{\text{lock}}^HX_{\text{lock}}$）。

### 改进后的伪代码
```
输入：厄密特阵 A，要求解的特征值个数 k，预条件器 T
超参：分块方案 k_i，额外特征值个数 l，RR 方法周期 rr_period
初始化：W:=AX-X(X^HAX),X_{lock}={},J_{lock}={}
while not converged do:
    W:=TW\
    W:=(I-XX^H)W; W:=(I-X_{lock}X_{lock}^H)W
    P:=(I-XX^H)W; P:=(I-X_{lock}X_{lock}^H)P
    for j in {1,...,s} do:
        S:=[X_j,W_j,P_j],C=(C_X \\ C_W \\ C_P)
        求解前 k_i 个广义特征值问题 S^HASC=\Lambda S^HSC
        P_j:=W_jC_W+P_jC_P
        X_j:=X_jC_X+P_j
    if iter mod rr_period == 0 do: #周期性 RR 步骤
        S:=[X,X_{lock}]
        求解前 k 个广义特征值问题 S^HASC=\Lambda S^HSC
        X:=SC
        W:=AX-X\Lambda
        根据 W 的范数，判断哪些已经收敛了，更新 X,X_{lock},J_{lock},W,P
        更新分块方案 k_i
    else do:
        对 X 进行正交化*
        W:=AX-X(X^HAX)
最后再做一次 RR，得到最后的特征值和特征向量.
```
---
## 实现状态留档 (2026-05-16,feat/sq_ppcg)

对比例会：代码 `source/source_hsolver/diago_ppcg.cpp` vs 本文档算法描述。

### 基础版本 — 已完整实现 ✅

| 算法步骤 | 代码对应 | 状态 |
|----------|----------|------|
| 输入：A, T, k | 构造函数接收 `precondition`，`diag()` 接收 `hpsi_func`, `eigenvalue_in`, `ethr_band` | ✅ |
| 初始化：X 正交化 | `modified_gram_schmidt` → X^H X = I | ✅ |
| 初始 Rayleigh-Ritz | 第一轮 `rayleigh_ritz` | ✅ |
| 3.i. W = T(AX - X(X^H A X)) | `calc_preconditioned_residual`: w_i = -T^{-1}(H - λ_i)|x_i> | ✅ |
| 3.ii. W = (I - XX^H)W | `project_to_orthogonal_complement(psi_in, w)` | ✅ |
| 3.iii. P = (I - XX^H)P | `project_to_orthogonal_complement(psi_in, p)` | ✅ |
| 3.iv.1 S = [x_j, w_j, p_j] | `basis_vecs[3] = {xi, wi, pi}` | ✅ |
| 3.iv.2 求解 3×3 特征值问题 | `solve_small_problem` → `lapack_hegvd` 求解 S^H A S c = λ S^H S c | ✅ |
| 3.iv.3 p_j = β_j·w_j + γ_j·p_j | `axpy_vector(pnext, wi, cw); axpy_vector(pnext, pi, cp)` | ✅ |
| 3.iv.4 x̄_j = α_j·x_j + p_j | `axpy_vector(xnew, basis_vecs[j], c)` for all j | ✅ |
| 3.v. 正交化 X̄ → X | `modified_gram_schmidt`（每轮迭代执行 MGS） | ✅ |
| 退出条件 | `test_error`: ||(H-λ)|x_i>|| < ethr_band[i]，跨进程 Allreduce | ✅ |
| 最终 Rayleigh-Ritz | `rayleigh_ritz` 在循环结束后调用 | ✅ |

**与文档差异说明**：
- 文档 [1] 提出了 X 初始正交性的问题。代码通过第一轮 MGS + Rayleigh-Ritz 解决，X 从外部传入不保证正交性。
- 文档 [3] 建议 QR 分解实现正交化。代码使用 Modified Gram-Schmidt（数学等价，数值精度稍低但更快）。后续可考虑 Cholesky QR。

### 改进一：分块对角阵加速 — 未实现 ❌

当前 k_i 固定为 1（逐带求解 3×3），未实现分块版本。

实现要点：
- 引入分块方案 k_i（用户可配或自适应）
- 将 S = [X_j, W_j, P_j] 扩展为 3k_i × 3k_i 的广义特征值问题
- 求前 k_i 个特征值/特征向量
- P_j = W_j·C_W + P_j·C_P，X_j = X_j·C_X + P_j

### 改进二：引入额外特征向量 — 未实现 ❌

当前 n_band_l = k（恰好求解 k 个特征值），无额外缓冲。

实现要点：
- 求解 k' = k + l 个特征值（l ≈ 1%~5% k）
- 收敛判定仅检查前 k 个
- 改动涉及 init_iter 的 n_band_l 参数和收敛判定逻辑

### 改进三：正交化的再考虑 — 未实现 ❌

当前每轮固定执行 MGS，无周期性跳过、无 Cholesky QR、无 Taylor 展开快速正交化。

实现要点：
- **Cholesky QR**：求 R 使得 X̄^H X̄ = R^H R，然后 X̄ ← X̄ R^{-1}（在正交性较差时使用）
- **Taylor 展开**：X̄ ← X̄(I - Y/2 + 3Y^2/8 - ...)，其中 Y = X̄^H X̄ - I（正交性较好时快速逼近）
- **周期性正交化**：每 l 轮才执行一次正交化（论文发现 X̄ 的正交性通常保持得不错）
- **快速判断正交性**：检测 ||X̄^H X̄ - I|| 是否超过阈值

### 改进四：周期性 Rayleigh-Ritz — 已实现 ✅

`diag()` 主循环中每 4 轮调用一次 `rayleigh_ritz`（`diago_ppcg.cpp:384-387`），最后再做一次。

**已知局限**：Rayleigh-Ritz 旋转 psi 和 hpsi 后，p/hp 向量未同步旋转。下一轮迭代中 p 被投影到新 psi 上，但不影响最终正确性（仅略微影响收敛速度）。

### 改进五：锁定已收敛的特征向量 — 未实现 ❌

当前无锁定机制，所有波段始终参与迭代。

实现要点：
- 跟踪哪些波段已收敛（err[ib] < ethr_band[ib] 持续若干轮）
- 将已收敛向量移到 X_lock
- 迭代中通过 I - X_lock·X_lock^H 投影移除已收敛子空间
- 需要更新 init_iter 和主循环逻辑

### 其他实现备注

- **GPU**：非 CPU 设备直接回退到 BPCG（`diago_ppcg.cpp:349-354`），无原生 GPU PPCG 实现。
- **MPI**：`inner_product` 和 `calc_preconditioned_residual` 中使用 `Parallel_Reduce::reduce_pool` 跨进程求和，`test_error` 中使用 `MPI_Allreduce` 同步收敛状态。BP_WORLD 通信器由外部主程序初始化。
- **预条件器**：由 `DiagoPPCG` 构造函数接收外部预条件器指针（不拥有内存），当前所有测试使用 HPsi 生成的随机预条件器（值 ∈ [1, 2)）。
- **修复记录 (2026-05-16)**：`inner_product` 中 `reduce_pool(result)` 改为 `reduce_pool(&result, 1)`，因 `std::complex<float>` 的单值引用重载缺失导致链接失败。

### 改进优先级建议

| 优先级 | 改进项 | 理由 |
|--------|--------|------|
| P0 | 分块对角阵（改进一） | 对并行效率影响最大，可将 k 个串行 3×3 特征值问题合并为 s 个并行的 3k_i×3k_i 问题 |
| P1 | 锁定已收敛特征向量（改进五） | 减少无效计算，迭代后期加速明显 |
| P2 | 正交化优化（改进三） | 减少 MGS 开销，对大规模问题有意义 |
| P3 | 额外特征向量（改进二） | 改善难收敛问题的鲁棒性 |

---

## 实现状态留档 (2026-05-20, feat/sq_ppcg_v2)

在 `feat/sq_ppcg_v2` 分支上实现了此前未完成的四项改进。

### 改进一：分块对角阵加速 — 已实现 ✅

- `set_block_sizes(const std::vector<int>&)` 设置分块方案
- `update_vectors_blocked()` 实现块求解（`diago_ppcg.cpp:415-560`）
- 每块构建 3k_i×3k_i 子空间，取前 k_i 个广义特征向量
- 向后兼容：block_sizes 为空时使用逐带求解（k_i=1）

### 改进二：引入额外特征向量 — 已实现 ✅

- `set_n_extra(int n)` 设置额外向量数（默认 0）
- `n_work = n_band_l + n_extra` 控制内循环维度
- 收敛判定仅检查前 n_band_l 个，特征值输出仅前 n_band_l 个
- **注意**：n_extra > 0 时调用者需提供 n_work × n_basis 的 psi 缓冲区

### 改进三：正交化的再考虑 — 已实现 ✅ (a + c)

- **Cholesky QR**：`orth_cholesky()` 方法（`diago_ppcg.cpp:155-182`），通过 Cholesky 分解 + 三角求逆实现 QR 正交化，替代 MGS
- **周期性正交化**：每 4 轮强制执行正交化，其余轮次通过 `check_orthonormality()` 判断（`||X^H X - I||_F < 1e-6`），正交性良好时跳过
- Taylor 展开快速正交化（3b）未实现

### 改进四：周期性 Rayleigh-Ritz — 已实现 ✅（保持不变）

每 4 轮执行一次，与正交化同周期。

### 改进五：锁定已收敛特征向量 — 已实现 ✅

- `is_locked[]` 追踪锁定状态，`converge_count[]` 追踪连续收敛轮数
- 连续 2 轮满足 `err[ib] <= ethr_band[ib]` 后锁定
- 锁定波段在残差计算、子空间更新、正交投影中跳过
- RR 包含所有波段（含 locked）保持全局正交性

### 改进状态总览

| 改进 | 状态 | 关键方法/成员 |
|------|------|---------------|
| 改进一（分块对角阵） | ✅ | `set_block_sizes()`, `update_vectors_blocked()` |
| 改进二（额外特征向量） | ✅ | `set_n_extra()`, `n_work` |
| 改进三 a（Cholesky QR） | ✅ | `orth_cholesky()` |
| 改进三 b（Taylor 展开） | ❌ | — |
| 改进三 c（周期性正交化） | ✅ | `check_orthonormality()` |
| 改进四（周期性 RR） | ✅ | `diag()` 主循环 |
| 改进五（锁定） | ✅ | `is_locked`, `converge_count` |

### 其他变更

- **benchmark 支持**：新增 `MODULE_HSOLVER_ppcg_bench` 目标、`bench_ppcg.sh`、`compare_branches.sh`
- **文档**：新增 `PPCG优化实现报告.md`，详细记录每项改进的实现细节和使用方式