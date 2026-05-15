# PPCG 特征值求解算法阶段性文档

## 一、任务背景

本阶段选择的问题是实现 PPCG（Projected Preconditioned Conjugate Gradient）方法，用于优化 ABACUS 中特征值问题的迭代求解过程。特征值求解是电子结构计算中的核心步骤，尤其在平面波基组下，Hamiltonian 与波函数的乘法、残差计算和正交化会占用大量计算时间。因此，在已有 CG、BPCG 和 Davidson 方法的基础上理解原算法，再设计 PPCG 方法，是后续实现的前提。

目前我主要阅读了 `source_hsolver` 目录下与迭代对角化相关的代码，包括：

- `hsolver_pw.cpp`
- `diago_cg.h / diago_cg.cpp`
- `diago_bpcg.h / diago_bpcg.cpp`
- `diago_david.h / diago_david.cpp`
- `diago_iter_assist.h / diago_iter_assist.cpp`
- `kernels/bpcg_kernel_op.cpp`

其中，`diago_bpcg.cpp` 与本题最相关，因为它已经实现了 block 形式的预条件共轭梯度方法，可以作为 PPCG 的主要参考。

## 二、现有代码结构理解

在平面波基组下，特征值求解的入口主要在 `hsolver_pw.cpp` 中。程序会根据输入参数选择不同的对角化方法，例如：

```cpp
cg
bpcg
dav
dav_subspace
```

这些方法共享两个重要操作：

```text
hpsi_func : 计算 H * psi
spsi_func : 计算 S * psi
```

其中 `hpsi_func` 是最核心的计算步骤，因为它对应 Hamiltonian 与波函数的乘法，也是迭代法中最耗时的部分。预条件器由 `HSolverPW::update_precondition` 生成，主要和动能项 `g2kin` 有关。对于 CG 和 BPCG 方法，预条件器的形式大致为：

```text
M = 1 + g2kin + sqrt(1 + (g2kin - 1)^2)
```

后续求解过程中会通过除以这个对角预条件器来改善收敛速度。

## 三、CG 方法原理

`DiagoCG` 是当前代码中的逐能带预条件共轭梯度方法。它一次只处理一条 band，因此逻辑比较清晰，但并行性和矩阵块操作效率有限。

它的基本流程可以概括为：

1. 对初始波函数做子空间对角化，得到较好的初始猜测。
2. 对每一条 band 单独进行迭代。
3. 计算当前波函数的 `H psi` 和 `S psi`。
4. 根据残差构造预条件梯度。
5. 将梯度与已经求出的低能态正交。
6. 更新共轭方向。
7. 在当前波函数和共轭方向张成的二维空间内做线搜索。
8. 判断本征值变化是否小于阈值。

从数学上看，CG 方法求解的是：

```text
H x = lambda S x
```

残差可以理解为：

```text
r = Hx - lambda Sx
```

预条件的作用是近似求解：

```text
M^{-1} r
```

这样可以让搜索方向更接近真正的误差方向，从而加快收敛。

CG 方法的优点是内存占用较低，算法比较稳定；缺点是逐 band 处理，无法充分利用 block BLAS 和多能带之间的整体信息。

## 四、BPCG 方法原理

`DiagoBPCG` 可以看作 CG 方法的 block 版本。它不再逐条 band 单独处理，而是把多个 band 组成一个波函数块一起迭代。

在代码中，BPCG 主要维护以下数据：

```text
psi       当前波函数
hpsi      H * psi
grad      当前梯度或搜索方向
grad_old  上一步搜索方向
hgrad     H * grad
hsub      子空间 Hamiltonian 小矩阵
eigen     当前本征值
err_st    每条 band 的误差
```

它的主要流程是：

1. 首先计算 `hpsi = H psi`。
2. 构造小矩阵：

```text
hsub = psi^H H psi
```

3. 对 `hsub` 做一次小规模对角化，并旋转波函数，改善初始波函数。
4. 计算每条 band 的残差：

```text
r_i = H psi_i - epsilon_i psi_i
```

5. 使用预条件器得到梯度方向：

```text
grad_i = - r_i / M
```

6. 加入上一轮方向，形成类似共轭梯度的更新：

```text
grad_i = - r_i / M + beta_i grad_old_i
```

7. 将 `grad` 对当前 `psi` 做正交投影。
8. 计算 `hgrad = H grad`。
9. 在 `psi_i` 和 `grad_i` 张成的二维空间内做线搜索。
10. 对整个 `psi` block 重新正交化。
11. 重复迭代直到误差满足阈值。

相比 `DiagoCG`，BPCG 的主要优势是 block 化，可以一次处理多条 band，更适合并行计算和矩阵乘法优化。

不过当前 BPCG 仍然存在一个限制：虽然数据结构是 block 的，但每条 band 的更新仍然主要是在二维空间 `span{psi_i, grad_i}` 内完成的，还没有真正构造更大的投影子空间。

## 五、Davidson 方法的参考价值

`DiagoDavid` 实现的是 block-Davidson 方法。它和 PPCG 的关系不在于公式完全相同，而在于它展示了如何维护和更新一个投影子空间。

Davidson 的基本思想是：

1. 从一组初始向量构造子空间。
2. 在子空间中求解小规模特征值问题。
3. 根据未收敛的本征对计算残差。
4. 对残差做预条件。
5. 将新的方向加入子空间。
6. 当子空间过大时重启。

这和 PPCG 的思想比较接近。PPCG 也需要构造一个投影子空间，只是它通常不会让子空间一直增长，而是在每次迭代中使用：

```text
当前波函数 X
预条件残差 W
上一轮搜索方向 P
```

组成一个固定大小的子空间：

```text
span{X, W, P}
```

然后在这个子空间里重新求解小规模特征值问题。

## 六、PPCG 算法设计

根据对 CG、BPCG 和 Davidson 的理解，PPCG 可以设计为当前 BPCG 方法的进一步改进。它的核心区别是：不再只对每条 band 做二维线搜索，而是在由 `X`、`W`、`P` 构成的投影子空间中进行 Rayleigh-Ritz 对角化。

设当前波函数块为：

```text
X = [x_1, x_2, ..., x_n]
```

对应的本征值为：

```text
Lambda = diag(lambda_1, lambda_2, ..., lambda_n)
```

首先计算残差：

```text
R = H X - S X Lambda
```

然后对残差做预条件：

```text
W = - M^{-1} R
```

其中 `M` 可以先复用当前代码中的对角预条件器。

如果已有上一轮搜索方向 `P`，则构造投影子空间：

```text
K = [X, W, P]
```

第一轮没有 `P` 时，可以使用：

```text
K = [X, W]
```

接下来在该子空间内构造小矩阵：

```text
H_k = K^H H K
S_k = K^H S K
```

并求解小规模广义特征值问题：

```text
H_k C = S_k C Lambda
```

求得系数矩阵 `C` 后，用它更新波函数：

```text
X_new = K C
```

同时更新搜索方向 `P`，用于下一轮迭代。

因此，PPCG 每次迭代不是只在单条 band 的二维空间里寻找更优方向，而是在所有 band 共同构成的投影空间中统一优化。这也是它相比 BPCG 更有潜力的地方。

## 七、与现有 BPCG 的主要区别

当前 BPCG 的更新方式可以简化理解为：

```text
psi_i 在 span{psi_i, grad_i} 中更新
```

而 PPCG 的更新方式是：

```text
X 在 span{X, W, P} 中更新
```

也就是说，PPCG 的搜索空间更大，并且保留了上一轮方向的信息。这样做的好处是：

1. 可以更充分利用 block 中不同 band 之间的信息。
2. 对近简并本征值问题可能更稳定。
3. Rayleigh-Ritz 投影更新通常比逐 band 线搜索更系统。
4. 仍然可以保留预条件共轭梯度方法的较低内存开销。

## 八、后续实现计划

我计划分阶段实现 PPCG。

第一阶段，先完成标准特征值问题：

```text
H X = X Lambda
```

这个版本可以主要参考 `DiagoBPCG`，先不完整处理广义重叠矩阵 `S`，重点实现 `span{X, W, P}` 子空间投影。

需要完成的工作包括：

1. 新增 `diago_ppcg.h` 和 `diago_ppcg.cpp`。
2. 复用 `hsolver_pw.cpp` 中已有的 `hpsi_func`。
3. 复用当前的预条件器。
4. 实现残差计算、预条件残差和搜索方向更新。
5. 构造 `K = [X, W, P]`。
6. 在小空间中对角化。
7. 在 `hsolver_pw.cpp` 中加入 `"ppcg"` 方法选项。
8. 增加单元测试，与 LAPACK 或现有 `cg/bpcg/dav` 结果比较。

第二阶段，再扩展到广义特征值问题：

```text
H X = S X Lambda
```

这一阶段需要加入 `spsi_func`，并在小空间内同时构造 `H_k` 和 `S_k`。

第三阶段，进行性能优化，包括：

1. 减少临时数组复制。
2. 优化 block 矩阵乘法。
3. 支持 MPI 并行下的测试。
4. 比较 PPCG 与 CG、BPCG、Davidson 的迭代步数和总耗时。

## 九、测试思路

测试可以参考当前已有的 `diago_bpcg_test.cpp`。基本方法是构造一个 Hermitian 矩阵，用 LAPACK 求出参考本征值，再用 PPCG 求解前若干个本征值，比较误差。

计划测试内容包括：

1. 小规模矩阵，验证算法正确性。
2. 中等规模随机 Hermitian 矩阵，测试收敛性。
3. 稀疏矩阵，模拟实际 Hamiltonian 的特点。
4. 与 `cg`、`bpcg`、`dav` 的结果对比。
5. 统计迭代步数和运行时间。

如果 PPCG 的结果与 LAPACK 或已有求解器在给定误差范围内一致，就可以说明算法基本正确。

## 十、阶段性总结

通过阅读现有代码，我认为 PPCG 最适合在 `DiagoBPCG` 的基础上实现。当前 BPCG 已经具备 block 波函数、预条件残差、正交化和并行矩阵操作等基础，但它的核心更新仍然偏向逐 band 的二维线搜索。

PPCG 的主要改进是引入 `span{X, W, P}` 投影子空间，并在该子空间中进行 Rayleigh-Ritz 对角化。这样可以更充分地利用 block 方法的优势，也更符合本题“Projected Preconditioned Conjugate Gradient”的算法思想。

下一步工作是根据本文档中的设计，先实现一个标准问题版本的 `DiagoPPCG`，并通过已有测试框架验证其正确性。