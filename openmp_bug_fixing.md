# `feat/openmp_v2` 分支修复清单

分支 `feat/openmp_v2`（基于 `feat/openmp_opt`），修复 OpenMP 并行化代码中的正确性与性能问题。

## 1. `std::vector<bool>` 数据竞争

**问题**：`diago_david.cpp:135` 和 `diago_dav_subspace.cpp:124` 用 `std::vector<bool>` 作收敛标记，同时使用了 OpenMP 并行写入。由于在 C++ 的实现中，`std::vector<bool>` 的每个元素只占用一个比特，但线程以字节为单位写入，可能触发数据竞争，导致收敛标记被错误覆盖。

**修法**：将 `std::vector<bool>` 修改为 `std::vector<char>`，牺牲部分空间来换取线程安全。

**文件**：`diago_david.cpp`、`diago_dav_subspace.cpp`

---

## 2. 并行区域内动态内存分配

**问题**：`bpcg_kernel_op.cpp` 的 `precondition_op` 和 `diago_david.cpp` 的 `cal_grad` 中，`std::vector` 放在 `#pragma omp parallel for` 内部，所有线程都会频繁调用堆分配，但是堆分配是串行实现的，会导致分配数据导致的性能下降。
```cpp
#pragma omp parallel for schedule(static)
for (int m = 0; m < notconv; m++) {
    std::vector<Real> pre(dim, 0.0);  // 每次迭代都 heap 分配!
    //...
}
```

**修法**：将 vector 移入 `#pragma omp parallel` 区域内、`omp for` 区域外——每线程分配一次，迭代间复用。并且这个 vector 传入 parallel for 时不能用 private 传递，因为 private 会调用默认构造函数，导致数组长度变为 0，带来额外开销（*此处AI犯错*）.
```cpp
#pragma omp parallel
{
    std::vector<Real> pre(dim, 0.0); 

    #pragma omp for schedule(static)
    for (int m = 0; m < notconv; m++) {
        //...
    }
}
```

**文件**：`bpcg_kernel_op.cpp`、`diago_david.cpp`

---

## 3. GPU 路径误触发 OpenMP

**问题**：`diago_david.cpp` 两处 `#pragma omp parallel for` 对 GPU 路径也创建线程，但 CUDA 驱动已串行化 API 调用，无加速且浪费。

**修法**：`if` 条件追加 `&& this->device != base_device::GpuDevice`。

**文件**：`diago_david.cpp`

---

## 4. `collapse(2)` 改为外循环 + `std::copy`

**问题**：`diago_dav_subspace.cpp` 两处矩阵拷贝用 `collapse(2)`，只是为了将一维长数组复原为二维数组表达，但 `collapse(2)` 会导致内存访问模式不连续，让 cache 命中率下降，拖慢运行效率。
```cpp
#pragma omp parallel for collapse(2) schedule(static)
for (int i = 0; i < nbase; i++)
    for (int j = 0; j < nbase; j++)
        h_diag[i][j] = hcc[i * nbase_x + j]; 
```

**修法**：只并行化外循环，内循环用 `std::copy` 逐行拷贝，保持 cache 局部性并触发 SIMD。
```cpp
#pragma omp parallel for schedule(static)
for (int i = 0; i < nbase; i++)
    std::copy(hcc + i * this->nbase_x,
                hcc + i * this->nbase_x + nbase,
                h_diag[i].begin());
```

**文件**：`diago_dav_subspace.cpp`

---

性能对比：虽然进行了修复，测试前后的代码运行效率基本不变。可能是因为修复的地方本身的计算量便较小。