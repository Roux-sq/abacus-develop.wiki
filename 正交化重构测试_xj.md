### 测试环境
- **分支**: `feat/hsolver-orth-refactor` (`7019422a1 Refactor hsolver orthogonalization kernels`)
- **编译**: `abacus-develop/build`（重新编译了 `MODULE_HSOLVER_ppcg_bench`、`MODULE_HSOLVER_bpcg_bench`、`MODULE_HSOLVER_david_bench` 及 CUDA 版本）
- **配置**: `USE_CUDA=ON`, `ENABLE_MPI=ON`

### 测试结果汇总

| Solver | npw | nband | OMP=1 | OMP=2 | OMP=4 | Iter | Max Error |
|--------|-----|-------|-------|-------|-------|------|-----------|
| **PPCG (CPU)** | 100 | 10 | 9.1 ms | 32.0 ms | 65.6 ms | 38 | 1.7e-07 |
| | 200 | 20 | 35.5 ms | 80.9 ms | 138 ms | 43 | 6.7e-07 |
| | 500 | 50 | 696 ms | 1582 ms | 3792 ms | 47 | 8.3e-06 |
| | 1000 | 100 | **11227 ms** | 6910 ms | 5616 ms | 54 | 1.3e-06 |
| **BPCG (CPU)** | 100 | 10 | 3.5 ms | 1.9 ms | 4.4 ms | — | 2.1e-02 |
| | 200 | 20 | 56.3 ms | 41.9 ms | 51.5 ms | — | 1.2e-02 |
| | 500 | 50 | 241 ms | 311 ms | 328 ms | — | 2.3e-02 |
| | 1000 | 100 | **3217 ms** | 3830 ms | 2985 ms | — | 2.0e-02 |
| **David (CPU)** | 100 | 10 | 1.5 ms | 4.7 ms | 6.6 ms | 7 | 1.1e-03 |
| | 200 | 20 | 15.6 ms | 27.4 ms | 85.5 ms | 7 | 7.2e-04 |
| | 500 | 50 | 223 ms | 221 ms | 699 ms | 7 | 1.4e-03 |
| | 1000 | 100 | **1801 ms** | 2544 ms | 4295 ms | 7 | 1.4e-03 |
| **PPCG (CUDA)** | 100 | 10 | 119 ms | — | — | 38 | 1.7e-07 |
| | 200 | 20 | 169 ms | — | — | 43 | 6.7e-07 |
| | 500 | 50 | 444 ms | — | — | 47 | 8.3e-06 |
| | 1000 | 100 | **980 ms** | — | — | 54 | 1.3e-06 |

### 测试结论

1. **数值一致性**：PPCG 在 CPU 与 CUDA 上的迭代次数和 `max_error` 完全一致，说明正交化重构后跨平台数值稳定性良好。
2. **性能表现**（以最大规模 1000×100 单线程对比）：
   - **David**: 1.80 s（单线程最快）
   - **BPCG**: 3.22 s
   - **PPCG (CPU)**: 11.23 s
   - **PPCG (CUDA)**: 0.98 s（相比 CPU 单线程加速约 **11.4×**）
3. **多线程行为**：PPCG 在大规模（1000×100）下 4 线程比单线程快约 2×；BPCG 和 David 的多线程加速不明显，小矩阵甚至存在线程开销。

### 输出文件
所有原始 CSV 结果保存在 `abacus-test-bench/` 目录下：
- `orth_ppcg.csv`
- `orth_bpcg.csv`
- `orth_david.csv`
- `orth_ppcg_cuda.csv`

如需进一步对比重构前后的数据（baseline）或运行 `real-scenario` 真实算例测试，请告诉我。