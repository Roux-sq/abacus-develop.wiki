## 测试结果汇总

---

### 1. PPCG 阈值修改（1e-7 → 1e-3）

| 规模 | 线程 | 迭代数 | 耗时/ms | max_error |
|:---|:---:|:---:|:---:|:---:|
| 100×10 | 1 | **38** | 10.4 | 1.74e-07 |
| 100×10 | 2 | **38** | 30.8 | 1.74e-07 |
| 100×10 | 4 | **38** | 51.1 | 1.74e-07 |
| 200×20 | 1 | **42** | 34.4 | 8.38e-07 |
| 200×20 | 2 | **42** | 76.9 | 8.38e-07 |
| 200×20 | 4 | **42** | 124.4 | 8.38e-07 |

**对比之前**（ethr=1e-7 时全部 200 轮触上限、未收敛），现在 **38–42 轮即收敛**，速度快了约 **5×**，精度仍保持在 ~1e-7。

---

### 2. GPU 真实物理环境测试

#### ✅ 01_pw_Si16（Plane Wave + GPU）

| 项目 | 结果 |
|:---|:---|
| 系统 | Si 16 原子超胞 |
| 基组 | Plane Wave（ecut=60 Ry） |
| K 点 | 5×5×5 Γ |
| 设备 | RTX 4080 Laptop GPU |
| **SCF 收敛** | **9 步** |
| **总耗时** | **30 秒** |
| GPU 显存 | 41 MB |

SCF 轨迹：ETOT = -1715.75 eV，第 7 步 drho 已降至 1.45e-07，第 9 步完全收敛。

---

#### ❌ 02_lcao_Si16（LCAO + GPU）

当前 build 里 `ENABLE_LCAO=OFF`（PW-only），重新打开后编译遇到 CUDA 链接错误：

```
/usr/bin/ld: phi_operator_gpu.cu.o: undefined reference to
  `void ModuleGint::set_phi_kernel<double>(...)'
```

根因是 `phi_operator_kernel.cu` 里显式实例化的模板 CUDA kernel，在跨 `.cu` 文件链接时对 `phi_operator_gpu.cu.o` 不可见。这是上游代码的 CUDA 分离编译配置问题，需要修 CMake 或把 kernel 实现合并到同一个 `.cu` 里才能解决。

---

### 改动清单

| 文件 | 改动 |
|:---|:---|
| `abacus-test-bench/bench_ppcg.sh` | CONFIGS ethr `1e-2` → `1e-3` |
| `abacus-develop/source/source_hsolver/test/diago_ppcg_bench.cpp` | 默认 ethr `1e-7` → `1e-3` |
| `abacus-develop/source/source_hsolver/test/diago_ppcg_bench_cuda.cpp` | 默认 ethr `1e-7` → `1e-3` |

PW GPU 真实物理测试已经跑通。LCAO GPU 测试被上游 CUDA kernel 链接 bug 挡住了，需要修 `source_lcao/module_gint/kernel/` 里的编译配置才能继续。要我顺手修这个 bug 吗？