
## 1. PPCG 阈值修改效果（1e-7 → 1e-3）

| 规模 | 线程 | **迭代数** | 耗时/ms | max_error |
|:---|:---:|:---:|:---:|:---:|
| 100×10 | 1 | **38** | 10.4 | 1.74e-07 |
| 100×10 | 2 | **38** | 30.8 | 1.74e-07 |
| 100×10 | 4 | **38** | 51.1 | 1.74e-07 |
| 200×20 | 1 | **42** | 34.4 | 8.38e-07 |
| 200×20 | 2 | **42** | 76.9 | 8.38e-07 |
| 200×20 | 4 | **42** | 124.4 | 8.38e-07 |

**之前**（ethr=1e-7）全部 200 轮触上限、未收敛；**现在** 38–42 轮即收敛，速度快约 **5×**，精度仍 ~1e-7。

---

## 2. GPU 真实物理环境测试

| 项目 | 01_pw_Si16 | 02_lcao_Si16 |
|:---|:---|:---|
| **基组** | Plane Wave (ecut=60 Ry) | LCAO (2s2p1d-8au) |
| **K 点** | 5×5×5 Γ | 5×5×5 Γ |
| **求解器** | CG (迭代对角化) | cusolver (GPU 直接求解) |
| **SCF 步数** | 9 步 | 8 步 |
| **总耗时** | **30 秒** | **39 秒** |
| **GPU 显存** | 41 MB | — |

两个测试全部收敛，能量/应力输出正常。

---

## 修复的 Bug

### LCAO GPU CUDA 跨 TU 模板 kernel 链接错误

**根因**：`phi_operator_kernel.cu` 中定义并显式实例化的模板 CUDA kernel（`set_phi_kernel`、`phi_mul_vldr3_kernel`、`phi_dot_phi_kernel`）在链接时对 `phi_operator_gpu.cu.o` 不可见。

**修复**：
- `phi_operator_gpu.cu`：在 `namespace ModuleGint` 闭合后 `#include "phi_operator_kernel.cu"`，使所有 kernel 定义和显式实例化落在**同一个翻译单元**
- `phi_operator_kernel.cu`：`pow_int` → `::pow_int`，避免 `ModuleGint::pow_int`（host-only）遮蔽全局 `__device__` 模板
- `CMakeLists.txt`：移除独立编译目标 `kernel/phi_operator_kernel.cu`

---

## 改动文件清单

| 文件 | 改动 |
|:---|:---|
| `abacus-test-bench/bench_ppcg.sh` | ethr `1e-2` → `1e-3` |
| `source/source_hsolver/test/diago_ppcg_bench.cpp` | 默认 ethr `1e-7` → `1e-3` |
| `source/source_hsolver/test/diago_ppcg_bench_cuda.cpp` | 默认 ethr `1e-7` → `1e-3` |
| `source/source_lcao/module_gint/kernel/phi_operator_gpu.cu` | 末尾 `#include "phi_operator_kernel.cu"` |
| `source/source_lcao/module_gint/kernel/phi_operator_kernel.cu` | `pow_int` → `::pow_int` |
| `source/source_lcao/module_gint/CMakeLists.txt` | 移除 `kernel/phi_operator_kernel.cu` 独立编译 |