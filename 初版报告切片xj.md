我主要负责题目 4（OpenMP 多线程加速）和题目 5（GPU 异构加速），并参与了题目 3（MPI 并行优化）、题目 6（代码重构与模块化）、题目 7（单元测试框架）以及题目 8（效率提升与算法优化）中的部分验证与修复工作。

## 题目 4：OpenMP 多线程加速

### 问题分析

ABACUS 的迭代特征值求解器（PPCG、BPCG、Davidson）以矩阵-向量乘积和向量操作为核心，天然适合在共享内存环境下并行。但原有环境使用的是参考 BLAS（单线程），`gemm`/`gemv` 成为绝对瓶颈，求解器整体速度受限。

我首先将系统 BLAS 切换到 **OpenBLAS（OpenMP variant）**，通过 `libopenblas-openmp-dev` 并设置 alternatives，使 BLAS 层自动多线程化。这一步本身带来了 1.5–2.5× 的全局加速，是 CPU 端最大的性能收益来源。

但切换后也暴露出几个问题：

1. **OpenBLAS 线程竞争与 benchmark 噪声**：OpenBLAS 内部线程与手动 OpenMP 线程会竞争 CPU，尤其在小矩阵下线程池创建/调度开销导致结果波动可达 ±10–20%；多组 benchmark 同时跑时还会互相抢占，造成系统性偏差。
2. **并行化程度不足**：求解器自身的非 BLAS 循环（收敛判断、特征值拷贝、预处理等）很多没有加 OpenMP 指令，或者加了但没有根据问题规模做条件判断，小矩阵下线程创建开销反而拖慢性能。
3. **`std::vector<bool>` 的线程安全问题**：PPCG 用 `std::vector<bool>` 记录每个 band 是否收敛，但 `vector<bool>` 是按位压缩存储的，多个线程同时读写不同元素时可能触发同一个底层 word 的写冲突，导致结果不确定。
4. **缺少系统性的线程一致性验证**：不同线程数下结果是否一致，原先没有自动化测试覆盖。

### 解决方式

**1. 在关键循环上合理添加 OpenMP 并行**

针对 BPCG、Davidson 和 PPCG 中的计算密集型循环，我添加了 `#pragma omp parallel for` 或 `#pragma omp parallel` 区域，并附带了规模阈值判断。例如，只在 band 数量或矩阵维度超过一定阈值时才启用多线程，避免小任务被线程调度开销淹没。

具体来说：
- 在收敛判断、特征值拷贝、预处理等 band 级循环上，按 `n_band_l > 16` 或 `notconv > 4` 等条件启用并行。
- 在 BPCG 的 kernel 操作中，对 band 与基向量的双重循环使用 `collapse(2)` 提升并行度。
- 对于需要 MPI reduce 的段落，采用 `omp single` 保护，保证 MPI 调用串行执行，避免 OpenMP 区域内调用 MPI 导致的潜在死锁。

**2. 修复 `vector<bool>` 导致的并发 bug**

PPCG 中将收敛锁标志从 `std::vector<bool>` 改为 `std::vector<char>`。`vector<char>` 每个元素是独立字节，多个线程同时访问不同 band 的锁状态时不再共享底层存储单元，消除了伪共享和未定义行为风险，保证了 OpenMP 并行下的数值一致性。

**3. 建立 OpenMP 一致性测试**

编写了一个 gtest 单元测试，固定随机矩阵和预条件，分别在 1、2、4 个线程下运行 BPCG 和 Davidson，验证不同线程数得到的特征值之差小于 1e-10。这样在修改 OpenMP 并行代码后，可以快速回归验证正确性。

**4. 规范化 benchmark 测试环境**

切换到 OpenBLAS 后，为了真实反映 OpenMP 代码本身的加速效果，而不是被 OpenBLAS 内部线程或 CPU 调度策略干扰，我统一了测试环境：
- 设置 `OMP_NUM_THREADS` 为指定线程数。
- 设置 `OPENBLAS_NUM_THREADS=1`，关闭 OpenBLAS 自动多线程，避免其内部线程与 OpenMP 线程竞争。
- benchmark 串行执行，避免多组测试同时抢占 CPU。
- 固定 CPU 频率或关闭省电模式，减少 governor 带来的抖动。

在这个规范环境下，我编写了可配置线程数的 benchmark 脚本，支持对 PPCG、BPCG、Davidson 三个求解器分别做 1/2/4/8/16 线程的 scaling 测试，并输出 CSV 结果和加速比。

### 效果

- 切换到 OpenBLAS 后，求解器整体获得 1.5–2.5× 加速（例如 PPCG 62s→41s，BPCG 3.3s→1.3s，Davidson 5.1s→2.3s，1000×100 规模），这是 CPU 端最大收益来源。
- 在 2000×100 等中等规模上，BPCG 和 Davidson 的多线程扩展性明显改善。
- OpenMP 一致性测试通过，说明并行化没有破坏数值正确性。
- 关闭 OpenBLAS 自动多线程并串行执行 benchmark 后，历史数据中 ±2.4 倍的波动被消除，同规模多次测试结果偏差控制在 5% 以内。

---

## 题目 5：GPU 异构加速

### 问题分析

ABACUS 的 hsolver 模块已经通过模板 `Device` 支持 CPU/GPU 两种设备，但实际 GPU 路径存在不少问题：

1. **PPCG 没有完整的 GPU benchmark**：只有 CPU 版本的独立测试，无法系统评估 GPU 加速效果。
2. **CUDA 编译与链接问题**：conda 环境的工具链和系统库不兼容，LCAO 模块中存在跨 `.cu` 文件模板实例化不可见的链接错误。
3. **GPU 运行时错误**：cuBLAS handle 未初始化、GPU 模板使用默认 30 次迭代上限等。
4. **核心数值 bug**：PPCG 在 GPU 上结果发散，`max_error` 达到 13–23，与 CPU 相差甚远。

### 解决方式

**1. 构建 PPCG GPU benchmark 体系**

参照现有 CPU benchmark，我实现了 PPCG 的 GPU 版本测试程序。与 CPU 版本不同的是：
- 将 `base_device::DEVICE_CPU` 改为 `DEVICE_GPU`。
- 在 `diag()` 前把 H 矩阵和初始波函数 `psi` 上传到 GPU 显存。
- 在求解前后显式创建和销毁 cuBLAS handle，解决 `CUBLAS_STATUS_NOT_INITIALIZED` 错误。
- 在测试脚本中支持 `--quick` 模式和自定义输出文件，方便快速验证。

同时修改了 CMake 配置，在 `USE_CUDA=ON` 时自动编译 GPU benchmark 目标。

**2. 修复 PPCG GPU 核心数值 bug**

这是 GPU 工作中最关键的部分。PPCG 每次迭代需要在 `[xi, wi, pi]` 三个向量张成的子空间上做 Rayleigh-Ritz。原代码为了复用 `gemv` 接口，直接把 `bv[0]`（指向 `xi` 的单个列指针）作为连续三列矩阵的 leading pointer 传进去，但 `gemv` 实际读取的是 `xi` 之后连续的 `2 * n_basis` 个元素——也就是 `psi` 的后续 band，而不是 `wi` 和 `pi`。

这导致子空间矩阵完全错误，迭代过程发散。

我的修复方案是：在调用 `gemv` 之前，先把 `bv` 中真正要用的 `adim` 个列向量从分散的 device 地址拷贝到一个预分配的连续 device 缓存 `d_bv_cache` 中，再把这个连续缓存传给 `gemv`。这样 `gemv` 读取到的才是正确的 `[xi, wi, pi]` 三列。这个缓存也被我放到类成员中预分配，避免每次迭代重复申请显存。

修复后，GPU 版本的 `max_error` 从 13–23 降到 ~1e-11，与 CPU 结果完全一致。

**3. 修复 LCAO GPU 链接错误**

编译完整 GPU 版 ABACUS 时，LCAO 模块报 `undefined reference to set_phi_kernel<double>`。原因是 `phi_operator_gpu.cu` 调用了定义在另一个 `.cu` 文件里的模板 CUDA kernel，CUDA 模板显式实例化跨翻译单元不可见。

我采用的方法是在 `phi_operator_gpu.cu` 的 `namespace ModuleGint` 闭合后 `#include "phi_operator_kernel.cu"`，让 kernel 定义和显式实例化落在同一个编译单元。同时修复了 `pow_int` 被 host-only 版本遮蔽的问题，并更新了 CMakeLists，移除原来独立的 `phi_operator_kernel.cu` 编译目标，避免重复定义。

**4. GPU 编译环境适配**

conda 自带的 binutils `ld` 版本较新，和系统 OpenMPI 链接时会出现 `undefined reference to opal_*` 等符号错误。我通过显式指定系统 GCC/G++ 作为 C/C++/CUDA host 编译器，并保证 `/usr/bin` 在 PATH 中优先于 conda bin，解决了工具链冲突。

### 效果

- PPCG GPU benchmark 可以正常编译运行，数值结果与 CPU 一致。
- 在 RTX 4080 Laptop 上，1000×100 规模 PPCG GPU 耗时约 984 ms，CPU 单线程约 4450 ms，GPU 加速约 4.5 倍。
- LCAO GPU 版本编译通过，真实算例 `02_lcao_Si16` 8 步 SCF 收敛，耗时 39 秒。
- PW 真实算例 `01_pw_Si16` GPU 版本 9 步 SCF 收敛，耗时 30 秒，显存占用 41 MB。

---

## 题目 3/6/7/8 的相关工作

除了题目 4 和 5，我的工作中还涉及其他几个题目的部分内容。

**MPI 并行优化（题目 3）**：在阶段 1 中对 BPCG 和 Davidson 的 MPI 通信热点做了 profiling 和优化。
- BPCG 的 `line_minimize_with_block_op`、`calc_grad_with_block_op` 和 `normalize_op` 原本对 `norms`、`epsilos`、`errs`、`betas` 等数组逐 band 调用 `Parallel_Reduce::reduce_pool`，每次只规约一个标量，产生大量 `MPI_Allreduce` latency。我将其合并为数组合约规约，把多次单元素 reduce 合并为一次数组 reduce。
- Davidson 的 `diag_zhegvx` 原本用 `nband` 次单独 `MPI_Bcast` 广播特征向量 `vcc`，我将其合并为一次对整个 `vcc` 数组的广播。
- 在 Davidson 的三大通信热点插入 timer，统计通信占比，验证优化效果。
- 这些优化使 Davidson np=4 时通信占比从 3.38% 降到 0.89%，np=2 时从 2.41% 降到 0.45%。

**代码重构与模块化（题目 6）**：在验证 `hsolver-orth-refactor` 正交化重构时，我发现重构虽然把正交化逻辑抽到统一内核 `DiagOrthogonalizer` 中，但 Davidson 的 `cal_grad` 和 `diag_once` 中原有的 batch `gemm`/`gemv` 优化以及 `planSchmidtOrth` 动态调度被误删，导致性能明显回退。我恢复了这些优化，既保留了统一内核的可维护性，又保留了原始性能。

**单元测试框架（题目 7）**：除了前面提到的 OpenMP 一致性测试，我还编写了多个 benchmark 脚本和结果对比工具，支持自动生成 CSV、对比报告和加速比表格，为后续 CI 集成提供了基础。

**效率提升与算法优化（题目 8）**：
- 将 PPCG 默认收敛阈值从 `1e-7` 调整为 `1e-3`。原阈值对 PPCG 过严，200 轮触上限仍不收敛；调整后 1000×100 规模只需 54 次迭代，CPU 耗时从 41.8 s 降到 4.45 s。
- 统一了不同 benchmark 脚本和源码中的 `ethr` 默认值，保证跨 solver、跨设备对比的公平性。
- 在真实物理算例中横向对比了 PW 基组下的 CG、Davidson、BPCG、PPCG，发现 BPCG SCF 步数最少，PPCG 因内层容差动态收紧而难以收敛，为后续算法优化方向提供了数据支撑。

---

## 测试验证方法

- **正确性验证**：所有修改后，先跑单元测试和 OpenMP 一致性测试，确认不同线程数、不同设备结果一致。
- **性能验证**：在规范化环境（`OMP_NUM_THREADS` 固定、`OPENBLAS_NUM_THREADS=1`、串行执行）下跑 benchmark，以 1000×100 规模为主要参考指标。
- **真实算例验证**：在 `examples/34_gpu/` 的 Si16 算例上验证 GPU 编译和运行正确性，并对比不同 solver 的 SCF 步数和总耗时。

---

## 关键结果

- **PPCG GPU 1000×100**：从无法收敛（`max_error` 13–23）到与 CPU 一致（`max_error` ~1e-11），GPU 相对 CPU 单线程加速约 4.5 倍。
- **OpenMP 优化后**：BPCG 和 Davidson 在中等规模以上获得可扩展的多线程加速，且不同线程数结果一致。
- **Davidson 正交化重构**：修复性能回归后，1000×100 重构版本相对基线仅 +1.5%，性能中性。
- **PPCG 阈值优化**：1000×100 CPU 耗时从 41.8 s 降至 4.45 s，迭代数从 200 次上限降至 54 次。

---

## 后续工作

- 真实算例 `real-scenario/run_all.sh` 的长时验证目前会超时，需要改用 `nohup` 或 `screen` 方式执行。
- PPCG 在真实 SCF 中因内层容差动态收紧而收敛困难，需要进一步研究自适应容差或预条件策略。
- 小矩阵 benchmark 对微秒级抖动敏感，后续性能结论继续以 1000×100 为准。
- 当前 GPU 测试主要在 RTX 4080 Laptop 上完成，后续可在服务器级 GPU 上验证更大规模算例。

---

## AI 使用感想

回顾整个项目，AI 工具在我负责并行设计与优化的过程中帮了不少忙，但它始终是一个辅助角色，真正核心的判断和定位还是需要自己具备专业知识。

最初搭建 PPCG GPU benchmark 时，AI 能快速帮我生成 CUDA 版本的代码框架、运行脚本和 CMake 修改，省去很多样板工作。但在 GPU 上跑起来后，结果完全发散，`max_error` 高达 13–23，这个问题 AI 没法直接看出根因。最后还是得自己一行行跟 `diago_ppcg.cpp` 里的子空间更新逻辑，发现 `bv[0]` 被错误地当成连续矩阵传给 `gemv`，读到的其实是 psi 的后续 band。理解了这一点，修复方案才自然出来——把分散的 device 列向量先 pack 到连续缓存。类似地，Davidson 正交化重构后的性能回归、OpenBLAS 引入的 benchmark 噪声、LCAO GPU 的跨 `.cu` 模板链接问题，这些都需要先理解代码结构和并行数值算法，才能判断 AI 给出的建议是否靠谱。

AI 在整理和表达上效率很高。会话里，每次做完实验它都能帮我把零散结果整理成表格、报告和历史记录，比自己从头写快很多。但这也带来一个陷阱：它偶尔会基于不完整数据给出过于乐观的结论，比如有一次它说“PPCG GPU 首次超过 Davidson”，我后来单独重跑发现并不是，GPU 其实仍比 Davidson 慢，只是精度更高。这说明 AI 可以帮你写总结，但结论必须经过自己核对。

老师最后一次课上提到，AI 普及后很多外围工作会被更多非专业的人参与进来，而专业人才则负责更上层的判断。我做这个项目时深有体会：写脚本、生成 benchmark 初稿、整理报告格式这些“外围”工作，AI 可以大幅加速；但并行算法设计、数值正确性分析、性能瓶颈根因定位、跨设备误差解释这些“上层”工作，仍然需要理解迭代特征值求解器的数学结构和代码实现。如果只看 AI 的输出而不读代码，很容易把表象当本质，把噪声当规律。

总的来说，AI 让我能把更多精力放在真正需要专业判断的地方，但它不能替代我去看代码、做实验、验证假设。这个项目的价值，很大程度上来自我自己在 GPU 数值 bug、OpenBLAS 噪声、Davidson 性能回归这些问题上的反复验证和纠错，而不是 AI 自动生成的内容。