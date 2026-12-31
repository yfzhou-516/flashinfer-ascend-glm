# QLIProlog (`glm_v5.qli_prolog`)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950DT | √ |
| Ascend 950PR | √ |
| Atlas A3系列产品 | × |
| Atlas A2系列产品 | × |
| Atlas 200I/500 A2推理产品 | × |
| Atlas推理系列产品 | × |
| Atlas训练系列产品 | × |

## 功能说明

- **算子功能**：`qli_prolog` 是 GLM V5 量化闪电索引（Quant Lightning Indexer）的前处理单核大融合算子，一次单 Kernel 下发完成以下全部计算与写回：
  1. **原生 MXFP8 K 投影**：直接复用上游已量化的 `hidden_fp8` / `hidden_scale` 与 ND 排布权重 `w_k`（`[6144, 128]`）/ `s_wk` 执行原生 MXFP8 投影（`[T, 6144] @ [6144, 128] -> [T, 128]` FP32，无需离线转 NZ）。
  2. **独立 BF16 Head Weights 投影**：对 BF16 `hidden` 与独立权重 `weight_proj`（`[6144, 32]`）执行 BF16 乘加、FP32 累加，输出 `weights_out`（`[T, 32]` FP32；Prefill 分支由 Cube 核直写输出并与末尾 AIV 排水重叠）。
  3. **K 分支处理与缓存原地写回**：对 K 投影结果执行 FP32 LayerNorm（`ln_gamma`、`ln_beta`、`ln_eps`）、前 64 维交错 RoPE、128×128 Hadamard 变换以及分组大小 32 的 MXFP8（E4M3FN + E8M0）动态量化，并按 `slot_map` 原地散列写入 `k_cache` 与 `k_sc_cache`（负槽位跳过写入）。
  4. **Q 分支片上融合**：对已量化的 `q_norm`（MXFP8）与预排布权重 `w_q_nz` / `s_wq` 执行 MXFP8 投影（`[T, 2048] @ [2048, 4096]`），并在片上（L0C→UB→L1→L0C→UB）连续完成 64 维交错 RoPE、128×128 Hadamard 变换与 MXFP8 动态量化，直接写出 `q_idx_out` 与 `q_sc_out`。

- **设计特性**：
  - **三模式自适应单核路由**：按运行时 `T` 与可用核数自动路由至：Tiny Decode（`T ≤ 128` 且可用核数 `24 ~ 32`，Cycle-0 零重叠 L1 将 `W_K`/`weight_proj` 与 256 KB 连续 `W_Q` 突发并行发射，最大化 HBM 带宽利用率）、通用 Decode（`129 ≤ T < 768` 或低/高核数回退，L0B 权重驻留 + 提前预取 `W_Q`）或高 MFU Prefill Kernel（`T ≥ 768`，`256×256` 分块、短序列动态偶分块与 `wk_k_splits=8`、双 AIV 流水与拆分 `weight_proj` 隐藏）。
  - **动态核数适配**：无核数入参，运行时自动从硬件与流配额读取可用 Cube 核数并通过 `tla.arch.block_num()` 动态分核；同一份编译产物兼容任意物理核数（如 28/32/36 核）及任意 `T ≥ 1`。
  - **严格单 Kernel、无全局显存缓存与 NPUGraph 支持**：每次调用仅下发 1 个 Kernel，内部轻量化中间归约缓冲 `ws_kw` 按次经 PyTorch Caching Allocator / NPUGraph 内存池动态申请，并在 Kernel Cycle 0 由 AIV 并行清零（与计算流完全重叠），无模块级持久显存缓存、无额外 `Fill`/`ZerosLike` 辅助 Kernel，预热编译后支持任意 `T` 的 `torch.npu.graph` 捕获与多次回放（`CAPTURE_SAFE`）。
  - **超长上下文寻址**：KV Cache 采用 64 位字节寻址，支持 80K / 128K / 1M+ 槽位缓存。

## `qli_prolog` 算子

### 函数原型

```python
import flashinfer

q_idx_out, q_sc_out, weights_out = flashinfer.glm_v5.qli_prolog(
    hidden,
    hidden_fp8,
    hidden_scale,
    q_norm,
    q_norm_scale,
    w_k,
    s_wk,
    weight_proj,
    w_q_nz,
    s_wq,
    ln_gamma,
    ln_beta,
    rope_sin,
    rope_cos,
    hadamard,
    slot_map,
    k_cache,
    k_sc_cache,
    ln_eps=1e-6,
    out=None,
    backend=None,
    kernel_id=None,
)
```

> 该算子归属 `glm_v5` 模型，公共入口为 `flashinfer.glm_v5.qli_prolog`（等价于 `from flashinfer.glm_v5 import qli_prolog`），**不注册到 `flashinfer` 顶层**。末尾三个仅关键字参数 `out`、`backend`、`kernel_id` 由框架统一注入，含义见 [公共入口约定](../../README.md#公共入口约定)。

### 参数说明

| 参数名 | 输入/属性 | 描述 | 数据类型 | 数据格式 | 默认值 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `hidden` | 输入 | BF16 隐藏状态张量，形状 `[T, 6144]`，`T ≥ 1`（用于 `weight_proj`）。 | `BFLOAT16` | `ND` | `-` |
| `hidden_fp8` | 输入 | 复用上游预量化的 MXFP8 隐藏状态，形状 `[T, 6144]`（用于 `w_k`）。 | `FLOAT8_E4M3FN`、`UINT8` | `ND` | `-` |
| `hidden_scale` | 输入 | `hidden_fp8` 对应的组大小为 32 的 E8M0 缩放因子，形状 `[T, 192]` 或 `[T, 96, 2]`。 | `FLOAT8_E8M0FNU`、`UINT8` | `ND` | `-` |
| `q_norm` | 输入 | 预量化的 Q 低秩激活，形状 `[T, 2048]`。 | `FLOAT8_E4M3FN`、`UINT8` | `ND` | `-` |
| `q_norm_scale` | 输入 | `q_norm` 对应的组大小为 32 的 E8M0 缩放因子，形状 `[T, 64]` 或 `[T, 32, 2]`。 | `FLOAT8_E8M0FNU`、`UINT8` | `ND` | `-` |
| `w_k` | 输入 | 原生 MXFP8 ND 排布的 K 投影权重，形状 `[6144, 128]`（无需转 NZ；可直接由 `npu_dynamic_mx_quant(..., axis=0)` 生成）。 | `FLOAT8_E4M3FN`、`UINT8` | `ND` | `-` |
| `s_wk` | 输入 | `w_k` 对应的 `RowMajorMxScaleB` E8M0 缩放因子，形状 `[192, 128]` 或 `[96, 128, 2]`（`npu_dynamic_mx_quant(..., axis=0)` 原生输出）。 | `FLOAT8_E8M0FNU`、`UINT8` | `ND` | `-` |
| `weight_proj` | 输入 | 独立的 BF16 head weight 投影权重，形状 `[6144, 32]`。 | `BFLOAT16` | `ND` | `-` |
| `w_q_nz` | 输入 | 按 `nZ` 预打包的 MXFP8 Q 投影权重，形状 `[128, 128, 16, 32]`（可用 `pack_wq_nz` 从 `[4096, 2048]` 生成）。 | `FLOAT8_E4M3FN`、`UINT8` | `ND` | `-` |
| `s_wq` | 输入 | 预打包的 `w_q_nz` E8M0 缩放因子，形状 `[64, 4096]` 或 `[32, 4096, 2]`（由 `pack_wq_nz` 生成）。 | `FLOAT8_E8M0FNU`、`UINT8` | `ND` | `-` |
| `ln_gamma` | 输入 | K 分支 LayerNorm 权重 $\gamma$，形状 `[128]`。 | `FLOAT32` | `ND` | `-` |
| `ln_beta` | 输入 | K 分支 LayerNorm 偏置 $\beta$，形状 `[128]`。 | `FLOAT32` | `ND` | `-` |
| `rope_sin` | 输入 | 前 64 维交错 RoPE 正弦表，形状 `[T, 64]`。 | `BFLOAT16` | `ND` | `-` |
| `rope_cos` | 输入 | 前 64 维交错 RoPE 余弦表，形状 `[T, 64]`。 | `BFLOAT16` | `ND` | `-` |
| `hadamard` | 输入 | 128×128 Hadamard 变换矩阵，形状 `[128, 128]`。 | `BFLOAT16` | `ND` | `-` |
| `slot_map` | 输入 | 每个 token 写入 K Cache 的全局槽位索引，形状 `[T]`；值 `< 0` 时跳过对应 token 的缓存写入。 | `INT32` | `ND` | `-` |
| `k_cache` | 原地输入/输出 | K FP8 缓存，连续行优先形状 `[..., 128]`（如 `[num_slots, 128]` 或 `[pages, block_size, 128]`）。 | `FLOAT8_E4M3FN`、`UINT8` | `ND` | `-` |
| `k_sc_cache` | 原地输入/输出 | K E8M0 缩放缓存，连续行优先形状 `[..., 4]` 或 `[..., 2, 2]`（前缀维度与 `k_cache` 一致）。 | `FLOAT8_E8M0FNU`、`UINT8` | `ND` | `-` |
| `ln_eps` | 可选属性 | K 分支 LayerNorm 的数值稳定项 $\epsilon$（有限正数）。 | `FLOAT` | `-` | `1e-6` |
| `out` | 可选输入 | 预分配输出三元组 `(q_idx_out, q_sc_out, weights_out)`；连续缓冲直接零拷贝写入。 | `tuple[Tensor, Tensor, Tensor]` | `ND` | `None` |
| `backend` | 可选属性 | 指定执行后端，支持 `"catlass_dsl"` 或 `None` 自动路由。 | `STRING` / `Backend` | `-` | `None` |
| `kernel_id` | 可选属性 | 指定核 ID，支持 `"catlass_dsl/glm_v5/qli_prolog/Ascend950"` 或 `None` 自动选核。 | `STRING` | `-` | `None` |

### 输出说明

| 输出名 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- |
| `q_idx_out` | 量化后的多头 Index Query，形状 `[T, 32, 128]`。 | `FLOAT8_E4M3FN` | `ND` |
| `q_sc_out` | `q_idx_out` 对应的 E8M0 分组缩放因子，形状 `[T, 32, 2, 2]`。 | `FLOAT8_E8M0FNU` | `ND` |
| `weights_out` | 各查询头权重（由 `hidden @ weight_proj` 计算得到），形状 `[T, 32]`。 | `FLOAT32` | `ND` |

同时，所有 `slot_map[t] >= 0` 对应的 K 量化结果与 E8M0 缩放因子将原地写入 `k_cache` 与 `k_sc_cache`。

## 约束说明

- 后端为 `catlass_dsl`（JIT），支持 `Ascend 950DT` 与 `Ascend 950PR`；运行时动态读取可用 Cube 核数，无需传入核数参数，单二进制适配不同 SKU 与任意 `T ≥ 1`。
- `k_cache` 与 `k_sc_cache` 必须为连续 ND 张量，且不得相互别名或与任何只读输入共享存储；同一批次内有效（非负）的 `slot_map` 槽位须互不重复。
- 启用 `torch.npu.graph` 捕获前需先在目标设备上预热至少一次以完成对应模式（Decode / Prefill）的 JIT 编译；中间归约工作区 `ws_kw` 无全局缓存，按次由 PyTorch Caching Allocator / NPUGraph 内存池管理，无预热 `T` 规模限制。捕获后图内仅含 1 个 Kernel 节点，支持多次回放与输入内容动态更新（`CAPTURE_SAFE`，可通过 `flashinfer.npu.graph_requirements("catlass_dsl/glm_v5/qli_prolog/Ascend950")` 查询）。
- 依赖可选依赖 `ascend-catlass`；设置 `FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。

## 调用示例

```python
import torch
import torch_npu
import flashinfer
from flashinfer.operators.models.glm_v5.qli_prolog.operator import pack_wq_nz

device = "npu:0"
T, pages = 36, 1024

hidden = torch.randn((T, 6144), dtype=torch.bfloat16, device=device) * 0.25
hidden_fp8, hidden_scale = torch_npu.npu_dynamic_mx_quant(
    hidden, axis=-1, round_mode="rint", dst_type=torch_npu.float8_e4m3fn, block_size=32
)
qn_bf = torch.randn((T, 2048), dtype=torch.bfloat16, device=device) * 0.25
q_norm, q_norm_scale = torch_npu.npu_dynamic_mx_quant(
    qn_bf, axis=-1, round_mode="rint", dst_type=torch_npu.float8_e4m3fn, block_size=32
)

wk_bf = (torch.randn((6144, 128), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
w_k, s_wk = torch_npu.npu_dynamic_mx_quant(
    wk_bf, axis=0, round_mode="rint", dst_type=torch_npu.float8_e4m3fn, block_size=32
)
weight_proj = (torch.randn((6144, 32), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
wq_bf = torch.randn((4096, 2048), dtype=torch.bfloat16, device=device) * 0.05
wq_nk, swq_nk = torch_npu.npu_dynamic_mx_quant(
    wq_bf, axis=-1, round_mode="rint", dst_type=torch_npu.float8_e4m3fn, block_size=32
)
w_q_nz, s_wq = pack_wq_nz(wq_nk, swq_nk)

ln_gamma = torch.ones((128,), dtype=torch.float32, device=device)
ln_beta = torch.zeros((128,), dtype=torch.float32, device=device)
rope_sin = torch.randn((T, 64), dtype=torch.bfloat16, device=device) * 0.5
rope_cos = torch.randn((T, 64), dtype=torch.bfloat16, device=device) * 0.5
hadamard = (torch.randn((128, 128), dtype=torch.bfloat16, device=device) * (128 ** -0.5)).contiguous()
slot_map = torch.arange(T, dtype=torch.int32, device=device) * 128

k_cache = torch.zeros((pages * 128, 128), dtype=torch.uint8, device=device)
k_sc_cache = torch.zeros((pages * 128, 4), dtype=torch.uint8, device=device)

q_idx_out, q_sc_out, weights_out = flashinfer.glm_v5.qli_prolog(
    hidden,
    hidden_fp8,
    hidden_scale,
    q_norm,
    q_norm_scale,
    w_k,
    s_wk,
    weight_proj,
    w_q_nz,
    s_wq,
    ln_gamma,
    ln_beta,
    rope_sin,
    rope_cos,
    hadamard,
    slot_map,
    k_cache,
    k_sc_cache,
    ln_eps=1e-6,
)
# q_idx_out:   [36, 32, 128]  (float8_e4m3fn)
# q_sc_out:    [36, 32, 2, 2] (float8_e8m0fnu)
# weights_out: [36, 32]       (float32)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT | 图能力 |
| --- | --- | --- | --- |
| `catlass_dsl/glm_v5/qli_prolog/Ascend950` | jit | 不可用 | `CAPTURE_SAFE` |

设备 kernel 位于 [`v5_4/catlass_dsl/qli_prolog/`](../../../../v5_4/catlass_dsl/qli_prolog/)，公共定义与直通入口见 [`operator.py`](../../../../v5_4/operators/qli_prolog/operator.py) 与 [`entry.py`](../../../../v5_4/operators/qli_prolog/entry.py)。常规 NPU Eager 调用经直通入口直接派发至缓存的 CATLASS DSL runner，避免 `torch.ops` Python 调度开销；`torch.compile` / `meta` 张量自动走已注册的 `torch.ops.flashinfer.glm_v5_qli_prolog(_out)`。

## 数值验证

独立 CPU 参考与样例在 [`cases.py`](../../../../v5_4/operators/qli_prolog/cases.py)，验收脚本在 [`test_qli_prolog.py`](../../../../v5_4/tests/test_qli_prolog.py)。

| 输出 | 比较口径 | atol | rtol |
| --- | --- | --- | --- |
| `q_idx_out` | CPU E4M3FN 解码值（及 MXFP8 反量化相对 L2） | 0.5 | 0.125 |
| `q_sc_out` | E8M0 指数编码（`uint8`） | 1.0 | 0.0 |
| `weights_out` | FP32 | 2e-3 | 2e-3 |

验收脚本同时校验 `k_cache` / `k_sc_cache` 原地散列写回（含负槽位跳过与大缓存 64 位寻址）、`out=` 零拷贝写入、动态 `T` 与非连续输入、异步无 Host 同步下发，以及 `NPUGraph` 捕获与多次回放一致性。
