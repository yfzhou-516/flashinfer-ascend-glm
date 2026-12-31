# AttenEpilogue (`glm_v5.atten_epilogue`)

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

- **算子功能**：`atten_epilogue` 是 GLM V5 注意力后处理（MLA Attention Epilogue）的单核大融合算子（不含残差加，便于与下游 `AddRmsNorm` 融合算子衔接），一次单 Kernel 下发完成以下全部计算：
  1. **多头 BF16 `W_UV` 投影（Stage A）**：对 `attn_out [T, 64, 512]` 与 `w_uv [64, 512, 256]` 执行多头 BF16 乘加（FP32 累加），并通过 L0C→UB 直传输出至 Vector。
  2. **片上 MXFP8 动态量化**：在 UB 中完成分组大小为 32 的 MXFP8（E4M3FN + E8M0）动态量化（双行 256-lane SIMD 配对量化 + 双缓冲 UB 输出），中间量化激活写入 L2 常驻工作区。
  3. **MXFP8 `W_O` 输出投影（Stage B）**：使用预打包 `nZ` 权重 `w_o_nz` 与配对交错 E8M0 缩放因子 `s_wo` 完成 `[T, 16384] @ [16384, 6144] -> [T, 6144]`（BF16）投影，经 L0C→GM Fixpipe 直接写回 `out`。

- **设计特性**：
  - **动态核数与全场景通用（DT / PR 通用加速）**：无核数入参，运行时经 `attention_cores` 自动获取可用 Cube 核数并通过 `tla.arch.block_num()` 动态分核；Stage A 采用按核数对齐的精确 2-Half 流式分段，消除 Half 0 / Half 1 的跨核等待空泡。
  - **6-Regime 自适应 Decode + Prefill 调度**：
    - Decode / 中等 `T`（`T < 2048`）：依据 `(T, cube_cores)` 自动在 5 档 L1/L0C/L2 策略（`Sym K=1024`、`Asym KB=1024/KA=512`、`Sym K=512`、`Asym KB=512/KA=256/IK=64`、`2D L2-Swizzle K=512`）间切换，在 32 核 950DT 与 28 核 950PR 上均充分打满 HBM 带宽与 Cube 流水。
    - Prefill（`T ≥ 2048`，支持至 `512K+`）：自动切换至片内 `CHUNK_M=4096` 分块循环、`M_UV_MAX=128`、满 L0C `M=256×N=256`（24 N-strip）、`Asym KB=512/KA=256/IK=128` 与 `G_M=8` 2D Tile-Group L2 Swizzle；中间工作区恒定封顶 **66 MiB**（`64 MiB` FP8 + `2 MiB` E8M0），确保在 `T=512K` 时仍 100% 驻留 L2、零 HBM 溢出。
  - **严格单 Kernel、无全局显存缓存与 NPUGraph 支持**：每次调用仅下发 1 个融合 Kernel，所有跨核同步标志严格零平衡；中间量化工作区无模块级持久缓存，按次由 PyTorch Caching Allocator / NPUGraph 内存池动态管理（Prefill 封顶 66 MiB），预热编译后支持任意 `T` 的 `torch.npu.graph` 捕获与多次动态输入回放（`CAPTURE_SAFE`）。
  - **100% Bit-Exact 精度**：全场景（Decode `T=1..2047` 与 Prefill `T=2048..512K`）与 3 小算子 CANN 组合（`bmm` + `npu_dynamic_mx_quant` + `npu_quant_matmul`）逐元素 bit-exact 一致（`max_abs = 0.0`）。

## `atten_epilogue` 算子

### 函数原型

```python
import flashinfer

out = flashinfer.glm_v5.atten_epilogue(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    out=None,
    backend=None,
    kernel_id=None,
)
```

> 该算子归属 `glm_v5` 模型，公共入口为 `flashinfer.glm_v5.atten_epilogue`（等价于 `from flashinfer.glm_v5 import atten_epilogue`），**不注册到 `flashinfer` 顶层**。末尾三个仅关键字参数 `out`、`backend`、`kernel_id` 由框架统一注入，含义见 [公共入口约定](../../README.md#公共入口约定)。

### 参数说明

| 参数名 | 输入/属性 | 描述 | 数据类型 | 数据格式 | 默认值 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `attn_out` | 输入 | 注意力输出张量，形状 `[T, 64, 512]`，`T ≥ 1`。 | `BFLOAT16` | `ND` | `-` |
| `w_uv` | 输入 | 多头 V 投影权重，形状 `[64, 512, 256]`。 | `BFLOAT16` | `ND` | `-` |
| `w_o_nz` | 输入 | 按 `nZ` 预打包的 MXFP8 `W_O` 权重，形状 `[192, 1024, 16, 32]` 或 `[192, 524288]`（可用 `pack_wo_nz` 从 `[6144, 16384]` 生成）。 | `FLOAT8_E4M3FN`、`UINT8` | `ND` | `-` |
| `s_wo` | 输入 | 预打包的 `w_o_nz` E8M0 缩放因子，形状 `[512, 6144]` 或 `[256, 6144, 2]`（由 `pack_wo_nz` 生成）。 | `FLOAT8_E8M0FNU`、`UINT8` | `ND` | `-` |
| `out` | 可选输入 | 预分配输出张量，形状 `[T, 6144]`；连续缓冲直接零拷贝写入。 | `BFLOAT16` | `ND` | `None` |
| `backend` | 可选属性 | 指定执行后端，支持 `"catlass_dsl"` 或 `None` 自动路由。 | `STRING` / `Backend` | `-` | `None` |
| `kernel_id` | 可选属性 | 指定核 ID，支持 `"catlass_dsl/glm_v5/atten_epilogue/Ascend950"` 或 `None` 自动选核。 | `STRING` | `-` | `None` |

### 输出说明

| 输出名 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- |
| `out` | 注意力后处理输出张量，形状 `[T, 6144]`。 | `BFLOAT16` | `ND` |

## 约束说明

- 后端为 `catlass_dsl`（JIT），支持 `Ascend 950DT` 与 `Ascend 950PR`；运行时动态读取可用 Cube 核数，无需传入核数参数，支持任意 `T ≥ 1`。
- 启用 `torch.npu.graph` 捕获前需在目标设备上按对应 `T` 所在档位预热至少一次（仅用于完成目标档位 Kernel 编译）；中间量化工作区无全局缓存，按次由 PyTorch Caching Allocator / NPUGraph 内存池管理，无预热 `T` 规模限制。捕获后图内仅含 1 个 Kernel 节点，支持多次回放与输入内容动态更新（`CAPTURE_SAFE`，可通过 `flashinfer.npu.graph_requirements("catlass_dsl/glm_v5/atten_epilogue/Ascend950")` 查询）。
- 依赖可选依赖 `ascend-catlass`；设置 `FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。

## 调用示例

```python
import torch
import torch_npu
import flashinfer
from flashinfer.operators.models.glm_v5.atten_epilogue.operator import pack_wo_nz

device = "npu:0"
T = 64

attn_out = (torch.randn((T, 64, 512), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
w_uv = (torch.randn((64, 512, 256), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)

wo_bf = (torch.randn((6144, 16384), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
wo_nk, swo_nk = torch_npu.npu_dynamic_mx_quant(
    wo_bf, axis=-1, round_mode="rint", dst_type=torch_npu.float8_e4m3fn, block_size=32
)
w_o_nz, s_wo = pack_wo_nz(wo_nk, swo_nk)

out = flashinfer.glm_v5.atten_epilogue(attn_out, w_uv, w_o_nz, s_wo)
# out: [64, 6144] (bfloat16)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT | 图能力 |
| --- | --- | --- | --- |
| `catlass_dsl/glm_v5/atten_epilogue/Ascend950` | jit | 不可用 | `CAPTURE_SAFE` |

设备 kernel 位于 [`v5_4/catlass_dsl/atten_epilogue/`](../../../../v5_4/catlass_dsl/atten_epilogue/)，公共定义与直通入口见 [`operator.py`](../../../../v5_4/operators/atten_epilogue/operator.py) 与 [`entry.py`](../../../../v5_4/operators/atten_epilogue/entry.py)。常规 NPU Eager 调用经直通入口直接派发至缓存的 CATLASS DSL runner，避免 `torch.ops` Python 调度开销；`torch.compile` / `meta` 张量自动走已注册的 `torch.ops.flashinfer.glm_v5_atten_epilogue(_out)`。

## 数值验证

独立 CPU 参考与样例在 [`cases.py`](../../../../v5_4/operators/atten_epilogue/cases.py)，验收脚本在 [`test_atten_epilogue.py`](../../../../v5_4/tests/test_atten_epilogue.py)。

| 输出 | 比较口径 | atol | rtol |
| --- | --- | --- | --- |
| `out`（vs 独立 CPU 参考） | BF16 | 0.5 | 0.05 |
| `out`（vs 3 小算子 CANN 组合） | BF16 | 0.0 | 0.0（100% bit-exact） |
