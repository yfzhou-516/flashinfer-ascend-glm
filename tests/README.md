# GLM 测试

## 测试目录

- [GLM 5.4](../v5_4/tests) 包含 LI、QLI、前后处理、跨算子测试及下文的稀疏注意力测试。
- 本目录保留其他算子和全库测试。根目录的 pytest 配置默认收集以上两处。只指定 `tests/` 时仅运行当前目录的测试。

## 怎么跑

在仓库根目录、已安装 PyTorch、NumPy 和 pytest 的环境下运行主机检查。

```bash
python -m pytest --soc=all -m "not real_compile" -q
```

主机上的稀疏反向测试使用模拟的设备模块。缺少 CATLASS DSL 时，依赖该库的 16K 训练用例会跳过。

## Ascend 950 验收

先按[首页](../README.md#从源码使用)安装依赖并生成注册表，加载与机器匹配的 CANN 环境。下面的命令在仓库根目录用 Bash 执行。请使用空闲设备，首次运行需要编译内核。每组都检查 pytest 汇总中的失败和跳过原因。按标记筛掉的主机用例由上一组单独运行。

### 5.4 注册算子

安装 `ascend-catlass==2.3.0` 后构建 ACLNN 适配库。新开终端后也要设置库路径，否则部分图重放测试会跳过。

```bash
python -m flashinfer.aclnn.build --output-dir "$PWD/build/adapter"
export FLASHINFER_ACLNN_ADAPTER_PATH="$PWD/build/adapter"
python -m pytest --soc=A5 -m real_compile -q -ra v5_4/tests
```

### 通用算子和 5.3 Flash

安装匹配的 torch_npu、CANN ops-transformer 设备包和 Python 扩展，以及 FLA-NPU A5 wheel。先初始化 FLA 的 OPP 路径再加载 PyTorch，尤其是在通过 `PYTHONPATH` 使用解包的 wheel 时。可用下面的命令在同一 Python 进程内完成初始化与测试。

```bash
python -c 'import fla_npu_opp_env, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' \
  --soc=A5 -m real_compile -q -ra tests/test_glm_extensions.py tests/test_glm_training.py tests/test_a5_inference.py
python -m tools.verify_glm_vocab_parallel
```

[KDA 测试](test_fla_kda.py) 使用 65 个 token 覆盖 C32 融合预填充、C64 训练前反向、非整块尾部和状态池回写。[数值测试](test_a5_inference.py) 对照 MoE、INT8 分组 SwiGLU、NoPE 投影、KPool、递归 KDA 和因果卷积，并核对融合线性交叉熵与 mHC 的梯度。词表并行脚本默认使用 Linux Gloo 双进程。

### FLA KDA 和 Triton Ascend

[KPool 和 KDA 辅助内核](test_triton_a5.py) 还需要与 A5、Python 和 CANN 匹配的 `triton-ascend`，请勿与其他提供 `triton` 模块的软件包混装。以下命令适用于  `triton-ascend==3.6.0.post2`。装有 Triton 时，FLA 状态池测试也会编译 Triton 内核。

PyTorch 2.14 的 ATen 头文件要求 C++20，当前 Triton Ascend 生成的主机扩展默认传入 C++17。以下命令使用 Clang，单独给这组测试追加 C++20。不要全局导出 `CCC_OVERRIDE_OPTIONS`，它会干扰 CATLASS 编译。若工具链已匹配，省略首行即可。

```bash
CC=clang++ CCC_OVERRIDE_OPTIONS='+-std=c++20' \
  python -c 'import fla_npu_opp_env, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))' \
  --soc=A5 -m real_compile -q -ra tests/test_fla_kda.py tests/test_triton_a5.py
```

只安装了 FLA 时，去掉最后的 `tests/test_triton_a5.py`，单独验证 KDA。此时状态读取会走 PyTorch 备用路径。

### 双卡 HCCL

将 `ASCEND_RT_VISIBLE_DEVICES` 设为两张可用卡的物理编号，用逗号分隔。运行[双进程校验](../tools/verify_glm_vocab_parallel.py) 核对词表分片的三种损失归约与梯度，以及 MoE Dispatch V2、Combine V2 的专家分发与加权合并。仅验证交叉熵时可去掉 `--moe`。

```bash
python -m tools.verify_glm_vocab_parallel --backend hccl --moe
```

### vLLM-Ascend 扩展

在独立进程中运行[扩展测试](test_vllm_a5.py)。设置 `FLASHINFER_VLLM_LIBRARY` 为与当前 Python、PyTorch 和 CANN 匹配的扩展动态库绝对路径，设置 `VLLM_OPP` 为配套的 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer` 目录。检查这两个路径存在后执行。

```bash
test -f "$FLASHINFER_VLLM_LIBRARY" && test -d "$VLLM_OPP" && \
  ASCEND_CUSTOM_OPP_PATH="$VLLM_OPP" FLASHINFER_VLLM_LIBRARY="$FLASHINFER_VLLM_LIBRARY" \
  python -m pytest --soc=A5 -m real_compile -q -ra tests/test_vllm_a5.py
```

这组测试覆盖 C8 分页稀疏注意力、mHC 推理、MoE 哈希路由和分组 SwiGLU 量化。未加载动态库时，直接运行 pytest 可能跳过整组。

## 单独运行稀疏注意力

以下命令按 [GLM 5.4 稀疏注意力](../v5_4/README.md#稀疏注意力的训练与推理) 的 Pass 和用途分组。

```bash
# Pass 1 训练 SFA / SFAG
python -m pytest --soc=A5 v5_4/tests/test_sparse_flash_attention_catlass_dsl.py v5_4/tests/test_sparse_flash_attention_grad.py -q
# Pass 1 推理 QSFA
python -m pytest --soc=A5 v5_4/tests/test_quant_sparse_flash_attention.py -q
# Pass 2 训练 SMLA / SMLAG
python -m pytest --soc=A5 v5_4/tests/test_sparse_flash_mla_csa.py v5_4/tests/test_sparse_flash_mla_grad.py -q
# Pass 2 推理 QSMLA
python -m pytest --soc=A5 v5_4/tests/test_mixed_quant_sparse_flash_mla.py -q
```

设备测试使用 `--soc=A5`，主机回归使用 `--soc=all -m "not real_compile"`。各算子的支持范围见[算子索引](../docs/operators/README.md)。
