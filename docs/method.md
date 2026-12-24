# 怎样判断迁移改对了

基准模型是 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)。模型代码和服务直接复用同一份 safetensors。项目不修改原文件，不需要导出 ONNX 或 OM。

## 01　先把输入固定下来

[下载器](../lens/fetch.py)逐个核对 7 份文件的 SHA-256，包括权重、模板和词表。魔搭镜像按内容校验，若上游文件变化会中止。验证时禁用远端模型代码，使用本地聊天模板并关闭思考模式。每条提示词的 token ID 保存在报告中。

[验证程序](../lens/verify.py)固定 10 个中英文输入，包含提取、翻译、算术、代码、结构化输出、短输入和较长上下文。比较对象为最后一个输入位置的完整词表 logits，以及每个 decoder block 输出的最后一个位置。Top-1 一致只说明两个实现做出了相同的首步选择，不能衡量答题正确率。

## 02　让误差可以定位到层

| 对照 | 固定的条件 | 可以发现的问题 |
| --- | --- | --- |
| Transformers FP32 CPU → 自写 FP32 CPU | 权重、输入、精度 | 权重拼接顺序、RoPE、头宽度、因果掩码 |
| Transformers FP32 CPU → 原生 BF16 NPU | 权重、输入 | 设备、低精度和实现变化的合计影响 |
| 原生 BF16 NPU → CANN 融合 BF16 NPU | 设备、权重、输入、精度、投影方式 | 显式替换 RMSNorm 和 SwiGLU 后的增量影响 |
| Transformers FP32 CPU → CANN 融合 BF16 NPU | 权重、输入 | 最终的端到端数值偏移 |
| CANN 融合 BF16 NPU → vLLM-Ascend | 同一快照、相同的输入 ID、贪心策略 | 服务端输入或生成首选偏差 |

CPU 模式只运行第 1 行。NPU 验证运行中间 3 行。最后一行由独立服务验收。本地数值对照保存 Top-1、Top-5、logit 最大绝对误差和余弦相似度。服务验收比较输入和首个输出的 token ID。相对 L2 误差为两个隐藏向量差的二范数，除以参考向量的二范数，分母下限取 1e-12。逐层曲线用于诊断，最大误差层并不一定是最初出现问题的位置。

**项目门槛**　CPU 全部首选一致，最小余弦相似度 ≥ 0.99999，最大绝对误差 ≤ 0.002。NPU 三组比较分别要求首选一致率 ≥ 90%，参考 Top-5 命中率 100%，最小余弦相似度 ≥ 0.98。任意非有限值会中止运行。这些回归条件在上卡前已经固定。[单卡实测](../results/npu.md)沿用全部阈值。

## 03　把需要优化的路径单独拿出来

在 [Qwen3 的配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)里，16 个查询头和 8 个 KV 头的宽度都是 128。直接用隐藏维度 1024 除以 16 会得到错误的头宽。每层加载时沿输出维拼接 Q/K/V 和 gate/up 权重，将这两组投影从 5 次线性调用变成 2 次。推理时仍按各自的真实宽度分割。

- [PyTorch 解码器](../lens/qwen.py)显式处理 Q/K 的逐头归一化、RoPE 的缓存位置偏移、分组查询注意力和多 token 续写的因果掩码。只支持等长无填充输入，推理上限 4096 token。
- [算子分派](../lens/ops.py)在融合模式下调用 `torch_npu.npu_rms_norm` 和 `torch_npu.npu_swiglu`。每次前向有 28 × 4 + 1 个归一化位置和 28 个门控位置。这里统计调用位置，不从 Python 调用次数推断底层 kernel 数量。可对照 [Ascend op-plugin 的 RMSNorm 路径](https://github.com/Ascend/op-plugin/blob/44fe33e7d4950b6fcb110708050269bd7e2314e2/op_plugin/ops/opapi/RmsNormKernelOpApi.cpp)。
- NPU 微基准覆盖归一化宽度 1024、128 和门控输入宽度 6144，分别测 128 token 预填充和单步解码。固定随机种子 42，各预热 3 次、测量 20 次，交替顺序并在计时前后同步。BF16 算子对照用 `rtol=0.016, atol=0.003`。数值失败时不报告该算子的加速比。计时包含主机调度开销。用 `--profile` 另采一次预热、两次正式前向。
- vLLM 运行时独立选择自己的 [归一化](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/ops/layernorm.py)和[激活实现](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/ops/activation.py)。自写模型用于对照和定位，部署时只交给 vLLM 原始权重。

## 04　怎样复测 KV 缓存

先在较长的 context 样例上生成固定的 6 个后续输入 token，达到 EOS 后仍按固定长度回放。每一步分别重算完整前缀、仅输入最新的一个 token 并复用旧 KV。每轮开始重新预填充，预热 1 轮后交替执行 3 轮。每次调用均取最后位置的完整词表分数，排除分词、初始预填充、抽样和网络。观察量为两组单步耗时中位数之比，18 组记录来自同一段序列的 3 次回放。

要求所有回放步骤首选一致，CPU 另要求最大 logit 绝对误差 ≤ 0.002。结果只描述本次机器、线程设置、序列长度和这两种实现。内存带宽、并行度和输入长度都会改变比值。

每个 token 仅保留 8 个 KV 头。28 层 × 2（K、V）× 8 头 × 128 维 × 2 字节得到 BF16 的 **112 KiB/token**，FP32 则为 224 KiB/token。这是持久 KV 张量的有效字节数，不含临时张量和分配器开销。自写缓存按步拼接，便于逐步对照。vLLM 的分页缓存属于另一个实现，不能把这里的比值用于估算服务吞吐。

## 05　设计依据

| 项目或论文 | 对本实验的影响 |
| --- | --- |
| [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) · [Transformers 参考实现](https://github.com/huggingface/transformers/blob/v4.56.1/src/transformers/models/qwen3/modeling_qwen3.py) | 固定非思考模式和参考实现，验证分组注意力及归一化顺序 |
| [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) · [Ascend PyTorch](https://github.com/Ascend/pytorch) | 用 FP32 计算均方值，单独比较低精度融合路径的舍入误差 |
| [PagedAttention](https://arxiv.org/abs/2309.06180) · [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) | 区分算法层面的缓存复用、服务层面的分页管理和请求并发 |
| [DistServe](https://arxiv.org/abs/2401.09670) · [vLLM benchmark](https://docs.vllm.ai/en/stable/cli/bench/serve/) | 同时观察首 token、逐 token 延迟与满足延迟目标的请求速率 |

不同论文的硬件、负载和服务实现不同。仓库的结果只来自本项目自己的运行记录。
