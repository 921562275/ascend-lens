# Ascend Lens · 从 PyTorch 到昇腾推理

**用同一份 Qwen3-0.6B 权重，检查自写解码器、CANN 融合算子和 vLLM-Ascend 服务在哪一步产生差异。**

[![CPU 实测，10 条输入首选一致，280 个逐层对照点，KV 缓存使单步解码加速 5.53 倍](results/cpu.svg)](results/cpu.json)

**[实测原始数据](results/cpu.json)　·　[逐层验证方法](docs/method.md)　·　[Atlas A2 部署](docs/atlas.md)　·　[流式压测](docs/serving.md)**

在这台 x86_64 Mac 上，**KV 缓存使单步解码中位耗时从 803.4 ms 降到 145.2 ms，实测加速 5.53×**。输入为同一个 101 token 前缀，使用 FP32 和 4 个 CPU 线程，预热后用 6 步序列重复 3 轮。结果仅适用于这组 CPU 对照。昇腾和服务性能待真机验证。

## 这次迁移能验证什么

| 阶段 | 具体实现 | 证据与进度 |
| --- | --- | --- |
| 参考实现 → 自写 PyTorch | 合并 QKV 和 gate/up 投影，显式实现 Q/K 归一化、RoPE、GQA 和增量解码 | [CPU 已实测](results/cpu.json) · 10/10 首选一致，28 层 × 10 条输入的末位置向量全部对齐 |
| PyTorch → NPU → CANN | 同卡 BF16 对照原生与融合实现，每次前向覆盖 113 个 RMSNorm 和 28 个 SwiGLU 位置 | [算子代码](lens/ops.py) · 6 组微基准和 profiler 已实现，待真机验证 |
| 原始权重 → vLLM-Ascend | 先对齐输入 ID、首选及 Top-5，再测并发 1 和 4 下的 TTFT、TPOT 和达标请求速率 | [部署脚本](deploy/atlas.sh) · 本地协议测试通过，待实机部署 |

### 三条实际生成结果

| 任务 | CPU 贪心输出 |
| --- | --- |
| 从设备交接记录提取任务编号 | `NPU-042` |
| 计算 17 + 25，要求只输出数字 | `17 + 25 = 42` |
| 将模型和卡数整理成 JSON | `{"model": "Qwen3", "cards": 1}` |

第二条算对了数值，但多输出了算式。首选一致率衡量的是实现之间的差异。完整指令遵循能力需要另外评估。

## 两条复现路径

```bash
git clone https://github.com/921562275/ascend-lens.git
cd ascend-lens
```

### 只有 CPU

先用 Python 3.10–3.12 运行下方第一条命令，就能从仓库内的原始数据生成交互报告。浏览器打开 `artifacts/cpu.html`，可查看每一对计时和每一层误差。生成报告无需安装依赖或下载权重。

```bash
python3 -m lens.report results/cpu.json

# 复测完整模型，建议至少 8 GB 可用内存
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lens.fetch --source ms
python -m lens.verify --backend cpu
python -m lens.report artifacts/cpu.json
python -m lens.chat '记录：设备为 Atlas A2，任务编号为 NPU-042，状态为完成。只输出任务编号。'
```

模型约 1.5 GB。`--source ms` 使用魔搭，去掉该参数则从固定的 Hugging Face 提交下载。两者校验同一份 [SHA-256 清单](lens/fetch.py)。已下载时，`python -m lens.fetch --check` 可离线核验。Linux 纯 CPU 环境可先从 [PyTorch CPU 源](https://download.pytorch.org/whl/cpu)安装 `torch==2.2.2`，减少额外依赖。

### 有一张 Atlas A2

在 Linux 主机运行。先确保驱动、固件、Docker 和 `npu-smi` 正常。容器已配套提供 PyTorch、CANN 和 vLLM，保留镜像中的依赖版本。

```bash
bash deploy/atlas.sh plan          # 无设备也可以预览命令
python3 -m lens.fetch --source ms
bash deploy/atlas.sh all --profile # 检查设备、验证模型、启动服务、并发验收
python3 -m lens.report artifacts/npu.json
```

服务默认仅映射到 `127.0.0.1:8000`。查看 [对话请求、切卡与故障排查](docs/atlas.md)。使用完毕执行 `bash deploy/atlas.sh down`。部署脚本会拒绝用 CPU 报告替代 NPU 验收。vLLM 独立加载原始权重并使用自己的算子实现。

| 结果文件 | 适合排查的问题 |
| --- | --- |
| `artifacts/cpu.json` | 参考实现与自写模型是否对齐，KV 缓存是否改变输出 |
| `artifacts/npu.json` | 差异来自跨设备和精度变化，还是同卡融合操作，哪一层偏移最大 |
| `artifacts/profile/` | 融合算子实际执行路径与耗时，仅在开启 `--profile` 时生成 |
| `artifacts/serve.json` | 服务是否使用一致的输入，尾延迟及有多少请求同时满足两项延迟目标 |

## 工程入口

- [解码器](lens/qwen.py) 和 [验证逻辑](lens/verify.py) 可以一起阅读。查看 [设计依据与论文](docs/method.md) 了解指标选择。
- [离线测试](tests) 使用微型随机 Qwen3、模拟容器和本机 HTTP 服务。安装 CPU 依赖后执行 `python -m unittest discover -s tests -v`。测试无需下载 0.6B 权重。
- [固定版本的模型](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 和 [vLLM-Ascend 兼容矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/community/versioning_policy.html#release-compatibility-matrix) 记录了复现实验所需的上游版本。仓库不分发模型权重。
