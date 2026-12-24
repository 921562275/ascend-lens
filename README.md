# Ascend Lens · PyTorch 迁移到昇腾 910B2

**一张 64 GB 昇腾 910B2，跑通 Qwen3-0.6B 的 PyTorch 迁移、CANN 算子对照和 vLLM-Ascend 流式推理。**

[![单卡实测，首个 token 一致 10/10，6 组融合算子通过，vLLM-Ascend 并发 4 总输出 58.26 token/s](results/npu.svg)](results/npu.md)

**[实测报告](results/npu.md)　·　[硬件和版本记录](results/runtime.json)　·　[逐层数据](results/npu.json)　·　[逐请求数据](results/serve.json)　·　[复现步骤](#复现实验)**

把并发从 1 提到 4，服务总吞吐从 **16.48 提高到 58.26 token/s**，首个 token 的 P95 延迟也从 **131 ms 增至 212 ms**。两档各预热 2 次，正式请求各 12 次，每次生成 32 个 token。24 次均成功。样本量较小，P95 为各档最大观测值。

## 怎样确认迁移成功

| 要回答的问题 | 实测结果 | 对应实现 |
| --- | --- | --- |
| 换成 BF16 和 NPU 后，模型的首选会变吗？ | 对照 Transformers FP32，10 条输入首个 token 全部一致，最低 logits 余弦相似度 0.99910。每组比较保留 10 × 28 个逐层误差 | [手写 Qwen3 解码器](lens/qwen.py) · [验证逻辑](lens/verify.py) |
| 把原生算子换成 CANN 融合算子，能省多少时间？ | 同卡 6 组精度检查均通过。预填充时，形状为 `1×128×16×128` 的 RMSNorm 中位耗时从 326.49 降至 155.76 μs，单算子耗时比 **2.10×** | [算子分派与交替计时](lens/ops.py) |
| 权重交给独立的 vLLM 服务后还能对齐吗？ | 输入 token ID、首选及 Top-5 检查全部通过。聊天接口提取编号返回 `NPU-042`。并发 4 时每个后续 token 的 P95 耗时为 66.33 ms | [实际启动脚本](direct_job.py) · [流式压测](lens/serve.py) |

本次使用 **CANN 9.2.1、torch_npu 2.10.0.post7 和 vLLM-Ascend 0.30.0**。设备探测在 `npu:0` 上执行了 BF16 RMSNorm，vLLM 选中的平台为 `vllm_ascend.platform`。自写模型显式调用 CANN 融合算子，vLLM 独立加载同一份权重并自行选择算子。单算子的耗时比仅描述该形状下的微基准。

[查看验证方法和论文](docs/method.md) · [服务协议与指标定义](docs/serving.md) · [服务关停日志说明](results/npu.md)

## 复现实验

```bash
git clone https://github.com/921562275/ascend-lens.git
cd ascend-lens
```

### 先看数据，无需下载权重

Python 3.10+ 即可生成可离线打开的 `artifacts/npu.html`。选择输入查看 28 层的误差曲线，或逐步回放 KV 缓存的配对计时。

```bash
python3 -m lens.report results/npu.json
python3 -m unittest discover -s tests -p 'test_ascend_results.py' -v
```

### 预装昇腾容器，本次实测路径

在仅暴露一张 NPU 的环境里运行。保留预装依赖，确认 `npu-smi info` 正常。实验使用 [固定快照](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，从 ModelScope 下载约 1.5 GB，并逐文件核对 [SHA-256](lens/fetch.py)。

```bash
python3 direct_job.py --source ms --minutes 35 --out artifacts/run-001 --dry-run
python3 direct_job.py --source ms --minutes 35 --out artifacts/run-001
```

运行器先探测 NPU 和 vLLM 后端，再校验快照、执行三组数值对照和六组算子测试。通过后，在回环地址启动带临时鉴权的本地服务，验证聊天、核对首个 token 并压测。结果与分阶段日志保存在 `artifacts/run-001.zip`，每次执行须使用新目录。脚本结束会停止服务，云实例需在平台单独关机和释放。原始日志请先在本地审阅再分享。

本次压测全部完成后，进程组关停时出现 `EngineDeadError` 和信号量清理警告。验收覆盖单次推理与短时压测，长期运行和优雅关停仍需验证。

### 有 Docker 的 Atlas A2 主机

另一条部署路径使用 `v0.30.0.post2` 镜像。参见 [驱动映射、服务启动与清理](docs/atlas.md) 和 [版本矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/community/versioning_policy.html#release-compatibility-matrix)。本次单卡实测使用上面的预装容器。

```bash
bash deploy/atlas.sh plan
python3 -m lens.fetch --source ms
bash deploy/atlas.sh all --profile
bash deploy/atlas.sh down
```

### 在 CPU 上复测解码器

[Mac CPU 基线](results/cpu.json)和[昇腾 BF16 结果](results/npu.json)分别在各自设备上比较完整前缀重算和 KV 缓存。两者使用相同的 101 token 前缀，预热后回放 3 轮，每轮 6 步。

| 环境 | 完整前缀中位耗时 | KV 缓存中位耗时 | 同设备耗时比 |
| --- | ---: | ---: | ---: |
| x86_64 Mac · FP32，4 线程 | 803.4 ms | 145.2 ms | [5.53×](results/cpu.svg) |
| 昇腾 910B2 · BF16 | 43.67 ms | 40.79 ms | 1.07× |

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m lens.fetch --source ms
python -m lens.verify --backend cpu
python -m lens.report artifacts/cpu.json
```

[离线回归测试](tests)会重算已发布的测量指标，并检查微型 Qwen3 模型、SSE 协议、部署命令和无卡退出行为。GitHub Actions 在 CPU 上执行这些测试。
