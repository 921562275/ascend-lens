# 在 Atlas A2 单卡上验证并部署 Qwen3-0.6B

从仓库根目录执行。先用 PyTorch 在 NPU 上生成参考结果，再由 vLLM-Ascend 独立加载同一份权重，最后核对首个 token 并测量服务延迟。两次运行分属不同进程，验证脚本对 PyTorch 模块的改动不会传给 vLLM。

```bash
# 任何有 Bash 的电脑都可预览。不会创建文件、调用 Docker 或下载模型。
bash deploy/atlas.sh plan

# 以下命令在有空闲 Atlas A2 的 Linux 主机执行
python3 -m lens.fetch
bash deploy/atlas.sh all
```

`all` 按下表顺序运行，任一步失败都会以非零状态退出。已经启动的服务会保留，方便查看日志和再次压测。完成后用 `bash deploy/atlas.sh down` 停止并移除本次服务，模型与报告留在宿主机。

| 单独执行的命令 | 验收依据 |
| --- | --- |
| `bash deploy/atlas.sh check` | 显示宿主机的 `npu-smi info` 和容器内包版本，确认容器仅看见一张卡，并实际执行 BF16 RMSNorm。无需模型 |
| `bash deploy/atlas.sh verify` | 核对本地文件后执行 NPU 验证，写入 `artifacts/npu.json`。可追加 `--profile` 采集分析数据 |
| `bash deploy/atlas.sh up` | 重新核对快照，检查参考报告已通过、后端为 NPU、模型版本和权重哈希相同。启动服务后轮询容器状态和 `/health`，最多等待约 10 分钟 |
| `bash deploy/atlas.sh bench` | 在服务容器内复核参考报告，调用本地接口。并发 1、4 各预热 2 次、正式请求 12 次，输出上限 32 token。查看 [验收规则与指标定义](serving.md) 和 `artifacts/serve.json` |

## 试一次对话

```bash
curl -fsS "http://127.0.0.1:${PORT:-8000}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ascend-lens",
    "messages": [{"role": "user", "content": "请用一句话说明 KV 缓存的作用。"}],
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 96
  }'
```

检查 `choices[0].message.content` 是否返回非空回答。读到健康状态只说明服务就绪。聊天请求走模型模板，压测时直接比较 token ID，二者覆盖不同环节。

## 运行环境

- 宿主机需要 Linux、Docker、本地 Ascend 驱动和固件。下载模型用 Python 3.10+ 标准库。先确认 `npu-smi info` 中目标卡健康状态为 `OK`，并确保当前账号可使用 Docker 和设备。脚本按 [A2 官方手动映射方案](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/quick_start.html) 选择一个 `/dev/davinciN` 及必要的管理设备。A3 和 310P 的镜像与设备映射不同。
- 固定镜像为 `quay.io/ascend/vllm-ascend:v0.30.0.post2`，首次执行会拉取。容器包含 Python 3.12、CANN 9.2.1、PyTorch 2.10.0、torch_npu 2.10.0.post7、vLLM 0.30.0 和 vLLM-Ascend 0.30.0.post2。依据 [发布兼容矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/community/versioning_policy.html#release-compatibility-matrix) 与 [该标签的 Dockerfile](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/Dockerfile)。安装页的 CANN 版本存在 [记录差异](https://github.com/vllm-project/vllm-ascend/issues/26992)，请保留镜像内整套依赖。
- [启动参数](https://docs.vllm.ai/en/v0.30.0/cli/serve/) 固定为 BF16、单卡、eager、最多 4096 个上下文 token、8 条并行序列，内存使用比例参数为 0.50。eager 方便定位执行问题。比较生产场景的图模式性能时，应另存启动参数和测量报告。
- 容器使用调用者的 UID/GID。源码 `lens/`、模型和驱动只读挂载，只有 `artifacts/` 可回写宿主机。服务使用默认 Docker 桥接网络，宿主机端口只发布到 `127.0.0.1`，未配置 API 鉴权。请在可信主机和容器网络上使用。

## 切换卡、端口或模型目录

```bash
export NPU_ID=1 PORT=18000 MODEL_DIR=/data/models/Qwen3-0.6B
python3 -m lens.fetch --model-dir "$MODEL_DIR" --source ms
bash deploy/atlas.sh all --profile
```

默认使用物理卡 0、宿主机端口 8000 和仓库内的 `models/Qwen3-0.6B`。容器内只暴露选定设备，逻辑序号为 0。可用 `--source ms` 从 ModelScope 获取同一快照，两个来源都按 [清单](../lens/fetch.py) 校验 7 个文件。离线部署时预先载入 Docker 镜像并复制完整模型目录，使用 `python3 -m lens.fetch --model-dir "$MODEL_DIR" --check` 校验。

## 排查问题

- **设备或权限错误**。确认设备编号、驱动路径、运行账号所属设备组和 `artifacts/` 的可写权限。使用本机 Docker 守护进程。远端 Docker 无法直接挂载本机目录。
- **快照或参考结果不符**。使用独立模型目录重新下载并运行 `verify`。更换硬件、镜像或代码后也应重新验证。报告中的模型校验值无法证明硬件和代码版本一致。
- **超时或进程已退出**。执行 `docker logs --tail 100 ascend-lens` 查看初始化输出，检查空闲显存。用 `down` 清理后再启动。脚本会核对容器标签内的账号 UID 和仓库路径，拒绝操作其他工作目录的同名容器。
- **需要对外展示数据**。保存 `npu-smi info`、`docker inspect --format '{{.Image}}' ascend-lens` 的输出、提交号和两个 JSON 报告，标明压测客户端位于服务容器内。只有在目标主机实际执行后，才能报告 NPU 吞吐量与延迟。
