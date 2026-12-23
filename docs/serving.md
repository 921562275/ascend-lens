# 从首个 token 到并发验收

先检查 vLLM 和本地 PyTorch 是否在同一组 token 上做出了相近的预测。检查通过后，才向服务发送并发请求。客户端只依赖 Python 3.10+ 标准库。

```bash
python -m lens.serve \
  --reference artifacts/npu.json --out artifacts/serve.json \
  --base-url http://127.0.0.1:8000/v1 --model ascend-lens \
  --concurrency 1,4 --requests 12 --warmup 2 --max-tokens 32
```

`--reference` 也可指向已通过检查的 CPU 报告。`reference.backend`、`revision` 和 `weights_sha256` 只描述参考模型。服务端返回的别名与首 token 结果无法证明服务使用了哪张卡或哪份权重。发布性能结果时，请同时记录服务使用的模型校验值、NPU 型号和数量、驱动、镜像版本、启动参数以及压测客户端位置。

若服务启用了认证，客户端会读取 `VLLM_API_KEY`。只向可信服务发送密钥和输入 token。`--timeout` 默认 120 秒，约束单次套接字操作。

## 验收标准

| 阶段 | 默认通过条件 | 失败时先检查 |
| --- | --- | --- |
| 输入 | 每个样本的 `prompt_token_ids` 与参考 `input_ids` 逐项相同 | 服务别名、代理是否转发 vLLM 扩展字段 |
| 首 token | 至少 90% 的预测与参考首选相同，全部预测都在参考前五名内 | `alignment.cases` 的 `expected` 与 `actual`、权重版本、精度和采样设置 |
| 流协议 | 每个并发档的预热和正式请求均成功 | `warmup`、`samples` 中的 `error`，代理缓冲、超时或流中断 |
| 服务目标 | 每档至少 90% 的正式请求同时满足 TTFT ≤ 1000 ms 和 TPOT ≤ 100 ms | `runs` 中各档 p50、p95 和逐请求时延 |

这些门槛用于示例回归。按实际业务通过 `--ttft-ms` 和 `--tpot-ms` 指定延迟目标。小样本下 90% 可能要求全部通过。命令返回 `0` 表示通过，`1` 表示已写出未通过的验收报告，`2` 表示参数、参考文件或文件读写错误。输入或首 token 未通过时，`runs` 为空。

[请求协议](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/protocol.py#L41-L63)允许将 token ID 列表直接发送到 `/v1/completions`。这里关闭自动添加特殊 token，设置 `temperature=0` 和 `return_token_ids=true`。非流式请求只生成一个 token，读取 [choices[0] 的两个 ID 字段](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/serving.py#L532-L546)。这一步刻意绕过聊天模板，衡量同一输入下首步预测的一致性。完整回答质量仍需单独评估。[vLLM 的可复现性说明](https://docs.vllm.ai/en/stable/usage/reproducibility/)也说明了硬件和软件版本的影响。

## 如何读并发报告

每档用固定大小的线程池循环取样。默认先预热 2 次，再发 12 次正式请求。每次使用新连接和独立的 `cache_salt`，减少重复样本的前缀缓存命中。请求 `ignore_eos=true`，以 `--max-tokens` 为生成上限，使用服务实际返回的计数。需要刻画尾延迟时，请增大 `--requests` 并重复运行。默认 12 个样本的 p95 就是最大值。

| 字段 | 客户端的计算方式 |
| --- | --- |
| `ttft_ms` | 从开始建立连接到首个含非空 `token_ids` 的 SSE 事件。包括网络、排队和预填充时间 |
| `e2e_ms` | 从同一起点到最后一个含 token ID 的事件。`elapsed_ms` 则计至流结束并关闭连接 |
| `tpot_ms` | 首末 token 事件的时间差除以首个事件之后的 token 数。仅收到一组 token 时记为 `null`，不计为达标 |
| `output_tokens_per_s` | 正式请求中成功生成的 token 总数除以整档正式请求耗时 |
| `goodput_rps` | 同时满足两项延迟目标的成功请求数除以同一耗时 |
| `slo_rate` | 满足两项目标的成功请求数除以全部正式请求数，包含失败请求在内 |

并发档耗时按单调时钟从提交正式任务计至全部返回，含线程调度和失败请求耗时，剔除预热。p50 和 p95 对成功且有定义的请求按升序取第 `ceil(p × n)` 项。遇到流式错误、缺失 `[DONE]`、未完成的生成、最终 `usage` 与输入或输出 token 数不符时，客户端记录错误，排除该请求的产出。

计时参考 [NVIDIA AIPerf 的多 token 事件处理](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference) 和 [vLLM 0.30.0 流式实现](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/serving.py#L365-L462)。这里使用服务返回的 token ID，首个 token 可能早于第一个可显示的汉字。若代理聚合了 SSE 事件，观测到的是客户端收包节奏。有效吞吐参考 [DistServe](https://arxiv.org/abs/2401.09670) 和 [vLLM 的 goodput 参数](https://docs.vllm.ai/en/stable/cli/bench/serve/#-goodput)，报告给出当前并发下达标的请求速率。寻找系统容量上限需要额外的负载扫描，见 [vLLM Ascend 性能基准](https://docs.vllm.ai/projects/ascend/zh-cn/latest/developer_guide/performance_and_debug/performance_benchmark.html)。
