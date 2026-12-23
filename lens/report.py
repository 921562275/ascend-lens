"""Build a GitHub-safe SVG and an offline drill-down from a verification report."""

import argparse
import json
from html import escape
from pathlib import Path

from .fetch import MODEL, REVISION, WEIGHTS_SHA256


def card(data):
    if (data["model"], data["revision"], data["weights_sha256"]) != (
        MODEL,
        REVISION,
        WEIGHTS_SHA256,
    ):
        raise ValueError("This renderer expects the pinned Qwen3 snapshot")
    s, c = data["summary"]["hf_to_target"], data["cache"]
    cpu = data["backend"] == "cpu"
    if not cpu and data["backend"] != "npu":
        raise ValueError("Unknown hardware")
    device = "CPU  /  FP32" if cpu else "NPU  /  BF16"
    status = "PASS" if data["passed"] else "FAIL"
    accent = "#64eed2" if data["passed"] else "#ff936e"
    n = len(c["full_ms"])
    if not n or len(c["cached_ms"]) != n or s["count"] != len(data["cases"]):
        raise ValueError("Incomplete measurements")
    ratio = f"{c['median_ratio']:.2f}×" if c["median_ratio"] and data["passed"] else "—"
    full, kvc = c["full_median_ms"], c["cached_median_ms"]
    out = [
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="396" viewBox="0 0 1160 396" role="img">
<title>Ascend Lens · Qwen3-0.6B · {device} · {status}</title>
<defs><linearGradient id="bg" x2="1" y2=".5"><stop stop-color="#0c1b30"/><stop offset="1" stop-color="#102743"/></linearGradient>
<linearGradient id="speed"><stop stop-color="#28c9c1"/><stop offset="1" stop-color="#84f4c8"/></linearGradient></defs>
<rect width="1160" height="396" rx="20" fill="url(#bg)"/>
<g fill="none" stroke="#29445d"><path d="M40 101H1120 M40 250H1120 M390 126V224 M764 126V224"/></g>
<g font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif" fill="#f8fcff">
<path d="M39 68L61 29L83 68H72L61 48L50 68Z" fill="#66f3d4"/>
<path d="M66 29L77 29L99 68L88 68Z" fill="#7c9bfc"/>
<text x="114" y="66" font-size="38" font-weight="750">Ascend Lens</text>
<text x="380" y="63" font-size="20" fill="#b5cbdf">Qwen3-0.6B  ·  PyTorch inference</text>
<rect x="876" y="30" width="244" height="42" rx="21" stroke="{accent}" stroke-opacity=".4" fill="#0e2336"/>
<circle cx="901" cy="51" r="5" fill="{accent}"/>
<text x="920" y="57" font-size="17" fill="{accent}" font-weight="650">{device}  ·  {status}</text>"""
    ]

    def label(x, y, value, size=18, color="#b5cbdf", weight=500):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    for x, val, title, detail in (
        (42, f"{s['top1']} / {s['count']}", "First-token matches", "vs. Transformers · FP32"),
        (
            428,
            f"{data['blocks'] * s['count']}",
            "Layer checks",
            f"{data['blocks']} blocks × {s['count']} prompts",
        ),
        (802, ratio, "KV cache speedup", f"{c['matches']} / {n} decode steps agree"),
    ):
        label(x, 142, title, 20)
        label(x, 197, val, 52, accent if x == 802 else "#f8fcff", 700)
        label(x, 227, detail, 18)
    label(42, 288, "Median decode time", 21, "#f8fcff", 650)
    label(42, 321, f"{c['input_tokens']} prompt tokens", 18)
    label(42, 351, f"{c['rounds']} rounds × {c['steps']} steps", 18)
    for y, val, desc, col in [
        (281, full, "Full prefix", "#829ffb"),
        (340, kvc, "KV cache", "url(#speed)"),
    ]:
        label(428, y + 17, desc, 19, "#e3edf9")
        out.append(
            f'<rect x="552" y="{y}" width="424" height="20" rx="5" fill="#253c57"/><rect x="552" y="{y}" width="{424 * val / max(full, kvc):.2f}" height="20" rx="5" fill="{col}"/>'
        )
        label(994, y + 17, f"{val:.1f} ms", 19, "#f8fcff", 650)
    return "\n".join(out + ["</g></svg>\n"])


def viewer(data):
    options = []
    sections = []
    for i, row in enumerate(data["cases"]):
        name = escape(row["id"])
        options.append(f'<option value="{i}">{i + 1:02}　{name}</option>')
        plots = []
        for key, result in row["checks"].items():
            values = result["layer_rel_l2"]
            peak = max(values)
            columns = []
            for idx, val in enumerate(values, 1):
                h = 100 * val / peak if peak else 0
                label = f"第 {idx} 层 · {val:.5e}"
                columns.append(
                    f'<button aria-label="{label}" title="{label}" style="--h:{h:.2f}%"><b></b><small>{idx}</small></button>'
                )
            desc = {
                "hf_to_target": "Transformers → 目标实现",
                "hf_to_native": "Transformers → NPU 原生",
                "native_to_fused": "NPU 原生 → CANN 融合",
            }[key]
            note = (
                "所有层的相对 L2 误差均为零"
                if peak == 0
                else f"最大相对 L2 误差　{peak:.5e}　 ·　第 {result['worst_layer']} 层"
            )
            plots.append(f"""<h3>{desc}</h3>
<p>首选 token ID　{result["expected_id"]} → {result["actual_id"]}　 ·　最大 logit 绝对误差　{result["max_abs"]:.3e}</p>
<div class="plot" style="height:{65 if peak == 0 else 192}px">{"".join(columns)}</div>
<output>{note}</output>""")
        sections.append(
            f"<article {'hidden' if i else ''}><blockquote>{escape(row['prompt'])}</blockquote>{''.join(plots)}</article>"
        )
    c = data["cache"]
    rows = "".join(
        f"<tr><td>{i // c['steps'] + 1}</td><td>{i % c['steps'] + 1}</td><td>{a:.2f}</td><td>{b:.2f}</td></tr>"
        for i, (a, b) in enumerate(zip(c["full_ms"], c["cached_ms"], strict=True))
    )
    examples = "".join(
        f"<p><b>{escape(e['id'])}</b>　{escape(e['text'])}</p>" for e in data["examples"]
    )
    maximum = max(c["full_ms"] + c["cached_ms"])
    bars = []
    for i, (a, b) in enumerate(zip(c["full_ms"], c["cached_ms"], strict=True)):
        note = f"第 {i // c['steps'] + 1} 轮 · 第 {i % c['steps'] + 1} 步　完整前缀 {a:.1f} ms　KV 缓存 {b:.1f} ms"
        bars.append(
            f'<button title="{note}" aria-label="{note}"><b style="--h:{a * 100 / maximum:.2f}%"></b><b style="--h:{b * 100 / maximum:.2f}%"></b><small>{i + 1}</small></button>'
        )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ascend Lens · 逐层推理报告</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fa;color:#112a41;font:16px/1.65 system-ui,sans-serif}}main{{margin:3% auto;padding:0 2%;max-width:1140px}}
svg{{width:100%;height:auto;display:block}}section{{padding:clamp(16px,3vw,36px);background:white;margin:18px 0;border:1px solid #dbe4ee;border-radius:18px}}
h2,h3,p{{margin:8px 0}}select{{padding:8px 16px;border-radius:8px;font:inherit;color:#112a41;max-width:100%}}header{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center}}
blockquote{{background:#f2f6fa;border-left:4px solid #4c76ce;padding:12px;margin:20px 0}}
.plot{{display:flex;gap:3px;height:192px;background:repeating-linear-gradient(#e8f0f7 0 1px, transparent 1px 40px);margin:20px 0 42px}}
button{{position:relative;padding:0;flex:1;border:0;background:none;cursor:crosshair}}button b{{position:absolute;bottom:0;left:0;width:100%;height:max(1px,var(--h));background:#4269cc;border-radius:3px 3px 0 0}}
button:is(:hover,:focus) b{{background:#05a995}}small{{position:absolute;top:100%;left:50%;transform:translateX(-50%);font-size:clamp(8px,1.5vw,14px)}}
.timings button b{{width:45%}}.timings button b:nth-child(2){{left:46%;background:#05a995}}
.timings button:is(:hover,:focus){{background:#dfebfb}}.timings button:is(:hover,:focus) b:first-child{{background:#244598}}
.timings{{gap:clamp(2px,1vw,12px)}}.plot button:hover{{outline:1px solid #ccd9ec}}output{{color:#007563;font:600 16px system-ui}}p,footer{{color:#476278;overflow-wrap:anywhere}}td,th{{padding:5px;text-align:right;border-bottom:1px solid #ddd}}table{{width:100%;font-variant-numeric:tabular-nums}}summary{{cursor:pointer}}@media(max-width:550px){{button:nth-child(even) small{{display:none}}}}
</style><main>{card(data)}
<section><h2>同一前缀，逐步回放</h2><p>每次计时均剔除初始预填充。下表记录相同 token 序列上两种实现的单步耗时，单位为毫秒。</p>
<div class="plot timings">{"".join(bars)}</div><output>蓝色为完整前缀，绿色为 KV 缓存。选中柱子查看耗时。</output>
<details><summary>查看 {len(c["full_ms"])} 组配对记录</summary><table><thead><tr><th>轮次</th><th>步数</th><th>完整前缀</th><th>KV 缓存</th></tr></thead><tbody>{rows}</tbody></table></details></section>
<section><header><h2>逐层核对</h2><label>选择输入　<select>{"".join(options)}</select></label></header>
<p>比较每层最后一个位置的隐藏向量。每幅图按自身最大误差缩放。悬停、点击或用键盘聚焦柱子查看相对 L2 误差。</p>
{"".join(sections)}</section><section><h2>贪心生成样例</h2>{examples}</section>
<footer>Qwen3-0.6B · {REVISION[:12]} · {escape(data["started_at"])}<br>{escape(str(data["environment"]))}</footer></main>
<script>
document.querySelector("select").onchange=e=>document.querySelectorAll("article").forEach((a,i)=>a.hidden=i!==+e.target.value);
document.querySelectorAll("button").forEach(b=>b.onmouseover=b.onfocus=b.onclick=()=>b.parentNode.nextElementSibling.textContent=b.title);
</script></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    data = json.loads(args.report.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    for ext, render in (("svg", card), ("html", viewer)):
        dest = args.out / f"{data['backend']}.{ext}"
        dest.write_text(render(data), encoding="utf-8")
        print(dest)


if __name__ == "__main__":
    main()
